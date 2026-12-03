"""Pure geometry and detection metrics for camera-frame 3D boxes."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, QhullError

from .errors import ComparisonInputError


ClassMode = Literal["agnostic", "strict"]


@dataclass(frozen=True)
class BoundingBox3D:
    """An oriented 3D box expressed in the RealSense color-camera frame."""

    source_name: str
    record_id: str
    frame_index: int
    timestamp_us: int | None
    vehicle_class: str
    confidence: float | None
    center_m_camera: np.ndarray
    extent_m: np.ndarray
    rotation_matrix_camera: np.ndarray


@dataclass(frozen=True)
class IoUMatch:
    """One maximum-overlap reference and radar box pair."""

    reference: BoundingBox3D
    prediction: BoundingBox3D
    iou_3d: float


@dataclass(frozen=True)
class BoxAssignment:
    """The matched and unpaired boxes from one comparison run."""

    matches: tuple[IoUMatch, ...]
    unmatched_references: tuple[BoundingBox3D, ...]
    unmatched_predictions: tuple[BoundingBox3D, ...]


@dataclass(frozen=True)
class DetectionMetric:
    """Precision-recall result at one IoU threshold."""

    iou_threshold: float
    average_precision: float
    true_positive_count: int
    false_positive_count: int
    false_negative_count: int
    precision: float
    recall: float


@dataclass(frozen=True)
class MapResult:
    """mAP availability and metrics evaluated from scored radar predictions."""

    available: bool
    unavailable_reason: str | None
    mean_average_precision: float | None
    metrics: tuple[DetectionMetric, ...]
    metrics_by_class: dict[str, tuple[DetectionMetric, ...]]


def validate_shared_frame_indices(
    references: Sequence[BoundingBox3D],
    predictions: Sequence[BoundingBox3D],
) -> None:
    """Ensure the two inputs contain at least one common capture frame."""
    reference_frames = {box.frame_index for box in references}
    prediction_frames = {box.frame_index for box in predictions}
    shared_frames = reference_frames.intersection(prediction_frames)
    if shared_frames:
        return

    raise ComparisonInputError(
        "The reference and radar inputs have no shared frame_index values. "
        f"Reference frames: {sorted(reference_frames)}. "
        f"Radar frames: {sorted(prediction_frames)}. "
        "Synchronize the sources or supply matching frame indexes before comparison."
    )


def oriented_box_iou(reference: BoundingBox3D, prediction: BoundingBox3D) -> float:
    """Return the exact convex-polyhedron IoU of two oriented 3D boxes."""
    reference_volume = float(np.prod(reference.extent_m))
    prediction_volume = float(np.prod(prediction.extent_m))
    if reference_volume <= 0.0 or prediction_volume <= 0.0:
        return 0.0

    vertices = _intersection_vertices(reference, prediction)
    intersection_volume = _convex_volume(vertices)
    union_volume = reference_volume + prediction_volume - intersection_volume
    if union_volume <= 0.0:
        return 0.0
    return float(np.clip(intersection_volume / union_volume, 0.0, 1.0))


def assign_maximum_iou(
    references: Sequence[BoundingBox3D],
    predictions: Sequence[BoundingBox3D],
    class_mode: ClassMode,
) -> BoxAssignment:
    """Create one-to-one box pairs that maximize total IoU within each frame."""
    reference_groups = _group_by_frame(references)
    prediction_groups = _group_by_frame(predictions)
    matched_reference_ids: set[str] = set()
    matched_prediction_ids: set[str] = set()
    matches: list[IoUMatch] = []

    for frame_index in sorted(set(reference_groups).intersection(prediction_groups)):
        frame_matches = _assign_frame(
            reference_groups[frame_index],
            prediction_groups[frame_index],
            class_mode,
        )
        matches.extend(frame_matches)
        matched_reference_ids.update(match.reference.record_id for match in frame_matches)
        matched_prediction_ids.update(match.prediction.record_id for match in frame_matches)

    unmatched_references = tuple(
        box for box in references if box.record_id not in matched_reference_ids
    )
    unmatched_predictions = tuple(
        box for box in predictions if box.record_id not in matched_prediction_ids
    )
    return BoxAssignment(
        matches=tuple(matches),
        unmatched_references=unmatched_references,
        unmatched_predictions=unmatched_predictions,
    )


def calculate_map(
    references: Sequence[BoundingBox3D],
    predictions: Sequence[BoundingBox3D],
    iou_thresholds: Sequence[float],
    class_mode: ClassMode,
) -> MapResult:
    """Calculate AP values and their mean from scored radar detections."""
    missing_scores = [box.record_id for box in predictions if box.confidence is None]
    if missing_scores:
        return MapResult(
            available=False,
            unavailable_reason=(
                "mAP requires a finite detection_confidence for every accepted radar "
                "box. Missing confidence for: " + ", ".join(missing_scores[:5])
            ),
            mean_average_precision=None,
            metrics=(),
            metrics_by_class={},
        )

    _validate_iou_thresholds(iou_thresholds)
    if class_mode == "agnostic":
        metrics = tuple(
            _calculate_detection_metric(references, predictions, threshold)
            for threshold in iou_thresholds
        )
        return MapResult(
            available=True,
            unavailable_reason=None,
            mean_average_precision=_mean_metric_ap(metrics),
            metrics=metrics,
            metrics_by_class={"all": metrics},
        )

    metrics_by_class = _calculate_class_metrics(references, predictions, iou_thresholds)
    flattened_metrics = tuple(
        metric
        for class_metrics in metrics_by_class.values()
        for metric in class_metrics
    )
    return MapResult(
        available=True,
        unavailable_reason=None,
        mean_average_precision=_mean_metric_ap(flattened_metrics),
        metrics=flattened_metrics,
        metrics_by_class=metrics_by_class,
    )


def _assign_frame(
    references: Sequence[BoundingBox3D],
    predictions: Sequence[BoundingBox3D],
    class_mode: ClassMode,
) -> tuple[IoUMatch, ...]:
    if not references or not predictions:
        return ()

    iou_matrix = np.zeros((len(references), len(predictions)), dtype=np.float64)
    for reference_index, reference in enumerate(references):
        for prediction_index, prediction in enumerate(predictions):
            if not _classes_match(reference, prediction, class_mode):
                continue
            iou_matrix[reference_index, prediction_index] = oriented_box_iou(
                reference,
                prediction,
            )

    row_indices, column_indices = linear_sum_assignment(-iou_matrix)
    matches: list[IoUMatch] = []
    for reference_index, prediction_index in zip(row_indices, column_indices, strict=True):
        iou_value = float(iou_matrix[reference_index, prediction_index])
        if iou_value <= 0.0:
            continue
        matches.append(
            IoUMatch(
                reference=references[reference_index],
                prediction=predictions[prediction_index],
                iou_3d=iou_value,
            )
        )
    return tuple(matches)


def _calculate_class_metrics(
    references: Sequence[BoundingBox3D],
    predictions: Sequence[BoundingBox3D],
    iou_thresholds: Sequence[float],
) -> dict[str, tuple[DetectionMetric, ...]]:
    classes = sorted({box.vehicle_class for box in references})
    return {
        vehicle_class: tuple(
            _calculate_detection_metric(
                [box for box in references if box.vehicle_class == vehicle_class],
                [box for box in predictions if box.vehicle_class == vehicle_class],
                threshold,
            )
            for threshold in iou_thresholds
        )
        for vehicle_class in classes
    }


def _calculate_detection_metric(
    references: Sequence[BoundingBox3D],
    predictions: Sequence[BoundingBox3D],
    iou_threshold: float,
) -> DetectionMetric:
    ordered_predictions = sorted(
        predictions,
        key=lambda box: (-_required_confidence(box), box.record_id),
    )
    references_by_frame = _group_by_frame(references)
    claimed_reference_ids: set[str] = set()
    true_positives: list[int] = []
    false_positives: list[int] = []

    for prediction in ordered_predictions:
        candidate = _best_available_reference(
            prediction,
            references_by_frame.get(prediction.frame_index, ()),
            claimed_reference_ids,
        )
        if candidate is not None and candidate[1] >= iou_threshold:
            claimed_reference_ids.add(candidate[0].record_id)
            true_positives.append(1)
            false_positives.append(0)
            continue
        true_positives.append(0)
        false_positives.append(1)

    tp = int(sum(true_positives))
    fp = int(sum(false_positives))
    fn = len(references) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / len(references) if references else 0.0
    average_precision = _interpolated_average_precision(
        true_positives,
        false_positives,
        len(references),
    )
    return DetectionMetric(
        iou_threshold=iou_threshold,
        average_precision=average_precision,
        true_positive_count=tp,
        false_positive_count=fp,
        false_negative_count=fn,
        precision=precision,
        recall=recall,
    )


def _best_available_reference(
    prediction: BoundingBox3D,
    candidates: Sequence[BoundingBox3D],
    claimed_reference_ids: set[str],
) -> tuple[BoundingBox3D, float] | None:
    available = [box for box in candidates if box.record_id not in claimed_reference_ids]
    if not available:
        return None
    overlaps = [(box, oriented_box_iou(box, prediction)) for box in available]
    return max(overlaps, key=lambda entry: (entry[1], entry[0].record_id))


def _interpolated_average_precision(
    true_positives: Sequence[int],
    false_positives: Sequence[int],
    reference_count: int,
) -> float:
    if reference_count == 0:
        return 0.0
    if not true_positives:
        return 0.0

    cumulative_tp = np.cumsum(np.asarray(true_positives, dtype=np.float64))
    cumulative_fp = np.cumsum(np.asarray(false_positives, dtype=np.float64))
    recall = cumulative_tp / reference_count
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1.0)
    padded_recall = np.concatenate(([0.0], recall, [1.0]))
    padded_precision = np.concatenate(([0.0], precision, [0.0]))
    for index in range(padded_precision.size - 1, 0, -1):
        padded_precision[index - 1] = max(
            padded_precision[index - 1],
            padded_precision[index],
        )
    change_indices = np.flatnonzero(padded_recall[1:] != padded_recall[:-1])
    return float(
        np.sum(
            (padded_recall[change_indices + 1] - padded_recall[change_indices])
            * padded_precision[change_indices + 1]
        )
    )


def _intersection_vertices(
    reference: BoundingBox3D,
    prediction: BoundingBox3D,
) -> np.ndarray:
    normals, offsets = _combined_halfspaces(reference, prediction)
    candidates: list[np.ndarray] = []
    for corner in np.vstack((box_corners(reference), box_corners(prediction))):
        if _satisfies_halfspaces(corner, normals, offsets):
            candidates.append(corner)

    for indices in combinations(range(len(normals)), 3):
        plane_normals = normals[list(indices)]
        if abs(float(np.linalg.det(plane_normals))) < 1e-10:
            continue
        point = np.linalg.solve(plane_normals, offsets[list(indices)])
        if _satisfies_halfspaces(point, normals, offsets):
            candidates.append(point)
    return _unique_points(candidates)


def box_corners(box: BoundingBox3D) -> np.ndarray:
    """Return the eight corners of a box in color-camera coordinates."""
    half_extent = box.extent_m / 2.0
    signs = np.asarray(
        [
            (-1.0, -1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (1.0, -1.0, 1.0),
            (1.0, 1.0, -1.0),
            (1.0, 1.0, 1.0),
        ],
        dtype=np.float64,
    )
    local_corners = signs * half_extent
    return local_corners @ box.rotation_matrix_camera.T + box.center_m_camera


def _combined_halfspaces(
    reference: BoundingBox3D,
    prediction: BoundingBox3D,
) -> tuple[np.ndarray, np.ndarray]:
    reference_normals, reference_offsets = _box_halfspaces(reference)
    prediction_normals, prediction_offsets = _box_halfspaces(prediction)
    return (
        np.vstack((reference_normals, prediction_normals)),
        np.concatenate((reference_offsets, prediction_offsets)),
    )


def _box_halfspaces(box: BoundingBox3D) -> tuple[np.ndarray, np.ndarray]:
    normals: list[np.ndarray] = []
    offsets: list[float] = []
    for axis_index in range(3):
        axis = box.rotation_matrix_camera[:, axis_index]
        half_extent = float(box.extent_m[axis_index] / 2.0)
        normals.extend((axis, -axis))
        offsets.extend(
            (
                float(np.dot(axis, box.center_m_camera) + half_extent),
                float(np.dot(-axis, box.center_m_camera) + half_extent),
            )
        )
    return np.asarray(normals), np.asarray(offsets)


def _satisfies_halfspaces(
    point: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
) -> bool:
    return bool(np.all(normals @ point <= offsets + 1e-8))


def _unique_points(candidates: Sequence[np.ndarray]) -> np.ndarray:
    unique: list[np.ndarray] = []
    for candidate in candidates:
        if not any(np.linalg.norm(candidate - existing) <= 1e-8 for existing in unique):
            unique.append(candidate)
    if not unique:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(unique, dtype=np.float64)


def _convex_volume(points: np.ndarray) -> float:
    if len(points) < 4:
        return 0.0
    try:
        return float(ConvexHull(points).volume)
    except QhullError:
        return 0.0


def _group_by_frame(
    boxes: Sequence[BoundingBox3D],
) -> dict[int, tuple[BoundingBox3D, ...]]:
    groups: dict[int, list[BoundingBox3D]] = {}
    for box in boxes:
        groups.setdefault(box.frame_index, []).append(box)
    return {frame_index: tuple(group) for frame_index, group in groups.items()}


def _classes_match(
    reference: BoundingBox3D,
    prediction: BoundingBox3D,
    class_mode: ClassMode,
) -> bool:
    return class_mode == "agnostic" or reference.vehicle_class == prediction.vehicle_class


def _required_confidence(box: BoundingBox3D) -> float:
    if box.confidence is None:
        raise ComparisonInputError(
            f"Box {box.record_id} has no detection_confidence for mAP calculation."
        )
    return box.confidence


def _validate_iou_thresholds(iou_thresholds: Sequence[float]) -> None:
    if not iou_thresholds:
        raise ComparisonInputError("Provide at least one IoU threshold.")
    invalid_thresholds = [value for value in iou_thresholds if not 0.0 < value <= 1.0]
    if invalid_thresholds:
        raise ComparisonInputError(
            "IoU thresholds must be greater than zero and at most one: "
            f"{invalid_thresholds}"
        )


def _mean_metric_ap(metrics: Sequence[DetectionMetric]) -> float:
    if not metrics:
        return 0.0
    return float(np.mean([metric.average_precision for metric in metrics]))
