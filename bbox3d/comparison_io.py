"""Input validation and output serialization for 3D-box comparison."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np

from .comparison import BoundingBox3D, BoxAssignment, IoUMatch, MapResult
from .errors import ComparisonInputError


InputRole = Literal["reference", "radar"]
EXPECTED_CAMERA_FRAME = "realsense_color_camera"


@dataclass(frozen=True)
class LoadedBoxes:
    """Validated accepted boxes collected from one input path."""

    boxes: tuple[BoundingBox3D, ...]
    source_files: tuple[Path, ...]
    skipped_record_count: int


def load_boxes(input_path: Path, role: InputRole) -> LoadedBoxes:
    """Read accepted box records from a JSON, JSONL, or result directory."""
    source_files = _discover_result_files(input_path)
    boxes: list[BoundingBox3D] = []
    skipped_record_count = 0
    for source_file in source_files:
        for record_index, record in enumerate(_read_records(source_file)):
            if not _is_accepted(record):
                skipped_record_count += 1
                continue
            record_id = _record_id(role, source_file, record, record_index)
            if role == "reference":
                boxes.append(_parse_reference_box(record, record_id))
                continue
            boxes.append(_parse_radar_box(record, record_id))

    if boxes:
        return LoadedBoxes(
            boxes=tuple(boxes),
            source_files=source_files,
            skipped_record_count=skipped_record_count,
        )

    raise ComparisonInputError(
        f"No accepted {role} boxes were found under '{input_path}'."
    )


def write_comparison_outputs(
    output_directory: Path,
    assignment: BoxAssignment,
    map_result: MapResult,
    reference_load: LoadedBoxes,
    radar_load: LoadedBoxes,
    class_mode: str,
    iou_thresholds: Sequence[float],
) -> None:
    """Write machine-readable match details, tabular IoUs, and a summary."""
    output_directory.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_directory / "matches.jsonl", _match_records(assignment))
    _write_iou_csv(output_directory / "iou_report.csv", assignment)
    _write_json(
        output_directory / "comparison_summary.json",
        _summary_record(
            assignment,
            map_result,
            reference_load,
            radar_load,
            class_mode,
            iou_thresholds,
        ),
    )


def _discover_result_files(input_path: Path) -> tuple[Path, ...]:
    if input_path.is_file():
        return (input_path,)
    if not input_path.is_dir():
        raise ComparisonInputError(f"Comparison input does not exist: '{input_path}'.")

    jsonl_files = tuple(sorted(input_path.rglob("*.jsonl")))
    if jsonl_files:
        return jsonl_files
    ignored_names = {"config.json", "skipped.json", "audit.json"}
    json_files = tuple(
        path
        for path in sorted(input_path.rglob("*.json"))
        if path.name.lower() not in ignored_names
    )
    if json_files:
        return json_files
    raise ComparisonInputError(
        f"No .jsonl or result .json files were found under '{input_path}'."
    )


def _read_records(source_file: Path) -> Iterable[Mapping[str, Any]]:
    try:
        if source_file.suffix.lower() == ".jsonl":
            yield from _read_jsonl_records(source_file)
            return
        yield from _read_json_records(source_file)
    except OSError as error:
        raise ComparisonInputError(
            f"Could not read comparison input '{source_file}': {error}"
        ) from error


def _read_jsonl_records(source_file: Path) -> Iterable[Mapping[str, Any]]:
    with source_file.open("r", encoding="utf-8") as file_handle:
        for line_number, line in enumerate(file_handle, start=1):
            stripped_line = line.strip()
            if not stripped_line:
                continue
            try:
                record = json.loads(stripped_line)
            except json.JSONDecodeError as error:
                raise ComparisonInputError(
                    f"Invalid JSON on line {line_number} in '{source_file}': {error.msg}"
                ) from error
            yield _require_object(record, source_file, line_number)


def _read_json_records(source_file: Path) -> Iterable[Mapping[str, Any]]:
    with source_file.open("r", encoding="utf-8") as file_handle:
        try:
            document = json.load(file_handle)
        except json.JSONDecodeError as error:
            raise ComparisonInputError(
                f"Invalid JSON in '{source_file}': {error.msg}"
            ) from error

    records = document.get("records") if isinstance(document, dict) else document
    if isinstance(records, list):
        for record_index, record in enumerate(records):
            yield _require_object(record, source_file, record_index)
        return
    yield _require_object(document, source_file, 0)


def _parse_reference_box(record: Mapping[str, Any], record_id: str) -> BoundingBox3D:
    source = _require_object(record.get("source"), record_id, "source")
    return BoundingBox3D(
        source_name="reference",
        record_id=record_id,
        frame_index=_integer_value(source.get("frame_index"), record_id, "source.frame_index"),
        timestamp_us=_optional_integer_value(source.get("timestamp_us"), record_id, "source.timestamp_us"),
        vehicle_class=_string_value(record.get("vehicle_class"), record_id, "vehicle_class"),
        confidence=_optional_number(record.get("detection_confidence"), record_id, "detection_confidence"),
        center_m_camera=_vector_value(record.get("center_m_camera"), record_id, "center_m_camera"),
        extent_m=_extent_value(record.get("extent_m"), record_id),
        rotation_matrix_camera=_rotation_value(
            record.get("rotation_matrix_camera"),
            record_id,
            "rotation_matrix_camera",
        ),
    )


def _parse_radar_box(record: Mapping[str, Any], record_id: str) -> BoundingBox3D:
    coordinate_frame = _require_object(
        record.get("coordinate_frame"),
        record_id,
        "coordinate_frame",
    )
    frame_name = coordinate_frame.get("name")
    if frame_name != EXPECTED_CAMERA_FRAME:
        raise ComparisonInputError(
            f"Radar record {record_id} declares coordinate_frame.name={frame_name!r}. "
            f"Expected '{EXPECTED_CAMERA_FRAME}'. Transform the radar box into the "
            "RealSense color-camera frame before comparison."
        )

    return BoundingBox3D(
        source_name="radar",
        record_id=record_id,
        frame_index=_integer_value(record.get("frame_index"), record_id, "frame_index"),
        timestamp_us=_optional_integer_value(record.get("timestamp_us"), record_id, "timestamp_us"),
        vehicle_class=_string_value(record.get("vehicle_class"), record_id, "vehicle_class"),
        confidence=_optional_number(record.get("detection_confidence"), record_id, "detection_confidence"),
        center_m_camera=_vector_value(record.get("center_m_camera"), record_id, "center_m_camera"),
        extent_m=_extent_value(record.get("extent_m"), record_id),
        rotation_matrix_camera=_rotation_value(
            record.get("rotation_matrix_camera"),
            record_id,
            "rotation_matrix_camera",
        ),
    )


def _is_accepted(record: Mapping[str, Any]) -> bool:
    status = record.get("status")
    if status is None:
        quality = record.get("quality")
        status = quality.get("status") if isinstance(quality, dict) else None
    return status in (None, "accepted")


def _record_id(
    role: InputRole,
    source_file: Path,
    record: Mapping[str, Any],
    record_index: int,
) -> str:
    detection_index = record.get("detection_index", record_index)
    return f"{role}:{source_file.as_posix()}:{detection_index}:{record_index}"


def _require_object(value: object, record_id: str | Path, field_name: str) -> Mapping[str, Any]:
    if isinstance(value, dict):
        return value
    raise ComparisonInputError(
        f"Record '{record_id}' requires object field '{field_name}'."
    )


def _integer_value(value: object, record_id: str, field_name: str) -> int:
    if isinstance(value, bool):
        raise ComparisonInputError(f"Record {record_id} has invalid '{field_name}'.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ComparisonInputError(
            f"Record {record_id} requires integer field '{field_name}'."
        ) from error
    if parsed != value:
        raise ComparisonInputError(
            f"Record {record_id} requires integer field '{field_name}'."
        )
    return parsed


def _optional_integer_value(value: object, record_id: str, field_name: str) -> int | None:
    if value is None:
        return None
    return _integer_value(value, record_id, field_name)


def _string_value(value: object, record_id: str, field_name: str) -> str:
    if isinstance(value, str) and value.strip():
        return value
    raise ComparisonInputError(
        f"Record {record_id} requires non-empty string field '{field_name}'."
    )


def _optional_number(value: object, record_id: str, field_name: str) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ComparisonInputError(
            f"Record {record_id} has invalid numeric field '{field_name}'."
        ) from error
    if not np.isfinite(number):
        raise ComparisonInputError(
            f"Record {record_id} has non-finite field '{field_name}'."
        )
    return number


def _vector_value(value: object, record_id: str, field_name: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ComparisonInputError(
            f"Record {record_id} requires three finite values for '{field_name}'."
        ) from error
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ComparisonInputError(
            f"Record {record_id} requires three finite values for '{field_name}'."
        )
    return vector


def _extent_value(value: object, record_id: str) -> np.ndarray:
    extent = _vector_value(value, record_id, "extent_m")
    if np.any(extent <= 0.0):
        raise ComparisonInputError(
            f"Record {record_id} requires strictly positive 'extent_m' values."
        )
    return extent


def _rotation_value(value: object, record_id: str, field_name: str) -> np.ndarray:
    try:
        rotation = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ComparisonInputError(
            f"Record {record_id} requires a 3 by 3 '{field_name}' matrix."
        ) from error
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ComparisonInputError(
            f"Record {record_id} requires a finite 3 by 3 '{field_name}' matrix."
        )
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ComparisonInputError(
            f"Record {record_id} has non-orthonormal '{field_name}'."
        )
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ComparisonInputError(
            f"Record {record_id} has improper '{field_name}' with determinant not equal to one."
        )
    return rotation


def _match_records(assignment: BoxAssignment) -> Iterable[dict[str, Any]]:
    for match in assignment.matches:
        yield _matched_record(match)
    for reference in assignment.unmatched_references:
        yield {
            "match_status": "unmatched_reference",
            "reference": _box_record(reference),
            "radar": None,
            "iou_3d": 0.0,
        }
    for prediction in assignment.unmatched_predictions:
        yield {
            "match_status": "unmatched_radar",
            "reference": None,
            "radar": _box_record(prediction),
            "iou_3d": 0.0,
        }


def _matched_record(match: IoUMatch) -> dict[str, Any]:
    return {
        "match_status": "matched",
        "reference": _box_record(match.reference),
        "radar": _box_record(match.prediction),
        "iou_3d": match.iou_3d,
    }


def _box_record(box: BoundingBox3D) -> dict[str, Any]:
    return {
        "record_id": box.record_id,
        "frame_index": box.frame_index,
        "timestamp_us": box.timestamp_us,
        "vehicle_class": box.vehicle_class,
        "detection_confidence": box.confidence,
        "center_m_camera": box.center_m_camera.tolist(),
        "extent_m": box.extent_m.tolist(),
        "rotation_matrix_camera": box.rotation_matrix_camera.tolist(),
    }


def _write_jsonl(output_path: Path, records: Iterable[dict[str, Any]]) -> None:
    with output_path.open("w", encoding="utf-8", newline="\n") as file_handle:
        for record in records:
            file_handle.write(json.dumps(record, sort_keys=True))
            file_handle.write("\n")


def _write_iou_csv(output_path: Path, assignment: BoxAssignment) -> None:
    fieldnames = [
        "match_status",
        "frame_index",
        "reference_record_id",
        "radar_record_id",
        "reference_class",
        "radar_class",
        "radar_confidence",
        "iou_3d",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for match in assignment.matches:
            writer.writerow(_csv_match_row(match))
        for reference in assignment.unmatched_references:
            writer.writerow(_csv_unmatched_reference_row(reference))
        for prediction in assignment.unmatched_predictions:
            writer.writerow(_csv_unmatched_prediction_row(prediction))


def _csv_match_row(match: IoUMatch) -> dict[str, Any]:
    return {
        "match_status": "matched",
        "frame_index": match.reference.frame_index,
        "reference_record_id": match.reference.record_id,
        "radar_record_id": match.prediction.record_id,
        "reference_class": match.reference.vehicle_class,
        "radar_class": match.prediction.vehicle_class,
        "radar_confidence": match.prediction.confidence,
        "iou_3d": match.iou_3d,
    }


def _csv_unmatched_reference_row(reference: BoundingBox3D) -> dict[str, Any]:
    return {
        "match_status": "unmatched_reference",
        "frame_index": reference.frame_index,
        "reference_record_id": reference.record_id,
        "radar_record_id": "",
        "reference_class": reference.vehicle_class,
        "radar_class": "",
        "radar_confidence": "",
        "iou_3d": 0.0,
    }


def _csv_unmatched_prediction_row(prediction: BoundingBox3D) -> dict[str, Any]:
    return {
        "match_status": "unmatched_radar",
        "frame_index": prediction.frame_index,
        "reference_record_id": "",
        "radar_record_id": prediction.record_id,
        "reference_class": "",
        "radar_class": prediction.vehicle_class,
        "radar_confidence": prediction.confidence,
        "iou_3d": 0.0,
    }


def _summary_record(
    assignment: BoxAssignment,
    map_result: MapResult,
    reference_load: LoadedBoxes,
    radar_load: LoadedBoxes,
    class_mode: str,
    iou_thresholds: Sequence[float],
) -> dict[str, Any]:
    iou_values = [match.iou_3d for match in assignment.matches]
    return {
        "schema_version": "3d-box-comparison-v1",
        "coordinate_frame": EXPECTED_CAMERA_FRAME,
        "class_mode": class_mode,
        "iou_thresholds": list(iou_thresholds),
        "reference": _input_summary(reference_load),
        "radar": _input_summary(radar_load),
        "assignment": {
            "matched_pair_count": len(assignment.matches),
            "unmatched_reference_count": len(assignment.unmatched_references),
            "unmatched_radar_count": len(assignment.unmatched_predictions),
            "mean_iou_3d": float(np.mean(iou_values)) if iou_values else None,
            "median_iou_3d": float(np.median(iou_values)) if iou_values else None,
        },
        "map": _map_record(map_result),
    }


def _input_summary(loaded_boxes: LoadedBoxes) -> dict[str, Any]:
    return {
        "accepted_box_count": len(loaded_boxes.boxes),
        "skipped_record_count": loaded_boxes.skipped_record_count,
        "source_files": [str(path) for path in loaded_boxes.source_files],
        "frame_indexes": sorted({box.frame_index for box in loaded_boxes.boxes}),
    }


def _map_record(map_result: MapResult) -> dict[str, Any]:
    return {
        "available": map_result.available,
        "unavailable_reason": map_result.unavailable_reason,
        "mean_average_precision": map_result.mean_average_precision,
        "metrics_by_class": {
            vehicle_class: [_metric_record(metric) for metric in metrics]
            for vehicle_class, metrics in map_result.metrics_by_class.items()
        },
    }


def _metric_record(metric: Any) -> dict[str, Any]:
    return {
        "iou_threshold": metric.iou_threshold,
        "average_precision": metric.average_precision,
        "true_positive_count": metric.true_positive_count,
        "false_positive_count": metric.false_positive_count,
        "false_negative_count": metric.false_negative_count,
        "precision": metric.precision,
        "recall": metric.recall,
    }


def _write_json(output_path: Path, record: Mapping[str, Any]) -> None:
    with output_path.open("w", encoding="utf-8", newline="\n") as file_handle:
        json.dump(record, file_handle, indent=2, sort_keys=True)
        file_handle.write("\n")
