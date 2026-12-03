# RGB-D 3D Bounding Box Alignment Fix Guide (`bbox3d`)

This guide documents the root causes of 3D bounding-box misalignment on Intel RealSense RGB-D captures and provides the exact patches and full drop-in replacement files for `bbox3d/inference.py`, `bbox3d/obb.py`, and `bbox3d/pipeline.py`.

---

## 1. Root-Cause Summary

1. **YOLO Mask Letterbox Distortion (`bbox3d/inference.py`)**:
   - Ultralytics `result.boxes.xyxy` automatically removes letterbox padding and scales to the original image dimensions, which is why the 2D bounding boxes look accurate.
   - However, `result.masks.data` is returned at the padded letterbox tensor aspect ratio (e.g., `384x640`) unless `retina_masks=True` is passed to `predict()`. Stretching `result.masks.data` directly with `cv2.resize` onto `(image_width, image_height)` vertically shifts the segmentation mask, sampling road or background depth pixels instead of the vehicle.
2. **2D PCA Diagonal Bias on Partial Vehicle Shells (`bbox3d/obb.py`)**:
   - Standard covariance PCA (`np.linalg.eigh`) finds the axis of maximum variance rather than the edges of a bounding rectangle. On an L-shaped RGB-D shell (front bumper + side door) or a wide front bumper, the principal eigenvector points diagonally across the hypotenuse or sideways across the bumper ($30^\circ\text{–}90^\circ$ error).
   - **Fix**: Replace covariance PCA with a 2D Minimum-Area Bounding Rectangle / Rotating Calipers search (`0°` to `90°`) in the ground plane and align `forward_axis` with the longer horizontal edge.
3. **Symmetric Class-Prior Expansion Pushing Boxes Toward the Camera (`bbox3d/obb.py`)**:
   - When `--class-prior-mode complete` is used, expanding symmetrically around the visible front shell's center pushes half of the 4.6 m car length forward toward the camera into empty space.
   - **Fix**: Anchor the camera-facing near edges of the bounding box to the measured front surface and expand **away** from the camera origin `(0, 0, 0)` along the occluded viewing rays.
4. **Unremoved Ground Pixels & Unmasked Ground RANSAC (`bbox3d/pipeline.py` & `bbox3d/cloud.py`)**:
   - Road pixels inside the eroded mask around tires and bumpers were never stripped before DBSCAN clustering and OBB fitting (`ground_points_removed_from_vehicle_cloud: False`).
   - Additionally, whole-frame RANSAC included vehicle points and allowed planes tilted up to $60^\circ$ (`minimum_ground_normal_y_alignment = 0.50`).
   - **Fix**: Mask out detected vehicles during ground-plane RANSAC, tighten the ground normal alignment threshold to `0.85`, and filter out points within `4 cm` of the estimated ground plane before clustering the vehicle cloud.
5. **Aggressive Depth Cutoff & MAD Trimming (`generate_3d_boxes.py`, `bbox3d/models.py`, `bbox3d/depth.py`)**:
   - `depth_max_m = 3.00` slices off any vehicle or rear quarter panel beyond 3 meters.
   - In `bbox3d/depth.py`, `radius = max(0.02, mad_multiplier * 1.4826 * mad)` collapses to ~15–25 cm when most pixels lie on a flat front bumper, deleting the entire side of the car as an outlier.

---

## 2. Quick Edits for Supporting Files

Before replacing `inference.py`, `obb.py`, and `pipeline.py`, apply these small parameter and mask fixes to `generate_3d_boxes.py`, `bbox3d/models.py`, `bbox3d/depth.py`, and `bbox3d/cloud.py`.

### A. `generate_3d_boxes.py` & `bbox3d/models.py` (Update Default Depth & Ground Thresholds)
In **`generate_3d_boxes.py`** (lines 36, 55, 75) and **`bbox3d/models.py`** (`ProcessingSettings`), update the defaults:
```python
# In generate_3d_boxes.py:
parser.add_argument("--depth-max", type=float, default=8.00, help="Maximum depth in meters")
parser.add_argument("--max-depth-spread", type=float, default=5.00, help="Reject detections whose selected depth spread exceeds this many meters")
parser.add_argument("--minimum-ground-normal-y", type=float, default=0.85, help="Minimum positive camera-Y alignment for the dominant ground-plane normal")

# In bbox3d/models.py (ProcessingSettings):
depth_max_m: float = 8.00
max_depth_spread_m: float = 5.00
minimum_ground_normal_y_alignment: float = 0.85
```

### B. `bbox3d/depth.py` (Prevent MAD Filter From Slicing Off Vehicle Sides)
In **`bbox3d/depth.py`** (around line 49 inside `select_vehicle_depth`), increase the minimum MAD radius floor from `0.02` meters to `1.20` meters so flat bumper surfaces do not cause the side of the vehicle to be rejected:
```python
    if mad_multiplier is not None and initial_values.size:
        median = float(np.median(initial_values))
        mad = float(np.median(np.abs(initial_values - median)))
        # Ensure at least 1.20m radius around the median depth so vehicle length is preserved
        radius = max(1.20, mad_multiplier * 1.4826 * mad)
        before_mad_count = int(np.count_nonzero(valid_mask))
        valid_mask &= (depth_meters >= median - radius) & (depth_meters <= median + radius)
        mad_rejected_count = before_mad_count - int(np.count_nonzero(valid_mask))
        selection_method = f"{selection_method}_mad_filtered"
```

### C. `bbox3d/cloud.py` (Exclude Vehicle Masks From Ground-Plane RANSAC)
In **`bbox3d/cloud.py`**, allow `estimate_ground_plane` to accept an optional `exclusion_mask: np.ndarray | None = None` so vehicle bodies are excluded when fitting the road plane:
```python
def estimate_ground_plane(
    depth_units: np.ndarray,
    depth_scale_meters_per_unit: float,
    intrinsics: CameraIntrinsics,
    depth_min_m: float,
    depth_max_m: float,
    voxel_size_m: float,
    distance_threshold_m: float,
    iterations: int,
    minimum_normal_y_alignment: float,
    minimum_inlier_count: int,
    exclusion_mask: np.ndarray | None = None,
) -> GroundPlane:
    """Fit the dominant horizontal plane from the full aligned-depth frame."""
    if depth_units.shape != (intrinsics.height, intrinsics.width):
        raise GroundPlaneError("Ground-plane depth dimensions do not match color intrinsics")

    depth_meters = depth_units.astype(np.float32) * depth_scale_meters_per_unit
    valid_mask = (
        (depth_units > 0)
        & (depth_meters >= depth_min_m)
        & (depth_meters <= depth_max_m)
    )
    if exclusion_mask is not None and exclusion_mask.shape == valid_mask.shape:
        valid_mask &= ~exclusion_mask
    # ... (keep the rest of estimate_ground_plane unchanged)
```

---

## 3. Drop-In Replacement: `bbox3d/inference.py`

Replace the entire contents of **`bbox3d/inference.py`** with the following file. It enables `retina_masks=True` during Ultralytics inference so segmentation masks match the exact native RealSense RGB-D geometry without letterbox padding distortion, and includes a safe fallback if any model returns non-native mask dimensions.

```python
"""YOLO vehicle-segmentation adapter."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from bbox3d.errors import BBox3DError, OptionalDependencyError
from bbox3d.models import VehicleDetection


class VehicleSegmenter:
    """Load a YOLO model and return only allowed vehicle detections."""

    def __init__(
        self,
        model_path: Path,
        class_allowlist: tuple[str, ...],
        confidence_threshold: float,
    ) -> None:
        requested_model = str(model_path).strip()
        candidate_path = Path(requested_model).expanduser()
        if candidate_path.is_file():
            self.model_path: Path | None = candidate_path.resolve()
            model_argument = str(self.model_path)
        elif (
            candidate_path.name == requested_model
            and candidate_path.suffix.lower() == ".pt"
        ):
            self.model_path = None
            model_argument = requested_model
        else:
            raise BBox3DError(
                f"Model checkpoint path does not exist: '{candidate_path}'. "
                "Pass an existing local checkpoint path or a bare Ultralytics "
                "checkpoint name such as 'yolo26n-seg.pt'."
            )
        self.class_allowlist = frozenset(name.lower() for name in class_allowlist)
        self.confidence_threshold = confidence_threshold
        try:
            import ultralytics
            from ultralytics import YOLO
        except ImportError as error:
            raise OptionalDependencyError(
                "Ultralytics is required for model inference; install "
                "requirements-bbox3d.txt"
            ) from error
        try:
            self._model = YOLO(model_argument)
        except Exception as error:
            raise BBox3DError(
                f"Unable to load vehicle model '{model_argument}': {error}"
            ) from error
        self._ultralytics_version = getattr(ultralytics, "__version__", "unknown")
        resolved_weight_path = _resolve_loaded_weight_path(self._model, self.model_path)
        self.model_metadata = {
            "requested": model_argument,
            "path": str(resolved_weight_path) if resolved_weight_path is not None else model_argument,
            "sha256": _file_sha256(resolved_weight_path) if resolved_weight_path is not None else None,
            "ultralytics_version": self._ultralytics_version,
        }

    def predict(self, rgb_bgr: np.ndarray) -> tuple[VehicleDetection, ...]:
        """Run inference and return accepted instance masks at exact source resolution."""
        if rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
            raise BBox3DError("Inference expects a three-channel BGR image")
        try:
            predictions = self._model.predict(
                source=rgb_bgr,
                conf=self.confidence_threshold,
                retina_masks=True,
                verbose=False,
            )
        except Exception as error:
            raise BBox3DError(f"YOLO inference failed: {error}") from error
        if not predictions:
            return ()

        result = predictions[0]
        if result.boxes is None or len(result.boxes) == 0:
            return ()

        names = result.names
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        confidences = result.boxes.conf.detach().cpu().numpy().astype(float)
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        mask_data = None
        if result.masks is not None and result.masks.data is not None:
            mask_data = result.masks.data.detach().cpu().numpy()

        image_height, image_width = rgb_bgr.shape[:2]
        accepted: list[VehicleDetection] = []
        for prediction_index, (class_id, confidence, raw_box) in enumerate(
            zip(classes, confidences, boxes, strict=True)
        ):
            if not np.isfinite(confidence) or not np.all(np.isfinite(raw_box)):
                continue
            vehicle_class = _class_name(names, int(class_id))
            if vehicle_class not in self.class_allowlist:
                continue
            if float(confidence) < self.confidence_threshold:
                continue
            bbox = _clip_box(raw_box, image_width, image_height)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue

            instance_mask = None
            mask_source = "bounding_box_depth_fallback"
            if mask_data is not None and prediction_index < len(mask_data):
                raw_mask = mask_data[prediction_index]
                if raw_mask.shape == (image_height, image_width):
                    instance_mask = raw_mask > 0.5
                else:
                    try:
                        import cv2
                    except ImportError as error:
                        raise OptionalDependencyError(
                            "OpenCV is required to resize predicted masks; install "
                            "requirements-bbox3d.txt"
                        ) from error
                    try:
                        resized_mask = cv2.resize(
                            raw_mask.astype(np.float32),
                            (image_width, image_height),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    except Exception as error:
                        raise BBox3DError(
                            f"Unable to resize instance mask {prediction_index} to "
                            f"{image_width}x{image_height}: {error}"
                        ) from error
                    instance_mask = resized_mask > 0.5

                # Clip mask strictly to the unpadded 2D bounding box to prevent stray spillover
                box_clip = np.zeros((image_height, image_width), dtype=bool)
                box_clip[bbox[1] : bbox[3], bbox[0] : bbox[2]] = True
                instance_mask = instance_mask & box_clip
                mask_source = "instance_segmentation"

            accepted.append(
                VehicleDetection(
                    detection_id=len(accepted),
                    vehicle_class=vehicle_class,
                    confidence=float(confidence),
                    bbox_xyxy=bbox,
                    mask=instance_mask,
                    mask_source=mask_source,
                )
            )
        return tuple(accepted)


def _class_name(names: Any, class_id: int) -> str:
    try:
        name = names[class_id]
    except (KeyError, IndexError, TypeError) as error:
        raise BBox3DError(f"Model returned unknown class id {class_id}") from error
    return str(name).strip().lower()


def _clip_box(
    box: np.ndarray,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(value) for value in box)
    return (
        max(0, int(np.floor(x1))),
        max(0, int(np.floor(y1))),
        min(image_width, int(np.ceil(x2))),
        min(image_height, int(np.ceil(y2))),
    )


def _file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_loaded_weight_path(model: Any, local_path: Path | None) -> Path | None:
    """Find the checkpoint path reported by Ultralytics after model loading."""
    if local_path is not None:
        return local_path
    candidate_paths = (
        getattr(model, "ckpt_path", None),
        getattr(getattr(model, "model", None), "pt_path", None),
    )
    for candidate in candidate_paths:
        if not candidate:
            continue
        candidate_path = Path(candidate).expanduser()
        if candidate_path.is_file():
            return candidate_path.resolve()
    return None
```

---

## 4. Drop-In Replacement: `bbox3d/obb.py`

Replace the entire contents of **`bbox3d/obb.py`** with the following file. It replaces the diagonal-biased 2D covariance PCA with a **2D Rotating Calipers / Minimum-Area Bounding Rectangle** orientation search on the ground plane, ensures the vehicle's `forward_axis` aligns with the longer horizontal dimension, and anchors the camera-facing near surface when expanding with class priors (`--class-prior-mode complete`).

```python
"""Robust oriented-box fitting and result quality checks."""

from __future__ import annotations

import numpy as np

from bbox3d.errors import OptionalDependencyError
from bbox3d.models import GroundPlane, OrientedBox

CLASS_MAX_EXTENTS_M: dict[str, tuple[float, float, float]] = {
    "car": (8.0, 3.5, 3.0),
    "truck": (20.0, 6.0, 5.0),
    "bus": (20.0, 5.0, 4.5),
    "motorcycle": (4.0, 2.5, 2.5),
}

CLASS_REFERENCE_EXTENTS_M: dict[str, tuple[float, float, float]] = {
    "car": (4.6, 1.85, 1.55),
    "truck": (8.0, 2.50, 3.20),
    "bus": (12.0, 2.55, 3.40),
    "motorcycle": (2.20, 0.80, 1.30),
}


def fit_ground_aligned_obb(
    points: np.ndarray,
    ground_plane: GroundPlane,
    lower_percentile: float,
    upper_percentile: float,
    orientation_percentile: float,
    ground_anchor_max_gap_m: float,
    vehicle_class: str,
    class_prior_mode: str,
) -> OrientedBox:
    """Fit an upright OBB from robust point quantiles and an optional size prior."""
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("OBB fitting expects an N by 3 point array")
    if points.shape[0] < 4:
        raise ValueError("At least four points are required to fit an OBB")
    _validate_percentiles(lower_percentile, upper_percentile, orientation_percentile)
    if ground_anchor_max_gap_m < 0:
        raise ValueError("Ground-anchor maximum gap cannot be negative")
    if class_prior_mode not in {"observed", "complete"}:
        raise ValueError("Class-prior mode must be 'observed' or 'complete'")
    try:
        from scipy.spatial.transform import Rotation
    except ImportError as error:
        raise OptionalDependencyError(
            "SciPy is required for ground-aligned OBB fitting; install "
            "requirements-bbox3d.txt"
        ) from error

    vertical_axis = _normalized_vertical_axis(ground_plane.vertical_axis_camera)
    forward_axis = _horizontal_principal_axis(
        points,
        vertical_axis,
        orientation_percentile,
        lower_percentile,
        upper_percentile,
    )
    lateral_axis = np.cross(vertical_axis, forward_axis)
    lateral_norm = float(np.linalg.norm(lateral_axis))
    if lateral_norm < 1e-9:
        raise ValueError("Degenerate lateral axis during OBB construction")
    lateral_axis /= lateral_norm

    rotation_matrix = np.column_stack((forward_axis, lateral_axis, vertical_axis))
    local_points = points @ rotation_matrix
    local_minimum = np.percentile(local_points, lower_percentile, axis=0)
    local_maximum = np.percentile(local_points, upper_percentile, axis=0)

    # Ensure axis 0 (forward_axis) corresponds to the longer observed horizontal extent
    observed_extents = local_maximum - local_minimum
    if observed_extents[1] > observed_extents[0]:
        forward_axis, lateral_axis = lateral_axis, -forward_axis
        camera_forward = np.array((0.0, 0.0, 1.0), dtype=np.float64)
        if float(np.dot(forward_axis, camera_forward)) < 0:
            forward_axis = -forward_axis
            lateral_axis = -lateral_axis
        rotation_matrix = np.column_stack((forward_axis, lateral_axis, vertical_axis))
        local_points = points @ rotation_matrix
        local_minimum = np.percentile(local_points, lower_percentile, axis=0)
        local_maximum = np.percentile(local_points, upper_percentile, axis=0)

    local_maximum, ground_anchored = anchor_box_to_ground(
        local_maximum,
        ground_plane,
        ground_anchor_max_gap_m,
    )
    local_minimum, local_maximum, class_prior_applied = apply_class_size_prior(
        local_minimum,
        local_maximum,
        rotation_matrix,
        vehicle_class,
        class_prior_mode,
    )
    local_center = (local_minimum + local_maximum) / 2.0
    center = rotation_matrix @ local_center
    extent = local_maximum - local_minimum
    rotation = Rotation.from_matrix(rotation_matrix)
    quaternion = rotation.as_quat()
    euler_yaw_pitch_roll = rotation.as_euler("ZYX", degrees=True)
    return OrientedBox(
        center_m_camera=tuple(float(value) for value in center),
        extent_m=tuple(float(value) for value in extent),
        rotation_matrix_camera=tuple(
            tuple(float(value) for value in row) for row in rotation_matrix
        ),
        quaternion_xyzw_camera=tuple(float(value) for value in quaternion),
        euler_zyx_deg=tuple(float(value) for value in euler_yaw_pitch_roll),
        ground_anchored=ground_anchored,
        class_prior_applied=class_prior_applied,
    )


def _normalized_vertical_axis(axis: tuple[float, float, float]) -> np.ndarray:
    vertical_axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(vertical_axis))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Ground-plane vertical axis is invalid")
    return vertical_axis / norm


def _horizontal_principal_axis(
    points: np.ndarray,
    vertical_axis: np.ndarray,
    orientation_percentile: float,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> np.ndarray:
    """Find the ground-plane box orientation via minimum-area bounding rectangle search."""
    point_offsets = points - np.median(points, axis=0)
    horizontal_offsets = point_offsets - np.outer(point_offsets @ vertical_axis, vertical_axis)
    radial_distances = np.linalg.norm(horizontal_offsets, axis=1)
    maximum_distance = float(np.percentile(radial_distances, orientation_percentile))
    inlier_offsets = horizontal_offsets[radial_distances <= maximum_distance]
    if inlier_offsets.shape[0] < 3:
        inlier_offsets = horizontal_offsets

    # Construct an orthonormal 2D basis (u_axis, v_axis) on the ground plane
    ref_axis = np.array((1.0, 0.0, 0.0), dtype=np.float64)
    if abs(float(np.dot(ref_axis, vertical_axis))) > 0.9:
        ref_axis = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    u_axis = ref_axis - np.dot(ref_axis, vertical_axis) * vertical_axis
    u_norm = float(np.linalg.norm(u_axis))
    if not np.isfinite(u_norm) or u_norm < 1e-9:
        raise ValueError("Vehicle points do not define a horizontal orientation")
    u_axis /= u_norm
    v_axis = np.cross(vertical_axis, u_axis)

    pts_2d = np.column_stack((inlier_offsets @ u_axis, inlier_offsets @ v_axis))
    if np.linalg.norm(np.ptp(pts_2d, axis=0)) < 1e-6:
        raise ValueError("Vehicle points do not define a horizontal orientation")

    # Search 180 candidate angles in [0, pi/2) to find the tightest bounding rectangle
    angles = np.linspace(0.0, np.pi / 2.0, 180, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    proj_x = np.outer(cos_a, pts_2d[:, 0]) + np.outer(sin_a, pts_2d[:, 1])
    proj_y = -np.outer(sin_a, pts_2d[:, 0]) + np.outer(cos_a, pts_2d[:, 1])

    low_q = max(0.0, min(lower_percentile, 10.0))
    high_q = min(100.0, max(upper_percentile, 90.0))
    span_x = np.percentile(proj_x, high_q, axis=1) - np.percentile(proj_x, low_q, axis=1)
    span_y = np.percentile(proj_y, high_q, axis=1) - np.percentile(proj_y, low_q, axis=1)

    areas = np.maximum(span_x, 0.05) * np.maximum(span_y, 0.05)
    best_idx = int(np.argmin(areas))
    best_angle = float(angles[best_idx])

    if span_y[best_idx] > span_x[best_idx]:
        best_angle += np.pi / 2.0

    forward_axis = np.cos(best_angle) * u_axis + np.sin(best_angle) * v_axis
    forward_axis -= np.dot(forward_axis, vertical_axis) * vertical_axis
    norm = float(np.linalg.norm(forward_axis))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Vehicle points do not define a horizontal orientation")
    forward_axis /= norm

    camera_forward = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    if float(np.dot(forward_axis, camera_forward)) < 0:
        forward_axis = -forward_axis
    return forward_axis


def _validate_percentiles(
    lower_percentile: float,
    upper_percentile: float,
    orientation_percentile: float,
) -> None:
    if not 0 <= lower_percentile < upper_percentile <= 100:
        raise ValueError("OBB extent percentiles must satisfy 0 <= lower < upper <= 100")
    if not 50 < orientation_percentile <= 100:
        raise ValueError("OBB orientation percentile must be greater than 50 and at most 100")


def anchor_box_to_ground(
    local_maximum: np.ndarray,
    ground_plane: GroundPlane,
    maximum_gap_m: float,
) -> tuple[np.ndarray, bool]:
    """Align the downward local box face to nearby measured ground."""
    if maximum_gap_m == 0:
        return local_maximum, False
    ground_coordinate = -ground_plane.offset_m
    observed_bottom = float(local_maximum[2])
    if abs(ground_coordinate - observed_bottom) > maximum_gap_m:
        return local_maximum, False
    anchored_maximum = local_maximum.copy()
    anchored_maximum[2] = ground_coordinate
    return anchored_maximum, True


def apply_class_size_prior(
    local_minimum: np.ndarray,
    local_maximum: np.ndarray,
    rotation_matrix: np.ndarray,
    vehicle_class: str,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Expand an observed box away from the camera while anchoring the visible front shell."""
    if mode == "observed":
        return local_minimum, local_maximum, False
    reference_extent = CLASS_REFERENCE_EXTENTS_M.get(vehicle_class)
    if reference_extent is None:
        return local_minimum, local_maximum, False

    current_extent = local_maximum - local_minimum
    completed_extent = np.maximum(current_extent, np.asarray(reference_extent, dtype=np.float64))
    completed_minimum = local_minimum.copy()
    completed_maximum = local_maximum.copy()

    # Anchor the near face (closest to camera origin [0,0,0]) and expand away from the camera
    observed_local_center = (local_minimum + local_maximum) / 2.0
    observed_camera_center = rotation_matrix @ observed_local_center
    for axis_index in (0, 1):
        axis_camera = rotation_matrix[:, axis_index]
        if float(np.dot(axis_camera, observed_camera_center)) >= 0.0:
            completed_maximum[axis_index] = (
                completed_minimum[axis_index] + completed_extent[axis_index]
            )
        else:
            completed_minimum[axis_index] = (
                completed_maximum[axis_index] - completed_extent[axis_index]
            )

    # Expand vertical height upward (negative local Z) from the ground-anchored bottom
    completed_minimum[2] = completed_maximum[2] - completed_extent[2]
    return completed_minimum, completed_maximum, True


def evaluate_box_quality(
    box: OrientedBox,
    vehicle_class: str,
    point_count: int,
    minimum_point_count: int,
    depth_spread_m: float | None,
    max_depth_spread_m: float,
) -> tuple[str, tuple[str, ...]]:
    """Return accepted/rejected status and explicit geometry rejection reasons."""
    reasons: list[str] = []
    if point_count < minimum_point_count:
        reasons.append("too_few_points")
    extents = sorted((float(value) for value in box.extent_m), reverse=True)
    if any(not np.isfinite(value) or value < 0.03 for value in extents):
        reasons.append("degenerate_extent")
    class_limits = CLASS_MAX_EXTENTS_M.get(vehicle_class)
    if class_limits is not None and any(
        measured > maximum for measured, maximum in zip(extents, class_limits, strict=True)
    ):
        reasons.append("implausible_class_extent")
    if depth_spread_m is not None and depth_spread_m > max_depth_spread_m:
        reasons.append("excessive_depth_spread")
    return ("accepted" if not reasons else "rejected", tuple(reasons))


def box_corners_camera(box: OrientedBox) -> np.ndarray:
    """Return the eight oriented-box corners in camera coordinates."""
    center = np.asarray(box.center_m_camera, dtype=np.float64)
    extents = np.asarray(box.extent_m, dtype=np.float64)
    rotation = np.asarray(box.rotation_matrix_camera, dtype=np.float64)
    local_corners = np.asarray(
        [
            (x * extents[0] / 2, y * extents[1] / 2, z * extents[2] / 2)
            for x in (-1.0, 1.0)
            for y in (-1.0, 1.0)
            for z in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    return local_corners @ rotation.T + center
```

---

## 5. Drop-In Replacement: `bbox3d/pipeline.py`

Replace the entire contents of **`bbox3d/pipeline.py`** with the following file. It builds a combined union mask of all detected vehicles to exclude them during ground-plane RANSAC (if `estimate_ground_plane` supports `exclusion_mask`, with automatic fallback if not), and strips road/ground-plane inliers (`> 4 cm` clearance above the road plane) from each vehicle's deprojected 3D point cloud before running DBSCAN clustering and OBB fitting.

```python
"""Capture-level processing orchestration and dataset audit."""

from __future__ import annotations

import inspect
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from bbox3d.cloud import clean_vehicle_cloud, deproject_masked_depth, estimate_ground_plane
from bbox3d.dataset import CaptureReader, discover_capture_directories, select_frame_pairs
from bbox3d.depth import create_detection_mask, select_vehicle_depth
from bbox3d.errors import (
    BBox3DError,
    DatasetError,
    GroundPlaneError,
    OptionalDependencyError,
)
from bbox3d.fusion import TemporalCloudFuser
from bbox3d.inference import VehicleSegmenter
from bbox3d.io import (
    draw_detection_overlay,
    ensure_output_config,
    write_detection_artifacts,
    write_json,
    write_jsonl,
)
from bbox3d.models import (
    CaptureCalibration,
    DepthSelection,
    DetectionResult,
    FramePair,
    FusionDiagnostics,
    GroundPlane,
    OrientedBox,
    ProcessingSettings,
    VehicleDetection,
)
from bbox3d.obb import CLASS_MAX_EXTENTS_M, evaluate_box_quality, fit_ground_aligned_obb
from bbox3d.poses import CameraPoseMap

LOGGER = logging.getLogger(__name__)
GROUND_CLEARANCE_THRESHOLD_M = 0.04


def run_dataset(
    input_path: Path,
    settings: ProcessingSettings,
    model_path: Path | None,
    save_clouds: bool,
    audit_only: bool,
    frame_index: int | None = None,
    camera_poses: CameraPoseMap | None = None,
) -> tuple[int, int]:
    """Process each selected capture or write a read-only dataset audit."""
    capture_directories = discover_capture_directories(input_path)
    segmenter = None if audit_only else _load_segmenter(model_path, settings)
    accepted_count = 0
    rejected_count = 0
    for capture_path in capture_directories:
        if audit_only:
            audit_capture(capture_path, frame_index)
            continue
        if segmenter is None:
            raise BBox3DError("Model adapter was not initialized")
        accepted, rejected = process_capture(
            capture_path,
            segmenter,
            settings,
            save_clouds,
            frame_index,
            camera_poses,
        )
        accepted_count += accepted
        rejected_count += rejected
    return accepted_count, rejected_count


def audit_capture(capture_path: Path, frame_index: int | None = None) -> None:
    """Write frame-pair dimensions, depth coverage, and skipped-pair reasons."""
    reader = CaptureReader(capture_path)
    calibration = reader.load_calibration()
    discovery = select_frame_pairs(reader.discover_frame_pairs(), frame_index)
    frame_audits: list[dict[str, Any]] = []
    skipped = list(discovery.skipped)
    for pair in discovery.pairs:
        try:
            audit = reader.audit_frame(pair, calibration)
        except DatasetError as error:
            skipped.append(f"{pair.rgb_path.name}: {error}")
            continue
        frame_audits.append(
            {
                "frame_index": audit.frame_index,
                "timestamp_us": audit.timestamp_us,
                "rgb_size": list(audit.rgb_size),
                "aligned_depth_size": list(audit.depth_size),
                "aligned_depth_dtype": audit.depth_dtype,
                "valid_depth_fraction": audit.valid_depth_fraction,
            }
        )
    write_json(
        _frame_output_directory(capture_path, frame_index)
        / ("audit.json" if frame_index is None else f"audit_frame_{frame_index:06d}.json"),
        {
            "capture_id": reader.capture_id,
            "depth_scale_meters_per_unit": calibration.depth_scale_meters_per_unit,
            "color_intrinsics": asdict(calibration.color_intrinsics),
            "frames": frame_audits,
            "skipped": skipped,
        },
    )
    LOGGER.info(
        "%s: audited %d frame pairs, skipped %d",
        reader.capture_id,
        len(frame_audits),
        len(skipped),
    )


def process_capture(
    capture_path: Path,
    segmenter: VehicleSegmenter,
    settings: ProcessingSettings,
    save_clouds: bool,
    frame_index: int | None = None,
    camera_poses: CameraPoseMap | None = None,
) -> tuple[int, int]:
    """Run detection, depth selection, cloud cleanup, and OBB fitting per frame."""
    reader = CaptureReader(capture_path)
    calibration = reader.load_calibration()
    discovery = select_frame_pairs(reader.discover_frame_pairs(), frame_index)
    output_directory = _frame_output_directory(capture_path, frame_index)
    configuration = _capture_configuration(
        settings,
        segmenter.model_metadata,
        save_clouds,
        calibration,
        camera_poses,
    )
    ensure_output_config(output_directory, configuration)
    result_records: list[dict[str, Any]] = []
    skipped = list(discovery.skipped)
    accepted_count = 0
    rejected_count = 0
    temporal_fuser = _create_temporal_fuser(settings, camera_poses)

    for pair in discovery.pairs:
        try:
            frame = reader.load_frame(pair, calibration)
            detections = segmenter.predict(frame.rgb_bgr)
        except (DatasetError, BBox3DError) as error:
            skipped.append(f"{pair.rgb_path.name}: {error}")
            LOGGER.warning("%s: skipped frame: %s", reader.capture_id, error)
            continue

        vehicle_union_mask = _build_vehicle_union_mask(
            detections,
            calibration.color_intrinsics.width,
            calibration.color_intrinsics.height,
        )
        try:
            ground_plane = _estimate_frame_ground_plane(
                frame.aligned_depth_units,
                calibration,
                settings,
                vehicle_union_mask,
            )
            ground_plane_error = None
        except (GroundPlaneError, OptionalDependencyError) as error:
            ground_plane = None
            ground_plane_error = str(error)
            LOGGER.warning(
                "%s frame %06d: ground alignment unavailable: %s",
                reader.capture_id,
                pair.frame_index,
                error,
            )

        frame_directory = output_directory / "frames" / (
            f"{pair.frame_index:06d}_{pair.timestamp_suffix}"
        )
        frame_directory.mkdir(parents=True, exist_ok=True)
        frame_boxes: dict[int, OrientedBox] = {}
        frame_statuses: dict[int, str] = {}
        for detection in detections:
            result, selection, points, filtered_points, fitted_points, fitted_box = _process_detection(
                reader.capture_id,
                pair,
                detection,
                frame.aligned_depth_units,
                calibration,
                settings,
                segmenter.model_metadata,
                ground_plane,
                ground_plane_error,
                temporal_fuser,
            )
            detection_directory = frame_directory / f"detection_{detection.detection_id:03d}"
            write_detection_artifacts(
                detection_directory,
                detection,
                selection,
                result,
                filtered_points,
                save_clouds,
                fitted_points if result.temporal_fusion_enabled else None,
            )
            if fitted_box is not None:
                frame_boxes[detection.detection_id] = fitted_box
            frame_statuses[detection.detection_id] = result.status
            result_records.append(result.to_record())
            if result.status == "accepted":
                accepted_count += 1
            else:
                rejected_count += 1

        overlay = draw_detection_overlay(
            frame.rgb_bgr,
            detections,
            frame_boxes,
            frame_statuses,
            calibration.color_intrinsics,
        )
        _write_overlay(frame_directory / "overlay.png", overlay)

    write_jsonl(output_directory / "results.jsonl", result_records)
    write_json(output_directory / "skipped.json", {"skipped": skipped})
    LOGGER.info(
        "%s: accepted %d vehicle boxes, rejected %d, skipped %d frame pairs",
        reader.capture_id,
        accepted_count,
        rejected_count,
        len(skipped),
    )
    return accepted_count, rejected_count


def _process_detection(
    capture_id: str,
    pair: FramePair,
    detection: VehicleDetection,
    depth_units: np.ndarray,
    calibration: CaptureCalibration,
    settings: ProcessingSettings,
    model_metadata: dict[str, Any],
    ground_plane: GroundPlane | None,
    ground_plane_error: str | None,
    temporal_fuser: TemporalCloudFuser | None,
) -> tuple[
    DetectionResult,
    DepthSelection,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    OrientedBox | None,
]:
    """Build one auditable detection record, preserving failures as rejections."""
    result = DetectionResult(
        capture_id=capture_id,
        source_rgb=_capture_relative_path(pair.rgb_path, capture_id),
        source_aligned_depth=_capture_relative_path(pair.aligned_depth_path, capture_id),
        calibration=asdict(calibration),
        model_metadata=model_metadata,
        timestamp_us=pair.timestamp_us,
        frame_index=pair.frame_index,
        detection_id=detection.detection_id,
        vehicle_class=detection.vehicle_class,
        detection_confidence=detection.confidence,
        bbox_xyxy=detection.bbox_xyxy,
        mask_source=detection.mask_source,
    )
    selection = select_vehicle_depth(
        depth_units,
        detection,
        calibration.depth_scale_meters_per_unit,
        settings.depth_min_m,
        settings.depth_max_m,
        settings.mad_multiplier,
        settings.mask_erosion_pixels,
        settings.depth_discontinuity_threshold_m,
        settings.depth_discontinuity_min_neighbors,
    )
    result.valid_depth_fraction = selection.valid_depth_fraction
    result.depth_median_m = selection.depth_median_m
    result.depth_mad_m = selection.depth_mad_m
    result.depth_spread_m = selection.depth_spread_m
    result.selected_pixel_count = selection.selected_pixel_count
    result.source_mask_pixel_count = selection.source_mask_pixel_count
    result.sampling_mask_pixel_count = selection.sampling_mask_pixel_count
    result.mask_erosion_removed_pixel_count = selection.mask_erosion_removed_pixel_count
    result.depth_discontinuity_rejected_pixel_count = selection.depth_discontinuity_rejected_pixel_count
    result.mad_rejected_pixel_count = selection.mad_rejected_pixel_count
    result.depth_selection_method = selection.selection_method
    result.obb_extent_percentiles = (
        settings.obb_lower_percentile,
        settings.obb_upper_percentile,
    )
    result.class_prior_mode = settings.class_prior_mode
    _record_ground_plane(result, ground_plane)

    points = deproject_masked_depth(
        selection.depth_meters,
        selection.valid_mask,
        calibration.color_intrinsics,
    )
    if ground_plane is not None and points.shape[0] > 0:
        points = _remove_ground_points_from_vehicle_cloud(
            points,
            ground_plane,
            settings.minimum_point_count,
        )

    try:
        filtered_points, cloud_diagnostics = clean_vehicle_cloud(
            points,
            settings.voxel_size_m,
            settings.outlier_neighbors,
            settings.outlier_std_ratio,
            settings.component_radius_m,
            settings.component_min_points,
            settings.minimum_point_count,
        )
    except Exception as error:
        result.rejection_reasons.append(f"cloud_processing_error: {error}")
        result.point_count_before_filter = int(points.shape[0])
        return result, selection, points, points, points, None

    result.point_count_before_filter = cloud_diagnostics.input_point_count
    result.point_count_after_voxel = cloud_diagnostics.after_voxel_point_count
    result.point_count_after_statistical_outlier = (
        cloud_diagnostics.after_statistical_outlier_point_count
    )
    result.point_count_after_connected_component = (
        cloud_diagnostics.after_connected_component_point_count
    )
    result.connected_component_count = cloud_diagnostics.connected_component_count
    result.point_count_after_filter = cloud_diagnostics.output_point_count
    if cloud_diagnostics.rejection_reason is not None:
        result.rejection_reasons.append(cloud_diagnostics.rejection_reason)
        return result, selection, points, filtered_points, filtered_points, None

    if ground_plane_error is not None:
        result.rejection_reasons.append(f"ground_plane_error: {ground_plane_error}")
        return result, selection, points, filtered_points, filtered_points, None
    if ground_plane is None:
        result.rejection_reasons.append("ground_plane_error: unavailable")
        return result, selection, points, filtered_points, filtered_points, None

    fitted_points = filtered_points
    if temporal_fuser is not None:
        try:
            fitted_points, fusion_diagnostics = temporal_fuser.fuse(
                pair.frame_index,
                detection,
                filtered_points,
            )
        except Exception as error:
            result.rejection_reasons.append(f"temporal_fusion_error: {error}")
            return result, selection, points, filtered_points, filtered_points, None
        _record_temporal_fusion(result, fusion_diagnostics)
        if fitted_points.shape[0] < settings.minimum_point_count:
            result.rejection_reasons.append("too_few_points_after_temporal_fusion")
            return result, selection, points, filtered_points, fitted_points, None

    try:
        fitted_box = fit_ground_aligned_obb(
            fitted_points,
            ground_plane,
            settings.obb_lower_percentile,
            settings.obb_upper_percentile,
            settings.obb_orientation_percentile,
            settings.ground_anchor_max_gap_m,
            detection.vehicle_class,
            settings.class_prior_mode,
        )
    except Exception as error:
        result.rejection_reasons.append(f"obb_fit_error: {error}")
        return result, selection, points, filtered_points, fitted_points, None

    result.center_m_camera = fitted_box.center_m_camera
    result.extent_m = fitted_box.extent_m
    result.rotation_matrix_camera = fitted_box.rotation_matrix_camera
    result.quaternion_xyzw_camera = fitted_box.quaternion_xyzw_camera
    result.euler_zyx_deg = fitted_box.euler_zyx_deg
    result.ground_anchored = fitted_box.ground_anchored
    result.class_prior_applied = fitted_box.class_prior_applied
    result.status, quality_reasons = evaluate_box_quality(
        fitted_box,
        detection.vehicle_class,
        int(fitted_points.shape[0]),
        settings.minimum_point_count,
        selection.depth_spread_m,
        settings.max_depth_spread_m,
    )
    result.rejection_reasons.extend(quality_reasons)
    return result, selection, points, filtered_points, fitted_points, fitted_box


def _build_vehicle_union_mask(
    detections: tuple[VehicleDetection, ...],
    image_width: int,
    image_height: int,
) -> np.ndarray | None:
    """Create a union mask of all vehicle detections to exclude from ground RANSAC."""
    if not detections:
        return None
    union_mask = np.zeros((image_height, image_width), dtype=bool)
    for detection in detections:
        union_mask |= create_detection_mask(detection, image_width, image_height)
    return union_mask


def _estimate_frame_ground_plane(
    depth_units: np.ndarray,
    calibration: CaptureCalibration,
    settings: ProcessingSettings,
    vehicle_union_mask: np.ndarray | None,
) -> GroundPlane:
    """Estimate ground plane while excluding vehicle pixels when supported by cloud.py."""
    supports_exclusion = "exclusion_mask" in inspect.signature(estimate_ground_plane).parameters
    if supports_exclusion and vehicle_union_mask is not None:
        try:
            return estimate_ground_plane(
                depth_units,
                calibration.depth_scale_meters_per_unit,
                calibration.color_intrinsics,
                settings.depth_min_m,
                settings.depth_max_m,
                settings.ground_plane_voxel_size_m,
                settings.ground_plane_distance_threshold_m,
                settings.ground_plane_iterations,
                settings.minimum_ground_normal_y_alignment,
                settings.minimum_ground_inlier_count,
                exclusion_mask=vehicle_union_mask,
            )
        except GroundPlaneError:
            pass
    return estimate_ground_plane(
        depth_units,
        calibration.depth_scale_meters_per_unit,
        calibration.color_intrinsics,
        settings.depth_min_m,
        settings.depth_max_m,
        settings.ground_plane_voxel_size_m,
        settings.ground_plane_distance_threshold_m,
        settings.ground_plane_iterations,
        settings.minimum_ground_normal_y_alignment,
        settings.minimum_ground_inlier_count,
    )


def _remove_ground_points_from_vehicle_cloud(
    points: np.ndarray,
    ground_plane: GroundPlane,
    minimum_point_count: int,
) -> np.ndarray:
    """Strip road-surface inliers from the masked vehicle point cloud before clustering."""
    vertical_axis = np.asarray(ground_plane.vertical_axis_camera, dtype=np.float64)
    # Plane equation: point @ vertical_axis + offset_m = 0.
    # Since vertical_axis points downward (+Y), points above the road have signed_distance < -clearance.
    signed_distance = points @ vertical_axis + ground_plane.offset_m
    above_ground = signed_distance < -GROUND_CLEARANCE_THRESHOLD_M
    if int(np.count_nonzero(above_ground)) >= minimum_point_count:
        return points[above_ground]
    return points


def _record_ground_plane(
    result: DetectionResult,
    ground_plane: GroundPlane | None,
) -> None:
    """Copy frame-level ground-plane diagnostics into one detection result."""
    if ground_plane is None:
        return
    result.ground_plane_vertical_axis_camera = ground_plane.vertical_axis_camera
    result.ground_plane_offset_m = ground_plane.offset_m
    result.ground_plane_candidate_point_count = ground_plane.candidate_point_count
    result.ground_plane_inlier_point_count = ground_plane.inlier_point_count
    result.ground_plane_normal_y_alignment = ground_plane.normal_y_alignment


def _record_temporal_fusion(
    result: DetectionResult,
    diagnostics: FusionDiagnostics,
) -> None:
    """Copy temporal fusion diagnostics into one detection result."""
    result.temporal_fusion_enabled = diagnostics.enabled
    result.temporal_fusion_track_id = diagnostics.track_id
    result.temporal_fusion_frame_count = diagnostics.frame_count
    result.temporal_fusion_input_point_count = diagnostics.input_point_count
    result.temporal_fusion_output_point_count = diagnostics.output_point_count
    result.temporal_fusion_pose_mode = diagnostics.pose_mode


def _create_temporal_fuser(
    settings: ProcessingSettings,
    camera_poses: CameraPoseMap | None,
) -> TemporalCloudFuser | None:
    """Create a capture-local fuser only when multiple frames are requested."""
    if settings.temporal_fusion_window == 1:
        return None
    if camera_poses is None:
        raise BBox3DError(
            "Temporal fusion requires camera poses or an explicit static-camera assumption"
        )
    return TemporalCloudFuser(
        settings.temporal_fusion_window,
        settings.temporal_association_distance_m,
        settings.temporal_fusion_voxel_size_m,
        camera_poses,
    )


def _load_segmenter(
    model_path: Path | None,
    settings: ProcessingSettings,
) -> VehicleSegmenter:
    if model_path is None:
        raise BBox3DError("--model is required unless --audit-only is selected")
    return VehicleSegmenter(
        model_path,
        settings.class_allowlist,
        settings.confidence_threshold,
    )


def _capture_configuration(
    settings: ProcessingSettings,
    model_metadata: dict[str, Any],
    save_clouds: bool,
    calibration: CaptureCalibration,
    camera_poses: CameraPoseMap | None,
) -> dict[str, Any]:
    return {
        "pipeline_version": "0.4.0",
        "model": model_metadata,
        "calibration": asdict(calibration),
        "settings": {
            **asdict(settings),
            "class_allowlist": list(settings.class_allowlist),
        },
        "quality_limits": {
            "minimum_extent_m": 0.03,
            "class_max_extents_m": {
                vehicle_class: list(extents)
                for vehicle_class, extents in CLASS_MAX_EXTENTS_M.items()
            },
        },
        "depth_selection": {
            "mask_boundary_policy": "erode before depth sampling",
            "depth_discontinuity_policy": "require local agreeing depth neighbors",
            "robust_depth_policy": "median absolute deviation interval when enabled",
        },
        "cloud_selection": {
            "connected_component_policy": "largest DBSCAN component after statistical outlier removal",
        },
        "ground_alignment": {
            "method": "dominant_plane_ransac_then_horizontal_min_area_rect",
            "vertical_axis": "ground-plane normal oriented toward positive camera Y",
            "ground_points_removed_from_vehicle_cloud": True,
        },
        "class_size_prior": {
            "mode": settings.class_prior_mode,
            "applied_only_when_mode_is_complete": True,
        },
        "temporal_fusion": {
            "window": settings.temporal_fusion_window,
            "enabled": settings.temporal_fusion_window > 1,
            "pose_mode": camera_poses.pose_mode if camera_poses is not None else "disabled",
            "pose_source": (
                str(camera_poses.source_path) if camera_poses is not None and camera_poses.source_path else None
            ),
            "static_object_requirement": True,
        },
        "save_clouds": save_clouds,
        "coordinate_frame": "RealSense color camera; meters",
        "orientation_convention": "rotation matrix authoritative; quaternion XYZW; intrinsic ZYX yaw-pitch-roll",
    }


def _capture_relative_path(file_path: Path, capture_id: str) -> str:
    parts = file_path.parts
    for part_index, part in enumerate(parts):
        if part == capture_id:
            return Path(*parts[part_index + 1 :]).as_posix()
    return file_path.name


def _frame_output_directory(capture_path: Path, frame_index: int | None) -> Path:
    """Choose capture-wide output or an isolated directory for a frame run."""
    capture_output = capture_path / "bbox_3d"
    if frame_index is None:
        return capture_output
    return capture_output / f"frame_{frame_index:06d}"


def _write_overlay(file_path: Path, image: np.ndarray) -> None:
    try:
        import cv2
    except ImportError as error:
        raise BBox3DError("OpenCV is required to write overlays") from error
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(file_path), image):
        raise OSError(f"Unable to write overlay image '{file_path}'")
```

---

## 6. Verification & Execution

1. **Remove Old Output Provenance (`config.json`)**:
   Because `ensure_output_config()` enforces immutable run configurations in `<capture_dir>/bbox_3d/config.json`, delete or rename any existing `bbox_3d/` output directory inside your capture folder before running with updated settings.
2. **Run Inference**:
   ```bash
   python generate_3d_boxes.py \
     --input <path_to_capture_dir> \
     --model <path_to_yolo_seg.pt> \
     --depth-max 8.0 \
     --max-depth-spread 5.0 \
     --minimum-ground-normal-y 0.85 \
     --save-clouds
   ```
3. **Verify Outputs**:
   - Inspect `bbox_3d/frames/<frame>/detection_000/mask.png` to confirm the segmentation mask aligns tightly with the vehicle body without vertical letterbox stretching.
   - Inspect `bbox_3d/frames/<frame>/overlay.png` to verify the green 3D bounding-box wireframe sits flush on the ground plane and aligns with the vehicle's true sides.