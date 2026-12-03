"""Pure transformations that derive ground-aligned bird's-eye-view box data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from bbox3d.models import DetectionResult, GroundPlane, OrientedBox
from bbox3d.obb import box_corners_camera


@dataclass(frozen=True)
class BirdseyeFrame:
    """A right-forward-up coordinate frame anchored on one measured road plane."""

    origin_m_camera: tuple[float, float, float]
    rotation_matrix_camera_from_bev: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class BirdseyeBox:
    """One source 3D box represented in a ground-aligned BEV frame."""

    detection_id: int
    vehicle_class: str
    detection_confidence: float
    center_m_bev: tuple[float, float, float]
    extent_m: tuple[float, float, float]
    rotation_matrix_bev: tuple[tuple[float, float, float], ...]
    yaw_deg_bev: float
    heading_vector_xy_bev: tuple[float, float]
    footprint_xy_m: tuple[tuple[float, float], ...]


def build_birdseye_frame(ground_plane: GroundPlane) -> BirdseyeFrame:
    """Build a road-plane coordinate frame from a RealSense ground-plane estimate."""
    downward_axis = _unit_vector(
        np.asarray(ground_plane.vertical_axis_camera, dtype=np.float64),
        "Ground-plane vertical axis",
    )
    up_axis = -downward_axis
    camera_forward = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    forward_axis = camera_forward - np.dot(camera_forward, up_axis) * up_axis
    forward_axis = _unit_vector(forward_axis, "Ground plane cannot define a BEV forward axis")
    right_axis = np.cross(forward_axis, up_axis)
    right_axis = _unit_vector(right_axis, "Ground plane cannot define a BEV right axis")
    rotation_camera_from_bev = np.column_stack((right_axis, forward_axis, up_axis))
    origin_camera = -float(ground_plane.offset_m) * downward_axis
    return BirdseyeFrame(
        origin_m_camera=_tuple3(origin_camera),
        rotation_matrix_camera_from_bev=_matrix3(rotation_camera_from_bev),
    )


def camera_points_to_bev(points_m_camera: np.ndarray, frame: BirdseyeFrame) -> np.ndarray:
    """Transform finite camera-frame points into the supplied BEV frame."""
    points = _point_array(points_m_camera)
    origin = np.asarray(frame.origin_m_camera, dtype=np.float64)
    rotation_camera_from_bev = np.asarray(
        frame.rotation_matrix_camera_from_bev,
        dtype=np.float64,
    )
    _validate_rotation_matrix(rotation_camera_from_bev)
    return (points - origin) @ rotation_camera_from_bev


def build_birdseye_box(box: OrientedBox, frame: BirdseyeFrame) -> BirdseyeBox:
    """Express a fitted camera-frame cuboid as a BEV center, pose, and footprint."""
    corners_bev = camera_points_to_bev(box_corners_camera(box), frame)
    center_bev = camera_points_to_bev(
        np.asarray((box.center_m_camera,), dtype=np.float64),
        frame,
    )[0]
    rotation_camera_from_bev = np.asarray(
        frame.rotation_matrix_camera_from_bev,
        dtype=np.float64,
    )
    rotation_bev_from_camera = rotation_camera_from_bev.T
    rotation_box_camera = np.asarray(box.rotation_matrix_camera, dtype=np.float64)
    _validate_rotation_matrix(rotation_box_camera)
    rotation_box_bev = rotation_bev_from_camera @ rotation_box_camera
    heading_xy = rotation_box_bev[:2, 0]
    heading_xy = _unit_vector(heading_xy, "Box length axis cannot define a BEV heading")
    footprint = bottom_footprint_xy(corners_bev)
    yaw_deg = float(np.degrees(np.arctan2(heading_xy[0], heading_xy[1])))
    return BirdseyeBox(
        detection_id=-1,
        vehicle_class="unknown",
        detection_confidence=0.0,
        center_m_bev=_tuple3(center_bev),
        extent_m=tuple(float(value) for value in box.extent_m),
        rotation_matrix_bev=_matrix3(rotation_box_bev),
        yaw_deg_bev=yaw_deg,
        heading_vector_xy_bev=(float(heading_xy[0]), float(heading_xy[1])),
        footprint_xy_m=tuple((float(x_value), float(y_value)) for x_value, y_value in footprint),
    )


def attach_detection_metadata(
    box: BirdseyeBox,
    result: DetectionResult,
) -> BirdseyeBox:
    """Attach the source detection identity to one derived BEV box."""
    if result.status != "accepted":
        raise ValueError("BEV output requires an accepted source 3D detection")
    return BirdseyeBox(
        detection_id=result.detection_id,
        vehicle_class=result.vehicle_class,
        detection_confidence=result.detection_confidence,
        center_m_bev=box.center_m_bev,
        extent_m=box.extent_m,
        rotation_matrix_bev=box.rotation_matrix_bev,
        yaw_deg_bev=box.yaw_deg_bev,
        heading_vector_xy_bev=box.heading_vector_xy_bev,
        footprint_xy_m=box.footprint_xy_m,
    )


def bottom_footprint_xy(corners_m_bev: np.ndarray) -> np.ndarray:
    """Return four counter-clockwise ground-footprint corners from eight cuboid corners."""
    corners = _point_array(corners_m_bev)
    if corners.shape[0] != 8:
        raise ValueError("BEV footprint construction requires exactly eight box corners")
    bottom_indices = np.argsort(corners[:, 2])[:4]
    footprint = corners[bottom_indices, :2]
    footprint_center = np.mean(footprint, axis=0)
    angles = np.arctan2(
        footprint[:, 1] - footprint_center[1],
        footprint[:, 0] - footprint_center[0],
    )
    return footprint[np.argsort(angles)]


def birdseye_result_record(
    box: BirdseyeBox,
    frame: BirdseyeFrame,
    result: DetectionResult,
) -> dict[str, Any]:
    """Create the stable JSONL record for one accepted derived BEV box."""
    if result.status != "accepted":
        raise ValueError("BEV JSONL output requires an accepted source 3D detection")
    if box.detection_id != result.detection_id:
        raise ValueError("BEV JSONL box identity does not match the source 3D detection")
    return {
        "schema_version": "bev-bounding-box-v1",
        "capture_id": result.capture_id,
        "source": {
            "rgb": result.source_rgb,
            "aligned_depth": result.source_aligned_depth,
            "timestamp_us": result.timestamp_us,
            "frame_index": result.frame_index,
            "detection_id": result.detection_id,
            "results_file": "results.jsonl",
        },
        "vehicle_class": box.vehicle_class,
        "detection_confidence": box.detection_confidence,
        "coordinate_frame": birdseye_frame_record(frame),
        "center_m_bev": list(box.center_m_bev),
        "extent_m": list(box.extent_m),
        "extent_axis_order": ["length_m", "width_m", "height_m"],
        "rotation_matrix_bev": [list(row) for row in box.rotation_matrix_bev],
        "yaw_deg_bev": box.yaw_deg_bev,
        "yaw_convention": "degrees from BEV +Y forward toward BEV +X right",
        "heading_vector_xy_bev": list(box.heading_vector_xy_bev),
        "footprint_xy_m": [list(corner) for corner in box.footprint_xy_m],
        "source_3d_box": {
            "center_m_camera": _optional_list(result.center_m_camera),
            "rotation_matrix_camera": _optional_matrix(result.rotation_matrix_camera),
            "status": result.status,
        },
    }


def birdseye_frame_record(frame: BirdseyeFrame) -> dict[str, Any]:
    """Serialize the complete BEV-to-camera transform for reproducible use."""
    rotation_camera_from_bev = np.asarray(
        frame.rotation_matrix_camera_from_bev,
        dtype=np.float64,
    )
    _validate_rotation_matrix(rotation_camera_from_bev)
    return {
        "name": "ground_aligned_bev",
        "units": "metres",
        "origin_m_camera": list(frame.origin_m_camera),
        "axes": {
            "x": "right_m",
            "y": "forward_m",
            "z": "up_m",
        },
        "rotation_matrix_camera_from_bev": [
            list(row) for row in frame.rotation_matrix_camera_from_bev
        ],
        "rotation_matrix_bev_from_camera": [
            list(row) for row in rotation_camera_from_bev.T
        ],
    }


def _point_array(points: np.ndarray) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float64)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError("BEV transformation expects an N by 3 point array")
    if not np.all(np.isfinite(points_array)):
        raise ValueError("BEV transformation requires finite point coordinates")
    return points_array


def _unit_vector(vector: np.ndarray, error_message: str) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError(error_message)
    return vector / norm


def _validate_rotation_matrix(matrix: np.ndarray) -> None:
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("BEV transformation requires a finite 3 by 3 rotation matrix")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6):
        raise ValueError("BEV transformation requires an orthonormal rotation matrix")
    if not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6):
        raise ValueError("BEV transformation requires a proper rotation matrix")


def _tuple3(values: np.ndarray) -> tuple[float, float, float]:
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("BEV transformation requires three finite coordinates")
    return tuple(float(value) for value in values)


def _matrix3(matrix: np.ndarray) -> tuple[tuple[float, float, float], ...]:
    _validate_rotation_matrix(matrix)
    return tuple(tuple(float(value) for value in row) for row in matrix)


def _optional_list(values: tuple[float, ...] | None) -> list[float] | None:
    if values is None:
        return None
    return [float(value) for value in values]


def _optional_matrix(
    matrix: tuple[tuple[float, float, float], ...] | None,
) -> list[list[float]] | None:
    if matrix is None:
        return None
    return [[float(value) for value in row] for row in matrix]
