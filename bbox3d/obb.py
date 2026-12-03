"""Robust oriented-box fitting and result quality checks."""

from __future__ import annotations

import numpy as np

from bbox3d.errors import OptionalDependencyError
from bbox3d.models import CameraIntrinsics, GroundPlane, OrientedBox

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


def fit_2d_constrained_3d_box(
    points: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    intrinsics: CameraIntrinsics,
    ground_plane: GroundPlane,
    vehicle_class: str,
) -> OrientedBox:
    """Fit a class-sized cuboid from depth, ground, and 2D projection constraints."""
    _validate_constrained_fit_inputs(points, bbox_xyxy, intrinsics)
    try:
        from scipy.spatial.transform import Rotation
    except ImportError as error:
        raise OptionalDependencyError(
            "SciPy is required for 2D-constrained 3D box fitting; install "
            "requirements-bbox3d.txt"
        ) from error

    extent = _reference_extent(vehicle_class)
    vertical_axis = _normalized_vertical_axis(ground_plane.vertical_axis_camera)
    base_forward, base_right = _camera_ground_axes(vertical_axis)
    front_depth_m = float(np.percentile(points[:, 2], 15.0))
    target_box = np.asarray(bbox_xyxy, dtype=np.float64)
    local_corners = _local_box_corners(extent)
    best_candidate: tuple[float, np.ndarray, np.ndarray] | None = None

    for yaw_rad in np.linspace(-np.pi / 2.0, np.pi / 2.0, 180, endpoint=False):
        rotation_matrix = _yaw_rotation(
            base_forward,
            base_right,
            vertical_axis,
            float(yaw_rad),
        )
        relative_corners = local_corners @ rotation_matrix.T
        center = _constrained_box_center(
            relative_corners,
            target_box,
            intrinsics,
            ground_plane,
            vertical_axis,
            front_depth_m,
        )
        corners_camera = relative_corners + center
        if np.any(corners_camera[:, 2] <= 0.1):
            continue
        loss = _constrained_box_loss(
            corners_camera,
            target_box,
            points,
            center,
            extent,
            rotation_matrix,
            intrinsics,
        )
        if best_candidate is None or loss < best_candidate[0]:
            best_candidate = (loss, center, rotation_matrix)

    if best_candidate is None:
        raise ValueError("No valid 2D-constrained box pose projects in front of the camera")
    _, center, rotation_matrix = best_candidate
    rotation = Rotation.from_matrix(rotation_matrix)
    return OrientedBox(
        center_m_camera=tuple(float(value) for value in center),
        extent_m=tuple(float(value) for value in extent),
        rotation_matrix_camera=tuple(
            tuple(float(value) for value in row) for row in rotation_matrix
        ),
        quaternion_xyzw_camera=tuple(float(value) for value in rotation.as_quat()),
        euler_zyx_deg=tuple(float(value) for value in rotation.as_euler("ZYX", degrees=True)),
        ground_anchored=True,
        class_prior_applied=True,
    )


def fit_geometric_reasoning_box(
    points: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    intrinsics: CameraIntrinsics,
    ground_plane: GroundPlane,
    vehicle_class: str,
) -> OrientedBox:
    """Fit a class-sized cuboid through weighted 2D, ground, and depth constraints."""
    _validate_constrained_fit_inputs(points, bbox_xyxy, intrinsics)
    try:
        from scipy.spatial.transform import Rotation
    except ImportError as error:
        raise OptionalDependencyError(
            "SciPy is required for geometric-reasoning box fitting; install "
            "requirements-bbox3d.txt"
        ) from error

    extent = _reference_extent(vehicle_class)
    vertical_axis = _normalized_vertical_axis(ground_plane.vertical_axis_camera)
    base_forward, base_right = _camera_ground_axes(vertical_axis)
    front_depth_m = float(np.percentile(points[:, 2], 15.0))
    target_box = np.asarray(bbox_xyxy, dtype=np.float64)
    local_corners = _local_box_corners(extent)
    best_candidate: tuple[float, np.ndarray, np.ndarray] | None = None

    for yaw_rad in np.linspace(-np.pi / 2.0, np.pi / 2.0, 180, endpoint=False):
        rotation_matrix = _yaw_rotation(
            base_forward,
            base_right,
            vertical_axis,
            float(yaw_rad),
        )
        relative_corners = local_corners @ rotation_matrix.T
        center = _solve_geometric_translation(
            relative_corners,
            target_box,
            intrinsics,
            ground_plane,
            vertical_axis,
            front_depth_m,
        )
        if not np.all(np.isfinite(center)):
            continue
        corners_camera = relative_corners + center
        if np.any(corners_camera[:, 2] <= 0.2):
            continue
        loss = _geometric_reasoning_loss(
            corners_camera,
            target_box,
            points,
            center,
            extent,
            rotation_matrix,
            intrinsics,
        )
        if best_candidate is None or loss < best_candidate[0]:
            best_candidate = (loss, center, rotation_matrix)

    if best_candidate is None:
        raise ValueError("No geometric-reasoning box pose projects in front of the camera")
    _, center, rotation_matrix = best_candidate
    rotation = Rotation.from_matrix(rotation_matrix)
    return OrientedBox(
        center_m_camera=tuple(float(value) for value in center),
        extent_m=tuple(float(value) for value in extent),
        rotation_matrix_camera=tuple(
            tuple(float(value) for value in row) for row in rotation_matrix
        ),
        quaternion_xyzw_camera=tuple(float(value) for value in rotation.as_quat()),
        euler_zyx_deg=tuple(float(value) for value in rotation.as_euler("ZYX", degrees=True)),
        ground_anchored=True,
        class_prior_applied=True,
    )


def _validate_constrained_fit_inputs(
    points: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    intrinsics: CameraIntrinsics,
) -> None:
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 4:
        raise ValueError("Cuboid fitting expects at least four XYZ points")
    if not np.all(np.isfinite(points)) or np.any(points[:, 2] <= 0.0):
        raise ValueError("Cuboid fitting requires finite points in front of the camera")
    x1, y1, x2, y2 = bbox_xyxy
    if not 0 <= x1 < x2 <= intrinsics.width or not 0 <= y1 < y2 <= intrinsics.height:
        raise ValueError("Cuboid fitting received an invalid detector box")
    if intrinsics.fx <= 0.0 or intrinsics.fy <= 0.0:
        raise ValueError("Cuboid fitting requires positive focal lengths")


def _reference_extent(vehicle_class: str) -> np.ndarray:
    default_extent = (4.5, 1.85, 1.55)
    return np.asarray(
        CLASS_REFERENCE_EXTENTS_M.get(vehicle_class, default_extent),
        dtype=np.float64,
    )


def _camera_ground_axes(vertical_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    camera_forward = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    base_forward = camera_forward - np.dot(camera_forward, vertical_axis) * vertical_axis
    forward_norm = float(np.linalg.norm(base_forward))
    if not np.isfinite(forward_norm) or forward_norm < 1e-9:
        raise ValueError("Ground plane cannot define a camera-forward horizontal axis")
    base_forward /= forward_norm
    base_right = np.cross(vertical_axis, base_forward)
    right_norm = float(np.linalg.norm(base_right))
    if not np.isfinite(right_norm) or right_norm < 1e-9:
        raise ValueError("Ground plane cannot define a camera-right horizontal axis")
    return base_forward, base_right / right_norm


def _local_box_corners(extent: np.ndarray) -> np.ndarray:
    signs = np.asarray(
        [
            (x_sign, y_sign, z_sign)
            for x_sign in (-0.5, 0.5)
            for y_sign in (-0.5, 0.5)
            for z_sign in (-0.5, 0.5)
        ],
        dtype=np.float64,
    )
    return signs * extent


def _yaw_rotation(
    base_forward: np.ndarray,
    base_right: np.ndarray,
    vertical_axis: np.ndarray,
    yaw_rad: float,
) -> np.ndarray:
    forward_axis = np.cos(yaw_rad) * base_forward + np.sin(yaw_rad) * base_right
    lateral_axis = np.cross(vertical_axis, forward_axis)
    lateral_axis /= np.linalg.norm(lateral_axis)
    return np.column_stack((forward_axis, lateral_axis, vertical_axis))


def _constrained_box_center(
    relative_corners: np.ndarray,
    target_box: np.ndarray,
    intrinsics: CameraIntrinsics,
    ground_plane: GroundPlane,
    vertical_axis: np.ndarray,
    front_depth_m: float,
) -> np.ndarray:
    center_z = front_depth_m - float(np.min(relative_corners[:, 2]))
    target_u_center = float((target_box[0] + target_box[2]) / 2.0)
    center_x = (target_u_center - intrinsics.ppx) * center_z / intrinsics.fx
    bottom_offset = float(np.max(relative_corners @ vertical_axis))
    vertical_y = float(vertical_axis[1])
    if abs(vertical_y) < 1e-9:
        raise ValueError("Ground plane cannot constrain a camera-Y box position")
    center_y = (
        -ground_plane.offset_m
        - bottom_offset
        - vertical_axis[0] * center_x
        - vertical_axis[2] * center_z
    ) / vertical_y
    return np.asarray((center_x, center_y, center_z), dtype=np.float64)


def _solve_geometric_translation(
    relative_corners: np.ndarray,
    target_box: np.ndarray,
    intrinsics: CameraIntrinsics,
    ground_plane: GroundPlane,
    vertical_axis: np.ndarray,
    front_depth_m: float,
) -> np.ndarray:
    """Solve the weighted linear system for one candidate cuboid translation."""
    x_min, y_min, x_max, y_max = target_box
    edge_vertices = _edge_vertex_indices(relative_corners, target_box, intrinsics)
    r_xmin, r_xmax, r_ymin, r_ymax = (
        relative_corners[index] for index in edge_vertices
    )
    ground_weight = intrinsics.fx * 2.0
    depth_weight = intrinsics.fx * 1.5
    lowest_plane_offset = float(np.max(relative_corners @ vertical_axis))
    nearest_depth_offset = float(np.min(relative_corners[:, 2]))
    matrix = np.asarray(
        (
            (intrinsics.fx, 0.0, intrinsics.ppx - x_min),
            (intrinsics.fx, 0.0, intrinsics.ppx - x_max),
            (0.0, intrinsics.fy, intrinsics.ppy - y_min),
            (0.0, intrinsics.fy, intrinsics.ppy - y_max),
            tuple(ground_weight * vertical_axis),
            (0.0, 0.0, depth_weight),
        ),
        dtype=np.float64,
    )
    right_hand_side = np.asarray(
        (
            (x_min - intrinsics.ppx) * r_xmin[2] - intrinsics.fx * r_xmin[0],
            (x_max - intrinsics.ppx) * r_xmax[2] - intrinsics.fx * r_xmax[0],
            (y_min - intrinsics.ppy) * r_ymin[2] - intrinsics.fy * r_ymin[1],
            (y_max - intrinsics.ppy) * r_ymax[2] - intrinsics.fy * r_ymax[1],
            ground_weight * (-ground_plane.offset_m - lowest_plane_offset),
            depth_weight * (front_depth_m - nearest_depth_offset),
        ),
        dtype=np.float64,
    )
    center, _, _, _ = np.linalg.lstsq(matrix, right_hand_side, rcond=None)
    return center


def _edge_vertex_indices(
    relative_corners: np.ndarray,
    target_box: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> tuple[int, int, int, int]:
    """Select cuboid vertices that correspond to the four detector-box edges."""
    x_min, y_min, x_max, y_max = target_box
    x_projection = intrinsics.fx * relative_corners[:, 0]
    y_projection = intrinsics.fy * relative_corners[:, 1]
    x_min_index = int(
        np.argmin(x_projection - (x_min - intrinsics.ppx) * relative_corners[:, 2])
    )
    x_max_index = int(
        np.argmax(x_projection - (x_max - intrinsics.ppx) * relative_corners[:, 2])
    )
    y_min_index = int(
        np.argmin(y_projection - (y_min - intrinsics.ppy) * relative_corners[:, 2])
    )
    y_max_index = int(
        np.argmax(y_projection - (y_max - intrinsics.ppy) * relative_corners[:, 2])
    )
    return x_min_index, x_max_index, y_min_index, y_max_index


def _constrained_box_loss(
    corners_camera: np.ndarray,
    target_box: np.ndarray,
    points: np.ndarray,
    center: np.ndarray,
    extent: np.ndarray,
    rotation_matrix: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> float:
    projected_box = _projected_box(corners_camera, intrinsics)
    reprojection_loss = _reprojection_loss(projected_box, target_box)
    containment_loss = _point_containment_loss(
        points,
        center,
        extent,
        rotation_matrix,
    )
    return reprojection_loss + 1.5 * containment_loss


def _geometric_reasoning_loss(
    corners_camera: np.ndarray,
    target_box: np.ndarray,
    points: np.ndarray,
    center: np.ndarray,
    extent: np.ndarray,
    rotation_matrix: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> float:
    """Score a geometric-reasoning candidate in detector-pixel units."""
    projected_box = _projected_box(corners_camera, intrinsics)
    reprojection_loss = float(np.sum(np.abs(projected_box - target_box)))
    containment_loss = _point_containment_loss(
        points,
        center,
        extent,
        rotation_matrix,
    )
    return reprojection_loss + containment_loss * intrinsics.fx * 0.25


def _projected_box(corners_camera: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    u_coordinates = intrinsics.fx * corners_camera[:, 0] / corners_camera[:, 2] + intrinsics.ppx
    v_coordinates = intrinsics.fy * corners_camera[:, 1] / corners_camera[:, 2] + intrinsics.ppy
    return np.asarray(
        (
            np.min(u_coordinates),
            np.min(v_coordinates),
            np.max(u_coordinates),
            np.max(v_coordinates),
        ),
        dtype=np.float64,
    )


def _reprojection_loss(projected_box: np.ndarray, target_box: np.ndarray) -> float:
    width_px = max(1.0, float(target_box[2] - target_box[0]))
    height_px = max(1.0, float(target_box[3] - target_box[1]))
    horizontal_error = abs(projected_box[0] - target_box[0]) + abs(
        projected_box[2] - target_box[2]
    )
    vertical_error = abs(projected_box[1] - target_box[1]) + abs(
        projected_box[3] - target_box[3]
    )
    return float(horizontal_error / width_px + vertical_error / height_px)


def _point_containment_loss(
    points: np.ndarray,
    center: np.ndarray,
    extent: np.ndarray,
    rotation_matrix: np.ndarray,
) -> float:
    local_points = (points - center) @ rotation_matrix
    overflow = np.maximum(0.0, np.abs(local_points) - extent / 2.0)
    return float(np.mean(np.linalg.norm(overflow, axis=1)))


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
    lower_percentile: float,
    upper_percentile: float,
) -> np.ndarray:
    """Find the longer ground-plane box axis with a minimum-area search."""
    point_offsets = points - np.median(points, axis=0)
    horizontal_offsets = point_offsets - np.outer(point_offsets @ vertical_axis, vertical_axis)
    radial_distances = np.linalg.norm(horizontal_offsets, axis=1)
    maximum_distance = float(np.percentile(radial_distances, orientation_percentile))
    inlier_offsets = horizontal_offsets[radial_distances <= maximum_distance]
    if inlier_offsets.shape[0] < 3:
        inlier_offsets = horizontal_offsets

    u_axis, v_axis = _ground_plane_basis(vertical_axis)
    points_2d = np.column_stack((inlier_offsets @ u_axis, inlier_offsets @ v_axis))
    if np.linalg.norm(np.ptp(points_2d, axis=0)) < 1e-6:
        raise ValueError("Vehicle points do not define a horizontal orientation")

    angles = np.linspace(0.0, np.pi / 2.0, 180, endpoint=False)
    cosine = np.cos(angles)
    sine = np.sin(angles)
    projected_u = np.outer(cosine, points_2d[:, 0]) + np.outer(sine, points_2d[:, 1])
    projected_v = -np.outer(sine, points_2d[:, 0]) + np.outer(cosine, points_2d[:, 1])
    lower_quantile = max(0.0, min(lower_percentile, 10.0))
    upper_quantile = min(100.0, max(upper_percentile, 90.0))
    span_u = np.percentile(projected_u, upper_quantile, axis=1) - np.percentile(
        projected_u,
        lower_quantile,
        axis=1,
    )
    span_v = np.percentile(projected_v, upper_quantile, axis=1) - np.percentile(
        projected_v,
        lower_quantile,
        axis=1,
    )
    areas = np.maximum(span_u, 0.05) * np.maximum(span_v, 0.05)
    best_index = int(np.argmin(areas))
    best_angle = float(angles[best_index])
    if span_v[best_index] > span_u[best_index]:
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


def _ground_plane_basis(vertical_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build orthonormal horizontal axes from the fitted ground normal."""
    reference_axis = np.array((1.0, 0.0, 0.0), dtype=np.float64)
    if abs(float(np.dot(reference_axis, vertical_axis))) > 0.9:
        reference_axis = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    u_axis = reference_axis - np.dot(reference_axis, vertical_axis) * vertical_axis
    norm = float(np.linalg.norm(u_axis))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Vehicle points do not define a horizontal orientation")
    u_axis /= norm
    return u_axis, np.cross(vertical_axis, u_axis)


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
    """Expand an observed box away from the camera when requested."""
    if mode == "observed":
        return local_minimum, local_maximum, False
    reference_extent = CLASS_REFERENCE_EXTENTS_M.get(vehicle_class)
    if reference_extent is None:
        return local_minimum, local_maximum, False
    current_extent = local_maximum - local_minimum
    completed_extent = np.maximum(current_extent, np.asarray(reference_extent, dtype=np.float64))
    completed_minimum = local_minimum.copy()
    completed_maximum = local_maximum.copy()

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
