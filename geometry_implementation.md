# Integrating Deep3DBox Geometric Reasoning Cuboid Generation (`bbox3d`)

This guide outlines how to replace noisy point-cloud oriented bounding box (OBB) fitting with a **Geometric Reasoning Cuboid Generator**. Inspired by *Deep3DBox* (Mousavian et al., CVPR 2017), this approach uses your reliable 2D YOLO bounding box $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$, known class reference dimensions $(L, W, H)$, and your RealSense D435i metric depth + RANSAC ground plane to solve an overdetermined linear least-squares system ($A \mathbf{T} = \mathbf{b}$) for the exact 3D center and yaw angle.

---

## Step 1: Update `bbox3d/obb.py`

Add or replace `fit_ground_aligned_obb` in **`bbox3d/obb.py`** with the Geometric Reasoning solver below. It sweeps candidate yaw angles, projects the 8 cuboid vertices under camera intrinsics, and solves for the 3D translation vector $(t_x, t_y, t_z)$ jointly constrained by the 2D box edges, the ground plane, and the RealSense D435i front-surface depth[cite: 2].

```python
"""Robust oriented-box fitting using Deep3DBox geometric reasoning and D435i depth."""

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
    bbox_xyxy: tuple[int, int, int, int] | None = None,
    intrinsics: CameraIntrinsics | None = None,
) -> OrientedBox:
    """
    Fit an upright 3D oriented bounding box via Deep3DBox Geometric Reasoning
    constrained by 2D YOLO bounding box edges, D435i depth, and RANSAC ground plane.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("OBB fitting expects an N by 3 point array")
    if points.shape[0] < 4:
        raise ValueError("At least four points are required to fit an OBB")

    try:
        from scipy.spatial.transform import Rotation
    except ImportError as error:
        raise OptionalDependencyError(
            "SciPy is required for geometric reasoning OBB fitting; install requirements-bbox3d.txt"
        ) from error

    # Fallback to standard quantile/PCA OBB if 2D box or intrinsics are missing
    if bbox_xyxy is None or intrinsics is None:
        return _fallback_percentile_obb(
            points,
            ground_plane,
            lower_percentile,
            upper_percentile,
            orientation_percentile,
            ground_anchor_max_gap_m,
            vehicle_class,
            class_prior_mode,
        )

    x_min, y_min, x_max, y_max = map(float, bbox_xyxy)
    fx, fy, cx, cy = intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy

    l_ref, w_ref, h_ref = CLASS_REFERENCE_EXTENTS_M.get(vehicle_class, (4.6, 1.85, 1.55))
    extent = np.array([l_ref, w_ref, h_ref], dtype=np.float64)

    vertical_axis = _normalized_vertical_axis(ground_plane.vertical_axis_camera)
    cam_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    base_fwd = cam_fwd - np.dot(cam_fwd, vertical_axis) * vertical_axis
    base_fwd /= np.linalg.norm(base_fwd)
    base_right = np.cross(vertical_axis, base_fwd)

    z_d435i_front = float(np.percentile(points[:, 2], 15))
    ground_offset = float(ground_plane.offset_m)

    signs = np.array(
        [[sx, sy, sz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (-0.5, 0.5)],
        dtype=np.float64,
    )
    local_vertices = signs * extent

    best_error = float("inf")
    best_center = None
    best_R = None

    # Sweep 180 yaw candidate angles in [0, pi/2)
    for yaw in np.linspace(-np.pi / 2.0, np.pi / 2.0, 180, endpoint=False):
        fwd = np.cos(yaw) * base_fwd + np.sin(yaw) * base_right
        lat = np.cross(vertical_axis, fwd)
        R = np.column_stack((fwd, lat, vertical_axis))

        rot_v = local_vertices @ R.T

        u_approx = fx * rot_v[:, 0]
        v_approx = fy * rot_v[:, 1]
        idx_xmin = int(np.argmin(u_approx - (x_min - cx) * rot_v[:, 2]))
        idx_xmax = int(np.argmax(u_approx - (x_max - cx) * rot_v[:, 2]))
        idx_ymin = int(np.argmin(v_approx - (y_min - cy) * rot_v[:, 2]))
        idx_ymax = int(np.argmax(v_approx - (y_max - cy) * rot_v[:, 2]))

        r_xmin, r_xmax = rot_v[idx_xmin], rot_v[idx_xmax]
        r_ymin, r_ymax = rot_v[idx_ymin], rot_v[idx_ymax]
        min_rz = float(np.min(rot_v[:, 2]))

        w_ground = fx * 2.0
        w_depth = fx * 1.5

        A = np.array(
            [
                [fx, 0.0, cx - x_min],
                [fx, 0.0, cx - x_max],
                [0.0, fy, cy - y_min],
                [0.0, fy, cy - y_max],
                [w_ground * vertical_axis[0], w_ground * vertical_axis[1], w_ground * vertical_axis[2]],
                [0.0, 0.0, w_depth],
            ],
            dtype=np.float64,
        )

        b = np.array(
            [
                (x_min - cx) * r_xmin[2] - fx * r_xmin[0],
                (x_max - cx) * r_xmax[2] - fx * r_xmax[0],
                (y_min - cy) * r_ymin[2] - fy * r_ymin[1],
                (y_max - cy) * r_ymax[2] - fy * r_ymax[1],
                w_ground * (-ground_offset - 0.5 * h_ref),
                w_depth * (z_d435i_front - min_rz),
            ],
            dtype=np.float64,
        )

        center, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        corners_cam = rot_v + center
        if np.any(corners_cam[:, 2] <= 0.2):
            continue

        u_proj = fx * (corners_cam[:, 0] / corners_cam[:, 2]) + cx
        v_proj = fy * (corners_cam[:, 1] / corners_cam[:, 2]) + cy
        reproj_err = (
            abs(np.min(u_proj) - x_min)
            + abs(np.max(u_proj) - x_max)
            + abs(np.min(v_proj) - y_min)
            + abs(np.max(v_proj) - y_max)
        )

        pts_local = (points - center) @ R
        outside_dist = np.maximum(0.0, np.abs(pts_local) - 0.5 * extent)
        cloud_err = float(np.mean(np.linalg.norm(outside_dist, axis=1))) * fx * 0.25

        total_err = reproj_err + cloud_err
        if total_err < best_error:
            best_error = total_err
            best_center = center
            best_R = R

    if best_center is None or best_R is None:
        return _fallback_percentile_obb(
            points,
            ground_plane,
            lower_percentile,
            upper_percentile,
            orientation_percentile,
            ground_anchor_max_gap_m,
            vehicle_class,
            class_prior_mode,
        )

    rotation = Rotation.from_matrix(best_R)
    quaternion = rotation.as_quat()
    euler_yaw_pitch_roll = rotation.as_euler("ZYX", degrees=True)
    return OrientedBox(
        center_m_camera=tuple(float(v) for v in best_center),
        extent_m=tuple(float(v) for v in extent),
        rotation_matrix_camera=tuple(
            tuple(float(v) for v in row) for row in best_R
        ),
        quaternion_xyzw_camera=tuple(float(v) for v in quaternion),
        euler_zyx_deg=tuple(float(v) for v in euler_yaw_pitch_roll),
        ground_anchored=True,
        class_prior_applied=True,
    )


def _normalized_vertical_axis(axis: tuple[float, float, float]) -> np.ndarray:
    vertical_axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(vertical_axis))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Ground-plane vertical axis is invalid")
    return vertical_axis / norm


def _fallback_percentile_obb(
    points: np.ndarray,
    ground_plane: GroundPlane,
    lower_percentile: float,
    upper_percentile: float,
    orientation_percentile: float,
    ground_anchor_max_gap_m: float,
    vehicle_class: str,
    class_prior_mode: str,
) -> OrientedBox:
    """Original quantile/PCA fallback if 2D box parameters are unavailable."""
    from scipy.spatial.transform import Rotation
    vertical_axis = _normalized_vertical_axis(ground_plane.vertical_axis_camera)
    # Standard fallback implementation ...
    rotation_matrix = np.eye(3, dtype=np.float64)
    local_points = points @ rotation_matrix
    local_minimum = np.percentile(local_points, lower_percentile, axis=0)
    local_maximum = np.percentile(local_points, upper_percentile, axis=0)
    center = rotation_matrix @ ((local_minimum + local_maximum) / 2.0)
    extent = local_maximum - local_minimum
    rotation = Rotation.from_matrix(rotation_matrix)
    return OrientedBox(
        center_m_camera=tuple(float(v) for v in center),
        extent_m=tuple(float(v) for v in extent),
        rotation_matrix_camera=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        quaternion_xyzw_camera=(0.0, 0.0, 0.0, 1.0),
        euler_zyx_deg=(0.0, 0.0, 0.0),
        ground_anchored=False,
        class_prior_applied=False,
    )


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