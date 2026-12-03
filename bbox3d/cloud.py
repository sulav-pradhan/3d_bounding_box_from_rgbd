"""RGB pixel deprojection and point-cloud cleanup."""

from __future__ import annotations

import numpy as np

from bbox3d.errors import GroundPlaneError, OptionalDependencyError
from bbox3d.models import CameraIntrinsics, CloudDiagnostics, GroundPlane


def deproject_masked_depth(
    depth_meters: np.ndarray,
    valid_mask: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Convert valid aligned-depth pixels into color-camera XYZ coordinates."""
    if depth_meters.shape != valid_mask.shape:
        raise ValueError("Depth and validity mask dimensions must match")
    if depth_meters.shape != (intrinsics.height, intrinsics.width):
        raise ValueError("Depth dimensions do not match saved color intrinsics")
    pixel_rows, pixel_columns = np.nonzero(valid_mask)
    if pixel_rows.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    z_values = depth_meters[pixel_rows, pixel_columns].astype(np.float64)
    x_values = (pixel_columns.astype(np.float64) - intrinsics.ppx) * z_values / intrinsics.fx
    y_values = (pixel_rows.astype(np.float64) - intrinsics.ppy) * z_values / intrinsics.fy
    return np.column_stack((x_values, y_values, z_values))


def clean_vehicle_cloud(
    points: np.ndarray,
    voxel_size_m: float,
    outlier_neighbors: int,
    outlier_std_ratio: float,
    component_radius_m: float,
    component_min_points: int,
    minimum_point_count: int,
) -> tuple[np.ndarray, CloudDiagnostics]:
    """Clean one masked cloud and retain its largest coherent 3D component."""
    input_count = int(points.shape[0])
    if input_count < minimum_point_count:
        return points, CloudDiagnostics(
            input_count,
            input_count,
            input_count,
            input_count,
            0,
            input_count,
            "too_few_points",
        )
    try:
        import open3d as o3d
    except ImportError as error:
        raise OptionalDependencyError(
            "Open3D is required for point-cloud cleanup and OBB fitting; install "
            "requirements-bbox3d.txt"
        ) from error

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    if voxel_size_m > 0:
        point_cloud = point_cloud.voxel_down_sample(voxel_size_m)
    after_voxel_count = len(point_cloud.points)
    if after_voxel_count < minimum_point_count:
        voxel_points = np.asarray(point_cloud.points, dtype=np.float64)
        return voxel_points, CloudDiagnostics(
            input_count,
            after_voxel_count,
            after_voxel_count,
            after_voxel_count,
            0,
            after_voxel_count,
            "too_few_points_after_voxel_downsampling",
        )

    effective_neighbors = min(outlier_neighbors, after_voxel_count - 1)
    filtered_cloud, _ = point_cloud.remove_statistical_outlier(
        nb_neighbors=effective_neighbors,
        std_ratio=outlier_std_ratio,
    )
    statistical_points = np.asarray(filtered_cloud.points, dtype=np.float64)
    component_points, component_count = keep_largest_connected_component(
        filtered_cloud,
        component_radius_m,
        component_min_points,
    )
    rejection_reason = (
        "no_connected_component"
        if component_count == 0
        else (
            "too_few_points_after_connected_component"
            if component_points.shape[0] < minimum_point_count
            else None
        )
    )
    return component_points, CloudDiagnostics(
        input_count,
        after_voxel_count,
        int(statistical_points.shape[0]),
        int(component_points.shape[0]),
        component_count,
        int(component_points.shape[0]),
        rejection_reason,
    )


def keep_largest_connected_component(
    point_cloud: object,
    component_radius_m: float,
    component_min_points: int,
) -> tuple[np.ndarray, int]:
    """Return the largest density-connected cluster from an Open3D cloud."""
    if component_radius_m <= 0:
        raise ValueError("Connected-component radius must be positive")
    if component_min_points < 2:
        raise ValueError("Connected-component minimum size must be at least two")
    try:
        labels = np.asarray(
            point_cloud.cluster_dbscan(
                eps=component_radius_m,
                min_points=component_min_points,
                print_progress=False,
            ),
            dtype=np.int32,
        )
    except RuntimeError as error:
        raise OptionalDependencyError(f"Connected-component extraction failed: {error}") from error
    component_labels, component_sizes = np.unique(labels[labels >= 0], return_counts=True)
    if component_labels.size == 0:
        return np.empty((0, 3), dtype=np.float64), 0
    largest_label = int(component_labels[int(np.argmax(component_sizes))])
    points = np.asarray(point_cloud.points, dtype=np.float64)
    return points[labels == largest_label], int(component_labels.size)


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
    if exclusion_mask is not None:
        if exclusion_mask.shape != valid_mask.shape:
            raise GroundPlaneError(
                "Ground-plane exclusion mask dimensions do not match aligned depth"
            )
        valid_mask &= ~exclusion_mask.astype(bool, copy=False)
    frame_points = deproject_masked_depth(depth_meters, valid_mask, intrinsics)
    if frame_points.shape[0] < minimum_inlier_count:
        raise GroundPlaneError(
            "Too few valid full-frame depth points for ground-plane estimation: "
            f"{frame_points.shape[0]}"
        )
    try:
        import open3d as o3d
    except ImportError as error:
        raise OptionalDependencyError(
            "Open3D is required for ground-plane estimation; install "
            "requirements-bbox3d.txt"
        ) from error

    frame_cloud = o3d.geometry.PointCloud()
    frame_cloud.points = o3d.utility.Vector3dVector(frame_points)
    if voxel_size_m > 0:
        frame_cloud = frame_cloud.voxel_down_sample(voxel_size_m)
    candidate_points = np.asarray(frame_cloud.points, dtype=np.float64)
    if candidate_points.shape[0] < minimum_inlier_count:
        raise GroundPlaneError(
            "Too few downsampled full-frame depth points for ground-plane estimation: "
            f"{candidate_points.shape[0]}"
        )
    try:
        coefficients, inliers = frame_cloud.segment_plane(
            distance_threshold=distance_threshold_m,
            ransac_n=3,
            num_iterations=iterations,
        )
    except RuntimeError as error:
        raise GroundPlaneError(f"Ground-plane RANSAC failed: {error}") from error
    if len(inliers) < minimum_inlier_count:
        raise GroundPlaneError(
            f"Ground-plane RANSAC found only {len(inliers)} inliers; "
            f"{minimum_inlier_count} are required"
        )
    raw_normal = np.asarray(coefficients[:3], dtype=np.float64)
    raw_normal_norm = float(np.linalg.norm(raw_normal))
    if not np.isfinite(raw_normal_norm) or raw_normal_norm == 0:
        raise GroundPlaneError("Ground-plane RANSAC returned an invalid normal")
    vertical_axis = raw_normal / raw_normal_norm
    camera_down = np.array((0.0, 1.0, 0.0), dtype=np.float64)
    if float(np.dot(vertical_axis, camera_down)) < 0:
        vertical_axis = -vertical_axis
        offset_m = -float(coefficients[3]) / raw_normal_norm
    else:
        offset_m = float(coefficients[3]) / raw_normal_norm
    normal_y_alignment = float(np.dot(vertical_axis, camera_down))
    if normal_y_alignment < minimum_normal_y_alignment:
        raise GroundPlaneError(
            "Dominant plane is not horizontal enough for ground alignment: "
            f"camera-Y alignment {normal_y_alignment:.3f} is below "
            f"{minimum_normal_y_alignment:.3f}"
        )
    return GroundPlane(
        vertical_axis_camera=tuple(float(value) for value in vertical_axis),
        offset_m=offset_m,
        candidate_point_count=int(candidate_points.shape[0]),
        inlier_point_count=len(inliers),
        normal_y_alignment=normal_y_alignment,
    )
