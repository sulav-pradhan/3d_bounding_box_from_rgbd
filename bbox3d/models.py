"""Typed values shared by the RGB-D processing layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float


@dataclass(frozen=True)
class CaptureCalibration:
    depth_scale_meters_per_unit: float
    color_intrinsics: CameraIntrinsics


@dataclass(frozen=True)
class FramePair:
    frame_index: int
    timestamp_suffix: str
    timestamp_us: int
    rgb_path: Path
    aligned_depth_path: Path


@dataclass(frozen=True)
class LoadedFrame:
    pair: FramePair
    rgb_bgr: np.ndarray
    aligned_depth_units: np.ndarray


@dataclass(frozen=True)
class VehicleDetection:
    detection_id: int
    vehicle_class: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    mask: np.ndarray | None
    mask_source: str


@dataclass(frozen=True)
class DepthSelection:
    source_mask: np.ndarray
    sampling_mask: np.ndarray
    valid_mask: np.ndarray
    masked_depth_units: np.ndarray
    depth_meters: np.ndarray
    valid_depth_fraction: float
    depth_median_m: float | None
    depth_mad_m: float | None
    depth_spread_m: float | None
    selected_pixel_count: int
    source_mask_pixel_count: int
    sampling_mask_pixel_count: int
    mask_erosion_removed_pixel_count: int
    depth_discontinuity_rejected_pixel_count: int
    mad_rejected_pixel_count: int
    selection_method: str


@dataclass(frozen=True)
class CloudDiagnostics:
    input_point_count: int
    after_voxel_point_count: int
    after_statistical_outlier_point_count: int
    after_connected_component_point_count: int
    connected_component_count: int
    output_point_count: int
    rejection_reason: str | None


@dataclass(frozen=True)
class GroundPlane:
    vertical_axis_camera: tuple[float, float, float]
    offset_m: float
    candidate_point_count: int
    inlier_point_count: int
    normal_y_alignment: float


@dataclass(frozen=True)
class FusionDiagnostics:
    enabled: bool
    track_id: int | None
    frame_count: int
    input_point_count: int
    output_point_count: int
    pose_mode: str


@dataclass(frozen=True)
class OrientedBox:
    center_m_camera: tuple[float, float, float]
    extent_m: tuple[float, float, float]
    rotation_matrix_camera: tuple[tuple[float, float, float], ...]
    quaternion_xyzw_camera: tuple[float, float, float, float]
    euler_zyx_deg: tuple[float, float, float]
    ground_anchored: bool
    class_prior_applied: bool


@dataclass(frozen=True)
class ProcessingSettings:
    class_allowlist: tuple[str, ...] = ("car", "truck", "bus", "motorcycle")
    confidence_threshold: float = 0.50
    depth_min_m: float = 0.20
    depth_max_m: float = 8.00
    mask_erosion_pixels: int = 4
    depth_discontinuity_threshold_m: float = 0.12
    depth_discontinuity_min_neighbors: int = 2
    mad_multiplier: float | None = 3.0
    max_depth_spread_m: float = 5.00
    voxel_size_m: float = 0.005
    outlier_neighbors: int = 25
    outlier_std_ratio: float = 1.8
    component_radius_m: float = 0.10
    component_min_points: int = 30
    minimum_point_count: int = 100
    ground_plane_voxel_size_m: float = 0.03
    ground_plane_distance_threshold_m: float = 0.02
    ground_plane_iterations: int = 1_000
    minimum_ground_normal_y_alignment: float = 0.85
    minimum_ground_inlier_count: int = 500
    obb_lower_percentile: float = 1.0
    obb_upper_percentile: float = 99.0
    obb_orientation_percentile: float = 98.0
    ground_anchor_max_gap_m: float = 0.25
    class_prior_mode: str = "observed"
    box_fit_mode: str = "geometric_reasoning"
    temporal_fusion_window: int = 1
    temporal_association_distance_m: float = 2.50
    temporal_fusion_voxel_size_m: float = 0.01


@dataclass
class DetectionResult:
    capture_id: str
    source_rgb: str
    source_aligned_depth: str
    calibration: dict[str, Any]
    model_metadata: dict[str, Any]
    timestamp_us: int
    frame_index: int
    detection_id: int
    vehicle_class: str
    detection_confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    mask_source: str
    point_count_before_filter: int = 0
    point_count_after_voxel: int = 0
    point_count_after_statistical_outlier: int = 0
    point_count_after_connected_component: int = 0
    connected_component_count: int = 0
    point_count_after_filter: int = 0
    center_m_camera: tuple[float, float, float] | None = None
    extent_m: tuple[float, float, float] | None = None
    rotation_matrix_camera: tuple[tuple[float, float, float], ...] | None = None
    quaternion_xyzw_camera: tuple[float, float, float, float] | None = None
    euler_zyx_deg: tuple[float, float, float] | None = None
    valid_depth_fraction: float = 0.0
    depth_median_m: float | None = None
    depth_mad_m: float | None = None
    depth_spread_m: float | None = None
    selected_pixel_count: int = 0
    source_mask_pixel_count: int = 0
    sampling_mask_pixel_count: int = 0
    mask_erosion_removed_pixel_count: int = 0
    depth_discontinuity_rejected_pixel_count: int = 0
    mad_rejected_pixel_count: int = 0
    depth_selection_method: str = "none"
    obb_method: str = "deep3dbox_geometric_reasoning"
    obb_extent_percentiles: tuple[float, float] = (1.0, 99.0)
    ground_anchored: bool = False
    class_prior_mode: str = "observed"
    class_prior_applied: bool = False
    temporal_fusion_enabled: bool = False
    temporal_fusion_track_id: int | None = None
    temporal_fusion_frame_count: int = 1
    temporal_fusion_input_point_count: int = 0
    temporal_fusion_output_point_count: int = 0
    temporal_fusion_pose_mode: str = "disabled"
    ground_plane_vertical_axis_camera: tuple[float, float, float] | None = None
    ground_plane_offset_m: float | None = None
    ground_plane_candidate_point_count: int = 0
    ground_plane_inlier_point_count: int = 0
    ground_plane_normal_y_alignment: float | None = None
    status: str = "rejected"
    rejection_reasons: list[str] = field(default_factory=list)

    def to_record(self) -> dict[str, Any]:
        """Return the stable JSON record shape for one vehicle detection."""
        return {
            "capture_id": self.capture_id,
            "source": {
                "rgb": self.source_rgb,
                "aligned_depth": self.source_aligned_depth,
                "timestamp_us": self.timestamp_us,
                "frame_index": self.frame_index,
            },
            "calibration": self.calibration,
            "model": self.model_metadata,
            "processing_configuration": "config.json",
            "vehicle_class": self.vehicle_class,
            "detection_confidence": self.detection_confidence,
            "bbox_xyxy": list(self.bbox_xyxy),
            "center_m_camera": _json_tuple(self.center_m_camera),
            "extent_m": _json_tuple(self.extent_m),
            "rotation_matrix_camera": _json_matrix(self.rotation_matrix_camera),
            "quaternion_xyzw_camera": _json_tuple(self.quaternion_xyzw_camera),
            "euler_zyx_deg": _json_tuple(self.euler_zyx_deg),
            "euler_axis_convention": "intrinsic ZYX; values are yaw, pitch, roll in degrees",
            "point_count": self.point_count_after_filter,
            "quality": {
                "valid_depth_fraction": self.valid_depth_fraction,
                "depth_median_m": self.depth_median_m,
                "depth_mad_m": self.depth_mad_m,
                "depth_spread_m": self.depth_spread_m,
                "mask_source": self.mask_source,
                "depth_selection_method": self.depth_selection_method,
                "source_mask_pixel_count": self.source_mask_pixel_count,
                "sampling_mask_pixel_count": self.sampling_mask_pixel_count,
                "mask_erosion_removed_pixel_count": self.mask_erosion_removed_pixel_count,
                "depth_discontinuity_rejected_pixel_count": self.depth_discontinuity_rejected_pixel_count,
                "mad_rejected_pixel_count": self.mad_rejected_pixel_count,
                "point_count_before_filter": self.point_count_before_filter,
                "point_count_after_voxel": self.point_count_after_voxel,
                "point_count_after_statistical_outlier": self.point_count_after_statistical_outlier,
                "point_count_after_connected_component": self.point_count_after_connected_component,
                "connected_component_count": self.connected_component_count,
                "point_count_after_filter": self.point_count_after_filter,
                "obb_method": self.obb_method,
                "obb_extent_percentiles": list(self.obb_extent_percentiles),
                "ground_anchored": self.ground_anchored,
                "class_prior_mode": self.class_prior_mode,
                "class_prior_applied": self.class_prior_applied,
                "temporal_fusion": {
                    "enabled": self.temporal_fusion_enabled,
                    "track_id": self.temporal_fusion_track_id,
                    "frame_count": self.temporal_fusion_frame_count,
                    "input_point_count": self.temporal_fusion_input_point_count,
                    "output_point_count": self.temporal_fusion_output_point_count,
                    "pose_mode": self.temporal_fusion_pose_mode,
                },
                "ground_plane_vertical_axis_camera": _json_tuple(
                    self.ground_plane_vertical_axis_camera
                ),
                "ground_plane_offset_m": self.ground_plane_offset_m,
                "ground_plane_candidate_point_count": self.ground_plane_candidate_point_count,
                "ground_plane_inlier_point_count": self.ground_plane_inlier_point_count,
                "ground_plane_normal_y_alignment": self.ground_plane_normal_y_alignment,
                "status": self.status,
                "rejection_reasons": self.rejection_reasons,
            },
        }


def _json_tuple(value: tuple[float, ...] | None) -> list[float] | None:
    if value is None:
        return None
    return [float(component) for component in value]


def _json_matrix(
    value: tuple[tuple[float, float, float], ...] | None,
) -> list[list[float]] | None:
    if value is None:
        return None
    return [[float(component) for component in row] for row in value]
