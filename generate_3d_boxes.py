"""Command-line entry point for RGB-D vehicle 3D bounding boxes."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

from bbox3d.errors import BBox3DError
from bbox3d.models import ProcessingSettings
from bbox3d.pipeline import run_dataset
from bbox3d.poses import load_camera_pose_map


def build_argument_parser() -> argparse.ArgumentParser:
    """Build command-line options for generation and dataset audit modes."""
    parser = argparse.ArgumentParser(
        description="Generate vehicle 3D oriented bounding boxes from RealSense RGB-D captures."
    )
    parser.add_argument("--input", type=Path, required=True, help="Capture directory or directory of captures")
    parser.add_argument("--model", type=Path, help="YOLO vehicle segmentation checkpoint")
    parser.add_argument(
        "--frame-index",
        type=int,
        help="Process only this frame index and its exact RGB/aligned-depth pair",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["car", "truck", "bus", "motorcycle"],
        help="Vehicle class allowlist (default: car truck bus motorcycle)",
    )
    parser.add_argument("--confidence", type=float, default=0.50, help="Minimum detection confidence")
    parser.add_argument("--depth-min", type=float, default=0.20, help="Minimum depth in meters")
    parser.add_argument("--depth-max", type=float, default=8.00, help="Maximum depth in meters")
    parser.add_argument("--mask-erosion-pixels", type=int, default=4, help="Pixels removed from every mask boundary before depth sampling")
    parser.add_argument(
        "--depth-discontinuity-threshold",
        type=float,
        default=0.12,
        help="Maximum local depth jump in meters for a sampled pixel",
    )
    parser.add_argument(
        "--depth-discontinuity-min-neighbors",
        type=int,
        default=2,
        help="Required agreeing four-connected depth neighbors",
    )
    parser.add_argument(
        "--mad-multiplier",
        type=float,
        default=3.0,
        help="Median/MAD robust-deviation multiplier for depth trimming",
    )
    parser.add_argument("--disable-mad-filter", action="store_true", help="Keep all in-range depth values after local consistency filtering")
    parser.add_argument(
        "--max-depth-spread",
        type=float,
        default=5.00,
        help="Reject detections whose selected depth spread exceeds this many meters",
    )
    parser.add_argument("--voxel-size", type=float, default=0.005, help="Open3D voxel size in meters")
    parser.add_argument("--outlier-neighbors", type=int, default=25, help="Statistical outlier neighbor count")
    parser.add_argument("--outlier-std-ratio", type=float, default=1.8, help="Statistical outlier deviation ratio")
    parser.add_argument("--component-radius", type=float, default=0.10, help="DBSCAN radius in meters for the vehicle component")
    parser.add_argument("--component-min-points", type=int, default=30, help="DBSCAN minimum points per dense component")
    parser.add_argument("--minimum-points", type=int, default=100, help="Minimum cloud points for an OBB")
    parser.add_argument(
        "--ground-plane-distance",
        type=float,
        default=0.02,
        help="RANSAC inlier distance for ground-plane fitting in meters",
    )
    parser.add_argument(
        "--minimum-ground-normal-y",
        type=float,
        default=0.85,
        help="Minimum positive camera-Y alignment for the dominant ground-plane normal",
    )
    parser.add_argument("--obb-lower-percentile", type=float, default=1.0, help="Lower local-coordinate percentile used for OBB extents")
    parser.add_argument("--obb-upper-percentile", type=float, default=99.0, help="Upper local-coordinate percentile used for OBB extents")
    parser.add_argument("--obb-orientation-percentile", type=float, default=98.0, help="Central horizontal points retained for the cloud_obb orientation fallback")
    parser.add_argument("--ground-anchor-max-gap", type=float, default=0.25, help="Maximum meters between box bottom and road for ground anchoring")
    parser.add_argument(
        "--box-fit-mode",
        choices=("geometric_reasoning", "2d_constrained", "cloud_obb"),
        default="geometric_reasoning",
        help="Use Deep3DBox-style geometric reasoning, the earlier 2D yaw search, or the point-cloud OBB fallback",
    )
    parser.add_argument(
        "--class-prior-mode",
        choices=("observed", "complete"),
        default="observed",
        help="Use observed dimensions or reference class dimensions with --box-fit-mode cloud_obb",
    )
    parser.add_argument("--temporal-fusion-window", type=int, default=1, help="Trailing matched frames per static vehicle track")
    parser.add_argument("--temporal-association-distance", type=float, default=2.50, help="Maximum world-center distance for temporal track association")
    parser.add_argument("--temporal-fusion-voxel-size", type=float, default=0.01, help="Voxel size in meters after temporal fusion")
    pose_group = parser.add_mutually_exclusive_group()
    pose_group.add_argument("--camera-poses", type=Path, help="JSON camera-to-world transforms indexed by frame")
    pose_group.add_argument("--assume-static-camera", action="store_true", help="Use identity camera poses for a fixed-camera capture")
    parser.add_argument("--save-clouds", action="store_true", help="Write filtered ASCII PLY clouds")
    parser.add_argument("--audit-only", action="store_true", help="Validate and summarize capture pairs without inference")
    parser.add_argument("--verbose", action="store_true", help="Enable per-frame diagnostic logging")
    return parser


def main(arguments: list[str] | None = None) -> int:
    """Validate options and run the dataset pipeline."""
    parser = build_argument_parser()
    parsed = parser.parse_args(arguments)
    logging.basicConfig(
        level=logging.DEBUG if parsed.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    numeric_settings = {
        "--confidence": parsed.confidence,
        "--depth-min": parsed.depth_min,
        "--depth-max": parsed.depth_max,
        "--max-depth-spread": parsed.max_depth_spread,
        "--voxel-size": parsed.voxel_size,
        "--outlier-std-ratio": parsed.outlier_std_ratio,
        "--component-radius": parsed.component_radius,
        "--ground-plane-distance": parsed.ground_plane_distance,
        "--minimum-ground-normal-y": parsed.minimum_ground_normal_y,
        "--obb-lower-percentile": parsed.obb_lower_percentile,
        "--obb-upper-percentile": parsed.obb_upper_percentile,
        "--obb-orientation-percentile": parsed.obb_orientation_percentile,
        "--ground-anchor-max-gap": parsed.ground_anchor_max_gap,
        "--temporal-association-distance": parsed.temporal_association_distance,
        "--temporal-fusion-voxel-size": parsed.temporal_fusion_voxel_size,
    }
    if not parsed.disable_mad_filter:
        numeric_settings["--mad-multiplier"] = parsed.mad_multiplier
    for option_name, setting_value in numeric_settings.items():
        if not math.isfinite(setting_value):
            parser.error(f"{option_name} must be a finite number")
    if not 0.0 <= parsed.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if parsed.depth_min < 0 or parsed.depth_max <= parsed.depth_min:
        parser.error("--depth-min and --depth-max must define a positive range")
    if not parsed.disable_mad_filter and parsed.mad_multiplier <= 0:
        parser.error("--mad-multiplier must be positive")
    if parsed.frame_index is not None and parsed.frame_index < 0:
        parser.error("--frame-index must be zero or greater")
    if parsed.max_depth_spread <= 0 or parsed.voxel_size < 0:
        parser.error("--max-depth-spread must be positive and --voxel-size cannot be negative")
    if parsed.mask_erosion_pixels < 0:
        parser.error("--mask-erosion-pixels cannot be negative")
    if parsed.depth_discontinuity_threshold < 0 or parsed.depth_discontinuity_min_neighbors < 0:
        parser.error("Depth discontinuity settings cannot be negative")
    if (parsed.depth_discontinuity_threshold == 0) != (
        parsed.depth_discontinuity_min_neighbors == 0
    ):
        parser.error("Disable both depth discontinuity settings together or keep both positive")
    if parsed.outlier_neighbors < 2 or parsed.outlier_std_ratio <= 0 or parsed.minimum_points < 4:
        parser.error("Outlier settings must be positive and --minimum-points must be at least 4")
    if parsed.component_radius <= 0 or parsed.component_min_points < 2:
        parser.error("Connected-component settings must be positive and require at least two points")
    if parsed.ground_plane_distance <= 0:
        parser.error("--ground-plane-distance must be positive")
    if not 0 < parsed.minimum_ground_normal_y <= 1:
        parser.error("--minimum-ground-normal-y must be greater than 0 and at most 1")
    if not 0 <= parsed.obb_lower_percentile < parsed.obb_upper_percentile <= 100:
        parser.error("OBB extent percentiles must satisfy 0 <= lower < upper <= 100")
    if not 50 < parsed.obb_orientation_percentile <= 100:
        parser.error("--obb-orientation-percentile must be greater than 50 and at most 100")
    if parsed.ground_anchor_max_gap < 0:
        parser.error("--ground-anchor-max-gap cannot be negative")
    if parsed.temporal_fusion_window < 1:
        parser.error("--temporal-fusion-window must be at least one")
    if parsed.temporal_association_distance <= 0 or parsed.temporal_fusion_voxel_size <= 0:
        parser.error("Temporal fusion distances and voxel size must be positive")
    if (
        parsed.temporal_fusion_window > 1
        and not parsed.audit_only
        and parsed.camera_poses is None
        and not parsed.assume_static_camera
    ):
        parser.error(
            "Temporal fusion requires --camera-poses or --assume-static-camera"
        )
    normalized_classes = tuple(dict.fromkeys(name.strip().lower() for name in parsed.classes))
    unsupported_classes = set(normalized_classes) - {"car", "truck", "bus", "motorcycle"}
    if not normalized_classes or unsupported_classes:
        parser.error("--classes must contain one or more of: car, truck, bus, motorcycle")
    if not parsed.audit_only and parsed.model is None:
        parser.error("--model is required unless --audit-only is selected")

    settings = ProcessingSettings(
        class_allowlist=normalized_classes,
        confidence_threshold=parsed.confidence,
        depth_min_m=parsed.depth_min,
        depth_max_m=parsed.depth_max,
        mask_erosion_pixels=parsed.mask_erosion_pixels,
        depth_discontinuity_threshold_m=parsed.depth_discontinuity_threshold,
        depth_discontinuity_min_neighbors=parsed.depth_discontinuity_min_neighbors,
        mad_multiplier=None if parsed.disable_mad_filter else parsed.mad_multiplier,
        max_depth_spread_m=parsed.max_depth_spread,
        voxel_size_m=parsed.voxel_size,
        outlier_neighbors=parsed.outlier_neighbors,
        outlier_std_ratio=parsed.outlier_std_ratio,
        component_radius_m=parsed.component_radius,
        component_min_points=parsed.component_min_points,
        minimum_point_count=parsed.minimum_points,
        ground_plane_distance_threshold_m=parsed.ground_plane_distance,
        minimum_ground_normal_y_alignment=parsed.minimum_ground_normal_y,
        obb_lower_percentile=parsed.obb_lower_percentile,
        obb_upper_percentile=parsed.obb_upper_percentile,
        obb_orientation_percentile=parsed.obb_orientation_percentile,
        ground_anchor_max_gap_m=parsed.ground_anchor_max_gap,
        class_prior_mode=parsed.class_prior_mode,
        box_fit_mode=parsed.box_fit_mode,
        temporal_fusion_window=parsed.temporal_fusion_window,
        temporal_association_distance_m=parsed.temporal_association_distance,
        temporal_fusion_voxel_size_m=parsed.temporal_fusion_voxel_size,
    )
    try:
        camera_poses = (
            load_camera_pose_map(parsed.camera_poses, parsed.assume_static_camera)
            if not parsed.audit_only and parsed.temporal_fusion_window > 1
            else None
        )
        accepted, rejected = run_dataset(
            parsed.input,
            settings,
            parsed.model,
            parsed.save_clouds,
            parsed.audit_only,
            parsed.frame_index,
            camera_poses,
        )
    except (BBox3DError, OSError, ValueError) as error:
        logging.error("3D bounding-box processing failed: %s", error)
        return 2
    if not parsed.audit_only:
        logging.info("Finished dataset: accepted=%d rejected=%d", accepted, rejected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
