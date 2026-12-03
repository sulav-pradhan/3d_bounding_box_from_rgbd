"""Capture-level processing orchestration and dataset audit."""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from bbox3d.bev import (
    BirdseyeBox,
    BirdseyeFrame,
    attach_detection_metadata,
    birdseye_result_record,
    build_birdseye_box,
    build_birdseye_frame,
    camera_points_to_bev,
)
from bbox3d.bev_rendering import render_birdseye_image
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
    write_bgr_png,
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
from bbox3d.poses import CameraPoseMap
from bbox3d.obb import (
    CLASS_MAX_EXTENTS_M,
    evaluate_box_quality,
    fit_2d_constrained_3d_box,
    fit_geometric_reasoning_box,
    fit_ground_aligned_obb,
)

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
    birdseye_records: list[dict[str, Any]] = []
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
        frame_boxes = {}
        frame_statuses: dict[int, str] = {}
        birdseye_boxes: list[BirdseyeBox] = []
        birdseye_points: dict[int, np.ndarray] = {}
        birdseye_frame = _build_frame_birdseye_frame(ground_plane, pair, skipped)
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
            if result.status == "accepted" and fitted_box is not None and birdseye_frame is not None:
                try:
                    birdseye_box = attach_detection_metadata(
                        build_birdseye_box(fitted_box, birdseye_frame),
                        result,
                    )
                    birdseye_boxes.append(birdseye_box)
                    birdseye_points[detection.detection_id] = camera_points_to_bev(
                        fitted_points,
                        birdseye_frame,
                    )
                    birdseye_records.append(
                        birdseye_result_record(birdseye_box, birdseye_frame, result)
                    )
                except ValueError as error:
                    skipped.append(
                        f"frame {pair.frame_index:06d} detection "
                        f"{detection.detection_id:03d}: BEV output failed: {error}"
                    )
                    LOGGER.warning(
                        "%s frame %06d detection %03d: BEV output failed: %s",
                        reader.capture_id,
                        pair.frame_index,
                        detection.detection_id,
                        error,
                    )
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
        write_bgr_png(frame_directory / "overlay.png", overlay)
        _write_frame_birdseye_image(
            frame_directory,
            birdseye_frame,
            tuple(birdseye_boxes),
            birdseye_points,
            pair,
            skipped,
        )

    write_jsonl(output_directory / "results.jsonl", result_records)
    write_jsonl(output_directory / "bev_results.jsonl", birdseye_records)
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
    if settings.box_fit_mode == "geometric_reasoning":
        result.class_prior_mode = "fixed_class_dimensions"
        result.obb_method = "deep3dbox_geometric_reasoning"
    elif settings.box_fit_mode == "2d_constrained":
        result.class_prior_mode = "fixed_class_dimensions"
        result.obb_method = "ground_aligned_2d_constrained_class_box"
    else:
        result.class_prior_mode = settings.class_prior_mode
        result.obb_method = "ground_aligned_minimum_area_rectangle"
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
        fitted_box = _fit_detection_box(
            fitted_points,
            detection,
            calibration,
            ground_plane,
            settings,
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


def _fit_detection_box(
    points: np.ndarray,
    detection: VehicleDetection,
    calibration: CaptureCalibration,
    ground_plane: GroundPlane,
    settings: ProcessingSettings,
) -> OrientedBox:
    """Select the configured box-fitting strategy for one vehicle detection."""
    if settings.box_fit_mode == "geometric_reasoning":
        return fit_geometric_reasoning_box(
            points,
            detection.bbox_xyxy,
            calibration.color_intrinsics,
            ground_plane,
            detection.vehicle_class,
        )
    if settings.box_fit_mode == "2d_constrained":
        return fit_2d_constrained_3d_box(
            points,
            detection.bbox_xyxy,
            calibration.color_intrinsics,
            ground_plane,
            detection.vehicle_class,
        )
    if settings.box_fit_mode == "cloud_obb":
        return fit_ground_aligned_obb(
            points,
            ground_plane,
            settings.obb_lower_percentile,
            settings.obb_upper_percentile,
            settings.obb_orientation_percentile,
            settings.ground_anchor_max_gap_m,
            detection.vehicle_class,
            settings.class_prior_mode,
        )
    raise BBox3DError(f"Unsupported box-fit mode: '{settings.box_fit_mode}'.")


def _build_vehicle_union_mask(
    detections: tuple[VehicleDetection, ...],
    image_width: int,
    image_height: int,
) -> np.ndarray | None:
    """Create one vehicle mask for ground-plane candidate exclusion."""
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
    """Estimate the road plane while excluding detected vehicle pixels."""
    arguments = (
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
    if vehicle_union_mask is None:
        return estimate_ground_plane(*arguments)
    try:
        return estimate_ground_plane(*arguments, exclusion_mask=vehicle_union_mask)
    except GroundPlaneError as error:
        LOGGER.debug("Ground-plane fallback without vehicle exclusion: %s", error)
        return estimate_ground_plane(*arguments)


def _remove_ground_points_from_vehicle_cloud(
    points: np.ndarray,
    ground_plane: GroundPlane,
    minimum_point_count: int,
) -> np.ndarray:
    """Keep masked points that clear the measured road surface."""
    vertical_axis = np.asarray(ground_plane.vertical_axis_camera, dtype=np.float64)
    signed_distance = points @ vertical_axis + ground_plane.offset_m
    above_ground = signed_distance < -GROUND_CLEARANCE_THRESHOLD_M
    if int(np.count_nonzero(above_ground)) < minimum_point_count:
        return points
    return points[above_ground]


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


def _build_frame_birdseye_frame(
    ground_plane: GroundPlane | None,
    pair: FramePair,
    skipped: list[str],
) -> BirdseyeFrame | None:
    """Create the optional frame BEV basis without changing 3D-box outcomes."""
    if ground_plane is None:
        return None
    try:
        return build_birdseye_frame(ground_plane)
    except ValueError as error:
        skipped.append(f"frame {pair.frame_index:06d}: BEV frame failed: {error}")
        LOGGER.warning("frame %06d: BEV frame failed: %s", pair.frame_index, error)
        return None


def _write_frame_birdseye_image(
    frame_directory: Path,
    birdseye_frame: BirdseyeFrame | None,
    birdseye_boxes: tuple[BirdseyeBox, ...],
    birdseye_points: dict[int, np.ndarray],
    pair: FramePair,
    skipped: list[str],
) -> None:
    """Render the derived BEV PNG for a frame that has a usable road plane."""
    if birdseye_frame is None:
        return
    try:
        image = render_birdseye_image(birdseye_boxes, birdseye_points)
        write_bgr_png(frame_directory / "birdseye.png", image)
    except (OptionalDependencyError, OSError, ValueError) as error:
        skipped.append(f"frame {pair.frame_index:06d}: BEV image failed: {error}")
        LOGGER.warning("frame %06d: BEV image failed: %s", pair.frame_index, error)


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
        "pipeline_version": "0.8.0",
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
            "method": "dominant_plane_ransac",
            "vertical_axis": "ground-plane normal oriented toward positive camera Y",
            "ground_points_removed_from_vehicle_cloud": True,
        },
        "box_fitting": {
            "mode": settings.box_fit_mode,
            "geometric_reasoning_method": "Deep3DBox-style yaw search with weighted least-squares 2D, ground, and front-depth translation",
            "2d_constrained_method": "class dimensions plus front-depth, ground, and 2D projection constraints",
            "cloud_obb_method": "horizontal minimum-area rectangle",
        },
        "birdseye_output": {
            "enabled": True,
            "schema_version": "bev-bounding-box-v1",
            "coordinate_frame": "color-camera origin projected onto ground plane; X right, Y forward, Z up",
            "image": "frames/<frame_index>_<timestamp>/birdseye.png",
            "results": "bev_results.jsonl",
        },
        "class_size_prior": {
            "mode": (
                "fixed_class_dimensions"
                if settings.box_fit_mode in {"geometric_reasoning", "2d_constrained"}
                else settings.class_prior_mode
            ),
            "applied_only_when_mode_is_complete": settings.box_fit_mode == "cloud_obb",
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


