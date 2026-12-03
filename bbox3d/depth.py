"""Pure depth-mask selection and unit conversion."""

from __future__ import annotations

import numpy as np

from bbox3d.errors import OptionalDependencyError
from bbox3d.models import DepthSelection, VehicleDetection


def select_vehicle_depth(
    depth_units: np.ndarray,
    detection: VehicleDetection,
    depth_scale_meters_per_unit: float,
    depth_min_m: float,
    depth_max_m: float,
    mad_multiplier: float | None = 3.0,
    mask_erosion_pixels: int = 4,
    depth_discontinuity_threshold_m: float = 0.12,
    depth_discontinuity_min_neighbors: int = 2,
) -> DepthSelection:
    """Select valid vehicle pixels and return a zeroed derived depth image."""
    image_height, image_width = depth_units.shape
    source_mask = create_detection_mask(detection, image_width, image_height)
    sampling_mask = erode_mask(source_mask, mask_erosion_pixels)
    source_pixel_count = int(np.count_nonzero(source_mask))
    sampling_pixel_count = int(np.count_nonzero(sampling_mask))
    depth_meters = depth_units.astype(np.float32) * depth_scale_meters_per_unit
    valid_mask = (
        sampling_mask
        & (depth_units > 0)
        & (depth_meters >= depth_min_m)
        & (depth_meters <= depth_max_m)
    )
    selection_method = detection.mask_source
    if mask_erosion_pixels > 0:
        selection_method = f"{selection_method}_eroded_{mask_erosion_pixels}px"

    if detection.mask is None:
        valid_mask = _keep_nearest_depth_cluster(valid_mask, depth_meters)
        selection_method = "bounding_box_nearest_depth_cluster"
        if mask_erosion_pixels > 0:
            selection_method = f"{selection_method}_eroded_{mask_erosion_pixels}px"

    before_discontinuity_count = int(np.count_nonzero(valid_mask))
    valid_mask = reject_depth_discontinuities(
        valid_mask,
        depth_meters,
        depth_discontinuity_threshold_m,
        depth_discontinuity_min_neighbors,
    )
    discontinuity_rejected_count = before_discontinuity_count - int(np.count_nonzero(valid_mask))
    if discontinuity_rejected_count:
        selection_method = f"{selection_method}_depth_discontinuity_filtered"

    initial_values = depth_meters[valid_mask]
    mad_rejected_count = 0
    if mad_multiplier is not None and initial_values.size:
        median = float(np.median(initial_values))
        mad = float(np.median(np.abs(initial_values - median)))
        # Flat visible panels need room for the vehicle surface that recedes in depth.
        radius = max(1.20, mad_multiplier * 1.4826 * mad)
        before_mad_count = int(np.count_nonzero(valid_mask))
        valid_mask &= (depth_meters >= median - radius) & (depth_meters <= median + radius)
        mad_rejected_count = before_mad_count - int(np.count_nonzero(valid_mask))
        selection_method = f"{selection_method}_mad_filtered"

    selected_depth = depth_meters[valid_mask]
    selected_count = int(selected_depth.size)
    valid_fraction = selected_count / source_pixel_count if source_pixel_count else 0.0
    depth_median = float(np.median(selected_depth)) if selected_count else None
    depth_mad = (
        float(np.median(np.abs(selected_depth - depth_median)))
        if selected_count and depth_median is not None
        else None
    )
    depth_spread = (
        float(np.max(selected_depth) - np.min(selected_depth)) if selected_count else None
    )
    masked_depth = np.where(valid_mask, depth_units, 0).astype(np.uint16)
    return DepthSelection(
        source_mask=source_mask,
        sampling_mask=sampling_mask,
        valid_mask=valid_mask,
        masked_depth_units=masked_depth,
        depth_meters=np.where(valid_mask, depth_meters, 0.0).astype(np.float32),
        valid_depth_fraction=float(valid_fraction),
        depth_median_m=depth_median,
        depth_mad_m=depth_mad,
        depth_spread_m=depth_spread,
        selected_pixel_count=selected_count,
        source_mask_pixel_count=source_pixel_count,
        sampling_mask_pixel_count=sampling_pixel_count,
        mask_erosion_removed_pixel_count=source_pixel_count - sampling_pixel_count,
        depth_discontinuity_rejected_pixel_count=discontinuity_rejected_count,
        mad_rejected_pixel_count=mad_rejected_count,
        selection_method=selection_method,
    )


def create_detection_mask(
    detection: VehicleDetection,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Return the original instance mask or its clipped detection-box fallback."""
    if detection.mask is not None:
        if detection.mask.shape != (image_height, image_width):
            raise ValueError(
                f"Detection mask has shape {detection.mask.shape}; expected "
                f"{(image_height, image_width)}"
            )
        return detection.mask.astype(bool, copy=False)
    x1, y1, x2, y2 = detection.bbox_xyxy
    box_mask = np.zeros((image_height, image_width), dtype=bool)
    box_mask[y1:y2, x1:x2] = True
    return box_mask


def erode_mask(source_mask: np.ndarray, erosion_pixels: int) -> np.ndarray:
    """Remove uncertain mask-boundary pixels before depth sampling."""
    if erosion_pixels <= 0:
        return source_mask.astype(bool, copy=True)
    try:
        import cv2
    except ImportError as error:
        raise OptionalDependencyError(
            "OpenCV is required for mask erosion; install requirements-bbox3d.txt"
        ) from error
    kernel_size = erosion_pixels * 2 + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.erode(source_mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def reject_depth_discontinuities(
    candidate_mask: np.ndarray,
    depth_meters: np.ndarray,
    threshold_m: float,
    minimum_agreeing_neighbors: int,
) -> np.ndarray:
    """Reject pixels whose local depth support contains a sharp discontinuity."""
    if threshold_m <= 0 or minimum_agreeing_neighbors <= 0:
        return candidate_mask
    if candidate_mask.shape != depth_meters.shape:
        raise ValueError("Depth discontinuity inputs must have matching dimensions")
    agreement_count = np.zeros(candidate_mask.shape, dtype=np.uint8)
    neighbor_count = np.zeros(candidate_mask.shape, dtype=np.uint8)
    for row_offset, column_offset in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        _accumulate_neighbor_support(
            candidate_mask,
            depth_meters,
            row_offset,
            column_offset,
            threshold_m,
            agreement_count,
            neighbor_count,
        )
    enough_support = neighbor_count >= minimum_agreeing_neighbors
    return candidate_mask & (~enough_support | (agreement_count >= minimum_agreeing_neighbors))


def _accumulate_neighbor_support(
    candidate_mask: np.ndarray,
    depth_meters: np.ndarray,
    row_offset: int,
    column_offset: int,
    threshold_m: float,
    agreement_count: np.ndarray,
    neighbor_count: np.ndarray,
) -> None:
    source_rows, neighbor_rows = _overlap_slices(candidate_mask.shape[0], row_offset)
    source_columns, neighbor_columns = _overlap_slices(candidate_mask.shape[1], column_offset)
    source_mask = candidate_mask[source_rows, source_columns]
    neighbor_mask = candidate_mask[neighbor_rows, neighbor_columns]
    usable_neighbor = source_mask & neighbor_mask
    neighbor_count[source_rows, source_columns] += usable_neighbor.astype(np.uint8)
    depth_delta = np.abs(
        depth_meters[source_rows, source_columns] - depth_meters[neighbor_rows, neighbor_columns]
    )
    agreement_count[source_rows, source_columns] += (
        usable_neighbor & (depth_delta <= threshold_m)
    ).astype(np.uint8)


def _overlap_slices(length: int, offset: int) -> tuple[slice, slice]:
    if offset >= 0:
        return slice(0, length - offset), slice(offset, length)
    return slice(-offset, length), slice(0, length + offset)


def _keep_nearest_depth_cluster(valid_mask: np.ndarray, depth_meters: np.ndarray) -> np.ndarray:
    """Keep the nearest sufficiently populated 10 cm depth band in a box ROI."""
    candidate_values = depth_meters[valid_mask]
    if candidate_values.size == 0:
        return valid_mask
    bin_ids = np.floor(candidate_values / 0.10).astype(np.int32)
    unique_bins, counts = np.unique(bin_ids, return_counts=True)
    minimum_cluster_size = max(20, int(np.ceil(candidate_values.size * 0.01)))
    populated = unique_bins[counts >= minimum_cluster_size]
    selected_bin = int(populated[0] if populated.size else unique_bins[0])
    cluster_values = candidate_values[bin_ids == selected_bin]
    cluster_median = float(np.median(cluster_values))
    cluster_mad = float(np.median(np.abs(cluster_values - cluster_median)))
    tolerance = max(0.15, 3.0 * 1.4826 * cluster_mad)
    return valid_mask & (np.abs(depth_meters - cluster_median) <= tolerance)
