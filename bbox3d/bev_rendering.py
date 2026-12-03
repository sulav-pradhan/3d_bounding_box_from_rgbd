"""Bird's-eye-view image rendering isolated from box fitting and output I/O."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bbox3d.bev import BirdseyeBox
from bbox3d.errors import OptionalDependencyError


@dataclass(frozen=True)
class BirdseyeCanvas:
    """The deterministic world-to-pixel mapping for one BEV image."""

    x_min_m: float
    y_max_m: float
    pixels_per_m: float
    width_px: int
    height_px: int


def render_birdseye_image(
    boxes: tuple[BirdseyeBox, ...],
    point_clouds_m_bev: dict[int, np.ndarray],
) -> np.ndarray:
    """Render BEV footprints and optional fitted point clouds into one BGR image."""
    cv2 = _opencv()
    canvas = build_birdseye_canvas(boxes, point_clouds_m_bev)
    image = np.full((canvas.height_px, canvas.width_px, 3), (26, 26, 26), dtype=np.uint8)
    _draw_grid(image, canvas, cv2)
    _draw_origin_axes(image, canvas, cv2)
    for box in boxes:
        color = _color_for_detection(box.detection_id)
        points = point_clouds_m_bev.get(box.detection_id)
        if points is not None:
            _draw_points(image, points, canvas, color, cv2)
        _draw_box(image, box, canvas, color, cv2)
    _draw_title(image, cv2)
    _draw_scale_bar(image, canvas, cv2)
    return image


def build_birdseye_canvas(
    boxes: tuple[BirdseyeBox, ...],
    point_clouds_m_bev: dict[int, np.ndarray],
) -> BirdseyeCanvas:
    """Choose bounded image dimensions and a world-to-pixel scale for BEV data."""
    xy_coordinates = [np.asarray(((0.0, 0.0),), dtype=np.float64)]
    for box in boxes:
        xy_coordinates.append(np.asarray(box.footprint_xy_m, dtype=np.float64))
        xy_coordinates.append(np.asarray((box.center_m_bev[:2],), dtype=np.float64))
    for points in point_clouds_m_bev.values():
        valid_points = _finite_points(points)
        if valid_points.shape[0]:
            stride = max(1, valid_points.shape[0] // 2_000)
            xy_coordinates.append(valid_points[::stride, :2])
    combined_xy = np.vstack(xy_coordinates)
    x_min, y_min = np.min(combined_xy, axis=0)
    x_max, y_max = np.max(combined_xy, axis=0)
    x_min, x_max = _minimum_span(float(x_min), float(x_max), 6.0)
    y_min, y_max = _minimum_span(float(y_min), float(y_max), 6.0)
    margin_m = 2.0
    x_min -= margin_m
    x_max += margin_m
    y_min -= margin_m
    y_max += margin_m
    x_span = x_max - x_min
    y_span = y_max - y_min
    pixels_per_m = min(120.0, max(40.0, 1_400.0 / max(x_span, y_span)))
    padding_px = 44
    return BirdseyeCanvas(
        x_min_m=x_min,
        y_max_m=y_max,
        pixels_per_m=pixels_per_m,
        width_px=int(round(x_span * pixels_per_m)) + 2 * padding_px,
        height_px=int(round(y_span * pixels_per_m)) + 2 * padding_px,
    )


def world_xy_to_pixel(points_xy_m: np.ndarray, canvas: BirdseyeCanvas) -> np.ndarray:
    """Map BEV right-forward coordinates to integer BGR-image pixels."""
    points = np.asarray(points_xy_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
        raise ValueError("BEV image projection requires finite N by 2 coordinates")
    padding_px = 44
    pixel_x = (points[:, 0] - canvas.x_min_m) * canvas.pixels_per_m + padding_px
    pixel_y = (canvas.y_max_m - points[:, 1]) * canvas.pixels_per_m + padding_px
    return np.rint(np.column_stack((pixel_x, pixel_y))).astype(np.int32)


def _minimum_span(minimum: float, maximum: float, required_span_m: float) -> tuple[float, float]:
    span = maximum - minimum
    if span >= required_span_m:
        return minimum, maximum
    center = (minimum + maximum) / 2.0
    half_span = required_span_m / 2.0
    return center - half_span, center + half_span


def _finite_points(points: np.ndarray) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float64)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError("BEV rendering requires point clouds shaped N by 3")
    return points_array[np.all(np.isfinite(points_array), axis=1)]


def _draw_grid(image: np.ndarray, canvas: BirdseyeCanvas, cv2: object) -> None:
    x_start = int(np.floor(canvas.x_min_m))
    x_end = int(np.ceil(canvas.x_min_m + (canvas.width_px - 88) / canvas.pixels_per_m))
    y_start = int(np.floor(canvas.y_max_m - (canvas.height_px - 88) / canvas.pixels_per_m))
    y_end = int(np.ceil(canvas.y_max_m))
    for x_coordinate in range(x_start, x_end + 1):
        pixels = world_xy_to_pixel(
            np.asarray(((x_coordinate, y_start), (x_coordinate, y_end)), dtype=np.float64),
            canvas,
        )
        cv2.line(image, tuple(pixels[0]), tuple(pixels[1]), (48, 48, 48), 1)
    for y_coordinate in range(y_start, y_end + 1):
        pixels = world_xy_to_pixel(
            np.asarray(((x_start, y_coordinate), (x_end, y_coordinate)), dtype=np.float64),
            canvas,
        )
        cv2.line(image, tuple(pixels[0]), tuple(pixels[1]), (48, 48, 48), 1)


def _draw_origin_axes(image: np.ndarray, canvas: BirdseyeCanvas, cv2: object) -> None:
    origin = world_xy_to_pixel(np.asarray(((0.0, 0.0),), dtype=np.float64), canvas)[0]
    x_endpoint = world_xy_to_pixel(np.asarray(((1.0, 0.0),), dtype=np.float64), canvas)[0]
    y_endpoint = world_xy_to_pixel(np.asarray(((0.0, 1.0),), dtype=np.float64), canvas)[0]
    cv2.circle(image, tuple(origin), 4, (235, 235, 235), -1)
    cv2.arrowedLine(image, tuple(origin), tuple(x_endpoint), (70, 175, 255), 2, tipLength=0.16)
    cv2.arrowedLine(image, tuple(origin), tuple(y_endpoint), (80, 225, 80), 2, tipLength=0.16)
    cv2.putText(image, "+X right", tuple(x_endpoint + np.asarray((6, -6))), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70, 175, 255), 1, cv2.LINE_AA)
    cv2.putText(image, "+Y forward", tuple(y_endpoint + np.asarray((6, -6))), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 225, 80), 1, cv2.LINE_AA)


def _draw_points(
    image: np.ndarray,
    points_m_bev: np.ndarray,
    canvas: BirdseyeCanvas,
    color: tuple[int, int, int],
    cv2: object,
) -> None:
    points = _finite_points(points_m_bev)
    if points.shape[0] == 0:
        return
    stride = max(1, points.shape[0] // 2_500)
    pixels = world_xy_to_pixel(points[::stride, :2], canvas)
    height, width = image.shape[:2]
    inside = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )
    for pixel in pixels[inside]:
        cv2.circle(image, tuple(pixel), 1, color, -1)


def _draw_box(
    image: np.ndarray,
    box: BirdseyeBox,
    canvas: BirdseyeCanvas,
    color: tuple[int, int, int],
    cv2: object,
) -> None:
    footprint = world_xy_to_pixel(np.asarray(box.footprint_xy_m, dtype=np.float64), canvas)
    cv2.polylines(image, [footprint.reshape((-1, 1, 2))], True, color, 3, cv2.LINE_AA)
    center_xy = np.asarray(box.center_m_bev[:2], dtype=np.float64)
    heading_xy = np.asarray(box.heading_vector_xy_bev, dtype=np.float64)
    arrow_end = center_xy + heading_xy * max(0.75, box.extent_m[0] * 0.35)
    center_pixel, arrow_pixel = world_xy_to_pixel(
        np.asarray((center_xy, arrow_end), dtype=np.float64),
        canvas,
    )
    cv2.arrowedLine(image, tuple(center_pixel), tuple(arrow_pixel), color, 2, tipLength=0.20)
    label = f"{box.detection_id}: {box.vehicle_class}"
    cv2.putText(
        image,
        label,
        tuple(center_pixel + np.asarray((7, -7))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        1,
        cv2.LINE_AA,
    )


def _draw_title(image: np.ndarray, cv2: object) -> None:
    cv2.putText(
        image,
        "Bird's-eye view | ground-aligned | metres",
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 235, 235),
        2,
        cv2.LINE_AA,
    )


def _draw_scale_bar(image: np.ndarray, canvas: BirdseyeCanvas, cv2: object) -> None:
    scale_m = _scale_bar_m((canvas.width_px - 88) / canvas.pixels_per_m)
    length_px = int(round(scale_m * canvas.pixels_per_m))
    left = 56
    bottom = canvas.height_px - 24
    cv2.line(image, (left, bottom), (left + length_px, bottom), (235, 235, 235), 3)
    cv2.line(image, (left, bottom - 5), (left, bottom + 5), (235, 235, 235), 2)
    cv2.line(image, (left + length_px, bottom - 5), (left + length_px, bottom + 5), (235, 235, 235), 2)
    cv2.putText(image, f"{scale_m:g} m", (left, bottom - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)


def _scale_bar_m(available_width_m: float) -> float:
    target = max(available_width_m / 5.0, 0.1)
    candidates = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    return max(value for value in candidates if value <= target)


def _color_for_detection(detection_id: int) -> tuple[int, int, int]:
    colors = ((30, 220, 255), (255, 120, 30), (80, 220, 80), (210, 80, 230))
    return colors[detection_id % len(colors)]


def _opencv() -> object:
    try:
        import cv2
    except ImportError as error:
        raise OptionalDependencyError(
            "OpenCV is required for BEV rendering; install requirements-bbox3d.txt"
        ) from error
    return cv2
