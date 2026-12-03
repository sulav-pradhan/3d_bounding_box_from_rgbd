"""Derived artifact serialization and visualization output."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from bbox3d.errors import OptionalDependencyError, OutputConfigConflictError
from bbox3d.depth import create_detection_mask
from bbox3d.models import (
    CameraIntrinsics,
    DepthSelection,
    DetectionResult,
    OrientedBox,
    VehicleDetection,
)
from bbox3d.obb import box_corners_camera

BOX_EDGES = (
    (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
    (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
)


def ensure_output_config(output_directory: Path, configuration: dict[str, Any]) -> None:
    """Write immutable provenance or fail if a different run already owns it."""
    output_directory.mkdir(parents=True, exist_ok=True)
    config_path = output_directory / "config.json"
    if config_path.is_file():
        try:
            existing = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise OutputConfigConflictError(
                f"Cannot read existing processing config '{config_path}': {error}"
            ) from error
        if existing != configuration:
            raise OutputConfigConflictError(
                f"'{config_path}' records different processing settings; choose a clean "
                "bbox_3d output directory before changing model or settings"
            )
        return
    write_json(config_path, configuration)


def write_json(file_path: Path, value: Any) -> None:
    """Atomically write one UTF-8 JSON document."""
    _atomic_write_text(file_path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_jsonl(file_path: Path, records: Iterable[dict[str, Any]]) -> None:
    """Atomically replace JSONL output with the records from the current run."""
    lines = [json.dumps(record, sort_keys=True, allow_nan=False) for record in records]
    _atomic_write_text(file_path, "\n".join(lines) + ("\n" if lines else ""))


def write_bgr_png(file_path: Path, image: np.ndarray) -> None:
    """Write one BGR image as a PNG with an explicit failure context."""
    cv2 = _opencv()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(file_path), image):
        raise OSError(f"Unable to write PNG image '{file_path}'")


def write_mask(file_path: Path, mask: np.ndarray) -> None:
    """Write a boolean mask as an 8-bit black-and-white PNG."""
    cv2 = _opencv()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(file_path), mask.astype(np.uint8) * 255):
        raise OSError(f"Unable to write mask image '{file_path}'")


def write_masked_depth(file_path: Path, selection: DepthSelection) -> None:
    """Write derived masked depth while retaining the source uint16 units."""
    cv2 = _opencv()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(file_path), selection.masked_depth_units):
        raise OSError(f"Unable to write masked-depth image '{file_path}'")


def write_cloud_ply(file_path: Path, points: np.ndarray) -> None:
    """Write an ASCII PLY point cloud whose coordinates are metres."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="ascii", newline="\n") as ply_file:
        ply_file.write("ply\nformat ascii 1.0\n")
        ply_file.write(f"element vertex {points.shape[0]}\n")
        ply_file.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        for point in points:
            ply_file.write(f"{point[0]:.7f} {point[1]:.7f} {point[2]:.7f}\n")


def draw_detection_overlay(
    rgb_bgr: np.ndarray,
    detections: tuple[VehicleDetection, ...],
    boxes: dict[int, OrientedBox],
    statuses: dict[int, str],
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Create a deterministic RGB overlay with masks, boxes, and labels."""
    cv2 = _opencv()
    overlay = rgb_bgr.copy()
    colors = ((30, 220, 255), (255, 120, 30), (80, 220, 80), (210, 80, 230))
    for detection in detections:
        color = colors[detection.detection_id % len(colors)]
        source_mask = create_detection_mask(detection, rgb_bgr.shape[1], rgb_bgr.shape[0])
        overlay[source_mask] = (
            0.55 * overlay[source_mask] + 0.45 * np.asarray(color)
        ).astype(np.uint8)
        x1, y1, x2, y2 = detection.bbox_xyxy
        cv2.rectangle(overlay, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), color, 2)
        label = f"{detection.vehicle_class} {detection.confidence:.2f}"
        cv2.putText(overlay, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        box = boxes.get(detection.detection_id)
        if box is not None:
            edge_color = (40, 230, 60) if statuses.get(detection.detection_id) == "accepted" else (0, 165, 255)
            projected = _project_corners(box_corners_camera(box), intrinsics)
            for first, second in BOX_EDGES:
                if projected[first] is None or projected[second] is None:
                    continue
                cv2.line(overlay, projected[first], projected[second], edge_color, 2)
    return overlay


def write_detection_artifacts(
    detection_directory: Path,
    detection: VehicleDetection,
    selection: DepthSelection,
    result: DetectionResult,
    filtered_points: np.ndarray,
    save_clouds: bool,
    fused_points: np.ndarray | None = None,
) -> None:
    """Persist one detection's masks, depth, JSON, and optional point clouds."""
    detection_directory.mkdir(parents=True, exist_ok=True)
    write_mask(detection_directory / "mask.png", selection.source_mask)
    write_mask(detection_directory / "sampling_mask.png", selection.sampling_mask)
    write_masked_depth(detection_directory / "masked_depth.png", selection)
    write_json(detection_directory / "result.json", result.to_record())
    if save_clouds and filtered_points.shape[0]:
        write_cloud_ply(detection_directory / "cloud.ply", filtered_points)
    if save_clouds and fused_points is not None and fused_points.shape[0]:
        write_cloud_ply(detection_directory / "fused_cloud.ply", fused_points)


def _project_corners(
    corners_camera: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> list[tuple[int, int] | None]:
    projected: list[tuple[int, int] | None] = []
    for x_value, y_value, z_value in corners_camera:
        if z_value <= 0:
            projected.append(None)
            continue
        pixel_x = int(round(intrinsics.fx * x_value / z_value + intrinsics.ppx))
        pixel_y = int(round(intrinsics.fy * y_value / z_value + intrinsics.ppy))
        projected.append((pixel_x, pixel_y))
    return projected


def _opencv() -> Any:
    try:
        import cv2
    except ImportError as error:
        raise OptionalDependencyError(
            "OpenCV is required for PNG output; install requirements-bbox3d.txt"
        ) from error
    return cv2


def _atomic_write_text(file_path: Path, contents: str) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{file_path.name}.", suffix=".tmp", dir=file_path.parent
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as temporary_file:
            temporary_file.write(contents)
        os.replace(temporary_name, file_path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
