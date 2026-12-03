from __future__ import annotations

import itertools
import json
from pathlib import Path

import cv2
import numpy as np


REFERENCE_PATH = Path(
    r"Data\capture_20260918_132711_411191_01\bbox_3d\frame_000000\results.jsonl"
)
RADAR_PATH = Path(
    r"Data\capture_20260918_132711_411191_01\bbox_radar\frame_010_results.jsonl"
)
OVERLAY_PATH = Path(
    r"Data\capture_20260918_132711_411191_01\bbox_3d\frame_000000"
    r"\frames\000000_1789752442750848512\overlay.png"
)
OUTPUT_PATH = OVERLAY_PATH.with_name("overlay_radar_detection_001.png")

BOX_EDGES = (
    (0, 1), (0, 2), (0, 4),
    (1, 3), (1, 5),
    (2, 3), (2, 6),
    (3, 7),
    (4, 5), (4, 6),
    (5, 7),
    (6, 7),
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file_handle:
        return [json.loads(line) for line in file_handle if line.strip()]


def find_accepted_reference(records: list[dict], frame_index: int) -> dict:
    for record in records:
        if record["source"]["frame_index"] != frame_index:
            continue
        if record["quality"]["status"] == "accepted":
            return record
    raise ValueError(f"No accepted RGB-D reference box for frame {frame_index}.")


def find_radar_detection(records: list[dict], detection_index: int) -> dict:
    for record in records:
        if record["detection_index"] != detection_index:
            continue
        if record["status"] == "accepted":
            return record
    raise ValueError(f"No accepted radar detection {detection_index}.")


def create_box_corners(
    center_m_camera: np.ndarray,
    extent_m: np.ndarray,
    rotation_matrix_camera: np.ndarray,
) -> np.ndarray:
    half_extent = extent_m / 2.0
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=3)))
    local_corners = signs * half_extent
    return local_corners @ rotation_matrix_camera.T + center_m_camera


def project_points(
    camera_points_m: np.ndarray,
    fx: float,
    fy: float,
    ppx: float,
    ppy: float,
) -> np.ndarray:
    if np.any(camera_points_m[:, 2] <= 0.0):
        raise ValueError("A radar box corner is behind the camera.")

    u = fx * camera_points_m[:, 0] / camera_points_m[:, 2] + ppx
    v = fy * camera_points_m[:, 1] / camera_points_m[:, 2] + ppy
    return np.column_stack((u, v))


reference_records = read_jsonl(REFERENCE_PATH)
radar_records = read_jsonl(RADAR_PATH)

radar_box = find_radar_detection(radar_records, detection_index=1)
reference_box = find_accepted_reference(
    reference_records,
    frame_index=radar_box["frame_index"],
)

intrinsics = reference_box["calibration"]["color_intrinsics"]

center = np.asarray(radar_box["center_m_camera"], dtype=np.float64)
extent = np.asarray(radar_box["extent_m"], dtype=np.float64)
rotation = np.asarray(radar_box["rotation_matrix_camera"], dtype=np.float64)

corners_3d = create_box_corners(center, extent, rotation)
corners_2d = project_points(
    corners_3d,
    intrinsics["fx"],
    intrinsics["fy"],
    intrinsics["ppx"],
    intrinsics["ppy"],
)

image = cv2.imread(str(OVERLAY_PATH))
if image is None:
    raise FileNotFoundError(f"Could not read overlay image: {OVERLAY_PATH}")

for start_index, end_index in BOX_EDGES:
    start = tuple(np.rint(corners_2d[start_index]).astype(int))
    end = tuple(np.rint(corners_2d[end_index]).astype(int))
    cv2.line(image, start, end, (0, 0, 255), 3, cv2.LINE_AA)

label_position = tuple(np.rint(corners_2d.mean(axis=0)).astype(int))
cv2.putText(
    image,
    "radar 1",
    label_position,
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 0, 255),
    2,
    cv2.LINE_AA,
)

if not cv2.imwrite(str(OUTPUT_PATH), image):
    raise OSError(f"Could not write output image: {OUTPUT_PATH}")

print(f"Wrote {OUTPUT_PATH}")