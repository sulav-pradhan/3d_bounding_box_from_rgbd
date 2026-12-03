from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


REFERENCE_PATH = Path(
    r"Data\capture_20260918_132711_411191_01\bbox_3d\frame_000010\results.jsonl"
)
RADAR_PATH = Path(
    r"Data\capture_20260918_132711_411191_01\bbox_radar\frame_010_results_plustMinus40.jsonl"
)
OUTPUT_PATH = Path("rgbd_radar_boxes_camera_xyz.png")

EDGES = (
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


def create_corners(record: dict) -> np.ndarray:
    center = np.asarray(record["center_m_camera"], dtype=np.float64)
    extent = np.asarray(record["extent_m"], dtype=np.float64)
    rotation = np.asarray(record["rotation_matrix_camera"], dtype=np.float64)

    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=3)))
    local_corners = signs * (extent / 2.0)
    return local_corners @ rotation.T + center


def draw_box(axes, corners: np.ndarray, color: str, label: str) -> None:
    for edge_index, (start_index, end_index) in enumerate(EDGES):
        segment = corners[[start_index, end_index]]
        axes.plot(
            segment[:, 0],
            segment[:, 1],
            segment[:, 2],
            color=color,
            linewidth=2.5,
            label=label if edge_index == 0 else None,
        )


reference_records = read_jsonl(REFERENCE_PATH)
radar_records = read_jsonl(RADAR_PATH)

reference = next(
    record
    for record in reference_records
    if record["quality"]["status"] == "accepted"
)

radar = next(
    record
    for record in radar_records
    if record["detection_index"] == 1 and record["status"] == "accepted"
)

reference_corners = create_corners(reference)
radar_corners = create_corners(radar)

figure = plt.figure(figsize=(10, 8))
axes = figure.add_subplot(projection="3d")

draw_box(axes, reference_corners, "limegreen", "RGB-D reference car")
draw_box(axes, radar_corners, "red", "Radar detection 1")

reference_center = np.asarray(reference["center_m_camera"])
radar_center = np.asarray(radar["center_m_camera"])

axes.scatter(*reference_center, color="limegreen", s=50)
axes.scatter(*radar_center, color="red", s=50)

all_corners = np.vstack((reference_corners, radar_corners))
minimum = all_corners.min(axis=0)
maximum = all_corners.max(axis=0)
padding = 0.25

axes.set_xlim(minimum[0] - padding, maximum[0] + padding)
axes.set_ylim(minimum[1] - padding, maximum[1] + padding)
axes.set_zlim(minimum[2] - padding, maximum[2] + padding)
axes.set_box_aspect(maximum - minimum)

axes.set_xlabel("Camera X: right (m)")
axes.set_ylabel("Camera Y: down (m)")
axes.set_zlabel("Camera Z: forward (m)")
axes.set_title("RGB-D and Radar 3D Boxes in Camera Coordinates")
axes.legend()

plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
print(f"Wrote {OUTPUT_PATH}")