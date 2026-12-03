"""Capture discovery, calibration parsing, and frame loading."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bbox3d.errors import DatasetError
from bbox3d.models import (
    CameraIntrinsics,
    CaptureCalibration,
    FramePair,
    LoadedFrame,
)

RGB_PATTERN = re.compile(r"^rgb_(\d+)_(\d+)\.png$")
ALIGNED_DEPTH_PATTERN = re.compile(r"^depth_aligned_(\d+)_(\d+)\.png$")


@dataclass(frozen=True)
class PairDiscovery:
    pairs: tuple[FramePair, ...]
    skipped: tuple[str, ...]


@dataclass(frozen=True)
class FrameAudit:
    frame_index: int
    timestamp_us: int
    rgb_size: tuple[int, int]
    depth_size: tuple[int, int]
    depth_dtype: str
    valid_depth_fraction: float


class CaptureReader:
    """Read RGB, aligned depth, and calibration from one capture directory."""

    def __init__(self, capture_path: Path) -> None:
        self.capture_path = capture_path.resolve()
        self.capture_id = self.capture_path.name

    def load_calibration(self) -> CaptureCalibration:
        """Load the saved color intrinsics and depth scale for this capture."""
        calibration_path = self.capture_path / "calibration.json"
        try:
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
            intrinsics_data = calibration["color_intrinsics"]
            intrinsics = CameraIntrinsics(
                width=int(intrinsics_data["width"]),
                height=int(intrinsics_data["height"]),
                fx=float(intrinsics_data["fx"]),
                fy=float(intrinsics_data["fy"]),
                ppx=float(intrinsics_data["ppx"]),
                ppy=float(intrinsics_data["ppy"]),
            )
            depth_scale = float(calibration["depth_scale_meters_per_unit"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise DatasetError(
                f"Capture '{self.capture_id}' has invalid calibration at "
                f"'{calibration_path}': {error}"
            ) from error

        if intrinsics.width <= 0 or intrinsics.height <= 0:
            raise DatasetError(f"Capture '{self.capture_id}' has non-positive color dimensions")
        intrinsic_values = (intrinsics.fx, intrinsics.fy, intrinsics.ppx, intrinsics.ppy)
        if not all(math.isfinite(value) for value in intrinsic_values):
            raise DatasetError(f"Capture '{self.capture_id}' has non-finite color intrinsics")
        if intrinsics.fx <= 0 or intrinsics.fy <= 0:
            raise DatasetError(f"Capture '{self.capture_id}' has non-positive color focal length")
        if not math.isfinite(depth_scale) or depth_scale <= 0:
            raise DatasetError(f"Capture '{self.capture_id}' has a non-positive depth scale")
        return CaptureCalibration(depth_scale, intrinsics)

    def discover_frame_pairs(self) -> PairDiscovery:
        """Match RGB and aligned-depth files by their frame and timestamp suffix."""
        rgb_directory = self.capture_path / "rgb"
        depth_directory = self.capture_path / "depth_aligned_to_rgb"
        if not rgb_directory.is_dir():
            raise DatasetError(f"Capture '{self.capture_id}' is missing '{rgb_directory.name}/'")
        if not depth_directory.is_dir():
            raise DatasetError(f"Capture '{self.capture_id}' is missing '{depth_directory.name}/'")

        rgb_files = _index_files(rgb_directory, RGB_PATTERN)
        depth_files = _index_files(depth_directory, ALIGNED_DEPTH_PATTERN)
        skipped: list[str] = []
        skipped.extend(_unrecognized_filename_reasons(rgb_directory, RGB_PATTERN, "RGB"))
        skipped.extend(
            _unrecognized_filename_reasons(
                depth_directory,
                ALIGNED_DEPTH_PATTERN,
                "aligned-depth",
            )
        )
        for suffix in sorted(rgb_files.keys() - depth_files.keys()):
            skipped.append(f"Missing aligned depth for rgb suffix '{suffix}'")
        for suffix in sorted(depth_files.keys() - rgb_files.keys()):
            skipped.append(f"Missing RGB frame for aligned-depth suffix '{suffix}'")

        pairs = tuple(
            FramePair(
                frame_index=int(suffix.split("_", maxsplit=1)[0]),
                timestamp_suffix=suffix.split("_", maxsplit=1)[1],
                timestamp_us=_timestamp_to_microseconds(suffix.split("_", maxsplit=1)[1]),
                rgb_path=rgb_files[suffix],
                aligned_depth_path=depth_files[suffix],
            )
            for suffix in sorted(rgb_files.keys() & depth_files.keys())
        )
        if not pairs:
            skipped.append("No matched RGB/aligned-depth frame pairs were found")
        return PairDiscovery(pairs, tuple(skipped))

    def load_frame(self, pair: FramePair, calibration: CaptureCalibration) -> LoadedFrame:
        """Decode a pair and validate its image geometry and storage types."""
        try:
            import cv2
        except ImportError as error:
            raise DatasetError(
                "OpenCV is required to read capture PNG files; install "
                "requirements-bbox3d.txt"
            ) from error

        rgb_bgr = cv2.imread(str(pair.rgb_path), cv2.IMREAD_COLOR)
        depth_units = cv2.imread(str(pair.aligned_depth_path), cv2.IMREAD_UNCHANGED)
        if rgb_bgr is None:
            raise DatasetError(f"Unable to decode RGB image '{pair.rgb_path}'")
        if depth_units is None:
            raise DatasetError(f"Unable to decode aligned depth '{pair.aligned_depth_path}'")
        if rgb_bgr.dtype != np.uint8 or rgb_bgr.ndim != 3 or rgb_bgr.shape[2] != 3:
            raise DatasetError(f"RGB image '{pair.rgb_path}' is not an 8-bit, 3-channel image")
        if depth_units.dtype != np.uint16 or depth_units.ndim != 2:
            raise DatasetError(f"Aligned depth '{pair.aligned_depth_path}' is not a uint16 image")
        if rgb_bgr.shape[:2] != depth_units.shape:
            raise DatasetError(
                f"RGB/depth dimensions differ for suffix '{pair.timestamp_suffix}': "
                f"{rgb_bgr.shape[1]}x{rgb_bgr.shape[0]} vs "
                f"{depth_units.shape[1]}x{depth_units.shape[0]}"
            )
        expected_shape = (calibration.color_intrinsics.height, calibration.color_intrinsics.width)
        if rgb_bgr.shape[:2] != expected_shape:
            raise DatasetError(
                f"Frame '{pair.timestamp_suffix}' is {rgb_bgr.shape[1]}x{rgb_bgr.shape[0]}, "
                f"but saved color intrinsics describe "
                f"{calibration.color_intrinsics.width}x{calibration.color_intrinsics.height}"
            )
        return LoadedFrame(pair, rgb_bgr, depth_units)

    def audit_frame(self, pair: FramePair, calibration: CaptureCalibration) -> FrameAudit:
        """Return source dimensions and valid-depth coverage for one frame pair."""
        frame = self.load_frame(pair, calibration)
        depth_size = (int(frame.aligned_depth_units.shape[1]), int(frame.aligned_depth_units.shape[0]))
        valid_fraction = float(np.count_nonzero(frame.aligned_depth_units) / frame.aligned_depth_units.size)
        return FrameAudit(
            frame_index=pair.frame_index,
            timestamp_us=pair.timestamp_us,
            rgb_size=(int(frame.rgb_bgr.shape[1]), int(frame.rgb_bgr.shape[0])),
            depth_size=depth_size,
            depth_dtype=str(frame.aligned_depth_units.dtype),
            valid_depth_fraction=valid_fraction,
        )


def discover_capture_directories(input_path: Path) -> tuple[Path, ...]:
    """Resolve a capture directory or its immediate child capture directories."""
    resolved = input_path.expanduser().resolve()
    if not resolved.exists():
        raise DatasetError(f"Input path does not exist: '{resolved}'")
    if (resolved / "calibration.json").is_file():
        return (resolved,)
    captures = tuple(
        sorted(
            child
            for child in resolved.iterdir()
            if child.is_dir() and (child / "calibration.json").is_file()
        )
    )
    if not captures:
        raise DatasetError(
            f"'{resolved}' is neither a capture directory nor a directory containing captures"
        )
    return captures


def select_frame_pairs(
    discovery: PairDiscovery,
    frame_index: int | None,
) -> PairDiscovery:
    """Keep all discovered pairs or select exactly one requested frame index."""
    if frame_index is None:
        return discovery
    if frame_index < 0:
        raise DatasetError("Frame index must be zero or greater")
    selected_pairs = tuple(pair for pair in discovery.pairs if pair.frame_index == frame_index)
    if not selected_pairs:
        raise DatasetError(f"No matched RGB/aligned-depth pair has frame index {frame_index}")
    return PairDiscovery(selected_pairs, discovery.skipped)


def _index_files(directory: Path, pattern: re.Pattern[str]) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for file_path in sorted(directory.glob("*.png")):
        match = pattern.match(file_path.name)
        if match is None:
            continue
        suffix = f"{match.group(1)}_{match.group(2)}"
        if suffix in indexed:
            raise DatasetError(f"Duplicate frame suffix '{suffix}' in '{directory}'")
        indexed[suffix] = file_path
    return indexed


def _unrecognized_filename_reasons(
    directory: Path,
    pattern: re.Pattern[str],
    stream_name: str,
) -> list[str]:
    return [
        f"Ignored unrecognized {stream_name} filename '{file_path.name}'"
        for file_path in sorted(directory.glob("*.png"))
        if pattern.match(file_path.name) is None
    ]


def _timestamp_to_microseconds(timestamp_text: str) -> int:
    """Normalize nanosecond filename timestamps to the JSON microsecond field."""
    timestamp_value = int(timestamp_text)
    if len(timestamp_text) >= 18:
        return timestamp_value // 1_000
    return timestamp_value
