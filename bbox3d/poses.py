"""Camera-pose loading for optional temporal cloud fusion."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from bbox3d.errors import PoseError


@dataclass(frozen=True)
class CameraPoseMap:
    """Provide camera-to-world transforms indexed by source frame number."""

    camera_to_world_by_frame: Mapping[int, np.ndarray]
    source_path: Path | None
    assume_static_camera: bool

    @property
    def pose_mode(self) -> str:
        """Return the provenance label for result diagnostics."""
        return "camera_pose_file" if self.source_path is not None else "assume_static_camera"

    def camera_to_world(self, frame_index: int) -> np.ndarray:
        """Return a validated transform for one source frame."""
        pose = self.camera_to_world_by_frame.get(frame_index)
        if pose is not None:
            return pose
        if self.assume_static_camera:
            return np.eye(4, dtype=np.float64)
        raise PoseError(f"Temporal fusion has no camera-to-world pose for frame {frame_index}")


def load_camera_pose_map(
    pose_path: Path | None,
    assume_static_camera: bool,
) -> CameraPoseMap:
    """Load indexed camera-to-world transforms or an explicit identity-pose mode."""
    if pose_path is None:
        if not assume_static_camera:
            raise PoseError(
                "Temporal fusion requires --camera-poses or --assume-static-camera"
            )
        return CameraPoseMap(MappingProxyType({}), None, True)
    resolved_path = pose_path.expanduser().resolve()
    try:
        document = json.loads(resolved_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PoseError(f"Cannot read camera pose file '{resolved_path}': {error}") from error
    entries = document.get("camera_to_world", document) if isinstance(document, dict) else None
    if not isinstance(entries, dict):
        raise PoseError("Camera pose file must be an object keyed by frame index")
    poses: dict[int, np.ndarray] = {}
    for frame_text, matrix_value in entries.items():
        try:
            frame_index = int(frame_text)
        except (TypeError, ValueError) as error:
            raise PoseError(f"Camera pose frame key '{frame_text}' is not an integer") from error
        if frame_index < 0:
            raise PoseError("Camera pose frame indices must be zero or greater")
        poses[frame_index] = validate_camera_to_world(matrix_value, frame_index)
    if not poses and not assume_static_camera:
        raise PoseError("Camera pose file does not contain any transforms")
    return CameraPoseMap(MappingProxyType(poses), resolved_path, assume_static_camera)


def validate_camera_to_world(matrix_value: object, frame_index: int) -> np.ndarray:
    """Validate one finite invertible homogeneous camera transform."""
    try:
        matrix = np.asarray(matrix_value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise PoseError(f"Camera pose for frame {frame_index} is not numeric") from error
    if matrix.shape != (4, 4):
        raise PoseError(f"Camera pose for frame {frame_index} must be a 4 by 4 matrix")
    if not np.all(np.isfinite(matrix)):
        raise PoseError(f"Camera pose for frame {frame_index} contains non-finite values")
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
        raise PoseError(f"Camera pose for frame {frame_index} has an invalid homogeneous row")
    if abs(float(np.linalg.det(matrix[:3, :3]))) < 1e-9:
        raise PoseError(f"Camera pose for frame {frame_index} has a singular rotation block")
    return matrix
