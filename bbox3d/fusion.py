"""Optional temporal fusion of already cleaned vehicle point clouds."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from bbox3d.errors import PoseError
from bbox3d.models import FusionDiagnostics, VehicleDetection
from bbox3d.poses import CameraPoseMap


@dataclass(frozen=True)
class _CloudObservation:
    frame_index: int
    points_world: np.ndarray


@dataclass
class _VehicleTrack:
    track_id: int
    vehicle_class: str
    observations: deque[_CloudObservation] = field(default_factory=deque)

    def world_center(self) -> np.ndarray:
        """Return the robust centre of all retained observations."""
        points = np.concatenate(
            tuple(observation.points_world for observation in self.observations),
            axis=0,
        )
        return np.median(points, axis=0)

    def latest_frame_index(self) -> int:
        """Return the frame index of the newest observation."""
        return self.observations[-1].frame_index


class TemporalCloudFuser:
    """Maintain fixed-world vehicle tracks and return clouds in the current camera frame."""

    def __init__(
        self,
        window_size: int,
        association_distance_m: float,
        voxel_size_m: float,
        camera_poses: CameraPoseMap,
    ) -> None:
        if window_size < 1:
            raise ValueError("Temporal fusion window must be at least one frame")
        if association_distance_m <= 0:
            raise ValueError("Temporal association distance must be positive")
        if voxel_size_m <= 0:
            raise ValueError("Temporal fusion voxel size must be positive")
        self._window_size = window_size
        self._association_distance_m = association_distance_m
        self._voxel_size_m = voxel_size_m
        self._camera_poses = camera_poses
        self._tracks: list[_VehicleTrack] = []
        self._next_track_id = 0

    def fuse(
        self,
        frame_index: int,
        detection: VehicleDetection,
        points_camera: np.ndarray,
    ) -> tuple[np.ndarray, FusionDiagnostics]:
        """Fuse a detected object's trailing observations into current camera coordinates."""
        if self._window_size == 1:
            return points_camera, FusionDiagnostics(
                False,
                None,
                1,
                int(points_camera.shape[0]),
                int(points_camera.shape[0]),
                "disabled",
            )
        camera_to_world = self._camera_poses.camera_to_world(frame_index)
        world_points = transform_points(points_camera, camera_to_world)
        track = self._match_track(frame_index, detection.vehicle_class, world_points)
        if track is None:
            track = self._create_track(detection.vehicle_class)
        track.observations.append(_CloudObservation(frame_index, world_points))
        while len(track.observations) > self._window_size:
            track.observations.popleft()
        fused_world = np.concatenate(
            tuple(observation.points_world for observation in track.observations),
            axis=0,
        )
        try:
            world_to_camera = np.linalg.inv(camera_to_world)
        except np.linalg.LinAlgError as error:
            raise PoseError(f"Camera pose for frame {frame_index} cannot be inverted") from error
        fused_camera = transform_points(fused_world, world_to_camera)
        reduced_camera = voxel_downsample_points(fused_camera, self._voxel_size_m)
        return reduced_camera, FusionDiagnostics(
            True,
            track.track_id,
            len(track.observations),
            int(fused_camera.shape[0]),
            int(reduced_camera.shape[0]),
            self._camera_poses.pose_mode,
        )

    def _match_track(
        self,
        frame_index: int,
        vehicle_class: str,
        world_points: np.ndarray,
    ) -> _VehicleTrack | None:
        current_center = np.median(world_points, axis=0)
        candidates = [
            track
            for track in self._tracks
            if track.vehicle_class == vehicle_class
            and frame_index - track.latest_frame_index() <= self._window_size
        ]
        if not candidates:
            return None
        distances = [float(np.linalg.norm(current_center - track.world_center())) for track in candidates]
        closest_index = int(np.argmin(distances))
        if distances[closest_index] > self._association_distance_m:
            return None
        return candidates[closest_index]

    def _create_track(self, vehicle_class: str) -> _VehicleTrack:
        track = _VehicleTrack(self._next_track_id, vehicle_class)
        self._next_track_id += 1
        self._tracks.append(track)
        return track


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a 4 by 4 homogeneous transform to N by 3 points."""
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Point transformation expects an N by 3 array")
    if transform.shape != (4, 4):
        raise ValueError("Point transformation expects a 4 by 4 matrix")
    return points @ transform[:3, :3].T + transform[:3, 3]


def voxel_downsample_points(points: np.ndarray, voxel_size_m: float) -> np.ndarray:
    """Average points in regular metric voxels without an Open3D dependency."""
    if points.shape[0] == 0:
        return points.copy()
    if voxel_size_m <= 0:
        raise ValueError("Voxel size must be positive")
    voxel_indices = np.floor(points / voxel_size_m).astype(np.int64)
    _, inverse_indices = np.unique(voxel_indices, axis=0, return_inverse=True)
    voxel_count = int(np.max(inverse_indices)) + 1
    point_sums = np.zeros((voxel_count, 3), dtype=np.float64)
    point_counts = np.bincount(inverse_indices, minlength=voxel_count).astype(np.float64)
    np.add.at(point_sums, inverse_indices, points)
    return point_sums / point_counts[:, np.newaxis]
