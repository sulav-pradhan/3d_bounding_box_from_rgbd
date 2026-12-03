# RGB-D Vehicle 3D Bounding Boxes

This package processes one RealSense RGB frame and its depth image aligned to
RGB at a time. It writes derived artifacts below each capture's `bbox_3d/`
directory and does not modify the captured files. Coordinates use the saved
RealSense color-camera coordinate system and metres.

## Run the pipeline

Install the optional processing packages into an offline-processing
environment:

```powershell
python -m pip install -r .\requirements-bbox3d.txt
```

Generate boxes for one capture or every immediate capture directory beneath a
dataset directory:

```powershell
python .\generate_3d_boxes.py `
  --input .\Data\capture_<id> `
  --model yolo26n-seg.pt `
  --classes car truck bus motorcycle `
  --confidence 0.50 `
  --depth-min 0.20 --depth-max 3.00 `
  --save-clouds
```

Run the frame-pair audit without loading a model:

```powershell
python .\generate_3d_boxes.py --input .\Data --audit-only
```

Audit one RGB/aligned-depth pair by frame index:

```powershell
python .\generate_3d_boxes.py `
  --input .\Data\capture_20260918_125525_339624_01 `
  --audit-only `
  --frame-index 0
```

Use the capture directory as `--input` to target one capture. The frame index
comes from the filenames (for example, `rgb_000000_...png`). The pair must
have an exact matching aligned-depth filename. A frame-only run writes to
`bbox_3d/frame_<index>/` so it does not replace capture-wide output.

Pass a bare Ultralytics checkpoint name such as `yolo26n-seg.pt` to let
Ultralytics download it on first use, or pass a path to a checkpoint already
on disk. The first option requires network access. A vehicle-segmentation
model is preferred. If inference returns boxes without masks, the pipeline
selects the nearest coherent depth cluster inside each vehicle box and records
that fallback in its quality metadata.

## Accuracy controls

The default single-frame path erodes four mask-boundary pixels, requires two
locally consistent depth neighbors within 12 cm, applies a `3.0` MAD depth
interval, retains the largest 10 cm DBSCAN component, and fits local OBB bounds
from the 1st and 99th percentiles. These values are serialized in `config.json`
and can be changed with `--mask-erosion-pixels`,
`--depth-discontinuity-threshold`, `--mad-multiplier`,
`--component-radius`, `--obb-lower-percentile`, and
`--obb-upper-percentile`. Use `--disable-mad-filter` only when the raw depth
surface is known to be coherent.

`--class-prior-mode observed` is the default and never expands hidden vehicle
geometry. `--class-prior-mode complete` expands an accepted class to a reference
class size after robust fitting; it is a prior-based estimate, not a measured
occluded surface.

Temporal fusion is off by default (`--temporal-fusion-window 1`). For a static
vehicle observed from a moving camera, supply a camera-to-world pose JSON:

```powershell
python .\generate_3d_boxes.py `
  --input .\Data\capture_<id> `
  --model yolo26n-seg.pt `
  --temporal-fusion-window 4 `
  --camera-poses .\camera_poses.json `
  --save-clouds
```

For a stationary camera, replace `--camera-poses` with
`--assume-static-camera`. Temporal fusion only tracks static world objects;
fusing a moving vehicle requires object poses that this RGB-D-only pipeline
does not collect.

## Artifact layout

Each processed capture receives:

```text
bbox_3d/
  config.json
  results.jsonl
  bev_results.jsonl
  skipped.json
  frames/
    <frame_index>_<original_timestamp_suffix>/
      overlay.png
      birdseye.png
      detection_<id>/
        mask.png
        sampling_mask.png              # eroded mask used for depth sampling
        masked_depth.png
        result.json
        cloud.ply                 # only with --save-clouds
        fused_cloud.ply           # only for enabled temporal fusion
```

`mask.png` is the detector's instance mask, or the 2D box fallback.
`sampling_mask.png` removes configured uncertain boundary pixels before depth
selection. The masked-depth PNG is a derived `uint16` image in the original
depth units, with invalid and excluded pixels set to zero. `cloud.ply` holds
the per-frame cleaned cloud; `fused_cloud.ply` holds the cloud used for a
temporal OBB. Both use metres.
`results.jsonl` includes accepted and rejected retained vehicle detections;
each record carries rejection reasons. Detections outside the class allowlist
or below the confidence threshold are discarded by inference.

`bev_results.jsonl` contains one record for each accepted 3D box. It is a
ground-aligned representation of that same fitted box, not a second detection
or fit. `birdseye.png` is written for every frame that has a valid ground
plane, including frames that contain no accepted box.

The data currently in the repository has 19-digit timestamp suffixes, which
represent nanoseconds. The reader preserves those suffixes in folder names and
converts them to microseconds for the `timestamp_us` result field. Shorter
suffixes are treated as already expressed in microseconds.

`RGB_PATTERN` and `ALIGNED_DEPTH_PATTERN` are module-level regular expressions
for accepted frame filenames. `_index_files(directory, pattern) ->
dict[str, Path]` privately indexes matching files and rejects duplicate
suffixes. `_unrecognized_filename_reasons(directory, pattern, stream_name) ->
list[str]` reports PNG files that do not match the stream's filename pattern.

`RGB_PATTERN` and `ALIGNED_DEPTH_PATTERN` are module-level regular expressions
for accepted frame filenames. `_index_files(directory, pattern) ->
dict[str, Path]` privately indexes matching files and rejects duplicate
suffixes.

## Shared data classes

All shared data classes live in `bbox3d/models.py`.

### `CameraIntrinsics`

- **Input:** `width`, `height` (`int`); `fx`, `fy`, `ppx`, `ppy` (`float`).
- **Behavior:** stores the saved color-camera image dimensions, focal lengths,
  and principal point.
- **Output:** immutable `CameraIntrinsics` instance. Focal lengths must be
  positive; the dataset reader validates them.

### `CaptureCalibration`

- **Input:** `depth_scale_meters_per_unit` (`float`) and
  `color_intrinsics` (`CameraIntrinsics`).
- **Behavior:** keeps the capture-specific unit conversion and intrinsics
  together.
- **Output:** immutable calibration value used for all aligned-depth
  deprojection in this capture.

### `FramePair`

- **Input:** frame index (`int`), original timestamp text (`str`), normalized
  timestamp in microseconds (`int`), and RGB/depth paths (`pathlib.Path`).
- **Behavior:** identifies a pair only when the complete filename suffix
  matches.
- **Output:** immutable matched-pair value.

### `LoadedFrame`

- **Input:** `FramePair`, BGR image (`numpy.ndarray[uint8]`, H x W x 3), and
  aligned depth (`numpy.ndarray[uint16]`, H x W).
- **Behavior:** holds validated decoded images for one source pair.
- **Output:** immutable in-memory frame value.

### `VehicleDetection`

- **Input:** ID (`int`), class (`str`), confidence (`float`), clipped XYXY box
  (`tuple[int, int, int, int]`), optional mask (`numpy.ndarray[bool]`), and
  mask source (`str`).
- **Behavior:** represents one confidence-filtered allowlisted vehicle.
- **Output:** immutable detection. A missing mask identifies the box-depth
  fallback.

### `DepthSelection`

- **Input:** produced from one aligned depth image and vehicle detection.
- **Behavior:** carries the original instance/ROI mask, the eroded depth
  sampling mask, selected valid pixels, derived zeroed depth, metre depths,
  median/MAD/spread, and counts rejected by erosion, depth-discontinuity, and
  MAD filters.
- **Output:** immutable diagnostics value; optional statistics are `None` if
  no depth pixels survive.

### `CloudDiagnostics`

- **Input:** point counts before voxelization, after voxelization, and after
  statistical outlier removal, after largest-component selection, component
  count, and optional reason (`str | None`).
- **Behavior:** records whether one coherent vehicle cloud survives the
  configured minimum point count.
- **Output:** immutable cloud-cleaning summary.

### `GroundPlane`

- **Input:** a unit vertical axis in camera coordinates (`tuple[float, float,
  float]`), plane offset in metres (`float`), candidate and inlier counts
  (`int`), and camera-Y alignment (`float`).
- **Behavior:** records the dominant horizontal plane fitted from one complete
  aligned-depth frame. Its vertical axis is oriented toward positive camera Y,
  which points down in the RealSense color-camera frame.
- **Output:** immutable alignment value shared by every vehicle detection in
  that frame.

### `FusionDiagnostics`

- **Input:** fusion enabled state, internal track ID (`int | None`), source
  frame count, pre/post voxel point counts, and pose mode (`str`).
- **Behavior:** records how a box-fitting cloud was assembled across time.
- **Output:** immutable per-detection fusion summary. It is disabled for the
  default one-frame window.

### `OrientedBox`

- **Input:** center and extents (three `float`s), rotation matrix (3 x 3
  `float`s), quaternion (`x,y,z,w`), and intrinsic ZYX Euler values
  (`yaw,pitch,roll` in degrees).
- **Behavior:** stores the authoritative camera-frame box pose, derived
  orientation formats, and booleans that state whether its lower face was
  anchored to ground or a class-size completion prior was applied.
- **Output:** immutable OBB value.

### `ProcessingSettings`

- **Input:** class allowlist; depth range, erosion, local-consistency, and MAD
  controls; cloud voxel, outlier, and connected-component controls;
  ground-plane settings; OBB percentiles; optional class-prior mode; and
  temporal-fusion settings. Defaults are specified in the class.
- **Behavior:** carries run-wide processing settings.
- **Output:** immutable configuration value serialized into `config.json`.

### `DetectionResult`

- **Input:** capture/source/frame identity, calibration and model metadata,
  detection details, and progressively populated geometry and quality fields.
- **Behavior:** stores accepted or rejected result state and diagnostics.
- **Output:** mutable result object; `to_record()` returns the JSON-ready
  `dict[str, Any]` record with source calibration, model checkpoint provenance,
  and a reference to `config.json`.

The result quality object also contains depth-selection rejection counts,
connected-component counts, OBB percentiles, ground-anchor state, class-prior
mode and application state, temporal-fusion diagnostics, and the frame's ground-plane axis, offset,
candidate/inlier counts, and camera-Y alignment. Ground-plane values are
`null` or zero when a valid plane could not be estimated.

### `PairDiscovery` and `FrameAudit`

These immutable types are declared in `bbox3d/dataset.py`.

- `PairDiscovery` takes `pairs: tuple[FramePair, ...]` and
  `skipped: tuple[str, ...]`; it is the result of filename matching.
- `FrameAudit` takes frame identity, RGB/depth `(width, height)` pairs, depth
  dtype text, and valid-depth fraction. It summarizes one decoded pair.

`models.py` also defines `_json_tuple(value: tuple[float, ...] | None) ->
list[float] | None` and `_json_matrix(value: tuple[tuple[float, float, float], ...]
| None) -> list[list[float]] | None`. These private helpers convert optional
numeric tuples and matrices into JSON-compatible lists for result records.

## Error types: `bbox3d/errors.py`

- `BBox3DError(Exception)` is the base for contextual command-line failures.
- `DatasetError(BBox3DError)` identifies missing or invalid source data and
  calibration.
- `OptionalDependencyError(BBox3DError)` identifies unavailable offline
  processing packages.
- `GroundPlaneError(BBox3DError)` identifies a frame with insufficient depth,
  too few RANSAC inliers, or a dominant plane that is not horizontal enough.
- `PoseError(BBox3DError)` identifies a missing, malformed, non-finite, or
  non-invertible camera pose needed by temporal fusion.
- `OutputConfigConflictError(BBox3DError)` prevents different run provenance
  from replacing an existing `config.json`.

## Dataset layer: `bbox3d/dataset.py`

### `CaptureReader.__init__(capture_path: Path) -> None`

Resolves a capture directory and stores its directory name as the capture ID.

### `CaptureReader.load_calibration() -> CaptureCalibration`

Reads `calibration.json`, extracts only `color_intrinsics` and
`depth_scale_meters_per_unit`, and validates dimensions, focal lengths, and
scale. It raises `DatasetError` with the capture and file context if parsing
or validation fails.

### `CaptureReader.discover_frame_pairs() -> PairDiscovery`

Indexes `rgb/rgb_<frame>_<timestamp>.png` and
`depth_aligned_to_rgb/depth_aligned_<frame>_<timestamp>.png`. It returns only
exact suffix matches and explains orphan files in `skipped`. Missing source
directories and duplicate suffixes raise `DatasetError`.

### `CaptureReader.load_frame(pair, calibration) -> LoadedFrame`

Decodes RGB and aligned-depth images with OpenCV. It requires 8-bit three
channel RGB, 16-bit single-channel depth, equal image dimensions, and agreement
with saved color intrinsics. A decode/type/shape problem raises `DatasetError`
with the filename or frame suffix.

### `CaptureReader.audit_frame(pair, calibration) -> FrameAudit`

Loads a validated pair and measures its dimensions, depth dtype, and fraction
of nonzero depth pixels. It does not run inference or change the capture.

### `discover_capture_directories(input_path: Path) -> tuple[Path, ...]`

Returns the input itself if it contains `calibration.json`; otherwise returns
immediate child directories that contain that file. Missing paths and folders
with no captures raise `DatasetError`.

### `select_frame_pairs(discovery: PairDiscovery, frame_index: int | None) -> PairDiscovery`

Returns all discovered pairs when the index is `None`; otherwise returns only
the exact matching nonnegative index and preserves discovery skip messages. It
raises `DatasetError` when the requested index has no matched pair.

### `_index_files(directory, pattern) -> dict[str, Path]`

Private helper that indexes matching PNG paths by frame/timestamp suffix. It
raises `DatasetError` if a suffix is duplicated.

### `_timestamp_to_microseconds(timestamp_text: str) -> int`

Converts 18-or-more digit suffixes from nanoseconds to microseconds using
integer division by 1,000; shorter suffixes pass through as microseconds.

## Inference layer: `bbox3d/inference.py`

### `VehicleSegmenter.__init__(model_path: Path, class_allowlist: tuple[str, ...], confidence_threshold: float) -> None`

Accepts either a path to an existing checkpoint or a bare `.pt` Ultralytics
checkpoint name. Bare names are passed directly to Ultralytics, which downloads
official weights on first use. It lazily imports Ultralytics, loads YOLO, and
records checkpoint provenance. Missing packages or model-load failures raise
a contextual `OptionalDependencyError` or `BBox3DError`. `model_metadata` is a
`dict` containing the requested name, resolved path when available, optional
checkpoint SHA-256, and Ultralytics version.

### `VehicleSegmenter.predict(rgb_bgr) -> tuple[VehicleDetection, ...]`

Runs the model on one H x W x 3 BGR image. It filters by the configured
allowlist and confidence, clips boxes to image bounds, and resizes predicted
masks to source resolution with nearest-neighbor interpolation. For box-only
models it returns a detection with `mask=None`, enabling the depth fallback.
Inference/model errors raise `BBox3DError` with context.

### `_class_name(names, class_id) -> str`

Private helper resolving a model class ID to a normalized lowercase name.
Unknown IDs raise `BBox3DError`.

### `_clip_box(box, image_width, image_height) -> tuple[int, int, int, int]`

Private helper floors upper-left coordinates, ceils lower-right coordinates,
and clips all coordinates to image bounds.

### `_file_sha256(file_path: Path) -> str`

Private helper streams a checkpoint in 1 MiB chunks and returns its lowercase
hexadecimal SHA-256 digest.

### `_resolve_loaded_weight_path(model: Any, local_path: Path | None) -> Path | None`

Private helper returns a known local checkpoint path or checks paths exposed by
the loaded Ultralytics model. It returns `None` if it cannot resolve the loaded
weight file.

## Depth layer: `bbox3d/depth.py`

### `create_detection_mask(detection, image_width, image_height) -> numpy.ndarray[bool]`

Returns the segmentation mask after shape validation, or constructs a boolean
mask from the clipped detection box when the model has no instance mask. A
mask shape mismatch raises `ValueError`.

### `select_vehicle_depth(depth_units, detection, depth_scale_meters_per_unit, depth_min_m, depth_max_m, mad_multiplier=3.0, mask_erosion_pixels=4, depth_discontinuity_threshold_m=0.12, depth_discontinuity_min_neighbors=2) -> DepthSelection`

Builds a source mask, erodes its edge for depth sampling, retains nonzero
in-range depth, rejects sampled pixels that fail local four-neighbor depth
consistency, and applies a median/MAD interval when enabled. Box fallback
detections retain their nearest sufficiently populated depth band before the
local consistency check. Excluded pixels are zero in `masked_depth_units`;
source data remains unchanged. The result records each rejected-pixel count.

### `erode_mask(source_mask, erosion_pixels) -> numpy.ndarray[bool]`

Returns a deterministically eroded copy of a boolean source mask. Input is an
H x W boolean array and a non-negative pixel radius. A zero radius returns a
copy without changing the mask. OpenCV is imported only for a positive radius;
missing OpenCV raises `OptionalDependencyError`.

### `reject_depth_discontinuities(candidate_mask, depth_meters, threshold_m, minimum_agreeing_neighbors) -> numpy.ndarray[bool]`

Returns a subset of the candidate H x W mask. A sampled pixel with enough
four-connected sampled neighbors remains only when at least the requested
number differ by no more than `threshold_m`. It returns the original mask when
either control is disabled, and raises `ValueError` for mismatched shapes.

### `_keep_nearest_depth_cluster(valid_mask, depth_meters) -> numpy.ndarray[bool]`

Private helper implementing nearest-band selection for box-only detections.
It returns an empty selection unchanged when no valid depth exists.

### `_accumulate_neighbor_support(candidate_mask, depth_meters, row_offset, column_offset, threshold_m, agreement_count, neighbor_count) -> None`

Private deterministic helper for `reject_depth_discontinuities`. It updates the
two H x W `uint8` counters for one in-bounds four-neighbor direction. Inputs
are matching boolean/depth arrays, an integer row/column offset, and a metre
threshold; it has no return value.

### `_overlap_slices(length, offset) -> tuple[slice, slice]`

Private pure helper returning source and neighbor slices that overlap within a
one-dimensional array of `length` for an integer offset. It prevents wrapped
array neighbors at image borders.

## Point-cloud layer: `bbox3d/cloud.py`

### `deproject_masked_depth(depth_meters, valid_mask, intrinsics) -> numpy.ndarray[float64]`

Applies `X=(u-ppx)Z/fx`, `Y=(v-ppy)Z/fy`, `Z=Z` to each valid aligned RGB
pixel. Inputs must have matching dimensions and agree with color intrinsics;
shape errors raise `ValueError`. The output has shape N x 3 and units of metres.

### `clean_vehicle_cloud(points, voxel_size_m, outlier_neighbors, outlier_std_ratio, component_radius_m, component_min_points, minimum_point_count) -> tuple[numpy.ndarray, CloudDiagnostics]`

Uses Open3D to voxel-downsample the selected vehicle cloud, remove statistical
outliers, then retain the largest DBSCAN-connected component. It records every
stage count and rejects an empty or too-small component. Open3D is imported
only when a cloud has enough points; missing Open3D raises
`OptionalDependencyError`.

### `keep_largest_connected_component(point_cloud, component_radius_m, component_min_points) -> tuple[numpy.ndarray, int]`

Runs DBSCAN on an Open3D cloud. Inputs are a cloud, positive radius in metres,
and a minimum cluster size of at least two. It returns the largest N x 3
component and the number of non-noise components; no component returns an
empty `float64` N x 3 array and zero.

### `estimate_ground_plane(depth_units, depth_scale_meters_per_unit, intrinsics, depth_min_m, depth_max_m, voxel_size_m, distance_threshold_m, iterations, minimum_normal_y_alignment, minimum_inlier_count) -> GroundPlane`

Converts every valid in-range pixel in one aligned-depth frame into camera
points, voxel-downsamples them, and applies Open3D RANSAC plane fitting. The
dominant plane is accepted only when it has the configured inlier count and
its normal is sufficiently aligned with the camera's Y axis. Its normal is
oriented toward positive camera Y before being returned as the fixed box
vertical axis. This function does not remove plane points from any vehicle
cloud. It raises `GroundPlaneError` when a plausible ground plane is unavailable.

## OBB layer: `bbox3d/obb.py`

### `fit_ground_aligned_obb(points, ground_plane, lower_percentile, upper_percentile, orientation_percentile, ground_anchor_max_gap_m, vehicle_class, class_prior_mode) -> OrientedBox`

Locks the OBB vertical axis to the frame `GroundPlane`, obtains horizontal yaw
from central projected points, and uses lower/upper local-coordinate
percentiles instead of raw extrema. When the observed lower face is close to
the plane, it anchors that face to ground. `class_prior_mode="complete"` can
expand the observed box to a documented reference class extent; the default
`"observed"` never invents occluded dimensions. Inputs require an N x 3 cloud,
valid percentiles, a non-negative anchor gap, and a supported mode. Output is
an `OrientedBox`; SciPy derives its XYZW quaternion and intrinsic ZYX Euler
values.

### `anchor_box_to_ground(local_maximum, ground_plane, maximum_gap_m) -> tuple[numpy.ndarray, bool]`

Receives the downward local OBB bound, a fitted ground plane, and a maximum
gap in metres. It returns either a copy with the bound aligned to the plane
and `True`, or the unchanged bound and `False`.

### `apply_class_size_prior(local_minimum, local_maximum, vehicle_class, mode) -> tuple[numpy.ndarray, numpy.ndarray, bool]`

Returns observed local bounds unchanged in `"observed"` mode. In `"complete"`
mode it expands horizontal and vertical bounds to at least the reference
length, width, and height for the vehicle class, retaining the grounded lower
face. The boolean reports whether completion mode was applied.

### `_validate_percentiles(lower_percentile, upper_percentile, orientation_percentile) -> None`

Private validation helper for OBB controls. It accepts lower/upper extent
percentiles satisfying `0 <= lower < upper <= 100` and an orientation
percentile in `(50, 100]`; otherwise it raises `ValueError`.

### `_normalized_vertical_axis(axis) -> numpy.ndarray[float64]`

Private helper validates and normalizes the ground-derived vertical axis.

### `_horizontal_principal_axis(points, vertical_axis, orientation_percentile) -> numpy.ndarray[float64]`

Private helper projects points onto the ground plane, discards the most distant
horizontal points at the configured percentile, extracts the PCA axis, and
chooses a stable sign toward the camera's forward Z direction.

### `evaluate_box_quality(box, vehicle_class, point_count, minimum_point_count, depth_spread_m, max_depth_spread_m) -> tuple[str, tuple[str, ...]]`

Checks minimum point count, finite nondegenerate extents, class-specific upper
extent limits, and maximum depth spread. Returns `("accepted", ())` when all
checks pass; otherwise returns `("rejected", reasons)`.

### `box_corners_camera(box) -> numpy.ndarray[float64]`

Returns the eight OBB corners as an 8 x 3 array in camera coordinates. It is
used to project the fitted box onto the RGB overlay.

## Temporal fusion layer: `bbox3d/fusion.py`

### `TemporalCloudFuser(window_size, association_distance_m, voxel_size_m, camera_poses)`

Owns capture-local tracks for optional multi-frame fusion. Inputs are a trailing
observation count, positive world-centre association distance, positive output
voxel size, and `CameraPoseMap`. Its `fuse(frame_index, detection,
points_camera)` method associates an allowed vehicle class by world-space
median centre, merges its trailing static-object clouds, transforms them into
the current camera frame, and returns the fused N x 3 `float64` cloud with
`FusionDiagnostics`. A window of one returns the supplied cloud unchanged.

`_CloudObservation` is a private immutable `(frame_index, points_world)` value.
`_VehicleTrack` is a private mutable class-specific deque of observations;
`world_center()` returns its combined median world centre and
`latest_frame_index()` returns its newest source index. `_match_track()` picks
the closest recent same-class track within the configured association distance;
`_create_track()` allocates the next internal identifier.

### `transform_points(points, transform) -> numpy.ndarray[float64]`

Applies a homogeneous 4 x 4 transform to an N x 3 point array. It validates
both shapes and returns transformed metres without changing its inputs.

### `voxel_downsample_points(points, voxel_size_m) -> numpy.ndarray[float64]`

Deterministically averages nonempty N x 3 point-cloud voxels using NumPy.
Input is an N x 3 array and a positive metre voxel size; output is a reduced
N x 3 `float64` cloud.

## Pose layer: `bbox3d/poses.py`

### `CameraPoseMap`

Stores a read-only mapping from frame index (`int`) to a 4 x 4 `float64`
camera-to-world transform, an optional source path, and an explicit static
camera fallback. `camera_to_world(frame_index)` returns that frame transform,
an identity transform only under the static-camera mode, or raises `PoseError`.

### `load_camera_pose_map(pose_path, assume_static_camera) -> CameraPoseMap`

Reads an optional JSON file. Its accepted shape is either an object keyed by
frame number or `{ "camera_to_world": { "<frame>": [[...4 values] x 4] } }`.
Without a file, callers must set `assume_static_camera=True`. Output is an
immutable pose map; unreadable or malformed files raise `PoseError`.

### `validate_camera_to_world(matrix_value, frame_index) -> numpy.ndarray[float64]`

Validates a finite, invertible 4 x 4 homogeneous transform with bottom row
`[0, 0, 0, 1]`. It returns the matrix or raises `PoseError` with its frame
context.

## Output layer: `bbox3d/io.py`

### `ensure_output_config(output_directory, configuration) -> None`

Creates `bbox_3d/` and writes `config.json` once. A rerun with the same
configuration is allowed. A different configuration raises
`OutputConfigConflictError` to keep model/settings provenance immutable.

### `write_json(file_path, value) -> None`

Atomically writes one formatted UTF-8 JSON document. Non-finite numbers are
rejected by the serializer.

### `write_jsonl(file_path, records) -> None`

Atomically replaces JSONL with one JSON object per supplied record. Empty input
creates an empty file.

### `write_bgr_png(file_path, image) -> None`

Takes an output `Path` and a BGR `numpy.ndarray`. It creates parent
directories, writes a PNG with OpenCV, and returns `None`. Missing OpenCV
raises `OptionalDependencyError`; an image write failure raises `OSError` with
the destination path.

### `write_mask(file_path, mask) -> None`

Writes a boolean source mask as an 8-bit monochrome PNG. OpenCV write errors
raise `OSError`.

### `write_masked_depth(file_path, selection) -> None`

Writes derived masked depth in the source depth's 16-bit units.

### `write_cloud_ply(file_path, points) -> None`

Writes an ASCII PLY with one metre-valued XYZ vertex per input point.

### `draw_detection_overlay(rgb_bgr, detections, boxes, statuses, intrinsics) -> numpy.ndarray[uint8]`

Returns a copy of the BGR image with source masks, 2D boxes, labels, and
projected 3D boxes. Accepted OBBs are green; rejected fitted OBBs are orange.
Colors are deterministic by detection ID.

### `write_detection_artifacts(detection_directory, detection, selection, result, filtered_points, save_clouds, fused_points=None) -> None`

Writes the source `mask.png`, depth `sampling_mask.png`, masked depth, and
`result.json`. With `save_clouds=True`, it writes per-frame `cloud.ply` for a
nonempty filtered cloud and `fused_cloud.ply` for a supplied nonempty temporal
cloud.

### `_project_corners(corners_camera, intrinsics) -> list[tuple[int, int] | None]`

Private helper projects positive-Z camera points into image pixels. Corners
behind the camera become `None`.

### `_opencv() -> module`

Private lazy OpenCV import helper for artifact generation. Missing OpenCV raises
a contextual `OptionalDependencyError`.

### `_atomic_write_text(file_path, contents) -> None`

Private helper writes a same-directory temporary file then atomically replaces
the destination; it removes the temporary file if writing fails.

`BOX_EDGES` is the fixed 12-edge mapping used to connect projected box
corners.

## Orchestration layer: `bbox3d/pipeline.py`

### `run_dataset(input_path, settings, model_path, save_clouds, audit_only, frame_index=None, camera_poses=None) -> tuple[int, int]`

Discovers one or more captures, loads a model once for processing mode, and
dispatches each capture to audit or processing. `camera_poses` is a
`CameraPoseMap` used only by enabled temporal fusion. Returns total accepted
and rejected detection counts; audit mode returns `(0, 0)`.

### `audit_capture(capture_path, frame_index=None) -> None`

Loads calibration, validates matched frames, and writes `bbox_3d/audit.json`
with dimensions, depth dtype, valid-depth fraction, and skipped reasons. It
does not load inference or geometry dependencies. With an index, it writes
`bbox_3d/frame_<index>/audit_frame_<index>.json` for only that matched pair.

### `process_capture(capture_path, segmenter, settings, save_clouds, frame_index=None, camera_poses=None) -> tuple[int, int]`

Runs matched frames through inference and per-detection processing, writes
per-frame overlays and BEV images, per-detection files, `results.jsonl`,
`bev_results.jsonl`, immutable `config.json`, and `skipped.json`. A bad source
pair is reported and skipped without pairing neighboring frames. A selected frame run writes to
`bbox_3d/frame_<index>/` to keep its JSONL and config separate from a
capture-wide run.

### `_process_detection(capture_id, pair, detection, depth_units, calibration, settings, model_metadata, ground_plane, ground_plane_error, temporal_fuser) -> tuple[DetectionResult, DepthSelection, numpy.ndarray, numpy.ndarray, numpy.ndarray, OrientedBox | None]`

Builds one result by selecting depth, deprojecting points, cleaning the cloud,
optionally fusing prior static-object observations, fitting a ground-aligned
percentile OBB, and running quality checks. An unavailable plane becomes a
per-detection rejection reason; the system does not fall back to an
unconstrained OBB. The returned arrays are raw, per-frame cleaned, and
box-fitting clouds, respectively.

### `_record_ground_plane(result, ground_plane) -> None`

Private helper copies frame-level ground-plane diagnostics to an individual
result so every JSON record is self-describing.

### `_record_temporal_fusion(result, diagnostics) -> None`

Private helper copies a `FusionDiagnostics` value into the detection result's
quality fields. It returns `None` and changes only the supplied result.

### `_create_temporal_fuser(settings, camera_poses) -> TemporalCloudFuser | None`

Returns `None` for the one-frame default. For a larger window it validates that
a `CameraPoseMap` exists and returns a capture-local `TemporalCloudFuser`; a
missing pose map raises `BBox3DError`.

### `_load_segmenter(model_path, settings) -> VehicleSegmenter`

Requires a model path outside audit mode and constructs the inference adapter.
Missing model path raises `BBox3DError`.

### `_capture_configuration(settings, model_metadata, save_clouds, calibration, camera_poses) -> dict[str, Any]`

Builds immutable provenance including pipeline version, checkpoint digest,
capture calibration, settings, quality limits, units, camera coordinate frame,
orientation conventions, depth/cloud policies, class-prior mode, temporal pose
provenance, and the fact that vehicle ground points remain in the cloud.

`CLASS_MAX_EXTENTS_M` is the sorted long/mid/short maximum-size heuristic used
by the vehicle-class quality check. It is saved with the 3 cm minimum extent
threshold in configuration provenance: car `(8.0, 3.5, 3.0)` m, truck
`(20.0, 6.0, 5.0)` m, bus `(20.0, 5.0, 4.5)` m, and motorcycle
`(4.0, 2.5, 2.5)` m.

### `_capture_relative_path(file_path, capture_id) -> str`

Private helper stores paths relative to a capture directory using forward
slashes. It falls back to the basename if the capture ID is not in the path.

### `_build_frame_birdseye_frame(ground_plane, pair, skipped) -> BirdseyeFrame | None`

Takes an optional `GroundPlane`, source `FramePair`, and the run's skipped-item
list. It returns an immutable `BirdseyeFrame` for a valid road plane. A failed
BEV-basis construction is recorded in the skipped list and returns `None`; it
does not change the source 3D-box result.

### `_write_frame_birdseye_image(frame_directory, birdseye_frame, birdseye_boxes, birdseye_points, pair, skipped) -> None`

Takes a frame directory, optional `BirdseyeFrame`, accepted `BirdseyeBox`
values, per-detection BEV clouds, the source `FramePair`, and a skipped list.
It writes `birdseye.png` when a frame exists. Rendering failures are added to
`skipped.json` with frame context while existing 3D results remain intact.

`LOGGER` is the module logger used for capture and skipped-frame status.

## CLI layer: `generate_3d_boxes.py`

### `build_argument_parser() -> argparse.ArgumentParser`

Defines input/model paths, optional single frame index, class and confidence
filters, depth/quality settings, ground-plane distance and horizontal-plane
thresholds, optional PLY output, audit mode, and logging verbosity.

### `main(arguments: list[str] | None = None) -> int`

Validates command-line settings, constructs `ProcessingSettings`, and calls
`run_dataset`. It returns `0` on completion and `2` on contextual pipeline or
filesystem errors. Invalid CLI arguments are reported by `argparse`.

The `__main__` guard exits with the status returned by `main()`. The
`bbox3d.__version__` constant identifies the pipeline version.

## Error handling and limits

`BBox3DError` is the command-level base exception; `DatasetError` identifies
source/calibration issues, `OptionalDependencyError` identifies missing
processing packages, and `OutputConfigConflictError` protects output
provenance. Frame-specific errors are written to `skipped.json`; detection
geometry errors remain attached to that detection's JSON record.

An OBB describes the observed depth surface and does not reconstruct occluded
vehicle surfaces. The saved RGB overlay, mask, masked depth, and optional cloud
are the operational review artifacts; without measured ground truth, the
system makes no numerical accuracy claim.

## Radar comparison layer

`compare_3d_boxes.py` compares RGB-D reference records with radar records that
are already expressed in the RealSense color-camera coordinate frame. It does
not apply a radar-to-camera transform. The radar generator must write
`coordinate_frame.name` as `realsense_color_camera`, a three-value
`center_m_camera` in metres, a positive three-value `extent_m` in metres, and
a proper 3 by 3 `rotation_matrix_camera`. The rotation matrix uses columns as
the box's local axes, matching the RGB-D result schema.

The tool matches records by equal `frame_index`. It stops before calculating
metrics when no frame indexes overlap. Accepted radar boxes also require a
finite `detection_confidence` to calculate mAP. IoU reporting still completes
when a confidence is absent, and the summary records why mAP is unavailable.
The default `--class-mode agnostic` evaluates every box together, which suits
radar sources whose `vehicle_class` is `unknown`. `--class-mode strict`
requires matching class names and reports AP per RGB-D reference class.

### `bbox3d.errors.ComparisonInputError`

Extends `BBox3DError`. Its input is a contextual validation failure from the
comparison reader or metric layer. It produces a command-line error that
identifies the invalid record, field, coordinate frame, or frame-index mismatch.

### `bbox3d.comparison.BoundingBox3D`

Immutable comparison value. Its input fields are a source name and record ID
(`str`), frame index (`int`), optional timestamp (`int | None`), class label
(`str`), optional confidence (`float | None`), center (`numpy.ndarray` of shape
`(3,)`), extent (`numpy.ndarray` of shape `(3,)`), and rotation matrix
(`numpy.ndarray` of shape `(3, 3)`). It represents one validated oriented box
in color-camera metres.

### `bbox3d.comparison.IoUMatch`

Immutable pair of a `BoundingBox3D` reference, a `BoundingBox3D` radar
prediction, and `iou_3d` (`float`). It describes a one-to-one maximum-IoU
assignment inside one matching frame.

### `bbox3d.comparison.BoxAssignment`

Immutable result containing `matches` (`tuple[IoUMatch, ...]`),
`unmatched_references` (`tuple[BoundingBox3D, ...]`), and
`unmatched_predictions` (`tuple[BoundingBox3D, ...]`). It preserves every
accepted input box in exactly one result group.

### `bbox3d.comparison.DetectionMetric`

Immutable AP result for one IoU threshold. It contains the threshold and
average precision (`float`), TP/FP/FN counts (`int`), and terminal precision
and recall (`float`).

### `bbox3d.comparison.MapResult`

Immutable mAP output. It returns availability (`bool`), an optional reason
(`str | None`), an optional mean AP (`float | None`), aggregate metrics, and
metrics grouped by class. Missing radar scores make the result unavailable
instead of inventing a confidence ranking.

### `validate_shared_frame_indices(references, predictions) -> None`

Takes sequences of `BoundingBox3D`. It confirms at least one common
`frame_index`; otherwise it raises `ComparisonInputError` with both index
sets. It returns `None` after successful validation.

### `oriented_box_iou(reference, prediction) -> float`

Takes two `BoundingBox3D` values in the same camera frame. It finds the convex
intersection volume of their oriented cuboids from corners and plane
intersections, divides by their union volume, and returns a value in `[0, 1]`.
It is pure and does not modify either box.

### `box_corners(box) -> numpy.ndarray`

Takes one `BoundingBox3D`. It maps the eight local signed half-extent corners
through its rotation and center, returning a finite `(8, 3)` color-camera-metre
array.

### `assign_maximum_iou(references, predictions, class_mode) -> BoxAssignment`

Takes reference and prediction `BoundingBox3D` sequences plus `"agnostic"` or
`"strict"`. It solves one maximum-total-IoU assignment per shared frame and
returns paired and unpaired boxes. Strict mode only permits equal class labels.

### `calculate_map(references, predictions, iou_thresholds, class_mode) -> MapResult`

Takes box sequences, a sequence of IoU thresholds (`float` values in `(0, 1]`),
and class mode. It sorts radar predictions by descending
`detection_confidence`, claims each reference at most once, calculates
interpolated AP at every threshold, and returns their mean. Its output has
`available=False` when an accepted radar box has no finite confidence.

### `bbox3d.comparison_io.LoadedBoxes`

Immutable reader result. Inputs are created internally from a path and role.
It contains validated boxes (`tuple[BoundingBox3D, ...]`), parsed source files
(`tuple[pathlib.Path, ...]`), and a count of rejected or skipped source records
(`int`).

### `load_boxes(input_path, role) -> LoadedBoxes`

Takes a `pathlib.Path` pointing to a `.json`, `.jsonl`, or directory and either
`"reference"` or `"radar"`. It reads accepted records, validates shape, finite
values, extents, and proper rotations, then returns `LoadedBoxes`. Radar input
must declare `coordinate_frame.name: "realsense_color_camera"`; radar-frame
records are rejected with a contextual `ComparisonInputError`.

### `write_comparison_outputs(output_directory, assignment, map_result, reference_load, radar_load, class_mode, iou_thresholds) -> None`

Takes the output directory (`Path`), comparison values, reader results,
evaluation mode (`str`), and IoU thresholds (`Sequence[float]`). It writes
`matches.jsonl` with full box data, `iou_report.csv` with one row per pair or
unmatched box, and `comparison_summary.json` with counts, IoU statistics, and
mAP. It returns `None`.

### `compare_3d_boxes.build_argument_parser() -> argparse.ArgumentParser`

Creates the CLI parser. It accepts `--reference`, `--radar`, `--output`,
optional `--iou-thresholds`, optional `--class-mode`, and `--verbose`.

### `compare_3d_boxes.configure_logging(verbose) -> None`

Takes a `bool` and configures informational or debug command-line logging. It
returns `None`.

### `compare_3d_boxes.run_comparison(reference_path, radar_path, output_directory, iou_thresholds, class_mode) -> None`

Takes source and output `Path` values, IoU thresholds, and class mode. It is
the impure orchestration boundary: it loads records, validates matching frame
indexes, calls pure IoU/mAP functions, and writes outputs. It returns `None` or
raises `BBox3DError` with context.

### `compare_3d_boxes.main() -> int`

Parses terminal arguments, configures logging, and invokes `run_comparison`.
It returns `0` on success and `2` for contextual comparison or output errors.

### Run command

```powershell
python .\compare_3d_boxes.py `
  --reference .\Data\capture_20260918_132711_411191_01\bbox_3d\frame_000000\results.jsonl `
  --radar .\Data\capture_20260918_132711_411191_01\bbox_radar `
  --output .\Data\capture_20260918_132711_411191_01\bbox_comparison
```

The radar generator must use the same `frame_index` numbering as the RGB-D
reference run. Add finite per-box `detection_confidence` values to obtain mAP;
without them the script still writes oriented IoU results and reports mAP as
unavailable in `comparison_summary.json`.

## RGB-D alignment corrections

The RGB-D processing defaults now retain depth through `8.0 m`, permit a
selected-depth spread through `5.0 m`, and require a road normal with at least
`0.85` positive camera-Y alignment. Existing command-line options retain their
names; supplying an explicit value overrides the new default.

### `VehicleSegmenter.predict(rgb_bgr) -> tuple[VehicleDetection, ...]`

Takes a three-channel BGR `numpy.ndarray`. It requests Ultralytics
`retina_masks=True`, so native-resolution instance masks align with the input
RGB and aligned-depth arrays. A model that still returns a non-native mask uses
nearest-neighbour resizing as a compatibility fallback. Each segmentation mask
is clipped to its native detector box before becoming a `VehicleDetection`.
The return value remains an immutable tuple of allowed vehicle detections.

### `_resize_mask(raw_mask, prediction_index, image_width, image_height) -> numpy.ndarray`

Takes one non-native model mask (`numpy.ndarray`), its integer prediction
index, and target pixel dimensions (`int`). It returns a boolean source-sized
mask, or raises a contextual `BBox3DError` when OpenCV cannot resize it.

### `_clip_mask_to_box(instance_mask, bbox) -> numpy.ndarray`

Takes a boolean source-sized mask and a clipped `(x1, y1, x2, y2)` detector-box
tuple. It returns a boolean mask containing only pixels inside that box. This
prevents isolated segmentation spillover from contributing background depth.

### `estimate_ground_plane(..., exclusion_mask=None) -> GroundPlane`

Takes aligned depth, scale, color intrinsics, depth and RANSAC limits, and an
optional source-sized boolean `exclusion_mask`. It removes excluded pixels
before deprojection and RANSAC, then returns the dominant valid `GroundPlane`.
A wrong-sized exclusion mask raises `GroundPlaneError` rather than estimating a
plane from misaligned data.

### `_build_vehicle_union_mask(detections, image_width, image_height) -> numpy.ndarray | None`

Takes a tuple of `VehicleDetection` values and image dimensions (`int`). It
returns the boolean union of each source segmentation or box-fallback mask, or
`None` when there are no detections. The frame processor passes it to ground
estimation so vehicle surfaces do not influence road-plane RANSAC.

### `_estimate_frame_ground_plane(depth_units, calibration, settings, vehicle_union_mask) -> GroundPlane`

Takes one aligned depth array, `CaptureCalibration`, `ProcessingSettings`, and
an optional vehicle-union mask. It returns a ground plane fitted outside the
vehicle masks. When masking leaves too few road candidates, it retries the
full-frame estimate and records the fallback through debug logging.

### `_remove_ground_points_from_vehicle_cloud(points, ground_plane, minimum_point_count) -> numpy.ndarray`

Takes camera-frame point coordinates (`numpy.ndarray` shaped `(N, 3)`), a
`GroundPlane`, and the required cloud size (`int`). It returns points at least
`0.04 m` above the road plane. If removal would leave fewer than the required
points, it returns the input cloud so later diagnostics can reject it with
their established quality rules.

### `fit_ground_aligned_obb(...) -> OrientedBox`

This is the `cloud_obb` fallback. Its fitted local axis zero is the longer
horizontal edge from a minimum-area rectangle search on the ground plane. Its
inputs and return type remain unchanged. The output rotation has columns for
the forward, lateral, and ground-normal axes. When
`class_prior_mode="complete"`, class-size expansion anchors the camera-facing
horizontal face and grows the box away from the camera.

### `_horizontal_principal_axis(points, vertical_axis, orientation_percentile, lower_percentile, upper_percentile) -> numpy.ndarray`

Takes a cloud, normalized ground normal, and percentile values (`float`). It
projects central horizontal cloud points into a ground-plane basis, evaluates
180 rectangle orientations from zero through ninety degrees, and returns the
unit camera-frame direction of the longer minimum-area edge.

### `_ground_plane_basis(vertical_axis) -> tuple[numpy.ndarray, numpy.ndarray]`

Takes a normalized ground normal and returns two perpendicular unit vectors in
that plane. It raises `ValueError` when a stable horizontal basis cannot be
formed.

### `apply_class_size_prior(local_minimum, local_maximum, rotation_matrix, vehicle_class, mode) -> tuple[numpy.ndarray, numpy.ndarray, bool]`

Takes local box bounds, the local-to-camera rotation matrix, class name, and
prior mode. It returns completed bounds and whether a prior was applied. In
`complete` mode, it preserves the measured face nearest the camera for each
horizontal axis and adds unseen length away from the camera.

## Geometric-reasoning vehicle-box layer

`ProcessingSettings.box_fit_mode` is a `str` setting with default
`"geometric_reasoning"`. It uses the class reference dimensions, the 15th
percentile RGB-D surface depth, fitted ground plane, and YOLO detector box. It
solves the camera-frame cuboid translation independently at every yaw candidate
instead of deriving vehicle dimensions from the incomplete stereo-depth shell.
Set `--box-fit-mode 2d_constrained` for the earlier direct-anchor yaw search or
`--box-fit-mode cloud_obb` for the minimum-area cloud fit.

### `fit_geometric_reasoning_box(points, bbox_xyxy, intrinsics, ground_plane, vehicle_class) -> OrientedBox`

Takes finite camera-frame depth points (`numpy.ndarray` shaped `(N, 3)`), a
YOLO pixel box (`tuple[int, int, int, int]`), `CameraIntrinsics`, a
`GroundPlane`, and a vehicle class (`str`). It fixes the class reference
length, width, and height, then evaluates 180 yaw angles. For each angle, it
selects the cuboid vertices that explain the four detector-box edges and solves
a six-row weighted least-squares system for the camera-frame center. The system
contains four image-edge equations, one ground-plane equation, and one
front-depth equation. It returns the valid candidate with the smallest raw
pixel reprojection error plus depth-cloud containment penalty as a
ground-anchored `OrientedBox` with `class_prior_applied=True`.

### `_solve_geometric_translation(relative_corners, target_box, intrinsics, ground_plane, vertical_axis, front_depth_m) -> numpy.ndarray`

Takes one yaw candidate's eight camera-relative corners, detector box,
intrinsics, ground plane, normalized plane normal, and 15th-percentile front
depth (`float`). It creates the weighted `A T = b` system for the X/Y/Z box
center and returns the least-squares `(3,)` camera-frame translation array.
The ground equation places the lowest candidate face on the measured road;
the depth equation places the nearest candidate corner at the robust measured
surface depth.

### `_edge_vertex_indices(relative_corners, target_box, intrinsics) -> tuple[int, int, int, int]`

Takes relative candidate corners, a detector box, and intrinsics. It returns
the indexes of the corners that respectively constrain the left, right, top,
and bottom detector-box edges. The selection uses the homogeneous image-edge
equation, so it remains valid before translation is known.

### `_geometric_reasoning_loss(corners_camera, target_box, points, center, extent, rotation_matrix, intrinsics) -> float`

Takes one translated candidate's corners, target pixel box, depth cloud,
candidate pose, reference extents, and intrinsics. It returns a scalar loss in
pixel units: the sum of four projected-box edge errors plus the cloud overflow
distance scaled by one quarter of the horizontal focal length.

### `fit_2d_constrained_3d_box(points, bbox_xyxy, intrinsics, ground_plane, vehicle_class) -> OrientedBox`

This is the earlier `2d_constrained` alternative rather than the default
geometric-reasoning solver.

Takes finite camera-frame depth points (`numpy.ndarray` shaped `(N, 3)`), a
YOLO pixel box (`tuple[int, int, int, int]`), `CameraIntrinsics`, a
`GroundPlane`, and a vehicle class (`str`). It uses the class reference
length/width/height, the 15th depth percentile as the near surface, and a
ground-anchored yaw search. Each candidate projects its eight corners into the
camera; the function returns the candidate with the lowest normalized 2D-box
error plus point-containment loss. Its output is a ground-anchored
`OrientedBox` with `class_prior_applied=True`.

### `_validate_constrained_fit_inputs(points, bbox_xyxy, intrinsics) -> None`

Takes point coordinates, a detector box, and `CameraIntrinsics`. It validates
finite positive-depth points, four ordered in-image box coordinates, and
positive focal lengths. It returns `None` or raises `ValueError` with context.

### `_reference_extent(vehicle_class) -> numpy.ndarray`

Takes a vehicle class (`str`) and returns its `(length, width, height)` as a
three-value `numpy.ndarray`. Unknown classes receive the default
`(4.5, 1.85, 1.55)` metre extent.

### `_camera_ground_axes(vertical_axis) -> tuple[numpy.ndarray, numpy.ndarray]`

Takes a unit ground normal pointing toward camera down. It returns unit
camera-forward and camera-right axes projected onto the ground plane. It raises
`ValueError` when the ground normal cannot define those axes.

### `_local_box_corners(extent) -> numpy.ndarray`

Takes a three-value reference extent and returns an `(8, 3)` array of local
half-extent cuboid corners.

### `_yaw_rotation(base_forward, base_right, vertical_axis, yaw_rad) -> numpy.ndarray`

Takes two ground-plane axes, the downward ground normal, and yaw in radians
(`float`). It returns the proper local-to-camera `(3, 3)` rotation matrix whose
columns are forward, lateral, and vertical directions.

### `_constrained_box_center(relative_corners, target_box, intrinsics, ground_plane, vertical_axis, front_depth_m) -> numpy.ndarray`

Takes camera-relative corners, detector box, intrinsics, plane, vertical axis,
and robust front depth in metres. It returns one camera-frame box center. The
nearest corner reaches the measured front depth, the horizontal center aligns
with the detector-box center, and the downward face lies on the road plane.

### `_constrained_box_loss(corners_camera, target_box, points, center, extent, rotation_matrix, intrinsics) -> float`

Takes one projected candidate’s geometry and returns its scalar optimization
loss. It combines normalized detector-box reprojection error with mean depth
cloud overflow beyond the candidate cuboid.

### `_projected_box(corners_camera, intrinsics) -> numpy.ndarray`

Takes eight positive-depth camera points and intrinsics. It returns
`[min_u, min_v, max_u, max_v]` (`numpy.ndarray`) in pixel coordinates.

### `_reprojection_loss(projected_box, target_box) -> float`

Takes two pixel boxes (`numpy.ndarray`) and returns a dimensionless sum of
edge errors normalized by target width and height.

### `_point_containment_loss(points, center, extent, rotation_matrix) -> float`

Takes depth points, candidate center and extent, and local-to-camera rotation.
It returns the mean Euclidean overflow outside the candidate cuboid in metres.

### `_fit_detection_box(points, detection, calibration, ground_plane, settings) -> OrientedBox`

Takes the cleaned depth cloud, `VehicleDetection`, `CaptureCalibration`,
`GroundPlane`, and `ProcessingSettings`. It selects the default geometric
reasoning fit, the earlier `2d_constrained` alternative, or the explicit
`cloud_obb` fallback and returns an `OrientedBox`. An unknown fit mode raises
`BBox3DError`.

## Bird's-eye-view layer

`bbox3d/bev.py` derives a ground-aligned view of each accepted 3D box. It does
not detect vehicles or fit replacement geometry. The BEV origin is the
color-camera origin projected onto the fitted road plane. Its axes are `+X`
right, `+Y` camera-forward projected onto the road, and `+Z` up. The source
plane normal points toward positive RealSense camera Y (down), so BEV up is
the negated plane normal.

Every `bev_results.jsonl` record stores the complete coordinate frame. Its
`rotation_matrix_camera_from_bev` maps BEV coordinate columns to color-camera
coordinates. Its transpose maps camera points to BEV. `extent_m` retains the
source order `[length_m, width_m, height_m]`; `footprint_xy_m` contains the
four bottom corners in counter-clockwise BEV order. `yaw_deg_bev` measures the
local positive length axis from `+Y` forward toward `+X` right.

### `BirdseyeFrame`

- **Input:** `origin_m_camera` (`tuple[float, float, float]`) and
  `rotation_matrix_camera_from_bev` (`tuple[tuple[float, float, float], ...]`).
- **Behavior:** stores one immutable frame-local BEV coordinate system.
- **Output:** immutable `BirdseyeFrame`.

### `BirdseyeBox`

- **Input:** detection identity, confidence, BEV center/extent/orientation,
  yaw, heading, and footprint.
- **Behavior:** stores one accepted source 3D box in the BEV frame.
- **Output:** immutable `BirdseyeBox`.

### `build_birdseye_frame(ground_plane) -> BirdseyeFrame`

Takes a `GroundPlane`; returns the projected camera-ground origin and an
orthonormal right-forward-up basis. A degenerate or non-finite basis raises
`ValueError`.

### `camera_points_to_bev(points_m_camera, frame) -> numpy.ndarray[float64]`

Takes finite `(N, 3)` color-camera points and a `BirdseyeFrame`; returns their
`(N, 3)` metre BEV coordinates. Invalid point shape, non-finite input, or a
non-orthonormal basis raises `ValueError`.

### `build_birdseye_box(box, frame) -> BirdseyeBox`

Takes an `OrientedBox` and `BirdseyeFrame`; returns the transformed center,
orientation, heading, yaw, and counter-clockwise bottom footprint. The result
has placeholder identity metadata until `attach_detection_metadata` is used.

### `attach_detection_metadata(box, result) -> BirdseyeBox`

Takes an intermediate `BirdseyeBox` and accepted `DetectionResult`; returns a
copy carrying detection ID, vehicle class, and confidence. Rejected results
raise `ValueError`.

### `bottom_footprint_xy(corners_m_bev) -> numpy.ndarray[float64]`

Takes exactly eight finite BEV cuboid corners; returns the lowest four as a
counter-clockwise `(4, 2)` ground footprint in metres. Invalid input raises
`ValueError`.

### `birdseye_result_record(box, frame, result) -> dict[str, Any]`

Takes a derived box, BEV frame, and accepted source result; returns one
JSON-serializable `bev-bounding-box-v1` record including source identity,
transform, pose, footprint, and source 3D pose. A rejected result raises
`ValueError`; a mismatched source detection ID also raises `ValueError`.

### `birdseye_frame_record(frame) -> dict[str, Any]`

Takes a `BirdseyeFrame`; returns JSON-compatible origin, axis labels, and both
BEV-to-camera and camera-to-BEV rotation matrices.

### `_point_array(points) -> numpy.ndarray[float64]`

Validates a finite `(N, 3)` array and returns its float64 representation;
invalid arrays raise `ValueError`.

### `_unit_vector(vector, error_message) -> numpy.ndarray[float64]`

Normalizes a finite nonzero vector and returns it; invalid input raises
`ValueError` with the supplied context.

### `_validate_rotation_matrix(matrix) -> None`

Validates a finite proper orthonormal `(3, 3)` rotation and returns `None`;
invalid matrices raise `ValueError`.

### `_tuple3(values) -> tuple[float, float, float]`

Takes three finite values and returns an immutable float tuple. Invalid values
raise `ValueError`.

### `_matrix3(matrix) -> tuple[tuple[float, float, float], ...]`

Takes a finite orthonormal matrix and returns an immutable float matrix.
Invalid input raises `ValueError`.

### `_optional_list(values) -> list[float] | None`

Converts an optional numeric tuple to a JSON-ready float list or preserves
`None`.

### `_optional_matrix(matrix) -> list[list[float]] | None`

Converts an optional numeric matrix to nested JSON-ready float lists or
preserves `None`.

## BEV rendering layer: `bbox3d/bev_rendering.py`

This module only creates an image from already transformed BEV values. It does
not fit boxes, modify result records, or write files.

### `BirdseyeCanvas`

- **Input:** BEV world bounds, pixel scale, and image dimensions.
- **Behavior:** stores the deterministic BEV world-to-pixel mapping.
- **Output:** immutable `BirdseyeCanvas`.

### `render_birdseye_image(boxes, point_clouds_m_bev) -> numpy.ndarray[uint8]`

Takes `BirdseyeBox` values and a detection-ID-to-`(N, 3)` BEV-cloud mapping.
It returns a BGR image with a metric grid, origin axes, point samples,
footprints, headings, labels, and scale bar. Missing OpenCV raises
`OptionalDependencyError`.

### `build_birdseye_canvas(boxes, point_clouds_m_bev) -> BirdseyeCanvas`

Takes rendering boxes and clouds; returns a bounded canvas containing the
origin, all footprints, and sampled finite cloud points. Malformed point-cloud
shape raises `ValueError`.

### `world_xy_to_pixel(points_xy_m, canvas) -> numpy.ndarray[int32]`

Takes finite `(N, 2)` BEV points and a canvas; returns image pixel coordinates
with forward `+Y` drawn upward. Invalid input raises `ValueError`.

### `_minimum_span(minimum, maximum, required_span_m) -> tuple[float, float]`

Returns the supplied scalar range when it is wide enough; otherwise returns a
centered range of `required_span_m` metres.

### `_finite_points(points) -> numpy.ndarray[float64]`

Takes an `(N, 3)` cloud and returns its finite rows. An invalid shape raises
`ValueError`.

### `_draw_grid(image, canvas, cv2) -> None`

Draws one-metre grid lines into the supplied mutable BGR image.

### `_draw_origin_axes(image, canvas, cv2) -> None`

Draws the ground-camera origin and labeled right/forward directions into the
supplied mutable BGR image.

### `_draw_points(image, points_m_bev, canvas, color, cv2) -> None`

Draws a bounded deterministic sample of finite BEV cloud points. An invalid
cloud shape raises `ValueError`.

### `_draw_box(image, box, canvas, color, cv2) -> None`

Draws one BEV footprint, heading arrow, and source-detection label.

### `_draw_title(image, cv2) -> None`

Draws the coordinate-system title into the image.

### `_draw_scale_bar(image, canvas, cv2) -> None`

Draws a metric scale bar into the image.

### `_scale_bar_m(available_width_m) -> float`

Returns the largest supported scale-bar length that fits within roughly one
fifth of the canvas width.

### `_color_for_detection(detection_id) -> tuple[int, int, int]`

Returns a deterministic BGR color for one detection ID.

### `_opencv() -> module`

Lazily returns OpenCV for BEV rendering or raises `OptionalDependencyError`
with installation context.
