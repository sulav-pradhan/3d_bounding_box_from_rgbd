# RGB-D Vehicle 3D Bounding-Box Implementation Plan

## Purpose and scope

This document specifies a reproducible way to generate 3D oriented bounding
boxes (OBBs) for accepted vehicles in Intel RealSense D435i data collected by
this repository.  The first version uses RGB and **depth aligned to RGB** only.

The output is a vehicle class, object centre, physical extents, orientation,
confidence, and quality metadata in the RealSense colour-camera coordinate
system.  It is not a guarantee of the complete physical shape of a vehicle: a
single D435i view cannot observe its occluded surfaces.

## Existing dataset contract

Each capture directory produced by `collect_realsense_d435i.py` has this form:

```text
Data/<capture_id>/
  rgb/rgb_<frame_number>_<timestamp_us>.png
  depth/depth_<frame_number>_<timestamp_us>.png
  depth_aligned_to_rgb/depth_aligned_<frame_number>_<timestamp_us>.png
  calibration.json
  imu.csv
  synchronization.json                 # present for synchronized captures
```

`rgb_...png` and `depth_aligned_...png` with the same suffix are a pair.  The
aligned depth PNG is a 16-bit `z16` image in the colour image pixel grid.  Its
integer values are not metres; convert them with
`depth_scale_meters_per_unit` in that capture's `calibration.json`.

Because the depth is aligned to RGB, all deprojection for this pipeline must
use `color_intrinsics` from `calibration.json`, not `depth_intrinsics`.
The saved calibration is capture-specific and must travel with every result.

## Design decisions

1. **Do not overwrite collection data.** RGB, raw depth, aligned depth, IMU,
   calibration, and radar files remain unchanged.  Derived depth, masks, point
   clouds, and vehicle labels are written under a separate `bbox_3d/`
   directory.
2. **Use one physically captured RGB-D frame per result.** Do not duplicate
   static camera frames to manufacture a frame count.  A later temporal stage
   may fuse several distinct frames and must identify every source frame.
3. **Start without depth decimation.** The current aligned frames are
   848 x 480.  Decimating depth before or after alignment changes the pixel
   geometry and requires corresponding intrinsics.  Use Open3D voxel
   downsampling after deprojection instead.
4. **Detect vehicles only.** An instance mask from YOLOv8-Seg is preferred.
   Retain only `car`, `truck`, `bus`, and `motorcycle`; discard every other
   class before depth masking, point-cloud creation, or OBB fitting.  If only
   cars are required, configure the allowlist as `car`.
5. **Treat orientation carefully.** A rotation matrix or quaternion is the
   authoritative orientation.  Euler angles are a derived convenience and
   must state their axis convention.  Symmetric or nearly planar point clouds
   have inherently unstable orientation.

## Proposed output layout

For source frame `rgb_000014_...png`, write:

```text
Data/<capture_id>/bbox_3d/
  results.jsonl                        # one JSON record per accepted vehicle
  config.json                          # immutable processing/model settings
  frames/
    000014_<timestamp_us>/
      overlay.png                       # RGB with vehicle mask and projected OBB
      mask.png                          # binary vehicle-instance mask
      masked_depth.png                  # 16-bit, invalid/background = 0
      cloud.ply                         # optional filtered vehicle cloud
      result.json                       # vehicle OBB and quality diagnostics
```

The JSON record should contain at least:

```json
{
  "capture_id": "capture_...",
  "source": {
    "rgb": "rgb/rgb_000014_123.png",
    "aligned_depth": "depth_aligned_to_rgb/depth_aligned_000014_123.png",
    "timestamp_us": 123
  },
  "vehicle_class": "car",
  "detection_confidence": 0.0,
  "center_m_camera": [0.0, 0.0, 0.0],
  "extent_m": [0.0, 0.0, 0.0],
  "rotation_matrix_camera": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  "quaternion_xyzw_camera": [0.0, 0.0, 0.0, 1.0],
  "euler_zyx_deg": [0.0, 0.0, 0.0],
  "point_count": 0,
  "quality": {
    "valid_depth_fraction": 0.0,
    "depth_median_m": 0.0,
    "depth_mad_m": 0.0,
    "obb_method": "pca_robust",
    "status": "accepted"
  }
}
```

Coordinates are metres in the RealSense colour-camera frame.

## Processing pipeline

### 1. Validate and load a frame pair

Implement a dataset reader that:

- discovers RGB/aligned-depth pairs by their shared suffix;
- rejects missing, unreadable, differently sized, or non-`uint16` depth data;
- reads `color_intrinsics` and `depth_scale_meters_per_unit`;
- records the frame timestamp from the filename; and
- reports skipped pairs rather than silently pairing neighbouring frames.

The RGB and aligned depth dimensions must match exactly before inference.

### 2. Produce a vehicle mask

Run a trained YOLOv8-Seg model on the RGB image.  Resolve its class names and
discard detections outside the vehicle allowlist (`car`, `truck`, `bus`,
`motorcycle`) or below the confidence threshold (initially `0.50`).  For every
retained vehicle instance, resize the predicted mask to the exact RGB
resolution, threshold it, and retain its original image coordinates.

This class filter guarantees that only detections *labelled by the model* as
vehicles reach the OBB stage.  It cannot prevent a model misclassification;
use a suitable vehicle segmentation model, a confidence threshold, and saved
RGB overlays to identify incorrect results.

If only a detection model is available, crop to the 2D vehicle box and keep
the nearest coherent depth cluster.  A median/MAD threshold is a useful
fallback, but it must not be assumed to isolate every vehicle: a rectangular
box can contain road, background, an occluder, or another vehicle.

### 3. Filter depth without creating false geometry

Create a boolean `valid_mask` from all of the following:

- retained vehicle instance mask (or the selected vehicle ROI cluster);
- depth value greater than zero;
- configurable physical range, initially 0.20 m to 3.00 m; and
- optional robust depth interval around the selected vehicle cluster.

Set excluded pixels to zero in a *derived* masked-depth image.  Preserve the
original aligned-depth image untouched.

RealSense disparity/spatial/temporal filters may be evaluated as an optional
preprocessing stage.  For static scenes, begin with spatial filtering and
compare it against raw results.  Use temporal filtering only on chronological
frames from the same capture and reset its history between captures; otherwise
it can leave motion ghosts.  Do not use closest-neighbour hole filling to set
the outer extent of a vehicle OBB without a valid-pixel mask, because it can
invent foreground points.

### 4. Deproject masked depth to a point cloud

Convert valid depth units to metres using the saved scale.  For every valid
pixel `(u, v)` with depth `Z`, calculate:

```text
X = (u - ppx) * Z / fx
Y = (v - ppy) * Z / fy
Z = Z
```

where `fx`, `fy`, `ppx`, and `ppy` come from `color_intrinsics`.  Alternatively
use Open3D's RGB-D constructor with matching colour/depth dimensions and
`depth_scale = 1 / depth_scale_meters_per_unit`.  Both routes must yield the
same coordinate convention and metres.

### 5. Clean the vehicle cloud

Apply the following only to the already masked vehicle cloud:

- optional voxel downsampling, initially 5 mm;
- statistical outlier removal, initially 20--30 neighbours and a 1.5--2.0
  standard-deviation ratio;
- optional dominant-plane removal when road/background points remain; and
- a minimum point-count and minimum spatial-extent check.

Save diagnostics such as point count before/after filtering, valid-depth
fraction, median depth, and rejected reason.  Those diagnostics are necessary
to distinguish a bad vehicle detection from a bad depth measurement.

### 6. Fit and report the vehicle box

Use Open3D `get_oriented_bounding_box(robust=True)` as the first OBB method.
It is fast and generally more stable than a minimal-volume box on noisy,
partial single-view vehicle clouds.  Evaluate a minimal OBB only after the
baseline is validated, and record the method in each result.

Report centre, extents, rotation matrix, and quaternion.  If Euler values are
needed, use a documented intrinsic `ZYX` convention and label the fields
`yaw`, `pitch`, and `roll`; never store unlabeled `x/y/z` angles.

Reject or flag boxes with too few points, excessive depth spread, a degenerate
axis, or an implausible extent for the vehicle class.  A rejection is
preferable to a confident-looking but invalid vehicle OBB.

## New software components

The implementation should be split into small testable modules rather than
added directly to the acquisition script:

```text
bbox3d/
  dataset.py           # capture discovery, frame matching, calibration loading
  inference.py         # vehicle-segmentation model adapter
  depth.py             # masks, unit conversion, optional RealSense filters
  cloud.py             # deprojection and Open3D cleaning
  obb.py               # vehicle OBB fit, orientation conversion, quality checks
  io.py                # JSON/PLY/PNG output and config provenance
generate_3d_boxes.py   # command-line entry point
```

Suggested command-line interface:

```powershell
python .\generate_3d_boxes.py `
  --input .\Data\capture_<id> `
  --model .\models\vehicle-seg.pt `
  --classes car truck bus motorcycle `
  --confidence 0.50 `
  --depth-min 0.20 --depth-max 3.00 `
  --save-clouds
```

Add `ultralytics`, `open3d`, and `scipy` to the project requirements when this
implementation begins.  The collection environment should remain usable even
if these optional offline-processing dependencies are not installed.

## Implementation order

1. **Dataset audit:** implement pair discovery and a report of RGB/depth sizes,
   depth scale, valid-depth fraction, and timestamps for several captures.
2. **Geometry baseline:** manually provide one vehicle mask, deproject one
   frame, save a PLY cloud, fit a robust vehicle OBB, and inspect the overlay.
3. **Automated masks:** add vehicle-segmentation inference, the explicit class
   allowlist, confidence filtering, and overlays.
4. **Cloud quality controls:** add range/MAD filtering, outlier removal,
   rejection states, and per-frame diagnostics.
5. **Dataset generation:** process all captures, create JSONL results, and
   review vehicle overlays and clouds for failed cases.

## Validation and acceptance criteria

Ruler measurements and manually measured ground-truth dimensions are not
required for this version.  Validate each result operationally by inspecting
its saved RGB overlay, vehicle mask, masked depth, and optional PLY cloud. The
mask must cover the retained vehicle, and the point cloud and OBB must not
visibly include road, background, or nearby objects.

Accept a result only when it has a vehicle-allowlist label and its source pair,
calibration, model version, processing configuration, confidence, and quality
checks are recorded.  Report accepted and rejected vehicle detections with
rejection reasons.  Without measured ground truth, do not claim a numerical
centre or size accuracy.

## Explicit non-goals for the first version

- Hardware synchronization of radar and camera.
- Direct radar/RGB-D point-cloud fusion.
- Claiming full vehicle dimensions from unobserved surfaces.
- Copying static images to inflate the frame count.
- Replacing or modifying the raw collection files.
- Collecting ruler measurements or ground-truth accuracy metrics.