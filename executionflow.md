# Execution Flow

This document describes how configuration, frame data, processing state, and
results move through the RGB-D vehicle box generator.

## State ownership

| State | Owner | Lifetime | Stored where |
| --- | --- | --- | --- |
| CLI options | `generate_3d_boxes.py` | One process | In memory, then `ProcessingSettings` |
| Capture calibration | `CaptureReader` | One capture | Read-only `calibration.json` |
| Model and class metadata | `VehicleSegmenter` | Whole run | Loaded once; checkpoint path/hash saved in config |
| Source frame pair | `FramePair` | One frame | Derived from filenames, retained in result metadata |
| Decoded RGB and aligned depth | `LoadedFrame` | One frame | In memory only |
| Detection and mask | `VehicleDetection` | One detected instance | In memory and derived mask/overlay |
| Depth/cloud/box diagnostics | `DepthSelection`, `CloudDiagnostics`, `DetectionResult` | One detection | In memory, then JSON and optional PLY |
| Ground-aligned BEV transform | `BirdseyeFrame` | One valid road-plane frame | In memory, copied into every BEV JSONL record |
| Derived BEV box | `BirdseyeBox` | One accepted 3D detection | In memory, then `bev_results.jsonl` and `birdseye.png` |
| Temporal tracks | `TemporalCloudFuser` | One capture run | In memory only; per-result diagnostics persisted |
| Camera-to-world poses | `CameraPoseMap` | One run | Read-only JSON input or explicit identity mode |
| Output provenance | `config.json` | Persistent per capture | `bbox_3d/config.json`, immutable across runs |

Raw collection files are read-only inputs to the pipeline. Derived images,
clouds, reports, and JSON files are written under `bbox_3d/`.

## Run startup

```mermaid
flowchart TD
  A[CLI arguments] --> B[Validate thresholds and classes]
  B --> C[Create ProcessingSettings]
  C --> D[Discover capture directory or child captures]
  D --> E{Audit only?}
  E -- Yes --> F[Audit each capture]
  E -- No --> G[Load YOLO adapter once]
  G --> H[Process each capture]
```

The CLI rejects an invalid confidence or depth range before loading captures.
Inference mode requires a checkpoint name or path. A bare official Ultralytics
checkpoint name is passed to YOLO for first-use download; a local path must
already exist. Audit mode does not import the model, Open3D, or SciPy.
`--frame-index N` selects one exact matched pair; without it, every matched pair
is processed.

## Capture discovery and calibration

For each capture, `CaptureReader` reads its `calibration.json`. The pipeline
uses `color_intrinsics` because aligned depth occupies the RGB pixel grid; it
uses `depth_scale_meters_per_unit` to convert depth integers to metres.

The reader indexes RGB and aligned-depth PNGs by the entire
`<frame_index>_<timestamp>` suffix. A missing counterpart is recorded as a
skip. The reader never pairs the nearest filename or an adjacent frame.
When `--frame-index` is supplied, the pair selector retains only that exact
index and reports an error if no match exists.

The repository's 19-digit timestamp suffixes are treated as nanoseconds and
divided by 1,000 for the JSON `timestamp_us` value. The original suffix remains
in the per-frame directory name. Shorter suffixes pass through as
microseconds.

## Per-frame flow

```mermaid
flowchart LR
  A[Matched RGB and aligned-depth paths] --> B[Decode and validate dimensions/types]
  B --> D[YOLO inference on RGB]
  D --> E[Allowlist and confidence filters]
  E --> C[Fit dominant horizontal plane outside vehicle masks]
  E --> F[Vehicle instance or 2D box fallback]
  F --> G[Erode mask and select valid in-range depth]
  G --> H[Reject local depth discontinuities and MAD outliers]
  H --> I[Metre conversion and color-camera deprojection]
  I --> J[Voxel, statistical, and largest-component filtering]
  C --> K[Lock cuboid vertical axis to plane normal]
  J --> L[Optional pose-aware temporal fusion]
  K --> M[Geometric cuboid yaw search and translation solve]
  L --> M
  M --> N[Quality state and rejection reasons]
  C --> P[Build right-forward-up BEV frame]
  N --> Q{3D box accepted?}
  Q -- Yes --> R[Transform source box and fitted cloud to BEV]
  P --> R
  R --> S[BEV JSON record and frame BEV image]
  N --> O[Detection files and frame overlay]
```

1. Both images must decode successfully. RGB must be 8-bit, depth must be
   `uint16`, the two image dimensions must agree, and the dimensions must match
   the saved color intrinsics. A failed pair goes into `skipped.json`.
2. The full aligned-depth frame is deprojected outside the union of accepted
   vehicle masks, voxel-downsampled, and passed to RANSAC. If masking leaves
   too few candidate road points, the estimator retries the full frame. The
   dominant plane must have enough inliers and a normal sufficiently close to
   camera Y, preventing a wall from being used as the road. Its normal points
   toward positive camera Y and becomes the fixed vertical axis for every
   fitted vehicle box in that frame.
3. Inference runs on the BGR RGB image. Only allowed `car`, `truck`, `bus`, or
   `motorcycle` classes above the configured confidence enter geometry.
4. A segmentation model's mask remains in source image coordinates. The depth
   layer erodes its boundary before sampling to avoid mixed foreground and
   background depth. If the model returns only boxes, it creates an eroded ROI
   and selects the nearest populated depth band. The result records both masks.
5. Depth points with value zero or outside the configured metre range are
   removed. Remaining pixels must have enough locally agreeing four-connected
   depth neighbors. A configured MAD interval then rejects distant depth modes.
   The source depth array is never modified; a derived masked-depth array sets
   rejected pixels to zero.
6. Deprojection uses the saved color intrinsics and metres. Open3D voxel
   reduction and statistical outlier removal run after vehicle mask selection.
   DBSCAN retains only the largest coherent vehicle component. Every stage
   reports its point count.
7. With a fusion window greater than one, cleaned static-object clouds are
   associated by world-space median centre, merged, voxelized, and transformed
   back to the current camera frame. This requires a camera-to-world pose for
   every frame or an explicit fixed-camera assumption. Moving vehicles require
   object poses and are not fused safely by this stage.
8. The default geometric box stage fixes the class reference length, width,
   and height. For each candidate yaw, it selects the corners that constrain
   the four detector-box edges and solves a weighted least-squares system for
   the camera-frame center. The equations include the two horizontal edges,
   two vertical edges, road-plane contact, and 15th-percentile front depth.
   Reprojection error plus cloud-containment overflow selects the final pose.
   The `2d_constrained` and `cloud_obb` modes remain explicit alternatives.
9. A detection is accepted only if its point count, extents, class size limits,
   and depth spread pass. Failures have explicit `rejection_reasons` and retain
   the measurements that could be computed.
10. A valid road plane also defines a BEV coordinate system. Its origin is the
    color-camera origin projected onto the road; X points right, Y points along
    projected camera forward, and Z points up. The saved ground normal points
    toward camera down, so BEV up uses its negation.
11. Each accepted source `OrientedBox` is transformed into that frame without
    refitting. The bottom four transformed corners form the counter-clockwise
    `footprint_xy_m`; the box's local positive length axis yields the BEV
    heading and yaw. The renderer draws the same derived boxes and fitting
    clouds used for `bev_results.jsonl`.

## Result and output state

Every retained vehicle detection produces a `DetectionResult`, including
rejected detections. Its status begins as `rejected`; the pipeline changes it
to `accepted` only after the OBB quality checks pass. Errors during cloud
cleanup or OBB fitting add a reason and leave a rejected record.

Ground-plane diagnostics are copied into every result record because the plane
belongs to the frame while the records belong to individual detections. When
RANSAC cannot provide a plausible ground plane, every retained vehicle in that
frame is rejected with `ground_plane_error`; the pipeline does not restore the
previous free-rotation OBB.

For a frame with detections, the writer stores the source mask, eroded sampling
mask, derived masked depth, result JSON, and optionally a per-frame PLY cloud
below that detection's folder. Enabled temporal fusion also writes the fused
box-fitting cloud. The frame overlay combines source RGB, masks, 2D labels,
and any fitted OBBs.
The output JSONL is atomically replaced after the capture run, so it contains
one record per retained detection from that run rather than accumulating
duplicates.

`bev_results.jsonl` is also atomically replaced. It contains accepted boxes
only because it is derived from accepted 3D geometry. Each row includes both
directions of the frame-local BEV/color-camera rotation, its BEV origin in
camera coordinates, the transformed box pose, and its footprint. The renderer
writes `birdseye.png` under each frame directory when a valid ground plane is
available; an empty image is still useful when no vehicle box passes quality.

`config.json` stores the requested checkpoint name/path, its resolved path and
SHA-256 when available, Ultralytics version,
settings, coordinate convention, and cloud-save choice. A later run with
different provenance is stopped instead of silently rewriting that config.
Matching configurations can be rerun. Frame-only runs use
`bbox_3d/frame_<index>/` for their report and artifacts so they do not replace
capture-wide JSONL or configuration.

## Audit-only flow

```mermaid
flowchart TD
  A[Capture directories] --> B[Load color calibration]
  B --> C[Pair by exact suffix]
  C --> D[Decode and validate each pair]
  D --> E[Measure dimensions, depth type, valid-depth fraction]
  E --> F[Write bbox_3d/audit.json]
```

Audit mode reads source images to validate them and measure nonzero depth
coverage. It does not perform inference, deprojection, point-cloud processing,
or OBB fitting. Invalid pairs and their reasons appear in the audit report.
With `--frame-index N`, it audits only that frame pair and writes
`bbox_3d/frame_<index>/audit_frame_<index>.json`.

## Failure and recovery behavior

- Invalid capture path or calibration: stop with a contextual command-line
  error.
- Missing image counterpart or corrupt/mismatched pair: report and continue
  with other pairs.
- Missing vehicle segmentation mask: use the recorded nearest-depth box
  fallback.
- No usable points, failed cloud cleaning, or failed OBB: write a rejected
  detection record with diagnostics/reason.
- Missing local depth support, MAD rejection, or no connected 3D component:
  retain depth artifacts and reject when too few points remain.
- Insufficient plane inliers or a dominant plane that is too vertical: retain
  2D and depth artifacts, but reject the 3D box with `ground_plane_error`.
- Requested temporal fusion without poses or a fixed-camera assertion: stop
  with a `PoseError` before processing the capture.
- Different model/settings against an existing `config.json`: stop and require
  a clean derived output directory for the new run.
- Missing optional package: explain the required package file and stop or
  reject affected detections with the dependency error in result metadata.

## Radar-to-RGB-D comparison flow

```mermaid
flowchart TD
  A[RGB-D results.jsonl] --> C[Validate reference camera-frame boxes]
  B[Radar camera-frame JSON or JSONL] --> D[Validate frame name, pose, extent]
  C --> E[Require shared frame_index]
  D --> E
  E --> F[Pure oriented 3D IoU assignment]
  E --> G[Pure confidence-ranked AP calculation]
  F --> H[matches.jsonl and iou_report.csv]
  G --> I[comparison_summary.json]
  H --> I
```

The radar bounding-box generator owns the physical calibration. It converts
radar centers and rotations to the RealSense color-camera frame before writing
each record. The comparison program never re-applies that transform: it reads
only `center_m_camera`, `extent_m`, and `rotation_matrix_camera` when the radar
record declares `coordinate_frame.name` as `realsense_color_camera`.

`load_boxes` is the input boundary. It accepts files or result directories,
filters rejected records, and rejects missing, non-finite, non-orthonormal, or
wrong-frame geometry. Its output is immutable `BoundingBox3D` values. The
comparison can only proceed when reference and radar records share at least
one `frame_index`; this prevents a believable but invalid metric across
different captures.

`assign_maximum_iou` is a pure geometry stage. It groups objects by frame,
forms all permitted oriented IoUs, and creates one-to-one assignments that
maximize total overlap. Zero-overlap and class-incompatible objects remain
unmatched. `oriented_box_iou` derives convex-intersection vertices from box
corners and half-space intersections, then divides the convex hull's volume by
the union volume.

`calculate_map` is a separate pure metric stage. It orders accepted radar
predictions by `detection_confidence`, permits a reference box to be claimed
once at each IoU threshold, and integrates the interpolated precision-recall
curve. It returns an explicit unavailable result when any accepted radar box
lacks a finite score. This keeps IoU inspection available while preventing an
arbitrary mAP ranking.

`write_comparison_outputs` is the output boundary. It writes the full pair
state to `matches.jsonl`, a compact review table to `iou_report.csv`, and
counts, aggregate IoU, AP, and mAP to `comparison_summary.json`. No output
writer changes source measurements or comparison state.

## RGB-D alignment-correction flow

```mermaid
flowchart TD
  A[Native RGB image] --> B[YOLO retina mask]
  B --> C[Clip mask to detector box]
  C --> D[Exclude all vehicle masks from road RANSAC]
  D --> E[Ground plane]
  C --> F[Select RGB-D depth through 8 m]
  F --> G[Remove points within 4 cm of road]
  G --> H[Cloud cleanup and largest component]
  E --> I[Class geometry plus yaw-wise least-squares translation]
  H --> I
  I --> J[Ground-aligned OBB]
```

The inference boundary requests native-resolution Ultralytics masks. A
non-native model response uses nearest-neighbour resizing only as a compatibility
fallback, then mask pixels outside the corresponding original-image detector box
are removed. This keeps depth sampling in the same pixel geometry as aligned
RealSense depth.

Before road RANSAC, the processor unions all vehicle masks and removes those
pixels from candidate road depth. The estimated ground plane then removes
vehicle-cloud points closer than 4 cm to the road, while retaining the original
cloud when removal would make the cloud too small for quality evaluation.

The default box stage uses reference class length, width, and height, the 15th
depth percentile of the cleaned cloud, the fitted ground plane, and the native
YOLO detector box. It searches yaw candidates and solves a weighted linear
system for each camera-frame center. The system jointly constrains the four
detector-box edges, nearest depth, and road contact. The solver selects the box
with the lowest projected-rectangle and point-containment error. This avoids
deriving yaw and extents from incomplete stereo-depth vehicle shells.

`--box-fit-mode 2d_constrained` retains the earlier direct-anchor yaw search;
`--box-fit-mode cloud_obb` retains the minimum-area rectangle cloud fit.
Configuration provenance records the selected box mode and the ground-point
removal policy.
