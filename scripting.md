# Scripting API

Caliscope's calibration pipeline is available as Python functions.
You can run intrinsic and extrinsic calibration from a script without the GUI.

The standard install includes the API:

```bash
uv pip install caliscope             # calibration library + scripting API
uv pip install "caliscope[tracking]" # adds ONNX pose tracking for headless scripts
uv pip install "caliscope[gui]"      # adds desktop app, 3D visualization, and pose tracking
```

A complete working script is in `scripts/demo_api.py`.
For a complete pose-based calibration recipe using a person and RTMPose, see [Pose-Based Calibration](pose_based_calibration.md).

For an alternate workflow, `scripts/demo/demo_shared_video_calibration.py` calibrates both intrinsics and extrinsics from one synchronized ChArUco recording.
The script detects the board once, uses each camera's observations for intrinsic calibration, then uses the combined observations for extrinsic calibration.
The recording must include varied board positions and tilts in every camera as well as simultaneous views across cameras.

## Imports

```python
from pathlib import Path
from caliscope.api import (
    CalibrationRun,
    CameraArray,
    CameraDistance,
    CaptureVolume,
    Charuco,
    CharucoTracker,
    ConstraintSet,
    FrameTimestamps,
    ImagePoints,
    IntrinsicCalibrationOutput,
    Stature,
    VerticalEstimate,
    WorldPoints,
    calibrate_extrinsics,
    calibrate_intrinsics,
    estimate_vertical,
    extract_image_points,
    extract_image_points_multicam,
)
from caliscope.reporting import (
    print_camera_pair_coverage,
    print_extrinsic_report,
    print_intrinsic_report,
)
```

`caliscope.api` re-exports the domain classes and calibration functions.
`caliscope.reporting` provides Rich terminal output for quality inspection.

## Step 1: Define the calibration target

Create a Charuco board matching the physical board you recorded:

```python
charuco: Charuco = Charuco.from_squares(columns=4, rows=5, square_size_cm=3.0)
tracker: CharucoTracker = CharucoTracker(charuco)
```

`square_size_cm` sets the scale of all calibrated coordinates.
A 3.0 cm square produces corners spaced 0.03 m apart in object space.
Measure your printed board and use the actual size.

For a two-sided board on a real substrate, pass the measured `thickness_cm` so back-face detections are modeled at their true depth. See [Two-Sided Boards and Thickness](calibration_targets.md#two-sided-boards-and-thickness) for mounting and coverage requirements:

```python
charuco: Charuco = Charuco.from_squares(columns=4, rows=5, square_size_cm=3.0, thickness_cm=0.6)
```

### Printing the board

The GUI's board panel also collects a board width, height, and unit.
Those dimensions never reach the calibration.
Both the GUI and `from_squares` pin the geometry to the measured square size, so the width and height set only the aspect ratio of the printed image.
A board built by `from_squares` and the same board configured in the GUI produce identical corner positions.

Use the full constructor when you want a printable board sized to your paper:

```python
charuco: Charuco = Charuco(
    columns=4,
    rows=5,
    board_width=8.5,
    board_height=11.0,
    units="inch",
    square_size_override_cm=5.4,
)
charuco.save_image("charuco.png")
charuco.save_mirror_image("charuco_mirror.png")
```

Print it, measure a square with calipers, and pass the measurement as `square_size_override_cm`.
Printers rescale.
The mirror image is the back face of a two-sided board.

## Step 2: Build a camera array from video metadata

```python
intrinsic_videos: dict[int, Path] = {
    0: Path("intrinsic/cam_0.mp4"),
    1: Path("intrinsic/cam_1.mp4"),
    2: Path("intrinsic/cam_2.mp4"),
    3: Path("intrinsic/cam_3.mp4"),
}
cameras: CameraArray = CameraArray.from_video_metadata(intrinsic_videos)
```

This reads the resolution of each video and creates uncalibrated `CameraData` entries.
The dictionary keys are camera IDs, which must stay consistent across intrinsic and extrinsic videos.

## Step 3: Intrinsic calibration

For each camera, extract charuco corners from the intrinsic video, then solve for the camera matrix and distortion coefficients:

```python
for cam_id, video in intrinsic_videos.items():
    points: ImagePoints = extract_image_points(video, cam_id, tracker, frame_step=5)
    cal: IntrinsicCalibrationOutput = calibrate_intrinsics(points, cameras[cam_id])
    cameras[cam_id] = cal.camera

    print_intrinsic_report(cal)
```

`frame_step=5` processes every 5th frame.
Intrinsic calibration needs roughly 30 diverse frames, so skipping frames saves time without sacrificing quality.

`extract_image_points` shows a Rich progress bar by default.
Pass `progress=None` to suppress it.

`calibrate_intrinsics` returns an `IntrinsicCalibrationOutput` containing the calibrated `CameraData` and an `IntrinsicCalibrationReport` with RMSE and coverage metrics.
`print_intrinsic_report` prints these with color-coded quality badges.

For standard cameras, `calibrate_intrinsics` keeps the `k3` distortion term at zero by default (`fix_k3=True`).
Pass `fix_k3=False` to fit it.
If `k3` comes out nonzero, extrinsic calibration holds that camera's intrinsics fixed while still solving its position and orientation.
Fisheye cameras do not use `k3`, so passing `fix_k3=False` for one raises `CalibrationError`.
See [Camera Model Considerations](intrinsic_calibration.md#camera-model-considerations) for why `k3` is off by default.

Intrinsic calibration is recommended before extrinsic calibration.
The extrinsic pipeline can also estimate intrinsics from scratch (see [Calibrating without intrinsics](#calibrating-without-intrinsics)), but only when the capture passes the [depth-ratio check](extrinsic_calibration_reference.md#depth-ratio-check).
If that check fails, the pipeline falls back to rough guesses for focal length and distortion.

To save intrinsics-only cameras for [pose-based calibration](pose_based_calibration.md), call `cameras.to_toml("camera_array.toml")`.

## Step 4: Extract time-aligned points for extrinsic calibration

```python
extrinsic_videos: dict[int, Path] = {
    0: Path("extrinsic/cam_0.mp4"),
    1: Path("extrinsic/cam_1.mp4"),
    2: Path("extrinsic/cam_2.mp4"),
    3: Path("extrinsic/cam_3.mp4"),
}
ext_points: ImagePoints = extract_image_points_multicam(extrinsic_videos, tracker, frame_step=3)
```

The function uses up to one worker per camera, limited by available CPUs and capped at eight workers.
It aligns frames by timestamp and tracks the aligned frames.
The result is a single `ImagePoints` DataFrame with observations from all cameras.
See [Point tables](#point-tables) for its columns.

If your cameras were not hardware-synchronized, pass a timestamps CSV path or a `FrameTimestamps` object:

```python
ext_points = extract_image_points_multicam(extrinsic_videos, tracker, timestamps="timestamps.csv", frame_step=3)
```

Omit `timestamps` when all videos start at the same instant with constant frame rates.
Caliscope then assigns frame `i` timestamp `i / fps` from each video's reported frame rate.

### Frame timestamps

Multi-camera extraction and tracking functions (`extract_image_points_multicam`, `track_objects`, `track_objects_and_keypoints`) accept `timestamps` as a `FrameTimestamps` object, a CSV path, or `None`.
Build or transform timing explicitly with `FrameTimestamps`:

- `FrameTimestamps.from_csv(path)` loads `cam_id` and `frame_time` columns, assigning decoded frame indices `0..N-1` per camera in row order.
- `FrameTimestamps.from_videos(videos, anchors=..., fps=...)` builds constant-interval timing `(i - anchor) / fps` when one frame per camera marks a shared event or reported video frame rates are inexact.
- `ts.shifted({cam_id: seconds})` returns a new `FrameTimestamps` with per-camera time offsets added (positive shifts move a camera's frames later).
- `ts.select(cam_ids)` restricts timing to selected cameras, and `ts.to_csv(path)` saves canonical `(cam_id, frame_time)` timestamps.

`frame_step` works on time-aligned moments, not raw frames.
`frame_step=10` processes every 10th synchronized moment.

If a camera recorded sideways, give it a quarter-turn count, the same value the GUI's rotate buttons set:

```python
ext_points = extract_image_points_multicam(extrinsic_videos, tracker, rotation_counts={2: 1, 3: -1})
```

Rotation decides only what the tracker sees.
Detected points come back in original image coordinates either way, so calibration results do not change.
Charuco, ArUco, and chessboard detection is already rotation-invariant and ignores the setting.
ONNX pose trackers need it because they were trained on upright people.

### Check camera pair coverage

Before calibrating, verify that camera pairs share enough observations:

```python
print_camera_pair_coverage(ext_points)
```

This prints a lower-triangle grid of shared observation counts and flags structural problems (e.g., a camera pair with zero overlap).

## Step 5: Calibrate

`calibrate_extrinsics` runs the same pipeline as the GUI's Calibrate button: bootstrap camera poses from pairwise PnP, robust bundle adjustment, outlier filtering, and a final re-optimization.

```python
constraints: ConstraintSet = ConstraintSet.from_charuco(charuco)
run: CalibrationRun = calibrate_extrinsics(ext_points, cameras, constraints)
volume: CaptureVolume = run.capture_volume
```

The constraints feed the board's known corner geometry into bundle adjustment as rigidity information, which stabilizes the solution and locks world scale.
Build them from the same board definition you used for tracking.

Two keyword arguments matter most:

- `refine_intrinsics` (default `True`): adjust each camera's focal length and leading distortion (`k1`, `k2`) along with the camera poses.
  Cameras that cannot be refined (fisheye, nonzero `k3`, or out-of-bounds distortion) stay locked and are excluded from the [depth-ratio check](extrinsic_calibration_reference.md#depth-ratio-check).
  If any remaining camera has too little near-to-far coverage, refinement is skipped for the whole rig.
- `filter_percentile` (default `2.5`): the worst percentage of observations removed per camera between the two optimization passes.

The returned `CalibrationRun` carries the calibrated volume plus diagnostics:

```python
run.capture_volume  # the calibrated CaptureVolume
run.refined_cam_ids  # cameras whose intrinsics were refined
run.intrinsic_refinement_skipped  # True if refinement was requested but skipped by the depth-ratio check
run.synthesized_cam_ids  # cameras whose intrinsics started from a blind guess
run.intrinsic_estimates  # initial vs recovered f, k1, k2 per camera
run.dropped_static_markers  # static markers excluded for moving (ArUco path)
```

Per-camera near/far depth ratios are available via `compute_depth_ratios(run.capture_volume)` (`from caliscope.core.scale_accuracy import compute_depth_ratios`).

Check `intrinsic_refinement_skipped` when you expected refinement: a `True` here with poor results usually means the target was not moved toward and away from the cameras enough.

By default, `calibrate_extrinsics` shows a progress spinner in the terminal.
Pass your own callback (`progress=lambda pct, msg: print(pct, msg)`) to handle progress yourself, or `progress=None` to run silently.

### Manual pipeline control

The one-call pipeline is built from pieces you can also drive yourself:

```python
volume: CaptureVolume = CaptureVolume.bootstrap(ext_points, cameras, constraints=constraints)
volume = volume.optimize(strict=False)
volume = volume.filter_by_percentile_error(2.5)
volume = volume.optimize(strict=False)
```

`bootstrap` estimates initial camera positions from pairwise PnP and triangulates 3D points.
`optimize` runs bundle adjustment.
Both return new `CaptureVolume` instances (the originals are unchanged).
Reach for this when you want a nonstandard sequence, for example extra filter passes or intermediate inspection.
Otherwise prefer `calibrate_extrinsics`, which adds the robust loss, the depth-ratio check, and the static-marker guard.

## Step 6: Align to object coordinates

```python
sync_idx = volume.unique_sync_indices[len(volume.unique_sync_indices) // 2]
volume = volume.align_to_object(sync_idx)
```

This applies a rigid transform (rotation and translation, no scaling) that aligns the world coordinate frame to the board's position at the chosen sync index.
Pick a frame where the board is at your desired origin.

### Rotate the axes

The board rarely lands with its axes where your lab convention wants them.
`rotate` turns the whole volume, cameras and points together.
It is what the GUI's X, Y, and Z buttons call:

```python
volume = volume.rotate("x", 90)
volume = volume.rotate("z", -90)
```

Positive angles follow the right-hand rule: counter-clockwise looking down the positive axis toward the origin.
The GUI buttons are fixed at 90 degrees, but any angle works here.

### Shift the origin

`translate` moves the whole volume by a fixed offset in meters:

```python
volume = volume.translate(z=0.02)
```

Shape and scale do not change, only where the rig sits in world coordinates.
Positive z raises everything.
Use it for shifts that `grounded` and `centered` do not cover.

### Orienting to gravity without a board

A pose-based calibration has no board to align to, so the orientation comes from the scene instead.
Estimate the vertical direction from the extrinsic calibration videos before you orient the volume:

```python
vertical: VerticalEstimate = estimate_vertical(extrinsic_videos, cameras)
volume = volume.oriented(up=vertical.up_per_cam)  # +Z becomes vertical
volume = volume.scaled(CameraDistance(cam_a=0, cam_b=3, meters=4.2))
volume = volume.grounded(mode="pooled_1st_percentile", lowest_point_height_m=0.02)
volume = volume.centered()  # XY origin at the camera centroid
```

Set the vertical direction and metric scale before grounding.
You can call `oriented` and `scaled` in either order.
`grounded` assumes Z is vertical and its height offset is in meters.
`centered` changes only XY, so it can follow grounding without changing floor height.
`oriented` takes a per-camera up vector, which `estimate_vertical` produces from the video.

### Set metric scale

Use a measured camera baseline when you have one:

```python
volume = volume.scaled(CameraDistance(cam_a=0, cam_b=3, meters=4.2))
```

Otherwise, a Halpe26 model card can create a stature cue from the subject's measured standing height.
Of the built-in cards, the Halpe26 variants define the required `[stature]` chain.
Custom cards can define their own.
Load the same card used for pose tracking, then pass its cue to `scaled`:

```python
from importlib.resources import files

from caliscope import MODELS_DIR
from caliscope.trackers.model_card import ModelCard

card_path = Path(str(files("caliscope.trackers.model_cards"))) / "rtmpose_l_halpe26.toml"
card: ModelCard = ModelCard.from_toml(card_path, models_dir=MODELS_DIR)
volume = volume.scaled(card.stature_cue(meters=1.78))
```

By default, the cue uses the pose keypoints for `object_id=0` in the volume you scale, not a separate `triangulate` result.
To use an associated person, apply the [`associate_tracks`](track_association.md) links before building the volume.
A volume calibrated from a board holds board corners, not keypoints, so the cue does not apply.

`stature_cue(meters=...)` returns a `Stature` with default options.
To measure another object or set the uncertainty, replace fields on the cue or build `Stature` directly:

```python
from dataclasses import replace

cue: Stature = replace(card.stature_cue(meters=1.78), object_id=1, sigma_m=0.03)
volume = volume.scaled(cue)
```

`sigma_m` defaults to 1% of `meters`.
`scaled` fits multiple distance cues by inverse-variance-weighted least squares.
It warns when a pair's implied scale factors differ by more than twice their combined scale uncertainty.
A `CameraDistance` defaults to `sigma_m=0.01`.
Because the stature chain only approximates standing height (see below), raise its `sigma_m` if a tape-measured camera distance should dominate.

For each complete frame, the stature cue sums heel-to-ankle, ankle-to-knee, knee-to-hip, and hip-to-shoulder distances on each side.
It averages the two side totals, adds the distance from the shoulder midpoint to the head, and takes the median across frames.
It applies no posture filter or correction factor.
The chain only approximates standing height.
The heel keypoint sits above the floor, and joint-to-joint segments are not perfectly vertical even in a standing pose.
Pass the subject's measured standing height as `meters`, and expect some scale bias from these differences.
Frames missing any required point are skipped.
If no complete frames remain, the cue raises `ValueError`.
`stature_cue` also raises `ValueError` for model cards without a stature chain or whose chain names points absent from the card.

### Aligning to the floor without a board

You may have one point that should align with the ground plane, such as a marker on the foot.
The `grounded` method will shift the cameras and tracked subject such that the lowest point intersects with the ground plane.
Supply `lowest_point_height_m` yourself when that point has a known height above the floor.
Model cards do not provide a floor-height default.

```python
volume = volume.grounded()
```

If the points that set the floor sit above it (ankle or heel keypoints, for example), pass the gap as `lowest_point_height_m`:

```python
volume = volume.grounded(mode="pooled_1st_percentile", lowest_point_height_m=0.02)
```

The above places the 1st-percentile keypoint height 2 cm above `z = 0`.

With the default single-lowest-point mode, one noisy 3D point dipping below the real floor will lift the rest of the reconstruction above `z = 0` (and adding a positive `lowest_point_height_m` will lift it further).
`mode="pooled_1st_percentile"` ignores extreme low outliers.
Inspect the grounded reconstruction in the viewer before choosing an offset for your setup.

## Step 7: Inspect results

```python
print_extrinsic_report(volume)
```

The report shows optimization status, reprojection error percentiles, per-camera breakdowns, and scale accuracy metrics when known target distances are available for comparison.

## Step 8: Save

```python
volume.save("capture_volume")
```

This writes `camera_array.toml`, `image_points.csv`, and `world_points.csv` to the directory, plus `constraints.toml` when the volume carries constraints.
To reload later:

```python
volume: CaptureVolume = CaptureVolume.load("capture_volume")
cameras: CameraArray = CameraArray.from_toml("capture_volume/camera_array.toml")
```

### Aniposelib export

Pose2Sim, anipose, and other aniposelib-compatible tools want their own TOML layout.
The GUI writes one to the workspace root every time it saves.
A script asks for it:

```python
volume.camera_array.to_aniposelib_toml("camera_array_aniposelib.toml")
```

Only posed cameras are written, with rotations as Rodrigues vectors.
The `[metadata]` error value is a placeholder (`0.0`).
`save` does not write this file.

## Select one person per camera

Use this workflow when one person covers the most image area in every camera.
Caliscope chooses a track independently in each view and assigns it `object_id` 0.
It does not check that the cameras chose the same person.
To match people across calibrated cameras, see [Cross-Camera Track Association](track_association.md).

Both examples use the same videos, timing and Halpe26 model.
Replace the paths and camera IDs with those from your recording.
The example assumes the videos start at the same instant, so each camera uses frame 0 as its anchor.
The setup downloads any missing pose and detector weights.

```python
from importlib.resources import files
from pathlib import Path

from caliscope import MODELS_DIR
from caliscope.api import BoxTracks, FrameTimestamps, ImagePoints
from caliscope.trackers.model_card import ModelCard
from caliscope.trackers.model_download import download_and_extract_model
from caliscope.trackers.onnx_tracker import OnnxTracker

videos = {
    0: Path("recording/cam_0.mp4"),
    1: Path("recording/cam_1.mp4"),
    2: Path("recording/cam_2.mp4"),
}
timestamps = FrameTimestamps.from_videos(videos, anchors={cam_id: 0 for cam_id in videos})
card_path = Path(str(files("caliscope.trackers.model_cards"))) / "rtmpose_l_halpe26.toml"
card = ModelCard.from_toml(card_path, models_dir=MODELS_DIR)
for missing in card.missing_downloads:
    download_and_extract_model(missing, MODELS_DIR)
pose_tracker = OnnxTracker(card)
assert pose_tracker.detector is not None
```

### Estimate keypoints for all tracks in one pass

Use `track_objects_and_keypoints` to decode each video once.
This example estimates keypoints for all tracks at every fourth synchronized moment, then keeps the primary track in each camera.

```python
from caliscope.api import track_objects_and_keypoints

box_tracks: BoxTracks
all_points: ImagePoints
box_tracks, all_points = track_objects_and_keypoints(
    videos,
    pose_tracker.detector,
    pose_tracker,
    timestamps=timestamps,
    frame_step=4,
    min_confidence=pose_tracker.card.confidence_threshold,
)
subject_boxes: BoxTracks = box_tracks.exclude_edge_boxes(margin_px=24).primary_tracks()
image_points: ImagePoints = all_points.filter_to_boxes(subject_boxes)
```

`all_points` retains keypoints for every track with its original negative (unlinked) `object_id`.
`filter_to_boxes` selects keypoints in memory and assigns each one the `object_id` of its box.
Use boxes and keypoints from the same tracking run.

### Select boxes before estimating keypoints

For this alternative, start from the same setup and skip the one-pass example.
The first pass tracks boxes.
The second reads the videos again to estimate keypoints in the selected boxes.

```python
from caliscope.api import estimate_keypoints, track_objects

box_tracks: BoxTracks = track_objects(videos, pose_tracker.detector, timestamps=timestamps, frame_step=4)
subject_boxes: BoxTracks = box_tracks.exclude_edge_boxes(margin_px=24).primary_tracks()
image_points: ImagePoints = estimate_keypoints(
    videos, pose_tracker, subject_boxes, min_confidence=pose_tracker.card.confidence_threshold
)
```

### Timing and track selection

`BoxTracks` stores observed boxes, camera-local track IDs, source frame indices, image dimensions and inference rotations.
The `timestamps` argument determines `sync_index` and `frame_time`.
Pass a `FrameTimestamps` object, a path to a timestamps CSV, or omit it (`timestamps=None`) to infer frame-0 constant-interval timestamps from each video's reported frame rate.
`frame_index` remains the decoded source-frame index.
With `FrameTimestamps.from_videos(videos, anchors=...)`, frame `i` gets timestamp `(i - anchors[cam_id]) / fps`.
Frames before the anchor have negative times.
Choose anchors known to show the same instant across cameras.
This workflow does not infer timing offsets or stretch video durations.

`primary_tracks` keeps the track whose boxes cover the most image area in each camera, counting each pixel once, and gives its boxes `object_id` 0.
Filtering returns a new container, leaving the original available for inspection.
`exclude_edge_boxes` drops boxes touching a border margin in original image pixels (default `24`) to keep border-clipped detections out of calibration.
`estimate_keypoints` uses the frame indices, times and rotations stored in the selected boxes.
Camera workers share the detector and pose tracker, so both must support concurrent inference.
Each camera tracks its own boxes.

Use `box_tracks.to_csv(path)` and `BoxTracks.from_csv(path)` to save and reload the box stage.
When the tracker detects nothing, `track_objects`, `track_objects_and_keypoints`, and `estimate_keypoints` return empty containers with their usual schema.
No source gaps are filled.
`extract_image_points` and `extract_image_points_multicam` raise `CalibrationError` when the tracker detects nothing.
See [pose-based calibration](pose_based_calibration.md) for model setup, recording assumptions and the complete workflow.

## Triangulate with calibrated cameras

To reconstruct detected image points with known camera poses:

```python
world_points: WorldPoints = image_points.triangulate(cameras, min_views=3)
world_points.to_csv("world_points.csv")
```

`min_views` is the minimum number of distinct posed cameras observing each keypoint at a synchronized moment.
The default is two.
Points below the minimum are omitted, leaving gaps in the reconstruction.
This setting applies to this scripting call; it does not change the GUI's reconstruction settings.
The GUI interpolates up to three consecutive missing 2D samples per camera and keypoint before triangulation.
The scripting call triangulates the supplied points directly.
Rows with a negative (unlinked) `object_id` are dropped with a `CalibrationWarning`.
If every row is unlinked, `triangulate` raises `CalibrationError`.

For objects declared static with `static_object_ids`, observations are pooled across frames and the minimum counts distinct cameras over those pooled observations.
Repeated observations from one camera count as one view.

## Point tables

`ImagePoints` and `WorldPoints` wrap pandas DataFrames, available as `.df`.

| `ImagePoints` column | Meaning |
|---|---|
| `sync_index` | Synchronized moment |
| `cam_id` | Camera |
| `object_id` | Object the point belongs to; negative means unlinked |
| `keypoint_id` | Keypoint (board corner or pose landmark) within the object |
| `img_loc_x`, `img_loc_y` | Pixel location in the original image |
| `obj_loc_x`, `obj_loc_y`, `obj_loc_z` | Known location on the target in its own frame (empty for pose keypoints) |
| `frame_time` | Capture time of the source frame; may be empty |
| `track_id` | Optional. Camera-local track from person tracking |
| `frame_index` | Optional. Source video frame |
| `confidence` | Optional. Pose model score for the keypoint |

| `WorldPoints` column | Meaning |
|---|---|
| `sync_index` | Synchronized moment |
| `object_id`, `keypoint_id` | As in `ImagePoints` |
| `x_coord`, `y_coord`, `z_coord` | World position in meters |
| `frame_time` | Time of the moment in seconds, when known |

Person tracking gives each camera-local track a negative `object_id` until it is linked across cameras.
`primary_tracks` (with `filter_to_boxes` or `estimate_keypoints`) or `associate_tracks` with `apply_associations` assigns non-negative IDs.
Triangulation and calibration use only rows with a non-negative `object_id`.

## Calibrating without intrinsics

When a camera in the array has no intrinsics, `calibrate_extrinsics` synthesizes a starting guess from the resolution and recovers focal length and leading distortion during bundle adjustment.
See [Skipping Intrinsic Calibration](extrinsic_calibration_reference.md#skipping-intrinsic-calibration) for prerequisites.

```python
from caliscope.api import (
    ArucoMarkerSet,
    ArucoTracker,
    CalibrationRun,
    CameraArray,
    ConstraintSet,
    ImagePoints,
    calibrate_extrinsics,
    extract_image_points_multicam,
)

cameras: CameraArray = CameraArray.from_video_metadata(extrinsic_videos)
marker_set: ArucoMarkerSet = ArucoMarkerSet.from_toml("calibration/targets/aruco_marker_set.toml")
tracker: ArucoTracker = ArucoTracker(dictionary=marker_set.dictionary, marker_set=marker_set)
constraints: ConstraintSet = ConstraintSet.from_marker_set(marker_set)

ext_points: ImagePoints = extract_image_points_multicam(extrinsic_videos, tracker, frame_step=3)
result: CalibrationRun = calibrate_extrinsics(ext_points, cameras, constraints)
```
Calibrate fisheye cameras intrinsically first, then run the same extrinsic pipeline.

## Chessboard extrinsics

A plain chessboard can drive the same extrinsic pipeline.
The GUI does not offer it.
The board must meet the symmetry condition in the warning below.

```python
from caliscope.api import (
    CalibrationRun,
    Chessboard,
    ChessboardTracker,
    ConstraintSet,
    ImagePoints,
    calibrate_extrinsics,
    extract_image_points_multicam,
)

chessboard: Chessboard = Chessboard(rows=6, columns=9, square_size_cm=3.0)
tracker: ChessboardTracker = ChessboardTracker(chessboard)
constraints: ConstraintSet = ConstraintSet.from_chessboard(chessboard)

ext_points: ImagePoints = extract_image_points_multicam(extrinsic_videos, tracker, frame_step=3)
run: CalibrationRun = calibrate_extrinsics(ext_points, cameras, constraints)
```

`rows` and `columns` count internal corners, not squares.
`square_size_cm` is required here.
`ConstraintSet.from_chessboard` raises without it, because the recovered world scale would otherwise be wrong.
Detection is all-or-nothing, so a frame where any corner is cut off or covered contributes nothing.

!!! warning "Corner ordering and board symmetry"
    Use a board with one odd and one even inner-corner count, like the 6x9 example above.
    A board with both counts even or both odd looks identical after a half turn, so the detector cannot tell the two orientations apart.
    When two cameras see opposite orientations, corner ids reverse and triangulation silently pairs the wrong points.
    A ChArUco or ArUco target does not have this problem.

## Matching the GUI

The desktop app and scripting API use the same calibration code.
Match refinement and filtering settings when comparing results.
For the one reconstruction difference, see [Triangulate with calibrated cameras](#triangulate-with-calibrated-cameras).

| GUI control | API equivalent |
|---|---|
| Board shape and square size | `Charuco.from_squares(columns, rows, square_size_cm)` |
| Board size and units | Print-only. Use the full `Charuco(...)` constructor. |
| Invert | `Charuco.from_squares(..., inverted=True)` |
| Save board PNG, mirror PNG | `charuco.save_image(path)`, `charuco.save_mirror_image(path)` |
| Camera rotate buttons | `rotation_counts={cam_id: turns}` at extraction |
| Calibrate | `calibrate_extrinsics(points, cameras, constraints)` |
| Refine intrinsics checkbox | `refine_intrinsics=True` |
| Filter outliers | `filter_percentile=2.5` |
| Set origin at frame | `volume.align_to_object(sync_index)` |
| X, Y, Z rotate buttons | `volume.rotate(axis, degrees)` |
| No GUI equivalent | `volume.translate(x, y, z)` |
| Saving a calibration | `volume.save(directory)` |
| `camera_array_aniposelib.toml` | `volume.camera_array.to_aniposelib_toml(path)` |
