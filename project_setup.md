# Workspace Setup

This document explains how to structure your workspace for multicamera calibration and motion capture with Caliscope.

## Initial Project Structure

Caliscope creates the default input folders when you open a workspace.
Generated results and calibration exports appear after processing.

```
workspace/
├── calibration/
│   ├── targets/          # Calibration target configurations (created when a target is saved)
│   ├── intrinsic/        # Per-camera calibration videos (unsynchronized)
│   └── extrinsic/        # Multi-camera calibration videos (synchronized)
├── recordings/           # Motion capture sessions
├── outputs/              # Generated results (see below)
├── project_settings.toml           # Project settings, including external input paths
├── camera_array.toml               # Calibrated camera parameters
└── camera_array_aniposelib.toml    # Aniposelib-compatible export
```

Caliscope skips creating `calibration/intrinsic/` or `calibration/extrinsic/` when you point that source at an external folder (see [External Video Paths](#external-video-paths-and-custom-camera-filenames)).

The application monitors these directories and automatically updates when files are added or changed.

## Camera Identification

Cameras are identified by integer IDs assigned through your video file naming.
Video files must follow the naming convention `cam_N.mp4`, where N is the camera ID (e.g., `cam_0.mp4`, `cam_1.mp4`, `cam_2.mp4`).

- Camera IDs can be any non-negative integer
- Camera IDs do not need to be contiguous (e.g., `cam_0.mp4`, `cam_3.mp4`, `cam_7.mp4` is valid)
- The camera set is determined from the files present in the extrinsic calibration directory
- Camera IDs must remain consistent across intrinsic calibration, extrinsic calibration, and recording sessions

## Stage 1: Intrinsic Calibration

Intrinsic calibration determines each camera's internal properties (focal length, principal point, lens distortion).

Place one video per camera in `calibration/intrinsic/`.
These videos **do not need to be synchronized**.
Each video should show a calibration target (ChArUco board or chessboard) being moved throughout the camera's field of view.
ArUco markers are supported for extrinsic calibration only.

```
workspace/
└── calibration/
    └── intrinsic/
        ├── cam_0.mp4     # Individual camera recordings
        ├── cam_1.mp4     # No synchronization required
        └── cam_2.mp4
```

After calibration, each camera's intrinsic parameters are stored internally for use in extrinsic calibration.

### Extrinsic-Only Projects

The `calibration/intrinsic/` directory can be left empty.
Caliscope can recover camera intrinsics during extrinsic calibration if you move the target toward and away from each camera.
Fisheye cameras still need intrinsic calibration first.
See [the prerequisites](extrinsic_calibration_reference.md#skipping-intrinsic-calibration).
The minimal project layout is then:

```
workspace/
├── calibration/
│   ├── targets/
│   └── extrinsic/
│       ├── cam_0.mp4
│       ├── cam_1.mp4
│       └── cam_2.mp4
└── recordings/
```

The camera set is always derived from the files in `calibration/extrinsic/`, so nothing else changes: synchronization, extraction, and calibration work the same way.

## Stage 2: Extrinsic Calibration

Extrinsic calibration determines the spatial relationship between cameras (their positions and orientations in 3D space).

Place synchronized videos in `calibration/extrinsic/`.
All cameras must observe the same physical space during the same time period.

```
workspace/
└── calibration/
    └── extrinsic/
        ├── cam_0.mp4
        ├── cam_1.mp4
        ├── cam_2.mp4
        └── timestamps.csv      # Optional: per-frame timing data
```

### Frame Synchronization

If your cameras are hardware-synchronized (same frame count in every file), Caliscope aligns them automatically.

!!! warning "Non-synchronized cameras"
    If your cameras are not hardware-synchronized, include a `timestamps.csv` with per-frame timing.
    Without it, Caliscope assigns each camera constant-interval timestamps starting at frame 0 using that video's reported frame rate.
    This assumes aligned starts and leaves extra frames at the end of longer clips unmatched.
    Caliscope warns when frame counts differ or frame rates differ by at least 1%.

### `timestamps.csv` Format

The file must have two columns: `cam_id` and `frame_time`.

```csv
cam_id,frame_time
0,927387.33536115
1,927387.50128975
2,927387.3530109001
0,927387.50643105
1,927387.51819965
2,927387.5063038999
0,927387.6684489499
1,927387.66848565
...
```

- **cam_id**: Must match the camera IDs from your video filenames
- **frame_time**: Numerical timestamp for when the frame was captured (e.g., from Python's `time.perf_counter()`)
- Rows from different cameras may be interleaved in any order, while rows for a single camera must be in strictly increasing decoded-frame order
- Cameras do not need the same number of frames or the same start time

Caliscope matches frames across cameras by their timestamps.
When a camera has no frame for a given moment, that camera contributes no observation at that moment.

### Calibration Output

After extrinsic calibration finishes, Caliscope writes generated files under `outputs/`, plus `camera_array.toml` and `camera_array_aniposelib.toml` in the workspace folder.
Input video directories stay read-only.

```
workspace/
└── outputs/
    ├── intrinsic/
    │   └── reports/
    │       └── cam_0.toml           # Per-camera intrinsic calibration report
    └── extrinsic/
        ├── CHARUCO/                 # Extraction output (tracker name varies)
        │   └── image_points.csv
        └── capture_volume/          # Calibration result
            ├── camera_array.toml
            ├── image_points.csv
            └── world_points.csv
```

The `outputs/extrinsic/capture_volume/` directory holds the calibrated camera system used for 3D reconstruction.
Scripts can load calibration results with `CameraArray.from_toml()` and save with `CaptureVolume.save()`.

## Stage 3: Recording and Reconstruction

For each motion capture session, create a subfolder inside `recordings/` and place synchronized videos in it.
The same synchronization rules apply: provide a `timestamps.csv` if you have per-frame timing, or Caliscope infers frame times in memory from the video files (see [Frame Synchronization](#frame-synchronization)).

```
workspace/
└── recordings/
    └── walking_trial/              # Name the folder descriptively
        ├── cam_0.mp4
        ├── cam_1.mp4
        ├── cam_2.mp4
        └── timestamps.csv          # Optional: same format as extrinsic
```

After reconstruction finishes, Caliscope writes the output files under `outputs/recordings/`:

```
workspace/
└── outputs/
    └── recordings/
        └── walking_trial/
            └── ONNX_rtmpose_t_halpe26/          # Output subdirectory (tracker name)
                ├── camera_array.toml            # Snapshot of calibration used
                ├── xy_ONNX_rtmpose_t_halpe26.csv
                ├── xyz_ONNX_rtmpose_t_halpe26.csv
                ├── xyz_ONNX_rtmpose_t_halpe26_labelled.csv
                └── xyz_ONNX_rtmpose_t_halpe26.trc
```

## External Video Paths and Custom Camera Filenames

You do not need to copy or rename raw videos into the workspace.
Open **File -> Configure Paths...** to point intrinsic calibration, extrinsic calibration, or recording sessions to external folders and inspect which camera files are found or missing before reloading.

- **External folders:** select any source in the left list and browse to a folder on disk or a network share.
  Use **+ Add Recording...** to add an external recording session folder or import a folder of recording subfolders.
- **Project-wide camera filenames:** by default, folder sources expect `cam_N.mp4`.
  Click **Edit Filenames...** (or follow the prompt when a folder contains other videos) to map each camera ID to an exact filename such as `front.mp4` or `right_top.mp4` across every folder in the project.
- **Per-camera relinking:** click **Relink...** on any row in the resolved camera table to point a single camera in that source at a different video file, and click the revert button to return to the folder rule.

Caliscope saves these overrides under `[inputs]` in `project_settings.toml` and reloads the workspace when you click **Apply & Reload**.
Caliscope keeps generated results in the workspace and leaves external video folders untouched.

```toml
[inputs.camera_filenames]
"0" = "front.mp4"
"1" = "right_top.mp4"

[inputs.extrinsic]
folder = "/data/rig_a/extrinsics"

[inputs.recordings.walk_01.files]
"0" = "/data/day1/front.mp4"
"1" = "/data/backup/right_top_fix.mp4"
```

## Output Files

See [Reconstruction](reconstruction.md#output-files) for output file format details.
