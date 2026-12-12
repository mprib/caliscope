# Caliscope

Caliscope calibrates multicamera rigs for 3D motion capture.
It estimates each camera's lens parameters and 3D pose so downstream tools can triangulate accurately.
Licensed under BSD-2-Clause.

## How it works

Triangulating a 3D point from multiple cameras requires knowing each camera's optical properties and where it sits in space.
Measuring those by hand is impractical, so Caliscope recovers them from video.

Calibration has three steps.
First, intrinsic calibration estimates each camera's focal length and lens distortion individually.
Next, extrinsic calibration finds where the cameras sit relative to each other using bundle adjustment across shared views.
Finally, you align the rig to a usable world coordinate frame with vertical pointing up, distances in meters, and the floor at zero.

You can run the workflow in the desktop app, which visualizes each step, or from Python using the [Scripting API](scripting.md).

## Calibrating with a target

Print a ChArUco board, an ArUco marker, or a chessboard, and move it through the capture volume.
Every camera does not need to see the target at the same time.
A single marker on a sheet of paper can calibrate a rig when it connects all the cameras through synchronized pairwise views.
For surround rigs where cameras face each other, a double-sided board links opposing views.

## Calibrating without a target

From Python, you can also calibrate camera positions from synchronized video of a person moving through the volume, using pose keypoints instead of a board.
This workflow requires calibrated lens intrinsics.
The scene then supplies the world frame using estimated vertical, a known distance for scale, and the floor height.
See the [Pose-Based Calibration guide](pose_based_calibration.md) to run this workflow from Python, or [Validation](validation.md) for benchmark results against BioCV.
To see it run end to end on public sample video, install a tracking extra and run `caliscope demo` (see [Installation](installation.md#5-launch-from-the-command-line)).

## Output

The desktop app saves the calibrated rig as `camera_array.toml` in the workspace folder and exports an aniposelib-compatible copy (`camera_array_aniposelib.toml`) for tools such as [Pose2Sim](https://github.com/perfanalytics/pose2sim) and [anipose](https://anipose.readthedocs.io/).

Caliscope also includes a basic reconstruction pipeline for checking calibration quality and exporting 3D landmarks.
For full 3D pose and biomechanical analysis, use Pose2Sim or anipose.

## Getting started

- [Installation](installation.md) covers setup.
- [Project Setup](project_setup.md) explains the workspace layout.
- The [sample project](sample_project.md) includes downloadable video to test the full pipeline.
- The [Scripting API](scripting.md) documents the Python workflow.

Questions: [Discussions](https://github.com/mprib/caliscope/discussions).
Bugs: [Issues](https://github.com/mprib/caliscope/issues).
