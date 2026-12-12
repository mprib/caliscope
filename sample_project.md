# Sample Project

A sample dataset demonstrating the calibration workflow is available for [download](https://github.com/mprib/caliscope/releases/download/v0.8.0/lab_test_data.zip).

The sample project is a 5-camera setup with charuco extrinsic calibration.
The cameras were not hardware-synchronized, so the data includes a `timestamps.csv` for frame alignment.
It contains raw input data only: intrinsic calibration videos, extrinsic calibration videos, and one walking recording.
You configure calibration targets and run the pipeline yourself.

The intrinsic calibration videos use a chessboard rather than a charuco board.
A chessboard only yields points when the whole board is visible, so it gives up frames a charuco board would keep.
The extrinsic calibration uses a charuco board.

For a Python example, see [`scripts/demo_api.py`](https://github.com/mprib/caliscope/blob/main/scripts/demo_api.py).
To use it with this dataset, change the project path and use a chessboard tracker for intrinsic calibration.
The script is not included in the PyPI package.

## Pose-based demo

To try calibration without a board, run `caliscope demo`.
It downloads Pose2Sim's single-person sample clip (four cameras) and calibrates the rig from a person walking through the scene.
See [Pose-Based Calibration](pose_based_calibration.md#try-the-runnable-demo) for details.
