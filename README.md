<div align="center">

# Caliscope

*Multicamera calibration for 3D motion capture*

[![PyPI - Downloads](https://img.shields.io/pypi/dm/caliscope?color=blue)](https://pypi.org/project/caliscope/)
[![PyPI - License](https://img.shields.io/pypi/l/caliscope?color=blue)](https://opensource.org/license/bsd-2-clause/)
[![PyPI - Version](https://img.shields.io/pypi/v/caliscope?color=blue)](https://pypi.org/project/caliscope/)
[![GitHub last commit](https://img.shields.io/github/last-commit/mprib/caliscope.svg)](https://github.com/mprib/caliscope/commits)
[![pytest](https://github.com/mprib/caliscope/actions/workflows/pytest.yml/badge.svg)](https://github.com/mprib/caliscope/actions/workflows/pytest.yml)
</div>

Caliscope is an open-source Python toolkit that calibrates multicamera rigs for 3D motion capture.
From calibration videos, it estimates each camera's focal length and lens distortion, as well as its position and orientation relative to the other cameras.
Run it from the desktop app, which visualizes each stage of processing, or from the scripting API for routine workflows.

In a nine-camera benchmark against a Qualisys-aligned reference, board-based calibration agrees to sub-millimeter accuracy.
Without a board, calibrating from a single walking video still recovers 3D joint angles within 0.2°, with a small translation shift (~1.4 cm) along the walking direction and roughly 1% scale error (see [Validation](#validation)).

## Calibration features

| Feature | What you can do |
|---------|-----------------|
| Partial camera overlap | Calibrate without every camera seeing the target at once. Cameras connect through overlapping pairwise views. |
| Double-sided targets | Use both faces of a calibration target for cameras facing each other. See the [target guide](https://mprib.github.io/caliscope/calibration_targets/) for how to build and configure one. |
| Measured marker distances | Include measured distances between ArUco markers as scale constraints. |
| Calibration review | Inspect overlapping calibration board views, reprojection error, and scale accuracy of the calibration target. |
| Align to calibration board origin | Set the world origin and axes from the board's position in a chosen video frame. |
| Align to vertical from video | Estimate which way is up from each camera's video. Scripting API only. |
| Calibration export | Save the calibration as TOML, with an aniposelib-compatible copy for [Pose2Sim](https://github.com/perfanalytics/pose2sim) and [anipose](https://anipose.readthedocs.io/). |

In the desktop app, calibrate lenses with a ChArUco board or chessboard, and camera positions with a ChArUco board or ArUco markers.
The scripting API also accepts a chessboard for camera positions.
The measured dimensions of your calibration target set the scale of the result.

A [pose-based workflow](https://mprib.github.io/caliscope/pose_based_calibration/) calibrates camera positions and orientations from a person moving through the scene instead of a calibration board (lens calibration required in advance).
Watch the [pose-based calibration walkthrough](https://youtu.be/JM1aT9WjkJw) for how the pipeline works, or see [Validation](#validation) for measured performance on a nine-camera benchmark.

## Validation

Caliscope v0.12.0 was compared with the Qualisys-aligned reference calibration supplied with the [BioCV Motion Capture Dataset](https://doi.org/10.15125/BATH-01258) (Evans et al., 2024) across nine cameras, 13 participants, and 116 held-out trials (walking, running, jumping, and hopping).
All three camera rigs shared BioCV's fixed lens intrinsics and RTMPose-m (Halpe26) 2D keypoints to isolate extrinsic calibration.

| Difference from BioCV (median across 13 participants) | Board | Pose-based (one walk) |
|---|---:|---:|
| **Camera geometry** | | |
|  Camera center | 0.76 mm | 29.1 mm |
|  Camera orientation | 0.007° | 0.25° |
| **3D reconstructed motion (RMS)** | | |
|  Joint trajectory, left/right* | 0.2 mm | 1.5 mm |
|  Joint trajectory, forward/backward* | 0.7 mm | 14.3 mm |
|  Joint trajectory, vertical | 0.2 mm | 2.1 mm |
|  Joint angle | 0.09° | 0.18° |

*\*Fixed room axes defined by the straight-line walk used for pose-based calibration (forward/backward along the walkway, left/right across it).*

Board calibration agreed with the reference to a median camera-center difference of 0.76 mm and joint angle difference of 0.09°.
Pose-based calibration from a single straight-line walk preserved joint angles and left/right and vertical positions, but shifted positions along the walkway depending on location.
A potential reason is that a single straight walk concentrates keypoints in a narrow corridor along one axis.
Broader movement patterns may produce different results.

Without a calibration board, averaging GeoCalib vertical estimates across nine cameras reached 0.27° mean error (compared with 1.23° per camera).
See the [validation summary](https://mprib.github.io/caliscope/validation/) for figures, protocol details, and board-free scaling and floor-height benchmarks.

## Install

```bash
uv pip install caliscope             # calibration library and scripting API
uv pip install "caliscope[tracking]" # adds pose tracking and vertical estimation to the API
uv pip install "caliscope[gui]"      # adds the desktop app and 3D viewer, and includes tracking
caliscope                            # launch the app
```

See the [installation guide](https://mprib.github.io/caliscope/installation/) for full setup.
Try the [sample project](https://mprib.github.io/caliscope/sample_project/) with downloadable data.

## Scripting

The scripting API runs the same calibration code as the app, and adds steps the app does not have.
For example, after calibrating, you can level the rig from its own video:

```python
from caliscope.api import CaptureVolume, VerticalEstimate, estimate_vertical

volume: CaptureVolume = CaptureVolume.load("capture_volume")
videos: dict[int, str] = {0: "cam_0.mp4", 1: "cam_1.mp4", 2: "cam_2.mp4"}

vertical: VerticalEstimate = estimate_vertical(videos, volume.camera_array)
volume = volume.oriented(up=vertical.up_per_cam)  # +Z now points up
volume.save("capture_volume_level")
```

Vertical estimates come from a [GeoCalib](https://github.com/cvg/GeoCalib) model converted to ONNX (see the [BioCV vertical-alignment benchmark](https://mprib.github.io/caliscope/validation/#orienting-scaling-and-setting-floor-height-without-a-board)).
They need the `[tracking]` extra, and the model downloads on first use.
The [scripting guide](https://mprib.github.io/caliscope/scripting/) covers the full workflow, including setting world scale and the floor plane without a board.

## Demo

https://github.com/user-attachments/assets/b8bb78de-866e-4ba2-b5c7-674e3a33dd9e

## Reconstruction

To check calibration quality, the desktop app can also track landmarks with ONNX pose models, triangulate them in 3D, and export CSV and TRC files.
See [Tracking & Triangulation](https://mprib.github.io/caliscope/reconstruction/) for the workflow.
For anything beyond a quality check, use a dedicated tool such as [Pose2Sim](https://github.com/perfanalytics/pose2sim).

## Documentation and help

[Full documentation](https://mprib.github.io/caliscope/).
Questions: [Discussions](https://github.com/mprib/caliscope/discussions).
Bugs: [Issues](https://github.com/mprib/caliscope/issues).

## Acknowledgments

Inspired by [anipose](https://github.com/lambdaloop/anipose), created by Lili Karashchuk, PhD.

## License

Caliscope is licensed under [BSD 2-Clause](https://opensource.org/license/bsd-2-clause/).

Optional ONNX models downloaded on first use carry their own permissive upstream licenses: [RTMPose](https://github.com/open-mmlab/mmpose/blob/main/LICENSE) (Apache-2.0), [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) (Apache-2.0), [GeoCalib](https://github.com/cvg/GeoCalib/blob/main/LICENSE) (Apache-2.0), and [OSNet](https://github.com/KaiyangZhou/deep-person-reid/blob/master/LICENSE) (MIT).
