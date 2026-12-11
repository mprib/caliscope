# Cameras: Intrinsic Calibration

Intrinsic calibration determines the internal optical properties of each camera: the focal length (in pixels), the optical center (where the camera's optical axis intersects the sensor), and the lens distortion coefficients that correct barrel and pincushion distortion. These parameters are unique to each camera and remain constant as long as the camera's focal length and lens haven't changed.


### Calibration Targets

Caliscope supports both **ChArUco** and **chessboard** patterns for intrinsic calibration. ChArUco boards tolerate partial occlusion and provide unique corner identification, so they tend to produce better results. See [Calibration Targets](calibration_targets.md) for details on creating your calibration board.

Physical board size does not affect intrinsic results.
See [Calibration Targets](calibration_targets.md#physical-size-and-world-scale) for why.

## Processing Steps

1. Place calibration videos in `calibration/intrinsic/` with filenames in the format `cam_N.mp4` (e.g., `cam_0.mp4`, `cam_1.mp4`) as described in [Project Setup](project_setup.md#stage-1-intrinsic-calibration)
2. The Intrinsics tab will enable automatically when videos are detected
3. On the specific camera sub-tab, confirm that the video loaded correctly
4. Confirm by scrolling through the video that the calibration board corners are being recognized (red dots placed on them)
5. Set **Process every** to choose the frame sampling interval (5 by default, meaning every fifth frame).
6. Click **Calibrate** to scan the video once in order and collect the sampled frames where the detector finds corners.
7. Caliscope selects up to 30 frames from those with at least six detected corners and uses them to calibrate the camera.
   It first picks frames with distinct board tilt directions, then fills the remaining slots based on image coverage and pose diversity.

In the results, **Image coverage** shows how much of the image the selected corners cover, and **Board orientations** counts distinct tilt directions found during selection.
Caliscope reports insufficient tilt diversity and can still run calibration.

## Reusability

!!! tip "Reuse across projects"
    Intrinsic calibration only needs to be done once per camera. Copy `camera_array.toml` to a new project as long as focal length, lens, and focus setting haven't changed.

### Camera Model Considerations

Caliscope supports two distortion models:

- **Standard (Brown-Conrady)**: Pinhole model with 5 distortion coefficients (`k1, k2, p1, p2, k3`) for radial and tangential distortion.
  Works well for most cameras, including typical webcams and professional cameras with moderate field-of-view lenses.
- **Fisheye (equidistant)**: 4-coefficient model (`k1, k2, k3, k4`) for extreme wide-angle lenses like GoPros and action cameras.
  Enable this by setting the `fisheye` flag in `camera_array.toml` for the relevant camera.

For standard cameras, Caliscope sets `k3` to zero in the GUI and by default in Python.
`k3` mostly adjusts distortion near the outer corners of the image.
A calibration board rarely reaches those corners, so fitting `k3` often makes the distortion estimate less reliable near the edges.
Two radial distortion values (`k1` and `k2`) are enough for most mocap cameras, and they are the same two that extrinsic calibration can refine later.

To fit `k3` on a standard camera in Python, pass `fix_k3=False` to `calibrate_intrinsics()` (see [Scripting API](scripting.md#step-3-intrinsic-calibration)).
If a camera has a nonzero `k3`, extrinsic calibration keeps its intrinsics fixed and only solves its position and orientation (see [Extrinsic Calibration Reference](extrinsic_calibration_reference.md#intrinsic-refinement)).

If your calibration results show poor reprojection accuracy with a wide-angle lens, try enabling the fisheye model for that camera.

## Recording Tips

- Move the camera, the board, or both. You do not need the same board or camera position as extrinsic calibration.
- Tilt the board at various angles (foreshortening gives the solver more lens geometry information).
- Cover the entire field of view and vary the distance from the camera.
- Move slowly. Use manual focus and good lighting to avoid motion blur and noise.
- Print the board on flat, rigid material. Warping introduces systematic error.

## Programmatic Workflow

Intrinsic calibration can be run from a Python script without the GUI. See the [Scripting API](scripting.md#step-3-intrinsic-calibration) page for a step-by-step walkthrough.
