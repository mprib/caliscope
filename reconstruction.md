# Reconstruction

!!! note "Calibration verification, not production reconstruction"
    Use this pipeline to inspect calibration quality and export landmarks.
    For production 3D reconstruction, use [Pose2Sim](https://github.com/perfanalytics/pose2sim) or [anipose](https://anipose.readthedocs.io/).
    To hand a calibration to those tools, use `camera_array_aniposelib.toml`, which the GUI writes to the workspace root.
    It holds posed cameras only, in the aniposelib TOML layout.
    The export is checked for format but has not been round-trip tested against Pose2Sim or anipose.
    The export contains camera calibration parameters only.

The pipeline tracks 2D landmarks with ONNX pose models, then triangulates them into 3D using the calibrated cameras.
Caliscope includes five RTMPose Halpe26 and two COCO-WholeBody cards.
Download their weights in the app.
Custom ONNX models with a SimCC head, such as other RTMPose variants, work through a model card.
Caliscope can read single-output grayscale heatmaps, but SLEAP exports remain untested.
DeepLabCut exports are not supported.
See [Custom ONNX Trackers](onnx_trackers.md) for setup.

With the built-in cards, Reconstruct estimates keypoints for the largest detection independently in each camera and frame.
To track and link several people, use the scripting API (see [Cross-Camera Track Association](track_association.md)).

## Workflow

1. Navigate to the **Reconstruct** tab
2. Select the recording you want to process from the list
   - Recordings are detected from subfolders inside `recordings/` and from external sessions configured in **File -> Configure Paths...**
3. Choose a tracker from the dropdown menu
4. Click **Process** to begin landmark tracking and triangulation
   - Before triangulating, Caliscope interpolates up to three consecutive missing 2D samples per camera and keypoint
5. Results appear in the 3D viewer when processing completes
6. Open the results folder link to access trajectory files

## Output Files

After processing, Caliscope saves outputs under `outputs/recordings/<session>/<tracker>/` (for example `outputs/recordings/walking/ONNX_rtmpose_t_halpe26/`).

| File | Format | Description |
|------|--------|-------------|
| `xy_{tracker}.csv` | Long CSV | 2D tracked points per camera (sync_index, cam_id, frame_index, frame_time, object_id, keypoint_id, img_loc_x, img_loc_y, obj_loc_x, obj_loc_y, obj_loc_z). Written when `save_xy_points` is on in `project_settings.toml` (the default). |
| `xyz_{tracker}.csv` | Long CSV | Triangulated 3D points (sync_index, object_id, keypoint_id, x_coord, y_coord, z_coord, frame_time) |
| `xyz_{tracker}_labelled.csv` | Wide CSV | Named columns (e.g., nose_x, nose_y, nose_z, left_shoulder_x, ...). Assumes a single object and drops `object_id`. |
| `xyz_{tracker}.trc` | TRC | OpenSim-compatible format for biomechanical modeling. Assumes a single object and drops `object_id`. |
| `cam_{id}_{tracker}.mp4` | MP4 | Per-camera video with tracked points drawn on it. Written when `save_tracked_points_video` is on in `project_settings.toml` (the default). |
| `camera_array.toml` | TOML | Snapshot of the camera calibration used for this reconstruction |

### Coordinate Units

All 3D coordinates are in **meters**. The physical scale is determined by the calibration target dimensions you entered during extrinsic calibration. See [Calibration Targets](calibration_targets.md#physical-size-and-world-scale) for how the board measurement you entered becomes the unit of all 3D output.

## Per-Recording Camera Snapshot

Each reconstruction saves a copy of `camera_array.toml` alongside its output files, so recalibrating your camera system does not invalidate previous results. Each recording retains the exact calibration parameters used to produce it.

In longitudinal studies where camera positions may shift between sessions, this prevents the need to reprocess archived recordings.

## Recording Tips

Move slowly, light the scene evenly, and avoid harsh shadows.
Higher frame rates reduce motion blur but need more light.
