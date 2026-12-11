# Extrinsic Calibration Reference

This page covers the mechanics behind extrinsic calibration: intrinsic refinement, the depth-ratio check, skipping intrinsic calibration, and quality metrics.
For the step-by-step workflow, see [Extrinsic Calibration](extrinsic_calibration.md).

## Intrinsic Refinement

Bundle adjustment can refine each camera's focal length (one shared multiplier for `fx` and `fy`) and leading distortion (`k1`, `k2`) at the same time it solves where the cameras sit and point.
The principal point, tangential distortion (`p1`, `p2`), and `k3` stay fixed.
Refinement works when the calibration target moves toward and away from the cameras enough that its change in size helps pin down focal length.

The default depends on how you run calibration:

- **GUI (Extrinsics tab)**: Off by default when every camera already has intrinsics, so Caliscope trusts your prior intrinsic calibration unless you check **Refine intrinsics during calibration**.
  When any camera is missing intrinsics, the GUI checks the box and disables it because bundle adjustment has to estimate those missing intrinsics from scratch.
- **Python `calibrate_extrinsics()`**: `refine_intrinsics=True` by default, because this one-call pipeline handles both pre-calibrated and uncalibrated cameras and guards refinement with the [depth-ratio check](#depth-ratio-check).
- **Python `CaptureVolume.optimize()`**: `refine_intrinsics=False` by default, because it is the low-level optimizer without the depth-ratio guard, so it leaves your intrinsics alone unless you opt in.

Even when refinement is on, Caliscope holds intrinsics fixed for some cameras while still solving their position and orientation:

- **Fisheye cameras**: The equidistant model always stays locked.
- **Standard cameras with nonzero `k3`** (for example, fitted with `fix_k3=False` or imported from another tool): `k1`, `k2`, and `k3` were fitted together, so adjusting only `k1` and `k2` can throw off the fit.
  Recalibrate the camera in Intrinsics if you want it refined.
  Do not set `k3` to `0` by hand in `camera_array.toml`.
- **Standard cameras outside refinement bounds** (`|k1| > 1.0` or `|k2| > 2.0`).

When refinement runs, the Extrinsics quality summary lists any standard cameras kept fixed for nonzero `k3` or out-of-bounds distortion.
In the Cameras table, hover over `locked` in the Source column to see why a camera was not refined.

## Depth-Ratio Check

A target at 3 meters with a 50mm lens produces the same image as a target at 6 meters with a 100mm lens.
If the target stays at roughly the same distance throughout the capture, the solver cannot separate focal length from target distance.
Moving the target toward and away from the cameras breaks this ambiguity.

After the initial extrinsics-only pass, Caliscope computes a near-far depth ratio for every posed camera using finite positive `Z` values in camera coordinates.
Moving points set the baseline near-far range from their 5th and 95th percentiles, and static markers observed by that camera expand that range with their minimum and maximum depths (or define the full range in static-only scenes).
Only cameras whose intrinsics Caliscope can adjust count toward the depth check.
A locked camera (fisheye, nonzero `k3`, or distortion out of range) cannot block refinement for the others.
Every counted camera needs a ratio of at least 2.0, and a counted camera with too few points to compute a ratio blocks refinement for the whole rig.
If all cameras are locked, the depth check does not run and all intrinsics stay fixed.

This check controls the robust and final optimization passes in `calibrate_extrinsics()`, even when the checkbox is checked.
Because the check applies to the whole rig, when it skips requested refinement the Extrinsics quality summary displays a warning banner listing the counted cameras below the threshold (or with an undefined ratio), the Cameras table keeps provided intrinsics as `locked` and synthesized intrinsics as `estimated`, the log records the depth ratio of each counted camera, and `CalibrationRun.intrinsic_refinement_skipped` is `True`.
The GUI's later filter-and-reoptimize action passes the checkbox setting directly to `CaptureVolume.optimize()` without rerunning the depth-ratio check.

## Skipping Intrinsic Calibration

!!! warning "Experimental"
    This path is supported by the pipeline and passes synthetic tests, but has not been validated on real-world data to the same degree as the standard intrinsic-then-extrinsic workflow.
    The recommended path is to calibrate intrinsics first.

For each pinhole camera missing its camera matrix or distortion coefficients, Caliscope initializes intrinsics with a focal length of half the image width in pixels, a centered principal point, and zero distortion.
The principal point, tangential distortion, and k3 stay at their assumed values during refinement.

PnP initialization with guessed intrinsics requires known target geometry.
Caliscope attempts to refine those guesses only if the [depth-ratio check](#depth-ratio-check) passes.
A mixed rig can include fisheye cameras with prior [intrinsic calibration](intrinsic_calibration.md).
If the check skips refinement, the guesses can remain in the result.
The Extrinsics quality summary displays a warning banner when this happens, and scripting callers can inspect `CalibrationRun.intrinsic_refinement_skipped` or the calibration log.

For the file layout, see [Project Setup](project_setup.md#extrinsic-only-projects).

## Quality Metrics

After calibration, Caliscope compares reconstructed distances with nominal distances wherever the target geometry is known.
Setting the origin preserves these distances and their errors.

**Pooled RMSE (mm)** is the root-mean-square difference between reconstructed and nominal distances, pooled across all contributing corner pairs.

**Bias** is the mean signed difference between reconstructed and nominal distances within each target.
A positive bias means the reconstructed distances are longer on average, and a negative bias means they are shorter.
Use an independent measurement to check absolute scale, since calibration uses the same nominal geometry as the report.
