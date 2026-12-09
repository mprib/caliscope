# Extrinsic Calibration Reference

This page covers the mechanics behind extrinsic calibration: intrinsic refinement, the depth-ratio check, skipping intrinsic calibration, and quality metrics.
For the step-by-step workflow, see [Extrinsic Calibration](extrinsic_calibration.md).

## Intrinsic Refinement

The Extrinsics tab has a **Refine intrinsics during calibration** checkbox, off by default when all cameras have calibrated intrinsics.
When a camera matrix is missing, the GUI checks the box and disables the control.
In Python, `calibrate_extrinsics()` defaults to `refine_intrinsics=True` and `CaptureVolume.optimize()` defaults to `refine_intrinsics=False`.

When refinement runs, bundle adjustment fits a single multiplier for both `fx` and `fy` on each Brown-Conrady camera and re-estimates its leading distortion coefficients (k1, k2) jointly with the camera poses.
The principal point, tangential distortion (p1, p2), and k3 stay fixed.

Refinement works when the calibration target moves toward and away from the cameras enough that its change in size in the image improves the focal length estimate.
Uncheck the box to lock your provided intrinsics when you trust a careful prior calibration more than the extrinsic footage.

Fisheye cameras are excluded from refinement.
The equidistant distortion model stays locked during bundle adjustment regardless of the checkbox.

## Depth-Ratio Check

A target at 3 meters with a 50mm lens produces the same image as a target at 6 meters with a 100mm lens.
If the target stays at roughly the same distance throughout the capture, the solver cannot separate focal length from target distance.
Moving the target toward and away from the cameras breaks this ambiguity.

After an initial extrinsics-only optimization, Caliscope checks the near-far depth ratio for every posed camera, including fisheye cameras.
For each camera, Caliscope transforms reconstructed world points into camera coordinates and keeps finite positive `Z` values.
Moving points set the baseline near-far range from their 5th and 95th percentiles, and static markers observed by that camera expand that range with their minimum and maximum depths (or define the full range in static-only scenes).
Refinement requires at least one ratio, and every ratio must be at least 2.0.
A posed camera with fewer than two finite positive depths yields an undefined ratio and prevents refinement for the rig.

This check controls the robust and final optimization passes in `calibrate_extrinsics()`, even when the checkbox is checked.
Because the check applies to the whole rig, when it skips requested refinement the Extrinsics quality summary displays a warning banner listing the cameras below the threshold (or with an undefined ratio), the Cameras table keeps provided intrinsics as `locked` and synthesized intrinsics as `estimated`, the log records the per-camera ratios, and `CalibrationRun.intrinsic_refinement_skipped` is `True`.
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
