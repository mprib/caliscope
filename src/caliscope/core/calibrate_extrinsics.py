"""Use-case function for extrinsic calibration.

Pipeline: synthesize blind intrinsics → bootstrap → static-marker guard →
optimize → filter → optimize. Returns a CalibrationRun with recovered
intrinsic estimates and dropped markers.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from caliscope.cameras.camera_array import CameraArray
from caliscope.core.bundle_parameterization import (
    IntrinsicEstimate,
    camera_can_refine_intrinsics,
    validate_standard_distortions,
)
from caliscope.core.capture_volume import CaptureVolume
from caliscope.core.constraints import ConstraintSet, DistanceConstraint, RigidityReport
from caliscope.core.point_data import ImagePoints, _linked_rows_only
from caliscope.exceptions import CalibrationError
from caliscope.core.scale_accuracy import compute_depth_ratios
from caliscope.task_manager.cancellation import CancellationToken

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

# Below this per-camera near/far depth ratio, focal length is not jointly
# observable with extrinsics, so refining it drifts f and couples scale error
# into camera translation. Same bound the synthetic premise check uses
# (_check_intrinsic_perturbation_premises, scene_factories.py) and the E4
# negative control; measured separation is ring 1.29 vs wand 2.25.
MIN_DEPTH_RATIO_FOR_INTRINSIC_REFINEMENT = 2.0


@dataclass(frozen=True)
class CalibrationRun:
    capture_volume: CaptureVolume
    intrinsic_estimates: tuple[IntrinsicEstimate, ...]
    synthesized_cam_ids: frozenset[int]
    dropped_static_markers: tuple[int, ...]
    intrinsic_refinement_skipped: bool
    depth_ratios: tuple[tuple[int, float], ...] = ()
    refined_cam_ids: frozenset[int] = frozenset()
    refine_requested: bool = False


def calibrate_extrinsics(
    image_points: ImagePoints,
    camera_array: CameraArray,
    constraints: ConstraintSet | None,
    *,
    refine_intrinsics: bool = True,
    filter_percentile: float = 2.5,
    cancellation_token: CancellationToken | None = None,
    progress: Callable[[int, str], None] | None = None,
) -> CalibrationRun:
    """Run the full extrinsic calibration pipeline.

    Synthesizes blind intrinsics for uncalibrated cameras, bootstraps poses,
    applies static-marker guard, runs two optimization passes with outlier
    filtering between them.

    Unlinked rows (negative object_id) are dropped with a CalibrationWarning;
    entirely unlinked points raise CalibrationError.
    """

    def _progress(pct: int, msg: str) -> None:
        if progress is not None:
            progress(pct, msg)

    def _check_cancelled() -> None:
        if cancellation_token is not None and cancellation_token.is_cancelled:
            raise InterruptedError("Calibration cancelled")

    # Every later stage, and the saved capture_volume/image_points.csv, sees linked rows only.
    image_points = _linked_rows_only(image_points, "calibrate_extrinsics")

    # 1. Prepare cameras
    _progress(5, "Preparing cameras")
    cameras = deepcopy(camera_array)
    synthesized: set[int] = set()
    for cam in cameras.cameras.values():
        if cam.ignore:
            continue
        if cam.matrix is None or cam.distortions is None:
            synthesized.add(cam.cam_id)
            cam.synthesize_default_intrinsics()
        elif not cam.fisheye:
            cam.distortions = validate_standard_distortions(cam.cam_id, cam.distortions)

    # Intrinsic-quality gate for the epipolar path. With no object geometry the
    # bootstrap falls back to essential-matrix decomposition, which -- unlike PnP
    # -- has no obj_loc anchor to absorb focal error. Blind intrinsics (f=width/2)
    # produce geometrically wrong poses, so refuse to proceed on synthesized cams.
    obj_absent = image_points.df[["obj_loc_x", "obj_loc_y", "obj_loc_z"]].isna().all().all()
    if obj_absent and synthesized:
        raise CalibrationError(
            f"Epipolar bootstrap requires calibrated intrinsics, but cameras {sorted(synthesized)} "
            f"have none and fell back to blind defaults (f=width/2). The essential-matrix "
            f"decomposition has no object-geometry anchor to absorb focal-length error, so blind "
            f"intrinsics yield geometrically wrong poses (not merely mis-scaled ones). Supply real "
            f"intrinsics first -- run charuco intrinsic calibration for "
            f"these cameras -- then re-run extrinsic calibration."
        )

    # 2. Capture initial intrinsic anchors
    anchors: dict[int, tuple[float, float, float]] = {}
    for cam in cameras.cameras.values():
        if cam.ignore or cam.matrix is None or cam.distortions is None:
            continue
        anchors[cam.cam_id] = (
            float(cam.matrix[0, 0]),
            float(cam.distortions[0]),
            float(cam.distortions[1]),
        )

    # Two-sided charuco identity guard: the id scheme was frozen into the
    # extraction CSV, but constraints compile fresh from config — a thickness
    # change between the two silently drops every cross-face row (the join
    # just loses them) while the observations fuse or float as if the old
    # value still held. Calibration would report success and be wrong.
    if constraints is not None and constraints.back_face_thickness_m is not None:
        _validate_two_sided_extraction(image_points, constraints.back_face_thickness_m)

    # Apply zero-thickness MirrorPair remaps before any bootstrap or PnP call, so
    # every downstream stage (bootstrap, static guard re-bootstrap, optimize,
    # filter, persisted capture_volume/image_points.csv) sees remapped data. A
    # no-op when constraints carry no point_remaps (charuco, plain-aruco).
    if constraints is not None:
        image_points = constraints.remap_image_points(image_points)

    _check_cancelled()

    # 3. Bootstrap
    _progress(15, "Bootstrapping poses")
    capture_volume = CaptureVolume.bootstrap(image_points, cameras, constraints=constraints)

    # Cross-face linkage diagnostic for a thick two-sided board: ties and
    # braces fire only at sync indices where BOTH faces were triangulated
    # (>= 2 cameras on each, simultaneously). A session that shows one face
    # at a time produces zero inter-group linkage — the opposing camera
    # groups would calibrate on gauge freedom, so refuse to continue.
    if constraints is not None and (constraints.back_face_thickness_m or 0) > 0:
        firing = _count_firing_cross_face_rows(capture_volume.world_points.df, constraints.distances)
        total = sum(1 for d in constraints.distances if d.object_id_a != d.object_id_b)
        logger.info(f"Cross-face constraints firing: {firing}/{total} rows across all sync indices")
        if firing == 0:
            raise CalibrationError(
                "No cross-face constraint fires: no sync index has both the front and the "
                "mirrored face triangulated (each face needs >= 2 cameras simultaneously). "
                "The front-viewing and back-viewing camera groups have no rigid link, so "
                "calibration would be arbitrary. Capture footage where the board is seen "
                "from both sides at the same instants."
            )

    _check_cancelled()

    # 4. Static-marker guard
    dropped_markers: list[int] = []
    if constraints is not None and constraints.static_object_ids:
        report = capture_volume.rigidity_report()
        # Gate on intra-marker rigidity only. per_object_rmse_mm attributes
        # cross-object violations (e.g. a static-static center link's) to both
        # endpoints, which would conflate tape-measure disagreement with "did
        # this marker move". Filter to intra-marker violations before aggregating.
        intra_violations = tuple(v for v in report.violations if v.object_id_a == v.object_id_b)
        obj_rmse = RigidityReport(violations=intra_violations).per_object_rmse_mm

        for obj_id in sorted(constraints.static_object_ids):
            rmse = obj_rmse.get(obj_id, 0.0)
            max_intra_mm = _max_intra_distance_mm(constraints, obj_id)
            if max_intra_mm > 0 and rmse > 0.25 * max_intra_mm:
                logger.warning(
                    f"Dropping static marker {obj_id}: rigidity RMSE {rmse:.1f}mm "
                    f"> 25% of max intra-distance {max_intra_mm:.1f}mm"
                )
                dropped_markers.append(obj_id)

        if dropped_markers:
            dropped_set = set(dropped_markers)
            filtered_img_df = image_points.df[~image_points.df["object_id"].isin(dropped_set)]
            image_points = ImagePoints(filtered_img_df.reset_index(drop=True))

            filtered_distances = tuple(
                d
                for d in constraints.distances
                if d.object_id_a not in dropped_set and d.object_id_b not in dropped_set
            )
            filtered_centroids = tuple(
                c
                for c in constraints.centroid_distances
                if c.object_id_a not in dropped_set and c.object_id_b not in dropped_set
            )
            filtered_statics = constraints.static_object_ids - frozenset(dropped_set)
            constraints = ConstraintSet(
                distances=filtered_distances,
                static_object_ids=filtered_statics,
                centroid_distances=filtered_centroids,
                point_remaps=constraints.point_remaps,
            )

            _progress(20, "Re-bootstrapping after dropping markers")
            cameras = deepcopy(camera_array)
            for cam in cameras.cameras.values():
                if cam.ignore:
                    continue
                if cam.cam_id in synthesized:
                    cam.synthesize_default_intrinsics()
                elif not cam.fisheye and cam.distortions is not None:
                    cam.distortions = validate_standard_distortions(cam.cam_id, cam.distortions)
            capture_volume = CaptureVolume.bootstrap(image_points, cameras, constraints=constraints)

    _check_cancelled()

    # 5. Linear optimize (fast convergence to the basin). Always extrinsics-only:
    # this pass exists to reach the basin, and refining here is either harmful
    # (weak geometry) or unnecessary (strong geometry — later passes handle it).
    _progress(40, "Optimizing")
    capture_volume = capture_volume.optimize(refine_intrinsics=False)

    _check_cancelled()

    # Depth-ratio check: refine intrinsics only where focal is jointly observable
    # across all eligible posed cameras. Locked cameras (fisheye, nonzero k3, or
    # out-of-bounds k1/k2) have no free focal length, so their depth ratio does
    # not affect observability and must not veto eligible cameras.
    depth_ratios = compute_depth_ratios(capture_volume)
    eligible_cam_ids = {
        cam_id for cam_id, cam in capture_volume.camera_array.posed_cameras.items() if camera_can_refine_intrinsics(cam)
    }
    eligible_depth_ratios = {cam_id: depth_ratios[cam_id] for cam_id in eligible_cam_ids if cam_id in depth_ratios}
    if not eligible_cam_ids:
        effective_refine = refine_intrinsics
        intrinsic_refinement_skipped = False
    else:
        effective_refine = (
            refine_intrinsics
            and len(eligible_depth_ratios) == len(eligible_cam_ids)
            and all(r >= MIN_DEPTH_RATIO_FOR_INTRINSIC_REFINEMENT for r in eligible_depth_ratios.values())
        )
        intrinsic_refinement_skipped = refine_intrinsics and not effective_refine
        if intrinsic_refinement_skipped:
            logger.warning(
                f"Intrinsic refinement requested but skipped by depth-ratio check (need every eligible camera >= "
                f"{MIN_DEPTH_RATIO_FOR_INTRINSIC_REFINEMENT}). Per-camera depth ratios: {eligible_depth_ratios}"
            )

    # 6. Robust refinement (warm-started, protects poses from outliers)
    _progress(55, "Robust refinement")
    f_scale = capture_volume.pixel_f_scale(px=1.0)
    capture_volume = capture_volume.optimize(
        refine_intrinsics=effective_refine,
        loss="soft_l1",
        f_scale=f_scale,
        max_nfev=2000,
        ftol=1e-4,
        strict=False,
    )

    _check_cancelled()

    # 7. Filter outliers
    _progress(75, "Filtering outliers")
    capture_volume = capture_volume.filter_by_percentile_error(filter_percentile)

    _check_cancelled()

    # 8. Final optimize (clean data, linear is sufficient)
    _progress(90, "Re-optimizing")
    capture_volume = capture_volume.optimize(refine_intrinsics=effective_refine)

    final_status = capture_volume.optimization_status
    if effective_refine and final_status is not None:
        if final_status.k3_locked_cam_ids:
            cams_str = ", ".join(str(c) for c in sorted(final_status.k3_locked_cam_ids))
            logger.warning(
                f"Intrinsic refinement locked for camera(s) {cams_str} (nonzero k3). "
                "Recalibrate intrinsics with fix_k3=True to enable BA refinement."
            )
        if final_status.bounds_locked_cam_ids:
            cams_str = ", ".join(str(c) for c in sorted(final_status.bounds_locked_cam_ids))
            logger.warning(f"Intrinsic refinement locked for camera(s) {cams_str} (initial k1/k2 outside BA bounds).")

    # 9. Assemble result. Not "Done": the GUI still builds the quality panel
    # and 3D visualization after this returns.
    _progress(100, "Optimization complete")
    return _build_run(
        capture_volume=capture_volume,
        anchors=anchors,
        synthesized_cam_ids=frozenset(synthesized),
        dropped_static_markers=tuple(dropped_markers),
        intrinsic_refinement_skipped=intrinsic_refinement_skipped,
        depth_ratios=tuple(sorted(depth_ratios.items())),
        refined_cam_ids=final_status.refined_cam_ids if final_status is not None else frozenset(),
        refine_requested=refine_intrinsics,
    )


def refresh_run(
    previous: CalibrationRun,
    capture_volume: CaptureVolume,
    *,
    intrinsic_refinement_skipped: bool | None = None,
) -> CalibrationRun:
    """Rebuild the run around a re-optimized capture volume.

    Preserved: initial anchors, synthesized_cam_ids, dropped markers, gate-time
    depth ratios (and intrinsic_refinement_skipped unless overridden).
    Accumulated: refined_cam_ids (monotonic union across passes so cameras
    refined earlier in the run retain their refined status and deltas).
    Recomputed: intrinsic estimates, refine_requested (from new status when present).
    """
    anchors: dict[int, tuple[float, float, float]] = {}
    for est in previous.intrinsic_estimates:
        anchors[est.cam_id] = (est.f_initial, est.k1_initial, est.k2_initial)

    new_status = capture_volume.optimization_status
    new_refined = new_status.refined_cam_ids if new_status is not None else frozenset()
    refined_cam_ids = previous.refined_cam_ids | new_refined
    refine_requested = new_status.refine_requested if new_status is not None else previous.refine_requested

    return _build_run(
        capture_volume=capture_volume,
        anchors=anchors,
        synthesized_cam_ids=previous.synthesized_cam_ids,
        dropped_static_markers=previous.dropped_static_markers,
        intrinsic_refinement_skipped=(
            previous.intrinsic_refinement_skipped
            if intrinsic_refinement_skipped is None
            else intrinsic_refinement_skipped
        ),
        depth_ratios=previous.depth_ratios,
        refined_cam_ids=refined_cam_ids,
        refine_requested=refine_requested,
    )


def _build_run(
    capture_volume: CaptureVolume,
    anchors: dict[int, tuple[float, float, float]],
    synthesized_cam_ids: frozenset[int],
    dropped_static_markers: tuple[int, ...],
    intrinsic_refinement_skipped: bool,
    depth_ratios: tuple[tuple[int, float], ...] = (),
    refined_cam_ids: frozenset[int] = frozenset(),
    refine_requested: bool = False,
) -> CalibrationRun:
    estimates: list[IntrinsicEstimate] = []
    for cam_id, cam in capture_volume.camera_array.posed_cameras.items():
        if cam_id not in anchors or cam.matrix is None or cam.distortions is None:
            continue
        f_init, k1_init, k2_init = anchors[cam_id]
        estimates.append(
            IntrinsicEstimate(
                cam_id=cam_id,
                f_recovered=float(cam.matrix[0, 0]),
                k1_recovered=float(cam.distortions[0]),
                k2_recovered=float(cam.distortions[1]),
                f_initial=f_init,
                k1_initial=k1_init,
                k2_initial=k2_init,
            )
        )

    return CalibrationRun(
        capture_volume=capture_volume,
        intrinsic_estimates=tuple(estimates),
        synthesized_cam_ids=synthesized_cam_ids,
        dropped_static_markers=dropped_static_markers,
        intrinsic_refinement_skipped=intrinsic_refinement_skipped,
        depth_ratios=depth_ratios,
        refined_cam_ids=refined_cam_ids,
        refine_requested=refine_requested,
    )


def _max_intra_distance_mm(constraints: ConstraintSet, object_id: int) -> float:
    """Maximum distance between any two keypoints on a single marker, in mm."""
    max_d = 0.0
    for dc in constraints.distances:
        if dc.object_id_a == object_id and dc.object_id_b == object_id:
            max_d = max(max_d, dc.distance)
    return max_d * 1000.0


def _validate_two_sided_extraction(image_points: ImagePoints, thickness_m: float) -> None:
    """Assert the extraction's identity scheme matches the configured thickness.

    A charuco extraction emits object_id 1 (back face, obj_loc z=+thickness)
    iff thickness > 0 at extraction time. Constraints compile fresh from
    config at calibration time, so any drift between the two shows up here as
    an object-universe or z-value mismatch. Raises CalibrationError with the
    remedy; silent proceed is ruled out (a mismatch mis-calibrates while
    reporting success).
    """
    observed = {int(o) for o in image_points.df["object_id"].unique()}
    expected = {0, 1} if thickness_m > 0 else {0}
    if observed != expected:
        if thickness_m > 0 and 1 not in observed:
            detail = (
                "board thickness is set but the extraction has no back-face observations "
                "(object_id 1). Either the extraction predates the thickness setting "
                "(re-extract), or no camera ever saw the mirrored face (a two-sided "
                "calibration needs both faces in view; if only one face was filmed, "
                "set thickness to 0)."
            )
        elif thickness_m == 0 and 1 in observed:
            detail = (
                "the extraction contains back-face observations (object_id 1) but board "
                "thickness is 0. Re-extract, or restore the thickness the extraction "
                "was made with."
            )
        else:
            detail = "re-extract with the current board configuration."
        raise CalibrationError(
            f"Extraction/config identity mismatch: observed object_ids {sorted(observed)}, "
            f"configured thickness implies {sorted(expected)} — {detail}"
        )

    if thickness_m > 0:
        back_z = image_points.df.loc[image_points.df["object_id"] == 1, "obj_loc_z"]
        extracted_t = float(back_z.iloc[0])
        if abs(extracted_t - thickness_m) > 1e-9:
            raise CalibrationError(
                f"Board thickness changed since extraction: extraction carries back-face "
                f"obj_loc z={extracted_t * 100:.2f}cm but configured thickness is "
                f"{thickness_m * 100:.2f}cm. Re-extract, or restore the original thickness."
            )


def _count_firing_cross_face_rows(world_df: pd.DataFrame, distances: tuple[DistanceConstraint, ...]) -> int:
    """Count cross-object constraint rows with at least one firing sync index.

    A row fires at sync_index s when both endpoints have a triangulated world
    point at s. CaptureVolume._build_constraint_arrays uses the same join.
    """
    lookup: dict[tuple[int, int], set[int]] = {}
    for si, oid, kid in zip(world_df["sync_index"], world_df["object_id"], world_df["keypoint_id"]):
        lookup.setdefault((int(oid), int(kid)), set()).add(int(si))

    firing = 0
    for d in distances:
        if d.object_id_a == d.object_id_b:
            continue
        syncs_a = lookup.get((d.object_id_a, d.keypoint_id_a), set())
        syncs_b = lookup.get((d.object_id_b, d.keypoint_id_b), set())
        if syncs_a & syncs_b:
            firing += 1
    return firing
