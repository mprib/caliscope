from __future__ import annotations
from scipy.optimize import least_squares
from copy import deepcopy
from numpy.typing import NDArray

import numpy as np
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Literal
import logging
import warnings

from caliscope.cameras.camera_array import CameraArray
from caliscope.core.constraints import ConstraintSet, ConstraintViolation, RigidityReport
from caliscope.core.point_data import STATIC_SYNC_INDEX, ImagePoints, WorldPoints, _linked_rows_only
from caliscope.core.reprojection import (
    ErrorsXY,
    reprojection_errors,
    joint_residuals,
    joint_jacobian,
    ImageCoords,
    WorldCoords,
    CameraIndices,
)
from caliscope.core.reprojection_report import ReprojectionReport
from caliscope.core.alignment import (
    estimate_similarity_transform,
    apply_similarity_transform,
    SimilarityTransform,
)
from caliscope.core.scale_accuracy import (
    _batch_frame_scale_errors,
    FrameScaleError,
    VolumetricScaleReport,
)
from caliscope.core.coordinate_frame import world_basis_from_up_and_forward
from caliscope.core.scale_cues import CameraDistance, DepthObservation, SegmentLength, Stature

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OptimizationStatus:
    """Result metadata from bundle adjustment optimization.

    Populated by optimize(), cleared by filter methods.
    """

    converged: bool
    termination_reason: str  # "converged_gtol", "max_evaluations", etc.
    iterations: int  # nfev from scipy
    final_cost: float
    bound_warnings: tuple = ()
    refine_requested: bool = False
    refined_cam_ids: frozenset[int] = frozenset()
    k3_locked_cam_ids: frozenset[int] = frozenset()
    bounds_locked_cam_ids: frozenset[int] = frozenset()


# Mapping from scipy least_squares status codes to human-readable reasons
_SCIPY_STATUS_REASONS: dict[int, str] = {
    -1: "improper_input",
    0: "max_evaluations",
    1: "converged_gtol",
    2: "converged_ftol",
    3: "converged_xtol",
    4: "converged_small_step",
}


# Cached reports on CaptureVolume that are invariant under world-frame transforms
_SIMILARITY_INVARIANT_REPORTS = ("reprojection_report",)
_RIGID_INVARIANT_REPORTS = ("volumetric_scale_report",)
# Bounds temporary (B, n_pairs, 3) float64 buffers to ~1.5 MB per chunk in volumetric_scale_report
_MAX_BATCH_PAIRS = 65_536


@dataclass(frozen=True)
class CaptureVolume:
    camera_array: CameraArray
    image_points: ImagePoints
    world_points: WorldPoints
    constraints: ConstraintSet | None = None
    # Computed field: maps each image observation to its world point index (-1 if unmatched)
    img_to_obj_map: np.ndarray = field(init=False)
    # Optimization metadata: None if capture volume hasn't been optimized or was filtered post-optimization
    _optimization_status: OptimizationStatus | None = field(default=None, compare=False)

    @property
    def optimization_status(self) -> OptimizationStatus | None:
        """Optimization result metadata, or None if not from optimize() call."""
        return self._optimization_status

    def __post_init__(self) -> None:
        """Compute mapping and validate geometry."""
        img_to_obj_map = self._compute_img_to_obj_map()
        img_to_obj_map.setflags(write=False)
        object.__setattr__(self, "img_to_obj_map", img_to_obj_map)
        self._validate_geometry()

    def _validate_geometry(self) -> None:
        """Ensure data counts make geometric sense."""
        n_img = self.image_points.n_rows
        n_world = self.world_points.n_rows
        n_cams = len(self.camera_array.posed_cameras)

        if n_img == 0:
            raise ValueError("No image observations provided")
        if n_world == 0:
            raise ValueError("No world points provided")
        if n_cams == 0:
            raise ValueError("No posed cameras in array")

        # Check that we have at least some matched observations
        n_matched = np.sum(self.img_to_obj_map >= 0)
        if n_matched == 0:
            raise ValueError("No image observations have corresponding world points")

        if n_matched < n_world * 2:
            logger.warning(
                f"Suspicious geometry: {n_matched} matched observations for {n_world} world points. "
                f"Expected at least {n_world * 2} for multi-view geometry."
            )
        # Validate indices are in bounds
        valid_indices = self.img_to_obj_map[self.img_to_obj_map >= 0]
        if valid_indices.size > 0 and valid_indices.max() >= n_world:
            raise ValueError(f"obj_indices contains out-of-bounds index: {valid_indices.max()} >= {n_world}")

    def _compute_img_to_obj_map(self) -> np.ndarray:
        """Map each image observation to its world point index. Returns -1 for unmatched."""
        world_df = self.world_points.df
        img_df = self.image_points.df
        static_ids = self.constraints.static_object_ids if self.constraints else frozenset()

        img_sync = img_df["sync_index"].to_numpy(dtype=np.int64)
        if static_ids:
            is_static = img_df["object_id"].isin(list(static_ids)).to_numpy()
            img_sync = np.where(is_static, STATIC_SYNC_INDEX, img_sync)

        left = pd.DataFrame(
            {
                "sync_index": img_sync,
                "object_id": img_df["object_id"].to_numpy(dtype=np.int64),
                "keypoint_id": img_df["keypoint_id"].to_numpy(dtype=np.int64),
            }
        )
        world_keys = pd.DataFrame(
            {
                "sync_index": world_df["sync_index"].to_numpy(dtype=np.int64),
                "object_id": world_df["object_id"].to_numpy(dtype=np.int64),
                "keypoint_id": world_df["keypoint_id"].to_numpy(dtype=np.int64),
                "world_idx": np.arange(len(world_df), dtype=np.int32),
            }
        )
        merged = left.merge(world_keys, on=["sync_index", "object_id", "keypoint_id"], how="left", sort=False)
        img_to_obj_map = merged["world_idx"].fillna(-1).to_numpy(dtype=np.int32)

        n_unmatched = int(np.sum(img_to_obj_map == -1))
        if n_unmatched > 0:
            logger.info(f"{n_unmatched} of {len(img_to_obj_map)} image observations have no world point")

        return img_to_obj_map

    def pixel_f_scale(self, px: float = 1.0) -> float:
        """Convert a pixel inlier threshold to the normalized residual space.

        Residuals are divided by fx_initial per camera. f_scale = px / f_median
        maps a 1-pixel threshold to the same units.
        """
        focal_lengths = [cam.matrix[0, 0] for cam in self.camera_array.posed_cameras.values() if cam.matrix is not None]
        return px / float(np.median(focal_lengths))

    @cached_property
    def reprojection_report(self) -> ReprojectionReport:
        """
        Generate comprehensive reprojection error report in pixel units.
        Cached automatically since capture volume data is immutable.
        """
        # 1. Filter to matched observations from posed cameras only
        matched_mask = self.img_to_obj_map >= 0
        posed_cam_ids = set(self.camera_array.posed_cam_id_to_index.keys())
        posed_mask: np.ndarray = self.image_points.df["cam_id"].isin(posed_cam_ids).to_numpy()
        combined_mask = matched_mask & posed_mask

        n_total = len(self.img_to_obj_map)
        n_matched = combined_mask.sum()
        n_unmatched = n_total - n_matched

        if n_matched == 0:
            raise ValueError("No matched observations for reprojection error calculation")

        matched_img_df = self.image_points.df[combined_mask]
        matched_obj_indices = self.img_to_obj_map[combined_mask]

        # 2. Prepare arrays for core function
        camera_indices: CameraIndices = np.array(
            [self.camera_array.posed_cam_id_to_index[cam_id] for cam_id in matched_img_df["cam_id"]], dtype=np.int16
        )
        image_coords: ImageCoords = matched_img_df[["img_loc_x", "img_loc_y"]].values
        world_coords: WorldCoords = self.world_points.points[matched_obj_indices]

        # 3. Compute reprojection errors
        errors_xy: ErrorsXY = reprojection_errors(self.camera_array, camera_indices, image_coords, world_coords)

        # 4. Build raw_errors DataFrame
        euclidean_error = np.sqrt(np.sum(errors_xy**2, axis=1))
        raw_errors = pd.DataFrame(
            {
                "sync_index": matched_img_df["sync_index"].values,
                "cam_id": matched_img_df["cam_id"].values,
                "object_id": matched_img_df["object_id"].values,
                "keypoint_id": matched_img_df["keypoint_id"].values,
                "error_x": errors_xy[:, 0],
                "error_y": errors_xy[:, 1],
                "euclidean_error": euclidean_error,
            }
        )

        # 5. Aggregate metrics
        overall_rmse = float(np.sqrt(np.mean(euclidean_error**2)))

        by_camera = {}
        for cam_id in self.camera_array.posed_cameras.keys():
            cam_errors = euclidean_error[matched_img_df["cam_id"] == cam_id]
            by_camera[cam_id] = float(np.sqrt(np.mean(cam_errors**2))) if len(cam_errors) > 0 else 0.0

        by_point = {}
        # Build composite key for per-point RMSE
        point_keys = list(zip(matched_img_df["object_id"], matched_img_df["keypoint_id"]))
        unique_keys = set(point_keys)
        for obj_id, kp_id in unique_keys:
            mask = (matched_img_df["object_id"].values == obj_id) & (matched_img_df["keypoint_id"].values == kp_id)
            point_errors = euclidean_error[mask]
            by_point[(obj_id, kp_id)] = float(np.sqrt(np.mean(point_errors**2)))

        # 6. Count unmatched by camera (only count for posed cameras)
        unmatched_by_camera = {}
        for cam_id in self.camera_array.cameras.keys():
            cam_total = (self.image_points.df["cam_id"] == cam_id).sum()
            cam_matched = ((self.image_points.df["cam_id"] == cam_id) & combined_mask).sum()
            unmatched_by_camera[cam_id] = int(cam_total - cam_matched)

        # 7. Create and cache report
        report = ReprojectionReport(
            overall_rmse=overall_rmse,
            by_camera=by_camera,
            by_point=by_point,
            n_unmatched_observations=int(n_unmatched),
            unmatched_rate=n_unmatched / n_total if n_total > 0 else 0.0,
            unmatched_by_camera=unmatched_by_camera,
            raw_errors=raw_errors,
            n_observations_matched=int(n_matched),
            n_observations_total=int(n_total),
            n_cameras=len(self.camera_array.posed_cameras),
            n_points=len(self.world_points.points),
        )

        return report

    def save(self, directory: Path | str) -> None:
        """Save capture volume to a directory.

        Writes camera_array.toml, image_points.csv, world_points.csv.
        Note: optimization_status is not persisted.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        self.camera_array.to_toml(directory / "camera_array.toml")
        self.image_points.to_csv(directory / "image_points.csv")
        self.world_points.to_csv(directory / "world_points.csv")
        if self.constraints is not None:
            self.constraints.to_toml(directory / "constraints.toml")

    @classmethod
    def load(cls, directory: Path | str) -> CaptureVolume:
        """Load capture volume from a directory.

        Expects: camera_array.toml, image_points.csv, world_points.csv.
        Optionally loads constraints.toml if present.
        """
        directory = Path(directory)
        camera_array = CameraArray.from_toml(directory / "camera_array.toml")
        image_points = ImagePoints.from_csv(directory / "image_points.csv")
        world_points = WorldPoints.from_csv(directory / "world_points.csv")
        constraints_path = directory / "constraints.toml"
        constraints = ConstraintSet.from_toml(constraints_path) if constraints_path.exists() else None
        return cls(
            camera_array=camera_array, image_points=image_points, world_points=world_points, constraints=constraints
        )

    @classmethod
    def from_points_and_extrinsics(
        cls,
        image_points: ImagePoints,
        camera_array: CameraArray,
        constraints: ConstraintSet | None = None,
    ) -> CaptureVolume:
        """Triangulate with the given extrinsics and build a capture volume.

        Applies the mixed-ID rule, so the stored image points are linked only.
        Objects in the constraints' static set triangulate to one point per
        keypoint. Does not optimize.

        Raises:
            CalibrationError: If points are entirely unlinked, or no camera in
                the points has extrinsics.
        """
        from caliscope.exceptions import CalibrationError

        image_points = _linked_rows_only(image_points, "CaptureVolume.from_points_and_extrinsics")

        point_cam_ids = set(image_points.df["cam_id"].unique())
        if not point_cam_ids & set(camera_array.posed_cameras.keys()):
            raise CalibrationError(
                f"No camera in the image points has extrinsics (cameras in the points: {sorted(point_cam_ids)})."
            )

        static_ids = constraints.static_object_ids if constraints else frozenset()
        world_points = image_points.triangulate(camera_array, static_object_ids=static_ids)

        return cls(
            camera_array=camera_array, image_points=image_points, world_points=world_points, constraints=constraints
        )

    @classmethod
    def bootstrap(
        cls,
        image_points: ImagePoints,
        camera_array: CameraArray,
        constraints: ConstraintSet | None = None,
    ) -> CaptureVolume:
        """bootstrap_extrinsics, then from_points_and_extrinsics.

        Does NOT auto-optimize. Call .optimize() on the result.
        The input CameraArray is not modified.

        Rejects entirely unlinked points (every object_id negative) with a
        CalibrationError that names the ways to link tracks. Mixed points lose their
        unlinked rows with a CalibrationWarning.

        Raises:
            CalibrationError: If points are entirely unlinked, cameras lack
                intrinsics, cam_ids mismatch, or insufficient stereo pairs exist.
        """
        from caliscope.core.bootstrap_pose.bootstrap_extrinsics import bootstrap_extrinsics

        image_points = _linked_rows_only(image_points, "CaptureVolume.bootstrap")
        cameras = bootstrap_extrinsics(image_points, camera_array)
        return cls.from_points_and_extrinsics(image_points, cameras, constraints)

    def optimize(
        self,
        ftol: float = 1e-8,
        max_nfev: int | None = None,
        verbose: int = 0,
        strict: bool = True,
        use_constraints: bool = True,
        pixel_sigma: float = 1.0,
        *,
        refine_intrinsics: bool = False,
        loss: str = "linear",
        f_scale: float = 1.0,
    ) -> CaptureVolume:
        """Bundle adjustment via pixel-space residuals.

        Extrinsics-only by default. Pass refine_intrinsics=True for joint
        intrinsic recovery (the production calibration workflow does).

        Free intrinsics converge slowly when depth variation is poor or
        constraints are absent — f and scale are coupled without a metric
        anchor. The depth-ratio metric characterizes this risk.
        """
        from caliscope.core.bundle_parameterization import BundleParameterization

        matched_mask = self.img_to_obj_map >= 0
        posed_cam_ids = set(self.camera_array.posed_cam_id_to_index.keys())
        posed_mask: np.ndarray = self.image_points.df["cam_id"].isin(posed_cam_ids).to_numpy()
        combined_mask = matched_mask & posed_mask

        matched_img_df = self.image_points.df[combined_mask]

        camera_indices: CameraIndices = np.array(
            [self.camera_array.posed_cam_id_to_index[cam_id] for cam_id in matched_img_df["cam_id"]], dtype=np.int16
        )

        image_coords: ImageCoords = matched_img_df[["img_loc_x", "img_loc_y"]].values
        image_to_world_indices = self.img_to_obj_map[combined_mask]

        new_camera_array = deepcopy(self.camera_array)

        parameterization = BundleParameterization.from_camera_array(
            new_camera_array, n_points=len(self.world_points.points), refine_intrinsics=refine_intrinsics
        )
        x0 = parameterization.pack(new_camera_array, self.world_points.points)

        # Build constraint arrays if available
        constraint_groups_a = None
        constraint_groups_b = None
        constraint_distances = None
        constraint_weights = None

        if use_constraints and self.constraints is not None:
            arrays = self._build_constraint_arrays()
            if arrays is not None:
                constraint_groups_a, constraint_groups_b, constraint_distances, constraint_sigmas = arrays
                focal_lengths = [
                    cam.matrix[0, 0] for cam in self.camera_array.posed_cameras.values() if cam.matrix is not None
                ]
                f_median = float(np.median(focal_lengths))
                constraint_weights = (pixel_sigma / f_median) / constraint_sigmas
                n_c = len(constraint_groups_a)
                logger.info(f"Adding {n_c} constraint rows (f_median={f_median:.0f}, pixel_sigma={pixel_sigma})")

        n_obs = len(image_coords)
        logger.info(f"Beginning bundle adjustment on {n_obs} observations")
        result = least_squares(
            joint_residuals,
            x0,
            args=(
                parameterization,
                camera_indices,
                image_coords,
                image_to_world_indices,
                constraint_groups_a,
                constraint_groups_b,
                constraint_distances,
                constraint_weights,
            ),
            # scipy's stubs type jac as the str literals only; a callable returning
            # a sparse matrix is documented and supported.
            jac=joint_jacobian,  # type: ignore[arg-type]
            verbose=verbose,
            x_scale="jac",
            loss=loss,
            f_scale=f_scale,
            ftol=ftol,
            max_nfev=max_nfev,
            method="trf",
            bounds=parameterization.bounds(),
        )

        termination_reason = _SCIPY_STATUS_REASONS.get(result.status, f"unknown_{result.status}")
        converged = result.status in (1, 2, 3, 4)

        if strict and not converged:
            from caliscope.exceptions import CalibrationError

            raise CalibrationError(
                f"Bundle adjustment did not converge: {termination_reason}\n"
                f"Pass strict=False to suppress this error and inspect the result."
            )

        new_points_xyz = parameterization.unpack_into(new_camera_array, result.x)

        bound_warnings = parameterization.bound_warnings(result.x)
        observed_cam_ids = frozenset(int(c) for c in matched_img_df["cam_id"].unique())
        refined_cam_ids = frozenset(
            block.cam_id
            for block in parameterization.blocks
            if block.free_intrinsics and block.cam_id in observed_cam_ids
        )
        k3_locked: set[int] = set()
        bounds_locked: set[int] = set()
        if refine_intrinsics:
            from caliscope.core.bundle_parameterization import (
                camera_has_nonzero_k3,
                camera_has_out_of_bounds_distortion,
            )

            for block in parameterization.blocks:
                if block.free_intrinsics or block.fisheye:
                    continue
                cam = new_camera_array.cameras[block.cam_id]
                if camera_has_nonzero_k3(cam):
                    k3_locked.add(block.cam_id)
                elif camera_has_out_of_bounds_distortion(cam):
                    bounds_locked.add(block.cam_id)

        optimization_status = OptimizationStatus(
            converged=converged,
            termination_reason=termination_reason,
            iterations=result.nfev,
            final_cost=float(result.cost),
            bound_warnings=bound_warnings,
            refine_requested=refine_intrinsics,
            refined_cam_ids=refined_cam_ids,
            k3_locked_cam_ids=frozenset(k3_locked),
            bounds_locked_cam_ids=frozenset(bounds_locked),
        )

        new_world_df = self.world_points.df.copy()
        new_world_df[["x_coord", "y_coord", "z_coord"]] = new_points_xyz

        return CaptureVolume(
            camera_array=new_camera_array,
            image_points=self.image_points,
            world_points=WorldPoints(new_world_df),
            constraints=self.constraints,
            _optimization_status=optimization_status,
        )

    def _build_constraint_arrays(
        self,
    ) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]] | None:
        """Build constraint arrays for the BA from self.constraints.

        Returns (groups_a (n_c, 4), groups_b (n_c, 4), distances (n_c,), sigmas (n_c,))
        where each endpoint group holds four row indices into world_points.df.
        A corner endpoint repeats one row index four times (its mean is exactly
        that point); a centroid endpoint names the marker's four corner rows.
        Returns None if no constraints or no valid instances.
        """
        if self.constraints is None or not (self.constraints.distances or self.constraints.centroid_distances):
            return None

        from collections import defaultdict

        world_df = self.world_points.df
        static_ids = self.constraints.static_object_ids

        # (object_id, keypoint_id) -> {sync_index: row_idx}
        point_lookup: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
        for row_idx, (si, oid, kid) in enumerate(
            zip(world_df["sync_index"], world_df["object_id"], world_df["keypoint_id"])
        ):
            point_lookup[(int(oid), int(kid))][int(si)] = row_idx

        groups_a: list[list[int]] = []
        groups_b: list[list[int]] = []
        dists: list[float] = []
        sigmas: list[float] = []

        for dc in self.constraints.distances:
            a_static = dc.object_id_a in static_ids
            b_static = dc.object_id_b in static_ids
            if a_static != b_static:
                continue

            syncs_a = point_lookup.get((dc.object_id_a, dc.keypoint_id_a), {})
            syncs_b = point_lookup.get((dc.object_id_b, dc.keypoint_id_b), {})

            for si in self._firing_sync_indices(a_static, (syncs_a, syncs_b)):
                groups_a.append([syncs_a[si]] * 4)
                groups_b.append([syncs_b[si]] * 4)
                dists.append(dc.distance)
                sigmas.append(dc.sigma)

        for cc in self.constraints.centroid_distances:
            a_static = cc.object_id_a in static_ids
            b_static = cc.object_id_b in static_ids
            if a_static != b_static:
                continue

            corners_a = [point_lookup.get((cc.object_id_a, k), {}) for k in range(4)]
            corners_b = [point_lookup.get((cc.object_id_b, k), {}) for k in range(4)]

            # A centroid fires only where all eight corner rows exist.
            for si in self._firing_sync_indices(a_static, (*corners_a, *corners_b)):
                groups_a.append([corners_a[k][si] for k in range(4)])
                groups_b.append([corners_b[k][si] for k in range(4)])
                dists.append(cc.distance)
                sigmas.append(cc.sigma)

        if not groups_a:
            return None

        return (
            np.array(groups_a, dtype=np.int32),
            np.array(groups_b, dtype=np.int32),
            np.array(dists, dtype=np.float64),
            np.array(sigmas, dtype=np.float64),
        )

    @staticmethod
    def _firing_sync_indices(is_static: bool, lookups: tuple[dict[int, int], ...]) -> list[int]:
        """Sync indices where every endpoint lookup has a row.

        Static constraints fire once, at STATIC_SYNC_INDEX; mobile constraints
        fire per shared sync_index (STATIC_SYNC_INDEX excluded). Mixed
        static/mobile constraints are skipped by the caller before this is reached.
        """
        if is_static:
            if all(STATIC_SYNC_INDEX in lookup for lookup in lookups):
                return [STATIC_SYNC_INDEX]
            return []
        shared = set.intersection(*(set(lookup.keys()) for lookup in lookups))
        return [si for si in shared if si != STATIC_SYNC_INDEX]

    def rigidity_report(self) -> RigidityReport:
        """Measure constraint violations against current world points.

        Pure measurement, no optimization. Valid on any CaptureVolume with
        constraints, before or after optimize().
        """
        if self.constraints is None or not (self.constraints.distances or self.constraints.centroid_distances):
            return RigidityReport(violations=())

        from collections import defaultdict

        world_df = self.world_points.df
        static_ids = self.constraints.static_object_ids
        coords = self.world_points.points

        point_lookup: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
        for row_idx, (si, oid, kid) in enumerate(
            zip(world_df["sync_index"], world_df["object_id"], world_df["keypoint_id"])
        ):
            point_lookup[(int(oid), int(kid))][int(si)] = row_idx

        violations: list[ConstraintViolation] = []

        for dc in self.constraints.distances:
            a_static = dc.object_id_a in static_ids
            b_static = dc.object_id_b in static_ids
            if a_static != b_static:
                continue

            syncs_a = point_lookup.get((dc.object_id_a, dc.keypoint_id_a), {})
            syncs_b = point_lookup.get((dc.object_id_b, dc.keypoint_id_b), {})

            for si in self._firing_sync_indices(a_static, (syncs_a, syncs_b)):
                actual = float(np.linalg.norm(coords[syncs_a[si]] - coords[syncs_b[si]]))
                violations.append(
                    ConstraintViolation(
                        object_id_a=dc.object_id_a,
                        keypoint_id_a=dc.keypoint_id_a,
                        object_id_b=dc.object_id_b,
                        keypoint_id_b=dc.keypoint_id_b,
                        sync_index=si,
                        expected=dc.distance,
                        actual=actual,
                    )
                )

        for cc in self.constraints.centroid_distances:
            a_static = cc.object_id_a in static_ids
            b_static = cc.object_id_b in static_ids
            if a_static != b_static:
                continue

            corners_a = [point_lookup.get((cc.object_id_a, k), {}) for k in range(4)]
            corners_b = [point_lookup.get((cc.object_id_b, k), {}) for k in range(4)]

            for si in self._firing_sync_indices(a_static, (*corners_a, *corners_b)):
                centroid_a = np.mean([coords[corners_a[k][si]] for k in range(4)], axis=0)
                centroid_b = np.mean([coords[corners_b[k][si]] for k in range(4)], axis=0)
                actual = float(np.linalg.norm(centroid_a - centroid_b))
                violations.append(
                    ConstraintViolation(
                        object_id_a=cc.object_id_a,
                        keypoint_id_a=-1,
                        object_id_b=cc.object_id_b,
                        keypoint_id_b=-1,
                        sync_index=si,
                        expected=cc.distance,
                        actual=actual,
                        kind="centroid",
                    )
                )

        return RigidityReport(violations=tuple(violations))

    def _filter_by_reprojection_thresholds(self, thresholds: dict[int, float], min_per_camera: int) -> CaptureVolume:
        """
        Internal: Filter observations using per-camera error thresholds with safety enforcement.

        Args:
            thresholds: dict mapping camera cam_id -> max_error_pixels for that camera
            min_per_camera: minimum observations to preserve per camera

        Returns:
            New CaptureVolume with filtered observations
        """
        # Get reprojection data (cached)
        report = self.reprojection_report
        raw_errors = report.raw_errors

        # Build initial keep mask: error <= threshold for that camera's cam_id
        threshold_series = raw_errors["cam_id"].map(thresholds)
        keep_mask = (raw_errors["euclidean_error"] <= threshold_series).copy()

        # Apply safety: ensure each camera keeps at least min_per_camera observations
        for cam_id in raw_errors["cam_id"].unique():
            camera_idx = raw_errors["cam_id"] == cam_id
            n_keep = keep_mask[camera_idx].sum()
            n_total = camera_idx.sum()

            # If below minimum and we can add more
            if n_keep < min_per_camera and n_keep < n_total:
                # How many we need to add (capped at total available)
                n_needed = min(min_per_camera, n_total) - n_keep

                # Get errors for observations that would be filtered out
                # pandas stubs don't narrow .loc with boolean mask to Series
                filtered_errors = raw_errors.loc[camera_idx & ~keep_mask, "euclidean_error"]

                if len(filtered_errors) >= n_needed:  # type: ignore[arg-type]
                    # Find the error threshold that would keep exactly n_needed more observations
                    threshold_to_add: float = filtered_errors.nsmallest(n_needed).iloc[-1]  # type: ignore[union-attr]

                    # Update mask to keep observations with error <= threshold_to_add
                    keep_mask[camera_idx] = raw_errors.loc[camera_idx, "euclidean_error"] <= threshold_to_add  # type: ignore[index, operator]

        # Get keys of observations to keep
        keep_keys = raw_errors[keep_mask][["sync_index", "cam_id", "object_id", "keypoint_id"]]

        # Filter image points by merging with keep keys
        filtered_img_df = self.image_points.df.merge(
            keep_keys, on=["sync_index", "cam_id", "object_id", "keypoint_id"], how="inner"
        )
        filtered_image_points = ImagePoints(filtered_img_df)

        # Prune orphaned world points (3D points with no observations)
        remaining_3d_keys = filtered_img_df[["sync_index", "object_id", "keypoint_id"]].drop_duplicates()
        filtered_world_df = self.world_points.df.merge(
            remaining_3d_keys, on=["sync_index", "object_id", "keypoint_id"], how="inner"
        )

        # Preserve static world points that still have observations in filtered image points.
        # Static points live at STATIC_SYNC_INDEX but their observations carry real sync_indices,
        # so the merge above drops them. Re-attach any static rows whose (object_id, keypoint_id)
        # still appears in the filtered observations.
        static_world_df = self.world_points.df[self.world_points.df["sync_index"] == STATIC_SYNC_INDEX]
        if not static_world_df.empty:
            static_obs_keys = filtered_img_df[["object_id", "keypoint_id"]].drop_duplicates()
            static_to_keep = static_world_df.merge(static_obs_keys, on=["object_id", "keypoint_id"], how="inner")
            if not static_to_keep.empty:
                filtered_world_df = pd.concat([filtered_world_df, static_to_keep], ignore_index=True)

        filtered_world_points = WorldPoints(filtered_world_df)

        return CaptureVolume(
            camera_array=self.camera_array,
            image_points=filtered_image_points,
            world_points=filtered_world_points,
            constraints=self.constraints,
        )

    def filter_by_absolute_error(self, max_pixels: float, min_per_camera: int = 10) -> CaptureVolume:
        """
        Remove observations with reprojection error > max_pixels.

        Safety: Ensures each camera keeps at least min_per_camera observations.
        If a camera would drop below this threshold, the lowest-error observations
        are restored until the threshold is met.

        Args:
            max_pixels: Maximum reprojection error (pixels) to keep
            min_per_camera: Minimum observations per camera (safety floor)

        Returns:
            New CaptureVolume with filtered observations
        """
        if max_pixels <= 0:
            raise ValueError(f"max_pixels must be positive, got {max_pixels}")

        if min_per_camera < 1:
            raise ValueError(f"min_per_camera must be >= 1, got {min_per_camera}")

        # Build uniform thresholds for all posed cameras
        thresholds = {cam_id: max_pixels for cam_id in self.camera_array.posed_cameras.keys()}

        return self._filter_by_reprojection_thresholds(thresholds, min_per_camera)

    def filter_by_percentile_error(
        self, percentile: float, scope: Literal["per_camera", "overall"] = "per_camera", min_per_camera: int = 10
    ) -> CaptureVolume:
        """
        Remove worst N% of observations based on reprojection error.

        Args:
            percentile: Percentage of worst observations to remove (0-100)
            scope: "per_camera" computes percentile per camera, "overall" uses global percentile
            min_per_camera: Minimum observations per camera (safety floor)

        Returns:
            New CaptureVolume with filtered observations
        """
        if not (0 < percentile <= 100):
            raise ValueError(f"percentile must be between 0 and 100, got {percentile}")

        if min_per_camera < 1:
            raise ValueError(f"min_per_camera must be >= 1, got {min_per_camera}")

        report = self.reprojection_report
        raw_errors = report.raw_errors

        if scope == "per_camera":
            # Compute (100 - percentile)th percentile per camera
            thresholds: dict[int, float] = {}
            for cam_id in self.camera_array.posed_cameras.keys():
                camera_errors = raw_errors[raw_errors["cam_id"] == cam_id]["euclidean_error"]
                if len(camera_errors) > 0:
                    # Keep the best (100 - percentile) percent
                    keep_percentile = 100 - percentile
                    thresholds[cam_id] = float(np.percentile(camera_errors, keep_percentile))
                else:
                    thresholds[cam_id] = float(np.inf)  # No observations, keep nothing

        elif scope == "overall":
            # Compute global (100 - percentile)th percentile
            keep_percentile = 100 - percentile
            global_threshold = float(np.percentile(raw_errors["euclidean_error"], keep_percentile))
            thresholds = {cam_id: global_threshold for cam_id in self.camera_array.posed_cameras.keys()}

        else:
            raise ValueError(f"scope must be 'per_camera' or 'overall', got {scope}")

        return self._filter_by_reprojection_thresholds(thresholds, min_per_camera)

    @cached_property
    def volumetric_scale_report(self) -> VolumetricScaleReport:
        """Compute per-marker, per-frame scale accuracy across the capture volume.

        Groups by (sync_index, object_id) so each marker's pairwise distances
        are compared against its own local-frame geometry. Cross-marker distances
        are never computed (each marker's obj_loc is in its own coordinate frame).

        Cached automatically since capture volume data is immutable.
        """
        img_df = self.image_points.df
        world_df = self.world_points.df
        static_ids = self.constraints.static_object_ids if self.constraints else frozenset()
        empty_report = VolumetricScaleReport(frame_errors=(), static_object_ids=static_ids)

        img_with_obj = img_df[~img_df[["obj_loc_x", "obj_loc_y"]].isna().any(axis=1)]
        if img_with_obj.empty:
            return empty_report

        cam_counts = img_with_obj.groupby(["sync_index", "object_id"], sort=False)["cam_id"].nunique().to_dict()

        obj_pts = img_with_obj[
            ["sync_index", "object_id", "keypoint_id", "obj_loc_x", "obj_loc_y", "obj_loc_z"]
        ].drop_duplicates(subset=["sync_index", "object_id", "keypoint_id"], keep="first")

        if static_ids:
            world_si = np.where(
                obj_pts["object_id"].isin(list(static_ids)).to_numpy(),
                STATIC_SYNC_INDEX,
                obj_pts["sync_index"].to_numpy(dtype=np.int64),
            )
        else:
            world_si = obj_pts["sync_index"].to_numpy(dtype=np.int64)
        obj_pts = obj_pts.assign(_world_si=world_si)

        world_lookup = (
            world_df[["sync_index", "object_id", "keypoint_id", "x_coord", "y_coord", "z_coord"]]
            .assign(_world_row=np.arange(len(world_df), dtype=np.int64))
            .rename(columns={"sync_index": "_world_si"})
        )
        merged = world_lookup.merge(obj_pts, on=["_world_si", "object_id", "keypoint_id"], how="inner")
        if merged.empty:
            return empty_report

        merged = merged.sort_values(["sync_index", "object_id", "_world_row"], kind="mergesort")

        sync_arr = merged["sync_index"].to_numpy(dtype=np.int64)
        obj_arr = merged["object_id"].to_numpy(dtype=np.int64)
        w_xyz = merged[["x_coord", "y_coord", "z_coord"]].to_numpy(dtype=np.float64, na_value=np.nan)
        o_xyz = merged[["obj_loc_x", "obj_loc_y", "obj_loc_z"]].to_numpy(dtype=np.float64, na_value=np.nan)

        change = np.flatnonzero((sync_arr[1:] != sync_arr[:-1]) | (obj_arr[1:] != obj_arr[:-1])) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(sync_arr)]))
        counts = ends - starts
        n_groups = len(starts)
        group_ids = np.repeat(np.arange(n_groups, dtype=np.intp), counts)

        has_non_nan_z = np.zeros(n_groups, dtype=bool)
        np.logical_or.at(has_non_nan_z, group_ids, ~np.isnan(o_xyz[:, 2]))
        all_nan_z_rows = ~has_non_nan_z[group_ids]
        if all_nan_z_rows.any():
            o_xyz = o_xyz.copy()
            o_xyz[all_nan_z_rows, 2] = 0.0

        valid_row = ~np.isnan(o_xyz).any(axis=1)
        if not valid_row.all():
            sync_arr = sync_arr[valid_row]
            obj_arr = obj_arr[valid_row]
            w_xyz = w_xyz[valid_row]
            o_xyz = o_xyz[valid_row]
            group_ids = group_ids[valid_row]
            if len(sync_arr) == 0:
                return empty_report
            change = np.flatnonzero(group_ids[1:] != group_ids[:-1]) + 1
            starts = np.concatenate(([0], change))
            ends = np.concatenate((change, [len(sync_arr)]))
            counts = ends - starts

        keep = counts >= 3
        if not keep.any():
            return empty_report
        starts = starts[keep]
        ends = ends[keep]
        counts = counts[keep]

        results: list[FrameScaleError | None] = [None] * len(starts)
        for n_val in np.unique(counts):
            n_int = int(n_val)
            g_idx = np.flatnonzero(counts == n_int)
            n_pairs_est = n_int * (n_int - 1) // 2
            chunk_size = max(1, _MAX_BATCH_PAIRS // n_pairs_est)
            offsets = np.arange(n_int, dtype=np.intp)
            for chunk_start in range(0, len(g_idx), chunk_size):
                sub = g_idx[chunk_start : chunk_start + chunk_size]
                row_idx = starts[sub, None] + offsets[None, :]
                rmse_mm, mean_signed_mm, max_err_mm, sse, sse_rel, n_pairs = _batch_frame_scale_errors(
                    w_xyz[row_idx], o_xyz[row_idx]
                )
                for k, gi in enumerate(sub):
                    si = int(sync_arr[starts[gi]])
                    oid = int(obj_arr[starts[gi]])
                    results[int(gi)] = FrameScaleError(
                        sync_index=si,
                        object_id=oid,
                        distance_rmse_mm=float(rmse_mm[k]),
                        distance_mean_signed_error_mm=float(mean_signed_mm[k]),
                        distance_max_error_mm=float(max_err_mm[k]),
                        n_corners=n_int,
                        n_distance_pairs=n_pairs,
                        n_cameras_contributing=int(cam_counts[(si, oid)]),
                        sum_squared_errors_m2=float(sse[k]),
                        sum_squared_relative_errors=float(sse_rel[k]),
                    )

        return VolumetricScaleReport(
            frame_errors=tuple(fe for fe in results if fe is not None),
            static_object_ids=static_ids,
        )

    def compute_volumetric_scale_accuracy(self) -> VolumetricScaleReport:
        """Return cached volumetric scale accuracy report."""
        return self.volumetric_scale_report

    def _apply_frame_transform(self, transform: SimilarityTransform) -> CaptureVolume:
        """Apply a world-frame similarity transform and carry invariant cached reports.

        Preserves object identity for cached reports that are invariant under the
        transform: reprojection_report for any similarity transform, and
        volumetric_scale_report when transform.scale == 1.0 (rigid SE(3)).
        """
        new_camera_array, new_world_points = apply_similarity_transform(self.camera_array, self.world_points, transform)
        transformed = CaptureVolume(
            camera_array=new_camera_array,
            image_points=self.image_points,
            world_points=new_world_points,
            constraints=self.constraints,
            _optimization_status=self._optimization_status,
        )
        for attr in _SIMILARITY_INVARIANT_REPORTS:
            if attr in self.__dict__:
                object.__setattr__(transformed, attr, self.__dict__[attr])
        if transform.scale == 1.0:
            for attr in _RIGID_INVARIANT_REPORTS:
                if attr in self.__dict__:
                    object.__setattr__(transformed, attr, self.__dict__[attr])
        return transformed

    def align_to_object(
        self,
        sync_index: int | None,
        object_id: int | None = None,
    ) -> "CaptureVolume":
        """Align the capture volume to a marker's local coordinate frame.

        The resulting world frame places the marker's center at the origin,
        X along the top edge (TL->TR), Y up the left edge (BL->TL),
        Z normal to the marker face (right-handed). A ground marker
        face-up yields a Z-up world.

        sync_index=None is valid only for static markers (world points at
        STATIC_SYNC_INDEX). Raises for non-static markers.
        """
        img_df = self.image_points.df
        world_df = self.world_points.df
        static_ids = self.constraints.static_object_ids if self.constraints else frozenset()

        # Resolve sync_index for static markers
        if sync_index is None:
            if object_id is None:
                raise ValueError("sync_index=None requires an explicit object_id")
            if object_id not in static_ids:
                raise ValueError(
                    f"sync_index=None is only valid for static markers, but object_id={object_id} is not static"
                )

        # Select image observations at this frame
        img_subset = img_df[img_df["sync_index"] == sync_index] if sync_index is not None else img_df

        if img_subset.empty:
            raise ValueError(f"No image observations at sync_index={sync_index}")

        # If object_id not specified, infer or require single-object
        if object_id is None:
            unique_objects = img_subset["object_id"].unique()
            if len(unique_objects) > 1:
                raise ValueError(
                    f"Multiple markers present at sync_index {sync_index}; "
                    f"specify object_id (available: {sorted(unique_objects)})"
                )
            object_id = int(unique_objects[0])

        # Static markers have world points at STATIC_SYNC_INDEX regardless of
        # which sync_index the caller asked for
        world_si = STATIC_SYNC_INDEX if object_id in static_ids else (sync_index if sync_index is not None else 0)

        # Filter to specified object, deduplicate obj_loc for the merge
        img_subset = img_subset[img_subset["object_id"] == object_id]
        obj_points_df = img_subset[["object_id", "keypoint_id", "obj_loc_x", "obj_loc_y", "obj_loc_z"]].drop_duplicates(
            subset=["object_id", "keypoint_id"]
        )

        world_subset = world_df[(world_df["sync_index"] == world_si) & (world_df["object_id"] == object_id)]

        if img_subset.empty:
            raise ValueError(f"No image observations for object_id={object_id} at sync_index={sync_index}")
        if world_subset.empty:
            raise ValueError(f"No world points for object_id={object_id} at sync_index={world_si}")

        # Merge on (object_id, keypoint_id) to find correspondences
        merged = pd.merge(
            world_subset[["object_id", "keypoint_id", "x_coord", "y_coord", "z_coord"]],
            obj_points_df,
            on=["object_id", "keypoint_id"],
            how="inner",
        )

        if merged["obj_loc_z"].isna().all():
            logger.info("obj_loc_z is all NaN, assuming planar board with z=0")
            merged["obj_loc_z"] = 0.0

        obj_cols = ["obj_loc_x", "obj_loc_y", "obj_loc_z"]
        valid_mask = ~merged[obj_cols].isna().any(axis=1)
        merged = merged[valid_mask]

        if len(merged) < 3:
            raise ValueError(f"Need at least 3 valid correspondences for object_id={object_id}, got {len(merged)}")

        source_points = merged[["x_coord", "y_coord", "z_coord"]].values.astype(np.float64)
        target_points = merged[obj_cols].values.astype(np.float64)

        transform = estimate_similarity_transform(source_points, target_points, rigid=True)

        logger.info(
            f"Estimated alignment: scale={transform.scale:.6f}, "
            f"translation={transform.translation}, rotation_det={np.linalg.det(transform.rotation):.6f}"
        )

        return self._apply_frame_transform(transform)

    @property
    def unique_sync_indices(self) -> np.ndarray:
        """
        Return sorted array of unique sync_index values present in world_points.

        Used for slider range in visualization widgets.
        """
        indices = self.world_points.df["sync_index"].unique()
        return np.sort(indices)

    def rotate(self, axis: Literal["x", "y", "z"], angle_degrees: float) -> "CaptureVolume":
        """
        Rotate the coordinate system around the specified axis.

        Uses right-hand rule: positive angle = counter-clockwise rotation
        when looking down the positive axis toward the origin.

        Transforms both camera extrinsics and world points, returning a new
        immutable CaptureVolume. The original remains unchanged.

        Args:
            axis: The axis to rotate around ("x", "y", or "z")
            angle_degrees: Rotation angle in degrees (positive = counter-clockwise)

        Returns:
            New CaptureVolume with rotated coordinate system.
        """
        angle_rad = np.radians(angle_degrees)
        c, s = np.cos(angle_rad), np.sin(angle_rad)

        # Standard rotation matrices following right-hand rule
        if axis == "x":
            rotation = np.array(
                [
                    [1, 0, 0],
                    [0, c, -s],
                    [0, s, c],
                ],
                dtype=np.float64,
            )
        elif axis == "y":
            rotation = np.array(
                [
                    [c, 0, s],
                    [0, 1, 0],
                    [-s, 0, c],
                ],
                dtype=np.float64,
            )
        elif axis == "z":
            rotation = np.array(
                [
                    [c, -s, 0],
                    [s, c, 0],
                    [0, 0, 1],
                ],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'")

        transform = SimilarityTransform(
            rotation=rotation,
            translation=np.zeros(3, dtype=np.float64),
            scale=1.0,
        )

        return self._apply_frame_transform(transform)

    def translate(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> "CaptureVolume":
        """Shift the coordinate system by a fixed offset in meters.

        Adds the offset to every world point and carries the cameras with them.
        The rig's shape and scale are untouched; only where it sits in world
        coordinates moves. Positive z raises everything.

        The companion to ``rotate``, and the primitive the anchoring transforms
        are built on: ``grounded`` and ``centered`` both resolve to a call here.
        For the common case of a marker sitting above the floor, prefer
        ``grounded(lowest_point_height_m=...)`` over a manual shift.

        Args:
            x: Offset along the world X axis, in meters.
            y: Offset along the world Y axis, in meters.
            z: Offset along the world Z axis, in meters.

        Returns:
            New CaptureVolume with the shifted coordinate system.
        """
        transform = SimilarityTransform(
            rotation=np.eye(3, dtype=np.float64),
            translation=np.array([x, y, z], dtype=np.float64),
            scale=1.0,
        )

        return self._apply_frame_transform(transform)

    # ------------------------------------------------------------------
    # Metric anchoring (post-BA). Each returns a new frozen CaptureVolume.
    # ------------------------------------------------------------------

    def _anchor_cam_id(self) -> int:
        """The lowest posed cam_id -- the yaw/XY convention anchor ("camera 0")."""
        posed = self.camera_array.posed_cameras
        if not posed:
            raise ValueError("No posed cameras; cannot anchor a shape-only volume.")
        return min(posed)

    def _camera_center(self, cam_id: int) -> NDArray:
        """Camera center in the current world frame: C = -R.T @ t."""
        cam = self.camera_array.cameras[cam_id]
        if cam.rotation is None or cam.translation is None:
            raise ValueError(f"Camera {cam_id} has no pose; cannot compute its center.")
        return -cam.rotation.T @ cam.translation

    def scaled(self, *cues: CameraDistance | SegmentLength | Stature | DepthObservation) -> "CaptureVolume":
        """Apply uniform metric scale recovered from one or more metric cues.

        A single cue sets scale exactly (metric / arbitrary). Multiple cues are
        combined by sigma-weighted least squares on the scale factor, using each
        cue's ``sigma_m``. Cues whose implied scales disagree by more than 2 sigma
        (propagated to scale space) trigger a ``warnings.warn``.

        ``CameraDistance`` and ``SegmentLength`` cues are user-typed and strict: a
        missing camera or keypoint raises ``ValueError``. ``DepthObservation`` cues
        are bulk estimator output (one per detection), so unresolvable ones are
        skipped with a single aggregated ``warnings.warn`` rather than aborting:
        a keypoint triangulated in fewer than two views has no world point, and
        triangulation noise can push a point behind the camera (non-positive
        depth). Zero cues, or all cues unresolvable, raise ``ValueError``.
        """
        if not cues:
            raise ValueError("scaled() requires at least one cue; got none.")

        # Compile each cue to (d_arbitrary, d_metric, sigma_m). Strict cue types
        # raise on failure; depth cues (bulk estimator output) are filtered.
        compiled: list[tuple[float, float, float]] = []
        skip_reasons: list[str] = []
        n_depth = 0
        for cue in cues:
            if isinstance(cue, DepthObservation):
                n_depth += 1
                outcome = self._compile_depth_cue(cue)
                if isinstance(outcome, str):
                    skip_reasons.append(outcome)
                else:
                    compiled.append(outcome)
            else:
                compiled.append(self._compile_cue(cue))

        if skip_reasons:
            from collections import Counter

            breakdown = ", ".join(f"{count} {reason}" for reason, count in sorted(Counter(skip_reasons).items()))
            warnings.warn(
                f"Skipped {len(skip_reasons)} of {n_depth} depth cues as unresolvable ({breakdown}).",
                stacklevel=2,
            )

        if not compiled:
            raise ValueError(f"All {len(cues)} scale cues were unresolvable; cannot determine scale.")

        d_arb = np.array([c[0] for c in compiled], dtype=np.float64)
        d_met = np.array([c[1] for c in compiled], dtype=np.float64)
        sigma = np.array([c[2] for c in compiled], dtype=np.float64)

        if len(compiled) == 1:
            scale = float(d_met[0] / d_arb[0])
        else:
            # Sigma-weighted least squares: scale = Σ(m·d/σ²) / Σ(d²/σ²).
            numerator = float(np.sum(d_met * d_arb / sigma**2))
            denominator = float(np.sum(d_arb**2 / sigma**2))
            scale = numerator / denominator

            # Disagreement diagnostic in scale space.
            implied = d_met / d_arb
            sigma_scale = sigma / d_arb
            n = len(compiled)
            for i in range(n):
                for j in range(i + 1, n):
                    combined = float(np.hypot(sigma_scale[i], sigma_scale[j]))
                    if abs(implied[i] - implied[j]) > 2.0 * combined:
                        warnings.warn(
                            f"Scale cues {i} and {j} disagree: implied scales "
                            f"{implied[i]:.6g} vs {implied[j]:.6g} differ by more than "
                            f"2 sigma ({2.0 * combined:.6g}).",
                            stacklevel=2,
                        )

        transform = SimilarityTransform(
            rotation=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
            scale=scale,
        )
        return self._apply_frame_transform(transform)

    def _compile_cue(self, cue: CameraDistance | SegmentLength | Stature) -> tuple[float, float, float]:
        """Reduce a strict (user-typed) cue to (d_arbitrary, d_metric, sigma_m).

        Raises ``ValueError`` on any unresolvable reference -- these cues are few
        and hand-entered, so a bad reference is a real mistake worth surfacing.
        """
        if isinstance(cue, CameraDistance):
            posed = self.camera_array.posed_cameras
            for cam_id in (cue.cam_a, cue.cam_b):
                if cam_id not in posed:
                    raise ValueError(f"CameraDistance references cam_id {cam_id}, which is not a posed camera.")
            d_arb = float(np.linalg.norm(self._camera_center(cue.cam_a) - self._camera_center(cue.cam_b)))
            if d_arb == 0.0:
                raise ValueError(f"Cameras {cue.cam_a} and {cue.cam_b} coincide; distance cue is degenerate.")
            return d_arb, float(cue.meters), float(cue.sigma_m)

        if isinstance(cue, SegmentLength):
            points = self._object_world_points("SegmentLength", cue.object_id)
            coords = ["x_coord", "y_coord", "z_coord"]
            side_a = points[points["keypoint_id"] == cue.keypoint_id_a][["sync_index", *coords]]
            side_b = points[points["keypoint_id"] == cue.keypoint_id_b][["sync_index", *coords]]
            merged = side_a.merge(side_b, on="sync_index", suffixes=("_a", "_b"))
            if merged.empty:
                raise ValueError(
                    f"SegmentLength found no frame where both keypoints "
                    f"{cue.keypoint_id_a} and {cue.keypoint_id_b} of object_id {cue.object_id} are triangulated."
                )
            deltas = merged[[f"{c}_a" for c in coords]].to_numpy() - merged[[f"{c}_b" for c in coords]].to_numpy()
            distances = np.linalg.norm(deltas, axis=1)
            d_arb = float(np.median(distances))
            return d_arb, float(cue.meters), float(cue.sigma_m)

        if isinstance(cue, Stature):
            return self._compile_stature_cue(cue)

        raise TypeError(f"Unknown scale cue type: {type(cue).__name__}")

    def _compile_stature_cue(self, cue: Stature) -> tuple[float, float, float]:
        """Reduce a stature chain to its median complete-frame length."""
        object_id = cue.object_id
        points = self._object_world_points("Stature", object_id)
        required_ids = set(cue.left_path) | set(cue.right_path) | set(cue.shoulder_ids) | {cue.head}

        coords = ["x_coord", "y_coord", "z_coord"]
        chain_points = points[points["keypoint_id"].isin(required_ids)]
        if chain_points.duplicated(subset=["sync_index", "keypoint_id"]).any():
            raise ValueError(f"Stature found duplicate keypoints for object_id {object_id} in one or more frames.")
        wide = chain_points.pivot(index="sync_index", columns="keypoint_id", values=coords)

        def locations(keypoint_id: int) -> NDArray:
            columns = [(coord, keypoint_id) for coord in coords]
            if not all(column in wide.columns for column in columns):
                return np.full((len(wide), 3), np.nan)
            return wide.loc[:, columns].to_numpy(dtype=np.float64)

        def path_length(path: tuple[int, ...]) -> NDArray:
            length = np.zeros(len(wide), dtype=np.float64)
            for a, b in zip(path, path[1:]):
                length += np.linalg.norm(locations(a) - locations(b), axis=1)
            return length

        left = path_length(cue.left_path)
        right = path_length(cue.right_path)
        shoulder_midpoint = (locations(cue.shoulder_ids[0]) + locations(cue.shoulder_ids[1])) / 2.0
        head = np.linalg.norm(shoulder_midpoint - locations(cue.head), axis=1)
        complete_lengths = (left + right) / 2.0 + head
        complete_lengths = complete_lengths[np.isfinite(complete_lengths)]
        if complete_lengths.size == 0:
            raise ValueError(f"Stature found no complete frames for object_id {object_id}.")

        sigma_m = cue.sigma_m if cue.sigma_m is not None else cue.meters * 0.01
        return float(np.median(complete_lengths)), float(cue.meters), float(sigma_m)

    def _object_world_points(self, cue_name: str, object_id: int) -> pd.DataFrame:
        """World points of one object; raises when the cue's object has none."""
        world_df = self.world_points.df
        points = world_df[world_df["object_id"] == object_id]
        if points.empty:
            raise ValueError(f"{cue_name} references object_id {object_id}, which has no world points.")
        return points

    def _compile_depth_cue(self, cue: DepthObservation) -> tuple[float, float, float] | str:
        """Reduce a depth cue to (d_arbitrary, d_metric, sigma_m), or a skip reason.

        Depth cues are bulk estimator output, so unresolvable ones return a short
        reason string (for the caller's aggregated warning) instead of raising:
        an unposed camera, no world point (single-view keypoint), an ambiguous
        match, or a non-positive depth (point behind the camera from noise).
        """
        cam = self.camera_array.cameras.get(cue.cam_id)
        if cam is None or cam.rotation is None or cam.translation is None:
            return "unposed camera"

        world_df = self.world_points.df
        match = world_df[(world_df["sync_index"] == cue.sync_index) & (world_df["keypoint_id"] == cue.keypoint_id)]
        if match.empty:
            return "no world point"
        if len(match) > 1:
            return "ambiguous match"

        p_world = match[["x_coord", "y_coord", "z_coord"]].to_numpy()[0]
        d_arb = float((cam.rotation @ p_world + cam.translation)[2])
        if d_arb <= 0.0:
            return "non-positive depth"
        return d_arb, float(cue.depth_m), float(cue.sigma_m)

    def oriented(self, up: dict[int, NDArray]) -> "CaptureVolume":
        """Rotate so the consensus vertical becomes +Z, yaw fixed by the anchor camera.

        ``up`` maps cam_id to that camera's up vector in its own (OpenCV) frame.
        Each is mapped into the world frame (``R.T @ up_cam``), averaged, and
        normalized to a consensus vertical. The anchor camera (lowest posed cam_id)
        supplies the yaw: its optical axis, projected onto the horizontal plane,
        becomes +Y. Scale and translation are untouched.

        Cross-camera agreement of the world-frame ups is the accuracy signal for
        the vertical, so each camera's angle from the consensus and the maximum
        pairwise disagreement are logged in degrees. Real rigs typically land
        within roughly 1-3 degrees per camera.
        """
        if not up:
            raise ValueError("oriented() requires at least one up vector.")

        world_ups: list[NDArray] = []
        for cam_id, up_cam in up.items():
            cam = self.camera_array.cameras.get(cam_id)
            if cam is None or cam.rotation is None:
                raise ValueError(f"oriented() references cam_id {cam_id}, which is not a posed camera.")
            v = np.asarray(up_cam, dtype=np.float64)
            world_ups.append(cam.rotation.T @ v)

        consensus = np.mean(np.stack(world_ups), axis=0)
        norm = float(np.linalg.norm(consensus))
        if norm < 1e-9:
            raise ValueError("Consensus up vector is degenerate (per-camera verticals cancel).")
        consensus_up = consensus / norm

        unit_ups = [w / np.linalg.norm(w) for w in world_ups]
        angles_deg = {
            cam_id: float(np.degrees(np.arccos(np.clip(np.dot(u, consensus_up), -1.0, 1.0))))
            for cam_id, u in zip(up.keys(), unit_ups)
        }
        max_pairwise_deg = max(
            (
                float(np.degrees(np.arccos(np.clip(np.dot(unit_ups[i], unit_ups[j]), -1.0, 1.0))))
                for i in range(len(unit_ups))
                for j in range(i + 1, len(unit_ups))
            ),
            default=0.0,
        )
        per_cam = ", ".join(f"cam {cam_id}: {deg:.2f}" for cam_id, deg in angles_deg.items())
        logger.info(
            f"Vertical agreement (deg from consensus): {per_cam}; max pairwise disagreement {max_pairwise_deg:.2f}"
        )

        anchor_cam = self.camera_array.cameras[self._anchor_cam_id()]
        assert anchor_cam.rotation is not None  # _anchor_cam_id returns a posed camera
        # Optical axis (+Z in the camera frame) expressed in the world frame.
        forward = anchor_cam.rotation.T @ np.array([0.0, 0.0, 1.0])

        rotation = world_basis_from_up_and_forward(consensus_up, forward=forward)

        transform = SimilarityTransform(
            rotation=rotation,
            translation=np.zeros(3, dtype=np.float64),
            scale=1.0,
        )
        return self._apply_frame_transform(transform)

    def grounded(
        self,
        mode: Literal["lowest_point", "pooled_1st_percentile"] = "lowest_point",
        *,
        lowest_point_height_m: float = 0.0,
    ) -> "CaptureVolume":
        """Move the reconstruction so a selected low point has the requested height.

        Use ``mode="lowest_point"`` when the lowest 3D point is reliable. This
        is the default. Use ``mode="pooled_1st_percentile"`` when one or more
        bad points appear below the real floor. This mode sorts all WorldPoints
        rows by Z and selects the lower 1st-percentile point. It can ignore a
        real floor contact when only a few rows contain it.

        Both modes place the selected point at ``lowest_point_height_m``. They
        also place the XY origin below the lowest posed camera ID. Call this
        method after ``oriented()`` so Z is vertical. Rotation and scale do not
        change.

        Args:
            mode: How to select the vertical anchor.
            lowest_point_height_m: Height of the selected point above Z=0, in
                meters. For example, use 0.02 when you know that the selected
                point is 2 cm above the desired floor. Defaults to 0.0.

        Returns:
            A new CaptureVolume with the translated coordinate system.

        Raises:
            ValueError: If ``mode`` is not one of the two supported values.
        """
        if mode == "lowest_point":
            selected_z = float(self.world_points.df["z_coord"].min())
        elif mode == "pooled_1st_percentile":
            selected_z = float(
                np.percentile(
                    self.world_points.df["z_coord"].to_numpy(),
                    1.0,
                    method="lower",
                )
            )
        else:
            raise ValueError(
                f"Unsupported grounding mode {mode!r}; expected 'lowest_point' or 'pooled_1st_percentile'."
            )

        anchor_center = self._camera_center(self._anchor_cam_id())

        return self.translate(
            x=-anchor_center[0],
            y=-anchor_center[1],
            z=-selected_z + lowest_point_height_m,
        )

    def centered(self) -> "CaptureVolume":
        """Translate so the XY origin is the centroid of posed camera centers.

        Z is untouched. Call after ``grounded()`` to keep the floor at Z=0
        while distributing cameras evenly around the origin.
        """
        centers = np.array([self._camera_center(cid) for cid in self.camera_array.posed_cameras])
        centroid_xy = centers[:, :2].mean(axis=0)

        return self.translate(x=-centroid_xy[0], y=-centroid_xy[1])


if __name__ == "__main__":
    from pathlib import Path
    from caliscope import __root__
    from caliscope.core.point_data import ImagePoints
    from caliscope.core.capture_volume import CaptureVolume
    from caliscope.cameras.camera_array import CameraArray

    # Load test data
    session_path = Path(__root__, "tests", "sessions", "larger_calibration_post_monocal")
    xy_path = session_path / "calibration" / "extrinsic" / "CHARUCO" / "xy_CHARUCO.csv"
    array_path = session_path / "camera_array.toml"

    image_points = ImagePoints.from_csv(xy_path)
    camera_array = CameraArray.from_toml(array_path)
    world_points = image_points.triangulate(camera_array)

    capture_volume = CaptureVolume(camera_array, image_points, world_points)

    # Inspect the reprojection report
    report = capture_volume.reprojection_report
