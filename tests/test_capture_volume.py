from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
import pandas as pd
import pytest
from caliscope import __root__
from caliscope.core.aruco_marker import ArucoMarker, ArucoMarkerSet, DistanceLink, MirrorPair
from caliscope.core.capture_volume import CaptureVolume
from caliscope.core.constraints import ConstraintSet
from caliscope.helper import copy_contents_to_clean_dest
from caliscope.repositories import CaptureVolumeRepository
from caliscope.core.point_data import ImagePoints, WorldPoints
from caliscope.cameras.camera_array import CameraArray
from caliscope.core.charuco import Charuco
from caliscope.synthetic import IDEAL, CalibrationObject, CameraSynthesizer, SyntheticScene, Trajectory

if TYPE_CHECKING:
    from conftest import CalibrationTestData

logger = logging.getLogger(__name__)

# Tolerance for RMSE comparison after save/load roundtrip
RMSE_TOLERANCE = 1e-6


def test_triangulation_consistency(tmp_path: Path):
    """Test that triangulation produces consistent 3D data."""
    version = "post_optimization"
    original_session_path = Path(__root__, "tests", "sessions", version)
    copy_contents_to_clean_dest(original_session_path, tmp_path)

    # Load data
    logger.info("Loading camera array...")
    camera_array = CameraArray.from_toml(tmp_path / "camera_array.toml")

    recording_path = Path(tmp_path, "calibration", "extrinsic")
    xy_data_path = Path(recording_path, "CHARUCO", "xy_CHARUCO.csv")
    image_points = ImagePoints.from_csv(xy_data_path)
    world_points_triangulated = image_points.triangulate(camera_array)

    # =========================================================================
    # VALIDATION: 3D point data structure
    # =========================================================================
    logger.info("=" * 50)
    logger.info("VALIDATING TRIANGULATION OUTPUT")
    logger.info("=" * 50)

    # Check 1: Basic structure
    n_world_points = len(world_points_triangulated.df)
    assert n_world_points > 0, "No world points produced"
    logger.info(f"✓ Produced {n_world_points} world points")

    # Check 2: All required columns present
    required_cols = ["sync_index", "object_id", "keypoint_id", "x_coord", "y_coord", "z_coord"]
    for col in required_cols:
        assert col in world_points_triangulated.df.columns, f"Missing required column: {col}"
    logger.info("✓ All required columns present")

    # Check 3: No NaN coordinates
    for axis in ["x_coord", "y_coord", "z_coord"]:
        assert not world_points_triangulated.df[axis].isna().any(), f"NaN values in {axis}"
    logger.info("✓ No NaN coordinates")

    # Check 4: Points are within reasonable range (calibration data should be ~1m scale)
    for axis in ["x_coord", "y_coord", "z_coord"]:
        coords = world_points_triangulated.df[axis]
        assert coords.abs().max() < 10.0, f"{axis} values out of expected range"
    logger.info("✓ Coordinates within expected range")

    logger.info("=" * 50)
    logger.info("ALL VALIDATION CHECKS PASSED!")
    logger.info("=" * 50)


def test_capture_volume(tmp_path: Path):
    """Test CaptureVolume implementation with optimized session data."""
    version = "post_optimization"
    original_session_path = Path(__root__, "tests", "sessions", version)
    copy_contents_to_clean_dest(original_session_path, tmp_path)

    # Load data
    logger.info("Loading camera array and charuco...")
    camera_array = CameraArray.from_toml(tmp_path / "camera_array.toml")
    Charuco.from_toml(tmp_path / "charuco.toml")

    # Load from CSV format (the canonical storage format)
    csv_dir = tmp_path / "calibration" / "extrinsic" / "CHARUCO"
    image_points = ImagePoints.from_csv(csv_dir / "xy_CHARUCO.csv")
    world_points = WorldPoints.from_csv(csv_dir / "xyz_CHARUCO.csv")

    logger.info(f"Loaded {len(image_points.df)} image observations from CSV")
    logger.info(f"Loaded {len(world_points.df)} world points from CSV")

    # Create CaptureVolume
    logger.info("Creating CaptureVolume...")
    capture_volume = CaptureVolume(
        camera_array=camera_array,
        image_points=image_points,
        world_points=world_points,
    )

    # Test 1: RMSE calculation
    logger.info("=" * 50)
    logger.info("TEST 1: RMSE Calculation")
    logger.info("=" * 50)
    error_report = capture_volume.reprojection_report
    original_rmse = error_report.overall_rmse

    logger.info(f"CaptureVolume RMSE: {original_rmse:.6f} pixels")
    assert original_rmse > 0, "RMSE should be positive"

    # Verify per-camera RMSE is available
    per_camera_rmse = error_report.by_camera
    assert len(per_camera_rmse) == len(camera_array.posed_cameras)
    logger.info("✓ RMSE calculation complete with per-camera breakdown")

    # Test 2: Save/load roundtrip
    logger.info("\n" + "=" * 50)
    logger.info("TEST 2: Save/Load Roundtrip")
    logger.info("=" * 50)
    capture_volume_dir = tmp_path / "test_capture_volume"
    capture_volume_dir.mkdir(exist_ok=True)

    repository = CaptureVolumeRepository(capture_volume_dir)
    logger.info(f"Saving capture volume to {capture_volume_dir}...")
    repository.save(capture_volume)

    logger.info("Loading capture volume back...")
    loaded = repository.load()

    # Verify data integrity
    assert len(loaded.image_points.df) == len(capture_volume.image_points.df), "Image point count mismatch after load"
    assert len(loaded.world_points.df) == len(capture_volume.world_points.df), "World point count mismatch after load"

    # Verify RMSE preserved
    loaded_rmse = loaded.reprojection_report.overall_rmse

    logger.info(f"Original RMSE: {original_rmse:.6f}")
    logger.info(f"Loaded RMSE: {loaded_rmse:.6f}")
    assert abs(loaded_rmse - original_rmse) < RMSE_TOLERANCE, (
        f"RMSE changed after save/load: {loaded_rmse} vs {original_rmse}"
    )

    logger.info("\n" + "=" * 50)
    logger.info("ALL TESTS PASSED!")
    logger.info("=" * 50)


def test_capture_volume_repository_round_trips_constraints(tmp_path: Path):
    """A ConstraintSet with both corner and centroid constraints must survive a
    full CaptureVolumeRepository save/load cycle unchanged.

    ConstraintSet.to_toml/from_toml round-trip fidelity is covered directly in
    test_constraints.py; this test proves the same fidelity holds through the
    repository's save/load path, which is what production code actually calls.
    """
    version = "post_optimization"
    original_session_path = Path(__root__, "tests", "sessions", version)
    copy_contents_to_clean_dest(original_session_path, tmp_path)

    camera_array = CameraArray.from_toml(tmp_path / "camera_array.toml")
    csv_dir = tmp_path / "calibration" / "extrinsic" / "CHARUCO"
    image_points = ImagePoints.from_csv(csv_dir / "xy_CHARUCO.csv")
    world_points = WorldPoints.from_csv(csv_dir / "xyz_CHARUCO.csv")

    markers = {
        0: ArucoMarker(0, 1.0),
        1: ArucoMarker(1, 1.0),
        4: ArucoMarker(4, 1.0, static=True),
        5: ArucoMarker(5, 1.0),
        6: ArucoMarker(6, 1.0),
    }
    center_link = DistanceLink(marker_a=0, marker_b=1, distance_m=0.512, sigma_m=0.005)
    mirror_pair = MirrorPair(marker_a=5, marker_b=6, anchor_corner_a=0, anchor_corner_b=2, thickness_m=0.0)
    marker_set = ArucoMarkerSet(
        dictionary=cv2.aruco.DICT_4X4_50,
        markers=markers,
        links=(center_link,),
        mirror_pairs=(mirror_pair,),
    )
    constraints = ConstraintSet.from_marker_set(marker_set)
    assert len(constraints.distances) > 0  # sanity: corner constraints present
    assert len(constraints.centroid_distances) == 1  # sanity: centroid constraint present
    assert len(constraints.point_remaps) == 4  # sanity: zero-thickness pair present

    capture_volume = CaptureVolume(
        camera_array=camera_array,
        image_points=image_points,
        world_points=world_points,
        constraints=constraints,
    )

    repository = CaptureVolumeRepository(tmp_path / "repo_constraints_round_trip")
    repository.save(capture_volume)
    loaded = repository.load()

    assert loaded.constraints == capture_volume.constraints


def test_align_bundle_to_charuco_board(larger_calibration_session_reduced: CalibrationTestData):
    """Test aligning a CaptureVolume to Charuco board coordinates."""
    # Setup: load a calibration session with Charuco data including obj_loc coordinates
    camera_array = larger_calibration_session_reduced.camera_array
    Charuco.from_toml(larger_calibration_session_reduced.session_path / "charuco.toml")
    image_points = larger_calibration_session_reduced.image_points

    # This session has obj_loc_x and obj_loc_y populated, but obj_loc_z may be missing (planar board)
    # Set obj_loc_z to 0.0 for planar board assumption
    df = image_points.df.copy()
    if df["obj_loc_z"].isna().all():
        logger.info("obj_loc_z is all NaN, assuming planar board with z=0")
        df["obj_loc_z"] = 0.0
    image_points = ImagePoints(df)

    # Verify we have valid object coordinates
    assert not image_points.df["obj_loc_x"].isna().any(), "obj_loc_x contains NaN values"
    assert not image_points.df["obj_loc_z"].isna().any(), "obj_loc_z contains NaN values"

    # Create initial capture volume (in arbitrary reconstruction units)
    world_points = image_points.triangulate(camera_array)
    capture_volume = CaptureVolume(camera_array, image_points, world_points)

    # Select a sync_index where board is well-visible (most detections)
    sync_index_counts = image_points.df["sync_index"].value_counts()
    sync_index = int(sync_index_counts.idxmax())  # idxmax returns int | str, but sync_index is always int
    logger.info(f"Using sync_index {sync_index} for alignment (has {sync_index_counts.max()} detections)")

    # Align to object
    aligned = capture_volume.align_to_object(sync_index)

    # Verification 1: RMSE should be preserved (geometrically identical)
    original_rmse = capture_volume.reprojection_report.overall_rmse
    aligned_rmse = aligned.reprojection_report.overall_rmse
    assert abs(original_rmse - aligned_rmse) < 1e-6, f"RMSE changed after alignment: {original_rmse} vs {aligned_rmse}"

    # Verification 2: Retriangulate with aligned cameras
    # The retriangulated points should match the aligned world points
    retriangulated_points = aligned.image_points.triangulate(aligned.camera_array)

    # Compare retriangulated vs aligned world points
    merged_points = pd.merge(
        retriangulated_points.df,
        aligned.world_points.df,
        on=["sync_index", "object_id", "keypoint_id"],
        suffixes=("_retri", "_aligned"),
    )

    # They should be very close (numerical differences only)
    for axis in ["x", "y", "z"]:
        diff = np.abs(merged_points[f"{axis}_coord_retri"] - merged_points[f"{axis}_coord_aligned"])
        max_diff = diff.max()
        # 1e-4 -> 0.1mm precision
        assert max_diff < 1e-4, f"Retriangulated points don't match aligned points for {axis} axis: max diff {max_diff}"

    # Verification 3: At alignment sync_index, points should match object coordinates
    aligned_world_at_sync = aligned.world_points.df[aligned.world_points.df["sync_index"] == sync_index]

    # Get object coordinates from image points
    img_at_sync = image_points.df[image_points.df["sync_index"] == sync_index]
    merged_at_sync = pd.merge(
        aligned_world_at_sync,
        img_at_sync[["object_id", "keypoint_id", "obj_loc_x", "obj_loc_y", "obj_loc_z"]],
        on=["object_id", "keypoint_id"],
    )

    # Check that aligned points match object coordinates (within tolerance for noise)
    for axis in ["x", "y", "z"]:
        coord_diff = np.abs(merged_at_sync[f"{axis}_coord"] - merged_at_sync[f"obj_loc_{axis}"])
        max_diff = coord_diff.max()
        # Allow 1cm tolerance for noise/reprojection errors
        assert max_diff < 0.01, (
            f"Aligned points don't match object coordinates for {axis} axis at sync_index {sync_index}: "
            f"max diff {max_diff}"
        )

    logger.info("✓ All alignment validations passed")


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_rotation_invariance(axis: Literal["x", "y", "z"], tmp_path: Path):
    """
    Tests that 4x90-degree rotations around any axis returns the capture volume to original state.

    Uses CaptureVolume's immutable rotation API.
    """
    # SETUP: Use optimized session with stable calibration
    source_session_path = Path(__root__, "tests", "sessions", "post_optimization")
    copy_contents_to_clean_dest(source_session_path, tmp_path)

    camera_array = CameraArray.from_toml(tmp_path / "camera_array.toml")

    # Load from CSV format
    csv_dir = tmp_path / "calibration" / "extrinsic" / "CHARUCO"
    image_points = ImagePoints.from_csv(csv_dir / "xy_CHARUCO.csv")
    world_points = WorldPoints.from_csv(csv_dir / "xyz_CHARUCO.csv")
    capture_volume = CaptureVolume(camera_array, image_points, world_points)

    # STORE INITIAL STATE
    initial_points = capture_volume.world_points.points.copy()
    initial_transforms = {
        cam_id: cam.transformation.copy() for cam_id, cam in capture_volume.camera_array.posed_cameras.items()
    }

    logger.info(f"Testing rotation invariance around {axis} axis")
    logger.info(f"Initial state: {len(initial_points)} points, {len(initial_transforms)} cameras")

    # EXECUTE & ASSERT: 4x90-degree rotations
    current = capture_volume
    for i in range(1, 5):
        logger.info(f"Applying rotation {i}/4 ({i * 90} degrees total)")

        # Rotate 90 degrees (immutable operation returns new capture volume)
        current = current.rotate(axis, 90.0)

        current_points = current.world_points.points
        current_transforms = {cam_id: cam.transformation for cam_id, cam in current.camera_array.posed_cameras.items()}

        if i < 4:
            # After 90, 180, 270 degrees: state should be DIFFERENT
            assert not np.allclose(initial_points, current_points, atol=1e-6), (
                f"Points should not match initial state after {i * 90} degrees"
            )

            for cam_id in initial_transforms:
                assert not np.allclose(initial_transforms[cam_id], current_transforms[cam_id], atol=1e-6), (
                    f"Camera {cam_id} transform should not match initial state after {i * 90} degrees"
                )

            logger.info(f"  ✓ State is different after {i * 90} degrees (as expected)")
        else:
            # After 360 degrees: state should RETURN to original
            points_match = np.allclose(initial_points, current_points, atol=1e-6)
            assert points_match, (
                f"Points should return to initial state after 360 degrees\n"
                f"Max difference: {np.max(np.abs(initial_points - current_points))}"
            )

            for cam_id in initial_transforms:
                transform_match = np.allclose(initial_transforms[cam_id], current_transforms[cam_id], atol=1e-6)
                assert transform_match, (
                    f"Camera {cam_id} transform should return to initial state after 360 degrees\n"
                    f"Max difference: {np.max(np.abs(initial_transforms[cam_id] - current_transforms[cam_id]))}"
                )

            logger.info("  ✓ State returned to initial after 360 degrees (rotation invariance confirmed)")

    logger.info(f"✓ Rotation invariance test passed for {axis} axis")


def test_bundle_filter(tmp_path: Path):
    """Test filtering workflow with CaptureVolume.

    Moved from test_optimization_unlinked.py during test consolidation.
    """
    # SETUP: Use post_optimization session with enough data for filtering
    version = "post_optimization"
    original_session_path = Path(__root__, "tests", "sessions", version)
    copy_contents_to_clean_dest(original_session_path, tmp_path)

    camera_array = CameraArray.from_toml(tmp_path / "camera_array.toml")

    # Load from CSV format
    csv_dir = tmp_path / "calibration" / "extrinsic" / "CHARUCO"
    image_points = ImagePoints.from_csv(csv_dir / "xy_CHARUCO.csv")
    world_points = WorldPoints.from_csv(csv_dir / "xyz_CHARUCO.csv")

    logger.info("Creating CaptureVolume from loaded data")
    capture_volume = CaptureVolume(camera_array, image_points, world_points)
    logger.info("CaptureVolume initialized")

    logger.info("Point counts BEFORE filtering:")
    logger.info(f"  3D points: {len(capture_volume.world_points.df)}")
    logger.info(f"  2D observations: {len(capture_volume.image_points.df)}")
    logger.info(f"  Cameras: {len(capture_volume.camera_array.posed_cameras)}")

    # Save initial state
    initial_repo = CaptureVolumeRepository(tmp_path / "initial")
    initial_repo.save(capture_volume)

    # Optimize
    optimized = capture_volume.optimize()
    optimized_repo = CaptureVolumeRepository(tmp_path / "post_optimization")
    optimized_repo.save(optimized)

    # Filter out worst 50% of points (percentile filtering)
    filtered_percentile = 50  # Keep best 50%
    logger.info(f"Filtering to keep best {filtered_percentile}% of points")
    filtered = optimized.filter_by_percentile_error(
        percentile=filtered_percentile, scope="per_camera", min_per_camera=10
    )
    filtered_repo = CaptureVolumeRepository(tmp_path / "post_filtering")
    filtered_repo.save(filtered)

    logger.info("Point counts AFTER filtering:")
    logger.info(f"  3D points: {len(filtered.world_points.df)}")
    logger.info(f"  2D observations: {len(filtered.image_points.df)}")
    logger.info(f"  Cameras: {len(filtered.camera_array.posed_cameras)}")

    # Re-optimize with filtered data
    reoptimized = filtered.optimize()
    reopt_repo = CaptureVolumeRepository(tmp_path / "post_filtering_then_optimizing")
    reopt_repo.save(reoptimized)

    # Verify RMSE improves through the filtering and re-optimization stages
    initial_rmse = capture_volume.reprojection_report.overall_rmse
    optimized_rmse = optimized.reprojection_report.overall_rmse
    filtered_rmse = filtered.reprojection_report.overall_rmse
    final_rmse = reoptimized.reprojection_report.overall_rmse

    logger.info(f"RMSE progression: {initial_rmse:.4f} → {optimized_rmse:.4f} → {filtered_rmse:.4f} → {final_rmse:.4f}")

    # Note: Initial optimization may not always improve RMSE when starting from
    # ground truth data, but filtering worst observations should always help
    assert filtered_rmse <= optimized_rmse, "Filtering should improve RMSE"
    assert final_rmse <= filtered_rmse, "Second optimization should improve or maintain RMSE"


# Noise-free projections through a distortion-free lens leave only float32 pixel
# rounding in undistort_points: under 1e-7 in normalized units, so well under
# 1 micrometre at the 2 m ring radius. 10 micrometres leaves margin for the
# triangulation geometry.
GROUND_TRUTH_TRIANGULATION_TOLERANCE_M = 1e-5


def test_from_points_and_extrinsics_reproduces_ground_truth_world_points():
    scene = SyntheticScene.single(
        camera_array=CameraSynthesizer().add_ring(n=4, radius=2.0, height=0.5, lens=IDEAL).build(),
        calibration_object=CalibrationObject.planar_grid(rows=5, cols=7, spacing=0.05),
        trajectory=Trajectory.orbital(n_frames=20, radius=0.2, arc_extent_deg=360.0, tumble_rate=1.0),
        pixel_noise_sigma=0.0,
    )
    image_points = scene.image_points_perfect

    volume = CaptureVolume.from_points_and_extrinsics(image_points, scene.camera_array)

    keys = ["sync_index", "object_id", "keypoint_id"]
    views = image_points.df.groupby(keys)["cam_id"].nunique()
    expected_keys = set(views[views >= 2].index)
    reconstructed = volume.world_points.df
    assert set(reconstructed[keys].itertuples(index=False, name=None)) == expected_keys

    merged = reconstructed.merge(scene.world_points.df, on=keys, suffixes=("", "_true"))
    assert len(merged) == len(reconstructed)
    error = (
        merged[["x_coord", "y_coord", "z_coord"]].to_numpy()
        - merged[["x_coord_true", "y_coord_true", "z_coord_true"]].to_numpy()
    )
    assert np.abs(error).max() < GROUND_TRUTH_TRIANGULATION_TOLERANCE_M


def _make_synthetic_capture_volume(*, fisheye: bool = False) -> CaptureVolume:
    from copy import deepcopy

    scene = SyntheticScene.single(
        camera_array=CameraSynthesizer().add_ring(n=3, radius=2.0, height=0.5, lens=IDEAL).build(),
        calibration_object=CalibrationObject.planar_grid(rows=3, cols=4, spacing=0.05),
        trajectory=Trajectory.orbital(n_frames=6, radius=0.2, arc_extent_deg=90.0, tumble_rate=1.0),
        pixel_noise_sigma=0.2,
    )
    camera_array = deepcopy(scene.camera_array)
    if fisheye:
        for cam in camera_array.cameras.values():
            cam.fisheye = True
            cam.distortions = np.array([-0.05, 0.01, -0.002, 0.0005], dtype=np.float64)
    return CaptureVolume(
        camera_array=camera_array,
        image_points=scene.image_points_noisy,
        world_points=scene.world_points,
    )


def test_point_data_n_rows_truthiness_and_has_object_at():
    empty_wp = WorldPoints(
        pd.DataFrame(columns=["sync_index", "object_id", "keypoint_id", "x_coord", "y_coord", "z_coord", "frame_time"])
    )
    # Empty WorldPoints must remain truthy (no __len__ override)
    assert bool(empty_wp) is True
    assert empty_wp.n_rows == 0
    assert empty_wp.has_object_at(0, 0) is False

    wp = WorldPoints(
        pd.DataFrame(
            [
                {
                    "sync_index": 5,
                    "object_id": 2,
                    "keypoint_id": 0,
                    "x_coord": 0.0,
                    "y_coord": 0.0,
                    "z_coord": 1.0,
                    "frame_time": 0.0,
                },
            ]
        )
    )
    assert wp.n_rows == 1
    assert wp.has_object_at(2, 5) is True
    assert wp.has_object_at(2, 6) is False
    assert wp.has_object_at(3, 5) is False

    ip = ImagePoints(
        pd.DataFrame(
            [
                {"sync_index": 5, "cam_id": 0, "object_id": 2, "keypoint_id": 0, "img_loc_x": 10.0, "img_loc_y": 20.0},
            ]
        )
    )
    assert ip.n_rows == 1


@pytest.mark.parametrize("index_labels", [[2, 0, 1], [12, 13, 14]])
def test_img_to_obj_map_uses_positional_world_indices_on_non_default_index(index_labels: list[int]):
    """Non-default world_df.index labels map to exact 0-based positional indices."""
    from caliscope.core.point_data import STATIC_SYNC_INDEX

    world_df = pd.DataFrame(
        [
            {
                "sync_index": 0,
                "object_id": 1,
                "keypoint_id": 0,
                "x_coord": 0.0,
                "y_coord": 0.0,
                "z_coord": 1.0,
                "frame_time": 0.0,
            },
            {
                "sync_index": 0,
                "object_id": 1,
                "keypoint_id": 1,
                "x_coord": 0.1,
                "y_coord": 0.0,
                "z_coord": 1.0,
                "frame_time": 0.0,
            },
            {
                "sync_index": STATIC_SYNC_INDEX,
                "object_id": 9,
                "keypoint_id": 0,
                "x_coord": 0.2,
                "y_coord": 0.0,
                "z_coord": 1.0,
                "frame_time": 0.0,
            },
        ],
        index=index_labels,
    )
    img_df = pd.DataFrame(
        [
            {"sync_index": 0, "cam_id": 0, "object_id": 1, "keypoint_id": 0, "img_loc_x": 10.0, "img_loc_y": 10.0},
            {"sync_index": 0, "cam_id": 0, "object_id": 1, "keypoint_id": 1, "img_loc_x": 20.0, "img_loc_y": 10.0},
            {"sync_index": 5, "cam_id": 0, "object_id": 9, "keypoint_id": 0, "img_loc_x": 30.0, "img_loc_y": 10.0},
            {"sync_index": 0, "cam_id": 0, "object_id": 1, "keypoint_id": 99, "img_loc_x": 40.0, "img_loc_y": 10.0},
        ]
    )
    constraints = ConstraintSet(distances=(), static_object_ids=frozenset({9}))
    cam_array = CameraSynthesizer().add_ring(n=2, radius=2.0, height=0.5, lens=IDEAL).build()
    cv = CaptureVolume(
        camera_array=cam_array,
        image_points=ImagePoints(img_df),
        world_points=WorldPoints(world_df),
        constraints=constraints,
    )
    np.testing.assert_array_equal(cv.img_to_obj_map, np.array([0, 1, 2, -1], dtype=np.int32))
    assert cv.img_to_obj_map.flags.writeable is False


def test_dataclasses_replace_recomputes_img_to_obj_map():
    from dataclasses import replace

    cv = _make_synthetic_capture_volume()
    reordered_wp = WorldPoints(cv.world_points.df.iloc[::-1].reset_index(drop=True))
    replaced = replace(cv, world_points=reordered_wp)
    n_world = reordered_wp.n_rows
    expected = np.where(cv.img_to_obj_map >= 0, (n_world - 1) - cv.img_to_obj_map, -1)
    np.testing.assert_array_equal(replaced.img_to_obj_map, expected)
    assert replaced.img_to_obj_map.flags.writeable is False


@pytest.mark.parametrize("fisheye", [False, True])
def test_frame_transforms_carry_invariant_reports_and_match_fresh_reprojection(fisheye: bool):
    """Frame transforms carry cached reports by identity and match cold recomputation."""
    from caliscope.core.scale_cues import CameraDistance

    cv = _make_synthetic_capture_volume(fisheye=fisheye)
    # Warm both caches
    orig_reproj = cv.reprojection_report
    orig_scale = cv.volumetric_scale_report

    cam_ids = sorted(cv.camera_array.posed_cameras.keys())
    up_map = {cid: np.array([0.0, -1.0, 0.0]) for cid in cam_ids}
    first_sync = int(cv.unique_sync_indices[0])

    rigid_variants = [
        cv.rotate("z", 90.0),
        cv.translate(x=1.5, y=-0.5, z=0.25),
        cv.align_to_object(sync_index=first_sync, object_id=0),
        cv.oriented(up_map),
    ]
    for transformed in rigid_variants:
        assert transformed.reprojection_report is orig_reproj
        assert transformed.volumetric_scale_report is orig_scale
        assert transformed.img_to_obj_map.flags.writeable is False

        # Non-tautological check: build cold CaptureVolume and verify reprojection + scale parity
        fresh = CaptureVolume(
            camera_array=transformed.camera_array,
            image_points=transformed.image_points,
            world_points=transformed.world_points,
            constraints=transformed.constraints,
        )
        np.testing.assert_array_equal(transformed.img_to_obj_map, fresh.img_to_obj_map)
        np.testing.assert_allclose(
            fresh.reprojection_report.raw_errors["error_x"].to_numpy(),
            orig_reproj.raw_errors["error_x"].to_numpy(),
            atol=1e-4,
        )
        np.testing.assert_allclose(
            fresh.reprojection_report.raw_errors["error_y"].to_numpy(),
            orig_reproj.raw_errors["error_y"].to_numpy(),
            atol=1e-4,
        )
        assert fresh.volumetric_scale_report.pooled_rmse_mm == pytest.approx(orig_scale.pooled_rmse_mm, abs=1e-9)

    # Non-rigid similarity transform (scaled): carries reprojection_report, invalidates volumetric_scale_report
    scaled = cv.scaled(CameraDistance(cam_a=cam_ids[0], cam_b=cam_ids[1], meters=5.0))
    assert scaled.reprojection_report is orig_reproj
    assert scaled.volumetric_scale_report is not orig_scale
    fresh_scaled = CaptureVolume(
        camera_array=scaled.camera_array,
        image_points=scaled.image_points,
        world_points=scaled.world_points,
        constraints=scaled.constraints,
    )
    np.testing.assert_allclose(
        fresh_scaled.reprojection_report.raw_errors["euclidean_error"].to_numpy(),
        orig_reproj.raw_errors["euclidean_error"].to_numpy(),
        atol=1e-4,
    )


if __name__ == "__main__":
    import sys

    # Add tests directory to path for conftest import
    sys.path.insert(0, str(Path(__file__).parent))

    from caliscope.logger import setup_logging
    from conftest import _load_calibration_data, FAST_SUBSAMPLE_STRIDE

    setup_logging()

    # Create debug directory
    debug_dir = Path(__file__).parent / "debug"
    debug_dir.mkdir(exist_ok=True)

    # Run tests that use simple tmp_path pattern
    test_capture_volume(debug_dir)
    test_triangulation_consistency(debug_dir)

    # Run test that uses CalibrationTestData fixture
    calibration_data = _load_calibration_data(debug_dir / "align_test", FAST_SUBSAMPLE_STRIDE)
    test_align_bundle_to_charuco_board(calibration_data)
