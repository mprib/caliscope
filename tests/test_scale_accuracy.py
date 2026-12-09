import pandas as pd
import numpy as np
import pytest
from scipy.spatial.distance import pdist

from caliscope.cameras.camera_array import CameraArray, CameraData
from caliscope.core import capture_volume as capture_volume_mod
from caliscope.core.capture_volume import CaptureVolume
from caliscope.core.constraints import ConstraintSet
from caliscope.core.point_data import STATIC_SYNC_INDEX, ImagePoints, WorldPoints
from caliscope.core.scale_accuracy import (
    FrameScaleError,
    VolumetricScaleReport,
    compute_depth_ratios,
    compute_frame_scale_error,
)


def make_frame_error(
    sync_index: int,
    object_id: int,
    sum_squared_errors_m2: float,
    sum_squared_relative_errors: float,
    n_distance_pairs: int = 1,
) -> FrameScaleError:
    return FrameScaleError(
        sync_index=sync_index,
        object_id=object_id,
        distance_rmse_mm=0.0,
        distance_mean_signed_error_mm=0.0,
        distance_max_error_mm=0.0,
        n_corners=3,
        n_distance_pairs=n_distance_pairs,
        n_cameras_contributing=2,
        sum_squared_errors_m2=sum_squared_errors_m2,
        sum_squared_relative_errors=sum_squared_relative_errors,
    )


def test_sum_squared_relative_errors_matches_normalization_identity():
    """sum_squared_relative_errors == sum_squared_errors_m2 / D_ref^2, D_ref = max nominal pairwise distance."""
    object_points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    world_points = object_points + np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.0]])

    fe = compute_frame_scale_error(
        world_points=world_points,
        object_points=object_points,
        sync_index=0,
        object_id=1,
        n_cameras_contributing=2,
    )

    D_ref = float(np.max(pdist(object_points)))
    expected_rel = fe.sum_squared_errors_m2 / (D_ref**2)
    assert fe.sum_squared_relative_errors == pytest.approx(expected_rel)


def test_pooled_relative_rmse_pct_pools_across_frames():
    fe1 = make_frame_error(0, 1, sum_squared_errors_m2=0.0, sum_squared_relative_errors=0.01, n_distance_pairs=2)
    fe2 = make_frame_error(1, 1, sum_squared_errors_m2=0.0, sum_squared_relative_errors=0.03, n_distance_pairs=2)
    report = VolumetricScaleReport(frame_errors=(fe1, fe2))

    expected = np.sqrt((0.01 + 0.03) / (2 + 2)) * 100
    assert report.pooled_relative_rmse_pct == pytest.approx(expected)


def test_pooled_relative_rmse_pct_empty_report():
    report = VolumetricScaleReport(frame_errors=())
    assert report.pooled_relative_rmse_pct == 0.0


def test_per_frame_relative_rmse_pct_excludes_static_sync_index():
    fe_moving = make_frame_error(5, 1, sum_squared_errors_m2=0.0, sum_squared_relative_errors=0.04, n_distance_pairs=1)
    fe_static = make_frame_error(
        STATIC_SYNC_INDEX, 2, sum_squared_errors_m2=0.0, sum_squared_relative_errors=0.09, n_distance_pairs=1
    )
    report = VolumetricScaleReport(frame_errors=(fe_moving, fe_static))

    result = report.per_frame_relative_rmse_pct
    assert 5 in result
    assert STATIC_SYNC_INDEX not in result
    assert result[5] == pytest.approx(np.sqrt(0.04 / 1) * 100)


def test_per_object_relative_rmse_pct_includes_static_objects():
    fe_moving = make_frame_error(0, 1, sum_squared_errors_m2=0.0, sum_squared_relative_errors=0.04, n_distance_pairs=1)
    fe_static = make_frame_error(
        STATIC_SYNC_INDEX, 2, sum_squared_errors_m2=0.0, sum_squared_relative_errors=0.09, n_distance_pairs=1
    )
    report = VolumetricScaleReport(frame_errors=(fe_moving, fe_static))

    result = report.per_object_relative_rmse_pct
    assert result.keys() == {1, 2}
    assert result[1] == pytest.approx(np.sqrt(0.04 / 1) * 100)
    assert result[2] == pytest.approx(np.sqrt(0.09 / 1) * 100)


def test_split_relative_rmse_pct_partitions_by_static_object_ids():
    fe_moving = make_frame_error(0, 1, sum_squared_errors_m2=0.0, sum_squared_relative_errors=0.04, n_distance_pairs=1)
    fe_static = make_frame_error(
        STATIC_SYNC_INDEX, 2, sum_squared_errors_m2=0.0, sum_squared_relative_errors=0.09, n_distance_pairs=1
    )
    report = VolumetricScaleReport(frame_errors=(fe_moving, fe_static), static_object_ids=frozenset({2}))

    moving_pct, static_pct = report.split_relative_rmse_pct
    assert moving_pct == pytest.approx(np.sqrt(0.04 / 1) * 100)
    assert static_pct == pytest.approx(np.sqrt(0.09 / 1) * 100)


def test_split_relative_rmse_pct_none_for_empty_side():
    fe_moving = make_frame_error(0, 1, sum_squared_errors_m2=0.0, sum_squared_relative_errors=0.04, n_distance_pairs=1)
    report = VolumetricScaleReport(frame_errors=(fe_moving,), static_object_ids=frozenset({99}))

    moving_pct, static_pct = report.split_relative_rmse_pct
    assert moving_pct == pytest.approx(np.sqrt(0.04 / 1) * 100)
    assert static_pct is None


def _make_posed_camera_array(cam_ids: list[int], unposed_cam_ids: list[int] | None = None) -> CameraArray:
    cameras: dict[int, CameraData] = {}
    for idx, cid in enumerate(cam_ids):
        cameras[cid] = CameraData(
            cam_id=cid,
            size=(640, 480),
            matrix=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
            distortions=np.zeros(5),
            rotation=np.eye(3),
            translation=np.array([float(idx) * 0.5, 0.0, 2.0]),
        )
    for cid in unposed_cam_ids or []:
        cameras[cid] = CameraData(cam_id=cid, size=(640, 480))
    return CameraArray(cameras)


def _reference_volumetric_scale_report(cv: CaptureVolume) -> VolumetricScaleReport:
    """Reference per-group loop using compute_frame_scale_error directly."""
    img_df = cv.image_points.df
    world_df = cv.world_points.df
    static_ids = cv.constraints.static_object_ids if cv.constraints else frozenset()
    img_with_obj = img_df[~img_df[["obj_loc_x", "obj_loc_y"]].isna().any(axis=1)]
    if img_with_obj.empty:
        return VolumetricScaleReport(frame_errors=(), static_object_ids=static_ids)

    frame_errors: list[FrameScaleError] = []
    for (sync_raw, obj_raw), img_group in img_with_obj.groupby(["sync_index", "object_id"]):
        sync_index = int(sync_raw)  # type: ignore[arg-type]
        object_id = int(obj_raw)  # type: ignore[arg-type]
        world_si = STATIC_SYNC_INDEX if object_id in static_ids else sync_index
        world_subset = world_df[(world_df["sync_index"] == world_si) & (world_df["object_id"] == object_id)]
        if world_subset.empty:
            continue

        obj_pts = img_group[["object_id", "keypoint_id", "obj_loc_x", "obj_loc_y", "obj_loc_z"]].drop_duplicates(
            subset=["object_id", "keypoint_id"]
        )
        merged = world_subset.merge(obj_pts, on=["object_id", "keypoint_id"], how="inner")
        if merged["obj_loc_z"].isna().all():
            merged = merged.copy()
            merged["obj_loc_z"] = 0.0
        merged = merged[~merged[["obj_loc_x", "obj_loc_y", "obj_loc_z"]].isna().any(axis=1)]
        if len(merged) < 3:
            continue

        w = merged[["x_coord", "y_coord", "z_coord"]].to_numpy(dtype=np.float64, na_value=np.nan)
        o = merged[["obj_loc_x", "obj_loc_y", "obj_loc_z"]].to_numpy(dtype=np.float64, na_value=np.nan)
        frame_errors.append(
            compute_frame_scale_error(
                world_points=w,
                object_points=o,
                sync_index=sync_index,
                object_id=object_id,
                n_cameras_contributing=int(img_group["cam_id"].nunique()),
            )
        )
    return VolumetricScaleReport(frame_errors=tuple(frame_errors), static_object_ids=static_ids)


def test_world_points_rejects_duplicate_keys():
    df = pd.DataFrame(
        [
            {
                "sync_index": 0,
                "object_id": 1,
                "keypoint_id": 0,
                "x_coord": 0.0,
                "y_coord": 0.0,
                "z_coord": 0.0,
                "frame_time": 0.0,
            },
            {
                "sync_index": 0,
                "object_id": 1,
                "keypoint_id": 0,
                "x_coord": 0.1,
                "y_coord": 0.0,
                "z_coord": 0.0,
                "frame_time": 0.0,
            },
        ]
    )
    with pytest.raises(ValueError, match="duplicate"):
        WorldPoints(df)


def test_volumetric_scale_report_matches_reference_across_moving_static_and_chunks(monkeypatch):
    """Batched single-kernel report matches reference on moving, static, rare-n, dropped, and chunked groups."""
    monkeypatch.setattr(capture_volume_mod, "_MAX_BATCH_PAIRS", 8)

    # Static marker (object_id=99) at STATIC_SYNC_INDEX, observed at frames 1 (4 corners) and 3 (3 corners).
    # Moving markers: object_id=1 across 5 frames (4 corners each -> forces chunking at _MAX_BATCH_PAIRS=8),
    # object_id=2 at frame 2 (5 corners), and object_id=3 at frame 1 (2 corners -> dropped < 3).
    square4 = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0], [0.0, 0.1, 0.0]])
    pent5 = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.2, 0.0], [0.0, 0.2, 0.0], [0.1, 0.1, 0.05]])

    world_rows = []
    img_rows = []

    def add_group(
        sync_index: int,
        object_id: int,
        pts: np.ndarray,
        scale: float,
        cam_ids: list[int],
        *,
        is_static: bool = False,
        obs_kps: list[int] | None = None,
    ):
        kps = list(range(len(pts))) if obs_kps is None else obs_kps
        if not is_static:
            for kp in range(len(pts)):
                p = pts[kp] * scale
                world_rows.append(
                    {
                        "sync_index": sync_index,
                        "object_id": object_id,
                        "keypoint_id": kp,
                        "x_coord": p[0],
                        "y_coord": p[1],
                        "z_coord": p[2],
                        "frame_time": float(sync_index),
                    }
                )
        for cam_id in cam_ids:
            for kp in kps:
                o = pts[kp]
                img_rows.append(
                    {
                        "sync_index": sync_index,
                        "cam_id": cam_id,
                        "object_id": object_id,
                        "keypoint_id": kp,
                        "img_loc_x": 100.0 + kp * 10.0,
                        "img_loc_y": 200.0 + kp * 5.0,
                        "obj_loc_x": o[0],
                        "obj_loc_y": o[1],
                        "obj_loc_z": o[2],
                    }
                )

    for kp, p in enumerate(square4 * 1.02):
        world_rows.append(
            {
                "sync_index": STATIC_SYNC_INDEX,
                "object_id": 99,
                "keypoint_id": kp,
                "x_coord": p[0],
                "y_coord": p[1],
                "z_coord": p[2],
                "frame_time": 0.0,
            }
        )

    add_group(0, 1, square4, 1.01, [0, 1])
    add_group(1, 1, square4, 0.99, [0, 1])
    add_group(1, 3, square4[:2], 1.00, [0, 1])  # < 3 corners -> dropped
    add_group(1, 99, square4, 1.02, [0, 1, 2], is_static=True, obs_kps=[0, 1, 2, 3])  # cam 2 is unposed
    add_group(2, 1, square4, 1.03, [0, 1])
    add_group(2, 2, pent5, 0.98, [0, 1])
    add_group(3, 99, square4, 1.02, [0, 1], is_static=True, obs_kps=[0, 1, 2])
    add_group(4, 1, square4, 1.005, [0, 1])
    add_group(5, 1, square4, 0.995, [0, 1])

    # Unposed cam 2 observing an unmatched corner of (0, 1)
    img_rows.append(
        {
            "sync_index": 0,
            "cam_id": 2,
            "object_id": 1,
            "keypoint_id": 999,
            "img_loc_x": 50.0,
            "img_loc_y": 60.0,
            "obj_loc_x": 0.5,
            "obj_loc_y": 0.5,
            "obj_loc_z": 0.0,
        }
    )

    constraints = ConstraintSet(distances=(), static_object_ids=frozenset({99}))
    cv = CaptureVolume(
        camera_array=_make_posed_camera_array([0, 1], unposed_cam_ids=[2]),
        image_points=ImagePoints(pd.DataFrame(img_rows)),
        world_points=WorldPoints(pd.DataFrame(world_rows)),
        constraints=constraints,
    )

    actual = cv.volumetric_scale_report
    expected = _reference_volumetric_scale_report(cv)

    assert cv.compute_volumetric_scale_accuracy() is actual
    assert actual.static_object_ids == frozenset({99})
    assert len(actual.frame_errors) == len(expected.frame_errors) == 8

    for a, e in zip(actual.frame_errors, expected.frame_errors):
        assert (a.sync_index, a.object_id, a.n_corners, a.n_distance_pairs, a.n_cameras_contributing) == (
            e.sync_index,
            e.object_id,
            e.n_corners,
            e.n_distance_pairs,
            e.n_cameras_contributing,
        )
        np.testing.assert_allclose(
            [
                a.distance_rmse_mm,
                a.distance_mean_signed_error_mm,
                a.distance_max_error_mm,
                a.sum_squared_errors_m2,
                a.sum_squared_relative_errors,
            ],
            [
                e.distance_rmse_mm,
                e.distance_mean_signed_error_mm,
                e.distance_max_error_mm,
                e.sum_squared_errors_m2,
                e.sum_squared_relative_errors,
            ],
            rtol=1e-12,
            atol=1e-12,
        )

    fe_0_1 = next(fe for fe in actual.frame_errors if fe.sync_index == 0 and fe.object_id == 1)
    assert fe_0_1.n_cameras_contributing == 3


def test_volumetric_scale_report_planar_nan_z_partial_nan_z_and_nullable_float64():
    """All-NaN z falls back to 0.0; partial-NaN z drops only the NaN-z rows; nullable Float64 works."""
    world_df = pd.DataFrame(
        [
            {
                "sync_index": 0,
                "object_id": 1,
                "keypoint_id": 0,
                "x_coord": 0.0,
                "y_coord": 0.0,
                "z_coord": 0.0,
                "frame_time": 0.0,
            },
            {
                "sync_index": 0,
                "object_id": 1,
                "keypoint_id": 1,
                "x_coord": 0.1,
                "y_coord": 0.0,
                "z_coord": 0.0,
                "frame_time": 0.0,
            },
            {
                "sync_index": 0,
                "object_id": 1,
                "keypoint_id": 2,
                "x_coord": 0.0,
                "y_coord": 0.1,
                "z_coord": 0.0,
                "frame_time": 0.0,
            },
            {
                "sync_index": 1,
                "object_id": 1,
                "keypoint_id": 0,
                "x_coord": 0.0,
                "y_coord": 0.0,
                "z_coord": 0.0,
                "frame_time": 1.0,
            },
            {
                "sync_index": 1,
                "object_id": 1,
                "keypoint_id": 1,
                "x_coord": 0.1,
                "y_coord": 0.0,
                "z_coord": 0.0,
                "frame_time": 1.0,
            },
            {
                "sync_index": 1,
                "object_id": 1,
                "keypoint_id": 2,
                "x_coord": 0.0,
                "y_coord": 0.1,
                "z_coord": 0.0,
                "frame_time": 1.0,
            },
            {
                "sync_index": 1,
                "object_id": 1,
                "keypoint_id": 3,
                "x_coord": 0.1,
                "y_coord": 0.1,
                "z_coord": 0.0,
                "frame_time": 1.0,
            },
        ]
    )
    img_rows = [
        {
            "sync_index": 0,
            "cam_id": 0,
            "object_id": 1,
            "keypoint_id": 0,
            "img_loc_x": 10.0,
            "img_loc_y": 10.0,
            "obj_loc_x": 0.0,
            "obj_loc_y": 0.0,
            "obj_loc_z": pd.NA,
        },
        {
            "sync_index": 0,
            "cam_id": 0,
            "object_id": 1,
            "keypoint_id": 1,
            "img_loc_x": 20.0,
            "img_loc_y": 10.0,
            "obj_loc_x": 0.1,
            "obj_loc_y": 0.0,
            "obj_loc_z": pd.NA,
        },
        {
            "sync_index": 0,
            "cam_id": 0,
            "object_id": 1,
            "keypoint_id": 2,
            "img_loc_x": 10.0,
            "img_loc_y": 20.0,
            "obj_loc_x": 0.0,
            "obj_loc_y": 0.1,
            "obj_loc_z": pd.NA,
        },
        {
            "sync_index": 1,
            "cam_id": 0,
            "object_id": 1,
            "keypoint_id": 0,
            "img_loc_x": 10.0,
            "img_loc_y": 10.0,
            "obj_loc_x": 0.0,
            "obj_loc_y": 0.0,
            "obj_loc_z": 0.0,
        },
        {
            "sync_index": 1,
            "cam_id": 0,
            "object_id": 1,
            "keypoint_id": 1,
            "img_loc_x": 20.0,
            "img_loc_y": 10.0,
            "obj_loc_x": 0.1,
            "obj_loc_y": 0.0,
            "obj_loc_z": 0.0,
        },
        {
            "sync_index": 1,
            "cam_id": 0,
            "object_id": 1,
            "keypoint_id": 2,
            "img_loc_x": 10.0,
            "img_loc_y": 20.0,
            "obj_loc_x": 0.0,
            "obj_loc_y": 0.1,
            "obj_loc_z": 0.0,
        },
        {
            "sync_index": 1,
            "cam_id": 0,
            "object_id": 1,
            "keypoint_id": 3,
            "img_loc_x": 20.0,
            "img_loc_y": 20.0,
            "obj_loc_x": 0.1,
            "obj_loc_y": 0.1,
            "obj_loc_z": pd.NA,
        },
    ]
    img_df = pd.DataFrame(img_rows)
    img_df["obj_loc_z"] = img_df["obj_loc_z"].astype("Float64")

    cv = CaptureVolume(
        camera_array=_make_posed_camera_array([0]),
        image_points=ImagePoints(img_df),
        world_points=WorldPoints(world_df),
    )
    report = cv.volumetric_scale_report
    assert [(fe.sync_index, fe.n_corners) for fe in report.frame_errors] == [(0, 3), (1, 3)]
    assert report.pooled_rmse_mm == pytest.approx(0.0, abs=1e-12)


def test_volumetric_scale_report_collapsed_reference_and_equal_error_tie_breaking():
    """Collapsed reference (D_ref == 0) yields 0 relative SSE and deterministic worst_frame tie-breaking."""
    world_df = pd.DataFrame(
        [
            {
                "sync_index": si,
                "object_id": 1,
                "keypoint_id": kp,
                "x_coord": x,
                "y_coord": y,
                "z_coord": 0.0,
                "frame_time": float(si),
            }
            for si in (0, 1)
            for kp, (x, y) in enumerate([(0.0, 0.0), (0.1, 0.0), (0.0, 0.1)])
        ]
    )
    img_df = pd.DataFrame(
        [
            {
                "sync_index": si,
                "cam_id": 0,
                "object_id": 1,
                "keypoint_id": kp,
                "img_loc_x": 10.0,
                "img_loc_y": 10.0,
                "obj_loc_x": 0.0,
                "obj_loc_y": 0.0,
                "obj_loc_z": 0.0,
            }
            for si in (0, 1)
            for kp in (0, 1, 2)
        ]
    )
    cv = CaptureVolume(
        camera_array=_make_posed_camera_array([0]),
        image_points=ImagePoints(img_df),
        world_points=WorldPoints(world_df),
    )
    report = cv.volumetric_scale_report
    assert len(report.frame_errors) == 2
    assert report.frame_errors[0].sum_squared_relative_errors == 0.0
    assert report.frame_errors[0].n_distance_pairs == 3
    assert report.worst_frame is not None
    assert report.worst_frame.sync_index == 0


def test_volumetric_scale_report_empty_join_preserves_static_object_ids():
    """All empty exits preserve static_object_ids consistently."""
    world_df = pd.DataFrame(
        [
            {
                "sync_index": STATIC_SYNC_INDEX,
                "object_id": 7,
                "keypoint_id": 0,
                "x_coord": 0.0,
                "y_coord": 0.0,
                "z_coord": 0.0,
                "frame_time": 0.0,
            },
        ]
    )
    img_df = pd.DataFrame(
        [
            {
                "sync_index": 0,
                "cam_id": 0,
                "object_id": 7,
                "keypoint_id": 0,
                "img_loc_x": 10.0,
                "img_loc_y": 10.0,
                "obj_loc_x": np.nan,
                "obj_loc_y": np.nan,
                "obj_loc_z": np.nan,
            },
        ]
    )
    constraints = ConstraintSet(distances=(), static_object_ids=frozenset({7}))
    cv = CaptureVolume(
        camera_array=_make_posed_camera_array([0]),
        image_points=ImagePoints(img_df),
        world_points=WorldPoints(world_df),
        constraints=constraints,
    )
    report = cv.volumetric_scale_report
    assert report.frame_errors == ()
    assert report.static_object_ids == frozenset({7})


def _make_depth_volume(
    world_rows: list[dict],
    *,
    unobserved_static_object_ids: set[int] | None = None,
) -> CaptureVolume:
    """Build a minimal CaptureVolume with a single camera at origin looking along +Z."""
    cam = CameraData(
        cam_id=0,
        size=(640, 480),
        matrix=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
        distortions=np.zeros(5),
        rotation=np.eye(3),
        translation=np.zeros(3),
    )
    excluded = unobserved_static_object_ids or set()
    static_ids = frozenset(r["object_id"] for r in world_rows if r["sync_index"] == STATIC_SYNC_INDEX)
    img_rows = [
        {
            "sync_index": 0 if r["sync_index"] == STATIC_SYNC_INDEX else r["sync_index"],
            "cam_id": 0,
            "object_id": r["object_id"],
            "keypoint_id": r["keypoint_id"],
            "img_loc_x": 320.0,
            "img_loc_y": 240.0,
            "obj_loc_x": np.nan,
            "obj_loc_y": np.nan,
            "obj_loc_z": np.nan,
        }
        for r in world_rows
        if not (r["sync_index"] == STATIC_SYNC_INDEX and r["object_id"] in excluded)
    ]
    constraints = ConstraintSet(distances=(), static_object_ids=static_ids) if static_ids else None
    return CaptureVolume(
        camera_array=CameraArray({0: cam}),
        image_points=ImagePoints(pd.DataFrame(img_rows)),
        world_points=WorldPoints(pd.DataFrame(world_rows)),
        constraints=constraints,
    )


def test_compute_depth_ratios_static_far_mobile_near_passes_gate():
    """Mobile markers at 3-4m plus a far static marker at 8m pass the 2.0 depth-ratio check."""
    from caliscope.core.calibrate_extrinsics import MIN_DEPTH_RATIO_FOR_INTRINSIC_REFINEMENT

    # 100 mobile points across 3.0..4.0m (moving-only ratio ~1.3 < 2.0)
    moving_rows = [
        {
            "sync_index": i,
            "object_id": 1,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 3.0 + (i / 99.0),
            "frame_time": float(i),
        }
        for i in range(100)
    ]
    # 4 corners of a single static marker on a far wall at 8.0m
    static_rows = [
        {
            "sync_index": STATIC_SYNC_INDEX,
            "object_id": 99,
            "keypoint_id": kp,
            "x_coord": 0.1 * (kp % 2),
            "y_coord": 0.1 * (kp // 2),
            "z_coord": 8.0,
            "frame_time": 0.0,
        }
        for kp in range(4)
    ]

    moving_only = compute_depth_ratios(_make_depth_volume(moving_rows))
    assert moving_only[0] < MIN_DEPTH_RATIO_FOR_INTRINSIC_REFINEMENT

    with_static = compute_depth_ratios(_make_depth_volume(moving_rows + static_rows))
    assert with_static[0] >= MIN_DEPTH_RATIO_FOR_INTRINSIC_REFINEMENT
    assert with_static[0] == pytest.approx(8.0 / np.percentile([r["z_coord"] for r in moving_rows], 5))


def test_compute_depth_ratios_moving_outlier_trimmed_while_static_preserved():
    """Moving points still use p95/p5 to resist outliers even when static markers are present."""
    moving_rows = [
        {
            "sync_index": i,
            "object_id": 1,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 3.5,
            "frame_time": float(i),
        }
        for i in range(99)
    ]
    # Single noisy moving outlier at 50m
    moving_rows.append(
        {
            "sync_index": 99,
            "object_id": 1,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 50.0,
            "frame_time": 99.0,
        }
    )
    static_rows = [
        {
            "sync_index": STATIC_SYNC_INDEX,
            "object_id": 99,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 4.0,
            "frame_time": 0.0,
        }
    ]
    ratios = compute_depth_ratios(_make_depth_volume(moving_rows + static_rows))
    assert ratios[0] == pytest.approx(4.0 / 3.5)


def test_compute_depth_ratios_static_only_and_too_few_points():
    """Static-only scenes compute max/min; fewer than 2 positive depths returns NaN."""
    static_two = [
        {
            "sync_index": STATIC_SYNC_INDEX,
            "object_id": 99,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 2.0,
            "frame_time": 0.0,
        },
        {
            "sync_index": STATIC_SYNC_INDEX,
            "object_id": 99,
            "keypoint_id": 1,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 6.0,
            "frame_time": 0.0,
        },
    ]
    assert compute_depth_ratios(_make_depth_volume(static_two))[0] == pytest.approx(3.0)

    one_positive_one_behind = [
        {
            "sync_index": STATIC_SYNC_INDEX,
            "object_id": 99,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 2.0,
            "frame_time": 0.0,
        },
        {
            "sync_index": STATIC_SYNC_INDEX,
            "object_id": 99,
            "keypoint_id": 1,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": -1.0,
            "frame_time": 0.0,
        },
    ]
    assert np.isnan(compute_depth_ratios(_make_depth_volume(one_positive_one_behind))[0])


def test_compute_depth_ratios_ignores_unobserved_static_marker():
    """A static marker not observed by a camera cannot falsely inflate that camera's ratio."""
    moving_rows = [
        {
            "sync_index": i,
            "object_id": 1,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 3.0 + (i / 99.0),
            "frame_time": float(i),
        }
        for i in range(100)
    ]
    # Static marker barely in front of cam 0 (z=0.05m), but unobserved by cam 0.
    unobserved_static = [
        {
            "sync_index": STATIC_SYNC_INDEX,
            "object_id": 77,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 0.05,
            "frame_time": 0.0,
        }
    ]
    baseline = compute_depth_ratios(_make_depth_volume(moving_rows))[0]
    with_unobserved = compute_depth_ratios(
        _make_depth_volume(moving_rows + unobserved_static, unobserved_static_object_ids={77})
    )[0]
    assert with_unobserved == pytest.approx(baseline)


def test_compute_depth_ratios_ignores_non_finite_depths():
    """Non-finite depths (inf) are excluded before counting or taking extrema."""
    rows = [
        {
            "sync_index": 0,
            "object_id": 1,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 3.0,
            "frame_time": 0.0,
        },
        {
            "sync_index": 1,
            "object_id": 1,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": 3.6,
            "frame_time": 1.0,
        },
        {
            "sync_index": STATIC_SYNC_INDEX,
            "object_id": 99,
            "keypoint_id": 0,
            "x_coord": 0.0,
            "y_coord": 0.0,
            "z_coord": float("inf"),
            "frame_time": 0.0,
        },
    ]
    ratio = compute_depth_ratios(_make_depth_volume(rows))[0]
    assert np.isfinite(ratio)
    assert ratio < 2.0
