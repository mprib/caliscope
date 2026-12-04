"""Unit tests for PlaybackViewModel's contiguous NumPy representation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from caliscope.cameras.camera_array import CameraArray
from caliscope.core.point_data import STATIC_SYNC_INDEX, WorldPoints
from caliscope.gui.geometry.wireframe import WireframeSegment
from caliscope.gui.view_models.playback_view_model import PlaybackViewModel


def _wp(rows: list[dict]) -> WorldPoints:
    if not rows:
        return WorldPoints(
            pd.DataFrame(
                columns=["sync_index", "object_id", "keypoint_id", "x_coord", "y_coord", "z_coord", "frame_time"]
            )
        )
    df = pd.DataFrame(rows)
    if "frame_time" not in df.columns:
        df["frame_time"] = 0.0
    return WorldPoints(df)


def test_camera_only_mode():
    vm = PlaybackViewModel.from_camera_array_only(CameraArray({}))
    assert vm.has_points is False
    assert vm.n_points == 0
    assert len(vm.valid_sync_indices) == 0
    assert vm.valid_sync_indices.flags.writeable is False
    geom = vm.get_frame_geometry(0)
    assert geom.points.shape == (0, 3)
    assert geom.points.dtype == np.float32


def test_empty_world_points_preserves_has_points_true():
    vm = PlaybackViewModel(CameraArray({}), _wp([]))
    assert vm.has_points is True
    assert vm.n_points == 0
    assert len(vm.valid_sync_indices) == 0
    assert vm.valid_sync_indices.flags.writeable is False
    geom = vm.get_frame_geometry(0)
    assert geom.points.shape == (0, 3)
    assert geom.points.dtype == np.float32


def test_static_only_world_points():
    wp = _wp(
        [
            {
                "sync_index": STATIC_SYNC_INDEX,
                "object_id": 5,
                "keypoint_id": 0,
                "x_coord": 1.0,
                "y_coord": 2.0,
                "z_coord": 3.0,
            },
            {
                "sync_index": STATIC_SYNC_INDEX,
                "object_id": 5,
                "keypoint_id": 1,
                "x_coord": 4.0,
                "y_coord": 5.0,
                "z_coord": 6.0,
            },
        ]
    )
    vm = PlaybackViewModel(CameraArray({}), wp)
    assert vm.has_points is True
    assert vm.n_points == 2
    assert len(vm.valid_sync_indices) == 0
    assert vm.valid_sync_indices.flags.writeable is False

    # Static points appear both on STATIC_SYNC_INDEX and on absent dynamic frames
    for si in (STATIC_SYNC_INDEX, 0, 42):
        geom = vm.get_frame_geometry(si)
        np.testing.assert_allclose(geom.points, np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))


def test_unsorted_dynamic_frames_wireframe_and_static_overlay_precedence():
    """Unsorted input is sorted by sync_index, wireframe indices follow canonical sort, and static overlays dynamic."""
    wp = _wp(
        [
            # Deliberately unsorted sync_index (10 before 2) and object/keypoint order
            {"sync_index": 10, "object_id": 0, "keypoint_id": 2, "x_coord": 2.0, "y_coord": 0.0, "z_coord": 0.0},
            {"sync_index": 2, "object_id": 0, "keypoint_id": 1, "x_coord": 1.0, "y_coord": 0.0, "z_coord": 0.0},
            {"sync_index": 2, "object_id": 0, "keypoint_id": 2, "x_coord": 9.0, "y_coord": 9.0, "z_coord": 9.0},
            # Static point sharing key (0, 2) must take precedence over dynamic (0, 2)
            {
                "sync_index": STATIC_SYNC_INDEX,
                "object_id": 0,
                "keypoint_id": 2,
                "x_coord": -5.0,
                "y_coord": -6.0,
                "z_coord": -7.0,
            },
        ]
    )
    segments = [WireframeSegment(name="seg", point_a_id=1, point_b_id=2, color_rgb=(255, 0, 0))]
    vm = PlaybackViewModel(CameraArray({}), wp, wireframe_segments=segments)

    assert vm.all_point_keys == [(0, 1), (0, 2)]
    np.testing.assert_array_equal(vm.valid_sync_indices, np.array([2, 10], dtype=np.int64))
    assert vm.valid_sync_indices.flags.writeable is False
    np.testing.assert_array_equal(vm.get_static_wireframe_data(), np.array([[0, 1]], dtype=np.int32))

    # Frame 2: dynamic (0, 1) present, static (0, 2) overrides dynamic (0, 2)
    g2 = vm.get_frame_geometry(2)
    np.testing.assert_allclose(g2.points[0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(g2.points[1], [-5.0, -6.0, -7.0])

    # Frame 10: (0, 1) absent (NaN), static (0, 2) present
    g10 = vm.get_frame_geometry(10)
    assert np.all(np.isnan(g10.points[0]))
    np.testing.assert_allclose(g10.points[1], [-5.0, -6.0, -7.0])

    # Absent frame 5: dynamic NaN, static still present
    g5 = vm.get_frame_geometry(5)
    assert np.all(np.isnan(g5.points[0]))
    np.testing.assert_allclose(g5.points[1], [-5.0, -6.0, -7.0])


@pytest.mark.parametrize(
    "keys",
    [
        [(-5, -1), (-5, 0), (1, 10)],
        [(0, (1 << 33) + 7), ((1 << 32) + 3, 1), (-100, (1 << 34))],
    ],
)
def test_signed_64bit_object_and_keypoint_ids(keys: list[tuple[int, int]]):
    """Negative and >32-bit object/keypoint IDs sort and index cleanly."""
    rows = [
        {
            "sync_index": 0,
            "object_id": oid,
            "keypoint_id": kid,
            "x_coord": float(i),
            "y_coord": float(i + 1),
            "z_coord": float(i + 2),
        }
        for i, (oid, kid) in enumerate(reversed(keys))
    ]
    vm = PlaybackViewModel(CameraArray({}), _wp(rows))
    assert vm.all_point_keys == sorted(keys)
    geom = vm.get_frame_geometry(0)
    for oid, kid in keys:
        idx = vm.id_to_index[(oid, kid)]
        assert not np.any(np.isnan(geom.points[idx]))
