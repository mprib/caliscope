"""Tests for internal SynchronizedTimestamps alignment engine."""

from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from caliscope.core.frame_timestamps import FrameTimestamps
from caliscope.core.workspace_paths import VideoSet
from caliscope.recording.synchronized_timestamps import SynchronizedTimestamps

# ---------------------------------------------------------------------------
# Test sessions
# ---------------------------------------------------------------------------

SESSION_4CAM = Path("tests/sessions/4_cam_recording")
EXTRINSIC_DIR = SESSION_4CAM / "calibration" / "extrinsic"
RECORDING_DIR_1 = SESSION_4CAM / "recordings" / "recording_1"
SESSION_2CAM = Path("tests/sessions/charuco_calibration_2_cam")
EXTRINSIC_2CAM = SESSION_2CAM / "calibration" / "extrinsic"


# ---------------------------------------------------------------------------
# Wrapping FrameTimestamps.from_csv
# ---------------------------------------------------------------------------


class TestFromCsv:
    """Alignment over FrameTimestamps loaded from timestamps.csv."""

    @pytest.mark.parametrize(
        "recording_dir",
        [
            EXTRINSIC_DIR,
            EXTRINSIC_2CAM,
            RECORDING_DIR_1,
        ],
    )
    def test_loads_from_csv(self, recording_dir: Path):
        """Verify construction from CSV produces valid sync indices and cam_ids."""
        synced = SynchronizedTimestamps(FrameTimestamps.from_csv(recording_dir / "timestamps.csv"))

        assert len(synced.sync_indices) > 0
        assert synced.sync_indices == sorted(synced.sync_indices)
        assert len(synced.cam_ids) > 0

    def test_sync_index_column_ignored(self):
        """The CSV's sync_index column is ignored: mapping is recomputed from 0."""
        synced = SynchronizedTimestamps(FrameTimestamps.from_csv(EXTRINSIC_DIR / "timestamps.csv"))
        assert synced.sync_indices[0] == 0

    def test_frame_for_returns_frame_index(self):
        """frame_for returns a non-None int for a known sync_index and cam_id."""
        synced = SynchronizedTimestamps(FrameTimestamps.from_csv(EXTRINSIC_DIR / "timestamps.csv"))
        first_sync = synced.sync_indices[0]

        for cam_id in synced.cam_ids:
            result = synced.frame_for(first_sync, cam_id)
            assert result is not None
            assert isinstance(result, int)
            assert result >= 0


# ---------------------------------------------------------------------------
# Sync algorithm correctness
# ---------------------------------------------------------------------------


class TestSyncAlgorithm:
    """Verify the greedy sync algorithm produces correct results."""

    @pytest.mark.parametrize(
        "recording_dir",
        [
            EXTRINSIC_DIR,
            EXTRINSIC_2CAM,
            RECORDING_DIR_1,
        ],
    )
    def test_batch_sync_matches_stored_sync_index(self, recording_dir: Path):
        """Verify batch algorithm reproduces existing sync_index groupings."""
        csv_path = recording_dir / "timestamps.csv"
        df = pd.read_csv(csv_path)

        synced = SynchronizedTimestamps(FrameTimestamps.from_csv(csv_path))

        stored_sync: dict[tuple[int, int], int] = {}
        for cam_id, group in df.groupby("cam_id"):
            sorted_group = group.sort_values("frame_time")
            for frame_idx, (_, row) in enumerate(sorted_group.iterrows()):
                stored_sync[(int(cam_id), frame_idx)] = int(row["sync_index"])

        min_stored_sync = int(df["sync_index"].min())

        for computed_sync_idx in synced.sync_indices:
            expected_stored_sync = computed_sync_idx + min_stored_sync

            for cam_id in synced.cam_ids:
                frame_idx = synced.frame_for(computed_sync_idx, cam_id)
                if frame_idx is None:
                    continue

                actual_stored_sync = stored_sync.get((cam_id, frame_idx))
                assert actual_stored_sync == expected_stored_sync, (
                    f"Mismatch: cam_id={cam_id}, frame_idx={frame_idx}: "
                    f"computed sync_idx={computed_sync_idx} (expected stored={expected_stored_sync}), "
                    f"actual stored={actual_stored_sync}"
                )

        all_computed = {
            (cam_id, synced.frame_for(si, cam_id))
            for si in synced.sync_indices
            for cam_id in synced.cam_ids
            if synced.frame_for(si, cam_id) is not None
        }
        all_stored = set(stored_sync.keys())

        assert not (all_stored - all_computed)
        assert not (all_computed - all_stored)

    def test_identity_mapping_for_equal_timestamps(self):
        """When all cameras share identical frame times, sync is identity."""
        frame_times = {i: float(i) / 30.0 for i in range(10)}
        ft = FrameTimestamps._from_mapping({0: frame_times, 1: frame_times, 2: frame_times})
        synced = SynchronizedTimestamps(ft)

        assert len(synced.sync_indices) == 10
        for si in synced.sync_indices:
            assert synced.frame_for(si, 0) == si
            assert synced.frame_for(si, 1) == si
            assert synced.frame_for(si, 2) == si

    def test_sparse_frame_indices_are_preserved(self):
        """_compute_sync_mapping emits actual frame_index keys rather than list cursors."""
        ft = FrameTimestamps._from_mapping(
            {
                0: {10: 0.0, 20: 0.1, 30: 0.2},
                1: {5: 0.0, 15: 0.1, 25: 0.2},
            }
        )
        synced = SynchronizedTimestamps(ft)

        assert synced.sync_indices == [0, 1, 2]
        assert [(synced.frame_for(si, 0), synced.frame_for(si, 1)) for si in synced.sync_indices] == [
            (10, 5),
            (20, 15),
            (30, 25),
        ]
        assert synced.time_for(0, 20) == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# from_video_set
# ---------------------------------------------------------------------------


class TestFromVideoSet:
    """Loading SynchronizedTimestamps from a resolved VideoSet."""

    def test_uses_csv_and_subsets_to_requested_cameras(self, tmp_path: Path):
        videos = {}
        for cam_id in (0, 1):
            dst = tmp_path / f"cam_{cam_id}.mp4"
            shutil.copy(EXTRINSIC_DIR / f"cam_{cam_id}.mp4", dst)
            videos[cam_id] = dst
        csv_path = tmp_path / "timestamps.csv"
        shutil.copy(EXTRINSIC_DIR / "timestamps.csv", csv_path)

        video_set = VideoSet(videos=videos, timestamps=csv_path)
        synced = SynchronizedTimestamps.from_video_set(video_set, [0, 1])

        assert synced.cam_ids == [0, 1]
        assert synced.sync_indices[0] == 0

    def test_raises_when_csv_missing_requested_camera(self, tmp_path: Path):
        videos = {}
        for cam_id in (0, 1):
            dst = tmp_path / f"cam_{cam_id}.mp4"
            dst.touch()
            videos[cam_id] = dst
        csv_path = tmp_path / "timestamps.csv"
        FrameTimestamps._from_mapping({0: [0.0, 0.1]}).to_csv(csv_path)

        video_set = VideoSet(videos=videos, timestamps=csv_path)
        with pytest.raises(ValueError, match="no entry for cameras \\[1\\]"):
            SynchronizedTimestamps.from_video_set(video_set, [0, 1])

    def test_raises_file_not_found_when_video_missing(self, tmp_path: Path):
        video_set = VideoSet(videos={0: tmp_path / "cam_0.mp4"}, timestamps=None)
        with pytest.raises(FileNotFoundError, match="cam_0"):
            SynchronizedTimestamps.from_video_set(video_set, [0])

    def test_raises_on_empty_cam_ids(self, tmp_path: Path):
        video_set = VideoSet(videos={}, timestamps=None)
        with pytest.raises(ValueError, match="No cam_ids"):
            SynchronizedTimestamps.from_video_set(video_set, [])

    def test_infers_frame_zero_constant_rate_without_writing_to_disk(self, tmp_path: Path):
        videos = {}
        for cam_id in range(4):
            dst = tmp_path / f"cam_{cam_id}.mp4"
            shutil.copy(EXTRINSIC_DIR / f"cam_{cam_id}.mp4", dst)
            videos[cam_id] = dst

        video_set = VideoSet(videos=videos, timestamps=None)
        synced = SynchronizedTimestamps.from_video_set(video_set, [0, 1, 2, 3])

        assert synced.cam_ids == [0, 1, 2, 3]
        assert len(synced.sync_indices) > 0
        assert not (tmp_path / "inferred_timestamps.csv").exists()

        from caliscope.recording.video_utils import read_video_properties

        for cam_id in synced.cam_ids:
            props = read_video_properties(videos[cam_id])
            last_idx = props["frame_count"] - 1
            assert synced.time_for(cam_id, last_idx) == pytest.approx(last_idx / props["fps"])


# ---------------------------------------------------------------------------
# mean_fps
# ---------------------------------------------------------------------------


class TestMeanFps:
    """mean_fps derives a playback rate and never returns 0/inf or raises."""

    def _synced(self, camera_frame_times: dict[int, dict[int, float]]) -> SynchronizedTimestamps:
        return SynchronizedTimestamps(FrameTimestamps._from_mapping(camera_frame_times))

    def test_derives_rate_from_span(self):
        """A 30 fps recording yields ~30."""
        times = {i: i / 30.0 for i in range(30)}
        synced = self._synced({0: times, 1: times})
        assert synced.mean_fps == pytest.approx(30.0)

    def test_single_frame_falls_back(self):
        """One frame per camera has no span; fall back rather than raise."""
        synced = self._synced({0: {0: 0.0}, 1: {0: 0.0}})
        assert synced.mean_fps == pytest.approx(30.0)


# ---------------------------------------------------------------------------
# Video-derived alignment behavior
# ---------------------------------------------------------------------------


def _anchor_videos(tmp_path: Path, properties: dict[int, tuple[int, float]]):
    """Create empty video paths and metadata keyed by path."""
    videos = {}
    by_path = {}
    for cam_id, (frame_count, fps) in properties.items():
        videos[cam_id] = tmp_path / f"cam_{cam_id}.mp4"
        videos[cam_id].touch()
        by_path[videos[cam_id]] = {"frame_count": frame_count, "fps": fps}
    return videos, by_path.__getitem__


def test_shared_first_frame_keeps_frame_numbers_and_leaves_extra_frames_at_end(tmp_path: Path):
    videos, properties = _anchor_videos(tmp_path, {0: (6, 200.0), 1: (4, 200.0)})

    with patch("caliscope.recording.video_utils.read_video_properties", properties):
        synced = SynchronizedTimestamps(FrameTimestamps.from_videos(videos))

    assert synced.sync_indices == list(range(6))
    assert [synced.frame_for(i, 0) for i in synced.sync_indices] == [0, 1, 2, 3, 4, 5]
    assert [synced.frame_for(i, 1) for i in synced.sync_indices] == [0, 1, 2, 3, None, None]
    assert synced.time_for(0, 5) == pytest.approx(0.025)


def test_anchors_can_differ_by_camera(tmp_path: Path):
    videos, properties = _anchor_videos(tmp_path, {0: (6, 100.0), 1: (6, 100.0)})

    with patch("caliscope.recording.video_utils.read_video_properties", properties):
        synced = SynchronizedTimestamps(FrameTimestamps.from_videos(videos, anchors={0: 2, 1: 0}))

    assert synced.time_for(0, 0) == pytest.approx(-0.02)
    pairs = [(synced.frame_for(i, 0), synced.frame_for(i, 1)) for i in synced.sync_indices]
    assert (2, 0) in pairs and (5, 3) in pairs


def test_fps_override_prevents_reported_rates_from_splitting_frames(tmp_path: Path):
    """Rates reported per file drift apart; one known rate keeps cameras together."""
    videos, properties = _anchor_videos(tmp_path, {0: (1500, 200.0), 1: (1500, 200.19)})

    with patch("caliscope.recording.video_utils.read_video_properties", properties):
        reported = SynchronizedTimestamps(FrameTimestamps.from_videos(videos))
        overridden = SynchronizedTimestamps(FrameTimestamps.from_videos(videos, fps=200))

    assert reported.time_for(1, 1499) != pytest.approx(reported.time_for(0, 1499))
    assert overridden.time_for(1, 1499) == pytest.approx(overridden.time_for(0, 1499))
    assert overridden.frame_for(1499, 0) == 1499
    assert overridden.frame_for(1499, 1) == 1499
