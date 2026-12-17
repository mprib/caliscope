"""Unit tests for FrameTimestamps and resolve_frame_timestamps."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from caliscope.api import FrameTimestamps
from caliscope.core.frame_timestamps import _validate_cam_id, resolve_frame_timestamps
from caliscope.reporting import RichProgressBar

LEGACY_CHARUCO_CSV = Path("tests/sessions/charuco_calibration/calibration/extrinsic/timestamps.csv")


def _fake_videos(tmp_path: Path, properties: dict[int, tuple[int, float]]):
    videos: dict[int, Path] = {}
    by_path: dict[Path, dict[str, int | float]] = {}
    for cam_id, (frame_count, fps) in properties.items():
        path = tmp_path / f"cam_{cam_id}.mp4"
        path.touch()
        videos[cam_id] = path
        by_path[path] = {"frame_count": frame_count, "fps": fps}
    return videos, by_path.__getitem__


class TestValidationAndInvariants:
    def test_validate_cam_id_accepts_integers(self):
        assert _validate_cam_id(0) == 0
        assert _validate_cam_id(np.int64(7)) == 7
        assert type(_validate_cam_id(np.int64(7))) is int

    @pytest.mark.parametrize("bad_id", [True, False, np.bool_(True), 1.0, "0", None])
    def test_validate_cam_id_rejects_non_integers_and_booleans(self, bad_id):
        with pytest.raises(ValueError, match="cam_id must be an integer"):
            _validate_cam_id(bad_id)

    def test_immutability_repr_and_non_hashability(self):
        ts = FrameTimestamps._from_mapping({2: [0.0, 0.1], 0: [0.0, 0.1, 0.2]})

        assert ts.cam_ids == (0, 2)
        assert ts.time_for(0, 2) == 0.2
        assert repr(ts) == "FrameTimestamps(cam_ids=(0, 2), frame_counts={0: 3, 2: 2})"
        assert not isinstance(ts, Hashable)
        with pytest.raises(TypeError):
            hash(ts)
        with pytest.raises(FrozenInstanceError):
            ts._camera_times = {}  # type: ignore[misc]
        with pytest.raises(TypeError):
            ts.frame_times_for(0)[0] = 9.9  # type: ignore[index]

    def test_rejects_empty_and_invalid_entries(self):
        with pytest.raises(ValueError, match="at least one camera"):
            FrameTimestamps({})
        with pytest.raises(ValueError, match="non-empty mapping"):
            FrameTimestamps({0: {}})
        with pytest.raises(ValueError, match="non-negative"):
            FrameTimestamps._from_mapping({0: {-1: 0.0}})
        with pytest.raises(ValueError, match="integer"):
            FrameTimestamps._from_mapping({True: [0.0, 0.1]})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="integer"):
            FrameTimestamps._from_mapping({0: {True: 0.0}})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="finite number"):
            FrameTimestamps._from_mapping({0: {0: True}})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="finite"):
            FrameTimestamps._from_mapping({0: [0.0, float("nan")]})
        with pytest.raises(ValueError, match="finite"):
            FrameTimestamps._from_mapping({0: [0.0, float("inf")]})

    def test_rejects_non_strictly_increasing_timestamps(self):
        with pytest.raises(ValueError, match="strictly increasing"):
            FrameTimestamps._from_mapping({0: [0.0, 0.1, 0.1]})
        with pytest.raises(ValueError, match="strictly increasing"):
            FrameTimestamps._from_mapping({0: [0.0, 0.2, 0.1]})
        with pytest.raises(ValueError, match="strictly increasing"):
            FrameTimestamps._from_mapping({0: {5: 0.2, 2: 0.3}})


class TestFromCsvAndToCsv:
    def test_legacy_csv_ignores_frame_index_and_sync_index(self):
        """Legacy charuco_calibration CSV has frame_index 26..136 on 111-frame MP4s.

        from_csv must ignore both sync_index and legacy frame_index, assigning
        decoded frame indices 0..110 per camera.
        """
        raw_df = pd.read_csv(LEGACY_CHARUCO_CSV)
        assert "frame_index" in raw_df.columns
        assert int(raw_df["frame_index"].min()) == 26

        ts = FrameTimestamps.from_csv(LEGACY_CHARUCO_CSV)
        assert ts.cam_ids == (0, 1, 2, 3)
        for cam_id in ts.cam_ids:
            frame_times = ts.frame_times_for(cam_id)
            assert list(frame_times.keys()) == list(range(111))

    def test_interleaved_cameras_preserve_per_camera_row_order(self, tmp_path: Path):
        csv_path = tmp_path / "timestamps.csv"
        csv_path.write_text(
            "cam_id,frame_time\n1,10.0\n0,10.01\n1,10.05\n0,10.06\n",
            encoding="utf-8",
        )
        ts = FrameTimestamps.from_csv(csv_path)
        assert ts.cam_ids == (0, 1)
        assert dict(ts.frame_times_for(0)) == {0: 10.01, 1: 10.06}
        assert dict(ts.frame_times_for(1)) == {0: 10.0, 1: 10.05}

    @pytest.mark.parametrize(
        ("label", "times"),
        [
            ("30fps", [i / 30.0 for i in range(100)]),
            ("ntsc", [i / (30000.0 / 1001.0) for i in range(100)]),
            ("ptp_epoch", [1_700_000_000.0 + i / 120.0 for i in range(100)]),
        ],
    )
    def test_to_csv_round_trips_bit_exact(self, tmp_path: Path, label: str, times: list[float]):
        ts = FrameTimestamps._from_mapping({0: times, 3: [t + 0.004 for t in times]})
        out_path = tmp_path / "nested" / f"{label}.csv"
        ts.to_csv(out_path)

        reloaded = FrameTimestamps.from_csv(out_path)
        assert reloaded == ts

        df = pd.read_csv(out_path)
        assert list(df.columns) == ["cam_id", "frame_time"]

    @pytest.mark.parametrize(
        "sparse_times",
        [
            {0: 0.0, 2: 0.1},
            {1: 0.0, 2: 0.1},
        ],
    )
    def test_to_csv_rejects_sparse_or_non_zero_based_keys(self, tmp_path: Path, sparse_times: dict[int, float]):
        ts = FrameTimestamps._from_mapping({0: sparse_times})
        with pytest.raises(ValueError, match="sparse or non-zero-based"):
            ts.to_csv(tmp_path / "timestamps.csv")

    def test_from_csv_missing_file_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            FrameTimestamps.from_csv(tmp_path / "missing.csv")

    @pytest.mark.parametrize(
        ("content", "match"),
        [
            ("", "empty"),
            ("cam_id,frame_time\n", "no rows"),
            ("cam_id,time\n0,1.0\n", "missing required columns"),
            ("cam_id,frame_time\nTrue,1.0\nFalse,2.0\n", "boolean"),
            ("cam_id,frame_time\n0,True\n0,False\n", "boolean"),
            ("cam_id,frame_time\n,1.0\n", "null"),
            ("cam_id,frame_time\n1.5,1.0\n", "integer"),
            ("cam_id,frame_time\nabc,1.0\n", "non-numeric"),
            ("cam_id,frame_time\n0,\n", "null"),
            ("cam_id,frame_time\n0,inf\n", "non-finite"),
            ("cam_id,frame_time\n0,1.0\n0,1.0\n", "strictly increasing"),
            ("cam_id,frame_time\n0,2.0\n0,1.0\n", "strictly increasing"),
        ],
    )
    def test_from_csv_rejects_malformed_inputs(self, tmp_path: Path, content: str, match: str):
        csv_path = tmp_path / "bad.csv"
        csv_path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            FrameTimestamps.from_csv(csv_path)


class TestFromVideos:
    def test_default_anchors_matches_explicit_zero_anchors(self, tmp_path: Path):
        videos, props = _fake_videos(tmp_path, {0: (6, 200.0), 1: (4, 200.0)})
        with patch("caliscope.recording.video_utils.read_video_properties", props):
            default_ts = FrameTimestamps.from_videos(videos)
            explicit_ts = FrameTimestamps.from_videos(videos, anchors={0: 0, 1: 0})

        assert default_ts == explicit_ts
        assert default_ts.time_for(0, 5) == pytest.approx(0.025)
        assert default_ts.time_for(1, 3) == pytest.approx(0.015)

    def test_explicit_anchors_and_fps_override(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        videos, props = _fake_videos(tmp_path, {0: (6, 100.0), 1: (6, 120.0)})
        with patch("caliscope.recording.video_utils.read_video_properties", props):
            ts = FrameTimestamps.from_videos(videos, anchors={0: 2, 1: 0}, fps=100.0)

        assert ts.time_for(0, 0) == pytest.approx(-0.02)
        assert ts.time_for(0, 2) == pytest.approx(0.0)
        assert ts.time_for(1, 5) == pytest.approx(0.05)
        assert "Frame rates differ" not in caplog.text

    def test_warns_on_fps_and_frame_count_mismatch(self, tmp_path: Path, caplog: pytest.LogCaptureFixture):
        videos, props = _fake_videos(tmp_path, {0: (10, 30.0), 1: (8, 60.0)})
        with patch("caliscope.recording.video_utils.read_video_properties", props):
            FrameTimestamps.from_videos(videos)

        assert "Frame rates differ" in caplog.text
        assert "Frame counts differ" in caplog.text

    def test_cheap_guards_run_before_touching_disk(self, tmp_path: Path):
        missing = {0: tmp_path / "does_not_exist.mp4"}

        with pytest.raises(ValueError, match="No video paths"):
            FrameTimestamps.from_videos({})
        with pytest.raises(ValueError, match="cam_id must be an integer"):
            FrameTimestamps.from_videos({True: tmp_path / "missing.mp4"})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="fps must be positive"):
            FrameTimestamps.from_videos(missing, fps=0.0)
        with pytest.raises(ValueError, match="finite number"):
            FrameTimestamps.from_videos(missing, fps=True)
        with pytest.raises(ValueError, match="same cameras"):
            FrameTimestamps.from_videos(missing, anchors={1: 0})
        with pytest.raises(ValueError, match="non-negative"):
            FrameTimestamps.from_videos(missing, anchors={0: -1})
        with pytest.raises(ValueError, match="integer"):
            FrameTimestamps.from_videos(missing, anchors={0: True})  # type: ignore[dict-item]

    def test_missing_video_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="cam_0.mp4"):
            FrameTimestamps.from_videos({0: tmp_path / "cam_0.mp4"})

    @pytest.mark.parametrize(
        ("props_dict", "anchors", "match"),
        [
            ({0: (0, 30.0)}, None, "frame count"),
            ({0: (10, 0.0)}, None, "frame rate"),
            ({0: (3, 30.0)}, {0: 3}, "outside cam_0"),
        ],
    )
    def test_video_metadata_errors(self, tmp_path: Path, props_dict, anchors, match: str):
        videos, props = _fake_videos(tmp_path, props_dict)
        with patch("caliscope.recording.video_utils.read_video_properties", props):
            with pytest.raises(ValueError, match=match):
                FrameTimestamps.from_videos(videos, anchors=anchors)


class TestTransformsAndResolution:
    def test_select_accepts_generator_and_validates(self):
        ts = FrameTimestamps._from_mapping({0: [0.0, 0.1], 1: [0.0, 0.1], 2: [0.0, 0.1]})
        subset = ts.select(c for c in [2, 0, 2])
        assert subset.cam_ids == (0, 2)

        with pytest.raises(ValueError, match="must not be empty"):
            ts.select([])
        with pytest.raises(ValueError, match="not present"):
            ts.select([0, 9])
        with pytest.raises(ValueError, match="cam_id must be an integer"):
            ts.select([True])  # type: ignore[list-item]

    def test_shifted_sign_convention_matches_anchors(self, tmp_path: Path):
        videos, props = _fake_videos(tmp_path, {0: (6, 100.0), 1: (6, 100.0)})
        with patch("caliscope.recording.video_utils.read_video_properties", props):
            anchored = FrameTimestamps.from_videos(videos, anchors={0: 2, 1: 0}, fps=100.0)
            shifted = FrameTimestamps.from_videos(videos, fps=100.0).shifted({0: -0.02})

        for cam_id in anchored.cam_ids:
            for idx, expected in anchored.frame_times_for(cam_id).items():
                assert shifted.time_for(cam_id, idx) == pytest.approx(expected)

        with pytest.raises(ValueError, match="Unknown cam_id"):
            shifted.shifted({99: 0.1})
        with pytest.raises(ValueError, match="cam_id must be an integer"):
            shifted.shifted({True: 0.1})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="finite number"):
            shifted.shifted({0: True})
        with pytest.raises(ValueError, match="finite"):
            shifted.shifted({0: float("nan")})

    def test_resolve_frame_timestamps_handles_all_input_types_and_subsets_superset(self, tmp_path: Path):
        videos, props = _fake_videos(tmp_path, {0: (4, 10.0), 1: (4, 10.0)})
        superset = FrameTimestamps._from_mapping({0: [0.0, 0.1], 1: [0.0, 0.1], 2: [0.0, 0.1]})
        csv_path = tmp_path / "timestamps.csv"
        superset.to_csv(csv_path)

        # Superset FrameTimestamps and CSV both restrict to active cameras
        assert resolve_frame_timestamps(videos, superset).cam_ids == (0, 1)
        assert resolve_frame_timestamps(videos, csv_path).cam_ids == (0, 1)
        assert resolve_frame_timestamps(videos, str(csv_path)).cam_ids == (0, 1)

        with patch("caliscope.recording.video_utils.read_video_properties", props):
            assert resolve_frame_timestamps(videos, None).cam_ids == (0, 1)

        with pytest.raises(ValueError, match="Timestamps have no entry for cameras \\[1\\]"):
            resolve_frame_timestamps(videos, superset.select([0]))

        with pytest.raises(TypeError, match="timestamps must be FrameTimestamps"):
            resolve_frame_timestamps(videos, 123)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="No video paths"):
            resolve_frame_timestamps({}, superset)

        with pytest.raises(ValueError, match="cam_id must be an integer"):
            resolve_frame_timestamps({True: videos[0]}, superset)  # type: ignore[dict-item]


def test_rich_progress_bar_is_lazy_on_enter():
    """Entering RichProgressBar and failing immediately prints no label."""
    console = Console(force_terminal=True, record=True)
    with pytest.raises(ValueError, match="bad args"):
        with RichProgressBar(console=console, label="Should not print"):
            raise ValueError("bad args")

    assert console.export_text() == ""


def test_importing_frame_timestamps_does_not_eagerly_import_recording_or_av():
    """Importing caliscope.core.frame_timestamps must not pull in caliscope.recording or PyAV."""
    import subprocess
    import sys

    code = (
        "import sys, caliscope.core.frame_timestamps; "
        "assert 'caliscope.recording' not in sys.modules; "
        "assert 'av' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, f"Unexpected eager import:\n{result.stderr}"


class TestFramePacketStreamerTiming:
    def _fake_source(self, frames: list[tuple[int, float]], *, fps: float = 30.0, frame_count: int | None = None):
        from caliscope.packets import PixelFormat

        class _FakeFrameSource:
            def __init__(self) -> None:
                self.cam_id = 0
                self.size = (16, 16)
                self.fps = fps
                self.frame_count = len(frames) if frame_count is None else frame_count
                self.last_frame_index = max((idx for idx, _ in frames), default=0)
                self._iter = iter(frames)
                self.closed = False

            def next_frame(self):
                try:
                    idx, raw_t = next(self._iter)
                except StopIteration:
                    return None
                return type(
                    "Raw",
                    (),
                    {
                        "frame_index": idx,
                        "frame_time": raw_t,
                        "frame": np.zeros((16, 16, 3), dtype=np.uint8),
                        "pixel_format": PixelFormat.BGR,
                    },
                )()

            def close(self) -> None:
                self.closed = True

        return _FakeFrameSource()

    def test_rejects_empty_frame_times(self):
        from caliscope.recording.frame_packet_streamer import FramePacketStreamer

        source = self._fake_source([(0, 0.0)])
        with pytest.raises(ValueError, match="frame_times must not be empty"):
            FramePacketStreamer(frame_source=source, frame_times={})  # type: ignore[arg-type]

    def test_stamps_provided_frame_times_and_falls_back_on_missing_index(self):
        from queue import Queue

        from caliscope.recording.frame_packet_streamer import FramePacketStreamer
        from caliscope.task_manager.cancellation import CancellationToken

        source = self._fake_source([(0, 0.0), (1, 0.033), (2, 0.066)])
        # Frame 1 intentionally omitted from frame_times to exercise fallback to raw.frame_time
        streamer = FramePacketStreamer(
            frame_source=source,  # type: ignore[arg-type]
            frame_times={0: 100.5, 2: 100.7},
            end_behavior="stop",
        )
        assert streamer.start_frame_index == 0
        assert streamer.last_frame_index == 2

        q: Queue = Queue()
        streamer.subscribe(q)
        streamer.play_worker(CancellationToken())

        emitted = []
        while not q.empty():
            pkt = q.get_nowait()
            if pkt.frame is not None:
                emitted.append((pkt.frame_index, pkt.frame_time))

        assert emitted == [(0, 100.5), (1, 0.033), (2, 100.7)]

    @pytest.mark.parametrize(("frame_count", "fps", "match"), [(0, 30.0, "frame count"), (5, 0.0, "frame rate")])
    def test_create_streamer_closes_frame_source_on_invalid_metadata(
        self, tmp_path: Path, frame_count: int, fps: float, match: str
    ):
        from caliscope.recording.frame_packet_streamer import create_streamer

        source = self._fake_source([], fps=fps, frame_count=frame_count)
        with patch("caliscope.recording.frame_packet_streamer.FrameSource.from_path", return_value=source):
            with pytest.raises(ValueError, match=match):
                create_streamer(tmp_path / "cam_0.mp4", cam_id=0)

        assert source.closed is True
