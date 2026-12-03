"""Tests for VideoIndex, keyframe sampling, and opt-in FrameSource seeking."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pytest

from caliscope.recording.frame_source import FrameSource
from caliscope.recording.video_utils import (
    VideoIndex,
    camera_thread_budget,
    get_cached_video_index,
    sample_frame_indices,
    sample_keyframe_indices,
    scan_video_index,
    scan_video_indices,
)


def _write_numbered_h264(path: Path, n_frames: int = 120, gop_size: int = 20, fps: int = 30) -> Path:
    """Encode a deterministic H.264 MP4 where frame i has distinct luminance/color."""
    container = av.open(str(path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "g": str(gop_size),
            "keyint_min": str(gop_size),
            "sc_threshold": "0",
            "preset": "ultrafast",
            "crf": "18",
        }
        for i in range(n_frames):
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            img[:, :, 0] = (i * 7) % 256
            img[:, :, 1] = (i * 13 + 30) % 256
            img[:, :, 2] = (i * 29 + 60) % 256
            frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return path


def _read_all(source: FrameSource) -> list[tuple[int, float, np.ndarray]]:
    out: list[tuple[int, float, np.ndarray]] = []
    try:
        while (pkt := source.next_frame()) is not None:
            out.append((pkt.frame_index, pkt.frame_time, pkt.frame))
    finally:
        source.close()
    return out


def test_scan_video_index_and_positive_path_seeking(tmp_path: Path) -> None:
    video = _write_numbered_h264(tmp_path / "cam_0.mp4", n_frames=120, gop_size=20)
    vi = scan_video_index(video)

    assert vi.usable
    assert vi.unusable_reason is None
    assert len(vi.display_pts) == 120
    assert vi.keyframe_indices == (0, 20, 40, 60, 80, 100)
    assert get_cached_video_index(video) == vi

    wanted = {0, 40, 80, 100}
    seq_source = FrameSource.from_path(video, cam_id=0, wanted_indices=wanted)
    seq_frames = _read_all(seq_source)

    seek_source = FrameSource.from_path(video, cam_id=0, wanted_indices=wanted, video_index=vi)
    seek_frames = _read_all(seek_source)

    assert len(seek_frames) == len(seq_frames) == 4
    assert seek_source._seek_count > 0
    assert seek_source._fallback_count == 0
    assert seek_source._decoded_count <= 20
    assert seek_source._decoded_count < seq_source._decoded_count

    for (si, st, sf), (ki, kt, kf) in zip(seq_frames, seek_frames, strict=True):
        assert ki == si
        assert kt == pytest.approx(st)
        np.testing.assert_array_equal(kf, sf)


def test_seeking_non_keyframe_and_same_gop_targets_match_sequential(tmp_path: Path) -> None:
    video = _write_numbered_h264(tmp_path / "cam_0.mp4", n_frames=120, gop_size=20)
    vi = scan_video_index(video)

    wanted = {5, 22, 25, 29, 82, 85, 115}
    seq_frames = _read_all(FrameSource.from_path(video, cam_id=0, wanted_indices=wanted))
    seek_source = FrameSource.from_path(video, cam_id=0, wanted_indices=wanted, video_index=vi)
    seek_frames = _read_all(seek_source)

    assert len(seek_frames) == len(seq_frames) == len(wanted)
    assert seek_source._seek_count > 0
    assert seek_source._fallback_count == 0
    assert seek_source._decoded_count < 60

    for (si, st, sf), (ki, kt, kf) in zip(seq_frames, seek_frames, strict=True):
        assert ki == si
        assert kt == pytest.approx(st)
        np.testing.assert_array_equal(kf, sf)


def test_empty_wanted_indices_short_circuits(tmp_path: Path) -> None:
    video = _write_numbered_h264(tmp_path / "cam_0.mp4", n_frames=30, gop_size=10)
    vi = scan_video_index(video)
    source = FrameSource.from_path(video, cam_id=0, wanted_indices=set(), video_index=vi)
    assert _read_all(source) == []
    assert source._decoded_count == 0


def test_w_before_first_keyframe_and_source_mismatch_fallback(tmp_path: Path) -> None:
    video = _write_numbered_h264(tmp_path / "cam_0.mp4", n_frames=60, gop_size=20)
    vi = scan_video_index(video)

    # Synthetic index whose first keyframe is at 20 (w=5 < keyframe_indices[0]).
    shifted_vi = VideoIndex(
        path=vi.path,
        file_size=vi.file_size,
        mtime_ns=vi.mtime_ns,
        stream_index=vi.stream_index,
        time_base=vi.time_base,
        display_pts=vi.display_pts,
        keyframe_indices=(20, 40),
    )
    wanted = {5, 45}
    seq_frames = _read_all(FrameSource.from_path(video, cam_id=0, wanted_indices=wanted))
    seek_frames = _read_all(FrameSource.from_path(video, cam_id=0, wanted_indices=wanted, video_index=shifted_vi))
    assert [i for i, _, _ in seek_frames] == [5, 45]
    for (_, _, sf), (_, _, kf) in zip(seq_frames, seek_frames, strict=True):
        np.testing.assert_array_equal(kf, sf)

    # Swapped/modified VideoIndex (wrong file_size) falls back cleanly to sequential.
    stale_vi = VideoIndex(
        path=vi.path,
        file_size=vi.file_size + 1,
        mtime_ns=vi.mtime_ns,
        stream_index=vi.stream_index,
        time_base=vi.time_base,
        display_pts=vi.display_pts,
        keyframe_indices=vi.keyframe_indices,
    )
    stale_source = FrameSource.from_path(video, cam_id=0, wanted_indices=wanted, video_index=stale_vi)
    stale_frames = _read_all(stale_source)
    assert not stale_source._seek_enabled
    assert [i for i, _, _ in stale_frames] == [5, 45]


def test_forced_mid_stream_seek_failure_falls_back_without_duplicates(tmp_path: Path) -> None:
    video = _write_numbered_h264(tmp_path / "cam_0.mp4", n_frames=120, gop_size=20)
    vi = scan_video_index(video)
    wanted = {0, 40, 80, 100}
    seq_frames = _read_all(FrameSource.from_path(video, cam_id=0, wanted_indices=wanted))

    source = FrameSource.from_path(video, cam_id=0, wanted_indices=wanted, video_index=vi)
    real_container = source._container
    assert real_container is not None

    class _FlakyContainer:
        def __init__(self, inner) -> None:
            self._inner = inner
            self._seeks = 0

        def seek(self, *args, **kwargs):
            self._seeks += 1
            if self._seeks >= 2:
                raise av.FFmpegError(0, "simulated seek failure")
            return self._inner.seek(*args, **kwargs)

        def decode(self, *args, **kwargs):
            return self._inner.decode(*args, **kwargs)

        def close(self) -> None:
            self._inner.close()

    source._container = _FlakyContainer(real_container)  # type: ignore[assignment]
    recovered = _read_all(source)

    assert source._fallback_count == 1
    assert [i for i, _, _ in recovered] == [0, 40, 80, 100]
    for (_, _, sf), (_, _, rf) in zip(seq_frames, recovered, strict=True):
        np.testing.assert_array_equal(rf, sf)


def test_out_of_order_pts_index_triggers_runtime_fallback(tmp_path: Path) -> None:
    video = _write_numbered_h264(tmp_path / "cam_0.mp4", n_frames=40, gop_size=1)
    vi = scan_video_index(video)
    # Swap PTS[0] and PTS[1] to simulate an out-of-order all-intra stream where
    # decoder output order disagrees with sorted PTS.
    swapped_pts = (vi.display_pts[1], vi.display_pts[0], *vi.display_pts[2:])
    bad_vi = VideoIndex(
        path=vi.path,
        file_size=vi.file_size,
        mtime_ns=vi.mtime_ns,
        stream_index=vi.stream_index,
        time_base=vi.time_base,
        display_pts=swapped_pts,
        keyframe_indices=vi.keyframe_indices,
    )
    wanted = {0, 10, 20}
    seq_frames = _read_all(FrameSource.from_path(video, cam_id=0, wanted_indices=wanted))
    source = FrameSource.from_path(video, cam_id=0, wanted_indices=wanted, video_index=bad_vi)
    recovered = _read_all(source)

    assert source._fallback_count == 1
    assert [i for i, _, _ in recovered] == [0, 10, 20]
    for (_, _, sf), (_, _, rf) in zip(seq_frames, recovered, strict=True):
        np.testing.assert_array_equal(rf, sf)


class _DummyPacket:
    def __init__(
        self,
        pts: int | None,
        dts: int | None = 0,
        size: int = 100,
        *,
        is_keyframe: bool = False,
        is_discard: bool = False,
        is_corrupt: bool = False,
    ) -> None:
        self.pts = pts
        self.dts = dts
        self.size = size
        self.is_keyframe = is_keyframe
        self.is_discard = is_discard
        self.is_corrupt = is_corrupt


class _DummyStream:
    def __init__(self, frames: int) -> None:
        self.index = 0
        self.time_base = Fraction(1, 30)
        self.frames = frames


class _DummyContainer:
    def __init__(self, packets: list[_DummyPacket], stream_frames: int) -> None:
        self._stream = _DummyStream(stream_frames)
        self.streams = type("Streams", (), {"video": [self._stream]})()
        self._packets = packets

    def demux(self, _stream):
        return iter(self._packets)

    def close(self) -> None:
        return None


@pytest.mark.parametrize(
    ("packets", "stream_frames", "expected_reason"),
    [
        (
            [
                _DummyPacket(0, is_keyframe=True),
                _DummyPacket(1, is_corrupt=True),
            ],
            2,
            "discard_or_corrupt_packet",
        ),
        (
            [
                _DummyPacket(0, is_keyframe=True),
                _DummyPacket(None, dts=1, size=50),
            ],
            2,
            "missing_pts",
        ),
        (
            [
                _DummyPacket(0, is_keyframe=True),
                _DummyPacket(0, is_keyframe=False),
            ],
            2,
            "duplicate_pts",
        ),
        (
            [
                _DummyPacket(0, is_keyframe=True),
                _DummyPacket(1, is_keyframe=False),
            ],
            5,
            "packet_frame_count_mismatch",
        ),
        (
            [
                _DummyPacket(0, is_keyframe=False),
                _DummyPacket(1, is_keyframe=False),
            ],
            2,
            "no_keyframes",
        ),
    ],
)
def test_scan_video_index_unusable_reasons(
    tmp_path: Path,
    packets: list[_DummyPacket],
    stream_frames: int,
    expected_reason: str,
) -> None:
    dummy_file = tmp_path / f"{expected_reason}.mp4"
    dummy_file.write_bytes(b"placeholder")
    with patch("caliscope.recording.video_utils.av.open", return_value=_DummyContainer(packets, stream_frames)):
        vi = scan_video_index(dummy_file)
    assert not vi.usable
    assert vi.unusable_reason == expected_reason


def test_scan_video_index_skips_trailing_flush_and_discard_packets(tmp_path: Path) -> None:
    dummy_file = tmp_path / "flush_ok.mp4"
    dummy_file.write_bytes(b"placeholder")
    packets = [
        _DummyPacket(0, dts=0, size=100, is_keyframe=True),
        _DummyPacket(1, dts=1, size=100, is_keyframe=False),
        _DummyPacket(2, dts=2, size=100, is_keyframe=False, is_discard=True),  # MP4 elst trimmed frame
        _DummyPacket(None, dts=None, size=0, is_keyframe=False),  # PyAV flush packet
    ]
    with patch("caliscope.recording.video_utils.av.open", return_value=_DummyContainer(packets, stream_frames=3)):
        vi = scan_video_index(dummy_file)
    assert vi.usable
    assert vi.display_pts == (0, 1)
    assert vi.keyframe_indices == (0,)


def test_sample_frame_and_keyframe_indices_edge_cases() -> None:
    assert sample_frame_indices(100, 1) == (0,)
    assert sample_frame_indices(100, 2) == (0, 99)
    assert sample_frame_indices(5, 10) == (0, 1, 2, 3, 4)

    with pytest.raises(ValueError, match="positive"):
        sample_frame_indices(100, 0)
    with pytest.raises(ValueError, match="positive"):
        sample_frame_indices(0, 2)

    usable = VideoIndex(
        path=Path("/tmp/a.mp4"),
        file_size=1,
        mtime_ns=1,
        stream_index=0,
        time_base=Fraction(1, 30),
        display_pts=tuple(range(100)),
        keyframe_indices=(0, 25, 50, 75),
    )
    assert sample_keyframe_indices(usable, 1, 100) == (0,)
    assert sample_keyframe_indices(usable, 2, 100) == (0, 75)
    assert sample_keyframe_indices(usable, 4, 100) == (0, 25, 50, 75)
    # Fewer keyframes than requested -> falls back to sample_frame_indices.
    assert sample_keyframe_indices(usable, 5, 100) == sample_frame_indices(100, 5)

    unusable = VideoIndex(
        path=Path("/tmp/a.mp4"),
        file_size=1,
        mtime_ns=1,
        stream_index=0,
        time_base=Fraction(1, 30),
        display_pts=(),
        keyframe_indices=(),
        unusable_reason="missing_pts",
    )
    assert sample_keyframe_indices(unusable, 2, 100) == (0, 99)


def test_scan_video_indices_and_camera_thread_budget(tmp_path: Path) -> None:
    v0 = _write_numbered_h264(tmp_path / "cam_0.mp4", n_frames=40, gop_size=20)
    v1 = _write_numbered_h264(tmp_path / "cam_1.mp4", n_frames=40, gop_size=20)
    indices = scan_video_indices({0: v0, 1: v1})
    assert set(indices) == {0, 1}
    assert all(vi.usable for vi in indices.values())

    max_workers, decode_threads = camera_thread_budget(4)
    assert 1 <= max_workers <= 4
    assert decode_threads >= 1
