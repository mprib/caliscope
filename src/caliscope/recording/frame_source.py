"""Forward-only frame access for recorded video files.

FrameSource wraps PyAV for sequential video decoding. One forward pass, no
seeking, no random access. next_frame() returns the next frame as a FramePacket.
When wanted_indices is set at construction,
unwanted frames are decoded but not converted to BGR — next_frame silently
advances past them.

This is infrastructure (I/O), not domain logic — hence placement in recording/
rather than core/.
"""

import logging
from bisect import bisect_right
from collections.abc import Set
from fractions import Fraction
from pathlib import Path
from threading import Lock
from typing import Iterator, Self

import av
import numpy as np
from av.video.frame import VideoFrame

from caliscope.packets import FramePacket, PixelFormat
from caliscope.recording.video_utils import VideoIndex, read_display_rotation

logger = logging.getLogger(__name__)

_warned_rotated_paths_lock = Lock()
_warned_rotated_paths: set[Path] = set()


class FrameSource:
    """Forward-only frame access for recorded video files.

    next_frame() advances the stream and returns a FramePacket or None at EOF.
    When wanted_indices is provided at construction, frames not
    in that set are decoded (unavoidable with video codecs) but skipped without
    the costly BGR conversion — next_frame silently advances to the next wanted
    frame.

    Thread-safe for concurrent next_frame calls (internal lock), but a single
    instance is meant for one owner thread.
    """

    def __init__(
        self,
        video_directory: Path,
        cam_id: int,
        decode_threads: int = 0,
        wanted_indices: Set[int] | None = None,
        pixel_format: PixelFormat = PixelFormat.BGR,
        video_index: VideoIndex | None = None,
    ) -> None:
        """Open cam_<cam_id>.mp4 in video_directory for frame reading.

        decode_threads caps the per-stream decode thread count; pass a share of
        the core budget (cpu_count // n_cameras) when several sources decode
        concurrently so they don't oversubscribe the cores. 0 lets the decoder
        use all cores, which is right for a single stream.

        wanted_indices, when provided, limits which frames get BGR conversion.
        next_frame silently skips unwanted frames. When None, every frame is
        wanted.

        video_index, when provided alongside wanted_indices, enables keyframe
        seeking to skip unwanted GOPs. Leave None for sequential forward-only
        reading.
        """
        video_path = video_directory / f"cam_{cam_id}.mp4"
        self._open(
            video_path=video_path,
            cam_id=cam_id,
            decode_threads=decode_threads,
            wanted_indices=wanted_indices,
            pixel_format=pixel_format,
            video_index=video_index,
        )

    @classmethod
    def from_path(
        cls,
        video_path: Path,
        cam_id: int,
        decode_threads: int = 0,
        wanted_indices: Set[int] | None = None,
        pixel_format: PixelFormat = PixelFormat.BGR,
        video_index: VideoIndex | None = None,
    ) -> Self:
        """Construct from an explicit video file path instead of the cam_N.mp4 convention."""
        instance = cls.__new__(cls)
        instance._open(
            video_path=video_path,
            cam_id=cam_id,
            decode_threads=decode_threads,
            wanted_indices=wanted_indices,
            pixel_format=pixel_format,
            video_index=video_index,
        )
        return instance

    def _open(
        self,
        video_path: Path,
        cam_id: int,
        decode_threads: int,
        wanted_indices: Set[int] | None,
        pixel_format: PixelFormat = PixelFormat.BGR,
        video_index: VideoIndex | None = None,
    ) -> None:
        """Shared initialization. Call exactly once."""
        self.cam_id = cam_id
        self.video_path = video_path
        self._wanted: frozenset[int] | None = frozenset(wanted_indices) if wanted_indices is not None else None
        self._wanted_sorted: tuple[int, ...] = (
            tuple(sorted(i for i in self._wanted if i >= 0)) if self._wanted is not None else ()
        )
        self._wanted_pos: int = 0
        self._last_wanted: int | None = self._wanted_sorted[-1] if self._wanted_sorted else None
        self._pixel_format = pixel_format
        self._decode_threads = decode_threads

        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        self._container = av.open(str(self.video_path))
        self._video_stream = self._container.streams.video[0]
        self._lock = Lock()
        self._frame_iterator: Iterator[VideoFrame] | None = None
        self._frame_index = -1
        self._last_yielded_index = -1

        if self._video_stream.time_base is None:
            raise ValueError(f"Video stream has no time_base: {self.video_path}")
        if self._video_stream.average_rate is None:
            raise ValueError(f"Video stream has no average_rate: {self.video_path}")

        self._time_base = float(self._video_stream.time_base)
        self.fps = float(self._video_stream.average_rate)
        self.size = (self._video_stream.width, self._video_stream.height)
        self.display_rotation = read_display_rotation(self._video_stream, probe_path=self.video_path)

        if self.display_rotation != 0:
            resolved_path = self.video_path.resolve()
            with _warned_rotated_paths_lock:
                should_warn = resolved_path not in _warned_rotated_paths
                if should_warn:
                    _warned_rotated_paths.add(resolved_path)
            if should_warn:
                logger.warning(
                    f"Video {self.video_path} has container display rotation ({self.display_rotation} deg); "
                    f"FrameSource decodes raw {self.size[0]}x{self.size[1]} frames without applying display rotation. "
                    "Camera intrinsics must match the raw frame orientation; for pose tracking on sideways video, "
                    "pass rotation_count separately (detections are still mapped back to raw coordinates)."
                )

        self._video_stream.thread_type = "AUTO"
        if decode_threads > 0:
            self._video_stream.codec_context.thread_count = decode_threads

        frame_count = self._video_stream.frames
        if frame_count == 0 and self._container.duration is not None:
            frame_count = int(self._container.duration / 1_000_000 * self.fps)
        self.frame_count = frame_count

        self._seek_enabled = False
        self._video_index: VideoIndex | None = None
        self._pts_to_index: dict[int, int] = {}
        self._seek_count = 0
        self._decoded_count = 0
        self._fallback_count = 0

        if video_index is not None and self._wanted is not None and self._wanted_sorted:
            if not video_index.usable:
                logger.warning(
                    f"VideoIndex for {self.video_path} is unusable ({video_index.unusable_reason}); "
                    "using sequential decode"
                )
            else:
                resolved = self.video_path.resolve()
                st = resolved.stat()
                matches = (
                    video_index.path == resolved
                    and video_index.file_size == st.st_size
                    and video_index.mtime_ns == st.st_mtime_ns
                    and video_index.stream_index == self._video_stream.index
                    and video_index.time_base
                    == Fraction(self._video_stream.time_base.numerator, self._video_stream.time_base.denominator)
                )
                if not matches:
                    logger.warning(f"VideoIndex source mismatch for {self.video_path}; using sequential decode")
                else:
                    self._seek_enabled = True
                    self._video_index = video_index
                    self._pts_to_index = {pts: idx for idx, pts in enumerate(video_index.display_pts)}

        self._closed = False

    @property
    def start_frame_index(self) -> int:
        return 0

    @property
    def last_frame_index(self) -> int:
        return self.frame_count - 1

    def _make_packet(self, frame: VideoFrame, frame_index: int) -> FramePacket:
        frame_time = frame.pts * self._time_base if frame.pts is not None else 0.0

        if self._pixel_format == PixelFormat.GRAY:
            assert frame.format.name in ("yuv420p", "yuvj420p"), (
                f"Expected yuv420p/yuvj420p for Y-plane extraction, got {frame.format.name}"
            )
            y_plane = frame.planes[0]
            h = frame.height
            w = frame.width
            frame_array = np.ascontiguousarray(
                np.frombuffer(y_plane, dtype=np.uint8).reshape(h, y_plane.line_size)[:, :w]
            )
        else:
            frame_array = frame.to_ndarray(format="bgr24")

        return FramePacket(
            cam_id=self.cam_id,
            frame_index=frame_index,
            frame_time=frame_time,
            frame=frame_array,
            pixel_format=self._pixel_format,
        )

    def _fallback_to_sequential(self, reason: str) -> FramePacket | None:
        logger.warning(f"Seeking failed for {self.video_path} ({reason}); falling back to sequential decode")
        self._fallback_count += 1
        self._seek_enabled = False
        self._video_index = None
        self._pts_to_index = {}

        if self._container is not None:
            self._container.close()
        self._container = av.open(str(self.video_path))
        self._video_stream = self._container.streams.video[0]
        self._video_stream.thread_type = "AUTO"
        if self._decode_threads > 0:
            self._video_stream.codec_context.thread_count = self._decode_threads
        self._frame_iterator = self._container.decode(self._video_stream)
        self._frame_index = -1

        return self._next_frame_sequential()

    def _next_frame_sequential(self) -> FramePacket | None:
        assert self._container is not None
        if self._frame_iterator is None:
            self._frame_iterator = self._container.decode(self._video_stream)

        try:
            while True:
                frame = next(self._frame_iterator)
                self._decoded_count += 1
                self._frame_index += 1
                i = self._frame_index

                # Past the last wanted frame — done.
                if self._last_wanted is not None and i > self._last_wanted:
                    return None

                # Skip already-emitted frames (after a mid-stream fallback) or unwanted frames.
                if i <= self._last_yielded_index:
                    continue
                if self._wanted is not None and i not in self._wanted:
                    continue

                self._last_yielded_index = i
                return self._make_packet(frame, i)
        except StopIteration:
            return None

    def _next_frame_seeking(self) -> FramePacket | None:
        assert self._container is not None
        assert self._video_index is not None
        video_index = self._video_index
        keyframes = video_index.keyframe_indices
        display_pts = video_index.display_pts
        pts_to_index = self._pts_to_index

        while self._wanted_pos < len(self._wanted_sorted):
            w = self._wanted_sorted[self._wanted_pos]
            if w <= self._last_yielded_index:
                self._wanted_pos += 1
                continue
            if w >= len(display_pts):
                return None

            pos = bisect_right(keyframes, w) - 1
            should_seek = False
            kf = -1
            if pos >= 0:
                kf = keyframes[pos]
                if not (self._frame_iterator is None and kf == 0) and kf > self._frame_index + 1:
                    should_seek = True

            if should_seek:
                try:
                    self._container.seek(display_pts[kf], stream=self._video_stream, backward=True)
                    self._frame_iterator = self._container.decode(self._video_stream)
                    self._seek_count += 1
                except Exception as e:
                    return self._fallback_to_sequential(f"seek error: {e}")

                prev_idx: int | None = None
                while True:
                    try:
                        frame = next(self._frame_iterator)
                    except StopIteration:
                        return self._fallback_to_sequential(f"premature EOF before frame {w}")
                    self._decoded_count += 1
                    idx = pts_to_index.get(frame.pts) if frame.pts is not None else None
                    if idx is None:
                        return self._fallback_to_sequential(f"unknown PTS {frame.pts} after seek")
                    if prev_idx is not None and idx <= prev_idx:
                        return self._fallback_to_sequential(f"non-monotonic PTS index {idx} <= {prev_idx}")
                    if idx > w:
                        return self._fallback_to_sequential(f"seek overshot target {w} (landed on {idx})")
                    prev_idx = idx
                    self._frame_index = idx
                    if idx == w:
                        self._wanted_pos += 1
                        self._last_yielded_index = idx
                        return self._make_packet(frame, idx)
            else:
                if self._frame_iterator is None:
                    self._frame_iterator = self._container.decode(self._video_stream)

                while True:
                    try:
                        frame = next(self._frame_iterator)
                    except StopIteration:
                        if self._seek_count > 0:
                            return self._fallback_to_sequential(f"premature EOF before frame {w}")
                        return None
                    self._decoded_count += 1
                    idx = pts_to_index.get(frame.pts) if frame.pts is not None else None
                    if idx is None or idx != self._frame_index + 1:
                        return self._fallback_to_sequential(
                            f"unexpected PTS index {idx} (expected {self._frame_index + 1})"
                        )
                    self._frame_index = idx
                    if idx == w:
                        self._wanted_pos += 1
                        self._last_yielded_index = idx
                        return self._make_packet(frame, idx)

        return None

    def next_frame(self) -> FramePacket | None:
        """Return the next (wanted) frame as a FramePacket, or None at EOF.

        When wanted_indices was set at construction, silently advances past
        unwanted frames (decoding them without BGR conversion, or seeking over
        unwanted GOPs when a usable video_index was supplied). When no
        wanted_indices was set, every frame is returned. Stops early once the
        last wanted index has been passed.
        """
        with self._lock:
            if self._container is None:
                return None
            if self._wanted is not None and not self._wanted_sorted:
                return None

            if self._seek_enabled:
                return self._next_frame_seeking()
            return self._next_frame_sequential()

    def close(self) -> None:
        """Release video container resources."""
        with self._lock:
            self._closed = True
            if self._container is not None:
                self._container.close()
                self._container = None  # type: ignore[assignment]
            self._frame_iterator = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            logger.warning(
                f"FrameSource for {self.video_path} was not closed properly. "
                "Use context manager or call close() explicitly."
            )
            self.close()
