"""Video file utilities.

Functions for reading video metadata without full frame decoding.
Uses PyAV for container inspection -- no frames are decoded.
"""

import concurrent.futures
import logging
import math
import os
import struct
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from threading import Lock
from typing import Literal, TypedDict

import av
import numpy as np
from av.video.stream import VideoStream

logger = logging.getLogger(__name__)

_VIDEO_INDEX_CACHE_MAX = 128
_video_index_cache_lock = Lock()
_video_index_cache: OrderedDict[tuple[Path, int, int], "VideoIndex"] = OrderedDict()

UnusableReason = Literal[
    "missing_pts",
    "discard_or_corrupt_packet",
    "no_keyframes",
    "duplicate_pts",
    "packet_frame_count_mismatch",
    "source_mismatch",
]


@dataclass(frozen=True)
class VideoIndex:
    """Demuxed packet PTS and keyframe index for opt-in FrameSource seeking.

    Built without decoding any video frames. Assumes standard H.264/HEVC/MJPEG
    streams where decoder output order matches sorted presentation timestamps;
    FrameSource enforces monotonic PTS verification at runtime and falls back
    to sequential decode if a stream violates that assumption.
    """

    path: Path
    file_size: int
    mtime_ns: int
    stream_index: int
    time_base: Fraction
    display_pts: tuple[int, ...]
    keyframe_indices: tuple[int, ...]
    unusable_reason: UnusableReason | None = None

    @property
    def usable(self) -> bool:
        return self.unusable_reason is None


def camera_thread_budget(n_cameras: int) -> tuple[int, int]:
    """Return ``(max_workers, decode_threads)`` bounded by CPU affinity.

    Splits available cores across concurrent camera workers so multi-threaded
    FFmpeg decoders share cores instead of oversubscribing.
    """
    if hasattr(os, "sched_getaffinity"):
        available_cpus = len(os.sched_getaffinity(0))
    else:
        available_cpus = os.cpu_count() or 4
    available_cpus = max(1, available_cpus)
    max_workers = max(1, min(n_cameras, available_cpus, 8))
    decode_threads = max(1, available_cpus // max_workers)
    return max_workers, decode_threads


def sample_frame_indices(num_frames: int, num_samples: int) -> tuple[int, ...]:
    """Evenly spaced frame indices covering the whole clip, first and last included.

    A clip shorter than ``num_samples`` returns every frame. Indices are unique
    and ascending (np.unique guards the rounding collisions linspace can produce
    when ``num_samples`` approaches ``num_frames``).
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if num_samples >= num_frames:
        return tuple(range(num_frames))
    spaced = np.linspace(0, num_frames - 1, num_samples).round().astype(int)
    return tuple(int(i) for i in np.unique(spaced))


def sample_keyframe_indices(video_index: VideoIndex, num_samples: int, num_frames: int) -> tuple[int, ...]:
    """Select ``num_samples`` evenly spaced keyframes when available, else regular frames.

    Preserves endpoint-inclusive spacing and falls back to
    :func:`sample_frame_indices` when ``video_index`` is unusable or has fewer
    keyframes than requested.
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if video_index.usable and len(video_index.keyframe_indices) >= num_samples:
        kf_positions = sample_frame_indices(len(video_index.keyframe_indices), num_samples)
        return tuple(video_index.keyframe_indices[p] for p in kf_positions)
    return sample_frame_indices(num_frames, num_samples)


def get_cached_video_index(video_path: Path) -> VideoIndex | None:
    """Return a cached VideoIndex for ``video_path`` without scanning if absent."""
    if not video_path.exists():
        return None
    resolved = video_path.resolve()
    st = resolved.stat()
    cache_key = (resolved, st.st_size, st.st_mtime_ns)
    with _video_index_cache_lock:
        cached = _video_index_cache.get(cache_key)
        if cached is not None:
            _video_index_cache.move_to_end(cache_key)
        return cached


def scan_video_index(video_path: Path) -> VideoIndex:
    """Demux packet headers of ``video_path`` to build a seekable :class:`VideoIndex`.

    No frames are decoded. Results are cached in a small process-local LRU
    keyed by ``(resolved_path, file_size, mtime_ns)``.

    Raises:
        FileNotFoundError: If ``video_path`` does not exist.
        ValueError: If the file cannot be opened or has no video stream with a time_base.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    resolved = video_path.resolve()
    st = resolved.stat()
    cache_key = (resolved, st.st_size, st.st_mtime_ns)

    with _video_index_cache_lock:
        cached = _video_index_cache.get(cache_key)
        if cached is not None:
            _video_index_cache.move_to_end(cache_key)
            return cached

    try:
        container = av.open(str(video_path))
    except Exception as e:
        raise ValueError(f"Could not open video file: {video_path}") from e

    try:
        if not container.streams.video:
            raise ValueError(f"No video stream found in: {video_path}")
        stream = container.streams.video[0]
        if stream.time_base is None:
            raise ValueError(f"Video stream has no time_base: {video_path}")

        stream_index = stream.index
        time_base = Fraction(stream.time_base.numerator, stream.time_base.denominator)

        def _unusable(reason: UnusableReason) -> VideoIndex:
            return VideoIndex(
                path=resolved,
                file_size=st.st_size,
                mtime_ns=st.st_mtime_ns,
                stream_index=stream_index,
                time_base=time_base,
                display_pts=(),
                keyframe_indices=(),
                unusable_reason=reason,
            )

        all_pts: list[int] = []
        keyframe_pts: set[int] = set()
        n_discarded = 0
        result: VideoIndex | None = None

        for packet in container.demux(stream):
            # PyAV emits a trailing dummy flush packet at stream end.
            if packet.pts is None and packet.dts is None and packet.size == 0:
                continue
            if packet.is_corrupt:
                result = _unusable("discard_or_corrupt_packet")
                break
            if packet.is_discard:
                # MP4 edit lists (elst) mark trimmed packets with AV_PKT_FLAG_DISCARD;
                # stream.frames includes them, while container.decode() skips them.
                n_discarded += 1
                continue
            if packet.pts is None:
                result = _unusable("missing_pts")
                break
            all_pts.append(packet.pts)
            if packet.is_keyframe:
                keyframe_pts.add(packet.pts)

        if result is None:
            display_pts = tuple(sorted(all_pts))
            if not display_pts or not keyframe_pts:
                result = _unusable("no_keyframes")
            elif any(display_pts[i] == display_pts[i + 1] for i in range(len(display_pts) - 1)):
                result = _unusable("duplicate_pts")
            elif stream.frames > 0 and (len(display_pts) + n_discarded) != stream.frames:
                result = _unusable("packet_frame_count_mismatch")
            else:
                keyframe_indices = tuple(i for i, pts in enumerate(display_pts) if pts in keyframe_pts)
                if not keyframe_indices:
                    result = _unusable("no_keyframes")
                else:
                    result = VideoIndex(
                        path=resolved,
                        file_size=st.st_size,
                        mtime_ns=st.st_mtime_ns,
                        stream_index=stream_index,
                        time_base=time_base,
                        display_pts=display_pts,
                        keyframe_indices=keyframe_indices,
                    )
    finally:
        container.close()

    with _video_index_cache_lock:
        _video_index_cache[cache_key] = result
        _video_index_cache.move_to_end(cache_key)
        while len(_video_index_cache) > _VIDEO_INDEX_CACHE_MAX:
            _video_index_cache.popitem(last=False)

    return result


def scan_video_indices(videos: Mapping[int, Path | str]) -> dict[int, VideoIndex]:
    """Scan packet indices for ``videos`` in parallel using the camera thread budget."""
    video_paths = {cam_id: Path(p) for cam_id, p in videos.items()}
    missing = {cam_id: str(p) for cam_id, p in video_paths.items() if not p.exists()}
    if missing:
        detail = "\n".join(f"  cam {cid}: {p}" for cid, p in missing.items())
        raise FileNotFoundError(f"Video files not found:\n{detail}")

    if not video_paths:
        return {}
    if len(video_paths) == 1:
        cam_id, path = next(iter(video_paths.items()))
        return {cam_id: scan_video_index(path)}

    max_workers, _ = camera_thread_budget(len(video_paths))
    results: dict[int, VideoIndex] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(scan_video_index, path): cam_id for cam_id, path in video_paths.items()}
        try:
            for future in concurrent.futures.as_completed(futures):
                cam_id = futures[future]
                results[cam_id] = future.result()
        except Exception:
            for f in futures:
                f.cancel()
            raise
    return results


class VideoProperties(TypedDict):
    """Video metadata returned by read_video_properties."""

    fps: float
    frame_count: int
    width: int
    height: int
    size: tuple[int, int]
    display_rotation: int


def _normalize_rotation_deg(angle_deg: float) -> int:
    """Normalize a rotation angle to integer degrees in (-180, 180]."""
    rounded = int(round(angle_deg)) % 360
    if rounded > 180:
        rounded -= 360
    return 0 if rounded == 0 else rounded


def _decode_display_matrix(raw_matrix: bytes | bytearray | memoryview) -> int | None:
    """Decode a 36-byte FFmpeg display matrix into CCW degrees in (-180, 180]."""
    if len(raw_matrix) != 36:
        return None
    mat = struct.unpack("=9i", raw_matrix)
    scale_x = math.hypot(mat[0], mat[3])
    scale_y = math.hypot(mat[1], mat[4])
    if scale_x <= 0 or scale_y <= 0:
        return None
    rot = -math.degrees(math.atan2(mat[1] / scale_y, mat[0] / scale_x))
    return _normalize_rotation_deg(rot)


def read_display_rotation(stream: VideoStream, *, probe_path: Path | None = None) -> int:
    """Read container display rotation in degrees (CCW to display upright).

    Matches FFmpeg's ``av_display_rotation_get`` convention (e.g. ``-90`` for
    portrait iPhone HEVC stored in landscape). Checks the stream's
    ``display_matrix`` coded side data first (PyAV >= 19.0), falls back to the
    legacy ``rotate`` stream metadata tag, and on PyAV < 19.0 (where
    ``coded_side_data`` is absent) probes the first decoded frame's
    ``DISPLAYMATRIX`` side data when ``probe_path`` is provided. Returns ``0``
    when unrotated.
    """
    has_coded_side_data = hasattr(stream.codec_context, "coded_side_data")
    if has_coded_side_data:
        coded_side_data = stream.codec_context.coded_side_data
        if isinstance(coded_side_data, Mapping):
            raw_matrix = coded_side_data.get("display_matrix")
            if isinstance(raw_matrix, (bytes, bytearray, memoryview)):
                decoded = _decode_display_matrix(raw_matrix)
                if decoded is not None:
                    return decoded

    rotate_tag = stream.metadata.get("rotate")
    if rotate_tag is not None:
        try:
            angle = float(rotate_tag)
        except ValueError:
            angle = float("nan")
        if math.isfinite(angle):
            # Legacy FFmpeg `rotate` metadata stores clockwise degrees; negate to match
            # av_display_rotation_get's counter-clockwise convention.
            return _normalize_rotation_deg(-angle)

    if not has_coded_side_data and probe_path is not None:
        try:
            with av.open(str(probe_path)) as probe_container:
                if probe_container.streams.video:
                    probe_stream = probe_container.streams.video[0]
                    first_frame = next(probe_container.decode(probe_stream), None)
                    if first_frame is not None:
                        side_data = first_frame.side_data.get("DISPLAYMATRIX")
                        if side_data is not None:
                            decoded = _decode_display_matrix(bytes(side_data))
                            if decoded is not None:
                                return decoded
        except Exception:
            logger.debug(f"Could not probe first-frame DISPLAYMATRIX for {probe_path}", exc_info=True)

    return 0


def read_video_dimensions(source_path: Path) -> tuple[int, int]:
    """Read a video's positive ``(width, height)`` without timing requirements.

    The recording-compatibility check only needs the pixel geometry.  In
    particular, it must remain useful for a video whose container does not
    report an FPS or frame count, which are validated separately when timing
    is loaded.
    """
    if not source_path.exists():
        raise FileNotFoundError(f"Video file not found: {source_path}")

    try:
        container = av.open(str(source_path))
    except Exception as e:
        raise ValueError(f"Could not open video file: {source_path}") from e

    try:
        if not container.streams.video:
            raise ValueError(f"No video stream found in: {source_path}")

        stream = container.streams.video[0]
        width, height = stream.width, stream.height
        if width <= 0 or height <= 0:
            raise ValueError(f"Could not determine positive video dimensions for: {source_path}")

        return width, height
    finally:
        container.close()


def read_video_properties(source_path: Path) -> VideoProperties:
    """Read video metadata (fps, frame_count, dimensions) via PyAV.

    Opens the video container briefly to inspect stream metadata,
    then closes it. No frames are decoded.

    Falls back to duration-based frame count when the container
    does not report stream.frames (same logic as FrameSource.frame_count).

    Raises:
        FileNotFoundError: If source_path does not exist.
        ValueError: If the file cannot be opened as video, has no video
            stream, or if fps/frame_count cannot be determined. All PyAV
            exceptions are wrapped as ValueError to preserve the caller
            contract.
    """
    if not source_path.exists():
        raise FileNotFoundError(f"Video file not found: {source_path}")

    logger.info(f"Reading video properties from: {source_path}")

    try:
        container = av.open(str(source_path))
    except Exception as e:
        raise ValueError(
            f"Could not open video file: {source_path}. The file may be corrupted or in an unsupported format."
        ) from e

    try:
        if not container.streams.video:
            raise ValueError(f"No video stream found in: {source_path}")

        stream = container.streams.video[0]

        # FPS from average_rate (rational number, e.g. 30000/1001)
        if stream.average_rate is None or float(stream.average_rate) <= 0:
            raise ValueError(
                f"Could not determine frame rate for: {source_path}. "
                f"The video file may be corrupted or in an unsupported format."
            )
        fps = float(stream.average_rate)

        # Frame count: prefer stream metadata, fall back to duration * fps.
        frame_count = stream.frames
        if frame_count == 0 and container.duration is not None:
            duration_seconds = container.duration / 1_000_000
            frame_count = int(duration_seconds * fps)

        if frame_count <= 0:
            raise ValueError(
                f"Could not determine frame count for: {source_path}. "
                f"stream.frames={stream.frames}, "
                f"container.duration={container.duration}"
            )

        width = stream.width
        height = stream.height
        display_rotation = read_display_rotation(stream, probe_path=source_path)

        return VideoProperties(
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            size=(width, height),
            display_rotation=display_rotation,
        )
    finally:
        container.close()
