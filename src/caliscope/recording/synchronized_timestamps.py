"""Multi-camera temporal alignment for synchronized recordings.

SynchronizedTimestamps wraps FrameTimestamps and derives the discrete
nearest-neighbor sync mapping (which frames across cameras correspond to the
same moment in time). Internal to ``caliscope.recording``; public callers pass
``FrameTimestamps`` instead.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from statistics import mean
from typing import ClassVar, Self

from caliscope.core.frame_timestamps import FrameTimestamps, _validate_cam_id
from caliscope.core.workspace_paths import VideoSet

logger = logging.getLogger(__name__)

# Internal type alias for the sync mapping
_SyncMapping = dict[int, dict[int, int | None]]

# Fallback rate when no camera yields a usable frame rate (e.g. single-frame recordings).
# Used only for the overlay-video writer, a QA artifact, so a sane default is harmless.
_DEFAULT_FPS_FALLBACK = 30.0


@dataclass(frozen=True)
class SynchronizedTimestamps:
    """Nearest-neighbor temporal alignment of a multi-camera recording.

    Wraps ``FrameTimestamps`` and lazily computes the discrete sync mapping
    (which decoded frame from each camera belongs to each sync group).
    """

    frame_timestamps: FrameTimestamps

    __hash__: ClassVar[None] = None  # type: ignore[assignment]

    # -------------------------------------------------------------------------
    # Query methods
    # -------------------------------------------------------------------------

    @cached_property
    def sync_indices(self) -> list[int]:
        """Sorted list of valid sync indices."""
        return sorted(self._cache.keys())

    @property
    def cam_ids(self) -> list[int]:
        """Camera IDs in this recording, sorted."""
        return list(self.frame_timestamps.cam_ids)

    def frame_for(self, sync_index: int, cam_id: int) -> int | None:
        """Frame index for a camera at a sync index. None if dropped."""
        return self._cache[sync_index][cam_id]

    def time_for(self, cam_id: int, frame_index: int) -> float:
        """Wall-clock timestamp for a camera's frame."""
        return self.frame_timestamps.time_for(cam_id, frame_index)

    @property
    def mean_fps(self) -> float:
        """Mean capture frame rate across cameras, derived from frame-time spans.

        For the overlay-video writer's playback rate. Never returns 0/inf or raises:
        a camera with fewer than two frames or a non-positive time span is skipped,
        and if no camera yields a usable rate the result falls back to a sane default.
        """
        per_camera_fps: list[float] = []
        for cam_id in self.frame_timestamps.cam_ids:
            times = list(self.frame_timestamps.frame_times_for(cam_id).values())
            if len(times) < 2:
                continue
            span = times[-1] - times[0]
            if span <= 0:
                continue
            per_camera_fps.append((len(times) - 1) / span)

        if not per_camera_fps:
            return _DEFAULT_FPS_FALLBACK
        return mean(per_camera_fps)

    # -------------------------------------------------------------------------
    # Internal
    # -------------------------------------------------------------------------

    @cached_property
    def _cache(self) -> _SyncMapping:
        """Sync mapping computed from camera timestamps. Private."""
        return self._compute_sync_mapping()

    def _compute_sync_mapping(self) -> _SyncMapping:
        """Greedy forward-pass sync algorithm.

        Reads from frame_timestamps and computes which frame from each camera
        belongs to each sync group, handling dropped frames and slight
        timing differences.
        """
        cam_ids = list(self.frame_timestamps.cam_ids)
        frame_indices_by_cam: dict[int, list[int]] = {}
        frames_by_cam: dict[int, list[float]] = {}
        for cam_id in cam_ids:
            frame_times = self.frame_timestamps.frame_times_for(cam_id)
            sorted_indices = sorted(frame_times.keys())
            frame_indices_by_cam[cam_id] = sorted_indices
            frames_by_cam[cam_id] = [frame_times[i] for i in sorted_indices]

        cursors = {cam_id: 0 for cam_id in cam_ids}

        sync_map: _SyncMapping = {}
        sync_index = 0

        while any(cursors[c] < len(frames_by_cam[c]) for c in cam_ids):
            candidates: dict[int, float] = {}
            for cam_id in cam_ids:
                if cursors[cam_id] < len(frames_by_cam[cam_id]):
                    candidates[cam_id] = frames_by_cam[cam_id][cursors[cam_id]]

            if not candidates:
                break

            earliest_next: dict[int, float] = {}
            latest_current: dict[int, float] = {}

            for cam_id in cam_ids:
                earliest_next[cam_id] = _earliest_next_frame(cam_id, cursors, frames_by_cam)
                latest_current[cam_id] = _latest_current_frame(cam_id, cursors, frames_by_cam)

            assigned: dict[int, int | None] = {}
            for cam_id in cam_ids:
                if cam_id not in candidates:
                    assigned[cam_id] = None
                    continue

                frame_time = candidates[cam_id]
                current_frame_index = frame_indices_by_cam[cam_id][cursors[cam_id]]

                if frame_time > earliest_next[cam_id]:
                    assigned[cam_id] = None
                    continue

                delta_to_next = earliest_next[cam_id] - frame_time
                delta_to_current = frame_time - latest_current[cam_id]

                if delta_to_next < delta_to_current:
                    assigned[cam_id] = None
                    continue

                assigned[cam_id] = current_frame_index
                cursors[cam_id] += 1

            if any(v is not None for v in assigned.values()):
                sync_map[sync_index] = assigned
                sync_index += 1
            else:
                if candidates:
                    min_cam = min(candidates.keys(), key=lambda c: candidates[c])
                    cursors[min_cam] += 1

        return sync_map

    # -------------------------------------------------------------------------
    # Factory methods
    # -------------------------------------------------------------------------

    @classmethod
    def from_video_set(cls, video_set: VideoSet, cam_ids: Sequence[int]) -> Self:
        """Load timestamps from a resolved VideoSet (CSV if present, else in-memory inference)."""
        validated_cam_ids = [_validate_cam_id(c) for c in cam_ids]
        if not validated_cam_ids:
            raise ValueError("No cam_ids provided: cannot build timestamps")

        video_paths: dict[int, Path] = {}
        for cam_id in validated_cam_ids:
            video_path = video_set.videos.get(cam_id)
            if video_path is None:
                raise ValueError(f"Video file not configured for cam_{cam_id}")
            if not video_path.exists():
                raise FileNotFoundError(f"Video file not found for cam_{cam_id}: {video_path}")
            video_paths[cam_id] = video_path

        if video_set.timestamps is not None:
            logger.debug(f"Loading timestamps from CSV: {video_set.timestamps}")
            frame_timestamps = FrameTimestamps.from_csv(video_set.timestamps)
            missing = set(video_paths) - set(frame_timestamps.cam_ids)
            if missing:
                raise ValueError(f"Timestamps have no entry for cameras {sorted(missing)}")
            if len(frame_timestamps.cam_ids) == len(video_paths):
                return cls(frame_timestamps)
            return cls(frame_timestamps.select(video_paths.keys()))

        logger.info("No timestamps.csv provided, inferring timestamps from videos in memory")
        return cls(FrameTimestamps.from_videos(video_paths))


# -------------------------------------------------------------------------
# Module-level helpers (used by _compute_sync_mapping)
# -------------------------------------------------------------------------


def _earliest_next_frame(cam_id: int, cursors: dict[int, int], frames_by_cam: dict[int, list[float]]) -> float:
    """Get minimum frame_time of NEXT frames from OTHER cameras."""
    times = []
    for c in cursors:
        if c == cam_id:
            continue
        next_index = cursors[c] + 1
        if next_index < len(frames_by_cam[c]):
            times.append(frames_by_cam[c][next_index])
    return min(times) if times else float("inf")


def _latest_current_frame(cam_id: int, cursors: dict[int, int], frames_by_cam: dict[int, list[float]]) -> float:
    """Get maximum frame_time of CURRENT frames from OTHER cameras."""
    times = []
    for c in cursors:
        if c == cam_id:
            continue
        current_index = cursors[c]
        if current_index < len(frames_by_cam[c]):
            times.append(frames_by_cam[c][current_index])
    return max(times) if times else float("-inf")
