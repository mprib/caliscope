"""Lightweight, dependency-free progress protocols for core caliscope functions.

Core modules import ``ProgressCallback`` from here instead of ``caliscope.reporting``
so they stay free of Rich and terminal-UI dependencies.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ProgressCallback(Protocol):
    """Protocol for reporting per-camera frame extraction progress.

    Core functions call these methods without knowing whether the
    implementation is Rich, logging, or a no-op.
    """

    def on_video_start(self, cam_id: int, total_frames: int) -> None:
        """Called when extraction begins for a camera's video."""
        ...

    def on_frame(self, cam_id: int, frame_index: int, n_points: int) -> None:
        """Called after each frame is processed (1-based completed count)."""
        ...

    def on_video_complete(self, cam_id: int) -> None:
        """Called when extraction finishes for a camera's video."""
        ...

    def on_info(self, message: str) -> None:
        """Called to emit a non-progress informational message."""
        ...
