"""Pure domain types for workspace video sources and resolved media sets."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True)
class VideoSet:
    """Resolved view of one logical video source passed to consumers.

    Carries concrete per-camera video paths plus an optional timestamps CSV path
    so media consumers never construct `directory / f"cam_{cam_id}.mp4"` themselves.
    """

    videos: Mapping[int, Path]
    timestamps: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.videos, MappingProxyType):
            object.__setattr__(self, "videos", MappingProxyType(dict(self.videos)))
