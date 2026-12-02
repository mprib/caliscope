"""Pure domain types and TOML codec for workspace video sources and input overrides.

Zero Qt imports and zero filesystem I/O: path parsing and serialization operate
purely on declared path spellings without calling Path.resolve() or os.stat().
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from caliscope.core.workflow_status import WorkspaceIssue

_CAM_ID_KEY_PATTERN = re.compile(r"^(0|[1-9][0-9]*)$")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def normalize_workspace_dir(workspace_dir: Path) -> Path:
    """Anchor workspace path without resolving symlinks."""
    return workspace_dir.expanduser().absolute()


def anchor_declared_path(raw_path: str | Path, workspace_dir: Path) -> Path:
    """Resolve a declared relative path against workspace_dir without following symlinks."""
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path
    return normalize_workspace_dir(workspace_dir) / path


def format_path_for_settings(path: Path, workspace_dir: Path) -> str:
    """Store paths inside workspace_dir as relative POSIX strings, else absolute strings.

    Never calls Path.resolve() so symlink spelling is preserved across reloads.
    """
    ws = normalize_workspace_dir(workspace_dir)
    anchored = anchor_declared_path(path, ws)
    try:
        return anchored.relative_to(ws).as_posix()
    except ValueError:
        return str(anchored)


def validate_session_name(name: str) -> str | None:
    """Return an error message if a recording session name is invalid, else None."""
    if not name:
        return "Recording session name cannot be empty."
    if name in (".", ".."):
        return f"Recording session name '{name}' is not allowed."
    if "/" in name or "\\" in name:
        return f"Recording session name '{name}' must be a single folder name without path separators."
    if name.endswith((" ", ".")):
        return f"Recording session name '{name}' cannot end with a space or period."
    stem = name.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        return f"Recording session name '{name}' uses a Windows reserved device name."
    return None


def validate_camera_filename(filename: str) -> str | None:
    """Return an error message if a camera filename is not a valid bare filename, else None."""
    if not filename or not filename.strip():
        return "Camera filename cannot be empty."
    if filename != filename.strip():
        return f"Camera filename '{filename}' cannot have leading or trailing whitespace."
    if filename in (".", ".."):
        return f"Camera filename '{filename}' is not allowed."
    if "/" in filename or "\\" in filename:
        return f"Camera filename '{filename}' must be a bare filename without path separators."
    if filename.endswith((" ", ".")):
        return f"Camera filename '{filename}' cannot end with a space or period."
    return None


def _is_inside_outputs(path: Path, workspace_dir: Path) -> bool:
    """Pure lexical check whether a declared path targets <workspace>/outputs/."""
    ws = normalize_workspace_dir(workspace_dir)
    outputs_root = ws / "outputs"
    anchored = anchor_declared_path(path, ws)
    try:
        rel = anchored.relative_to(outputs_root)
        return ".." not in rel.parts
    except ValueError:
        return False


def _duplicate_key(path: Path, workspace_dir: Path) -> str:
    """Case-normalized absolute spelling for parse-time duplicate detection (no I/O)."""
    return os.path.normcase(str(anchor_declared_path(path, workspace_dir)))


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


@dataclass(frozen=True)
class InputSource:
    """Declared override for one video source.

    Exactly one of `folder` or `files` should be set for a valid source.
    Invalid TOML entries are represented with `issues` populated rather than
    raising on workspace open so the user can still repair them in the dialog.
    """

    folder: Path | None = None
    files: Mapping[int, Path] | None = None
    timestamps: Path | None = None
    issues: tuple[WorkspaceIssue, ...] = ()

    def __post_init__(self) -> None:
        if self.files is not None and not isinstance(self.files, MappingProxyType):
            object.__setattr__(self, "files", MappingProxyType(dict(self.files)))
        if not isinstance(self.issues, tuple):
            object.__setattr__(self, "issues", tuple(self.issues))

    @property
    def is_valid(self) -> bool:
        return not self.issues and ((self.folder is not None) ^ (self.files is not None))

    @property
    def is_folder_mode(self) -> bool:
        return self.is_valid and self.folder is not None

    @property
    def is_files_mode(self) -> bool:
        return self.is_valid and self.files is not None


@dataclass(frozen=True)
class InputPaths:
    """Declared input overrides loaded from project_settings.toml."""

    intrinsic: InputSource | None = None
    extrinsic: InputSource | None = None
    recordings: Mapping[str, InputSource] = field(default_factory=dict)
    camera_filenames: Mapping[int, str] = field(default_factory=dict)
    camera_filenames_issues: tuple[WorkspaceIssue, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.recordings, MappingProxyType):
            object.__setattr__(self, "recordings", MappingProxyType(dict(self.recordings)))
        if not isinstance(self.camera_filenames, MappingProxyType):
            object.__setattr__(self, "camera_filenames", MappingProxyType(dict(self.camera_filenames)))
        if not isinstance(self.camera_filenames_issues, tuple):
            object.__setattr__(self, "camera_filenames_issues", tuple(self.camera_filenames_issues))

    @property
    def has_overrides(self) -> bool:
        return (
            bool(self.camera_filenames)
            or self.intrinsic is not None
            or self.extrinsic is not None
            or bool(self.recordings)
        )

    def expected_filename(self, cam_id: int) -> str:
        """Return the configured bare filename for cam_id, or default cam_N.mp4."""
        if self.camera_filenames and cam_id in self.camera_filenames:
            return self.camera_filenames[cam_id]
        return f"cam_{cam_id}.mp4"


def _invalid_source(label: str, message: str) -> InputSource:
    return InputSource(
        issues=(
            WorkspaceIssue(
                code="invalid_input_config",
                message=f"Invalid [inputs.{label}] configuration in project_settings.toml: {message}",
                relative_path="project_settings.toml",
            ),
        )
    )


def _parse_input_source(raw: Any, workspace_dir: Path, label: str) -> InputSource:
    if not isinstance(raw, Mapping):
        return _invalid_source(label, "expected a TOML table.")

    raw_folder = raw.get("folder")
    raw_files = raw.get("files")
    raw_timestamps = raw.get("timestamps")

    if raw_folder is not None and raw_files is not None:
        return _invalid_source(label, "cannot specify both 'folder' and 'files'.")
    if raw_folder is None and raw_files is None:
        return _invalid_source(label, "must specify either 'folder' or 'files'.")

    issues: list[WorkspaceIssue] = []

    timestamps_path: Path | None = None
    if raw_timestamps is not None:
        if not isinstance(raw_timestamps, str) or not raw_timestamps.strip():
            issues.append(
                WorkspaceIssue(
                    code="invalid_input_config",
                    message=f"Invalid [inputs.{label}].timestamps: expected a non-empty file path string.",
                    relative_path="project_settings.toml",
                )
            )
        else:
            timestamps_path = anchor_declared_path(raw_timestamps, workspace_dir)
            if _is_inside_outputs(timestamps_path, workspace_dir):
                issues.append(
                    WorkspaceIssue(
                        code="invalid_input_config",
                        message=f"Invalid [inputs.{label}].timestamps: cannot point inside outputs/.",
                        relative_path="project_settings.toml",
                    )
                )

    if raw_folder is not None:
        if not isinstance(raw_folder, str) or not raw_folder.strip():
            return _invalid_source(label, "'folder' must be a non-empty path string.")
        folder_path = anchor_declared_path(raw_folder, workspace_dir)
        if _is_inside_outputs(folder_path, workspace_dir):
            issues.append(
                WorkspaceIssue(
                    code="invalid_input_config",
                    message=f"Invalid [inputs.{label}].folder: cannot point inside outputs/.",
                    relative_path="project_settings.toml",
                )
            )
        return InputSource(folder=folder_path, timestamps=timestamps_path, issues=tuple(issues))

    # Explicit files mode
    if not isinstance(raw_files, Mapping) or not raw_files:
        return _invalid_source(label, "'files' must be a non-empty table mapping camera IDs to file paths.")

    parsed_files: dict[int, Path] = {}
    seen_paths: dict[str, int] = {}
    for raw_key, raw_val in raw_files.items():
        key_str = str(raw_key)
        if not isinstance(raw_key, str) or not _CAM_ID_KEY_PATTERN.match(key_str):
            issues.append(
                WorkspaceIssue(
                    code="invalid_input_config",
                    message=(
                        f"Invalid camera ID key '{raw_key}' in [inputs.{label}.files]: "
                        "use canonical integers ('0', '1', ...)."
                    ),
                    relative_path="project_settings.toml",
                )
            )
            continue
        if not isinstance(raw_val, str) or not raw_val.strip():
            issues.append(
                WorkspaceIssue(
                    code="invalid_input_config",
                    message=f"Invalid file path for camera {key_str} in [inputs.{label}.files].",
                    relative_path="project_settings.toml",
                )
            )
            continue
        cam_id = int(key_str)
        file_path = anchor_declared_path(raw_val, workspace_dir)
        if _is_inside_outputs(file_path, workspace_dir):
            issues.append(
                WorkspaceIssue(
                    code="invalid_input_config",
                    message=(
                        f"Invalid path for camera {cam_id} in [inputs.{label}.files]: cannot point inside outputs/."
                    ),
                    relative_path="project_settings.toml",
                )
            )
            continue
        dup_key = _duplicate_key(file_path, workspace_dir)
        if dup_key in seen_paths:
            other_cam = seen_paths[dup_key]
            issues.append(
                WorkspaceIssue(
                    code="invalid_input_config",
                    message=(
                        f"Duplicate video path in [inputs.{label}.files]: "
                        f"camera {cam_id} and camera {other_cam} both point to {raw_val}."
                    ),
                    relative_path="project_settings.toml",
                )
            )
            continue
        seen_paths[dup_key] = cam_id
        parsed_files[cam_id] = file_path

    return InputSource(files=parsed_files, timestamps=timestamps_path, issues=tuple(issues))


def parse_input_paths(raw_inputs: Any, workspace_dir: Path) -> InputPaths:
    """Parse the optional `[inputs]` table from project_settings.toml without raising."""
    if raw_inputs is None:
        return InputPaths()
    if not isinstance(raw_inputs, Mapping):
        issue = WorkspaceIssue(
            code="invalid_input_config",
            message="Invalid [inputs] section in project_settings.toml: expected a table.",
            relative_path="project_settings.toml",
        )
        return InputPaths(extrinsic=InputSource(issues=(issue,)))

    intrinsic: InputSource | None = None
    if "intrinsic" in raw_inputs and raw_inputs["intrinsic"] is not None:
        intrinsic = _parse_input_source(raw_inputs["intrinsic"], workspace_dir, "intrinsic")

    extrinsic: InputSource | None = None
    if "extrinsic" in raw_inputs and raw_inputs["extrinsic"] is not None:
        extrinsic = _parse_input_source(raw_inputs["extrinsic"], workspace_dir, "extrinsic")

    recordings: dict[str, InputSource] = {}
    raw_recordings = raw_inputs.get("recordings")
    if isinstance(raw_recordings, Mapping):
        seen_casefold: dict[str, str] = {}
        for name, raw_source in raw_recordings.items():
            name_str = str(name)
            name_err = validate_session_name(name_str)
            if name_err is not None:
                recordings[name_str] = _invalid_source(f"recordings.{name_str}", name_err)
                continue
            folded = name_str.casefold()
            if folded in seen_casefold:
                other = seen_casefold[folded]
                msg = f"Recording session names '{other}' and '{name_str}' collide case-insensitively."
                recordings[name_str] = _invalid_source(f"recordings.{name_str}", msg)
                recordings[other] = _invalid_source(f"recordings.{other}", msg)
                continue
            seen_casefold[folded] = name_str
            recordings[name_str] = _parse_input_source(raw_source, workspace_dir, f"recordings.{name_str}")
    elif raw_recordings is not None:
        recordings["_invalid"] = _invalid_source("recordings", "expected a table of named recording sessions.")

    camera_filenames: dict[int, str] = {}
    camera_filenames_issues: list[WorkspaceIssue] = []
    raw_cam_names = raw_inputs.get("camera_filenames")
    if isinstance(raw_cam_names, Mapping):
        seen_names: dict[str, int] = {}
        for raw_key, raw_val in raw_cam_names.items():
            key_str = str(raw_key)
            if not isinstance(raw_key, str) or not _CAM_ID_KEY_PATTERN.match(key_str):
                camera_filenames_issues.append(
                    WorkspaceIssue(
                        code="invalid_input_config",
                        message=(
                            f"Invalid camera ID key '{raw_key}' in [inputs.camera_filenames]: "
                            "use canonical integers ('0', '1', ...)."
                        ),
                        relative_path="project_settings.toml",
                    )
                )
                continue
            if not isinstance(raw_val, str):
                camera_filenames_issues.append(
                    WorkspaceIssue(
                        code="invalid_input_config",
                        message=(
                            f"Invalid filename for camera {key_str} in [inputs.camera_filenames]: expected a string."
                        ),
                        relative_path="project_settings.toml",
                    )
                )
                continue
            fname_err = validate_camera_filename(raw_val)
            if fname_err is not None:
                camera_filenames_issues.append(
                    WorkspaceIssue(
                        code="invalid_input_config",
                        message=f"Invalid [inputs.camera_filenames] entry for camera {key_str}: {fname_err}",
                        relative_path="project_settings.toml",
                    )
                )
                continue
            cam_id = int(key_str)
            folded = raw_val.casefold()
            if folded in seen_names:
                camera_filenames_issues.append(
                    WorkspaceIssue(
                        code="invalid_input_config",
                        message=(
                            f"Duplicate filename in [inputs.camera_filenames]: "
                            f"camera {seen_names[folded]} and camera {cam_id} both use '{raw_val}'."
                        ),
                        relative_path="project_settings.toml",
                    )
                )
                continue
            seen_names[folded] = cam_id
            camera_filenames[cam_id] = raw_val
    elif raw_cam_names is not None:
        camera_filenames_issues.append(
            WorkspaceIssue(
                code="invalid_input_config",
                message="Invalid [inputs.camera_filenames] section: expected a table mapping camera IDs to filenames.",
                relative_path="project_settings.toml",
            )
        )

    return InputPaths(
        intrinsic=intrinsic,
        extrinsic=extrinsic,
        recordings=recordings,
        camera_filenames=camera_filenames,
        camera_filenames_issues=tuple(camera_filenames_issues),
    )


def _serialize_input_source(source: InputSource, workspace_dir: Path) -> dict[str, Any] | None:
    data: dict[str, Any] = {}
    if source.folder is not None:
        data["folder"] = format_path_for_settings(source.folder, workspace_dir)
    elif source.files is not None:
        files_dict = {
            str(cam_id): format_path_for_settings(path, workspace_dir) for cam_id, path in sorted(source.files.items())
        }
        if files_dict:
            data["files"] = files_dict
    if source.timestamps is not None:
        data["timestamps"] = format_path_for_settings(source.timestamps, workspace_dir)
    return data or None


def serialize_input_paths(inputs: InputPaths, workspace_dir: Path) -> dict[str, Any] | None:
    """Serialize InputPaths to a TOML-ready dict, omitting None values and empty tables."""
    data: dict[str, Any] = {}
    if inputs.camera_filenames:
        data["camera_filenames"] = {str(cam_id): fname for cam_id, fname in sorted(inputs.camera_filenames.items())}
    if inputs.intrinsic is not None:
        serialized = _serialize_input_source(inputs.intrinsic, workspace_dir)
        if serialized:
            data["intrinsic"] = serialized
    if inputs.extrinsic is not None:
        serialized = _serialize_input_source(inputs.extrinsic, workspace_dir)
        if serialized:
            data["extrinsic"] = serialized
    if inputs.recordings:
        recs: dict[str, Any] = {}
        for name, source in sorted(inputs.recordings.items()):
            serialized = _serialize_input_source(source, workspace_dir)
            if serialized:
                recs[name] = serialized
        if recs:
            data["recordings"] = recs
    return data or None
