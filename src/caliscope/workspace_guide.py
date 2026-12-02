import errno
import logging
import os
import re
import stat
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from caliscope.cameras.camera_array import CameraArray
from caliscope.core.workflow_status import WorkspaceIssue
from caliscope.core.workspace_paths import (
    InputPaths,
    InputSource,
    VideoSet,
    normalize_workspace_dir,
)

logger = logging.getLogger(__name__)

_CAMERA_VIDEO_PATTERN = re.compile(r"^cam_(0|[1-9][0-9]*)\.mp4$")
_CAMERA_DIRECTORY_PATTERN = re.compile(r"^cam_(0|[1-9][0-9]*)$")
_WINERROR_CANT_RESOLVE_FILENAME = 1921  # Windows symlink loop / max reparse depth

_PathKind = Literal["file", "dir", "missing", "broken_symlink", "symlink_loop", "unreadable", "other"]


def probe_path(path: Path) -> _PathKind:
    """Classify a path without calling Path.resolve() (safe on symlink loops and EACCES)."""
    try:
        st = path.stat()
    except OSError as exc:
        if exc.errno == errno.ELOOP or getattr(exc, "winerror", None) == _WINERROR_CANT_RESOLVE_FILENAME:
            return "symlink_loop"
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            try:
                if path.is_symlink():
                    return "broken_symlink"
            except OSError:
                return "unreadable"
            return "missing"
        return "unreadable"
    if stat.S_ISREG(st.st_mode):
        return "file"
    if stat.S_ISDIR(st.st_mode):
        return "dir"
    return "other"


@dataclass(frozen=True)
class CameraVideoAssessment:
    """Snapshot of camera videos for one logical source."""

    camera_ids: tuple[int, ...]
    missing_camera_ids: tuple[int, ...]
    issues: tuple[WorkspaceIssue, ...]

    @property
    def is_ready(self) -> bool:
        """Whether the source contains a complete, unambiguous camera set."""
        return bool(self.camera_ids) and not self.missing_camera_ids and not self.issues


class WorkspaceGuide:
    """Single authority for workspace input/output paths and derived filesystem status.

    Maintains no mutable domain state; queries the filesystem on demand using
    declared InputPaths overrides (or standard workspace defaults when None).
    """

    def __init__(self, workspace_dir: Path, inputs: InputPaths | None = None) -> None:
        self.workspace_dir = normalize_workspace_dir(workspace_dir)
        self.inputs = inputs if inputs is not None else InputPaths()

        # Default workspace directories
        self.calibration_dir = Path(self.workspace_dir, "calibration")
        self.targets_dir = Path(self.workspace_dir, "calibration", "targets")
        self.intrinsic_dir = Path(self.workspace_dir, "calibration", "intrinsic")
        self.extrinsic_dir = Path(self.workspace_dir, "calibration", "extrinsic")
        self.recording_dir = Path(self.workspace_dir, "recordings")

        # Generated outputs always live under <workspace>/outputs/ so input
        # video directories remain strictly read-only.
        self.outputs_dir = Path(self.workspace_dir, "outputs")
        self.intrinsic_reports_dir = Path(self.outputs_dir, "intrinsic", "reports")
        self.extrinsic_output_dir = Path(self.outputs_dir, "extrinsic")
        self.capture_volume_dir = Path(self.extrinsic_output_dir, "capture_volume")
        self.recordings_output_dir = Path(self.outputs_dir, "recordings")

    # -------------------------------------------------------------------------
    # Output paths
    # -------------------------------------------------------------------------

    def extrinsic_image_points_path(self, tracker_name: str) -> Path:
        """Path to 2D observations persisted by extrinsic extraction."""
        return self.extrinsic_output_dir / tracker_name / "image_points.csv"

    def recording_output_dir(self, session_name: str, tracker_name: str) -> Path:
        """Directory where reconstruction artifacts for a recording session live."""
        return self.recordings_output_dir / session_name / tracker_name

    def recording_xyz_path(self, session_name: str, tracker_name: str) -> Path:
        """Path to the primary 3D xyz CSV output for a recording session."""
        return self.recording_output_dir(session_name, tracker_name) / f"xyz_{tracker_name}.csv"

    # -------------------------------------------------------------------------
    # Path formatting & folder resolution
    # -------------------------------------------------------------------------

    def display_path(self, path: Path) -> str:
        """Format path relative to workspace when inside it, otherwise as absolute string."""
        try:
            return path.relative_to(self.workspace_dir).as_posix()
        except ValueError:
            return str(path)

    def _relative_path(self, path: Path) -> str:
        return self.display_path(path)

    def _folder_for_source(self, source: InputSource | None, default_dir: Path) -> Path | None:
        if source is None:
            return default_dir
        if not source.is_valid:
            return None
        if source.folder is not None:
            return source.folder
        if source.files:
            parents = {path.parent for path in source.files.values()}
            if len(parents) == 1:
                return next(iter(parents))
        return None

    def intrinsic_folder(self) -> Path | None:
        """Single folder for intrinsic videos if applicable, else None."""
        return self._folder_for_source(self.inputs.intrinsic, self.intrinsic_dir)

    def extrinsic_folder(self) -> Path | None:
        """Single folder for extrinsic videos if applicable, else None."""
        return self._folder_for_source(self.inputs.extrinsic, self.extrinsic_dir)

    def recording_folder(self, session_name: str) -> Path | None:
        """Single folder for a recording session if applicable, else None."""
        source = self.inputs.recordings.get(session_name)
        if source is not None:
            return self._folder_for_source(source, self.recording_dir / session_name)
        candidate = self.recording_dir / session_name
        return candidate if probe_path(candidate) == "dir" else None

    # -------------------------------------------------------------------------
    # VideoSet resolution
    # -------------------------------------------------------------------------

    def expected_filename_for(self, cam_id: int) -> str:
        """Return the expected bare filename for cam_id (custom map or cam_N.mp4)."""
        return self.inputs.expected_filename(cam_id)

    def _folder_video_set(self, directory: Path, *, include_timestamps: bool = True) -> VideoSet:
        videos: dict[int, Path] = {}
        if self.inputs.camera_filenames:
            if probe_path(directory) == "dir":
                for cam_id, filename in sorted(self.inputs.camera_filenames.items()):
                    candidate = directory / filename
                    if probe_path(candidate) == "file":
                        videos[cam_id] = candidate
        else:
            for cam_id in self.get_cam_ids_in_dir(directory):
                videos[cam_id] = directory / f"cam_{cam_id}.mp4"
        timestamps: Path | None = None
        if include_timestamps:
            ts_path = directory / "timestamps.csv"
            if probe_path(ts_path) == "file":
                timestamps = ts_path
        return VideoSet(videos=videos, timestamps=timestamps)

    def _source_video_set(
        self,
        source: InputSource | None,
        default_dir: Path,
        *,
        include_timestamps: bool = True,
    ) -> VideoSet:
        if source is None:
            return self._folder_video_set(default_dir, include_timestamps=include_timestamps)
        if not source.is_valid:
            return VideoSet(videos={}, timestamps=None)
        if source.folder is not None:
            vs = self._folder_video_set(source.folder, include_timestamps=include_timestamps)
            if include_timestamps and source.timestamps is not None:
                return VideoSet(videos=vs.videos, timestamps=source.timestamps)
            return vs
        assert source.files is not None
        return VideoSet(
            videos=dict(source.files),
            timestamps=source.timestamps if include_timestamps else None,
        )

    def intrinsic_video_set(self) -> VideoSet:
        """Resolve intrinsic camera video paths (intrinsic videos never use timestamps.csv)."""
        return self._source_video_set(self.inputs.intrinsic, self.intrinsic_dir, include_timestamps=False)

    def extrinsic_video_set(self) -> VideoSet:
        """Resolve extrinsic camera video paths and optional timestamps.csv."""
        return self._source_video_set(self.inputs.extrinsic, self.extrinsic_dir, include_timestamps=True)

    def recording_video_set(self, session_name: str) -> VideoSet:
        """Resolve video paths and optional timestamps.csv for one recording session."""
        source = self.inputs.recordings.get(session_name)
        return self._source_video_set(source, self.recording_dir / session_name, include_timestamps=True)

    # -------------------------------------------------------------------------
    # Symlink-safe assessment helpers
    # -------------------------------------------------------------------------

    def _issue_for_bad_path(self, path: Path, kind: _PathKind, *, label: str) -> WorkspaceIssue | None:
        display = self.display_path(path)
        if kind == "broken_symlink":
            return WorkspaceIssue(
                code="broken_symlink",
                message=f"Broken symlink for {label}: {display}.",
                relative_path=display,
            )
        if kind == "symlink_loop":
            return WorkspaceIssue(
                code="symlink_loop",
                message=f"Symlink loop detected for {label}: {display}.",
                relative_path=display,
            )
        if kind == "unreadable":
            return WorkspaceIssue(
                code="unreadable_path",
                message=f"Cannot read {label}: {display}.",
                relative_path=display,
            )
        return None

    def _check_folder_timestamps(self, directory: Path) -> list[WorkspaceIssue]:
        ts_path = directory / "timestamps.csv"
        kind = probe_path(ts_path)
        issue = self._issue_for_bad_path(ts_path, kind, label="timestamps.csv")
        return [issue] if issue is not None else []

    def _check_explicit_timestamps(self, timestamps_path: Path | None) -> list[WorkspaceIssue]:
        if timestamps_path is None:
            return []
        kind = probe_path(timestamps_path)
        if kind == "file":
            return []
        bad = self._issue_for_bad_path(timestamps_path, kind, label="timestamps file")
        if bad is not None:
            return [bad]
        display = self.display_path(timestamps_path)
        return [
            WorkspaceIssue(
                code="missing_timestamps",
                message=f"Configured timestamps file is missing: {display}.",
                relative_path=display,
            )
        ]

    def get_cam_ids_in_dir(self, directory: Path) -> list[int]:
        """Return sorted integer camera IDs from canonical cam_N.mp4 files in directory."""
        return list(self.assess_camera_videos(directory, ()).camera_ids)

    def assess_camera_videos(
        self,
        directory: Path,
        expected_cam_ids: Collection[int],
        *,
        check_timestamps: bool = False,
    ) -> CameraVideoAssessment:
        """Assess camera video files in any directory against a camera set.

        When project-wide `[inputs.camera_filenames]` is configured, resolves each
        `(cam_id, filename)` directly inside `directory`. Otherwise scans direct-child
        `cam_N.mp4` files.
        """
        camera_ids: list[int] = []
        file_issues: list[WorkspaceIssue] = list(self.inputs.camera_filenames_issues)
        broken_cam_ids: set[int] = set()

        dir_kind = probe_path(directory)
        if dir_kind in ("broken_symlink", "symlink_loop", "unreadable"):
            issue = self._issue_for_bad_path(directory, dir_kind, label="video folder")
            if issue is not None:
                file_issues.append(issue)
        elif dir_kind == "dir":
            if self.inputs.camera_filenames:
                existing_paths: list[tuple[int, Path]] = []
                for cam_id, filename in sorted(self.inputs.camera_filenames.items()):
                    path = directory / filename
                    entry_kind = probe_path(path)
                    if entry_kind == "file":
                        camera_ids.append(cam_id)
                        existing_paths.append((cam_id, path))
                    elif entry_kind in ("broken_symlink", "symlink_loop", "unreadable"):
                        broken_cam_ids.add(cam_id)
                        issue = self._issue_for_bad_path(path, entry_kind, label=filename)
                        if issue is not None:
                            file_issues.append(issue)
                # Catch symlink aliases within the folder pointing to the same underlying file
                for i, (cam_a, path_a) in enumerate(existing_paths):
                    for cam_b, path_b in existing_paths[i + 1 :]:
                        try:
                            if os.path.samefile(path_a, path_b):
                                display = self.display_path(path_b)
                                file_issues.append(
                                    WorkspaceIssue(
                                        code="duplicate_camera_video",
                                        message=(
                                            f"Camera {cam_a} and camera {cam_b} point to the same "
                                            f"video file ({display})."
                                        ),
                                        relative_path=display,
                                    )
                                )
                        except OSError:
                            pass
            else:
                try:
                    entries = sorted(directory.iterdir(), key=lambda item: item.name.casefold())
                except OSError as exc:
                    code = "symlink_loop" if exc.errno == errno.ELOOP else "unreadable_path"
                    display = self.display_path(directory)
                    file_issues.append(
                        WorkspaceIssue(
                            code=code,
                            message=f"Cannot read video folder {display}: {exc.strerror or exc}.",
                            relative_path=display,
                        )
                    )
                    entries = []

                for path in entries:
                    entry_kind = probe_path(path)
                    match = _CAMERA_VIDEO_PATTERN.fullmatch(path.name)

                    if entry_kind in ("broken_symlink", "symlink_loop", "unreadable"):
                        if match is not None or path.suffix.casefold() == ".mp4":
                            if match is not None:
                                broken_cam_ids.add(int(match.group(1)))
                            issue = self._issue_for_bad_path(path, entry_kind, label=path.name)
                            if issue is not None:
                                file_issues.append(issue)
                        continue

                    if entry_kind != "file":
                        continue

                    if match is not None:
                        camera_ids.append(int(match.group(1)))
                        continue

                    if path.suffix.casefold() != ".mp4":
                        continue

                    relative_path = self.display_path(path)
                    if path.name.casefold().startswith("cam"):
                        file_issues.append(
                            WorkspaceIssue(
                                code="malformed_camera_filename",
                                message=f"{relative_path} looks like a camera video but must be named cam_N.mp4.",
                                relative_path=relative_path,
                            )
                        )
                    else:
                        file_issues.append(
                            WorkspaceIssue(
                                code="unexpected_mp4",
                                message=f"{relative_path} is an unexpected MP4. Only cam_N.mp4 files belong here.",
                                relative_path=relative_path,
                            )
                        )

            if check_timestamps:
                file_issues.extend(self._check_folder_timestamps(directory))

        actual_ids = set(camera_ids)
        expected_ids = set(expected_cam_ids)
        missing_ids = tuple(sorted(expected_ids - actual_ids))
        missing_issues = tuple(
            WorkspaceIssue(
                code="missing_camera_video",
                message=f"Missing {self.display_path(directory / self.expected_filename_for(cam_id))}.",
                relative_path=self.display_path(directory / self.expected_filename_for(cam_id)),
            )
            for cam_id in missing_ids
            if cam_id not in broken_cam_ids
        )

        unexpected_issues: list[WorkspaceIssue] = []
        if expected_ids:
            for cam_id in sorted(actual_ids - expected_ids):
                relative_path = self.display_path(directory / self.expected_filename_for(cam_id))
                unexpected_issues.append(
                    WorkspaceIssue(
                        code="unexpected_mp4",
                        message=f"{relative_path} does not match the workspace camera set.",
                        relative_path=relative_path,
                    )
                )

        return CameraVideoAssessment(
            camera_ids=tuple(sorted(actual_ids)),
            missing_camera_ids=missing_ids,
            issues=(*missing_issues, *unexpected_issues, *file_issues),
        )

    def assess_files_source(
        self,
        source: InputSource,
        expected_cam_ids: Collection[int],
        *,
        check_timestamps: bool = False,
    ) -> CameraVideoAssessment:
        """Assess an explicit cam_id -> Path InputSource."""
        if not source.is_valid:
            return CameraVideoAssessment(
                camera_ids=(),
                missing_camera_ids=tuple(sorted(set(expected_cam_ids))),
                issues=source.issues,
            )

        assert source.files is not None
        declared_ids = set(source.files.keys())
        expected_ids = set(expected_cam_ids) | declared_ids

        available_ids: list[int] = []
        issues: list[WorkspaceIssue] = []
        existing_paths: list[tuple[int, Path]] = []

        for cam_id in sorted(expected_ids):
            path = source.files.get(cam_id)
            if path is None:
                issues.append(
                    WorkspaceIssue(
                        code="missing_camera_video",
                        message=f"No video file configured for camera {cam_id}.",
                        relative_path="project_settings.toml",
                    )
                )
                continue

            kind = probe_path(path)
            if kind == "file":
                available_ids.append(cam_id)
                existing_paths.append((cam_id, path))
            else:
                bad = self._issue_for_bad_path(path, kind, label=f"camera {cam_id}")
                if bad is not None:
                    issues.append(bad)
                else:
                    display = self.display_path(path)
                    issues.append(
                        WorkspaceIssue(
                            code="missing_camera_video",
                            message=f"Missing video for camera {cam_id}: {display}.",
                            relative_path=display,
                        )
                    )

        # Runtime alias detection via os.path.samefile (catches symlinks pointing to same file)
        for i, (cam_a, path_a) in enumerate(existing_paths):
            for cam_b, path_b in existing_paths[i + 1 :]:
                try:
                    if os.path.samefile(path_a, path_b):
                        display = self.display_path(path_b)
                        issues.append(
                            WorkspaceIssue(
                                code="duplicate_camera_video",
                                message=f"Camera {cam_a} and camera {cam_b} point to the same video file ({display}).",
                                relative_path=display,
                            )
                        )
                except OSError:
                    pass

        if check_timestamps:
            issues.extend(self._check_explicit_timestamps(source.timestamps))

        actual_ids = set(available_ids)
        missing_ids = tuple(sorted(expected_ids - actual_ids))
        return CameraVideoAssessment(
            camera_ids=tuple(sorted(actual_ids)),
            missing_camera_ids=missing_ids,
            issues=tuple(issues),
        )

    def _assess_source(
        self,
        source: InputSource | None,
        default_dir: Path,
        expected_cam_ids: Collection[int],
        *,
        check_timestamps: bool = False,
    ) -> CameraVideoAssessment:
        if source is None:
            return self.assess_camera_videos(default_dir, expected_cam_ids, check_timestamps=check_timestamps)
        if not source.is_valid:
            return CameraVideoAssessment(
                camera_ids=(),
                missing_camera_ids=tuple(sorted(set(expected_cam_ids))),
                issues=source.issues,
            )
        if source.folder is not None:
            assessment = self.assess_camera_videos(source.folder, expected_cam_ids, check_timestamps=check_timestamps)
            if check_timestamps and source.timestamps is not None:
                ts_issues = self._check_explicit_timestamps(source.timestamps)
                if ts_issues:
                    return CameraVideoAssessment(
                        camera_ids=assessment.camera_ids,
                        missing_camera_ids=assessment.missing_camera_ids,
                        issues=(*assessment.issues, *ts_issues),
                    )
            return assessment
        return self.assess_files_source(source, expected_cam_ids, check_timestamps=check_timestamps)

    def assess_intrinsic_videos(self, expected_cam_ids: Collection[int]) -> CameraVideoAssessment:
        """Assess intrinsic videos against the workspace camera set."""
        return self._assess_source(self.inputs.intrinsic, self.intrinsic_dir, expected_cam_ids, check_timestamps=False)

    def assess_extrinsic_videos(self, expected_cam_ids: Collection[int]) -> CameraVideoAssessment:
        """Assess extrinsic videos against the workspace camera set."""
        assessment = self._assess_source(
            self.inputs.extrinsic, self.extrinsic_dir, expected_cam_ids, check_timestamps=True
        )
        if assessment.camera_ids or assessment.missing_camera_ids or assessment.issues:
            return assessment

        target_dir = (
            self.inputs.extrinsic.folder
            if self.inputs.extrinsic is not None and self.inputs.extrinsic.folder is not None
            else self.extrinsic_dir
        )
        display = self.display_path(target_dir)
        issue = WorkspaceIssue(
            code="missing_camera_video",
            message=f"No extrinsic camera videos found. Add cam_N.mp4 files directly to {display}/.",
            relative_path=display,
        )
        return CameraVideoAssessment(
            camera_ids=assessment.camera_ids,
            missing_camera_ids=assessment.missing_camera_ids,
            issues=(issue, *assessment.issues),
        )

    # -------------------------------------------------------------------------
    # Recordings discovery, collisions, and layout feedback
    # -------------------------------------------------------------------------

    def _local_recording_dirs(self) -> list[Path]:
        if probe_path(self.recording_dir) != "dir":
            return []
        try:
            entries = sorted(self.recording_dir.iterdir(), key=lambda item: item.name.casefold())
        except OSError:
            return []
        return [p for p in entries if probe_path(p) == "dir"]

    def _local_dir_has_camera_videos(self, directory: Path) -> bool:
        if self.inputs.camera_filenames:
            for filename in self.inputs.camera_filenames.values():
                if probe_path(directory / filename) in ("file", "broken_symlink"):
                    return True
            return False
        try:
            for entry in directory.iterdir():
                if _CAMERA_VIDEO_PATTERN.fullmatch(entry.name) and probe_path(entry) in ("file", "broken_symlink"):
                    return True
        except OSError:
            return False
        return False

    def recording_names(self) -> list[str]:
        """Sorted union of local recording folder names and configured recording overrides."""
        names = {p.name for p in self._local_recording_dirs()} | set(self.inputs.recordings.keys())
        return sorted(names, key=str.casefold)

    def _recording_collision_issue(self, configured_name: str, local_name: str) -> WorkspaceIssue:
        local_display = self.display_path(self.recording_dir / local_name)
        return WorkspaceIssue(
            code="recording_name_collision",
            message=(
                f"Configured recording '{configured_name}' collides with local folder '{local_display}' "
                "which also contains camera videos. Rename or remove one to resolve."
            ),
            relative_path=local_display,
        )

    def _is_same_local_recording(self, configured: InputSource, local_dir: Path) -> bool:
        """True when a configured recording targets the same local folder (e.g. custom timestamps or relink)."""
        if configured.folder is not None:
            try:
                return os.path.samefile(configured.folder, local_dir)
            except OSError:
                return False
        if configured.files is not None:
            for file_path in configured.files.values():
                try:
                    if os.path.samefile(file_path.parent, local_dir):
                        return True
                except OSError:
                    continue
        return False

    def assess_recording(self, session_name: str, expected_cam_ids: Collection[int]) -> CameraVideoAssessment | None:
        """Assess one named recording session (configured or local)."""
        local_dirs = {p.name: p for p in self._local_recording_dirs()}
        local_by_fold = {name.casefold(): name for name in local_dirs}
        configured = self.inputs.recordings.get(session_name)
        configured_by_fold = {name.casefold(): name for name in self.inputs.recordings}

        if configured is not None:
            assessment = self._assess_source(
                configured, self.recording_dir / session_name, expected_cam_ids, check_timestamps=True
            )
            matching_local = local_by_fold.get(session_name.casefold())
            if (
                matching_local is not None
                and self._local_dir_has_camera_videos(local_dirs[matching_local])
                and not (
                    matching_local == session_name
                    and self._is_same_local_recording(configured, local_dirs[matching_local])
                )
            ):
                collision = self._recording_collision_issue(session_name, matching_local)
                return CameraVideoAssessment(
                    camera_ids=assessment.camera_ids,
                    missing_camera_ids=assessment.missing_camera_ids,
                    issues=(collision, *assessment.issues),
                )
            return assessment

        local_dir = local_dirs.get(session_name)
        if local_dir is None:
            return None

        assessment = self.assess_camera_videos(local_dir, expected_cam_ids, check_timestamps=True)
        matching_configured = configured_by_fold.get(session_name.casefold())
        if matching_configured is not None and self._local_dir_has_camera_videos(local_dir):
            collision = self._recording_collision_issue(matching_configured, session_name)
            return CameraVideoAssessment(
                camera_ids=assessment.camera_ids,
                missing_camera_ids=assessment.missing_camera_ids,
                issues=(collision, *assessment.issues),
            )
        return assessment

    def recording_layout_issues(self) -> tuple[WorkspaceIssue, ...]:
        """Report recognizable recording layouts and broken symlinks in recordings/."""
        root_kind = probe_path(self.recording_dir)
        if root_kind in ("broken_symlink", "symlink_loop", "unreadable"):
            issue = self._issue_for_bad_path(self.recording_dir, root_kind, label="recordings folder")
            return (issue,) if issue is not None else ()
        if root_kind != "dir":
            return ()

        try:
            children = tuple(sorted(self.recording_dir.iterdir(), key=lambda item: item.name.casefold()))
        except OSError as exc:
            code = "symlink_loop" if exc.errno == errno.ELOOP else "unreadable_path"
            return (
                WorkspaceIssue(
                    code=code,
                    message=f"Cannot read recordings folder: {exc.strerror or exc}.",
                    relative_path="recordings",
                ),
            )

        issues: list[WorkspaceIssue] = []
        root_mp4s: list[str] = []
        root_timestamps: list[str] = []
        camera_named_directories: list[Path] = []

        for path in children:
            kind = probe_path(path)
            if kind in ("broken_symlink", "symlink_loop", "unreadable"):
                issue = self._issue_for_bad_path(path, kind, label=f"recordings/{path.name}")
                if issue is not None:
                    issues.append(issue)
                continue
            if kind == "file":
                if path.suffix.casefold() == ".mp4":
                    root_mp4s.append(path.name)
                elif path.name.casefold() == "timestamps.csv":
                    root_timestamps.append(path.name)
            elif kind == "dir" and _CAMERA_DIRECTORY_PATTERN.fullmatch(path.name):
                camera_named_directories.append(path)

        noncanonical_camera_directories: set[str] = set()
        canonical_partition_directories: set[str] = set()
        for path in camera_named_directories:
            try:
                mp4_names = {
                    child.name
                    for child in path.iterdir()
                    if probe_path(child) == "file" and child.suffix.casefold() == ".mp4"
                }
            except OSError:
                continue
            if any(_CAMERA_VIDEO_PATTERN.fullmatch(name) is None for name in mp4_names):
                noncanonical_camera_directories.add(path.name)
            if mp4_names == {f"{path.name}.mp4"}:
                canonical_partition_directories.add(path.name)

        camera_directories = noncanonical_camera_directories
        if len(canonical_partition_directories) >= 2:
            camera_directories |= canonical_partition_directories

        if root_mp4s:
            file_list = ", ".join(f"recordings/{name}" for name in sorted(root_mp4s))
            issues.append(
                WorkspaceIssue(
                    code="recordings_need_session_folder",
                    message=(
                        f"{file_list} must be inside a named recording session folder. "
                        "Each session folder should contain its cam_N.mp4 files."
                    ),
                    relative_path="recordings",
                )
            )
        if root_timestamps:
            file_list = ", ".join(f"recordings/{name}" for name in sorted(root_timestamps))
            issues.append(
                WorkspaceIssue(
                    code="recording_timestamps_need_session_folder",
                    message=f"{file_list} must be inside the recording session folder it describes.",
                    relative_path="recordings",
                )
            )
        if camera_directories:
            directory_list = ", ".join(f"recordings/{name}" for name in sorted(camera_directories))
            issues.append(
                WorkspaceIssue(
                    code="recording_split_by_camera",
                    message=(
                        f"{directory_list} appears to split a recording by camera. "
                        "Create one named session folder (for example recordings/trial_1/) "
                        "containing cam_0.mp4, cam_1.mp4, and so on."
                    ),
                    relative_path=f"recordings/{sorted(camera_directories)[0]}",
                )
            )
        return tuple(issues)

    def assess_recordings(self, expected_cam_ids: Collection[int]) -> dict[str, CameraVideoAssessment]:
        """Assess every recording session (both local and configured overrides)."""
        results: dict[str, CameraVideoAssessment] = {}
        for name in self.recording_names():
            assessment = self.assess_recording(name, expected_cam_ids)
            if assessment is not None:
                results[name] = assessment
        return results

    def ready_recording_dirs(self, expected_cam_ids: Collection[int]) -> list[str]:
        """Return recording session names with a complete, valid camera video set."""
        if not expected_cam_ids:
            return []
        assessments = self.assess_recordings(expected_cam_ids)
        return [name for name, assessment in assessments.items() if assessment.is_ready]

    # -------------------------------------------------------------------------
    # Authoritative camera set & availability
    # -------------------------------------------------------------------------

    def expected_extrinsic_cam_ids(self) -> list[int]:
        """Expected camera IDs from the extrinsic source (declared keys or discovered in folder)."""
        source = self.inputs.extrinsic
        if source is not None:
            if not source.is_valid:
                return []
            if source.files is not None:
                return sorted(source.files.keys())
            if self.inputs.camera_filenames:
                return sorted(self.inputs.camera_filenames.keys())
            if source.folder is not None:
                return self.get_cam_ids_in_dir(source.folder)
        if self.inputs.camera_filenames:
            return sorted(self.inputs.camera_filenames.keys())
        return self.get_cam_ids_in_dir(self.extrinsic_dir)

    def available_extrinsic_cam_ids(self) -> list[int]:
        """Camera IDs whose extrinsic video files currently exist and are readable."""
        expected = self.expected_extrinsic_cam_ids()
        if not expected:
            return []
        return list(self.assess_extrinsic_videos(expected).camera_ids)

    def get_cam_ids(self) -> list[int]:
        """Return the authoritative list of camera IDs from the extrinsic source."""
        return self.expected_extrinsic_cam_ids()

    def all_instrinsic_mp4s_available(self) -> bool:
        """Check if intrinsic videos exist for every camera in the expected extrinsic set."""
        expected_cam_ids = self.expected_extrinsic_cam_ids()
        if not expected_cam_ids:
            return False
        assessment = self.assess_intrinsic_videos(expected_cam_ids)
        return (
            bool(assessment.camera_ids)
            and not assessment.missing_camera_ids
            and not any(
                issue.code in ("broken_symlink", "symlink_loop", "unreadable_path", "invalid_input_config")
                for issue in assessment.issues
            )
        )

    def all_extrinsic_mp4s_available(self) -> bool:
        """Check if all expected extrinsic videos exist and are readable."""
        expected = self.expected_extrinsic_cam_ids()
        if not expected:
            return False
        assessment = self.assess_extrinsic_videos(expected)
        return (
            bool(assessment.camera_ids)
            and not assessment.missing_camera_ids
            and not any(
                issue.code in ("broken_symlink", "symlink_loop", "unreadable_path", "invalid_input_config")
                for issue in assessment.issues
            )
        )

    def missing_files_in_dir(self, directory: Path, expected_cam_ids: list[int]) -> str:
        """Return comma-separated list of missing camera video files."""
        if probe_path(directory) != "dir":
            return ",".join([self.expected_filename_for(c) for c in sorted(expected_cam_ids)])

        current_cam_ids = set(self.get_cam_ids_in_dir(directory))
        missing_cam_ids = sorted(set(expected_cam_ids) - current_cam_ids)

        if not missing_cam_ids:
            return "NONE"

        return ",".join([self.expected_filename_for(cam_id) for cam_id in missing_cam_ids])

    def uncalibrated_cameras(self, camera_array: CameraArray) -> str:
        """Return comma-separated list of cameras lacking intrinsic calibration."""
        if not camera_array.cameras:
            return "NONE"

        uncalibrated = [
            str(cam.cam_id)
            for cam in camera_array.cameras.values()
            if cam.distortions is None and cam.matrix is None and cam.error is None
        ]

        return ",".join(uncalibrated) if uncalibrated else "NONE"

    def intrinsic_calibration_status(self, camera_array: CameraArray) -> str:
        """Return status of intrinsic calibration: COMPLETE or INCOMPLETE."""
        if camera_array.all_intrinsics_calibrated() and self.all_instrinsic_mp4s_available():
            return "COMPLETE"
        return "INCOMPLETE"

    def extrinsic_calibration_status(self, camera_array: CameraArray) -> str:
        """Return status of extrinsic calibration: COMPLETE or INCOMPLETE."""
        if camera_array.all_extrinsics_calibrated():
            return "COMPLETE"
        return "INCOMPLETE"

    def valid_recording_dirs(self) -> list[str]:
        """Return recording sessions ready for the extrinsic camera set."""
        return self.ready_recording_dirs(self.expected_extrinsic_cam_ids())

    def valid_recording_dir_text(self) -> str:
        """Return comma-separated list of valid recording directories."""
        recording_dirs = self.valid_recording_dirs()
        return ",".join(recording_dirs) if recording_dirs else "NONE"

    def get_html_summary(self, camera_array: CameraArray) -> str:
        """Provide granular summary of calibration process state."""
        expected_cam_ids = self.expected_extrinsic_cam_ids()
        camera_count = len(expected_cam_ids)
        intrinsic_loc = self.intrinsic_folder() or "explicit files"
        extrinsic_loc = self.extrinsic_folder() or "explicit files"
        html = f"""
            <html>
                <head>
                    <style>
                        p {{
                            text-indent: 30px;
                        }}
                    </style>
                </head>
                <body>
                    <h4>Summary</h4>
                    <p>    Directory: {self.workspace_dir}</p>
                    <p>    Camera Count: {camera_count}</p>
                    <h4>Intrinsic Calibration: {self.intrinsic_calibration_status(camera_array)}</h4>
                    <p>    subdirectory: {intrinsic_loc}</p>
                    <p>    missing files: {self.missing_files_in_dir(self.intrinsic_dir, expected_cam_ids)}</p>
                    <p>    cameras needing calibration: {self.uncalibrated_cameras(camera_array)}</p>
                    <h4>Extrinsic Calibration: {self.extrinsic_calibration_status(camera_array)}</h4>
                    <p>    subdirectory: {extrinsic_loc}</p>
                    <p>    missing files: {self.missing_files_in_dir(self.extrinsic_dir, expected_cam_ids)}</p>
                    <h4>Recordings</h4>
                    <p>    valid directories: {self.valid_recording_dir_text()}</p>
                </body>
            </html>
            """
        return html
