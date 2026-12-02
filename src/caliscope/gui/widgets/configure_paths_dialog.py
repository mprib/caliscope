"""Resolve-style master-detail dialog for configuring workspace input video paths.

Separates project-wide camera filename conventions (`[inputs.camera_filenames]`)
from per-source folder locations (Intrinsic, Extrinsic, and Recordings), while
providing live file verification and inline Resolve-style per-camera relinking.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from caliscope.core.workspace_paths import (
    InputPaths,
    InputSource,
    anchor_declared_path,
    normalize_workspace_dir,
    validate_camera_filename,
    validate_session_name,
)
from caliscope.gui.theme import Style, apply_style, current_tokens
from caliscope.persistence import PersistenceError
from caliscope.workspace_guide import probe_path

if TYPE_CHECKING:
    from caliscope.workspace_coordinator import WorkspaceCoordinator

logger = logging.getLogger(__name__)

_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi"})
_VIDEO_FILE_FILTER = "Video files (*.mp4 *.mov *.mkv *.avi);;All files (*)"
_CSV_FILE_FILTER = "CSV files (*.csv);;All files (*)"
_CAM_N_PATTERN = re.compile(r"^cam_(0|[1-9][0-9]*)\.mp4$")

_ROLE_KIND = Qt.ItemDataRole.UserRole
_ROLE_KEY = Qt.ItemDataRole.UserRole + 1


def _is_inside_outputs(path: Path, workspace_dir: Path) -> bool:
    ws = normalize_workspace_dir(workspace_dir)
    outputs_root = ws / "outputs"
    anchored = anchor_declared_path(path, ws)
    try:
        rel = anchored.relative_to(outputs_root)
        return ".." not in rel.parts
    except ValueError:
        return False


def _scan_video_filenames(directory: Path | None) -> list[str]:
    """Return sorted direct-child video filenames in directory, or empty list."""
    if directory is None or probe_path(directory) != "dir":
        return []
    names: list[str] = []
    try:
        for entry in directory.iterdir():
            if entry.suffix.casefold() in _VIDEO_EXTENSIONS and probe_path(entry) == "file":
                names.append(entry.name)
    except OSError:
        return []
    return sorted(names, key=str.casefold)


def _scan_cam_n_ids(directory: Path | None) -> list[int]:
    """Return sorted camera IDs for canonical cam_N.mp4 files in directory."""
    if directory is None or probe_path(directory) != "dir":
        return []
    ids: list[int] = []
    try:
        for entry in directory.iterdir():
            match = _CAM_N_PATTERN.fullmatch(entry.name)
            if match is not None and probe_path(entry) == "file":
                ids.append(int(match.group(1)))
    except OSError:
        return []
    return sorted(set(ids))


def _elide_left(text: str, max_chars: int = 44) -> str:
    if len(text) <= max_chars:
        return text
    return f"…{text[-(max_chars - 1) :]}"


@dataclass
class _SourceDraft:
    """Mutable working copy of one source inside ConfigurePathsDialog."""

    folder: Path | None = None
    relinked_files: dict[int, Path] = field(default_factory=dict)
    excluded_cam_ids: set[int] = field(default_factory=set)
    timestamps: Path | None = None

    @classmethod
    def from_input_source(
        cls, source: InputSource | None, *, camera_filenames: dict[int, str] | None = None
    ) -> _SourceDraft:
        if source is None:
            return cls()
        if source.folder is not None:
            return cls(folder=source.folder, timestamps=source.timestamps)
        if source.files is not None:
            parents = {p.parent for p in source.files.values()}
            common_parent = next(iter(parents)) if len(parents) == 1 else None
            # Preserve excluded cameras so reopening a files-mode source does not
            # re-discover extra cameras from common_parent.
            excluded: set[int] = set()
            if common_parent is not None:
                if camera_filenames:
                    excluded = set(camera_filenames.keys()) - set(source.files.keys())
                else:
                    excluded = set(_scan_cam_n_ids(common_parent)) - set(source.files.keys())
            return cls(
                folder=common_parent,
                relinked_files=dict(source.files),
                excluded_cam_ids=excluded,
                timestamps=source.timestamps,
            )
        return cls()


@dataclass(frozen=True)
class _SourceSummary:
    """Live probe summary for one source row in the master list."""

    found: int
    expected: int
    has_error: bool
    has_missing: bool
    unmatched_videos: tuple[str, ...] = ()


class _CameraFilenamesDialog(QDialog):
    """Project-wide camera filename convention editor with folder-driven dropdowns."""

    def __init__(
        self,
        workspace_dir: Path,
        initial_mapping: dict[int, str],
        suggested_filenames: list[str],
        *,
        preseed_from_suggestions: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._workspace_dir = workspace_dir
        self._suggested: list[str] = sorted(set(suggested_filenames), key=str.casefold)
        self.result_mapping: dict[int, str] | None = None

        self.setWindowTitle("Camera Filenames (Applies to All Sources)")
        self.setMinimumWidth(520)
        self.resize(560, 400)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "Map each camera ID to its exact video filename across Intrinsic, Extrinsic, "
            "and all Recordings. Pick from discovered filenames or type a name manually."
        )
        intro.setWordWrap(True)
        apply_style(intro, Style.HELPER_TEXT)
        layout.addWidget(intro)

        self._standard_radio = QRadioButton("Standard: cam_{id}.mp4 (auto-discover in each folder)")
        self._custom_radio = QRadioButton("Custom filenames per camera:")
        layout.addWidget(self._standard_radio)
        layout.addWidget(self._custom_radio)

        # Custom mapping container
        self._custom_container = QWidget()
        custom_layout = QVBoxLayout(self._custom_container)
        custom_layout.setContentsMargins(20, 4, 0, 0)
        custom_layout.setSpacing(6)

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Cam ID", "Filename (pick or type)", ""])
        apply_style(self._table, Style.QUALITY_TABLE)
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self._table.setColumnWidth(2, 36)
        custom_layout.addWidget(self._table, 1)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("+ Add Camera")
        add_btn.clicked.connect(self._on_add_row)
        detect_btn = QPushButton("Detect from Folder...")
        detect_btn.clicked.connect(self._on_detect_from_folder)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(detect_btn)
        btn_row.addStretch()
        custom_layout.addLayout(btn_row)
        layout.addWidget(self._custom_container, 1)

        self._error_label = QLabel("")
        self._error_label.setWordWrap(True)
        apply_style(self._error_label, Style.ERROR_TEXT)
        layout.addWidget(self._error_label)

        footer = QHBoxLayout()
        footer.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        self._apply_btn = QPushButton("Apply Names")
        apply_style(self._apply_btn, Style.PRIMARY_BUTTON)
        self._apply_btn.clicked.connect(self._on_apply)
        footer.addWidget(cancel_btn)
        footer.addWidget(self._apply_btn)
        layout.addLayout(footer)

        self._standard_radio.toggled.connect(self._on_mode_toggled)

        if preseed_from_suggestions and self._suggested:
            self._custom_radio.setChecked(True)
            for idx, fname in enumerate(self._suggested):
                self._append_row(idx, fname)
        elif initial_mapping:
            self._custom_radio.setChecked(True)
            for cam_id, fname in sorted(initial_mapping.items()):
                self._append_row(cam_id, fname)
        else:
            self._standard_radio.setChecked(True)

        self._on_mode_toggled()

    def _on_mode_toggled(self) -> None:
        is_custom = self._custom_radio.isChecked()
        self._custom_container.setEnabled(is_custom)
        if is_custom and self._table.rowCount() == 0:
            if self._suggested:
                for idx, fname in enumerate(self._suggested):
                    self._append_row(idx, fname)
            else:
                self._append_row(0, "")
        self._validate()

    def _next_cam_id(self) -> int:
        used: set[int] = set()
        for row in range(self._table.rowCount()):
            spin = self._table.cellWidget(row, 0)
            if isinstance(spin, QSpinBox):
                used.add(spin.value())
        candidate = 0
        while candidate in used:
            candidate += 1
        return candidate

    def _append_row(self, cam_id: int, filename: str) -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)

        spin = QSpinBox()
        spin.setRange(0, 999)
        spin.setValue(cam_id)
        spin.valueChanged.connect(self._validate)
        self._table.setCellWidget(row, 0, spin)

        combo = QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        line_edit = combo.lineEdit()
        if line_edit is not None:
            line_edit.setPlaceholderText("e.g. front.mp4")
        for suggestion in self._suggested:
            combo.addItem(suggestion)
        combo.setCurrentText(filename)
        combo.currentTextChanged.connect(self._validate)
        self._table.setCellWidget(row, 1, combo)

        remove_btn = QPushButton("×")
        remove_btn.setToolTip("Remove camera row")
        remove_btn.setFixedWidth(28)
        remove_btn.clicked.connect(partial(self._on_remove_row_widget, remove_btn))
        self._table.setCellWidget(row, 2, remove_btn)

    def _on_remove_row_widget(self, button: QPushButton) -> None:
        for row in range(self._table.rowCount()):
            if self._table.cellWidget(row, 2) is button:
                self._table.removeRow(row)
                break
        self._validate()

    def _on_add_row(self) -> None:
        # Pick first unused suggestion as convenience default if available
        used_lower = {
            combo.currentText().strip().casefold()
            for row in range(self._table.rowCount())
            if isinstance((combo := self._table.cellWidget(row, 1)), QComboBox)
        }
        default_name = next((s for s in self._suggested if s.casefold() not in used_lower), "")
        self._append_row(self._next_cam_id(), default_name)
        self._validate()

    def _on_detect_from_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Folder Containing Camera Videos", str(self._workspace_dir)
        )
        if not chosen:
            return
        found = _scan_video_filenames(Path(chosen))
        if not found:
            self._error_label.setText(f"No video files ({', '.join(sorted(_VIDEO_EXTENSIONS))}) found in {chosen}.")
            return
        self._suggested = sorted(set(self._suggested) | set(found), key=str.casefold)
        self._table.setRowCount(0)
        for idx, fname in enumerate(found):
            self._append_row(idx, fname)
        self._validate()

    def _build_mapping(self) -> tuple[dict[int, str], list[str]]:
        if self._standard_radio.isChecked():
            return {}, []

        errors: list[str] = []
        mapping: dict[int, str] = {}
        seen_names: dict[str, int] = {}

        if self._table.rowCount() == 0:
            errors.append("Add at least one camera filename, or switch to Standard cam_{id}.mp4.")

        for row in range(self._table.rowCount()):
            spin = self._table.cellWidget(row, 0)
            combo = self._table.cellWidget(row, 1)
            if not isinstance(spin, QSpinBox) or not isinstance(combo, QComboBox):
                continue
            cam_id = spin.value()
            fname = combo.currentText().strip()
            if cam_id in mapping:
                errors.append(f"Duplicate Camera ID {cam_id}.")
                continue
            err = validate_camera_filename(fname)
            if err is not None:
                errors.append(f"Camera {cam_id}: {err}")
                continue
            folded = fname.casefold()
            if folded in seen_names:
                errors.append(f"Cameras {seen_names[folded]} and {cam_id} both use '{fname}'.")
                continue
            seen_names[folded] = cam_id
            mapping[cam_id] = fname

        return mapping, errors

    def _validate(self) -> None:
        _mapping, errors = self._build_mapping()
        self._error_label.setText(errors[0] if errors else "")
        self._apply_btn.setEnabled(not errors)

    def _on_apply(self) -> None:
        mapping, errors = self._build_mapping()
        if errors:
            self._error_label.setText(errors[0])
            self._apply_btn.setEnabled(False)
            return
        self.result_mapping = mapping
        self.accept()


class ConfigurePathsDialog(QDialog):
    """Resolve-style master-detail dialog for configuring workspace input paths."""

    def __init__(self, coordinator: WorkspaceCoordinator, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._coordinator = coordinator
        self._workspace = coordinator.workspace
        self._original_inputs = coordinator.workspace_guide.inputs
        self._has_existing_calibration = (
            coordinator.camera_repository.path.exists()
            or coordinator.capture_volume_repository.camera_array_path.exists()
        )

        # Working draft state
        self._camera_filenames: dict[int, str] = dict(self._original_inputs.camera_filenames)
        self._intrinsic_draft = _SourceDraft.from_input_source(
            self._original_inputs.intrinsic, camera_filenames=self._camera_filenames
        )
        self._extrinsic_draft = _SourceDraft.from_input_source(
            self._original_inputs.extrinsic, camera_filenames=self._camera_filenames
        )
        self._local_recordings: list[str] = self._discover_local_recordings()
        self._local_rec_drafts: dict[str, _SourceDraft] = {name: _SourceDraft() for name in self._local_recordings}
        self._recordings_draft: dict[str, _SourceDraft] = {}

        local_rec_root = coordinator.workspace_guide.recording_dir
        for name, src in self._original_inputs.recordings.items():
            local_dir = local_rec_root / name
            if name in self._local_rec_drafts and coordinator.workspace_guide._is_same_local_recording(src, local_dir):
                draft = _SourceDraft.from_input_source(src, camera_filenames=self._camera_filenames)
                draft.folder = None  # Local recording folder stays anchored to recordings/<name>
                self._local_rec_drafts[name] = draft
            else:
                self._recordings_draft[name] = _SourceDraft.from_input_source(
                    src, camera_filenames=self._camera_filenames
                )

        self._selected_kind: str = "extrinsic"
        self._selected_key: str = "extrinsic"
        self._updating_detail = False

        self.setWindowTitle("Configure Input Paths")
        self.setMinimumSize(760, 520)
        self.resize(820, 560)

        self._build_ui()
        self._coordinator.task_manager.active_tasks_changed.connect(self._refresh_footer)
        self._refresh_all(select_kind="intrinsic", select_key="intrinsic")

    def _discover_local_recordings(self) -> list[str]:
        rec_dir = self._coordinator.workspace_guide.recording_dir
        if probe_path(rec_dir) != "dir":
            return []
        try:
            dirs = [p.name for p in rec_dir.iterdir() if probe_path(p) == "dir"]
        except OSError:
            return []
        return sorted(dirs, key=str.casefold)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Top bar: project-wide camera naming
        top_bar = QFrame()
        apply_style(top_bar, Style.CARD)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(10, 8, 10, 8)
        top_layout.setSpacing(8)

        naming_prefix = QLabel("Camera naming:")
        apply_style(naming_prefix, Style.SECTION_HEADER)
        self._naming_summary_label = QLabel("")
        apply_style(self._naming_summary_label, Style.SECONDARY_TEXT)
        self._customize_names_btn = QPushButton("Edit Filenames...")
        self._customize_names_btn.clicked.connect(self._on_customize_camera_filenames)

        top_layout.addWidget(naming_prefix)
        top_layout.addWidget(self._naming_summary_label, 1)
        top_layout.addWidget(self._customize_names_btn)
        root.addWidget(top_bar)

        # Master-detail splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left pane: source list + recording controls
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)

        sources_header = QLabel("SOURCES")
        apply_style(sources_header, Style.SECTION_HEADER)
        left_layout.addWidget(sources_header)

        self._sources_list = QListWidget()
        self._sources_list.setMinimumWidth(215)
        self._sources_list.currentItemChanged.connect(self._on_source_selected)
        left_layout.addWidget(self._sources_list, 1)

        rec_btns = QHBoxLayout()
        rec_btns.setSpacing(4)
        self._add_rec_btn = QPushButton("+ Add Recording...")
        self._add_rec_btn.setToolTip("Add an external recording session folder (or import a folder of sessions)")
        self._add_rec_btn.clicked.connect(self._on_add_recording_folder)
        self._remove_rec_btn = QPushButton("Remove")
        self._remove_rec_btn.setToolTip("Remove selected external recording")
        self._remove_rec_btn.clicked.connect(self._on_remove_recording)
        rec_btns.addWidget(self._add_rec_btn, 1)
        rec_btns.addWidget(self._remove_rec_btn)
        left_layout.addLayout(rec_btns)

        splitter.addWidget(left_widget)

        # Right pane: detail inspector for the selected source
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(8, 0, 0, 0)
        right_layout.setSpacing(8)

        # Detail header row
        detail_hdr = QHBoxLayout()
        self._detail_title = QLabel("")
        apply_style(self._detail_title, Style.SECTION_HEADER)
        self._use_default_btn = QPushButton("Use Default")
        self._use_default_btn.clicked.connect(self._on_use_default_for_selected)
        detail_hdr.addWidget(self._detail_title, 1)
        detail_hdr.addWidget(self._use_default_btn)
        right_layout.addLayout(detail_hdr)

        # Session name row (external recordings only)
        self._session_name_row = QWidget()
        sn_layout = QHBoxLayout(self._session_name_row)
        sn_layout.setContentsMargins(0, 0, 0, 0)
        sn_layout.addWidget(QLabel("Session name:"))
        self._session_name_edit = QLineEdit()
        self._session_name_edit.editingFinished.connect(self._on_session_name_edited)
        sn_layout.addWidget(self._session_name_edit, 1)
        right_layout.addWidget(self._session_name_row)

        # Folder picker row
        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Folder:"))
        self._folder_edit = QLineEdit()
        self._folder_edit.textEdited.connect(self._on_folder_text_edited)
        self._browse_folder_btn = QPushButton("Browse...")
        self._browse_folder_btn.clicked.connect(self._on_browse_folder)
        self._open_folder_btn = QPushButton("Open")
        self._open_folder_btn.setToolTip("Open this folder in the system file manager")
        self._open_folder_btn.clicked.connect(self._on_open_folder)
        folder_row.addWidget(self._folder_edit, 1)
        folder_row.addWidget(self._browse_folder_btn)
        folder_row.addWidget(self._open_folder_btn)
        right_layout.addLayout(folder_row)

        self._folder_status_label = QLabel("")
        apply_style(self._folder_status_label, Style.HELPER_TEXT)
        right_layout.addWidget(self._folder_status_label)

        # Non-cam_N.mp4 callout banner (State B)
        self._unmatched_banner = QFrame()
        apply_style(self._unmatched_banner, Style.WARNING_BAND)
        banner_layout = QVBoxLayout(self._unmatched_banner)
        banner_layout.setContentsMargins(10, 8, 10, 8)
        banner_layout.setSpacing(6)
        self._unmatched_banner_label = QLabel("")
        self._unmatched_banner_label.setWordWrap(True)
        apply_style(self._unmatched_banner_label, Style.WARNING_TEXT)
        self._map_filenames_btn = QPushButton("Map as Project Camera Filenames...")
        self._map_filenames_btn.clicked.connect(self._on_map_from_current_folder)
        banner_layout.addWidget(self._unmatched_banner_label)
        banner_btn_row = QHBoxLayout()
        banner_btn_row.addWidget(self._map_filenames_btn)
        banner_btn_row.addStretch()
        banner_layout.addLayout(banner_btn_row)
        self._unmatched_banner.setVisible(False)
        right_layout.addWidget(self._unmatched_banner)

        # Resolved Camera Files header + table
        files_hdr_row = QHBoxLayout()
        self._files_header_label = QLabel("Resolved Camera Files")
        apply_style(self._files_header_label, Style.SECONDARY_TEXT)
        self._restore_excluded_btn = QPushButton("Restore Excluded")
        self._restore_excluded_btn.setVisible(False)
        self._restore_excluded_btn.clicked.connect(self._on_restore_excluded_cameras)
        files_hdr_row.addWidget(self._files_header_label, 1)
        files_hdr_row.addWidget(self._restore_excluded_btn)
        right_layout.addLayout(files_hdr_row)

        self._files_table = QTableWidget(0, 4)
        self._files_table.setHorizontalHeaderLabels(["Cam", "File", "Status", ""])
        apply_style(self._files_table, Style.QUALITY_TABLE)
        self._files_table.verticalHeader().setVisible(False)
        self._files_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._files_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        f_header = self._files_table.horizontalHeader()
        f_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        f_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        f_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        f_header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self._files_table.setColumnWidth(2, 100)
        self._files_table.setColumnWidth(3, 152)
        right_layout.addWidget(self._files_table, 1)

        # Timestamps row (Extrinsic & Recordings only)
        self._ts_row = QWidget()
        ts_layout = QHBoxLayout(self._ts_row)
        ts_layout.setContentsMargins(0, 0, 0, 0)
        ts_layout.addWidget(QLabel("Timestamps:"))
        self._ts_edit = QLineEdit()
        self._ts_edit.textEdited.connect(self._on_timestamps_text_edited)
        self._ts_browse_btn = QPushButton("Browse...")
        self._ts_browse_btn.clicked.connect(self._on_browse_timestamps)
        self._ts_clear_btn = QPushButton("Auto")
        self._ts_clear_btn.setToolTip("Use timestamps.csv in the source folder if present, else infer in memory")
        self._ts_clear_btn.clicked.connect(self._on_clear_timestamps)
        ts_layout.addWidget(self._ts_edit, 1)
        ts_layout.addWidget(self._ts_browse_btn)
        ts_layout.addWidget(self._ts_clear_btn)
        right_layout.addWidget(self._ts_row)

        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([240, 560])
        root.addWidget(splitter, 1)

        # Footer status + action buttons
        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        root.addWidget(self._status_label)

        footer = QHBoxLayout()
        self._reset_all_btn = QPushButton("Reset All to Default")
        self._reset_all_btn.clicked.connect(self._on_reset_all)
        footer.addWidget(self._reset_all_btn)
        footer.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        self._apply_btn = QPushButton("Apply && Reload")
        apply_style(self._apply_btn, Style.PRIMARY_BUTTON)
        self._apply_btn.clicked.connect(self._on_apply)
        footer.addWidget(cancel_btn)
        footer.addWidget(self._apply_btn)
        root.addLayout(footer)

    # -------------------------------------------------------------------------
    # Draft helpers & live probing
    # -------------------------------------------------------------------------

    def _expected_filename(self, cam_id: int) -> str:
        if self._camera_filenames and cam_id in self._camera_filenames:
            return self._camera_filenames[cam_id]
        return f"cam_{cam_id}.mp4"

    def _default_dir_for(self, kind: str, key: str) -> Path:
        guide = self._coordinator.workspace_guide
        if kind == "intrinsic":
            return guide.intrinsic_dir
        if kind == "extrinsic":
            return guide.extrinsic_dir
        return guide.recording_dir / key

    def _draft_for(self, kind: str, key: str) -> _SourceDraft | None:
        if kind == "intrinsic":
            return self._intrinsic_draft
        if kind == "extrinsic":
            return self._extrinsic_draft
        if kind == "ext_rec":
            return self._recordings_draft.get(key)
        if kind == "local_rec":
            return self._local_rec_drafts.get(key)
        return None

    def _effective_folder_for(self, kind: str, key: str) -> Path:
        draft = self._draft_for(kind, key)
        if draft is not None and draft.folder is not None:
            return draft.folder
        return self._default_dir_for(kind, key)

    def _expected_cam_ids_for_project(self) -> list[int]:
        """Authoritative expected camera IDs across the dialog's current draft."""
        if self._camera_filenames:
            return sorted(self._camera_filenames.keys())
        ext_draft = self._extrinsic_draft
        if ext_draft.relinked_files:
            ext_folder = self._effective_folder_for("extrinsic", "extrinsic")
            return sorted(set(ext_draft.relinked_files.keys()) | set(_scan_cam_n_ids(ext_folder)))
        ext_folder = self._effective_folder_for("extrinsic", "extrinsic")
        return _scan_cam_n_ids(ext_folder)

    def _resolved_rows_for(self, kind: str, key: str) -> tuple[list[tuple[int, Path, bool, str]], tuple[str, ...]]:
        """Return (rows, unmatched_videos) for one source.

        Each row is `(cam_id, path, is_relinked, status_kind)` where status_kind is
        one of `"file"`, `"missing"`, `"broken_symlink"`, `"symlink_loop"`, `"unreadable"`.
        """
        folder = self._effective_folder_for(kind, key)
        draft = self._draft_for(kind, key)
        relinked = draft.relinked_files if draft is not None else {}
        excluded = draft.excluded_cam_ids if draft is not None else set()

        expected_project = set(self._expected_cam_ids_for_project())
        if self._camera_filenames:
            cam_ids = sorted((set(self._camera_filenames.keys()) | set(relinked.keys())) - excluded)
            unmatched: tuple[str, ...] = ()
        else:
            found_in_folder = set(_scan_cam_n_ids(folder))
            cam_ids = sorted((found_in_folder | expected_project | set(relinked.keys())) - excluded)
            all_videos = _scan_video_filenames(folder)
            unmatched = tuple(name for name in all_videos if _CAM_N_PATTERN.fullmatch(name) is None)

        rows: list[tuple[int, Path, bool, str]] = []
        for cam_id in cam_ids:
            if cam_id in relinked:
                path = relinked[cam_id]
                kind_str = probe_path(path)
                rows.append((cam_id, path, True, kind_str))
            else:
                path = folder / self._expected_filename(cam_id)
                kind_str = probe_path(path)
                rows.append((cam_id, path, False, kind_str))
        return rows, unmatched

    def _summarize_source(self, kind: str, key: str) -> _SourceSummary:
        folder = self._effective_folder_for(kind, key)
        folder_kind = probe_path(folder)
        rows, unmatched = self._resolved_rows_for(kind, key)
        found = sum(1 for _, _, _, st in rows if st == "file")
        expected = len(rows)
        has_error = folder_kind in ("broken_symlink", "symlink_loop", "unreadable") or any(
            st in ("broken_symlink", "symlink_loop", "unreadable") for _, _, _, st in rows
        )
        has_missing = (expected > 0 and found < expected) or (expected == 0 and bool(unmatched))
        return _SourceSummary(
            found=found,
            expected=expected,
            has_error=has_error,
            has_missing=has_missing,
            unmatched_videos=unmatched,
        )

    def _collect_discovered_video_names(self) -> list[str]:
        """Gather candidate video filenames across all currently configured folders."""
        folders: list[Path] = [
            self._effective_folder_for("extrinsic", "extrinsic"),
            self._effective_folder_for("intrinsic", "intrinsic"),
        ]
        for name in self._recordings_draft:
            folders.append(self._effective_folder_for("ext_rec", name))
        for name in self._local_recordings:
            folders.append(self._effective_folder_for("local_rec", name))

        discovered: set[str] = set()
        for folder in folders:
            discovered.update(_scan_video_filenames(folder))
        return sorted(discovered, key=str.casefold)

    # -------------------------------------------------------------------------
    # UI refresh
    # -------------------------------------------------------------------------

    def _refresh_all(self, *, select_kind: str | None = None, select_key: str | None = None) -> None:
        target_kind = select_kind or self._selected_kind
        target_key = select_key or self._selected_key
        self._refresh_top_bar()
        self._rebuild_sources_list(target_kind, target_key)
        self._refresh_detail_pane()
        self._refresh_footer()

    def _refresh_top_bar(self) -> None:
        if not self._camera_filenames:
            self._naming_summary_label.setText("cam_{id}.mp4 (default)")
        else:
            preview = ", ".join(f"{cid}: {fname}" for cid, fname in sorted(self._camera_filenames.items())[:3])
            if len(self._camera_filenames) > 3:
                preview += f", +{len(self._camera_filenames) - 3} more"
            self._naming_summary_label.setText(f"Custom ({preview})")
        self._customize_names_btn.setText("Edit Filenames...")

    def _add_section_header(self, title: str) -> None:
        item = QListWidgetItem(title)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        tokens = current_tokens()
        item.setForeground(QColor(tokens.text_muted))
        font = item.font()
        font.setBold(True)
        font.setPointSize(max(font.pointSize() - 1, 8))
        item.setFont(font)
        self._sources_list.addItem(item)

    def _add_source_item(self, kind: str, key: str, label: str, tag: str = "") -> QListWidgetItem:
        summary = self._summarize_source(kind, key)
        tokens = current_tokens()

        if summary.has_error:
            glyph = "●"
            color = QColor(tokens.error)
        elif summary.expected > 0 and summary.found == summary.expected:
            glyph = "●"
            color = QColor(tokens.success)
        elif summary.has_missing:
            glyph = "▲"
            color = QColor(tokens.warning)
        else:
            glyph = "○"
            color = QColor(tokens.text_muted)

        count_text = f"{summary.found}/{summary.expected}" if summary.expected > 0 else "0"
        tag_part = f" [{tag}]" if tag else ""
        item = QListWidgetItem(f"{glyph}  {label}{tag_part}   ({count_text})")
        item.setData(_ROLE_KIND, kind)
        item.setData(_ROLE_KEY, key)
        item.setForeground(color)
        self._sources_list.addItem(item)
        return item

    def _rebuild_sources_list(self, select_kind: str, select_key: str) -> None:
        self._sources_list.blockSignals(True)
        self._sources_list.clear()

        self._add_section_header("CALIBRATION")
        int_item = self._add_source_item("intrinsic", "intrinsic", "Intrinsic")
        ext_item = self._add_source_item("extrinsic", "extrinsic", "Extrinsic")

        self._add_section_header("RECORDINGS")
        local_folded = {n.casefold() for n in self._local_recordings}
        rec_items: list[QListWidgetItem] = []

        for name in self._local_recordings:
            rec_items.append(self._add_source_item("local_rec", name, name, tag="Loc"))

        for name in sorted(self._recordings_draft.keys(), key=str.casefold):
            tag = "Ext!" if name.casefold() in local_folded else "Ext"
            rec_items.append(self._add_source_item("ext_rec", name, name, tag=tag))

        if not self._local_recordings and not self._recordings_draft:
            empty_item = QListWidgetItem("   (none)")
            empty_item.setFlags(Qt.ItemFlag.NoItemFlags)
            empty_item.setForeground(QColor(current_tokens().text_muted))
            self._sources_list.addItem(empty_item)

        target_item: QListWidgetItem | None = None
        for item in [int_item, ext_item, *rec_items]:
            if item.data(_ROLE_KIND) == select_kind and item.data(_ROLE_KEY) == select_key:
                target_item = item
                break
        if target_item is None:
            target_item = int_item
            self._selected_kind = "intrinsic"
            self._selected_key = "intrinsic"
        else:
            self._selected_kind = select_kind
            self._selected_key = select_key

        self._sources_list.setCurrentItem(target_item)
        self._sources_list.blockSignals(False)
        self._remove_rec_btn.setEnabled(self._selected_kind == "ext_rec")

    def _on_source_selected(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        if current is None:
            return
        kind = current.data(_ROLE_KIND)
        key = current.data(_ROLE_KEY)
        if not isinstance(kind, str) or not isinstance(key, str):
            return
        self._selected_kind = kind
        self._selected_key = key
        self._remove_rec_btn.setEnabled(kind == "ext_rec")
        self._refresh_detail_pane()

    def _refresh_detail_pane(self) -> None:
        self._updating_detail = True
        try:
            kind = self._selected_kind
            key = self._selected_key
            draft = self._draft_for(kind, key)
            is_local_rec = kind == "local_rec"
            is_ext_rec = kind == "ext_rec"
            is_calibration = kind in ("intrinsic", "extrinsic")

            if kind == "intrinsic":
                self._detail_title.setText("Intrinsic Calibration")
            elif kind == "extrinsic":
                self._detail_title.setText("Extrinsic Calibration")
            elif is_local_rec:
                self._detail_title.setText(f"Recording: {key} (Local)")
            else:
                self._detail_title.setText(f"Recording: {key}")

            has_custom_override = draft is not None and (
                draft.folder is not None
                or bool(draft.relinked_files)
                or bool(draft.excluded_cam_ids)
                or draft.timestamps is not None
            )
            self._use_default_btn.setVisible(is_calibration or is_local_rec)
            self._use_default_btn.setEnabled(has_custom_override)

            self._session_name_row.setVisible(is_ext_rec)
            if is_ext_rec:
                self._session_name_edit.setText(key)

            effective_folder = self._effective_folder_for(kind, key)
            self._folder_edit.setReadOnly(is_local_rec)
            self._browse_folder_btn.setEnabled(not is_local_rec)
            if is_local_rec:
                self._folder_edit.setText(str(effective_folder))
                self._folder_edit.setPlaceholderText("")
            elif draft is not None and draft.folder is not None:
                self._folder_edit.setText(str(draft.folder))
                self._folder_edit.setPlaceholderText("")
            else:
                self._folder_edit.setText("")
                self._folder_edit.setPlaceholderText(f"Workspace default: {self._default_dir_for(kind, key)}")

            # Folder status text
            folder_kind = probe_path(effective_folder)
            self._open_folder_btn.setEnabled(folder_kind == "dir")
            self._open_folder_btn.setToolTip(
                f"Open {effective_folder} in the system file manager"
                if folder_kind == "dir"
                else "Folder does not exist on disk"
            )
            if is_local_rec:
                self._folder_status_label.setText(
                    "Local workspace folder under recordings/ (timestamps and individual cameras can be overridden)."
                )
                apply_style(self._folder_status_label, Style.HELPER_TEXT)
            elif folder_kind == "dir":
                if draft is not None and draft.folder is not None:
                    self._folder_status_label.setText("External folder (input stays read-only).")
                else:
                    self._folder_status_label.setText("Workspace default folder.")
                apply_style(self._folder_status_label, Style.HELPER_TEXT)
            elif folder_kind == "broken_symlink":
                self._folder_status_label.setText("Broken symlink.")
                apply_style(self._folder_status_label, Style.ERROR_TEXT)
            elif folder_kind == "symlink_loop":
                self._folder_status_label.setText("Symlink loop detected.")
                apply_style(self._folder_status_label, Style.ERROR_TEXT)
            elif folder_kind == "unreadable":
                self._folder_status_label.setText("Folder is not readable.")
                apply_style(self._folder_status_label, Style.ERROR_TEXT)
            else:
                self._folder_status_label.setText("Folder does not currently exist (can still be saved).")
                apply_style(self._folder_status_label, Style.WARNING_TEXT)

            # Resolved camera files table + State B unmatched banner
            rows, unmatched = self._resolved_rows_for(kind, key)
            found_count = sum(1 for _, _, _, st in rows if st == "file")
            show_banner = not self._camera_filenames and folder_kind == "dir" and found_count == 0 and bool(unmatched)
            self._unmatched_banner.setVisible(show_banner)
            if show_banner:
                shown = ", ".join(unmatched[:4])
                if len(unmatched) > 4:
                    shown += f", +{len(unmatched) - 4} more"
                self._unmatched_banner_label.setText(
                    f"No cam_N.mp4 files found in this folder. Found {len(unmatched)} video(s): {shown}."
                )

            excluded_count = len(draft.excluded_cam_ids) if draft is not None else 0
            self._restore_excluded_btn.setVisible(excluded_count > 0)
            if excluded_count > 0:
                self._restore_excluded_btn.setText(f"Restore Excluded ({excluded_count})")

            if rows:
                self._files_header_label.setText(f"Resolved Camera Files ({found_count} of {len(rows)} found)")
            else:
                self._files_header_label.setText("Resolved Camera Files (none)")

            self._populate_files_table(rows, allow_relink=True)

            # Timestamps row
            show_ts = kind != "intrinsic"
            self._ts_row.setVisible(show_ts)
            if show_ts:
                auto_ts = effective_folder / "timestamps.csv"
                has_auto_ts = probe_path(auto_ts) == "file"
                self._ts_edit.setReadOnly(False)
                self._ts_browse_btn.setEnabled(True)
                custom_ts = draft.timestamps if draft is not None else None
                if custom_ts is not None:
                    self._ts_edit.setText(str(custom_ts))
                    self._ts_clear_btn.setEnabled(True)
                else:
                    self._ts_edit.setText("")
                    self._ts_edit.setPlaceholderText(
                        "timestamps.csv (auto-detected)" if has_auto_ts else "None (inferred in memory)"
                    )
                    self._ts_clear_btn.setEnabled(False)
        finally:
            self._updating_detail = False

    def _populate_files_table(
        self,
        rows: list[tuple[int, Path, bool, str]],
        *,
        allow_relink: bool,
    ) -> None:
        self._files_table.setRowCount(0)

        for cam_id, path, is_relinked, status_kind in rows:
            row = self._files_table.rowCount()
            self._files_table.insertRow(row)

            cam_item = QTableWidgetItem(str(cam_id))
            cam_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._files_table.setItem(row, 0, cam_item)

            display_name = _elide_left(str(path)) if is_relinked else path.name
            file_item = QTableWidgetItem(display_name)
            file_item.setToolTip(str(path))
            self._files_table.setItem(row, 1, file_item)

            if status_kind == "file":
                status_text = "✓ Relinked" if is_relinked else "✓ Found"
                status_style = Style.SUCCESS_TEXT
            elif status_kind == "broken_symlink":
                status_text = "✗ Broken link"
                status_style = Style.ERROR_TEXT
            elif status_kind == "symlink_loop":
                status_text = "✗ Symlink loop"
                status_style = Style.ERROR_TEXT
            elif status_kind == "unreadable":
                status_text = "✗ Unreadable"
                status_style = Style.ERROR_TEXT
            else:
                status_text = "✗ Missing"
                status_style = Style.WARNING_TEXT

            status_label = QLabel(status_text)
            status_label.setContentsMargins(6, 0, 6, 0)
            apply_style(status_label, status_style)
            self._files_table.setCellWidget(row, 2, status_label)

            action_widget = QWidget()
            action_layout = QHBoxLayout(action_widget)
            action_layout.setContentsMargins(4, 2, 4, 2)
            action_layout.setSpacing(4)
            relink_btn = QPushButton("Relink...")
            relink_btn.setMinimumWidth(68)
            relink_btn.setEnabled(allow_relink)
            relink_btn.setToolTip(
                "Choose a specific video file for this camera in this source"
                if allow_relink
                else "Local recording folders use files directly inside recordings/"
            )
            relink_btn.clicked.connect(partial(self._on_relink_camera, cam_id))
            action_layout.addWidget(relink_btn)
            if is_relinked:
                revert_btn = QPushButton("↺")
                revert_btn.setFixedWidth(28)
                revert_btn.setToolTip("Revert to folder convention")
                revert_btn.clicked.connect(partial(self._on_revert_relink_camera, cam_id))
                action_layout.addWidget(revert_btn)
            exclude_btn = QPushButton("×")
            exclude_btn.setFixedWidth(26)
            exclude_btn.setToolTip(f"Exclude camera {cam_id} from this source")
            exclude_btn.clicked.connect(partial(self._on_exclude_camera, cam_id))
            action_layout.addWidget(exclude_btn)
            self._files_table.setCellWidget(row, 3, action_widget)

    # -------------------------------------------------------------------------
    # User actions
    # -------------------------------------------------------------------------

    def _on_customize_camera_filenames(self) -> None:
        dlg = _CameraFilenamesDialog(
            self._workspace,
            self._camera_filenames,
            self._collect_discovered_video_names(),
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_mapping is not None:
            self._camera_filenames = dict(dlg.result_mapping)
            self._refresh_all()

    def _on_map_from_current_folder(self) -> None:
        folder = self._effective_folder_for(self._selected_kind, self._selected_key)
        discovered = _scan_video_filenames(folder)
        dlg = _CameraFilenamesDialog(
            self._workspace,
            self._camera_filenames,
            discovered or self._collect_discovered_video_names(),
            preseed_from_suggestions=True,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_mapping is not None:
            self._camera_filenames = dict(dlg.result_mapping)
            self._refresh_all()

    def _on_folder_text_edited(self, text: str) -> None:
        if self._updating_detail:
            return
        draft = self._draft_for(self._selected_kind, self._selected_key)
        if draft is None:
            return
        stripped = text.strip()
        draft.folder = anchor_declared_path(stripped, self._workspace) if stripped else None
        draft.excluded_cam_ids.clear()
        self._rebuild_sources_list(self._selected_kind, self._selected_key)
        self._refresh_detail_pane()
        self._refresh_footer()

    def _on_browse_folder(self) -> None:
        draft = self._draft_for(self._selected_kind, self._selected_key)
        if draft is None:
            return
        current = self._effective_folder_for(self._selected_kind, self._selected_key)
        start_dir = str(current) if probe_path(current) == "dir" else str(self._workspace)
        chosen = QFileDialog.getExistingDirectory(self, "Select Video Folder", start_dir)
        if not chosen:
            return
        draft.folder = Path(chosen)
        draft.excluded_cam_ids.clear()
        self._refresh_all()

    def _on_open_folder(self) -> None:
        folder = self._effective_folder_for(self._selected_kind, self._selected_key)
        if probe_path(folder) == "dir":
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _on_use_default_for_selected(self) -> None:
        if self._selected_kind == "intrinsic":
            self._intrinsic_draft = _SourceDraft()
        elif self._selected_kind == "extrinsic":
            self._extrinsic_draft = _SourceDraft()
        elif self._selected_kind == "local_rec":
            self._local_rec_drafts[self._selected_key] = _SourceDraft()
        self._refresh_all()

    def _on_relink_camera(self, cam_id: int) -> None:
        draft = self._draft_for(self._selected_kind, self._selected_key)
        if draft is None:
            return
        existing = draft.relinked_files.get(cam_id)
        if existing is not None and probe_path(existing.parent) == "dir":
            start_dir = str(existing.parent)
        else:
            folder = self._effective_folder_for(self._selected_kind, self._selected_key)
            start_dir = str(folder) if probe_path(folder) == "dir" else str(self._workspace)
        chosen, _ = QFileDialog.getOpenFileName(
            self, f"Relink Video for Camera {cam_id}", start_dir, _VIDEO_FILE_FILTER
        )
        if not chosen:
            return
        draft.relinked_files[cam_id] = Path(chosen)
        self._refresh_all()

    def _on_revert_relink_camera(self, cam_id: int) -> None:
        draft = self._draft_for(self._selected_kind, self._selected_key)
        if draft is None:
            return
        draft.relinked_files.pop(cam_id, None)
        self._refresh_all()

    def _on_exclude_camera(self, cam_id: int) -> None:
        draft = self._draft_for(self._selected_kind, self._selected_key)
        if draft is None:
            return
        draft.relinked_files.pop(cam_id, None)
        draft.excluded_cam_ids.add(cam_id)
        # If every camera in Intrinsic has been excluded, return cleanly to the
        # no-override workspace default rather than leaving a broken empty table.
        rows, _ = self._resolved_rows_for(self._selected_kind, self._selected_key)
        if not rows and self._selected_kind == "intrinsic":
            self._intrinsic_draft = _SourceDraft()
        self._refresh_all()

    def _on_restore_excluded_cameras(self) -> None:
        draft = self._draft_for(self._selected_kind, self._selected_key)
        if draft is None:
            return
        draft.excluded_cam_ids.clear()
        self._refresh_all()

    def _on_timestamps_text_edited(self, text: str) -> None:
        if self._updating_detail:
            return
        draft = self._draft_for(self._selected_kind, self._selected_key)
        if draft is None:
            return
        stripped = text.strip()
        draft.timestamps = anchor_declared_path(stripped, self._workspace) if stripped else None
        self._ts_clear_btn.setEnabled(draft.timestamps is not None)
        self._refresh_footer()

    def _on_browse_timestamps(self) -> None:
        draft = self._draft_for(self._selected_kind, self._selected_key)
        if draft is None:
            return
        folder = self._effective_folder_for(self._selected_kind, self._selected_key)
        start_dir = str(folder) if probe_path(folder) == "dir" else str(self._workspace)
        chosen, _ = QFileDialog.getOpenFileName(self, "Select Timestamps CSV", start_dir, _CSV_FILE_FILTER)
        if not chosen:
            return
        draft.timestamps = Path(chosen)
        self._refresh_detail_pane()
        self._refresh_footer()

    def _on_clear_timestamps(self) -> None:
        draft = self._draft_for(self._selected_kind, self._selected_key)
        if draft is None:
            return
        draft.timestamps = None
        self._refresh_detail_pane()
        self._refresh_footer()

    def _unique_session_name(self, base: str) -> str:
        taken = {n.casefold() for n in self._recordings_draft} | {n.casefold() for n in self._local_recordings}
        if base.casefold() not in taken:
            return base
        idx = 2
        while f"{base}_{idx}".casefold() in taken:
            idx += 1
        return f"{base}_{idx}"

    def _on_add_recording_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Recording Session Folder", str(self._workspace))
        if not chosen:
            return
        path = Path(chosen)
        direct_videos = _scan_video_filenames(path)
        if not direct_videos:
            try:
                subdirs = sorted(
                    (p for p in path.iterdir() if probe_path(p) == "dir" and validate_session_name(p.name) is None),
                    key=lambda p: p.name.casefold(),
                )
            except OSError:
                subdirs = []
            if subdirs:
                reply = QMessageBox.question(
                    self,
                    "Import Recording Subfolders",
                    f"No video files were found directly in '{path.name}', "
                    f"but it contains {len(subdirs)} subfolder(s).\n\n"
                    "Add each subfolder as a separate recording session?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    existing_folded = {n.casefold() for n in self._recordings_draft} | {
                        n.casefold() for n in self._local_recordings
                    }
                    first_added: str | None = None
                    for sub in subdirs:
                        if sub.name.casefold() in existing_folded:
                            continue
                        self._recordings_draft[sub.name] = _SourceDraft(folder=sub)
                        existing_folded.add(sub.name.casefold())
                        if first_added is None:
                            first_added = sub.name
                    if first_added is not None:
                        self._refresh_all(select_kind="ext_rec", select_key=first_added)
                    return

        base = path.name if validate_session_name(path.name) is None else "session"
        name = self._unique_session_name(base)
        self._recordings_draft[name] = _SourceDraft(folder=path)
        self._refresh_all(select_kind="ext_rec", select_key=name)

    def _on_remove_recording(self) -> None:
        if self._selected_kind != "ext_rec":
            return
        self._recordings_draft.pop(self._selected_key, None)
        self._refresh_all(select_kind="extrinsic", select_key="extrinsic")

    def _on_session_name_edited(self) -> None:
        if self._updating_detail or self._selected_kind != "ext_rec":
            return
        old_name = self._selected_key
        new_name = self._session_name_edit.text().strip()
        if new_name == old_name:
            return
        err = validate_session_name(new_name)
        if err is not None:
            self._status_label.setText(err)
            apply_style(self._status_label, Style.ERROR_TEXT)
            self._session_name_edit.setText(old_name)
            return
        other_folded = {n.casefold() for n in self._recordings_draft if n != old_name}
        if new_name.casefold() in other_folded:
            self._status_label.setText(f"Recording session '{new_name}' already exists.")
            apply_style(self._status_label, Style.ERROR_TEXT)
            self._session_name_edit.setText(old_name)
            return
        draft = self._recordings_draft.pop(old_name)
        self._recordings_draft[new_name] = draft
        self._refresh_all(select_kind="ext_rec", select_key=new_name)

    def _on_reset_all(self) -> None:
        self._camera_filenames.clear()
        self._intrinsic_draft = _SourceDraft()
        self._extrinsic_draft = _SourceDraft()
        self._recordings_draft.clear()
        self._local_rec_drafts = {name: _SourceDraft() for name in self._local_recordings}
        self._refresh_all(select_kind="intrinsic", select_key="intrinsic")

    # -------------------------------------------------------------------------
    # Build InputPaths + validation + Apply
    # -------------------------------------------------------------------------

    def _draft_to_input_source(
        self,
        kind: str,
        key: str,
        draft: _SourceDraft,
        section_label: str,
    ) -> tuple[InputSource | None, list[str]]:
        errors: list[str] = []
        default_dir = self._default_dir_for(kind, key)
        effective_folder = draft.folder if draft.folder is not None else default_dir

        if draft.timestamps is not None and _is_inside_outputs(draft.timestamps, self._workspace):
            errors.append(f"{section_label}: timestamps path cannot point inside outputs/.")

        if draft.relinked_files or draft.excluded_cam_ids:
            # Build complete files map combining relinked overrides with non-excluded folder cameras
            rows, _ = self._resolved_rows_for(kind, key)
            merged: dict[int, Path] = {}
            seen_paths: dict[str, int] = {}
            for cam_id, path, _is_relinked, _status in rows:
                if _is_inside_outputs(path, self._workspace):
                    errors.append(f"{section_label}: camera {cam_id} path cannot point inside outputs/.")
                    continue
                norm = os.path.normcase(str(path))
                if norm in seen_paths:
                    errors.append(f"{section_label}: cameras {seen_paths[norm]} and {cam_id} share the same file.")
                    continue
                seen_paths[norm] = cam_id
                merged[cam_id] = path
            if errors:
                return None, errors
            if not merged:
                if kind in ("intrinsic", "local_rec"):
                    return None, []
                return None, [f"{section_label}: at least one camera video is required."]
            return InputSource(files=merged, timestamps=draft.timestamps), []

        if draft.folder is not None:
            if _is_inside_outputs(draft.folder, self._workspace):
                errors.append(f"{section_label}: folder cannot point inside outputs/.")
            if errors:
                return None, errors
            return InputSource(folder=draft.folder, timestamps=draft.timestamps), []

        if draft.timestamps is not None:
            if errors:
                return None, errors
            return InputSource(folder=effective_folder, timestamps=draft.timestamps), []

        if kind == "ext_rec":
            errors.append(f"{section_label}: folder path cannot be empty.")
            return None, errors

        return None, errors

    def build_input_paths(self) -> tuple[InputPaths | None, list[str], list[str]]:
        """Return (InputPaths, errors, warnings) from the current dialog state."""
        errors: list[str] = []
        warnings: list[str] = []

        intrinsic, i_errs = self._draft_to_input_source("intrinsic", "intrinsic", self._intrinsic_draft, "Intrinsic")
        extrinsic, e_errs = self._draft_to_input_source("extrinsic", "extrinsic", self._extrinsic_draft, "Extrinsic")
        errors.extend(i_errs)
        errors.extend(e_errs)

        local_folded = {n.casefold(): n for n in self._local_recordings}
        recordings: dict[str, InputSource] = {}
        for name, draft in self._local_rec_drafts.items():
            if draft.timestamps is None and not draft.relinked_files and not draft.excluded_cam_ids:
                continue
            src, r_errs = self._draft_to_input_source("local_rec", name, draft, f"Recording '{name}'")
            errors.extend(r_errs)
            if src is not None:
                recordings[name] = src

        for name, draft in self._recordings_draft.items():
            name_err = validate_session_name(name)
            if name_err is not None:
                errors.append(name_err)
                continue
            src, r_errs = self._draft_to_input_source("ext_rec", name, draft, f"Recording '{name}'")
            errors.extend(r_errs)
            if src is not None:
                recordings[name] = src
            if name.casefold() in local_folded:
                warnings.append(f"Recording '{name}' matches local folder recordings/{local_folded[name.casefold()]}.")

        if errors:
            return None, errors, warnings

        new_inputs = InputPaths(
            intrinsic=intrinsic,
            extrinsic=extrinsic,
            recordings=recordings,
            camera_filenames=dict(self._camera_filenames),
        )

        if self._has_existing_calibration and (
            new_inputs.intrinsic != self._original_inputs.intrinsic
            or new_inputs.extrinsic != self._original_inputs.extrinsic
            or new_inputs.camera_filenames != self._original_inputs.camera_filenames
        ):
            warnings.append(
                "Changing calibration paths or camera filenames will reload the workspace. "
                "If cameras or resolutions changed, you may need to reset or re-run calibration."
            )

        return new_inputs, errors, warnings

    def _refresh_footer(self) -> None:
        new_inputs, errors, warnings = self.build_input_paths()
        tasks_running = self._coordinator.task_manager.blocking_task_count > 0
        has_changes = new_inputs is not None and new_inputs != self._original_inputs

        if errors:
            self._status_label.setText(errors[0])
            apply_style(self._status_label, Style.ERROR_TEXT)
        elif tasks_running:
            self._status_label.setText("Wait for active background tasks to finish before applying path changes.")
            apply_style(self._status_label, Style.WARNING_TEXT)
        elif warnings:
            self._status_label.setText(warnings[0])
            apply_style(self._status_label, Style.WARNING_TEXT)
        else:
            self._status_label.setText("")

        can_apply = has_changes and not errors and not tasks_running
        self._apply_btn.setEnabled(can_apply)
        if tasks_running:
            self._apply_btn.setToolTip("Disabled while a background task is running.")
        elif not has_changes:
            self._apply_btn.setToolTip("No changes to apply.")
        elif errors:
            self._apply_btn.setToolTip(errors[0])
        else:
            self._apply_btn.setToolTip("Save project_settings.toml and reload this workspace.")

    def _on_apply(self) -> None:
        new_inputs, errors, _warnings = self.build_input_paths()
        if errors or new_inputs is None:
            self._refresh_footer()
            return
        if self._coordinator.task_manager.blocking_task_count > 0:
            self._refresh_footer()
            return

        try:
            self._coordinator.settings_repository.set_input_paths(new_inputs, self._workspace)
        except (ValueError, PersistenceError, OSError) as exc:
            logger.error(f"Failed to save input paths: {exc}")
            self._status_label.setText(f"Failed to save project_settings.toml: {exc}")
            apply_style(self._status_label, Style.ERROR_TEXT)
            return

        self.accept()
