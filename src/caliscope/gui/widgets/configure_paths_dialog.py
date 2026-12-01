"""Modal dialog for configuring external input video paths (File -> Configure Paths...)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from caliscope.core.workspace_paths import (
    InputPaths,
    InputSource,
    anchor_declared_path,
    validate_session_name,
)
from caliscope.gui.theme import Style, apply_style
from caliscope.persistence import PersistenceError
from caliscope.workspace_guide import probe_path

if TYPE_CHECKING:
    from caliscope.workspace_coordinator import WorkspaceCoordinator

logger = logging.getLogger(__name__)

_VIDEO_FILE_FILTER = "Video files (*.mp4 *.MP4 *.mov *.MOV *.mkv *.avi *.m4v);;All files (*)"
_CSV_FILE_FILTER = "CSV files (*.csv);;All files (*)"


def _is_inside_outputs(path: Path, workspace_dir: Path) -> bool:
    outputs_root = workspace_dir / "outputs"
    anchored = anchor_declared_path(path, workspace_dir)
    try:
        rel = anchored.relative_to(outputs_root)
        return ".." not in rel.parts
    except ValueError:
        return False


def _file_status_text(raw: str, workspace_dir: Path) -> tuple[str, Style]:
    text = raw.strip()
    if not text:
        return "Empty", Style.WARNING_TEXT
    path = anchor_declared_path(text, workspace_dir)
    kind = probe_path(path)
    if kind == "file":
        return "Found", Style.HELPER_TEXT
    if kind == "broken_symlink":
        return "Broken link", Style.ERROR_TEXT
    if kind == "symlink_loop":
        return "Symlink loop", Style.ERROR_TEXT
    if kind == "unreadable":
        return "Unreadable", Style.ERROR_TEXT
    return "Missing", Style.WARNING_TEXT


class _SourceEditor(QWidget):
    """Editor for one InputSource (Default / Folder / Explicit Files)."""

    changed = Signal()

    def __init__(
        self,
        workspace_dir: Path,
        default_label: str,
        initial: InputSource | None,
        *,
        allow_default: bool = True,
        allow_timestamps: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._workspace_dir = workspace_dir
        self._allow_default = allow_default
        self._allow_timestamps = allow_timestamps

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Mode selector
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Source mode:"))
        self._mode_combo = QComboBox()
        if allow_default:
            self._mode_combo.addItem("Default (workspace folder)", "default")
        self._mode_combo.addItem("External Folder (cam_N.mp4)", "folder")
        self._mode_combo.addItem("Explicit Camera Files", "files")
        mode_row.addWidget(self._mode_combo)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        self._stack = QStackedWidget()
        layout.addWidget(self._stack, 1)

        # Page 0 (optional): Default
        if allow_default:
            default_page = QWidget()
            default_layout = QVBoxLayout(default_page)
            default_layout.setContentsMargins(0, 4, 0, 0)
            info = QLabel(f"Uses the default workspace directory:\n{default_label}")
            info.setWordWrap(True)
            apply_style(info, Style.HELPER_TEXT)
            default_layout.addWidget(info)
            default_layout.addStretch()
            self._stack.addWidget(default_page)

        # Folder page
        folder_page = QWidget()
        folder_layout = QVBoxLayout(folder_page)
        folder_layout.setContentsMargins(0, 4, 0, 0)
        folder_layout.setSpacing(6)
        folder_row = QHBoxLayout()
        self._folder_edit = QLineEdit()
        self._folder_edit.setPlaceholderText("Select folder containing cam_N.mp4 videos...")
        self._folder_browse_btn = QPushButton("Browse...")
        folder_row.addWidget(self._folder_edit, 1)
        folder_row.addWidget(self._folder_browse_btn)
        folder_layout.addLayout(folder_row)

        self._folder_status = QLabel("")
        apply_style(self._folder_status, Style.HELPER_TEXT)
        folder_layout.addWidget(self._folder_status)
        folder_layout.addStretch()
        self._stack.addWidget(folder_page)

        # Explicit files page
        files_page = QWidget()
        files_layout = QVBoxLayout(files_page)
        files_layout.setContentsMargins(0, 4, 0, 0)
        files_layout.setSpacing(6)

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Camera ID", "Video File", "Status"])
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        files_layout.addWidget(self._table, 1)

        table_btns = QHBoxLayout()
        self._add_cam_btn = QPushButton("Add Camera")
        self._browse_row_btn = QPushButton("Browse File...")
        self._remove_cam_btn = QPushButton("Remove Selected")
        table_btns.addWidget(self._add_cam_btn)
        table_btns.addWidget(self._browse_row_btn)
        table_btns.addWidget(self._remove_cam_btn)
        table_btns.addStretch()
        files_layout.addLayout(table_btns)

        self._ts_edit: QLineEdit | None = None
        if allow_timestamps:
            ts_row = QHBoxLayout()
            ts_row.addWidget(QLabel("Timestamps CSV (optional):"))
            self._ts_edit = QLineEdit()
            self._ts_edit.setPlaceholderText("Leave empty to infer timestamps in memory")
            ts_browse = QPushButton("Browse...")
            ts_browse.clicked.connect(self._browse_timestamps)
            ts_row.addWidget(self._ts_edit, 1)
            ts_row.addWidget(ts_browse)
            files_layout.addLayout(ts_row)
            self._ts_edit.textChanged.connect(self._emit_changed)

        self._stack.addWidget(files_page)

        # Wire signals
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._folder_edit.textChanged.connect(self._on_folder_changed)
        self._folder_browse_btn.clicked.connect(self._browse_folder)
        self._add_cam_btn.clicked.connect(self._on_add_camera)
        self._browse_row_btn.clicked.connect(self._on_browse_selected_row)
        self._remove_cam_btn.clicked.connect(self._on_remove_camera)

        self.set_source(initial)

    def set_source(self, source: InputSource | None) -> None:
        self._table.setRowCount(0)
        self._folder_edit.setText("")
        if self._ts_edit is not None:
            self._ts_edit.setText("")

        if source is None and self._allow_default:
            self._select_mode("default")
        elif source is not None and source.files is not None:
            self._select_mode("files")
            for cam_id, path in sorted(source.files.items()):
                self._append_camera_row(cam_id, str(path))
            if self._ts_edit is not None and source.timestamps is not None:
                self._ts_edit.setText(str(source.timestamps))
        elif source is not None and source.folder is not None:
            self._select_mode("folder")
            self._folder_edit.setText(str(source.folder))
        else:
            self._select_mode("default" if self._allow_default else "folder")

        self._update_folder_status()
        self.changed.emit()

    def _select_mode(self, mode_key: str) -> None:
        idx = self._mode_combo.findData(mode_key)
        if idx >= 0:
            self._mode_combo.setCurrentIndex(idx)
            self._stack.setCurrentIndex(idx)

    def current_mode(self) -> str:
        return str(self._mode_combo.currentData())

    def _on_mode_changed(self, index: int) -> None:
        self._stack.setCurrentIndex(index)
        self.changed.emit()

    def _on_folder_changed(self) -> None:
        self._update_folder_status()
        self.changed.emit()

    def _emit_changed(self) -> None:
        self.changed.emit()

    def _update_folder_status(self) -> None:
        raw = self._folder_edit.text().strip()
        if not raw:
            self._folder_status.setText("")
            return
        path = anchor_declared_path(raw, self._workspace_dir)
        kind = probe_path(path)
        if kind == "dir":
            self._folder_status.setText("Folder exists.")
            apply_style(self._folder_status, Style.HELPER_TEXT)
        elif kind == "broken_symlink":
            self._folder_status.setText("Warning: broken symlink.")
            apply_style(self._folder_status, Style.ERROR_TEXT)
        elif kind == "symlink_loop":
            self._folder_status.setText("Warning: symlink loop.")
            apply_style(self._folder_status, Style.ERROR_TEXT)
        else:
            self._folder_status.setText("Note: folder does not currently exist (can still be saved).")
            apply_style(self._folder_status, Style.WARNING_TEXT)

    def _browse_folder(self) -> None:
        start_dir = self._folder_edit.text().strip() or str(self._workspace_dir)
        chosen = QFileDialog.getExistingDirectory(self, "Select Video Folder", start_dir)
        if chosen:
            self._folder_edit.setText(chosen)

    def _browse_timestamps(self) -> None:
        assert self._ts_edit is not None
        start_dir = self._ts_edit.text().strip() or str(self._workspace_dir)
        chosen, _ = QFileDialog.getOpenFileName(self, "Select Timestamps CSV", start_dir, _CSV_FILE_FILTER)
        if chosen:
            self._ts_edit.setText(chosen)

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

    def _append_camera_row(self, cam_id: int, file_path: str = "") -> None:
        row = self._table.rowCount()
        self._table.insertRow(row)

        spin = QSpinBox()
        spin.setRange(0, 9999)
        spin.setValue(cam_id)
        spin.valueChanged.connect(self._emit_changed)
        self._table.setCellWidget(row, 0, spin)

        edit = QLineEdit(file_path)
        edit.setPlaceholderText("Path to camera video file...")
        self._table.setCellWidget(row, 1, edit)

        status_label = QLabel()
        status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._table.setCellWidget(row, 2, status_label)

        def _refresh_status(text: str = "", lbl: QLabel = status_label) -> None:
            msg, style = _file_status_text(text, self._workspace_dir)
            lbl.setText(msg)
            apply_style(lbl, style)
            self.changed.emit()

        edit.textChanged.connect(_refresh_status)
        _refresh_status(file_path)

    def _on_add_camera(self) -> None:
        self._append_camera_row(self._next_cam_id())
        self._table.selectRow(self._table.rowCount() - 1)
        self.changed.emit()

    def _on_browse_selected_row(self) -> None:
        row = self._table.currentRow()
        if row < 0:
            if self._table.rowCount() == 0:
                self._on_add_camera()
                row = 0
            else:
                return
        edit = self._table.cellWidget(row, 1)
        if not isinstance(edit, QLineEdit):
            return
        start_dir = str(Path(edit.text().strip()).parent) if edit.text().strip() else str(self._workspace_dir)
        chosen, _ = QFileDialog.getOpenFileName(self, "Select Camera Video", start_dir, _VIDEO_FILE_FILTER)
        if chosen:
            edit.setText(chosen)

    def _on_remove_camera(self) -> None:
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)
            self.changed.emit()

    def build_source(self, section_label: str) -> tuple[InputSource | None, list[str]]:
        """Build an InputSource from current widget values plus validation errors."""
        mode = self.current_mode()
        if mode == "default":
            return None, []

        if mode == "folder":
            raw = self._folder_edit.text().strip()
            if not raw:
                return None, [f"{section_label}: folder path cannot be empty."]
            folder = anchor_declared_path(raw, self._workspace_dir)
            if _is_inside_outputs(folder, self._workspace_dir):
                return None, [f"{section_label}: folder cannot point inside outputs/."]
            return InputSource(folder=folder), []

        # Explicit files mode
        errors: list[str] = []
        files: dict[int, Path] = {}
        seen_paths: dict[str, int] = {}

        if self._table.rowCount() == 0:
            errors.append(f"{section_label}: add at least one camera file.")

        for row in range(self._table.rowCount()):
            spin = self._table.cellWidget(row, 0)
            edit = self._table.cellWidget(row, 1)
            if not isinstance(spin, QSpinBox) or not isinstance(edit, QLineEdit):
                continue
            cam_id = spin.value()
            raw_file = edit.text().strip()
            if cam_id in files:
                errors.append(f"{section_label}: duplicate Camera ID {cam_id}.")
                continue
            if not raw_file:
                errors.append(f"{section_label}: camera {cam_id} file path cannot be empty.")
                continue
            path = anchor_declared_path(raw_file, self._workspace_dir)
            if _is_inside_outputs(path, self._workspace_dir):
                errors.append(f"{section_label}: camera {cam_id} path cannot point inside outputs/.")
                continue
            norm = os.path.normcase(str(path))
            if norm in seen_paths:
                errors.append(f"{section_label}: cameras {seen_paths[norm]} and {cam_id} share the same file.")
                continue
            seen_paths[norm] = cam_id
            files[cam_id] = path

        timestamps: Path | None = None
        if self._ts_edit is not None and self._ts_edit.text().strip():
            timestamps = anchor_declared_path(self._ts_edit.text().strip(), self._workspace_dir)
            if _is_inside_outputs(timestamps, self._workspace_dir):
                errors.append(f"{section_label}: timestamps path cannot point inside outputs/.")

        if errors:
            return None, errors
        return InputSource(files=files, timestamps=timestamps), []


class _RecordingEditDialog(QDialog):
    """Sub-dialog for adding or editing one named recording override."""

    def __init__(
        self,
        workspace_dir: Path,
        existing_names: set[str],
        initial_name: str = "",
        initial_source: InputSource | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._workspace_dir = workspace_dir
        self._existing_folded = {n.casefold() for n in existing_names if n.casefold() != initial_name.casefold()}
        self.setWindowTitle("Edit Recording Source" if initial_name else "Add Recording Source")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Session name:"))
        self._name_edit = QLineEdit(initial_name)
        self._name_edit.setPlaceholderText("e.g. walk_01")
        name_row.addWidget(self._name_edit, 1)
        layout.addLayout(name_row)

        self._editor = _SourceEditor(
            workspace_dir,
            default_label="",
            initial=initial_source,
            allow_default=False,
            allow_timestamps=True,
        )
        layout.addWidget(self._editor, 1)

        self._error_label = QLabel("")
        self._error_label.setWordWrap(True)
        apply_style(self._error_label, Style.ERROR_TEXT)
        layout.addWidget(self._error_label)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._name_edit.textChanged.connect(self._validate)
        self._editor.changed.connect(self._validate)
        self._result: tuple[str, InputSource] | None = None
        self._validate()

    def _validate(self) -> tuple[str, InputSource | None, list[str]]:
        name = self._name_edit.text().strip()
        errors: list[str] = []
        name_err = validate_session_name(name)
        if name_err is not None:
            errors.append(name_err)
        elif name.casefold() in self._existing_folded:
            errors.append(f"Recording '{name}' is already configured.")

        source, source_errors = self._editor.build_source("Recording")
        errors.extend(source_errors)

        self._error_label.setText(errors[0] if errors else "")
        self._ok_btn.setEnabled(not errors and source is not None)
        return name, source, errors

    def _on_accept(self) -> None:
        name, source, errors = self._validate()
        if not errors and source is not None:
            self._result = (name, source)
            self.accept()

    @property
    def result_entry(self) -> tuple[str, InputSource] | None:
        return self._result


class ConfigurePathsDialog(QDialog):
    """Modal dialog for configuring external input video sources (File -> Configure Paths...)."""

    def __init__(self, coordinator: WorkspaceCoordinator, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Configure Input Paths")
        self.setMinimumSize(640, 480)

        self._coordinator = coordinator
        self._workspace = coordinator.workspace
        self._original_inputs = coordinator.workspace_guide.inputs
        self._recordings: dict[str, InputSource] = dict(self._original_inputs.recordings)
        self._has_existing_calibration = bool(
            coordinator.camera_array.cameras or coordinator.capture_volume_repository.camera_array_path.exists()
        )

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "Point intrinsic, extrinsic, or recording videos to external folders or explicit camera files. "
            "Input folders stay read-only; generated outputs are written under outputs/ in this workspace."
        )
        intro.setWordWrap(True)
        apply_style(intro, Style.HELPER_TEXT)
        layout.addWidget(intro)

        self._tabs = QTabWidget()
        layout.addWidget(self._tabs, 1)

        # Tab 1: Intrinsic
        self._intrinsic_editor = _SourceEditor(
            self._workspace,
            default_label=str(coordinator.workspace_guide.intrinsic_dir),
            initial=self._original_inputs.intrinsic,
            allow_default=True,
            allow_timestamps=False,
        )
        self._tabs.addTab(self._intrinsic_editor, "Intrinsic")

        # Tab 2: Extrinsic
        self._extrinsic_editor = _SourceEditor(
            self._workspace,
            default_label=str(coordinator.workspace_guide.extrinsic_dir),
            initial=self._original_inputs.extrinsic,
            allow_default=True,
            allow_timestamps=True,
        )
        self._tabs.addTab(self._extrinsic_editor, "Extrinsic")

        # Tab 3: Recordings
        rec_tab = QWidget()
        rec_layout = QVBoxLayout(rec_tab)
        rec_layout.setContentsMargins(8, 8, 8, 8)
        rec_layout.setSpacing(6)

        rec_help = QLabel(
            "Local session folders under recordings/ are discovered automatically. "
            "Add external recording folders or explicit per-camera file mappings below."
        )
        rec_help.setWordWrap(True)
        apply_style(rec_help, Style.HELPER_TEXT)
        rec_layout.addWidget(rec_help)

        self._recordings_list = QListWidget()
        rec_layout.addWidget(self._recordings_list, 1)

        rec_btns = QHBoxLayout()
        self._add_rec_btn = QPushButton("Add...")
        self._add_subfolders_btn = QPushButton("Add Subfolders...")
        self._edit_rec_btn = QPushButton("Edit...")
        self._remove_rec_btn = QPushButton("Remove")
        rec_btns.addWidget(self._add_rec_btn)
        rec_btns.addWidget(self._add_subfolders_btn)
        rec_btns.addWidget(self._edit_rec_btn)
        rec_btns.addWidget(self._remove_rec_btn)
        rec_btns.addStretch()
        rec_layout.addLayout(rec_btns)
        self._tabs.addTab(rec_tab, "Recordings")

        # Inline status / warning / save-error banner
        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        # Shared bottom footer
        footer = QHBoxLayout()
        self._reset_btn = QPushButton("Reset All to Default")
        self._cancel_btn = QPushButton("Cancel")
        self._apply_btn = QPushButton("Apply && Reload")
        apply_style(self._apply_btn, Style.PRIMARY_BUTTON)
        footer.addWidget(self._reset_btn)
        footer.addStretch()
        footer.addWidget(self._cancel_btn)
        footer.addWidget(self._apply_btn)
        layout.addLayout(footer)

        # Wire signals
        self._intrinsic_editor.changed.connect(self._refresh_footer)
        self._extrinsic_editor.changed.connect(self._refresh_footer)
        self._add_rec_btn.clicked.connect(self._on_add_recording)
        self._add_subfolders_btn.clicked.connect(self._on_add_subfolders)
        self._edit_rec_btn.clicked.connect(self._on_edit_recording)
        self._remove_rec_btn.clicked.connect(self._on_remove_recording)
        self._recordings_list.itemDoubleClicked.connect(lambda _item: self._on_edit_recording())
        self._reset_btn.clicked.connect(self._on_reset_all)
        self._cancel_btn.clicked.connect(self.reject)
        self._apply_btn.clicked.connect(self._on_apply)

        coordinator.task_manager.active_tasks_changed.connect(self._on_active_tasks_changed)
        self.finished.connect(self._disconnect_signals)

        self._rebuild_recordings_list()
        self._refresh_footer()

    @Slot()
    def _disconnect_signals(self) -> None:
        try:
            self._coordinator.task_manager.active_tasks_changed.disconnect(self._on_active_tasks_changed)
        except (RuntimeError, TypeError):
            pass

    @Slot()
    def _on_active_tasks_changed(self) -> None:
        self._refresh_footer()

    def _rebuild_recordings_list(self) -> None:
        self._recordings_list.clear()
        for name in sorted(self._recordings, key=str.casefold):
            source = self._recordings[name]
            if source.folder is not None:
                desc = f"{name}  (Folder: {source.folder})"
            elif source.files is not None:
                desc = f"{name}  ({len(source.files)} explicit files)"
            else:
                desc = f"{name}  (Invalid configuration)"
            item = QListWidgetItem(desc)
            item.setData(Qt.ItemDataRole.UserRole, name)
            self._recordings_list.addItem(item)

    def _on_add_recording(self) -> None:
        dlg = _RecordingEditDialog(self._workspace, set(self._recordings.keys()), parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_entry is not None:
            name, source = dlg.result_entry
            self._recordings[name] = source
            self._rebuild_recordings_list()
            self._refresh_footer()

    def _on_add_subfolders(self) -> None:
        root_str = QFileDialog.getExistingDirectory(self, "Select Folder Containing Recording Subfolders")
        if not root_str:
            return
        root = Path(root_str)
        if _is_inside_outputs(root, self._workspace):
            self._status_label.setText("Cannot import subfolders from inside outputs/.")
            apply_style(self._status_label, Style.ERROR_TEXT)
            return
        existing_folded = {n.casefold() for n in self._recordings}
        added = 0
        try:
            for child in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
                if probe_path(child) != "dir":
                    continue
                if validate_session_name(child.name) is not None:
                    continue
                if child.name.casefold() in existing_folded:
                    continue
                self._recordings[child.name] = InputSource(folder=child)
                existing_folded.add(child.name.casefold())
                added += 1
        except OSError as exc:
            self._status_label.setText(f"Could not read folder: {exc}")
            apply_style(self._status_label, Style.ERROR_TEXT)
            return
        if added:
            self._rebuild_recordings_list()
            self._refresh_footer()

    def _selected_recording_name(self) -> str | None:
        item = self._recordings_list.currentItem()
        if item is None:
            return None
        return str(item.data(Qt.ItemDataRole.UserRole))

    def _on_edit_recording(self) -> None:
        name = self._selected_recording_name()
        if name is None:
            return
        dlg = _RecordingEditDialog(
            self._workspace,
            set(self._recordings.keys()),
            initial_name=name,
            initial_source=self._recordings[name],
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_entry is not None:
            new_name, source = dlg.result_entry
            if new_name != name:
                self._recordings.pop(name, None)
            self._recordings[new_name] = source
            self._rebuild_recordings_list()
            self._refresh_footer()

    def _on_remove_recording(self) -> None:
        name = self._selected_recording_name()
        if name is not None:
            self._recordings.pop(name, None)
            self._rebuild_recordings_list()
            self._refresh_footer()

    def _on_reset_all(self) -> None:
        self._intrinsic_editor.set_source(None)
        self._extrinsic_editor.set_source(None)
        self._recordings.clear()
        self._rebuild_recordings_list()
        self._refresh_footer()

    def build_input_paths(self) -> tuple[InputPaths | None, list[str], list[str]]:
        """Return (InputPaths, errors, warnings) from the current dialog state."""
        errors: list[str] = []
        warnings: list[str] = []

        intrinsic, i_errs = self._intrinsic_editor.build_source("Intrinsic")
        extrinsic, e_errs = self._extrinsic_editor.build_source("Extrinsic")
        errors.extend(i_errs)
        errors.extend(e_errs)

        # Check local recordings/<name> collisions
        local_rec_dir = self._coordinator.workspace_guide.recording_dir
        local_folded: dict[str, Path] = {}
        if probe_path(local_rec_dir) == "dir":
            try:
                for p in local_rec_dir.iterdir():
                    if probe_path(p) == "dir":
                        local_folded[p.name.casefold()] = p
            except OSError:
                pass

        for name, source in self._recordings.items():
            if not source.is_valid:
                errors.append(f"Recording '{name}' has an invalid configuration.")
            if name.casefold() in local_folded:
                warnings.append(
                    f"Recording '{name}' matches local folder recordings/{local_folded[name.casefold()].name}."
                )

        if errors:
            return None, errors, warnings

        new_inputs = InputPaths(intrinsic=intrinsic, extrinsic=extrinsic, recordings=dict(self._recordings))

        if self._has_existing_calibration and (
            new_inputs.intrinsic != self._original_inputs.intrinsic
            or new_inputs.extrinsic != self._original_inputs.extrinsic
        ):
            warnings.append(
                "Changing calibration video paths will reload the workspace. "
                "If cameras or resolutions changed, you may need to reset or re-run calibration."
            )

        return new_inputs, errors, warnings

    def _refresh_footer(self) -> None:
        new_inputs, errors, warnings = self.build_input_paths()
        tasks_running = self._coordinator.task_manager.active_task_count > 0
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
        if self._coordinator.task_manager.active_task_count > 0:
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
