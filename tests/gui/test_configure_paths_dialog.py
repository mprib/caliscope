"""Offscreen Qt tests for ConfigurePathsDialog, FolderLink, ProjectSetupView, and MainWindow wiring."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QPushButton

from caliscope.cameras.camera_array import CameraArray, CameraData
from caliscope.core.workspace_paths import InputPaths, InputSource
from caliscope.gui.views.project_setup_view import ProjectSetupView
from caliscope.gui.widgets.configure_paths_dialog import ConfigurePathsDialog
from caliscope.gui.widgets.folder_link import FolderLink
from caliscope.gui.widgets.link_label import LinkLabel
from caliscope.repositories.project_settings_repository import ProjectSettingsRepository
from caliscope.workspace_coordinator import WorkspaceCoordinator


@pytest.fixture
def coordinator(tmp_path: Path, qapp):
    coord = WorkspaceCoordinator(tmp_path)
    yield coord
    coord.cleanup()


def test_folder_link_uses_custom_unavailable_tooltip(qtbot):
    link = FolderLink("Open folder", None, unavailable_tooltip="Videos span multiple folders")
    qtbot.addWidget(link)
    assert not link.isEnabled()
    assert link.toolTip() == "Videos span multiple folders"


def test_configure_paths_dialog_persists_external_folder_and_resets(
    coordinator: WorkspaceCoordinator, tmp_path: Path, qtbot
):
    ext_dir = tmp_path / "external_ext"
    ext_dir.mkdir()

    dialog = ConfigurePathsDialog(coordinator)
    qtbot.addWidget(dialog)

    assert not dialog._apply_btn.isEnabled()  # no changes yet

    # Switch Extrinsic tab to Folder mode and enter external directory
    dialog._extrinsic_editor._select_mode("folder")
    dialog._extrinsic_editor._folder_edit.setText(str(ext_dir))

    assert dialog._apply_btn.isEnabled()

    dialog._on_apply()
    reloaded = ProjectSettingsRepository(coordinator.workspace / "project_settings.toml")
    saved = reloaded.get_input_paths(coordinator.workspace)
    assert saved.extrinsic is not None
    assert saved.extrinsic.folder == ext_dir


def test_configure_paths_dialog_rejects_outputs_path_and_duplicates(
    coordinator: WorkspaceCoordinator, tmp_path: Path, qtbot
):
    dialog = ConfigurePathsDialog(coordinator)
    qtbot.addWidget(dialog)

    # Path inside outputs/ is rejected
    dialog._intrinsic_editor._select_mode("folder")
    dialog._intrinsic_editor._folder_edit.setText(str(coordinator.workspace / "outputs" / "intrinsic"))
    assert not dialog._apply_btn.isEnabled()
    assert "outputs/" in dialog._status_label.text()

    # Duplicate explicit files are rejected
    dialog._intrinsic_editor._select_mode("files")
    same_file = tmp_path / "vid.mp4"
    same_file.touch()
    dialog._intrinsic_editor._append_camera_row(0, str(same_file))
    dialog._intrinsic_editor._append_camera_row(1, str(same_file))
    assert not dialog._apply_btn.isEnabled()
    assert "share the same file" in dialog._status_label.text()


def test_configure_paths_dialog_tracks_active_tasks(coordinator: WorkspaceCoordinator, tmp_path: Path, qtbot):
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()

    dialog = ConfigurePathsDialog(coordinator)
    qtbot.addWidget(dialog)
    dialog._extrinsic_editor._select_mode("folder")
    dialog._extrinsic_editor._folder_edit.setText(str(ext_dir))
    assert dialog._apply_btn.isEnabled()

    gate = threading.Event()
    handle = coordinator.task_manager.submit(
        lambda _t, _h: gate.wait(timeout=5.0), name="blocking-test", auto_start=True
    )
    qtbot.waitUntil(lambda: not dialog._apply_btn.isEnabled(), timeout=5000)

    gate.set()
    qtbot.waitUntil(lambda: dialog._apply_btn.isEnabled(), timeout=5000)
    assert handle is not None


def test_configure_paths_dialog_keeps_open_on_save_error(
    coordinator: WorkspaceCoordinator, tmp_path: Path, qtbot, monkeypatch
):
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()

    dialog = ConfigurePathsDialog(coordinator)
    qtbot.addWidget(dialog)
    dialog._extrinsic_editor._select_mode("folder")
    dialog._extrinsic_editor._folder_edit.setText(str(ext_dir))

    monkeypatch.setattr(
        coordinator.settings_repository,
        "set_input_paths",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("disk full")),
    )

    dialog._on_apply()
    assert "disk full" in dialog._status_label.text()
    assert dialog.result() == 0  # not accepted


def test_project_setup_view_custom_paths_link_and_reset_button(tmp_path: Path, qapp, qtbot):
    # Default workspace: custom link hidden, reset button hidden
    default_ws = tmp_path / "default_ws"
    default_coord = WorkspaceCoordinator(default_ws)
    try:
        view = ProjectSetupView(default_coord)
        qtbot.addWidget(view)
        custom_link = view.findChild(LinkLabel, "customInputPathsLink")
        reset_btn = view.findChild(QPushButton, "resetCalibrationButton")
        assert custom_link is not None and reset_btn is not None
        assert custom_link.isHidden()
        assert reset_btn.isHidden()
    finally:
        default_coord.cleanup()

    # Overridden workspace with stale camera: both visible and emit signals
    custom_ws = tmp_path / "custom_ws"
    custom_ws.mkdir()
    ext_dir = tmp_path / "ext_videos"
    ext_dir.mkdir()
    (ext_dir / "cam_0.mp4").touch()
    ProjectSettingsRepository(custom_ws / "project_settings.toml").set_input_paths(
        InputPaths(extrinsic=InputSource(folder=ext_dir)),
        custom_ws,
    )
    custom_coord = WorkspaceCoordinator(custom_ws)
    try:
        custom_coord.camera_array = CameraArray(
            {
                0: CameraData(cam_id=0, size=(640, 480)),
                1: CameraData(cam_id=1, size=(640, 480)),  # stale camera not in ext_dir
            }
        )
        view = ProjectSetupView(custom_coord)
        qtbot.addWidget(view)
        custom_link = view.findChild(LinkLabel, "customInputPathsLink")
        reset_btn = view.findChild(QPushButton, "resetCalibrationButton")
        assert custom_link is not None and reset_btn is not None
        assert not custom_link.isHidden()
        assert not reset_btn.isHidden()

        clicks = []
        view.configure_paths_requested.connect(lambda: clicks.append("configure"))
        view.reset_calibration_requested.connect(lambda: clicks.append("reset"))
        custom_link.clicked.emit()
        reset_btn.click()
        assert clicks == ["configure", "reset"]
    finally:
        custom_coord.cleanup()
