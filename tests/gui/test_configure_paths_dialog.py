"""Offscreen Qt tests for ConfigurePathsDialog, FolderLink, ProjectSetupView, and TaskManager guards."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QPushButton

from caliscope.cameras.camera_array import CameraArray, CameraData
from caliscope.core.workspace_paths import InputPaths, InputSource
from caliscope.gui.views.project_setup_view import ProjectSetupView
from caliscope.gui.widgets.configure_paths_dialog import ConfigurePathsDialog, _CameraFilenamesDialog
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


def test_configure_paths_dialog_persists_external_folder_and_camera_filenames(
    coordinator: WorkspaceCoordinator, tmp_path: Path, qtbot
):
    ext_dir = tmp_path / "external_ext"
    ext_dir.mkdir()
    (ext_dir / "front.mp4").touch()
    (ext_dir / "right_top.mp4").touch()

    dialog = ConfigurePathsDialog(coordinator)
    qtbot.addWidget(dialog)

    assert not dialog._apply_btn.isEnabled()  # no changes yet

    # Point Extrinsic at ext_dir with non-cam_N.mp4 videos -> banner appears
    dialog._refresh_all(select_kind="extrinsic", select_key="extrinsic")
    dialog._extrinsic_draft.folder = ext_dir
    dialog._refresh_all(select_kind="extrinsic", select_key="extrinsic")

    assert not dialog._unmatched_banner.isHidden()
    assert "front.mp4" in dialog._unmatched_banner_label.text()
    assert dialog._apply_btn.isEnabled()

    # Apply project-wide camera filenames -> banner hides and 2/2 files resolve
    dialog._camera_filenames = {0: "front.mp4", 1: "right_top.mp4"}
    dialog._refresh_all(select_kind="extrinsic", select_key="extrinsic")

    assert dialog._unmatched_banner.isHidden()
    assert dialog._files_table.rowCount() == 2

    dialog._on_apply()
    reloaded = ProjectSettingsRepository(coordinator.workspace / "project_settings.toml")
    saved = reloaded.get_input_paths(coordinator.workspace)
    assert saved.extrinsic is not None
    assert saved.extrinsic.folder == ext_dir
    assert dict(saved.camera_filenames) == {0: "front.mp4", 1: "right_top.mp4"}


def test_configure_paths_dialog_relink_and_revert(coordinator: WorkspaceCoordinator, tmp_path: Path, qtbot):
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()
    (ext_dir / "cam_0.mp4").touch()
    (ext_dir / "cam_1.mp4").touch()
    backup = tmp_path / "backup_cam1.mp4"
    backup.touch()

    dialog = ConfigurePathsDialog(coordinator)
    qtbot.addWidget(dialog)
    dialog._extrinsic_draft.folder = ext_dir
    dialog._extrinsic_draft.relinked_files[1] = backup
    dialog._refresh_all(select_kind="extrinsic", select_key="extrinsic")

    inputs, errors, _warnings = dialog.build_input_paths()
    assert not errors
    assert inputs is not None and inputs.extrinsic is not None
    assert inputs.extrinsic.files is not None
    assert inputs.extrinsic.files[0] == ext_dir / "cam_0.mp4"
    assert inputs.extrinsic.files[1] == backup

    # Reverting single camera restores clean folder serialization
    dialog._on_revert_relink_camera(1)
    inputs_after, errors_after, _ = dialog.build_input_paths()
    assert not errors_after
    assert inputs_after is not None and inputs_after.extrinsic is not None
    assert inputs_after.extrinsic.folder == ext_dir
    assert inputs_after.extrinsic.files is None


def test_configure_paths_dialog_local_recording_allows_custom_timestamps(tmp_path: Path, qapp, qtbot):
    ws = tmp_path / "ws"
    local_rec = ws / "recordings" / "recording_001"
    local_rec.mkdir(parents=True)
    (local_rec / "cam_0.mp4").touch()
    custom_ts = local_rec / "frame_timestamps.csv"
    custom_ts.write_text("cam_id,frame_time\n0,0.0\n")

    coord = WorkspaceCoordinator(ws)
    try:
        dialog = ConfigurePathsDialog(coord)
        qtbot.addWidget(dialog)
        dialog._refresh_all(select_kind="local_rec", select_key="recording_001")
        assert dialog._ts_browse_btn.isEnabled()

        dialog._local_rec_drafts["recording_001"].timestamps = custom_ts
        dialog._refresh_all(select_kind="local_rec", select_key="recording_001")
        assert dialog._apply_btn.isEnabled()

        dialog._on_apply()
        saved = ProjectSettingsRepository(ws / "project_settings.toml").get_input_paths(ws)
        assert "recording_001" in saved.recordings
        assert saved.recordings["recording_001"].timestamps == custom_ts
    finally:
        coord.cleanup()


def test_configure_paths_dialog_exclude_extra_camera_and_return_to_no_video_setup(tmp_path: Path, qapp, qtbot):
    ws = tmp_path / "ws"
    ext_int = tmp_path / "five_cam_intrinsic"
    ext_int.mkdir(parents=True)
    for c in range(5):
        (ext_int / f"cam_{c}.mp4").touch()

    # 4-camera extrinsic workspace with no local intrinsic videos
    (ws / "calibration" / "extrinsic").mkdir(parents=True)
    for c in range(4):
        (ws / "calibration" / "extrinsic" / f"cam_{c}.mp4").touch()

    coord = WorkspaceCoordinator(ws)
    try:
        dialog = ConfigurePathsDialog(coord)
        qtbot.addWidget(dialog)
        dialog._refresh_all(select_kind="intrinsic", select_key="intrinsic")
        dialog._intrinsic_draft.folder = ext_int
        dialog._refresh_all(select_kind="intrinsic", select_key="intrinsic")

        assert dialog._open_folder_btn.isEnabled()
        assert dialog._files_table.rowCount() == 5

        # Exclude the extra 5th camera (cam 4)
        dialog._on_exclude_camera(4)
        assert dialog._files_table.rowCount() == 4
        assert not dialog._restore_excluded_btn.isHidden()

        dialog._on_apply()
        saved = ProjectSettingsRepository(ws / "project_settings.toml").get_input_paths(ws)
        assert saved.intrinsic is not None
        assert saved.intrinsic.files is not None
        assert sorted(saved.intrinsic.files.keys()) == [0, 1, 2, 3]
    finally:
        coord.cleanup()

    # Reopen on a fresh coordinator: 5th camera stays excluded, and Use Default returns to no-video setup
    coord2 = WorkspaceCoordinator(ws)
    try:
        dialog2 = ConfigurePathsDialog(coord2)
        qtbot.addWidget(dialog2)
        dialog2._refresh_all(select_kind="intrinsic", select_key="intrinsic")
        assert dialog2._files_table.rowCount() == 4

        dialog2._on_use_default_for_selected()
        assert dialog2._apply_btn.isEnabled()
        dialog2._on_apply()
        saved2 = ProjectSettingsRepository(ws / "project_settings.toml").get_input_paths(ws)
        assert saved2.intrinsic is None
    finally:
        coord2.cleanup()


def test_configure_paths_dialog_rejects_outputs_path_and_duplicates(
    coordinator: WorkspaceCoordinator, tmp_path: Path, qtbot
):
    dialog = ConfigurePathsDialog(coordinator)
    qtbot.addWidget(dialog)

    # Path inside outputs/ is rejected
    dialog._intrinsic_draft.folder = coordinator.workspace / "outputs" / "intrinsic"
    dialog._refresh_all(select_kind="intrinsic", select_key="intrinsic")
    assert not dialog._apply_btn.isEnabled()
    assert "outputs/" in dialog._status_label.text()

    # Duplicate relinked files are rejected
    same_file = tmp_path / "vid.mp4"
    same_file.touch()
    dialog._intrinsic_draft.folder = tmp_path
    dialog._intrinsic_draft.relinked_files = {0: same_file, 1: same_file}
    dialog._refresh_all(select_kind="intrinsic", select_key="intrinsic")
    assert not dialog._apply_btn.isEnabled()
    assert "share the same file" in dialog._status_label.text()


def test_camera_filenames_dialog_preseed_and_validation(tmp_path: Path, qtbot):
    dlg = _CameraFilenamesDialog(
        tmp_path,
        {},
        ["front.mp4", "right_top.mp4"],
        preseed_from_suggestions=True,
    )
    qtbot.addWidget(dlg)

    assert dlg._custom_radio.isChecked()
    assert dlg._table.rowCount() == 2
    assert dlg._apply_btn.isEnabled()

    # Duplicate filename disables Apply Names
    combo1 = dlg._table.cellWidget(1, 1)
    assert combo1 is not None
    combo1.setCurrentText("front.mp4")  # type: ignore[attr-defined]
    assert not dlg._apply_btn.isEnabled()
    assert "both use" in dlg._error_label.text()

    # Path separator is rejected
    combo1.setCurrentText("sub/right_top.mp4")  # type: ignore[attr-defined]
    assert not dlg._apply_btn.isEnabled()
    assert "path separators" in dlg._error_label.text()

    # Restoring unique bare filename re-enables and accepts
    combo1.setCurrentText("right_top.mp4")  # type: ignore[attr-defined]
    assert dlg._apply_btn.isEnabled()
    dlg._on_apply()
    assert dlg.result_mapping == {0: "front.mp4", 1: "right_top.mp4"}


def test_configure_paths_dialog_ignores_non_blocking_streamer_and_blocks_on_real_tasks(
    coordinator: WorkspaceCoordinator, tmp_path: Path, qtbot
):
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()

    dialog = ConfigurePathsDialog(coordinator)
    qtbot.addWidget(dialog)
    dialog._extrinsic_draft.folder = ext_dir
    dialog._refresh_all(select_kind="extrinsic", select_key="extrinsic")
    assert dialog._apply_btn.isEnabled()

    # Non-blocking task (like the paused intrinsic streamer) must NOT disable Apply
    streamer_gate = threading.Event()
    coordinator.task_manager.submit(
        lambda _t, _h: streamer_gate.wait(timeout=5.0),
        name="Streamer cam_id 0",
        auto_start=True,
        blocking=False,
    )
    assert coordinator.task_manager.active_task_count >= 1
    assert coordinator.task_manager.blocking_task_count == 0
    assert dialog._apply_btn.isEnabled()

    # Real blocking task MUST disable Apply until it completes
    job_gate = threading.Event()
    handle = coordinator.task_manager.submit(
        lambda _t, _h: job_gate.wait(timeout=5.0), name="blocking-test", auto_start=True, blocking=True
    )
    qtbot.waitUntil(lambda: not dialog._apply_btn.isEnabled(), timeout=5000)

    job_gate.set()
    qtbot.waitUntil(lambda: dialog._apply_btn.isEnabled(), timeout=5000)
    streamer_gate.set()
    assert handle is not None


def test_configure_paths_dialog_keeps_open_on_save_error(
    coordinator: WorkspaceCoordinator, tmp_path: Path, qtbot, monkeypatch
):
    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()

    dialog = ConfigurePathsDialog(coordinator)
    qtbot.addWidget(dialog)
    dialog._extrinsic_draft.folder = ext_dir
    dialog._refresh_all(select_kind="extrinsic", select_key="extrinsic")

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
