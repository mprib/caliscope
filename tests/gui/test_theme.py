"""Tests for Caliscope's Light/Dark theme system, icons, and live switching."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import rtoml
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QLabel

from caliscope.gui.camera_list_widget import CameraListWidget
from caliscope.gui.icons import load_tinted_icon, load_tinted_svg_bytes
from caliscope.gui.theme import (
    DARK_TOKENS,
    LIGHT_TOKENS,
    Style,
    ThemeMode,
    ThemeTokens,
    apply_style,
    bootstrap_theme,
    contrast_ratio,
    current_tokens,
    load_saved_theme_mode,
    parse_theme_mode,
    pick_contrasting_text,
    tokens_for_color_scheme,
)
from caliscope.gui.widgets.aruco_marker_set_panel import ArucoMarkerSetPanel
from caliscope.gui.widgets.cameras_info_placeholder import CamerasInfoPlaceholder
from caliscope.gui.widgets.welcome_widget import WelcomeWidget


# ---------------------------------------------------------------------------
# Pure data & contrast invariants (no Qt required)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [DARK_TOKENS, LIGHT_TOKENS], ids=["dark", "light"])
def test_wcag_aa_contrast_ratios(tokens: ThemeTokens) -> None:
    """Every text and status token clears WCAG AA (>= 4.5:1) on window and surface."""
    assert contrast_ratio(tokens.on_primary, tokens.primary) >= 4.5

    for bg_name, bg in (("window", tokens.window), ("surface", tokens.surface)):
        for fg_name, fg in (
            ("text_primary", tokens.text_primary),
            ("text_secondary", tokens.text_secondary),
            ("text_muted", tokens.text_muted),
            ("accent_text", tokens.accent_text),
            ("success", tokens.success),
            ("warning", tokens.warning),
            ("error", tokens.error),
            ("info", tokens.info),
        ):
            ratio = contrast_ratio(fg, bg)
            assert ratio >= 4.5, f"{tokens.name}: {fg_name} ({fg}) on {bg_name} ({bg}) = {ratio:.2f}:1 (< 4.5)"

    assert contrast_ratio(tokens.media_text, tokens.media_surface) >= 4.5


def test_pick_contrasting_text() -> None:
    assert pick_contrasting_text((60, 200, 60)) == "#1a1a1a"
    assert pick_contrasting_text((60, 60, 200)) == "#ffffff"


def test_parse_theme_mode() -> None:
    assert parse_theme_mode("system") is ThemeMode.SYSTEM
    assert parse_theme_mode("LIGHT") is ThemeMode.LIGHT
    assert parse_theme_mode(" Dark ") is ThemeMode.DARK
    assert parse_theme_mode(ThemeMode.LIGHT) is ThemeMode.LIGHT
    assert parse_theme_mode("invalid") is ThemeMode.SYSTEM
    assert parse_theme_mode(None) is ThemeMode.SYSTEM
    assert parse_theme_mode(123) is ThemeMode.SYSTEM


def test_load_saved_theme_mode(tmp_path: Path) -> None:
    missing = tmp_path / "missing.toml"
    assert load_saved_theme_mode(missing) is ThemeMode.SYSTEM

    valid = tmp_path / "settings.toml"
    valid.write_text('theme = "light"\n', encoding="utf-8")
    assert load_saved_theme_mode(valid) is ThemeMode.LIGHT

    malformed = tmp_path / "broken.toml"
    malformed.write_text("theme = [unterminated", encoding="utf-8")
    assert load_saved_theme_mode(malformed) is ThemeMode.SYSTEM


def test_tokens_for_color_scheme() -> None:
    assert tokens_for_color_scheme(Qt.ColorScheme.Light) is LIGHT_TOKENS
    assert tokens_for_color_scheme(Qt.ColorScheme.Dark) is DARK_TOKENS
    assert tokens_for_color_scheme(Qt.ColorScheme.Unknown) is DARK_TOKENS


# ---------------------------------------------------------------------------
# Qt / PySide6 theme manager, icons, and live-switch tests
# ---------------------------------------------------------------------------


def test_bootstrap_and_live_switch(qtbot) -> None:
    app = cast(QApplication, QApplication.instance())
    manager = bootstrap_theme(app, mode=ThemeMode.DARK)

    assert current_tokens() is DARK_TOKENS
    assert app.palette().color(QPalette.ColorRole.Window).name().lower() == DARK_TOKENS.window.lower()

    received: list[ThemeTokens] = []
    manager.theme_changed.connect(received.append)
    try:
        manager.set_mode(ThemeMode.LIGHT)
        assert current_tokens() is LIGHT_TOKENS
        assert app.palette().color(QPalette.ColorRole.Window).name().lower() == LIGHT_TOKENS.window.lower()
        assert received[-1] is LIGHT_TOKENS

        manager.set_mode(ThemeMode.DARK)
        assert current_tokens() is DARK_TOKENS
        assert received[-1] is DARK_TOKENS
    finally:
        manager.theme_changed.disconnect(received.append)


def test_svg_tinting_and_icon_rendering(qtbot) -> None:
    svg_bytes = load_tinted_svg_bytes("play.svg", "#123456")
    assert b"#123456" in svg_bytes
    assert b"currentColor" not in svg_bytes

    box_bytes = load_tinted_svg_bytes("box3d-center.svg", "#abcdef")
    assert b"#abcdef" in box_bytes
    assert b"#000000" not in box_bytes

    icon = load_tinted_icon("play.svg", "#ffffff", size=18, disabled_color="#666666")
    assert not icon.isNull()
    assert not icon.pixmap(18, 18).isNull()


def test_apply_style_runtime_mutation(qtbot) -> None:
    app = cast(QApplication, QApplication.instance())
    bootstrap_theme(app, mode=ThemeMode.LIGHT)

    label = QLabel("Status")
    qtbot.addWidget(label)
    apply_style(label, Style.MUTED_TEXT)
    assert label.property("caliscopeStyle") == Style.MUTED_TEXT.value

    apply_style(label, Style.ERROR_TEXT)
    assert label.property("caliscopeStyle") == Style.ERROR_TEXT.value


def test_deleted_widget_disconnects_cleanly(qtbot) -> None:
    """Destroying a theme-subscribed widget must not crash on subsequent theme switches."""
    app = cast(QApplication, QApplication.instance())
    manager = bootstrap_theme(app, mode=ThemeMode.DARK)

    welcome = WelcomeWidget(recent_projects=[])
    welcome.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    welcome.show()
    welcome.close()
    qtbot.wait(50)
    app.processEvents()

    # Must not raise RuntimeError: Internal C++ object already deleted
    manager.set_mode(ThemeMode.LIGHT)
    manager.set_mode(ThemeMode.DARK)


def test_camera_list_theme_switch_preserves_selection(qtbot) -> None:
    import numpy as np

    from caliscope.cameras.camera_array import CameraArray, CameraData

    app = cast(QApplication, QApplication.instance())
    manager = bootstrap_theme(app, mode=ThemeMode.DARK)

    cam0 = CameraData(
        cam_id=0,
        size=(640, 480),
        matrix=np.eye(3, dtype=np.float64),
        distortions=np.zeros(5, dtype=np.float64),
        error=0.35,
    )
    cam1 = CameraData(cam_id=1, size=(640, 480))
    camera_array = CameraArray({0: cam0, 1: cam1})

    widget = CameraListWidget(camera_array)
    qtbot.addWidget(widget)
    widget.setCurrentRow(1)

    selected_events: list[int] = []
    widget.camera_selected.connect(selected_events.append)

    manager.set_mode(ThemeMode.LIGHT)
    assert widget.currentRow() == 1
    assert selected_events == []

    item0 = widget.item(0)
    item1 = widget.item(1)
    assert item0 is not None and item1 is not None
    assert item0.foreground().color() == QColor(LIGHT_TOKENS.success)
    assert item1.foreground().color() == QColor(LIGHT_TOKENS.error)

    manager.set_mode(ThemeMode.DARK)
    assert item0.foreground().color() == QColor(DARK_TOKENS.success)
    assert item1.foreground().color() == QColor(DARK_TOKENS.error)
    assert selected_events == []


def test_rich_text_link_widgets_refresh_on_theme_switch(qtbot, tmp_path: Path) -> None:
    import cv2
    from PySide6.QtCore import QObject, Signal

    from caliscope.cameras.camera_array import CameraArray
    from caliscope.core.aruco_marker import ArucoMarker, ArucoMarkerSet

    class _StubCoordinator(QObject):
        status_changed = Signal()

        def __init__(self) -> None:
            super().__init__()
            self.camera_array = CameraArray({})

    app = cast(QApplication, QApplication.instance())
    manager = bootstrap_theme(app, mode=ThemeMode.DARK)

    marker_set = ArucoMarkerSet(
        dictionary=cv2.aruco.DICT_4X4_50,
        markers={0: ArucoMarker(marker_id=0, size_m=0.1), 1: ArucoMarker(marker_id=1, size_m=0.1)},
    )
    aruco_panel = ArucoMarkerSetPanel(marker_set, tmp_path)
    stub_coordinator = _StubCoordinator()
    placeholder = CamerasInfoPlaceholder(cast(Any, stub_coordinator))
    qtbot.addWidget(aruco_panel)
    qtbot.addWidget(placeholder)

    assert DARK_TOKENS.accent_text in aruco_panel._help_label.text()
    assert DARK_TOKENS.accent_text in placeholder._label.text()

    manager.set_mode(ThemeMode.LIGHT)
    assert LIGHT_TOKENS.accent_text in aruco_panel._help_label.text()
    assert LIGHT_TOKENS.accent_text in placeholder._label.text()


def test_main_window_theme_menu_persists_setting(qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings_path = tmp_path / "settings.toml"
    settings_path.write_text(
        rtoml.dumps({"recent_projects": [], "last_project_parent": str(tmp_path), "theme": "dark"}),
        encoding="utf-8",
    )

    import caliscope.gui.main_widget as main_widget_mod

    monkeypatch.setattr(main_widget_mod, "APP_SETTINGS_PATH", settings_path)

    app = cast(QApplication, QApplication.instance())
    bootstrap_theme(app, mode=ThemeMode.DARK)

    window = main_widget_mod.MainWindow()
    qtbot.addWidget(window)
    assert window.theme_actions[ThemeMode.DARK].isChecked()

    window.theme_actions[ThemeMode.LIGHT].trigger()
    assert current_tokens() is LIGHT_TOKENS
    saved = rtoml.load(settings_path)
    assert saved["theme"] == "light"
