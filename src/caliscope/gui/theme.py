"""Centralized Light and Dark theme system for Caliscope Qt widgets.

Separates pure immutable theme data (ThemeMode, Style, ThemeTokens,
DARK_TOKENS, LIGHT_TOKENS) from Qt palette/stylesheet application
(ThemeManager, bootstrap_theme, apply_style).

Usage:
    from caliscope.gui.theme import Style, apply_style, current_tokens

    apply_style(button, Style.PRIMARY_BUTTON)
    apply_style(label, Style.SECTION_HEADER)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

import rtoml
from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from caliscope import APP_SETTINGS_PATH

logger = logging.getLogger(__name__)

_THEME_MANAGER_OBJECT_NAME = "_caliscope_theme_manager"
_STYLE_PROPERTY = "caliscopeStyle"


class ThemeMode(StrEnum):
    """User-configurable theme preference."""

    SYSTEM = "system"
    LIGHT = "light"
    DARK = "dark"


class Style(StrEnum):
    """Named semantic styles matched by the application stylesheet."""

    PRIMARY_BUTTON = "primary_button"
    GHOST_BUTTON = "ghost_button"
    ROTATION_BUTTON = "rotation_button"
    PRIMARY_SLIDER = "primary_slider"
    SECTION_HEADER = "section_header"
    HELPER_TEXT = "helper_text"
    MUTED_TEXT = "muted_text"
    SECONDARY_TEXT = "secondary_text"
    ERROR_TEXT = "error_text"
    WARNING_TEXT = "warning_text"
    SUCCESS_TEXT = "success_text"
    LINK_TEXT = "link_text"
    MEDIA_SURFACE = "media_surface"
    PLACEHOLDER_BOX = "placeholder_box"
    CARD = "card"
    WARNING_BAND = "warning_band"
    QUALITY_TABLE = "quality_table"


@dataclass(frozen=True)
class ThemeTokens:
    """Immutable semantic color palette for a single theme mode."""

    name: Literal["light", "dark"]

    # Accent / interactive
    primary: str
    primary_hover: str
    primary_pressed: str
    on_primary: str
    accent_text: str
    primary_tint_hover: str
    primary_tint_pressed: str

    # Status (verified >= 4.5:1 on both window and surface)
    success: str
    warning: str
    warning_bg: str
    error: str
    info: str

    # Surfaces
    window: str
    surface: str
    surface_elevated: str
    surface_sunken: str
    media_surface: str
    media_text: str

    # Text hierarchy
    text_primary: str
    text_secondary: str
    text_muted: str
    text_disabled: str

    # Borders & selection
    border: str
    border_subtle: str
    selection_bg: str
    selection_text: str
    selection_inactive_bg: str

    # Custom-painted charts & heatmaps
    chart_bg: str
    chart_grid: str
    chart_axis: str
    chart_cursor: str
    heatmap_zero: str
    heatmap_killed: str

    # 3D viewport (Qt3D)
    viewport_bg: str
    viewport_grid: str
    viewport_grid_axis: str
    viewport_point: str
    viewport_wireframe: str
    viewport_camera_face: str
    viewport_camera_edge: str


DARK_TOKENS = ThemeTokens(
    name="dark",
    primary="#0078d4",
    primary_hover="#106ebe",
    primary_pressed="#005a9e",
    on_primary="#ffffff",
    accent_text="#4DA6FF",
    primary_tint_hover="rgba(0, 120, 212, 0.20)",
    primary_tint_pressed="rgba(0, 120, 212, 0.32)",
    success="#4CAF50",
    warning="#FFA000",
    warning_bg="rgba(255, 160, 0, 0.10)",
    error="#FF6B6B",
    info="#42A5F5",
    window="#1e1e1e",
    surface="#252525",
    surface_elevated="#2f2f2f",
    surface_sunken="#1a1a1a",
    media_surface="#1a1a1a",
    media_text="#b0b0b0",
    text_primary="#ffffff",
    text_secondary="#cccccc",
    text_muted="#9E9E9E",
    text_disabled="#666666",
    border="#4a4a4a",
    border_subtle="#333333",
    selection_bg="#0078d4",
    selection_text="#ffffff",
    selection_inactive_bg="#3a3d41",
    chart_bg="#1a1a1a",
    chart_grid="#333333",
    chart_axis="#cccccc",
    chart_cursor="#ffffff",
    heatmap_zero="#2b2b2b",
    heatmap_killed="#4a4a4a",
    viewport_bg="#191919",
    viewport_grid="#787878",
    viewport_grid_axis="#aaaaaa",
    viewport_point="#f0f0f0",
    viewport_wireframe="#8cd2ff",
    viewport_camera_face="#3cb43c",
    viewport_camera_edge="#78ff78",
)

LIGHT_TOKENS = ThemeTokens(
    name="light",
    primary="#0067B8",
    primary_hover="#005a9e",
    primary_pressed="#004578",
    on_primary="#ffffff",
    accent_text="#0067B8",
    primary_tint_hover="rgba(0, 103, 184, 0.12)",
    primary_tint_pressed="rgba(0, 103, 184, 0.22)",
    success="#2E7D32",
    warning="#945200",
    warning_bg="rgba(148, 82, 0, 0.08)",
    error="#C62828",
    info="#1565C0",
    window="#f3f3f3",
    surface="#ffffff",
    surface_elevated="#e8e8e8",
    surface_sunken="#e0e0e0",
    media_surface="#e4e6ea",
    media_text="#595959",
    text_primary="#1a1a1a",
    text_secondary="#424242",
    text_muted="#595959",
    text_disabled="#8c8c8c",
    border="#c4c4c4",
    border_subtle="#dedede",
    selection_bg="#0067B8",
    selection_text="#ffffff",
    selection_inactive_bg="#d0d7de",
    chart_bg="#ffffff",
    chart_grid="#dedede",
    chart_axis="#424242",
    chart_cursor="#1a1a1a",
    heatmap_zero="#e5e5e5",
    heatmap_killed="#bdbdbd",
    viewport_bg="#e8ecf0",
    viewport_grid="#b8c0c8",
    viewport_grid_axis="#88929e",
    viewport_point="#24292f",
    viewport_wireframe="#0067B8",
    viewport_camera_face="#b2dfb5",
    viewport_camera_edge="#2e7d32",
)


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance for a ``#RRGGBB`` hex string."""
    cleaned = hex_color.lstrip("#")
    r, g, b = (int(cleaned[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _linearize(channel: float) -> float:
        return channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4

    return 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two ``#RRGGBB`` colors."""
    l1 = relative_luminance(fg_hex)
    l2 = relative_luminance(bg_hex)
    lighter, darker = (l1, l2) if l1 >= l2 else (l2, l1)
    return (lighter + 0.05) / (darker + 0.05)


def pick_contrasting_text(bg_rgb: tuple[int, int, int]) -> str:
    """Return dark or white text hex depending on background RGB luminance."""
    bg_hex = f"#{bg_rgb[0]:02x}{bg_rgb[1]:02x}{bg_rgb[2]:02x}"
    dark_ratio = contrast_ratio("#1a1a1a", bg_hex)
    light_ratio = contrast_ratio("#ffffff", bg_hex)
    return "#1a1a1a" if dark_ratio >= light_ratio else "#ffffff"


def parse_theme_mode(raw: object) -> ThemeMode:
    """Parse a persisted theme preference, falling back to SYSTEM."""
    if isinstance(raw, ThemeMode):
        return raw
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        for mode in ThemeMode:
            if mode.value == normalized:
                return mode
    return ThemeMode.SYSTEM


def load_saved_theme_mode(settings_path: Path | None = None) -> ThemeMode:
    """Read the persisted theme preference from settings.toml safely."""
    path = settings_path if settings_path is not None else APP_SETTINGS_PATH
    if not path.exists():
        return ThemeMode.SYSTEM
    try:
        data = rtoml.load(path)
    except Exception as exc:
        logger.warning(f"Could not read theme preference from {path}: {exc}")
        return ThemeMode.SYSTEM
    return parse_theme_mode(data.get("theme"))


def tokens_for_color_scheme(scheme: Qt.ColorScheme) -> ThemeTokens:
    """Map a Qt ColorScheme enum to Light or Dark tokens (Unknown -> Dark)."""
    if scheme == Qt.ColorScheme.Light:
        return LIGHT_TOKENS
    return DARK_TOKENS


def build_palette(tokens: ThemeTokens) -> QPalette:
    """Build a complete Fusion QPalette with Active, Inactive, and Disabled groups."""
    palette = QPalette()

    window = QColor(tokens.window)
    surface = QColor(tokens.surface)
    elevated = QColor(tokens.surface_elevated)
    sunken = QColor(tokens.surface_sunken)
    text_primary = QColor(tokens.text_primary)
    text_muted = QColor(tokens.text_muted)
    text_disabled = QColor(tokens.text_disabled)
    accent = QColor(tokens.accent_text)
    selection_bg = QColor(tokens.selection_bg)
    selection_text = QColor(tokens.selection_text)
    selection_inactive_bg = QColor(tokens.selection_inactive_bg)
    border = QColor(tokens.border)

    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        palette.setColor(group, QPalette.ColorRole.Window, window)
        palette.setColor(group, QPalette.ColorRole.WindowText, text_primary)
        palette.setColor(group, QPalette.ColorRole.Base, surface)
        palette.setColor(group, QPalette.ColorRole.AlternateBase, elevated)
        palette.setColor(group, QPalette.ColorRole.ToolTipBase, elevated)
        palette.setColor(group, QPalette.ColorRole.ToolTipText, text_primary)
        palette.setColor(group, QPalette.ColorRole.Text, text_primary)
        palette.setColor(group, QPalette.ColorRole.Button, elevated)
        palette.setColor(group, QPalette.ColorRole.ButtonText, text_primary)
        palette.setColor(group, QPalette.ColorRole.BrightText, QColor(tokens.on_primary))
        palette.setColor(group, QPalette.ColorRole.Link, accent)
        palette.setColor(group, QPalette.ColorRole.LinkVisited, accent)
        palette.setColor(group, QPalette.ColorRole.PlaceholderText, text_muted)
        palette.setColor(group, QPalette.ColorRole.Mid, border)
        palette.setColor(group, QPalette.ColorRole.Dark, sunken)

    palette.setColor(QPalette.ColorGroup.Active, QPalette.ColorRole.Highlight, selection_bg)
    palette.setColor(QPalette.ColorGroup.Active, QPalette.ColorRole.HighlightedText, selection_text)
    palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Highlight, selection_inactive_bg)
    palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.HighlightedText, text_primary)

    # Disabled group
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Window, window)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, text_disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, sunken)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.AlternateBase, sunken)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, text_disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, sunken)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, text_disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Link, text_disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, sunken)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, text_disabled)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.PlaceholderText, text_disabled)

    return palette


def build_app_stylesheet(tokens: ThemeTokens) -> str:
    """Build the focused application stylesheet for semantic Style roles."""
    return f"""
        QPushButton[{_STYLE_PROPERTY}="{Style.PRIMARY_BUTTON}"] {{
            background-color: {tokens.primary};
            color: {tokens.on_primary};
            border: 1px solid transparent;
            border-radius: 4px;
            padding: 8px 20px;
            font-weight: bold;
            min-width: 100px;
        }}
        QPushButton[{_STYLE_PROPERTY}="{Style.PRIMARY_BUTTON}"]:hover {{
            background-color: {tokens.primary_hover};
        }}
        QPushButton[{_STYLE_PROPERTY}="{Style.PRIMARY_BUTTON}"]:pressed {{
            background-color: {tokens.primary_pressed};
        }}
        QPushButton[{_STYLE_PROPERTY}="{Style.PRIMARY_BUTTON}"]:focus {{
            border: 1px solid {tokens.text_primary};
        }}
        QPushButton[{_STYLE_PROPERTY}="{Style.PRIMARY_BUTTON}"]:disabled {{
            background-color: {tokens.surface_sunken};
            color: {tokens.text_disabled};
        }}

        QPushButton[{_STYLE_PROPERTY}="{Style.GHOST_BUTTON}"] {{
            background-color: transparent;
            color: {tokens.accent_text};
            border: 1px solid {tokens.accent_text};
            border-radius: 4px;
            padding: 4px 12px;
        }}
        QPushButton[{_STYLE_PROPERTY}="{Style.GHOST_BUTTON}"]:hover {{
            background-color: {tokens.primary_tint_hover};
        }}
        QPushButton[{_STYLE_PROPERTY}="{Style.GHOST_BUTTON}"]:pressed {{
            background-color: {tokens.primary_tint_pressed};
        }}
        QPushButton[{_STYLE_PROPERTY}="{Style.GHOST_BUTTON}"]:focus {{
            border: 2px solid {tokens.accent_text};
        }}
        QPushButton[{_STYLE_PROPERTY}="{Style.GHOST_BUTTON}"]:disabled {{
            color: {tokens.text_disabled};
            border-color: {tokens.border_subtle};
            background-color: transparent;
        }}

        QToolButton[{_STYLE_PROPERTY}="{Style.ROTATION_BUTTON}"] {{
            background-color: {tokens.surface_elevated};
            border: 1px solid {tokens.border};
            border-radius: 3px;
            padding: 3px;
        }}
        QToolButton[{_STYLE_PROPERTY}="{Style.ROTATION_BUTTON}"]:hover {{
            background-color: {tokens.primary_tint_hover};
            border-color: {tokens.accent_text};
        }}
        QToolButton[{_STYLE_PROPERTY}="{Style.ROTATION_BUTTON}"]:pressed {{
            background-color: {tokens.primary_tint_pressed};
        }}
        QToolButton[{_STYLE_PROPERTY}="{Style.ROTATION_BUTTON}"]:disabled {{
            background-color: {tokens.surface_sunken};
            border-color: {tokens.border_subtle};
        }}

        QSlider[{_STYLE_PROPERTY}="{Style.PRIMARY_SLIDER}"]::groove:horizontal {{
            height: 8px;
            background: {tokens.surface_elevated};
            border: 1px solid {tokens.border_subtle};
            border-radius: 4px;
        }}
        QSlider[{_STYLE_PROPERTY}="{Style.PRIMARY_SLIDER}"]::groove:horizontal:disabled {{
            background: {tokens.surface_sunken};
        }}
        QSlider[{_STYLE_PROPERTY}="{Style.PRIMARY_SLIDER}"]::handle:horizontal {{
            width: 20px;
            height: 20px;
            margin: -6px 0;
            background: {tokens.primary};
            border-radius: 10px;
        }}
        QSlider[{_STYLE_PROPERTY}="{Style.PRIMARY_SLIDER}"]::handle:horizontal:hover {{
            background: {tokens.primary_hover};
        }}
        QSlider[{_STYLE_PROPERTY}="{Style.PRIMARY_SLIDER}"]::handle:horizontal:pressed {{
            background: {tokens.primary_pressed};
        }}
        QSlider[{_STYLE_PROPERTY}="{Style.PRIMARY_SLIDER}"]::handle:horizontal:disabled {{
            background: {tokens.text_disabled};
        }}

        QLabel[{_STYLE_PROPERTY}="{Style.SECTION_HEADER}"] {{
            font-weight: bold;
            color: {tokens.text_muted};
            font-size: 11px;
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.HELPER_TEXT}"] {{
            color: {tokens.text_muted};
            font-style: italic;
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.MUTED_TEXT}"] {{
            color: {tokens.text_muted};
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.SECONDARY_TEXT}"] {{
            color: {tokens.text_secondary};
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.ERROR_TEXT}"] {{
            color: {tokens.error};
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.WARNING_TEXT}"] {{
            color: {tokens.warning};
            background: transparent;
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.SUCCESS_TEXT}"] {{
            color: {tokens.success};
            background: transparent;
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.LINK_TEXT}"] {{
            color: {tokens.accent_text};
            padding: 1px 2px;
            border: 1px solid transparent;
            border-radius: 2px;
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.LINK_TEXT}"]:hover {{
            text-decoration: underline;
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.LINK_TEXT}"]:focus {{
            border: 1px dotted {tokens.accent_text};
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.LINK_TEXT}"]:disabled {{
            color: {tokens.text_disabled};
            text-decoration: none;
        }}

        QLabel[{_STYLE_PROPERTY}="{Style.MEDIA_SURFACE}"] {{
            background-color: {tokens.media_surface};
            color: {tokens.media_text};
            border: 1px solid {tokens.border_subtle};
            border-radius: 4px;
        }}
        QLabel[{_STYLE_PROPERTY}="{Style.PLACEHOLDER_BOX}"] {{
            color: {tokens.text_muted};
            background-color: {tokens.surface};
            border: 1px dashed {tokens.border};
            border-radius: 4px;
            padding: 20px;
        }}

        QFrame[{_STYLE_PROPERTY}="{Style.CARD}"] {{
            background-color: {tokens.surface};
            border: 1px solid {tokens.border_subtle};
            border-radius: 4px;
        }}
        QFrame[{_STYLE_PROPERTY}="{Style.WARNING_BAND}"] {{
            background-color: {tokens.warning_bg};
            border-left: 3px solid {tokens.warning};
            border-radius: 2px;
        }}

        QTableWidget[{_STYLE_PROPERTY}="{Style.QUALITY_TABLE}"] {{
            background-color: {tokens.surface};
            color: {tokens.text_primary};
            gridline-color: {tokens.border_subtle};
            border: 1px solid {tokens.border_subtle};
        }}
        QTableWidget[{_STYLE_PROPERTY}="{Style.QUALITY_TABLE}"]::item {{
            color: {tokens.text_primary};
        }}
        QTableWidget[{_STYLE_PROPERTY}="{Style.QUALITY_TABLE}"] QHeaderView::section {{
            background-color: {tokens.surface_elevated};
            color: {tokens.text_primary};
            padding: 4px 6px;
            border: none;
            border-bottom: 1px solid {tokens.border_subtle};
            font-weight: bold;
            font-size: 11px;
        }}
    """


def apply_style(widget: QWidget, style: Style | None) -> None:
    """Assign a semantic Style to ``widget`` and repolish if already styled."""
    value = style.value if style is not None else None
    if widget.property(_STYLE_PROPERTY) == value:
        return
    widget.setProperty(_STYLE_PROPERTY, value)
    qt_style = widget.style()
    if qt_style is not None:
        qt_style.unpolish(widget)
        qt_style.polish(widget)
    widget.update()


class ThemeManager(QObject):
    """Application-scoped theme controller parented to QApplication."""

    theme_changed = Signal(object)  # emits ThemeTokens

    def __init__(self, app: QApplication, initial_mode: ThemeMode = ThemeMode.SYSTEM) -> None:
        super().__init__(app)
        self.setObjectName(_THEME_MANAGER_OBJECT_NAME)
        self._app = app
        self._mode: ThemeMode = initial_mode
        self._tokens: ThemeTokens = self._resolve_tokens(initial_mode)

        hints = app.styleHints()
        if hints is not None:
            hints.colorSchemeChanged.connect(self._on_system_color_scheme_changed)

    @property
    def mode(self) -> ThemeMode:
        return self._mode

    @property
    def tokens(self) -> ThemeTokens:
        return self._tokens

    def _resolve_tokens(self, mode: ThemeMode) -> ThemeTokens:
        if mode == ThemeMode.LIGHT:
            return LIGHT_TOKENS
        if mode == ThemeMode.DARK:
            return DARK_TOKENS
        hints = self._app.styleHints()
        scheme = hints.colorScheme() if hints is not None else Qt.ColorScheme.Unknown
        return tokens_for_color_scheme(scheme)

    def set_mode(self, mode: ThemeMode) -> None:
        """Set the configured theme mode and apply it live."""
        self._mode = mode
        tokens = self._resolve_tokens(mode)
        self._apply_tokens(tokens)

    @Slot(Qt.ColorScheme)
    def _on_system_color_scheme_changed(self, scheme: Qt.ColorScheme) -> None:
        if self._mode != ThemeMode.SYSTEM:
            return
        self._apply_tokens(tokens_for_color_scheme(scheme))

    def _apply_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._app.setPalette(build_palette(tokens))
        self._app.setStyleSheet(build_app_stylesheet(tokens))
        self.theme_changed.emit(tokens)
        for window in self._app.topLevelWidgets():
            window.update()


def bootstrap_theme(app: QApplication, mode: ThemeMode | None = None) -> ThemeManager:
    """Configure Fusion style and install or update the app-scoped ThemeManager."""
    app.setStyle("Fusion")
    resolved_mode = mode if mode is not None else load_saved_theme_mode()
    existing = app.findChild(ThemeManager, _THEME_MANAGER_OBJECT_NAME)
    if existing is not None:
        existing.set_mode(resolved_mode)
        return existing

    manager = ThemeManager(app, initial_mode=resolved_mode)
    manager.set_mode(resolved_mode)
    return manager


def get_theme_manager() -> ThemeManager | None:
    """Return the active ThemeManager for the current QApplication, if any."""
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return None
    return app.findChild(ThemeManager, _THEME_MANAGER_OBJECT_NAME)


def current_tokens() -> ThemeTokens:
    """Return the active ThemeTokens, falling back to DARK_TOKENS."""
    manager = get_theme_manager()
    if manager is not None:
        return manager.tokens
    return DARK_TOKENS
