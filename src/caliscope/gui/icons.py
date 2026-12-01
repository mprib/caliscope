"""Centralized SVG icon loading and theme-aware tinting."""

from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from caliscope.gui import ICONS_DIR


def load_tinted_svg_bytes(icon_name: str, color: str) -> bytes:
    """Load an SVG from ICONS_DIR and tint monochrome strokes/fills to ``color``."""
    svg_text = (ICONS_DIR / icon_name).read_text(encoding="utf-8")
    tinted = svg_text.replace("currentColor", color)
    if icon_name == "box3d-center.svg":
        tinted = tinted.replace("#000000", color)
    return tinted.encode("utf-8")


def _render_svg_pixmap(svg_bytes: bytes, size: int) -> QPixmap:
    """Render SVG bytes into a 2x HiDPI QPixmap."""
    scale = 2
    pixel_size = size * scale
    pixmap = QPixmap(pixel_size, pixel_size)
    pixmap.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(svg_bytes))
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(float(scale))
    return pixmap


def load_tinted_icon(
    icon_name: str,
    color: str,
    size: int = 24,
    disabled_color: str | None = None,
) -> QIcon:
    """Render a monochrome SVG icon tinted to ``color`` (and optional disabled color)."""
    icon = QIcon()
    normal_pixmap = _render_svg_pixmap(load_tinted_svg_bytes(icon_name, color), size)
    icon.addPixmap(normal_pixmap, QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(normal_pixmap, QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(normal_pixmap, QIcon.Mode.Active, QIcon.State.Off)
    icon.addPixmap(normal_pixmap, QIcon.Mode.Active, QIcon.State.On)

    if disabled_color is not None:
        disabled_pixmap = _render_svg_pixmap(load_tinted_svg_bytes(icon_name, disabled_color), size)
        icon.addPixmap(disabled_pixmap, QIcon.Mode.Disabled, QIcon.State.Off)
        icon.addPixmap(disabled_pixmap, QIcon.Mode.Disabled, QIcon.State.On)

    return icon
