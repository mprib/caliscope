"""Reusable hyperlink-styled QLabel with click signal."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QLabel, QWidget

from caliscope.gui.theme import Style, apply_style


class LinkLabel(QLabel):
    """A QLabel styled and behaving like a hyperlink."""

    clicked = Signal()

    def __init__(self, font_size_px: int = 10, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._font_size_px = font_size_px
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        apply_style(self, Style.LINK_TEXT)
        self.setStyleSheet(f"font-size: {self._font_size_px}px;")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self.isEnabled() and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)
