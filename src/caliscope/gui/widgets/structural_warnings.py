"""Widget for displaying structural warnings with severity-appropriate styling."""

from __future__ import annotations

from PySide6.QtCore import Slot
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from caliscope.core.coverage_analysis import StructuralWarning, WarningSeverity
from caliscope.gui.theme import ThemeTokens, current_tokens, get_theme_manager


class StructuralWarningsWidget(QWidget):
    """Display structural warnings with severity-appropriate styling.

    Shows a list of warnings from coverage analysis, color-coded by severity:
    - CRITICAL: Red, bold (calibration will fail)
    - WARNING: Orange (may cause issues)
    - INFO: Gray (informational)

    When no warnings exist, displays a green "No structural issues detected" message.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self._labels: list[QLabel] = []
        self._severities: list[WarningSeverity | None] = []
        theme_manager = get_theme_manager()
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._on_theme_changed)

    @staticmethod
    def _style_for(severity: WarningSeverity | None, tokens: ThemeTokens) -> str:
        if severity is None:
            return f"color: {tokens.success};"
        match severity:
            case WarningSeverity.CRITICAL:
                return f"color: {tokens.error}; font-weight: bold;"
            case WarningSeverity.WARNING:
                return f"color: {tokens.warning};"
            case WarningSeverity.INFO:
                return f"color: {tokens.text_muted};"

    @Slot(object)
    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        for label, severity in zip(self._labels, self._severities, strict=True):
            label.setStyleSheet(self._style_for(severity, tokens))

    def set_warnings(self, warnings: list[StructuralWarning]) -> None:
        """Update displayed warnings.

        Args:
            warnings: List of structural warnings to display.
                      Shows 'No issues' message if empty.
        """
        # Clear existing labels
        for label in self._labels:
            label.deleteLater()
        self._labels.clear()
        self._severities.clear()

        tokens = current_tokens()
        if not warnings:
            label = QLabel("\u2713 No structural issues detected")  # ✓ check mark
            label.setStyleSheet(self._style_for(None, tokens))
            self._layout.addWidget(label)
            self._labels.append(label)
            self._severities.append(None)
        else:
            for warning in warnings:
                label = QLabel(warning.message)
                label.setStyleSheet(self._style_for(warning.severity, tokens))
                label.setWordWrap(True)
                self._layout.addWidget(label)
                self._labels.append(label)
                self._severities.append(warning.severity)

    def clear(self) -> None:
        """Clear all warnings."""
        for label in self._labels:
            label.deleteLater()
        self._labels.clear()
        self._severities.clear()
