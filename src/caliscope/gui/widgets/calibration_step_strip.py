"""Compact workflow strip showing extrinsic calibration progress.

Displays Extract -> Calibrate -> Set origin as a single-line status strip.
Purely a status display, not a wizard — only the Extract step is clickable,
and only while it hasn't run yet. The Extract link points at the Extract
tab, where extraction runs.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt, Signal, Slot
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from caliscope.core.workflow_status import StepStatus
from caliscope.gui.icons import load_tinted_svg_bytes
from caliscope.gui.presenters.extrinsic_calibration_presenter import CalibrationStepData
from caliscope.gui.tab_names import TabName
from caliscope.gui.theme import Style, ThemeTokens, apply_style, current_tokens, get_theme_manager
from caliscope.gui.widgets.link_label import LinkLabel


def _status_icon_spec(status: StepStatus, tokens: ThemeTokens) -> tuple[str, str]:
    match status:
        case StepStatus.COMPLETE:
            return ("status-complete.svg", tokens.success)
        case StepStatus.INCOMPLETE:
            return ("status-incomplete.svg", tokens.warning)
        case StepStatus.AVAILABLE:
            return ("status-available.svg", tokens.primary)
        case StepStatus.NOT_STARTED:
            return ("status-not-started.svg", tokens.text_muted)


class _StepCell(QWidget):
    """A single step: status icon, bold name, and muted (or link) detail text."""

    link_clicked = Signal()

    def __init__(self, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._status: StepStatus | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._icon = QSvgWidget()
        self._icon.setFixedSize(16, 16)
        layout.addWidget(self._icon, alignment=Qt.AlignmentFlag.AlignVCenter)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(0)

        self._name_label = QLabel(name)
        self._name_label.setStyleSheet("font-weight: bold; font-size: 11px;")
        text_layout.addWidget(self._name_label)

        self._detail_label = QLabel()
        apply_style(self._detail_label, Style.MUTED_TEXT)
        self._detail_label.setStyleSheet("font-size: 10px;")
        text_layout.addWidget(self._detail_label)

        self._detail_link = LinkLabel()
        self._detail_link.hide()
        self._detail_link.clicked.connect(self.link_clicked)
        text_layout.addWidget(self._detail_link)

        layout.addLayout(text_layout)

    def set_status(self, status: StepStatus, detail: str, *, as_link: bool = False) -> None:
        self._status = status
        self.refresh_theme(current_tokens())

        if as_link:
            self._detail_label.hide()
            self._detail_link.setText(detail)
            self._detail_link.show()
        else:
            self._detail_link.hide()
            self._detail_label.setText(detail)
            self._detail_label.show()

    def refresh_theme(self, tokens: ThemeTokens) -> None:
        if self._status is None:
            return
        filename, color = _status_icon_spec(self._status, tokens)
        self._icon.load(QByteArray(load_tinted_svg_bytes(filename, color)))


class CalibrationStepStrip(QWidget):
    """Compact horizontal strip: Extract -> Calibrate -> Set origin.

    Status display only. The Extract step becomes a clickable link to the
    Extract tab while extraction hasn't been run yet; the other two steps
    are never clickable.
    """

    navigation_requested = Signal(str)  # Tab name to navigate to

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._setup_ui()
        theme_manager = get_theme_manager()
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._on_theme_changed)

    def _setup_ui(self) -> None:
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(36)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)

        self._extract_cell = _StepCell("Extract")
        self._extract_cell.link_clicked.connect(lambda: self.navigation_requested.emit(TabName.EXTRACT))
        layout.addWidget(self._extract_cell, stretch=1)

        layout.addWidget(self._make_separator())

        self._calibrate_cell = _StepCell("Calibrate")
        layout.addWidget(self._calibrate_cell, stretch=1)

        layout.addWidget(self._make_separator())

        self._origin_cell = _StepCell("Set origin")
        layout.addWidget(self._origin_cell, stretch=1)

    def _make_separator(self) -> QLabel:
        separator = QLabel("▸")
        apply_style(separator, Style.MUTED_TEXT)
        return separator

    @Slot(object)
    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        self._extract_cell.refresh_theme(tokens)
        self._calibrate_cell.refresh_theme(tokens)
        self._origin_cell.refresh_theme(tokens)

    def set_data(self, data: CalibrationStepData) -> None:
        """Update all three step cells from presenter-computed status data."""
        extract_status, extract_detail = data.extract
        self._extract_cell.set_status(
            extract_status,
            extract_detail,
            as_link=extract_status == StepStatus.NOT_STARTED,
        )

        calibrate_status, calibrate_detail = data.calibrate
        self._calibrate_cell.set_status(calibrate_status, calibrate_detail)

        origin_status, origin_detail = data.origin
        self._origin_cell.set_status(origin_status, origin_detail)
