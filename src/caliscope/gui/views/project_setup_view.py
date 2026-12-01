"""Project setup and workflow status view.

This is the landing tab for Caliscope that:
1. Displays workspace path with folder access
2. Configures intrinsic and extrinsic calibration targets
3. Shows board previews with PNG export
4. Displays workflow status checklist with navigation

Unlike other tabs, this view wires directly to the Coordinator (no Presenter)
because it only observes status - it doesn't orchestrate workflows.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt, Signal, Slot
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)


from caliscope.core.charuco import Charuco, DictionaryCapacityError
from caliscope.core.workflow_status import StepStatus, WorkflowStatus
from caliscope.gui.icons import load_tinted_svg_bytes
from caliscope.gui.tab_names import TabName
from caliscope.gui.theme import Style, ThemeTokens, apply_style, current_tokens, get_theme_manager
from caliscope.gui.utils.aruco_preview import render_aruco_pixmap
from caliscope.gui.utils.chessboard_preview import render_chessboard_pixmap
from caliscope.gui.utils.charuco_preview import render_charuco_pixmap
from caliscope.gui.widgets.aruco_marker_set_panel import ArucoMarkerSetPanel
from caliscope.gui.widgets.chessboard_config_panel import ChessboardConfigPanel
from caliscope.gui.widgets.charuco_config_panel import CharucoConfigPanel
from caliscope.gui.widgets.folder_link import FolderLink
from caliscope.gui.widgets.link_label import LinkLabel
from caliscope.workspace_coordinator import WorkspaceCoordinator

logger = logging.getLogger(__name__)

# Stacked widget page indices for intrinsic target
_INTRINSIC_PAGE_CHARUCO = 0
_INTRINSIC_PAGE_CHESSBOARD = 1

# Stacked widget page indices for extrinsic target
_EXTRINSIC_PAGE_ARUCO = 0
_EXTRINSIC_PAGE_CHARUCO = 1


def _cam_labels(cam_ids: list[int]) -> str:
    """Comma-separated camera IDs, truncated after eight."""
    labels = ", ".join(str(cam_id) for cam_id in cam_ids[:8])
    if len(cam_ids) > 8:
        labels += "..."
    return labels


class WorkflowStepRow(QWidget):
    """A single row in the workflow status checklist.

    Shows: [SVG icon] Step Name         [status text] [Go to Tab]
    """

    navigation_requested = Signal(str)  # Tab name to navigate to

    def __init__(
        self,
        step_name: str,
        target_tab: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._step_name = step_name
        self._target_tab = target_tab
        self._current_status: StepStatus | None = None

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(8)

        # SVG status icon
        self._status_icon = QSvgWidget()
        self._status_icon.setFixedSize(20, 20)
        layout.addWidget(self._status_icon)

        # Step name label
        self._name_label = QLabel(self._step_name)
        self._name_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self._name_label)

        # Status detail text
        self._status_label = QLabel()
        apply_style(self._status_label, Style.MUTED_TEXT)
        layout.addWidget(self._status_label)

        layout.addStretch()

        # Navigation button
        self._nav_btn = QPushButton("Go to Tab")
        self._nav_btn.setFixedWidth(90)
        layout.addWidget(self._nav_btn)

    def _connect_signals(self) -> None:
        self._nav_btn.clicked.connect(lambda: self.navigation_requested.emit(self._target_tab))
        theme_manager = get_theme_manager()
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._on_theme_changed)

    def _apply_status_style(self, status: StepStatus, tokens: ThemeTokens) -> None:
        """Load the status SVG icon and tint both icon and label for ``tokens``."""
        if status == StepStatus.COMPLETE:
            icon_name, color = "status-complete.svg", tokens.success
        elif status == StepStatus.INCOMPLETE:
            icon_name, color = "status-incomplete.svg", tokens.warning
        elif status == StepStatus.AVAILABLE:
            icon_name, color = "status-available.svg", tokens.info
        else:  # NOT_STARTED
            icon_name, color = "status-not-started.svg", tokens.text_muted

        self._status_icon.load(QByteArray(load_tinted_svg_bytes(icon_name, color)))
        self._name_label.setStyleSheet(f"font-weight: bold; color: {color};")

    @Slot(object)
    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        """Re-tint status icon and label when theme changes."""
        if self._current_status is not None:
            self._apply_status_style(self._current_status, tokens)

    def set_status(self, status: StepStatus, detail_text: str) -> None:
        """Update the row's visual state.

        Args:
            status: The step's completion status
            detail_text: Descriptive text (e.g., "4/4 cameras calibrated")
        """
        self._current_status = status
        self._status_label.setText(detail_text)
        self._apply_status_style(status, current_tokens())


class ProjectSetupView(QWidget):
    """Project setup and status view (no Presenter needed).

    This view wires directly to the Coordinator because it only observes
    workflow status - it doesn't orchestrate any workflows. The status
    is recomputed on each refresh from ground truth in the Coordinator.

    Signal subscriptions:
    - status_changed: Workflow state may have changed (single refresh trigger)
    - intrinsic_target_changed: Intrinsic target config updated (refresh preview)
    - extrinsic_target_changed: Extrinsic target config updated (refresh preview)
    """

    tab_navigation_requested = Signal(str)  # Tab name to navigate to
    configure_paths_requested = Signal()  # Open File -> Configure Paths...
    reset_calibration_requested = Signal()  # Confirm and reset stale calibration

    def __init__(self, coordinator: WorkspaceCoordinator) -> None:
        super().__init__()
        self._coordinator = coordinator

        # Panel references (populated during setup)
        self._intrinsic_charuco_panel: CharucoConfigPanel | None = None
        self._intrinsic_chessboard_panel: ChessboardConfigPanel | None = None
        self._extrinsic_aruco_panel: ArucoMarkerSetPanel | None = None
        self._extrinsic_charuco_panel: CharucoConfigPanel | None = None

        self._setup_ui()
        self._connect_signals()
        self._refresh_status()

        logger.info("ProjectSetupView created")

    # -------------------------------------------------------------------------
    # UI Setup
    # -------------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the widget layout."""
        # Use a scroll area for the main content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        content = QWidget()
        main_layout = QVBoxLayout(content)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(12)

        # Row 1: Workspace path and folder button
        main_layout.addWidget(self._create_workspace_row())

        # Calibration target configuration (side by side)
        config_row = QHBoxLayout()
        config_row.addWidget(self._create_intrinsic_target_group())
        config_row.addWidget(self._create_extrinsic_target_group())
        main_layout.addLayout(config_row)

        # Visual separator
        main_layout.addWidget(self._create_separator())

        # Workflow status group
        main_layout.addWidget(self._create_workflow_group())

        main_layout.addStretch()

        scroll.setWidget(content)

        # Set scroll area as main layout
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(scroll)

    def _create_separator(self) -> QFrame:
        """Create a horizontal separator line."""
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def _create_workspace_row(self) -> QWidget:
        """Create the workspace path display and folder button."""
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)

        workspace_path = self._coordinator.workspace
        path_label = QLabel(f"<b>Project:</b> {workspace_path}")
        path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        path_label.setMinimumWidth(0)
        path_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        layout.addWidget(path_label)

        self._project_folder_link = FolderLink("Open project folder", workspace_path)
        layout.addWidget(
            self._project_folder_link, alignment=Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
        )

        self._custom_paths_link = LinkLabel(font_size_px=11)
        self._custom_paths_link.setObjectName("customInputPathsLink")
        self._custom_paths_link.setText("Custom input paths active")
        self._custom_paths_link.setToolTip("Open File -> Configure Paths... to review or edit external video paths.")
        self._custom_paths_link.clicked.connect(self.configure_paths_requested.emit)
        self._custom_paths_link.setVisible(self._coordinator.workspace_guide.inputs.has_overrides)
        layout.addWidget(self._custom_paths_link, alignment=Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        layout.addStretch()

        return row

    def _create_intrinsic_target_group(self) -> QGroupBox:
        """Create the intrinsic calibration target configuration group."""
        group = QGroupBox("Intrinsic Calibration Target")
        main_layout = QVBoxLayout(group)

        # Target type combo box
        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("Target Type:"))
        self._intrinsic_type_combo = QComboBox()
        self._intrinsic_type_combo.addItem("ChArUco Board (recommended)", "charuco")
        self._intrinsic_type_combo.addItem("Chessboard", "chessboard")
        type_row.addWidget(self._intrinsic_type_combo)
        type_row.addStretch()
        main_layout.addLayout(type_row)

        # Stacked widget for config + preview
        self._intrinsic_stack = QStackedWidget()

        # Page 0: Charuco
        charuco_page = QWidget()
        charuco_layout = QHBoxLayout(charuco_page)
        charuco = self._coordinator.targets_repository.load_intrinsic_charuco()
        self._intrinsic_charuco_panel = CharucoConfigPanel(charuco)
        charuco_layout.addWidget(self._intrinsic_charuco_panel)

        self._intrinsic_charuco_preview = QLabel()
        self._intrinsic_charuco_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._intrinsic_charuco_preview.setMinimumSize(200, 200)
        apply_style(self._intrinsic_charuco_preview, Style.MEDIA_SURFACE)
        charuco_layout.addWidget(self._intrinsic_charuco_preview)
        self._intrinsic_stack.addWidget(charuco_page)

        # Page 1: Chessboard
        chessboard_page = QWidget()
        chessboard_layout = QHBoxLayout(chessboard_page)
        chessboard = self._coordinator.targets_repository.load_chessboard()
        self._intrinsic_chessboard_panel = ChessboardConfigPanel(chessboard)
        chessboard_layout.addWidget(self._intrinsic_chessboard_panel)

        self._intrinsic_chessboard_preview = QLabel()
        self._intrinsic_chessboard_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._intrinsic_chessboard_preview.setMinimumSize(200, 200)
        apply_style(self._intrinsic_chessboard_preview, Style.MEDIA_SURFACE)
        chessboard_layout.addWidget(self._intrinsic_chessboard_preview)
        self._intrinsic_stack.addWidget(chessboard_page)

        main_layout.addWidget(self._intrinsic_stack)

        # Save button
        self._intrinsic_save_btn = QPushButton()
        main_layout.addWidget(self._intrinsic_save_btn)

        # Set initial state from routing
        routing = self._coordinator.targets_repository.get_routing()
        if routing.intrinsic_target_type == "charuco":
            self._intrinsic_type_combo.setCurrentIndex(0)
            self._intrinsic_stack.setCurrentIndex(_INTRINSIC_PAGE_CHARUCO)
            self._intrinsic_save_btn.setText("Save Board + Mirror")
            self._update_intrinsic_charuco_preview()
        else:
            self._intrinsic_type_combo.setCurrentIndex(1)
            self._intrinsic_stack.setCurrentIndex(_INTRINSIC_PAGE_CHESSBOARD)
            self._intrinsic_save_btn.setText("Save PNG")
            self._update_intrinsic_chessboard_preview()

        return group

    def _create_extrinsic_target_group(self) -> QGroupBox:
        """Create the extrinsic calibration target configuration group."""
        group = QGroupBox("Extrinsic Calibration Target")
        main_layout = QVBoxLayout(group)

        # Target type combo box
        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("Target Type:"))
        self._extrinsic_type_combo = QComboBox()
        self._extrinsic_type_combo.addItem("ChArUco Board", "charuco")
        self._extrinsic_type_combo.addItem("ArUco Marker", "aruco")
        type_row.addWidget(self._extrinsic_type_combo)
        type_row.addStretch()
        main_layout.addLayout(type_row)

        # Same-as-intrinsic checkbox (only visible when both are charuco)
        self._same_as_intrinsic_check = QCheckBox("Same as intrinsic target")
        main_layout.addWidget(self._same_as_intrinsic_check)

        # Stacked widget for config + preview
        self._extrinsic_stack = QStackedWidget()

        # Page 0: ArUco
        aruco_page = QWidget()
        aruco_layout = QHBoxLayout(aruco_page)
        marker_set = self._coordinator.targets_repository.load_aruco_marker_set()
        targets_dir = self._coordinator.targets_repository.targets_dir
        self._extrinsic_aruco_panel = ArucoMarkerSetPanel(marker_set, targets_dir)
        aruco_layout.addWidget(self._extrinsic_aruco_panel)

        self._extrinsic_aruco_preview = QLabel()
        self._extrinsic_aruco_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._extrinsic_aruco_preview.setMinimumSize(120, 120)
        aruco_layout.addWidget(self._extrinsic_aruco_preview, stretch=1)
        self._extrinsic_stack.addWidget(aruco_page)

        # Page 1: Charuco (can be disabled or enabled based on same-as-intrinsic)
        charuco_page = QWidget()
        charuco_layout = QHBoxLayout(charuco_page)
        extrinsic_charuco = self._coordinator.targets_repository.load_extrinsic_charuco()
        self._extrinsic_charuco_panel = CharucoConfigPanel(extrinsic_charuco)
        charuco_layout.addWidget(self._extrinsic_charuco_panel)

        self._extrinsic_charuco_preview = QLabel()
        self._extrinsic_charuco_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._extrinsic_charuco_preview.setMinimumSize(200, 200)
        apply_style(self._extrinsic_charuco_preview, Style.MEDIA_SURFACE)
        charuco_layout.addWidget(self._extrinsic_charuco_preview)
        self._extrinsic_stack.addWidget(charuco_page)

        main_layout.addWidget(self._extrinsic_stack)

        # Save button
        self._extrinsic_save_btn = QPushButton()
        main_layout.addWidget(self._extrinsic_save_btn)

        # Set initial state from routing
        routing = self._coordinator.targets_repository.get_routing()
        if routing.extrinsic_target_type == "charuco":
            self._extrinsic_type_combo.setCurrentIndex(0)
            self._same_as_intrinsic_check.setChecked(routing.extrinsic_charuco_same_as_intrinsic)
            # Visibility of checkbox
            intrinsic_is_charuco = routing.intrinsic_target_type == "charuco"
            self._same_as_intrinsic_check.setVisible(intrinsic_is_charuco)
            self._update_extrinsic_stack()
        else:
            self._extrinsic_type_combo.setCurrentIndex(1)
            self._same_as_intrinsic_check.setVisible(False)
            self._update_extrinsic_stack()

        return group

    def _create_workflow_group(self) -> QGroupBox:
        """Create the workflow status checklist group."""
        group = QGroupBox("Workflow Status")
        layout = QVBoxLayout(group)
        layout.setSpacing(4)

        # Camera count display (read-only, derived from filesystem)
        self._camera_count_label = QLabel()
        apply_style(self._camera_count_label, Style.HELPER_TEXT)
        layout.addWidget(self._camera_count_label)

        self._file_feedback_label = QLabel()
        self._file_feedback_label.setObjectName("fileFeedbackLabel")
        self._file_feedback_label.setTextFormat(Qt.TextFormat.PlainText)
        self._file_feedback_label.setWordWrap(True)
        apply_style(self._file_feedback_label, Style.MUTED_TEXT)
        layout.addWidget(self._file_feedback_label)

        self._reset_calibration_btn = QPushButton("Reset Calibration...")
        self._reset_calibration_btn.setObjectName("resetCalibrationButton")
        self._reset_calibration_btn.setToolTip(
            "Clear camera_array.toml and outputs/extrinsic/ so cameras are re-detected from current videos."
        )
        self._reset_calibration_btn.clicked.connect(self.reset_calibration_requested.emit)
        self._reset_calibration_btn.hide()
        layout.addWidget(self._reset_calibration_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        # Create workflow step rows
        self._intrinsic_row = WorkflowStepRow("Intrinsic Calibration", TabName.INTRINSICS)
        self._intrinsic_row.navigation_requested.connect(self.tab_navigation_requested)
        layout.addWidget(self._intrinsic_row)

        self._extraction_row = WorkflowStepRow("2D Landmark Extraction", TabName.EXTRACT)
        self._extraction_row.navigation_requested.connect(self.tab_navigation_requested)
        layout.addWidget(self._extraction_row)

        self._extrinsic_row = WorkflowStepRow("Extrinsic Calibration", TabName.EXTRINSICS)
        self._extrinsic_row.navigation_requested.connect(self.tab_navigation_requested)
        layout.addWidget(self._extrinsic_row)

        self._reconstruction_row = WorkflowStepRow("Reconstruction", TabName.RECONSTRUCT)
        self._reconstruction_row.navigation_requested.connect(self.tab_navigation_requested)
        layout.addWidget(self._reconstruction_row)

        # Color key legend
        layout.addSpacing(12)
        self._legend_label = QLabel()
        apply_style(self._legend_label, Style.MUTED_TEXT)
        self._legend_label.setStyleSheet("font-size: 11px;")
        self._update_legend(current_tokens())
        layout.addWidget(self._legend_label)

        return group

    def _update_legend(self, tokens: ThemeTokens) -> None:
        """Render the workflow status legend with active theme status colors."""
        self._legend_label.setText(
            f'<span style="color: {tokens.success};">●</span> Complete · '
            f'<span style="color: {tokens.warning};">●</span> In Progress · '
            f'<span style="color: {tokens.info};">●</span> Available · '
            f'<span style="color: {tokens.text_muted};">●</span> Not Started'
        )

    @Slot(object)
    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        """Refresh legend colors on live theme switch."""
        self._update_legend(tokens)

    # -------------------------------------------------------------------------
    # Signal Connections
    # -------------------------------------------------------------------------

    def _connect_signals(self) -> None:
        """Wire up signal connections."""
        # Status refresh
        self._coordinator.status_changed.connect(self._refresh_status)

        # Target config panels -> coordinator
        if self._intrinsic_charuco_panel is not None:
            self._intrinsic_charuco_panel.config_changed.connect(self._on_intrinsic_charuco_changed)
        if self._intrinsic_chessboard_panel is not None:
            self._intrinsic_chessboard_panel.config_changed.connect(self._on_intrinsic_chessboard_changed)
        if self._extrinsic_aruco_panel is not None:
            self._extrinsic_aruco_panel.config_changed.connect(self._on_extrinsic_aruco_changed)
        if self._extrinsic_charuco_panel is not None:
            self._extrinsic_charuco_panel.config_changed.connect(self._on_extrinsic_charuco_changed)

        # Combo boxes
        self._intrinsic_type_combo.currentIndexChanged.connect(self._on_intrinsic_type_changed)
        self._extrinsic_type_combo.currentIndexChanged.connect(self._on_extrinsic_type_changed)
        self._same_as_intrinsic_check.toggled.connect(self._on_same_as_intrinsic_changed)

        # Coordinator -> view (for preview refresh when config changes externally)
        self._coordinator.intrinsic_target_changed.connect(self._on_intrinsic_target_changed)
        self._coordinator.extrinsic_target_changed.connect(self._on_extrinsic_target_changed)

        # UI buttons
        self._intrinsic_save_btn.clicked.connect(self._save_intrinsic_target)
        self._extrinsic_save_btn.clicked.connect(self._save_extrinsic_target)

        theme_manager = get_theme_manager()
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._on_theme_changed)

    # -------------------------------------------------------------------------
    # Event Handlers - Intrinsic Target
    # -------------------------------------------------------------------------

    def _on_intrinsic_type_changed(self, index: int) -> None:
        """Handle intrinsic target type combo box change."""
        target_type = self._intrinsic_type_combo.currentData()
        if target_type == "charuco":
            self._intrinsic_stack.setCurrentIndex(_INTRINSIC_PAGE_CHARUCO)
        else:
            self._intrinsic_stack.setCurrentIndex(_INTRINSIC_PAGE_CHESSBOARD)
        self._coordinator.update_intrinsic_target_type(target_type)

        # Update save button text
        if target_type == "charuco":
            self._intrinsic_save_btn.setText("Save Board + Mirror")
        else:
            self._intrinsic_save_btn.setText("Save PNG")

        # If switching away from charuco while extrinsic same-as-intrinsic is checked,
        # uncheck it and switch extrinsic to editable mode
        routing = self._coordinator.targets_repository.get_routing()
        if (
            target_type != "charuco"
            and routing.extrinsic_target_type == "charuco"
            and routing.extrinsic_charuco_same_as_intrinsic
        ):
            self._same_as_intrinsic_check.setChecked(False)

        # Update checkbox visibility
        self._same_as_intrinsic_check.setVisible(
            target_type == "charuco" and routing.extrinsic_target_type == "charuco"
        )

    def _on_intrinsic_charuco_changed(self) -> None:
        """Handle intrinsic charuco config panel change."""
        if self._intrinsic_charuco_panel is None:
            return
        charuco = self._intrinsic_charuco_panel.get_charuco()
        try:
            self._coordinator.update_intrinsic_charuco(charuco)
        except DictionaryCapacityError as e:
            self._revert_charuco_overflow(
                e,
                self._intrinsic_charuco_panel,
                self._coordinator.targets_repository.load_intrinsic_charuco,
                self._intrinsic_charuco_preview,
            )

    def _on_intrinsic_chessboard_changed(self) -> None:
        """Handle intrinsic chessboard config panel change."""
        if self._intrinsic_chessboard_panel is None:
            return
        chessboard = self._intrinsic_chessboard_panel.get_chessboard()
        self._coordinator.update_intrinsic_chessboard(chessboard)

    def _on_intrinsic_target_changed(self) -> None:
        """Refresh intrinsic preview and sync extrinsic panel if needed."""
        target_type = self._coordinator.targets_repository.intrinsic_target_type
        if target_type == "charuco":
            self._update_intrinsic_charuco_preview()
        else:
            self._update_intrinsic_chessboard_preview()

        # If extrinsic is same-as-intrinsic, update extrinsic charuco panel + preview
        routing = self._coordinator.targets_repository.get_routing()
        if routing.extrinsic_target_type == "charuco" and routing.extrinsic_charuco_same_as_intrinsic:
            charuco = self._coordinator.targets_repository.load_intrinsic_charuco()
            if self._extrinsic_charuco_panel is not None:
                self._extrinsic_charuco_panel.set_values(charuco)
            self._update_extrinsic_charuco_preview()

    def _save_intrinsic_target(self) -> None:
        """Save intrinsic target board image(s) to file."""
        target_type = self._coordinator.targets_repository.intrinsic_target_type
        if target_type == "charuco":
            self._save_charuco_images(self._intrinsic_charuco_panel)
        else:
            self._save_chessboard_png(self._intrinsic_chessboard_panel)

    # -------------------------------------------------------------------------
    # Event Handlers - Extrinsic Target
    # -------------------------------------------------------------------------

    def _on_extrinsic_type_changed(self, index: int) -> None:
        """Handle extrinsic target type combo box change."""
        target_type = self._extrinsic_type_combo.currentData()
        self._coordinator.update_extrinsic_target_type(target_type)

        # Show/hide same_as_intrinsic checkbox
        routing = self._coordinator.targets_repository.get_routing()
        intrinsic_is_charuco = routing.intrinsic_target_type == "charuco"
        self._same_as_intrinsic_check.setVisible(target_type == "charuco" and intrinsic_is_charuco)

        self._update_extrinsic_stack()

    def _on_same_as_intrinsic_changed(self, checked: bool) -> None:
        """Handle same-as-intrinsic checkbox change."""
        self._coordinator.set_extrinsic_charuco_same_as_intrinsic(checked)
        self._update_extrinsic_stack()

    def _update_extrinsic_stack(self) -> None:
        """Set the correct stacked widget page based on current state."""
        target_type = self._extrinsic_type_combo.currentData()
        if target_type == "aruco":
            self._extrinsic_stack.setCurrentIndex(_EXTRINSIC_PAGE_ARUCO)
            self._extrinsic_save_btn.setVisible(False)
            self._update_extrinsic_aruco_preview()
        else:  # "charuco"
            same_as_intrinsic = self._same_as_intrinsic_check.isChecked()
            self._extrinsic_stack.setCurrentIndex(_EXTRINSIC_PAGE_CHARUCO)
            self._extrinsic_save_btn.setVisible(True)
            self._extrinsic_save_btn.setText("Save Board + Mirror")

            if same_as_intrinsic:
                # Disable save button and sync panel from intrinsic
                self._extrinsic_save_btn.setEnabled(False)
                self._extrinsic_save_btn.setToolTip(
                    "Board images are the same as the intrinsic target — use the intrinsic Save button."
                )
                charuco = self._coordinator.targets_repository.load_intrinsic_charuco()
                if self._extrinsic_charuco_panel is not None:
                    self._extrinsic_charuco_panel.setEnabled(False)
                    self._extrinsic_charuco_panel.set_values(charuco)
            else:
                # Enable save button and editable panel
                self._extrinsic_save_btn.setEnabled(True)
                self._extrinsic_save_btn.setToolTip("")
                if self._extrinsic_charuco_panel is not None:
                    self._extrinsic_charuco_panel.setEnabled(True)

            self._update_extrinsic_charuco_preview()

    def _on_extrinsic_aruco_changed(self) -> None:
        """Handle extrinsic ArUco marker set reload."""
        if self._extrinsic_aruco_panel is None:
            return
        self._coordinator.update_extrinsic_aruco_marker_set(self._extrinsic_aruco_panel.marker_set)
        self._update_extrinsic_aruco_preview()

    def _on_extrinsic_charuco_changed(self) -> None:
        """Handle extrinsic charuco config panel change."""
        if self._extrinsic_charuco_panel is None:
            return
        charuco = self._extrinsic_charuco_panel.get_charuco()
        try:
            self._coordinator.update_extrinsic_charuco(charuco)
        except DictionaryCapacityError as e:
            self._revert_charuco_overflow(
                e,
                self._extrinsic_charuco_panel,
                self._coordinator.targets_repository.load_extrinsic_charuco,
                self._extrinsic_charuco_preview,
            )

    def _on_extrinsic_target_changed(self) -> None:
        """Refresh extrinsic preview."""
        target_type = self._coordinator.targets_repository.extrinsic_target_type
        if target_type == "aruco":
            self._update_extrinsic_aruco_preview()
        else:
            self._update_extrinsic_charuco_preview()

    def _save_extrinsic_target(self) -> None:
        """Save extrinsic target board image(s) to file."""
        target_type = self._coordinator.targets_repository.extrinsic_target_type
        if target_type == "aruco":
            if self._extrinsic_aruco_panel is not None:
                self._extrinsic_aruco_panel._save_all_pngs()
        else:
            self._save_charuco_images(self._extrinsic_charuco_panel)

    # -------------------------------------------------------------------------
    # Preview Updates
    # -------------------------------------------------------------------------

    def _render_charuco_or_warn(self, load_charuco: Callable[[], Charuco], preview_label: QLabel) -> None:
        """Load a charuco and render it into preview_label, or show a one-line warning.

        A board that needs more markers than its dictionary family can hold can't
        be rendered at any resolution (DictionaryCapacityError). Rather than let
        that crash the preview refresh or project open, surface it as a short
        message in the preview box itself. Routes both the edit-driven refresh and
        the project-open path through one catch site.
        """
        try:
            charuco = load_charuco()
            pixmap = render_charuco_pixmap(charuco, 200)
            preview_label.setPixmap(pixmap)
        except DictionaryCapacityError as e:
            logger.warning(f"Cannot render charuco preview: {e}")
            preview_label.setText(f"Cannot render board:\n{e}")

    def _revert_charuco_overflow(
        self,
        error: DictionaryCapacityError,
        panel: CharucoConfigPanel,
        load_charuco: Callable[[], Charuco],
        preview_label: QLabel,
    ) -> None:
        """Bounce a charuco panel back to the last valid board after an overflow.

        A board needing more markers than its dictionary family can hold raises
        DictionaryCapacityError on save, so nothing was persisted. Warn the user,
        snap the panel's controls back to the last valid board (set_values blocks
        signals, so this won't re-fire the change handler), and re-render that
        board so the thumbnail keeps showing a real board rather than the rejected
        one.
        """
        logger.warning(f"Rejected charuco edit: {error}")
        QMessageBox.warning(
            self,
            "Board too dense for its dictionary",
            f"{error}\n\nReverting to the last valid board. Reduce the rows or columns.",
        )
        last_valid = load_charuco()
        panel.set_values(last_valid)
        preview_label.setPixmap(render_charuco_pixmap(last_valid, 200))

    def _update_intrinsic_charuco_preview(self) -> None:
        """Update intrinsic charuco preview."""
        self._render_charuco_or_warn(
            self._coordinator.targets_repository.load_intrinsic_charuco,
            self._intrinsic_charuco_preview,
        )

    def _update_intrinsic_chessboard_preview(self) -> None:
        """Update intrinsic chessboard preview."""
        chessboard = self._coordinator.targets_repository.load_chessboard()
        pixmap = render_chessboard_pixmap(chessboard, 200)
        self._intrinsic_chessboard_preview.setPixmap(pixmap)

    def _update_extrinsic_charuco_preview(self) -> None:
        """Update extrinsic charuco preview."""
        self._render_charuco_or_warn(
            self._coordinator.targets_repository.load_extrinsic_charuco,
            self._extrinsic_charuco_preview,
        )

    def _update_extrinsic_aruco_preview(self) -> None:
        """Update extrinsic ArUco preview."""
        marker_set = self._coordinator.targets_repository.load_aruco_marker_set()
        marker_ids = sorted(marker_set.markers.keys())
        marker_id = marker_ids[0] if marker_ids else 0
        pixmap = render_aruco_pixmap(marker_set, marker_id, 120)
        self._extrinsic_aruco_preview.setPixmap(pixmap)

    # -------------------------------------------------------------------------
    # File Save Handlers
    # -------------------------------------------------------------------------

    def _save_charuco_images(self, panel: CharucoConfigPanel | None) -> None:
        """Save charuco board as front PNG + mirror PNG."""
        if panel is None:
            return
        charuco = panel.get_charuco()
        default_dir = self._coordinator.workspace

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save ChArUco Board", str(default_dir / "charuco_board.png"), "PNG Files (*.png)"
        )
        if file_path:
            charuco.save_image(file_path)
            # Save mirror alongside with _mirror suffix
            p = Path(file_path)
            mirror_path = p.parent / f"{p.stem}_mirror{p.suffix}"
            charuco.save_mirror_image(str(mirror_path))
            logger.info(f"Saved charuco board to {file_path} and mirror to {mirror_path}")

    def _save_chessboard_png(self, panel: ChessboardConfigPanel | None) -> None:
        """Save chessboard as a high-resolution PNG file."""
        if panel is None:
            return
        chessboard = panel.get_chessboard()
        default_path = Path(self._coordinator.workspace) / "chessboard.png"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Chessboard",
            str(default_path),
            "PNG Files (*.png)",
        )
        if file_path:
            pixmap = render_chessboard_pixmap(chessboard, 2000)
            pixmap.save(file_path, "PNG")
            logger.info(f"Saved chessboard to {file_path}")

    # -------------------------------------------------------------------------
    # Status Refresh
    # -------------------------------------------------------------------------

    def _refresh_status(self) -> None:
        """Query Coordinator and update status display."""
        status = self._coordinator.get_workflow_status()

        # Update camera count display
        if status.camera_count > 0:
            self._camera_count_label.setText(f"Detected cameras: {status.camera_count}")
        else:
            ext_folder = self._coordinator.workspace_guide.extrinsic_folder()
            if ext_folder is not None:
                ext_display = self._coordinator.workspace_guide.display_path(ext_folder)
                self._camera_count_label.setText(
                    f"No cameras detected (add cam_N.mp4 files to {ext_display}/ or use File -> Configure Paths...)"
                )
            else:
                self._camera_count_label.setText(
                    "No cameras detected (review extrinsic video paths in File -> Configure Paths...)"
                )

        self._update_file_feedback(status)
        self._update_intrinsic_row(status)
        self._update_extraction_row(status)
        self._update_extrinsic_row(status)
        self._update_reconstruction_row(status)

        logger.debug("ProjectSetupView status refreshed")

    def _update_file_feedback(self, status: WorkflowStatus) -> None:
        intrinsic_is_optional_absence = (
            status.camera_count > 0
            and len(status.intrinsic_videos_missing) == status.camera_count
            and all(issue.code == "missing_camera_video" for issue in status.intrinsic_video_issues)
        )
        issue_groups = (
            (
                "Intrinsic videos",
                () if intrinsic_is_optional_absence else status.intrinsic_video_issues,
            ),
            ("Extrinsic videos", status.extrinsic_video_issues),
            ("Recordings", status.recording_issues),
        )
        has_resolution_mismatch = any(issue.code == "resolution_mismatch" for issue in status.extrinsic_video_issues)
        expected_ext = set(self._coordinator.workspace_guide.expected_extrinsic_cam_ids())
        stored_cams = set(self._coordinator.camera_array.cameras.keys())
        has_stale_cameras = bool(expected_ext) and bool(stored_cams - expected_ext)
        self._reset_calibration_btn.setVisible(has_resolution_mismatch or has_stale_cameras)

        if not any(issues for _, issues in issue_groups):
            detail = "Calibration video file names and locations look correct."
            if intrinsic_is_optional_absence:
                detail += "\nIntrinsic videos: none found."
            self._file_feedback_label.setText(detail)
            return

        lines = ["Review video file setup:"]
        for heading, issues in issue_groups:
            if issues:
                lines.append(f"{heading}:")
                lines.extend(f"• {issue.message}" for issue in issues)
        if intrinsic_is_optional_absence:
            lines.append("Intrinsic videos: none found.")
        self._file_feedback_label.setText("\n".join(lines))

    def _update_intrinsic_row(self, status: WorkflowStatus) -> None:
        """Update the intrinsic calibration status row."""
        step_status = status.intrinsic_step_status

        present = [cam_id for cam_id in status.cam_ids if cam_id not in status.intrinsic_videos_missing]
        calibrated = [cam_id for cam_id in status.cam_ids if cam_id not in status.cameras_needing_calibration]

        if step_status == StepStatus.COMPLETE and not present:
            # Pre-calibrated intrinsics (imported or from an earlier session) with no videos to redo them.
            detail = (
                f"Intrinsics loaded from camera_array.toml for cameras {_cam_labels(calibrated)}; "
                "no intrinsic video files found"
            )
        elif step_status == StepStatus.COMPLETE:
            detail = f"{status.camera_count}/{status.camera_count} cameras calibrated"
        elif step_status == StepStatus.AVAILABLE:
            detail = (
                f"Video files found for cameras {_cam_labels(present)}; "
                f"{len(calibrated)}/{status.camera_count} calibrated"
            )
        elif status.camera_count > 0 and not present and calibrated:
            detail = (
                f"No intrinsic video files found. Intrinsics loaded from camera_array.toml for cameras "
                f"{_cam_labels(calibrated)}; extrinsic calibration must estimate the rest, "
                "which is experimental and may give poor results."
            )
        elif status.camera_count > 0 and not present:
            detail = (
                "No intrinsic video files found. Extrinsic calibration must estimate intrinsics, "
                "which is experimental and may give poor results."
            )
        elif status.intrinsic_videos_missing:
            detail = (
                f"Video files found for cameras {_cam_labels(present)}; "
                f"missing cam {_cam_labels(status.intrinsic_videos_missing)}"
            )
        else:
            detail = "Not started"

        self._intrinsic_row.set_status(step_status, detail)

    def _update_extraction_row(self, status: WorkflowStatus) -> None:
        """Update the 2D extraction status row."""
        step_status = status.extrinsic_2d_step_status

        if step_status == StepStatus.COMPLETE:
            detail = "Complete"
        elif step_status == StepStatus.INCOMPLETE:
            detail = "Ready to process"
        else:
            if not status.cameras_have_resolution:
                detail = "Waiting for camera resolution data"
            elif status.extrinsic_videos_missing:
                cam_labels = ", ".join(str(p) for p in status.extrinsic_videos_missing[:3])
                if len(status.extrinsic_videos_missing) > 3:
                    cam_labels += "..."
                detail = f"Missing videos: cam {cam_labels}"
            else:
                detail = "Not started"

        self._extraction_row.set_status(step_status, detail)

    def _update_extrinsic_row(self, status: WorkflowStatus) -> None:
        """Update the extrinsic calibration status row."""
        step_status = status.extrinsic_calibration_step_status

        if step_status == StepStatus.COMPLETE:
            detail = "Complete"
        elif step_status == StepStatus.INCOMPLETE:
            detail = "Ready to calibrate"
        else:
            if not status.extrinsic_2d_extraction_complete:
                detail = "Waiting for 2D extraction"
            else:
                detail = "Not started"

        self._extrinsic_row.set_status(step_status, detail)

    def _update_reconstruction_row(self, status: WorkflowStatus) -> None:
        """Update the reconstruction status row."""
        if not status.extrinsic_calibration_complete:
            # Prerequisites not met
            detail = "Waiting for extrinsic calibration"
            step_status = StepStatus.NOT_STARTED
        elif status.recordings_available:
            ready_count = len(status.ready_recording_names)
            total_count = len(status.recording_names)
            if ready_count == total_count:
                detail = f"{ready_count} recording{'s' if ready_count != 1 else ''} with complete camera files"
            else:
                detail = f"{ready_count}/{total_count} recordings with complete camera files; others need attention"
            step_status = StepStatus.AVAILABLE
        elif status.recording_names or status.recording_issues:
            count = len(status.recording_names)
            if count:
                verb = "needs" if count == 1 else "need"
                detail = f"{count} recording{'s' if count != 1 else ''} {verb} attention"
            else:
                detail = "Recording files need session folders"
            step_status = StepStatus.INCOMPLETE
        else:
            # Calibrated but no recordings yet
            detail = "No recordings yet"
            step_status = StepStatus.NOT_STARTED

        self._reconstruction_row.set_status(step_status, detail)
