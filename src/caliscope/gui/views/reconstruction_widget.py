"""Widget for reconstruction workflow (post-processing).

Provides UI for selecting recordings, choosing trackers, and running
reconstruction to generate 3D trajectories. Visualization via Qt3D
shows triangulated points when reconstruction completes.

This is a thin MVP widget following the state-driven UI pattern.
"""

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from caliscope.gui.presenters.reconstruction_presenter import (
    ReconstructionPresenter,
    ReconstructionState,
)
from caliscope.gui.view_models.playback_view_model import PlaybackViewModel
from caliscope.gui.widgets.qt3d_playback_widget import Qt3DPlaybackWidget, opengl_available
from caliscope.gui.widgets.folder_link import FolderLink
from caliscope.gui.widgets.workspace_issue_label import WorkspaceIssueLabel
from caliscope import MODELS_DIR
from caliscope.gui.theme import Style, ThemeTokens, apply_style, current_tokens, get_theme_manager
from caliscope.trackers import tracker_registry

logger = logging.getLogger(__name__)


class ReconstructionWidget(QWidget):
    """Widget for post-processing reconstruction workflow.

    Connects to ReconstructionPresenter for business logic and state management.
    UI updates derive from presenter state via _update_ui_for_state().
    """

    def __init__(
        self,
        presenter: ReconstructionPresenter,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._presenter = presenter
        self._viz_widget: Qt3DPlaybackWidget | None = None
        self._viz_pending = False  # Debounce flag for _update_visualization
        self._last_displayed_input_key: tuple[str | None, str | None, Path | None, bool] | None = None

        self._setup_ui()
        self._connect_signals()
        self._populate_initial_data()

        # Initial UI state
        self._update_ui_for_state(presenter.state)

        # Initial visualization — separate from UI state because scene rebuilds
        # should only happen when data changes, not on every state transition.
        # _populate_initial_data auto-selects the first recording which triggers
        # _on_recording_changed → _update_visualization(), but if no recordings
        # exist we still want to show the camera frustums.
        self._update_visualization()

    def _setup_ui(self) -> None:
        """Create UI elements with left panel controls and right panel visualization."""
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(5, 5, 5, 5)

        # Use splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # === Left Panel (Controls) ===
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_panel.setMinimumWidth(300)
        left_panel.setMaximumWidth(400)

        # Recording selection group
        recording_group = QGroupBox("Recording")
        recording_layout = QVBoxLayout(recording_group)

        self._recording_list = QListWidget()
        self._recording_list.setObjectName("recordingList")
        self._recording_list.setMaximumHeight(150)
        recording_layout.addWidget(self._recording_list)

        self._recording_folder_link = FolderLink("Open recording folder", None)
        self._recording_folder_link.hide()
        recording_layout.addWidget(self._recording_folder_link)

        left_layout.addWidget(recording_group)

        # Tracker selection group
        tracker_group = QGroupBox("Tracker")
        tracker_layout = QVBoxLayout(tracker_group)

        self._tracker_combo = QComboBox()
        tracker_layout.addWidget(self._tracker_combo)

        self._models_folder_link = FolderLink("Open models folder", MODELS_DIR)
        tracker_layout.addWidget(self._models_folder_link)

        left_layout.addWidget(tracker_group)

        # Status group
        status_group = QGroupBox("Status")
        status_layout = QVBoxLayout(status_group)

        self._state_label = QLabel("State: IDLE")
        status_layout.addWidget(self._state_label)

        self._status_message = QLabel("Select a recording to begin")
        self._status_message.setWordWrap(True)
        status_layout.addWidget(self._status_message)

        self._calibration_indicator = QLabel()
        apply_style(self._calibration_indicator, Style.HELPER_TEXT)
        self._calibration_indicator.setWordWrap(True)
        self._calibration_indicator.hide()
        status_layout.addWidget(self._calibration_indicator)

        left_layout.addWidget(status_group)

        # Actions group
        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout(actions_group)

        self._process_btn = QPushButton("Process")
        self._process_btn.setObjectName("processButton")
        self._process_btn.setEnabled(False)
        actions_layout.addWidget(self._process_btn)

        self._recording_feedback_label = WorkspaceIssueLabel()
        self._recording_feedback_label.setObjectName("recordingFeedbackLabel")
        actions_layout.addWidget(self._recording_feedback_label)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.hide()
        actions_layout.addWidget(self._progress_bar)

        self._progress_label = QLabel("")
        self._progress_label.setWordWrap(True)
        self._progress_label.hide()
        actions_layout.addWidget(self._progress_label)

        self._results_folder_link = FolderLink("Open results folder", None)
        self._results_folder_link.hide()
        actions_layout.addWidget(self._results_folder_link)

        left_layout.addWidget(actions_group)

        left_layout.addStretch()
        splitter.addWidget(left_panel)

        # === Right Panel (Visualization) ===
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # Container for 3D visualization widget (progressive enhancement: always show cameras)
        self._viz_container = QVBoxLayout()
        right_layout.addLayout(self._viz_container)

        splitter.addWidget(right_panel)

        # Set splitter proportions (1:3 ratio for left:right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)

    def _connect_signals(self) -> None:
        """Connect presenter signals and UI events."""
        # Presenter -> View
        self._presenter.state_changed.connect(self._update_ui_for_state)
        self._presenter.progress_updated.connect(self._update_progress)
        self._presenter.reconstruction_complete.connect(self._on_reconstruction_complete)
        self._presenter.reconstruction_failed.connect(self._on_reconstruction_failed)
        self._presenter.recordings_changed.connect(self._refresh_recording_list)
        self._presenter.reconstruction_starting.connect(self._stop_playback)

        # View -> Presenter (via adapters)
        self._recording_list.currentTextChanged.connect(self._on_recording_changed)
        self._tracker_combo.currentIndexChanged.connect(self._on_tracker_changed)
        self._process_btn.clicked.connect(self._on_process_clicked)
        self._presenter.model_download_needed.connect(self._show_model_download_dialog)
        self._presenter.camera_array_changed.connect(self._on_camera_array_changed)

        theme_manager = get_theme_manager()
        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._on_theme_changed)

    def _populate_initial_data(self) -> None:
        """Populate lists with available recordings and trackers."""
        self._presenter.refresh_from_workspace()

        # Populate trackers
        trackers = self._presenter.available_trackers
        self._tracker_combo.clear()
        for tracker_name in trackers:
            display = tracker_registry.display_name_for(tracker_name)
            if not tracker_registry.is_model_ready(tracker_name):
                display += "  (download required)"
            self._tracker_combo.addItem(display, tracker_name)

        # No auto-selection for tracker - user should consciously choose

    def _on_recording_changed(self, name: str) -> None:
        """Handle recording selection change."""
        if name:  # Guard against empty string when list cleared
            self._presenter.select_recording(name)
            self._update_visualization(force=True)

    def _refresh_recording_list(self) -> None:
        """Render the current filesystem session list without losing selection."""
        recordings = self._presenter.available_recordings
        selected = self._presenter.selected_recording

        self._recording_list.blockSignals(True)
        self._recording_list.clear()
        self._recording_list.addItems(recordings)
        if selected in recordings:
            self._recording_list.setCurrentRow(recordings.index(selected))
        self._recording_list.blockSignals(False)

        self._update_visualization()

    def _update_recording_feedback(self) -> None:
        """Show actionable root and selected-session filesystem feedback."""
        empty_text = (
            ""
            if self._recording_list.count()
            else (
                "No recording sessions found. Add a folder inside recordings/ "
                "or configure paths via File -> Configure Paths...."
            )
        )
        self._recording_feedback_label.set_issues(self._presenter.workspace_issues, empty_text=empty_text)

    def _on_tracker_changed(self, index: int) -> None:
        """Handle tracker selection change."""
        if index >= 0:
            tracker_name = self._tracker_combo.itemData(index)
            self._presenter.select_tracker(tracker_name)
            self._update_visualization(force=True)

    def _on_process_clicked(self) -> None:
        """Handle process button click - action depends on state."""
        state = self._presenter.state
        if state == ReconstructionState.RECONSTRUCTING:
            self._presenter.cancel_reconstruction()
        else:
            self._presenter.start_reconstruction()

    def _selected_tracker_needs_download(self) -> bool:
        """Check if the currently selected tracker requires a model download.

        Returns False for built-in trackers and ONNX trackers with weights on disk.
        Returns False when no tracker is selected.
        """
        tracker = self._presenter.selected_tracker
        if tracker is None:
            return False
        return not tracker_registry.is_model_ready(tracker)

    def _process_button_text_for_state(self, state: ReconstructionState) -> str:
        """Determine Process button text based on state and model readiness.

        When the selected ONNX tracker needs downloading, the button says
        "Download Model" instead of "Process" so the user knows what will
        happen on click. For all other states the normal text applies.
        """
        if state == ReconstructionState.RECONSTRUCTING:
            return "Cancel"
        if state == ReconstructionState.COMPLETE:
            return "Reprocess"
        if state == ReconstructionState.ERROR:
            return "Retry"

        # IDLE: check if the selected tracker needs a download
        if self._selected_tracker_needs_download():
            tracker = self._presenter.selected_tracker
            if tracker and tracker_registry.has_source_url(tracker):
                return "Download Model"
            return "Model Missing"

        return "Process"

    def _apply_state_label_style(self, state: ReconstructionState, tokens: ThemeTokens) -> None:
        """Apply status color to state label using active theme tokens."""
        if state == ReconstructionState.COMPLETE:
            self._state_label.setStyleSheet(f"color: {tokens.success}; font-weight: bold;")
        elif state == ReconstructionState.ERROR:
            self._state_label.setStyleSheet(f"color: {tokens.error}; font-weight: bold;")
        else:
            self._state_label.setStyleSheet("")

    @Slot(object)
    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        """Refresh state label status color on live theme switch."""
        self._apply_state_label_style(self._presenter.state, tokens)

    def _update_ui_for_state(self, state: ReconstructionState) -> None:
        """Update all UI elements based on presenter state.

        Single handler that derives entire UI from current state - prevents
        state/UI divergence.
        """
        self._update_recording_feedback()

        # State label
        self._state_label.setText(f"State: {state.name}")

        # State-specific styling
        self._apply_state_label_style(state, current_tokens())

        # Status message
        if state == ReconstructionState.RECONSTRUCTING:
            self._status_message.setText("Processing...")
        elif self._presenter.dimension_check_notice:
            self._status_message.setText(self._presenter.dimension_check_notice)
        elif self._presenter.is_checking_dimensions:
            self._status_message.setText("Checking recording dimensions...")
        elif state == ReconstructionState.IDLE:
            if self._presenter.selected_recording and not self._presenter.selected_recording_is_ready:
                if self._presenter.has_structurally_ready_selected_recording:
                    self._status_message.setText("Recording dimensions need attention")
                else:
                    self._status_message.setText("Recording files need attention")
            elif self._presenter.selected_recording and self._presenter.selected_tracker:
                if self._selected_tracker_needs_download():
                    tracker = self._presenter.selected_tracker
                    if tracker and tracker_registry.has_source_url(tracker):
                        self._status_message.setText("Model download required before processing")
                    else:
                        self._status_message.setText("Place .onnx file in models folder")
                else:
                    self._status_message.setText("Ready to process")
            elif self._presenter.selected_recording:
                self._status_message.setText("Select a tracker")
            else:
                self._status_message.setText("Select a recording to begin")
        elif state == ReconstructionState.COMPLETE:
            if self._presenter.selected_recording_is_ready:
                self._status_message.setText("Reconstruction complete")
            elif self._presenter.has_structurally_ready_selected_recording:
                self._status_message.setText("Reconstruction complete. Source dimensions need attention")
            else:
                self._status_message.setText("Reconstruction complete. Source files need attention")
        elif state == ReconstructionState.ERROR:
            error = self._presenter.last_error or "Unknown error"
            self._status_message.setText(f"Error: {error}")

        # Calibration indicator (show when viewing historical data)
        if self._presenter.is_showing_historical_calibration:
            self._calibration_indicator.setText("Showing cameras from this recording's calibration")
            self._calibration_indicator.show()
        else:
            self._calibration_indicator.hide()

        # Process button
        can_process = self._presenter.can_process

        button_text = self._process_button_text_for_state(state)
        self._process_btn.setText(button_text)
        if state == ReconstructionState.RECONSTRUCTING:
            self._process_btn.setEnabled(True)
        elif button_text == "Model Missing":
            self._process_btn.setEnabled(False)
        else:
            self._process_btn.setEnabled(can_process)

        recording_dir = self._presenter.selected_recording_dir
        self._recording_folder_link.set_folder(
            recording_dir,
            unavailable_tooltip="Videos span multiple folders (configured via File -> Configure Paths...)",
        )
        self._recording_folder_link.setVisible(self._presenter.selected_recording is not None)

        # Progress bar visibility
        if state == ReconstructionState.RECONSTRUCTING:
            self._progress_bar.show()
            self._progress_label.show()
            self._results_folder_link.hide()
        else:
            self._progress_bar.hide()
            self._progress_label.hide()
            self._progress_bar.setValue(0)

        # Results navigation is available only for the selected completed output.
        if state == ReconstructionState.COMPLETE:
            output_path = self._presenter.xyz_output_path
            results_dir = output_path.parent if output_path is not None and output_path.exists() else None
            self._results_folder_link.set_folder(results_dir)
            self._results_folder_link.setVisible(results_dir is not None)
        else:
            self._results_folder_link.set_folder(None)
            self._results_folder_link.hide()

        # Input controls enabled/disabled
        inputs_enabled = state != ReconstructionState.RECONSTRUCTING
        self._recording_list.setEnabled(inputs_enabled)
        self._tracker_combo.setEnabled(inputs_enabled)

    def _update_progress(self, percent: int, message: str) -> None:
        """Update progress bar and label."""
        self._progress_bar.setValue(percent)
        self._progress_label.setText(message)

    def _on_reconstruction_complete(self, output_path: Path) -> None:
        """Handle successful reconstruction - update visualization."""
        logger.info(f"Reconstruction complete: {output_path}")
        self._update_visualization(force=True)

    def _on_reconstruction_failed(self, error: str) -> None:
        """Handle reconstruction failure."""
        logger.error(f"Reconstruction failed: {error}")

    def _on_camera_array_changed(self) -> None:
        """Refresh the scene after the active calibration changes."""
        self._update_visualization(force=True)

    def _visualization_input_key(self) -> tuple[str | None, str | None, Path | None, bool]:
        """Return the inputs that determine the currently displayed scene."""
        output_path = self._presenter.xyz_output_path
        return (
            self._presenter.selected_recording,
            self._presenter.selected_tracker,
            output_path,
            output_path is not None and output_path.exists(),
        )

    def _update_visualization(self, *, force: bool = False) -> None:
        """Schedule a visualization update on the next event loop cycle.

        Multiple callers (recording change, tracker change, state change) may
        trigger this in quick succession during init. Debouncing via
        QTimer.singleShot(0) coalesces them into a single scene rebuild,
        avoiding redundant Qt3D scene graph construction.
        """
        if force:
            self._last_displayed_input_key = None
        if self._presenter.state == ReconstructionState.RECONSTRUCTING:
            return
        if not self._viz_pending and (force or self._visualization_input_key() != self._last_displayed_input_key):
            self._viz_pending = True
            QTimer.singleShot(0, self, self._do_update_visualization)

    def _do_update_visualization(self) -> None:
        """Actually rebuild the visualization. Called from debounce timer."""
        self._viz_pending = False
        if self._presenter.state == ReconstructionState.RECONSTRUCTING:
            return
        camera_array = self._presenter.camera_array
        output_path = self._presenter.xyz_output_path
        input_key = self._visualization_input_key()

        if not opengl_available():
            if self._viz_container.count() == 0:
                fallback = QLabel(
                    "3D preview requires a graphics driver that is not available.\n"
                    "Calibration and reconstruction results are unaffected.\n\n"
                    "To enable the preview, relaunch with:\n"
                    "LIBGL_ALWAYS_SOFTWARE=1 caliscope"
                )
                fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
                apply_style(fallback, Style.PLACEHOLDER_BOX)
                fallback.setStyleSheet("font-size: 14px;")
                fallback.setFixedHeight(150)
                self._viz_container.addWidget(fallback)
            self._last_displayed_input_key = input_key
            return

        # Determine what data we have
        try:
            if output_path and output_path.exists():
                # Full data available - load from xyz
                view_model = PlaybackViewModel.from_xyz_csv(
                    xyz_path=str(output_path),
                    camera_array=camera_array,
                    wireframe_segments=self._presenter.wireframe_segments,
                    fps=30,
                )
            else:
                # Camera-only mode - show frustums without points
                view_model = PlaybackViewModel.from_camera_array_only(camera_array)
            if self._viz_widget is None:
                self._viz_widget = Qt3DPlaybackWidget(
                    view_model,
                    camera_size_multiplier=self._presenter.get_camera_size_multiplier(),
                    grid_size_multiplier=self._presenter.get_grid_size_multiplier(),
                    sphere_size_multiplier=self._presenter.get_sphere_size_multiplier(),
                )
                self._viz_widget.camera_size_multiplier_changed.connect(self._presenter.save_camera_size_multiplier)
                self._viz_widget.grid_size_multiplier_changed.connect(self._presenter.save_grid_size_multiplier)
                self._viz_widget.sphere_size_multiplier_changed.connect(self._presenter.save_sphere_size_multiplier)
                self._viz_widget.show_appearance_controls(False)
                self._viz_container.addWidget(self._viz_widget)
            else:
                self._viz_widget.set_view_model(view_model)

            self._viz_widget.show()
            self._last_displayed_input_key = input_key

        except Exception as e:
            logger.error(f"Failed to create visualization: {e}")
            # On error, just log -- don't break the UI

    def _show_model_download_dialog(self, card: object) -> None:
        """Show the model download dialog when weights are missing."""
        from caliscope.gui.widgets.model_download_dialog import ModelDownloadDialog
        from caliscope.trackers.model_card import ModelCard

        if not isinstance(card, ModelCard):
            logger.error("Expected ModelCard, got %s", type(card))
            return
        dialog = ModelDownloadDialog(card, MODELS_DIR, self._presenter.task_manager, parent=self)
        dialog.finished.connect(self._refresh_tracker_combo_annotations)
        dialog.exec()

    def _refresh_tracker_combo_annotations(self) -> None:
        """Update combo box text and button to reflect current model readiness.

        Re-checks is_model_ready() for each item. Removes or adds
        "(download required)" suffix based on live filesystem state.
        Also updates the process button text in case the user downloaded
        the model while the dialog was open.
        """
        for i in range(self._tracker_combo.count()):
            key = self._tracker_combo.itemData(i)
            if key is None:
                continue
            display = tracker_registry.display_name_for(key)
            if not tracker_registry.is_model_ready(key):
                display += "  (download required)"
            self._tracker_combo.setItemText(i, display)

        # Update button text and status message to reflect new readiness state
        self._update_ui_for_state(self._presenter.state)

    def cleanup(self) -> None:
        """Explicit cleanup - call before destruction."""
        if self._viz_widget is not None:
            self._viz_widget.close()
            self._viz_widget = None

    def _stop_playback(self) -> None:
        """Stop 3D playback so rendering does not compete with reconstruction."""
        if self._viz_widget is not None:
            self._viz_widget.stop_playback()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Handle close event."""
        self.cleanup()
        super().closeEvent(event)
