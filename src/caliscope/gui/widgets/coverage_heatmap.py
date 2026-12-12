"""Read-only coverage heatmap widget for visualizing camera pair observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from caliscope.gui.theme import ThemeTokens, current_tokens, pick_contrasting_text

if TYPE_CHECKING:
    from numpy.typing import NDArray


class CoverageHeatmapWidget(QWidget):
    """Read-only heatmap showing shared observations between camera pairs.

    Displays an NxN matrix where:
    - Diagonal [i,i]: Total observations for camera i (blue gradient)
    - Off-diagonal [i,j]: Observations shared between cameras i and j (green gradient)
    """

    # Colors
    COLOR_LOW = QColor(60, 120, 60)  # Green gradient for counts
    COLOR_HIGH = QColor(60, 200, 60)

    # Layout constants
    MARGIN = 30  # Space for row/column labels
    MIN_CELL_SIZE = 35  # Minimum pixels per cell to keep counts readable

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._coverage: NDArray[np.int64] | None = None
        self._killed_linkages: set[tuple[int, int]] = set()
        self._labels: list[str] | None = None

        # Start with a reasonable default; will be updated when data arrives
        self.setMinimumSize(150, 150)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)

    def set_data(
        self,
        coverage: NDArray[np.int64],
        killed_linkages: set[tuple[int, int]],
        labels: list[str] | None = None,
    ) -> None:
        """Update heatmap data.

        Args:
            coverage: (N, N) matrix of observation counts
            killed_linkages: Set of (cam_a, cam_b) tuples that are killed
            labels: Optional custom labels for rows/columns (e.g., ["C1", "C2", "C3"]).
                    Defaults to ["C0", "C1", ...] based on matrix indices.
        """
        self._coverage = coverage
        self._killed_linkages = killed_linkages
        self._labels = labels

        # Dynamically set minimum size based on camera count
        n = len(coverage)
        required_size = n * self.MIN_CELL_SIZE + self.MARGIN
        self.setMinimumSize(required_size, required_size)

        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: ARG002
        """Draw the heatmap."""
        if self._coverage is None:
            return

        tokens = current_tokens()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        n = len(self._coverage)
        if n == 0:
            return

        # Calculate cell size
        cell_size = self._cell_size()
        if cell_size <= 0:
            return

        # Find max value for color scaling (excluding diagonal)
        max_val = self._max_off_diagonal()

        # Draw cells (lower triangle only - upper triangle is redundant mirror data)
        font = QFont("Monospace", 9)
        painter.setFont(font)

        for i in range(n):
            for j in range(n):
                if j > i:  # Skip upper triangle
                    continue

                x = self.MARGIN + j * cell_size
                y = self.MARGIN + i * cell_size

                count = int(self._coverage[i, j])
                is_killed = self._is_linkage_killed(i, j)

                # Determine color
                color = self._cell_color(i, j, count, is_killed, max_val, tokens)

                painter.fillRect(x, y, cell_size - 1, cell_size - 1, color)

                # Draw count text (or X for killed)
                if i != j and not is_killed and count == 0:
                    text_color = QColor(tokens.text_muted)
                else:
                    text_color = QColor(pick_contrasting_text((color.red(), color.green(), color.blue())))
                painter.setPen(text_color)
                text = "X" if is_killed and i != j else str(count)
                painter.drawText(x, y, cell_size - 1, cell_size - 1, Qt.AlignmentFlag.AlignCenter, text)

        # Draw row/column labels (use custom labels if provided)
        painter.setPen(QColor(tokens.text_primary))
        for i in range(n):
            label = self._labels[i] if self._labels and i < len(self._labels) else f"C{i}"
            # Column headers
            painter.drawText(
                self.MARGIN + i * cell_size,
                0,
                cell_size,
                self.MARGIN,
                Qt.AlignmentFlag.AlignCenter,
                label,
            )
            # Row headers
            painter.drawText(
                0,
                self.MARGIN + i * cell_size,
                self.MARGIN,
                cell_size,
                Qt.AlignmentFlag.AlignCenter,
                label,
            )

    def _cell_size(self) -> int:
        """Calculate cell size based on widget dimensions and camera count."""
        if self._coverage is None:
            return 0

        n = len(self._coverage)
        if n == 0:
            return 0

        available_width = self.width() - self.MARGIN
        available_height = self.height() - self.MARGIN
        return min(available_width // n, available_height // n)

    def _max_off_diagonal(self) -> int:
        """Find maximum off-diagonal value for color scaling."""
        if self._coverage is None:
            return 1

        n = len(self._coverage)
        max_val = 1
        for i in range(n):
            for j in range(n):
                if i != j and self._coverage[i, j] > max_val:
                    max_val = int(self._coverage[i, j])
        return max_val

    def _cell_color(self, i: int, j: int, count: int, is_killed: bool, max_val: int, tokens: ThemeTokens) -> QColor:
        """Determine color for a cell based on its state."""
        if i == j:
            # Diagonal: blue gradient based on observation count
            intensity = min(count / max(max_val * 2, 1), 1.0)
            return QColor(60, 60, int(100 + 155 * intensity))
        elif is_killed:
            return QColor(tokens.heatmap_killed)
        elif count == 0:
            return QColor(tokens.heatmap_zero)
        else:
            # Off-diagonal: green gradient
            intensity = count / max_val
            r = int(self.COLOR_LOW.red() + (self.COLOR_HIGH.red() - self.COLOR_LOW.red()) * intensity)
            g = int(self.COLOR_LOW.green() + (self.COLOR_HIGH.green() - self.COLOR_LOW.green()) * intensity)
            b = int(self.COLOR_LOW.blue() + (self.COLOR_HIGH.blue() - self.COLOR_LOW.blue()) * intensity)
            return QColor(r, g, b)

    def _is_linkage_killed(self, i: int, j: int) -> bool:
        """Check if linkage between cameras i and j is killed."""
        normalized = (min(i, j), max(i, j))
        return normalized in self._killed_linkages
