"""Clickable rows x cols ON/OFF matrix editor (plan.md §9, Tab 1 centre panel).

``MatrixGrid`` edits the ``grid: list[str]`` field of ``core.models.CharTemplate`` in memory
only -- nothing here calls into the rendering pipeline (§9 rule 1: no generation logic in the
GUI). Cells are custom-painted rather than one-widget-per-cell so a 9x40 matrix stays
responsive (§9 rule 6).

Matrix convention (plan.md §0): ``rows`` is matrix height, ``cols`` is matrix width. This
widget never assumes a fixed or globally uniform shape -- 9x4, 1x5 and 3x1 are all ordinary
and draw no warning.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

__all__ = ["MatrixGrid"]

_MIN_CELL_PX = 12
_ON_COLOR = QColor(40, 40, 45)
_OFF_COLOR = QColor(246, 246, 248)
_GRID_LINE_COLOR = QColor(190, 190, 195)


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _normalize_row(row: str, cols: int) -> str:
    """Pad/truncate to ``cols`` and coerce any stray character to ``'0'``."""
    row = (row + "0" * cols)[:cols]
    return "".join(ch if ch in ("0", "1") else "0" for ch in row)


class _GridCanvas(QWidget):
    """The paint surface + mouse handling. Owned exclusively by ``MatrixGrid``."""

    def __init__(self, owner: "MatrixGrid", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._owner = owner
        self.setMouseTracking(False)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # drag state
        self._dragging = False
        self._drag_erase = False  # right-drag: always erase
        self._paint_value = "1"  # value a left-drag paints with (set on press)
        self._shift_anchor: tuple[int, int] | None = None

    # -- geometry helpers -----------------------------------------------------------

    def _cell_size(self) -> tuple[float, float]:
        rows, cols = self._owner.dims()
        cell_w = max(_MIN_CELL_PX, self.width() / cols) if cols else _MIN_CELL_PX
        cell_h = max(_MIN_CELL_PX, self.height() / rows) if rows else _MIN_CELL_PX
        return cell_w, cell_h

    def _cell_at(self, pos: QPoint) -> tuple[int, int] | None:
        rows, cols = self._owner.dims()
        if rows == 0 or cols == 0:
            return None
        cell_w, cell_h = self._cell_size()
        c = int(pos.x() // cell_w)
        r = int(pos.y() // cell_h)
        if 0 <= r < rows and 0 <= c < cols:
            return r, c
        return None

    def sizeHint(self) -> QSize:
        rows, cols = self._owner.dims()
        return QSize(max(1, cols) * _MIN_CELL_PX, max(1, rows) * _MIN_CELL_PX)

    # -- painting ---------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        rows, cols = self._owner.dims()
        grid = self._owner.grid()
        cell_w, cell_h = self._cell_size()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        pen = QPen(_GRID_LINE_COLOR)
        pen.setWidth(1)
        painter.setPen(pen)

        for r in range(rows):
            row = grid[r]
            for c in range(cols):
                rect = QRectF(c * cell_w, r * cell_h, cell_w, cell_h)
                painter.fillRect(rect, _ON_COLOR if row[c] == "1" else _OFF_COLOR)
                painter.drawRect(rect)
        painter.end()

    # -- mouse handling -----------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        cell = self._cell_at(event.position().toPoint())
        if cell is None:
            return
        r, c = cell
        self._owner._set_cursor(r, c)

        if event.button() == Qt.LeftButton:
            if event.modifiers() & Qt.ShiftModifier and self._shift_anchor is not None:
                self._owner._fill_rect(self._shift_anchor, (r, c), "1")
                return
            new_value = "0" if self._owner._cell(r, c) == "1" else "1"
            self._owner._set_cell(r, c, new_value)
            self._paint_value = new_value
            self._dragging = True
            self._drag_erase = False
            self._shift_anchor = (r, c)
        elif event.button() == Qt.RightButton:
            self._owner._set_cell(r, c, "0")
            self._dragging = True
            self._drag_erase = True

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._dragging:
            return
        cell = self._cell_at(event.position().toPoint())
        if cell is None:
            return
        r, c = cell
        self._owner._set_cursor(r, c)
        value = "0" if self._drag_erase else self._paint_value
        self._owner._set_cell(r, c, value)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._dragging = False
        self._drag_erase = False


class MatrixGrid(QWidget):
    """A rows x cols ON/OFF matrix editor.

    Imposes no preferred matrix shape: 9x4, 1x5, 3x1 etc. are all ordinary and never draw a
    warning. ``controls=True`` adds a header owned by this widget -- spin boxes labelled
    ``rows`` then ``cols`` in that order, plus insert/delete row/column buttons that act on
    the last cell the mouse touched (falling back to the last row/column).
    """

    changed = Signal()

    def __init__(
        self, rows: int = 7, cols: int = 5, *, controls: bool = True, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        rows = max(1, rows)
        cols = max(1, cols)
        self._rows = rows
        self._cols = cols
        self._grid: list[str] = ["0" * cols for _ in range(rows)]
        self._cursor_row = rows - 1
        self._cursor_col = cols - 1

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._rows_spin: QSpinBox | None = None
        self._cols_spin: QSpinBox | None = None
        if controls:
            outer.addLayout(self._build_header())

        self._canvas = _GridCanvas(self, self)
        outer.addWidget(self._canvas)

    # -- header (controls=True only) -----------------------------------------------------

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()

        header.addWidget(QLabel("rows"))
        self._rows_spin = QSpinBox(self)
        self._rows_spin.setRange(1, 999)
        self._rows_spin.setValue(self._rows)
        self._rows_spin.valueChanged.connect(self._on_rows_spin)
        header.addWidget(self._rows_spin)

        header.addWidget(QLabel("cols"))
        self._cols_spin = QSpinBox(self)
        self._cols_spin.setRange(1, 999)
        self._cols_spin.setValue(self._cols)
        self._cols_spin.valueChanged.connect(self._on_cols_spin)
        header.addWidget(self._cols_spin)

        insert_row_btn = QPushButton("Insert row", self)
        insert_row_btn.clicked.connect(lambda: self.insert_row(self._active_row()))
        header.addWidget(insert_row_btn)

        delete_row_btn = QPushButton("Delete row", self)
        delete_row_btn.clicked.connect(lambda: self.delete_row(self._active_row()))
        header.addWidget(delete_row_btn)

        insert_col_btn = QPushButton("Insert col", self)
        insert_col_btn.clicked.connect(lambda: self.insert_col(self._active_col()))
        header.addWidget(insert_col_btn)

        delete_col_btn = QPushButton("Delete col", self)
        delete_col_btn.clicked.connect(lambda: self.delete_col(self._active_col()))
        header.addWidget(delete_col_btn)

        header.addStretch(1)
        return header

    def _on_rows_spin(self, value: int) -> None:
        self.set_dims(value, self._cols)

    def _on_cols_spin(self, value: int) -> None:
        self.set_dims(self._rows, value)

    def _active_row(self) -> int:
        return _clamp(self._cursor_row, 0, self._rows - 1)

    def _active_col(self) -> int:
        return _clamp(self._cursor_col, 0, self._cols - 1)

    # -- cursor / cell helpers used by the canvas ------------------------------------------

    def _set_cursor(self, r: int, c: int) -> None:
        self._cursor_row = r
        self._cursor_col = c

    def _cell(self, r: int, c: int) -> str:
        return self._grid[r][c]

    def _set_cell(self, r: int, c: int, value: str) -> None:
        row = self._grid[r]
        if row[c] == value:
            return
        self._grid[r] = row[:c] + value + row[c + 1 :]
        self._canvas.update()
        self.changed.emit()

    def _fill_rect(self, a: tuple[int, int], b: tuple[int, int], value: str) -> None:
        r0, r1 = sorted((a[0], b[0]))
        c0, c1 = sorted((a[1], b[1]))
        touched = False
        for r in range(r0, r1 + 1):
            row = self._grid[r]
            new_row = row[:c0] + value * (c1 - c0 + 1) + row[c1 + 1 :]
            if new_row != row:
                self._grid[r] = new_row
                touched = True
        if touched:
            self._canvas.update()
            self.changed.emit()

    # -- public API -------------------------------------------------------------------------

    def dims(self) -> tuple[int, int]:
        return self._rows, self._cols

    def set_dims(self, rows: int, cols: int) -> None:
        """Resize, preserving the overlapping region; new cells are zero-filled."""
        rows = max(1, rows)
        cols = max(1, cols)
        new_grid = []
        for r in range(rows):
            old_row = self._grid[r] if r < self._rows else ""
            new_grid.append(_normalize_row(old_row, cols))
        self._rows, self._cols, self._grid = rows, cols, new_grid
        self._cursor_row = _clamp(self._cursor_row, 0, rows - 1)
        self._cursor_col = _clamp(self._cursor_col, 0, cols - 1)
        self._sync_header()
        self._canvas.updateGeometry()
        self._canvas.update()
        self.changed.emit()

    def grid(self) -> list[str]:
        return list(self._grid)

    def set_grid(self, rows: int, cols: int, grid: list[str]) -> None:
        rows = max(1, rows)
        cols = max(1, cols)
        normalized = [_normalize_row(grid[r] if r < len(grid) else "", cols) for r in range(rows)]
        self._rows, self._cols, self._grid = rows, cols, normalized
        self._cursor_row = _clamp(self._cursor_row, 0, rows - 1)
        self._cursor_col = _clamp(self._cursor_col, 0, cols - 1)
        self._sync_header()
        self._canvas.updateGeometry()
        self._canvas.update()
        self.changed.emit()

    def insert_row(self, i: int) -> None:
        i = _clamp(i, 0, self._rows)
        self._grid.insert(i, "0" * self._cols)
        self._rows += 1
        self._cursor_row = i
        self._sync_header()
        self._canvas.updateGeometry()
        self._canvas.update()
        self.changed.emit()

    def delete_row(self, i: int) -> None:
        if self._rows <= 1:
            return
        i = _clamp(i, 0, self._rows - 1)
        del self._grid[i]
        self._rows -= 1
        self._cursor_row = _clamp(self._cursor_row, 0, self._rows - 1)
        self._sync_header()
        self._canvas.updateGeometry()
        self._canvas.update()
        self.changed.emit()

    def insert_col(self, i: int) -> None:
        i = _clamp(i, 0, self._cols)
        self._grid = [row[:i] + "0" + row[i:] for row in self._grid]
        self._cols += 1
        self._cursor_col = i
        self._sync_header()
        self._canvas.updateGeometry()
        self._canvas.update()
        self.changed.emit()

    def delete_col(self, i: int) -> None:
        if self._cols <= 1:
            return
        i = _clamp(i, 0, self._cols - 1)
        self._grid = [row[:i] + row[i + 1 :] for row in self._grid]
        self._cols -= 1
        self._cursor_col = _clamp(self._cursor_col, 0, self._cols - 1)
        self._sync_header()
        self._canvas.updateGeometry()
        self._canvas.update()
        self.changed.emit()

    def clear(self) -> None:
        self._grid = ["0" * self._cols for _ in range(self._rows)]
        self._canvas.update()
        self.changed.emit()

    # -- misc ---------------------------------------------------------------------------

    def _sync_header(self) -> None:
        if self._rows_spin is None or self._cols_spin is None:
            return
        for spin, value in ((self._rows_spin, self._rows), (self._cols_spin, self._cols)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def sizeHint(self) -> QSize:
        return self._canvas.sizeHint()
