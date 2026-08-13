"""Preview panes: one zoomable image view and a fixed grid of them (plan.md §9, §12.12).

``PreviewView`` renders exactly what it is handed -- a BGR ``numpy`` image, a §5 annotation
record, and an optional dot-centres array -- and nothing else; it never calls
``generate_sample`` or touches a ``Project``. Every polygon overlay is drawn in *image*
coordinates through the view's own zoom/pan transform, so overlays stay pixel-registered on
the image at any zoom level, and the transformed (never-clipped) semantic quads are drawn
past the image edge rather than cut off at it.

``PreviewGrid`` tiles ``rows x cols`` independent ``PreviewView`` instances -- Tab 3's 3x3
sample grid and Tab 1's 1x8 strip are both just differently-shaped instances of this widget.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPolygonF,
    QResizeEvent,
    QTransform,
    QWheelEvent,
)
from PySide6.QtWidgets import QGridLayout, QWidget

__all__ = ["OVERLAY_NAMES", "PreviewView", "PreviewGrid"]

OVERLAY_NAMES = ("char_semantic", "char_visible", "line", "code", "dots", "dropped")

_COLORS: dict[str, QColor] = {
    "char_semantic": QColor(255, 90, 90),
    "char_visible": QColor(90, 220, 110),
    "line": QColor(90, 170, 255),
    "code": QColor(255, 200, 40),
    "dots": QColor(60, 230, 230),
    "dropped": QColor(165, 165, 165),
}

_MIN_ZOOM = 0.02
_MAX_ZOOM = 64.0


def _to_qimage(image: np.ndarray) -> QImage:
    """BGR (or grayscale) uint8 ``numpy`` array -> an owned, decoupled ``QImage``."""
    arr = np.ascontiguousarray(image)
    h, w = arr.shape[0], arr.shape[1]
    if arr.ndim == 2:
        qimg = QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_Grayscale8)
    else:
        qimg = QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_BGR888)
    # .copy() so the QImage owns its buffer -- `arr` may be garbage collected right after.
    return qimg.copy()


class PreviewView(QWidget):
    """One zoomable image pane with polygon overlays read from a §5 annotation record."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(QSize(48, 48))
        self.setMouseTracking(False)

        self._image: np.ndarray | None = None
        self._qimage: QImage | None = None
        self._image_size: QSize | None = None
        self._annotation: dict | None = None
        self._dot_centres: np.ndarray | None = None
        self._overlay_state: dict[str, bool] = {name: True for name in OVERLAY_NAMES}
        self._quality_text: str | None = None
        self._status_text: str | None = None

        self._zoom = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._fit_mode = True

        self._drag_start: QPointF | None = None
        self._drag_start_offset = QPointF(0.0, 0.0)
        self._dragged = False

    # -- data in --------------------------------------------------------------------------

    def set_image(self, image: np.ndarray | None) -> None:
        """Set the BGR uint8 image to display, converting it for display."""
        self._image = image
        if image is None:
            self._qimage = None
            self._image_size = None
        else:
            self._qimage = _to_qimage(image)
            self._image_size = QSize(int(image.shape[1]), int(image.shape[0]))
            if self._fit_mode:
                self.fit()
        self.update()

    def set_annotation(self, ann: dict | None) -> None:
        self._annotation = ann
        self.update()

    def set_dot_centres(self, pts: np.ndarray | None) -> None:
        self._dot_centres = pts
        self.update()

    # -- overlay toggles --------------------------------------------------------------------

    def set_overlay(self, name: str, on: bool) -> None:
        if name not in OVERLAY_NAMES:
            raise ValueError(f"PreviewView: unknown overlay {name!r}; expected one of {OVERLAY_NAMES}")
        self._overlay_state[name] = bool(on)
        self.update()

    def overlay_enabled(self, name: str) -> bool:
        return self._overlay_state.get(name, False)

    # -- HUD text -----------------------------------------------------------------------

    def set_quality_text(self, text: str | None) -> None:
        self._quality_text = text
        self.update()

    def set_status_text(self, text: str | None) -> None:
        self._status_text = text
        self.update()

    # -- view control -------------------------------------------------------------------

    def fit(self) -> None:
        """Reset zoom/pan so the whole image fits the viewport; stays in fit mode."""
        self._fit_mode = True
        if self._image_size is None or self.width() <= 0 or self.height() <= 0:
            self.update()
            return
        iw, ih = self._image_size.width(), self._image_size.height()
        if iw <= 0 or ih <= 0:
            self.update()
            return
        scale = min(self.width() / iw, self.height() / ih)
        scale = max(scale, _MIN_ZOOM)
        self._zoom = scale
        self._offset = QPointF(
            (self.width() - iw * scale) / 2.0, (self.height() - ih * scale) / 2.0
        )
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(220, 160)

    # -- interaction ----------------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt override
        if self._image_size is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.0015**delta
        old_zoom = self._zoom
        new_zoom = min(max(old_zoom * factor, _MIN_ZOOM), _MAX_ZOOM)
        if new_zoom == old_zoom:
            return
        cursor = event.position()
        # Keep the image point under the cursor fixed on screen while zooming about it.
        img_pt = QPointF((cursor.x() - self._offset.x()) / old_zoom, (cursor.y() - self._offset.y()) / old_zoom)
        self._zoom = new_zoom
        self._offset = QPointF(cursor.x() - img_pt.x() * new_zoom, cursor.y() - img_pt.y() * new_zoom)
        self._fit_mode = False
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.position()
            self._drag_start_offset = QPointF(self._offset)
            self._dragged = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if self._drag_start is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            delta = event.position() - self._drag_start
            if delta.manhattanLength() > 2:
                self._dragged = True
                self._fit_mode = False
                self._offset = QPointF(
                    self._drag_start_offset.x() + delta.x(), self._drag_start_offset.y() + delta.y()
                )
                self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            if not self._dragged:
                self.clicked.emit()
            self._drag_start = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self.fit()
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt override
        if self._fit_mode:
            self.fit()
        super().resizeEvent(event)

    # -- painting -------------------------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(32, 32, 32))

        label_jobs: list[tuple[QPointF | None, str, QColor]] = []
        if self._qimage is not None:
            t = QTransform()
            t.translate(self._offset.x(), self._offset.y())
            t.scale(self._zoom, self._zoom)
            painter.setTransform(t)
            painter.drawImage(QPointF(0.0, 0.0), self._qimage)
            self._draw_overlays(painter, t, label_jobs)
            painter.resetTransform()

        self._draw_labels(painter, label_jobs)
        self._draw_hud(painter)
        painter.end()

    def _draw_overlays(self, painter: QPainter, t: QTransform, label_jobs: list) -> None:
        ann = self._annotation
        if ann is not None:
            if self._overlay_state.get("char_semantic"):
                for rec in ann.get("character_annotations", []):
                    self._stroke_polygon(painter, rec.get("polygon"), _COLORS["char_semantic"])
            if self._overlay_state.get("char_visible"):
                for rec in ann.get("character_annotations", []):
                    self._stroke_polygon(painter, rec.get("visible_polygon"), _COLORS["char_visible"])
            if self._overlay_state.get("line"):
                for rec in ann.get("line_annotations", []):
                    self._stroke_polygon(painter, rec.get("polygon"), _COLORS["line"])
            if self._overlay_state.get("code"):
                code = ann.get("code_annotation")
                if code is not None:
                    self._stroke_polygon(painter, code.get("polygon"), _COLORS["code"])
            if self._overlay_state.get("dropped"):
                self._draw_dropped(painter, ann, t, label_jobs)
        if self._overlay_state.get("dots") and self._dot_centres is not None:
            self._draw_dots(painter, self._dot_centres)

    def _draw_dropped(self, painter: QPainter, ann: dict, t: QTransform, label_jobs: list) -> None:
        """Draw ``dropped_annotations`` muted, each labelled with its ratio.

        A dropped *character* record carries its own ``polygon`` (the unclipped semantic
        quad) since it was filtered out of ``character_annotations`` entirely and has no
        other array to be found in. Lines and the code always retain full geometry in
        their own annotation entries instead (``exported=False`` rather than being
        removed), so those are matched by id as a fallback. If neither is available the
        label/ratio is stacked as a HUD chip instead.
        """
        line_by_id = {ln.get("line_id"): ln for ln in ann.get("line_annotations", [])}
        code_ann = ann.get("code_annotation")
        color = _COLORS["dropped"]
        for rec in ann.get("dropped_annotations", []):
            kind = rec.get("kind")
            ratio = float(rec.get("visibility_ratio", 0.0))
            label = rec.get("char", rec.get("text", ""))
            text = f"{label} {ratio:.2f}" if label else f"{ratio:.2f}"
            poly = rec.get("polygon")
            if poly is None:
                if kind == "line" and (ln := line_by_id.get(rec.get("id"))) is not None:
                    poly = ln.get("polygon")
                elif kind == "code" and code_ann is not None:
                    poly = code_ann.get("polygon")
            if poly:
                self._stroke_polygon(painter, poly, color)
                pts = np.asarray(poly, dtype=float).reshape(-1, 2)
                centroid = QPointF(float(pts[:, 0].mean()), float(pts[:, 1].mean()))
                label_jobs.append((t.map(centroid), text, color))
            else:
                label_jobs.append((None, text, color))

    @staticmethod
    def _stroke_polygon(painter: QPainter, points, color: QColor) -> None:
        if not points:
            return
        poly = QPolygonF([QPointF(float(x), float(y)) for x, y in points])
        pen = QPen(color)
        pen.setWidthF(1.6)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(poly)

    @staticmethod
    def _draw_dots(painter: QPainter, pts) -> None:
        arr = np.asarray(pts, dtype=float).reshape(-1, 2)
        pen = QPen(_COLORS["dots"])
        pen.setWidthF(1.4)
        pen.setCosmetic(True)
        painter.setPen(pen)
        r = 1.6
        for x, y in arr:
            painter.drawLine(QPointF(x - r, y), QPointF(x + r, y))
            painter.drawLine(QPointF(x, y - r), QPointF(x, y + r))

    def _draw_labels(self, painter: QPainter, label_jobs: list) -> None:
        stack_y = self.height() - 6.0
        for pos, text, color in reversed(label_jobs):
            if pos is not None:
                self._draw_chip(painter, pos, text, color, centered=True)
            else:
                fm = QFontMetrics(painter.font())
                h = fm.height() + 4
                self._draw_chip(painter, QPointF(6.0, stack_y - h), text, color, centered=False)
                stack_y -= h + 2

    @staticmethod
    def _draw_chip(painter: QPainter, pos: QPointF, text: str, color: QColor, *, centered: bool) -> None:
        fm = QFontMetrics(painter.font())
        w = fm.horizontalAdvance(text) + 6
        h = fm.height() + 2
        if centered:
            rect = QRectF(pos.x() - w / 2.0, pos.y() - h / 2.0, w, h)
        else:
            rect = QRectF(pos.x(), pos.y(), w, h)
        bg = QColor(color)
        bg.setAlpha(170)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, 3, 3)
        painter.setPen(QColor(15, 15, 15))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_hud(self, painter: QPainter) -> None:
        y = 4.0
        if self._quality_text:
            y = self._draw_hud_line(painter, self._quality_text, y, QColor(235, 235, 235))
        if self._status_text:
            self._draw_hud_line(painter, self._status_text, y, QColor(255, 205, 90))

    @staticmethod
    def _draw_hud_line(painter: QPainter, text: str, y: float, color: QColor) -> float:
        fm = QFontMetrics(painter.font())
        w = fm.horizontalAdvance(text) + 10
        h = fm.height() + 4
        rect = QRectF(4.0, y, w, h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 150))
        painter.drawRoundedRect(rect, 3, 3)
        painter.setPen(color)
        painter.drawText(
            rect.adjusted(5, 0, -5, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            text,
        )
        return y + h + 3.0


class PreviewGrid(QWidget):
    """A ``rows x cols`` tiling of small ``PreviewView`` -- Tab 3's 3x3 grid, Tab 1's 1x8 strip."""

    cellClicked = Signal(int)

    def __init__(self, rows: int, cols: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        if rows <= 0 or cols <= 0:
            raise ValueError("PreviewGrid: rows and cols must both be positive")
        self._rows = rows
        self._cols = cols

        grid = QGridLayout(self)
        grid.setContentsMargins(2, 2, 2, 2)
        grid.setSpacing(2)

        self._views: list[PreviewView] = []
        for i in range(rows * cols):
            r, c = divmod(i, cols)
            view = PreviewView(self)
            view.clicked.connect(lambda _checked=False, idx=i: self.cellClicked.emit(idx))
            grid.addWidget(view, r, c)
            self._views.append(view)
        for r in range(rows):
            grid.setRowStretch(r, 1)
        for c in range(cols):
            grid.setColumnStretch(c, 1)

    def set_cell(
        self,
        i: int,
        image: np.ndarray | None,
        annotation: dict | None = None,
        dot_centres: np.ndarray | None = None,
    ) -> None:
        view = self._views[i]
        view.set_image(image)
        view.set_annotation(annotation)
        view.set_dot_centres(dot_centres)

    def set_cell_status(self, i: int, text: str | None) -> None:
        self._views[i].set_status_text(text)

    def set_overlay(self, name: str, on: bool) -> None:
        for view in self._views:
            view.set_overlay(name, on)

    def set_quality_text(self, text: str | None) -> None:
        """Stamp the same quality HUD on every cell (§9: previews render at ``preview_ssaa``).

        A tiling has no HUD of its own, so without this a tab could only label the grid
        from the outside -- and the label would be lost the moment a cell is enlarged on
        its own.
        """
        for view in self._views:
            view.set_quality_text(text)

    def clear(self) -> None:
        for view in self._views:
            view.set_image(None)
            view.set_annotation(None)
            view.set_dot_centres(None)
            view.set_status_text(None)

    def count(self) -> int:
        return len(self._views)
