"""Tab 3 -- data augmentation & transformation (plan.md §9).

Everything in this tab edits ``ctx.project`` in place and lets the 150 ms debounce in
:class:`~dotcode.gui.context.AppContext` decide when to re-render; no control renders
anything itself and no image is produced here -- the 3x3 grid is served entirely by the one
shared :class:`~dotcode.gui.preview_worker.PreviewWorker` under the key ``"tab3.grid"``.

Three things in this file exist for reasons that are not obvious from the code:

* **Nine samples, not one.** The point of an augmentation tab is the *distribution* a
  setting produces, and a single sample is a lucky draw. Nine consecutive sample indices
  from a visible, re-rollable offset show the spread -- and "re-roll" advances that offset,
  it never reseeds (§9 rule 5: reproducibility is the product, the GUI does not get to
  leak a hidden RNG into it).

* **Validation is explicit.** Pydantic does not re-run ``Project``'s model validators on
  attribute assignment, so a widget edit is committed by re-validating a whole candidate
  ``Project`` first (:meth:`AugmentTab._commit`). That is what catches "flips + the ocr
  exporter" and the ``min_visibility``/``ocr_min_*`` ordering rule at the moment the user
  moves the control, instead of at batch time. A rejected edit reverts the widgets and
  reports the message inline -- never a dialog, never an exception out of a Qt slot.

* **Previews are gated on visibility.** The worker renders one job at a time, so a nine
  cell grid left running in a background tab would sit in front of the active tab's single
  cell preview. The grid therefore renders only while this tab is actually shown and
  cancels its key on hide, re-requesting whatever it missed on the next show.
"""

from __future__ import annotations

from pydantic import BaseModel, ValidationError
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from dotcode.core.models import AnnotationSpec, Project

from .context import AppContext
from .preview_worker import PreviewCell, PreviewRequest, PreviewResult
from .widgets.forms import ModelForm
from .widgets.preview import OVERLAY_NAMES, PreviewGrid, PreviewView

__all__ = ["AugmentTab"]

#: Coalescing key for this tab's grid. One key for the whole 3x3 job, so a newer request
#: supersedes the older one wholesale rather than interleaving two generations of cells.
_PREVIEW_KEY = "tab3.grid"
_GRID_ROWS = 3
_GRID_COLS = 3
_GRID_CELLS = _GRID_ROWS * _GRID_COLS

#: Overlay defaults for *this* tab. ``dropped`` is on because the annotation group is
#: precisely about which objects fall under a visibility threshold -- drawn muted with
#: their ratio, the threshold's effect is visible rather than inferred (§9). ``dots`` is
#: off by default only because nine grids of dot crosses is unreadable at cell size; the
#: samples are always rendered with dot centres so toggling it is instant.
_DEFAULT_OVERLAYS: dict[str, bool] = {
    "char_semantic": True,
    "char_visible": True,
    "line": True,
    "code": True,
    "dots": False,
    "dropped": True,
}

_SLIDER_STEPS = 1000


class _Collapsible(QWidget):
    """A titled section that collapses to its header.

    Not a checkable ``QGroupBox``: that idiom overloads "checked" to mean *enabled* and
    greys the contents out, which would read as "this augmentation is disabled" -- exactly
    the wrong message for a group the user merely folded away.
    """

    def __init__(
        self,
        title: str,
        *,
        description: str | None = None,
        expanded: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._button = QToolButton(self)
        self._button.setText(title)
        self._button.setCheckable(True)
        self._button.setChecked(expanded)
        self._button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self._content = QWidget(self)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(12, 2, 2, 6)
        self._content.setVisible(expanded)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)
        outer.addWidget(self._button)
        if description:
            note = QLabel(description, self)
            note.setWordWrap(True)
            note.setEnabled(False)  # a caption, not a control
            self._content_layout.addWidget(note)
        outer.addWidget(self._content)

        self._button.toggled.connect(self._on_toggled)
        self._sync_arrow(expanded)

    def _on_toggled(self, checked: bool) -> None:
        self._content.setVisible(checked)
        self._sync_arrow(checked)

    def _sync_arrow(self, expanded: bool) -> None:
        self._button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def add_widget(self, widget: QWidget) -> None:
        self._content_layout.addWidget(widget)


class _SliderRow(QWidget):
    """A 0..1 slider with a numeric read-out, for the ``min_visibility_*`` thresholds.

    A spin box would let the user type a value the ``Project`` validator rejects; the
    slider's own bounds make most of those states unreachable, and the ones that remain
    (``ocr_min_char_visibility < min_visibility_char``) are caught on commit.
    """

    changed = Signal()

    def __init__(
        self,
        value: float,
        *,
        minimum: float = 0.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setRange(int(round(minimum * _SLIDER_STEPS)), _SLIDER_STEPS)
        self._readout = QLabel(self)
        self._readout.setMinimumWidth(44)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._slider, 1)
        layout.addWidget(self._readout)

        self.set_value(value)
        self._slider.valueChanged.connect(self._on_slider)

    def _on_slider(self, raw: int) -> None:
        self._readout.setText(f"{raw / _SLIDER_STEPS:.3f}")
        self.changed.emit()

    def value(self) -> float:
        return self._slider.value() / _SLIDER_STEPS

    def set_value(self, value: float) -> None:
        raw = int(round(float(value) * _SLIDER_STEPS))
        self._slider.blockSignals(True)
        try:
            self._slider.setValue(raw)
        finally:
            self._slider.blockSignals(False)
        self._readout.setText(f"{self._slider.value() / _SLIDER_STEPS:.3f}")


class AugmentTab(QWidget):
    """Geometric / deformation / ink / image / background / annotation editing + 3x3 preview."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ctx = ctx

        # Guards ``refresh_from_project`` against its own widget writes: ModelForm.set_value
        # is already signal-blocked, but the hand-built annotation controls are not worth
        # trusting to that alone.
        self._refreshing = False

        self._token = 0
        self._cells: dict[int, PreviewCell] = {}
        self._stale = True

        self._forms: dict[str, ModelForm] = {}
        self._overlay_boxes: dict[str, QCheckBox] = {}

        self._build_ui()
        self._connect_context()
        self.refresh_from_project()

    # -- construction ---------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        panel = QWidget(scroll)
        self._panel_layout = QVBoxLayout(panel)
        self._panel_layout.setContentsMargins(4, 4, 4, 4)

        self._panel_layout.addWidget(
            self._model_group(
                "geometric",
                "Geometric",
                "Rigid / projective transform of the whole code, before it is placed on the "
                "substrate. No translation or uniform scale here -- placement owns those.",
            )
        )
        self._panel_layout.addWidget(
            self._model_group(
                "deform",
                "Deformation",
                "Non-rigid warps: arc, wave and elastic. Applied to dots and semantic "
                "geometry together, so labels follow the ink.",
            )
        )
        self._panel_layout.addWidget(
            self._model_group(
                "ink_aug",
                "Ink effects",
                "Applied to the print, before the substrate: these run on the ink alpha map "
                "and degrade the printed marks themselves.",
            )
        )
        self._panel_layout.addWidget(
            self._model_group(
                "image_aug",
                "Image effects",
                "Applied to the photograph: camera and channel effects that run after the "
                "code has been composited onto the background.",
            )
        )
        self._panel_layout.addWidget(self._background_group())
        self._panel_layout.addWidget(self._annotation_group())
        self._panel_layout.addStretch(1)

        scroll.setWidget(panel)

        self._status = QLabel(self)
        self._status.setWordWrap(True)
        self._status.setStyleSheet("color: #d05050;")

        left = QWidget(self)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(scroll, 1)
        left_layout.addWidget(self._status)
        left.setMinimumWidth(360)

        root.addWidget(left, 0)
        root.addWidget(self._preview_pane(), 1)

    def _model_group(self, field: str, title: str, description: str) -> QWidget:
        """A collapsible group whose body is a ``ModelForm`` over ``project.<field>``."""
        section = _Collapsible(title, description=description)
        form = ModelForm(getattr(self._ctx.project, field))
        form.changed.connect(lambda f=field: self._on_form_changed(f))
        self._forms[field] = form
        section.add_widget(form)
        return section

    def _background_group(self) -> QWidget:
        section = _Collapsible(
            "Background",
            description="The substrate the code is printed on, and where on it the code "
            "lands. Placement (position, scale) lives here, not in Geometric.",
        )
        form = ModelForm(self._ctx.project.background)
        form.changed.connect(lambda: self._on_form_changed("background"))
        self._forms["background"] = form
        section.add_widget(form)

        # The folder picker drives the form's own image_dir line edit rather than the model
        # directly, so there is still exactly one path from widgets to the project.
        browse = QPushButton("Choose image folder...", self)
        browse.clicked.connect(self._on_browse_image_dir)
        section.add_widget(browse)
        return section

    def _annotation_group(self) -> QWidget:
        section = _Collapsible(
            "Annotation",
            description="Visibility thresholds decide which objects survive into the "
            "labels. Objects below their threshold are drawn muted, with their ratio, by "
            "the 'dropped' overlay.",
        )
        box = QGroupBox(section)
        form = QFormLayout(box)

        self._ann_pads: dict[str, QDoubleSpinBox] = {}
        for name in ("char_pad", "line_pad", "code_pad"):
            spin = QDoubleSpinBox(box)
            spin.setRange(0.0, 100.0)
            spin.setSingleStep(0.5)
            spin.setDecimals(2)
            spin.valueChanged.connect(lambda _v: self._on_annotation_changed())
            self._ann_pads[name] = spin
            form.addRow(name.replace("_", " "), spin)

        self._ann_sliders: dict[str, _SliderRow] = {}
        for name, floor in (
            # min_visibility_char must stay in (0, 1]; the slider simply cannot reach 0.
            ("min_visibility_char", 0.001),
            ("min_visibility_line", 0.0),
            ("min_visibility_code", 0.0),
            ("ocr_min_line_visibility", 0.0),
            ("ocr_min_char_visibility", 0.0),
        ):
            row = _SliderRow(getattr(self._ctx.project.annotation, name), minimum=floor, parent=box)
            row.changed.connect(self._on_annotation_changed)
            self._ann_sliders[name] = row
            form.addRow(name.replace("_", " "), row)

        self._ann_policy = QComboBox(box)
        for option in ("reject", "min_area_rect"):
            self._ann_policy.addItem(option, option)
        self._ann_policy.currentIndexChanged.connect(lambda _i: self._on_annotation_changed())
        form.addRow("obb partial policy", self._ann_policy)

        self._ann_flags: dict[str, QCheckBox] = {}
        for name in ("record_dropped", "record_visible_dot_counts"):
            check = QCheckBox(box)
            check.toggled.connect(lambda _v: self._on_annotation_changed())
            self._ann_flags[name] = check
            form.addRow(name.replace("_", " "), check)

        section.add_widget(box)
        return section

    def _preview_pane(self) -> QWidget:
        pane = QWidget(self)
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("sample index offset", pane))
        self._offset_spin = QSpinBox(pane)
        self._offset_spin.setRange(0, 10**9 - _GRID_CELLS)
        self._offset_spin.setSingleStep(_GRID_CELLS)
        self._offset_spin.valueChanged.connect(self._on_offset_changed)
        controls.addWidget(self._offset_spin)

        reroll = QPushButton("Re-roll", pane)
        reroll.setToolTip(
            "Advance to the next nine sample indices. Never reseeds: the same "
            "(base_seed, sample_index) always renders the same sample."
        )
        reroll.clicked.connect(self._on_reroll)
        controls.addWidget(reroll)
        controls.addStretch(1)
        layout.addLayout(controls)

        # Each cell carries the short SSAA HUD (PreviewGrid.set_quality_text), but a HUD
        # sits inside a 200px tile and says nothing about *why* it matters. §9 wants the
        # disclosure visible, so the full sentence lives here as a real label as well.
        self._quality_label = QLabel(pane)
        self._quality_label.setWordWrap(True)
        layout.addWidget(self._quality_label)

        overlays = QHBoxLayout()
        overlays.addWidget(QLabel("overlays", pane))
        for name in OVERLAY_NAMES:
            check = QCheckBox(name, pane)
            check.setChecked(_DEFAULT_OVERLAYS.get(name, True))
            check.toggled.connect(lambda on, n=name: self._on_overlay_toggled(n, on))
            self._overlay_boxes[name] = check
            overlays.addWidget(check)
        overlays.addStretch(1)
        layout.addLayout(overlays)

        self._stack = QStackedWidget(pane)

        self._grid = PreviewGrid(_GRID_ROWS, _GRID_COLS, self._stack)
        self._grid.cellClicked.connect(self._on_cell_clicked)
        self._stack.addWidget(self._grid)

        detail = QWidget(self._stack)
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        back_row = QHBoxLayout()
        back = QPushButton("< Back to grid", detail)
        back.clicked.connect(lambda: self._stack.setCurrentIndex(0))
        back_row.addWidget(back)
        self._detail_label = QLabel(detail)
        back_row.addWidget(self._detail_label)
        back_row.addStretch(1)
        detail_layout.addLayout(back_row)
        self._detail_view = PreviewView(detail)
        detail_layout.addWidget(self._detail_view, 1)
        self._stack.addWidget(detail)

        layout.addWidget(self._stack, 1)

        for name, on in _DEFAULT_OVERLAYS.items():
            self._grid.set_overlay(name, on)
            self._detail_view.set_overlay(name, on)
        return pane

    def _connect_context(self) -> None:
        self._ctx.projectChanged.connect(self._invalidate_preview)
        self._ctx.libraryChanged.connect(self._invalidate_preview)
        self._ctx.worker.cellReady.connect(self._on_cell_ready)
        self._ctx.worker.ready.connect(self._on_result)

    # -- project -> widgets -----------------------------------------------------------------

    def refresh_from_project(self) -> None:
        """Rebuild every control from ``ctx.project`` without emitting ``changed``."""
        project = self._ctx.project
        self._refreshing = True
        try:
            for field, form in self._forms.items():
                form.set_value(getattr(project, field))

            ann = project.annotation
            for name, spin in self._ann_pads.items():
                spin.blockSignals(True)
                try:
                    spin.setValue(float(getattr(ann, name)))
                finally:
                    spin.blockSignals(False)
            for name, row in self._ann_sliders.items():
                row.set_value(float(getattr(ann, name)))
            self._ann_policy.blockSignals(True)
            try:
                index = self._ann_policy.findData(ann.obb_partial_policy)
                self._ann_policy.setCurrentIndex(max(index, 0))
            finally:
                self._ann_policy.blockSignals(False)
            for name, check in self._ann_flags.items():
                check.blockSignals(True)
                try:
                    check.setChecked(bool(getattr(ann, name)))
                finally:
                    check.blockSignals(False)
        finally:
            self._refreshing = False

        self._update_quality_label()
        self._invalidate_preview()

    def _update_quality_label(self) -> None:
        output = self._ctx.project.output
        text = (
            f"preview quality (SSAA {output.preview_ssaa}) -- batch output renders at "
            f"SSAA {output.ssaa}, so batch images are not pixel-identical to these even "
            f"at the same seed."
        )
        self._quality_label.setText(text)
        short = f"preview quality (SSAA {output.preview_ssaa})"
        self._grid.set_quality_text(short)
        self._detail_view.set_quality_text(short)

    # -- widgets -> project ------------------------------------------------------------------

    def _on_form_changed(self, field: str) -> None:
        if self._refreshing:
            return
        try:
            value = self._forms[field].value()
        except ValidationError as exc:
            self._reject(exc)
            return
        self._commit(field, value)

    def _on_annotation_changed(self) -> None:
        if self._refreshing:
            return
        data = self._ctx.project.annotation.model_dump()
        data.update({name: spin.value() for name, spin in self._ann_pads.items()})
        data.update({name: row.value() for name, row in self._ann_sliders.items()})
        data["obb_partial_policy"] = self._ann_policy.currentData()
        data.update({name: check.isChecked() for name, check in self._ann_flags.items()})
        try:
            spec = AnnotationSpec.model_validate(data)
        except ValidationError as exc:
            self._reject(exc)
            return
        self._commit("annotation", spec)

    def _commit(self, field: str, value: BaseModel) -> None:
        """Validate ``value`` in the context of the whole project, then write it in place.

        Pydantic does not re-run ``Project``'s cross-field validators on assignment, so the
        candidate project is what actually enforces §2's flip/ocr and visibility-ordering
        rules at edit time.
        """
        data = self._ctx.project.model_dump()
        data[field] = value.model_dump()
        try:
            candidate = Project.model_validate(data)
        except ValidationError as exc:
            self._reject(exc)
            return
        setattr(self._ctx.project, field, getattr(candidate, field))
        self._status.clear()
        if field == "annotation":
            # Thresholds change which objects are "dropped"; make sure that overlay is
            # legible while the user is dragging one.
            self._grid.set_overlay("dropped", self._overlay_boxes["dropped"].isChecked())
        self._ctx.touch_project()

    def _reject(self, exc: ValidationError) -> None:
        """Surface a rejected edit inline and put the widgets back. Never raises, never a dialog."""
        try:
            message = exc.errors()[0].get("msg", str(exc))
        except Exception:  # pragma: no cover - pydantic always gives at least one error
            message = str(exc)
        self._status.setText(f"rejected: {message}")
        self.refresh_from_project()

    def _on_browse_image_dir(self) -> None:
        widget = self._forms["background"].widget_for("image_dir")
        current = widget.text() if isinstance(widget, QLineEdit) else ""
        chosen = QFileDialog.getExistingDirectory(self, "Background image folder", current)
        if chosen and isinstance(widget, QLineEdit):
            widget.setText(chosen)  # emits the form's changed -> normal commit path

    # -- preview ------------------------------------------------------------------------------

    def _on_offset_changed(self, _value: int) -> None:
        self._invalidate_preview()

    def _on_reroll(self) -> None:
        # Re-roll == advance sample_index by one screenful. No reseed, no hidden RNG (§9).
        self._offset_spin.setValue(self._offset_spin.value() + _GRID_CELLS)

    def _invalidate_preview(self) -> None:
        """Mark the grid stale and re-request it if this tab is the one on screen."""
        self._stale = True
        if self.isVisible():
            self._request_preview()

    def _request_preview(self) -> None:
        offset = self._offset_spin.value()
        indices = tuple(offset + i for i in range(_GRID_CELLS))
        self._cells.clear()
        for i in range(self._grid.count()):
            self._grid.set_cell_status(i, "rendering...")
        # want_dots is always on: it is a pure read-out (no geometry, no extra render), so
        # paying for it once here makes the dots overlay toggle instantly.
        self._token = self._ctx.worker.request(
            PreviewRequest(
                key=_PREVIEW_KEY,
                project=self._ctx.project,
                lib=self._ctx.lib,
                indices=indices,
                want_dots=True,
            )
        )
        self._stale = False

    def _on_cell_ready(self, ident: object, cell: PreviewCell) -> None:
        key, token = ident  # type: ignore[misc]
        if key != _PREVIEW_KEY or token != self._token:
            return  # a superseded generation of this grid; drop it
        position = cell.index - self._offset_spin.value()
        if not 0 <= position < self._grid.count():
            return
        if cell.error is not None:
            self._grid.set_cell(position, None)
            self._grid.set_cell_status(position, f"error: {cell.error}")
            return
        self._cells[position] = cell
        self._grid.set_cell(position, cell.image, cell.annotation, cell.dot_centres)
        self._grid.set_cell_status(position, f"#{cell.index}")

    def _on_result(self, result: PreviewResult) -> None:
        if result.key != _PREVIEW_KEY or result.token != self._token:
            return
        if result.cancelled and self.isVisible() and self._stale:
            self._request_preview()

    def _on_cell_clicked(self, position: int) -> None:
        cell = self._cells.get(position)
        if cell is None or cell.image is None:
            return
        self._detail_view.set_image(cell.image)
        self._detail_view.set_annotation(cell.annotation)
        self._detail_view.set_dot_centres(cell.dot_centres)
        self._detail_label.setText(f"sample #{cell.index}")
        self._detail_view.fit()
        self._stack.setCurrentIndex(1)

    def _on_overlay_toggled(self, name: str, on: bool) -> None:
        # One overlay state, shared by the grid and the enlarged view.
        self._grid.set_overlay(name, on)
        self._detail_view.set_overlay(name, on)

    # -- Qt overrides ---------------------------------------------------------------------------

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        if self._stale:
            self._request_preview()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt override
        # Nine cells rendering in a hidden tab would sit in front of the visible tab's
        # preview in the single shared worker; give the queue back.
        self._ctx.worker.cancel(_PREVIEW_KEY)
        self._stale = True
        super().hideEvent(event)
