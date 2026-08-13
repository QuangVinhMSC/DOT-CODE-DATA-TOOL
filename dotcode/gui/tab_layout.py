"""Tab 2 -- code layout & defect generator (plan.md §9, Tab 2).

The line list on the left owns ``LayoutSpec.lines`` (``ModelForm`` skips ``list`` fields, so
that field is excluded from the spacing form explicitly). Everything else is a
:class:`~dotcode.gui.widgets.forms.ModelForm` over the schema: spacing over ``LayoutSpec``,
defects over ``DefectSpec``.

**The C6 detach rule is the load-bearing part of this tab.** A ``LineSpec`` is discriminated
on ``source``: ``"pattern"`` requires ``pattern`` and forbids ``slots``, ``"slots"`` the
reverse -- the two can never both be populated. So hand-editing any slot cannot "also" keep
the pattern: this tab parses the pattern into concrete slots, moves the typed text to
``pattern_hint``, rebuilds the line as ``source="slots"`` and shows a *visible* "detached
from pattern" indicator. "Re-apply pattern" is the only way back, and because it throws away
hand edits it asks for confirmation first (the one modal this tab is allowed).

The preview exists to make the Revision-3 invariant observable: the defect controls change
the ink, the semantic character quads do not move. That only reads if the *same* sample is
re-rendered, so no edit ever touches the sample index -- only the explicit re-roll does
(§9 rule 5).
"""

from __future__ import annotations

from pydantic import ValidationError
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from dotcode.core.layout import parse_pattern
from dotcode.core.models import DefectSpec, LayoutSpec, LineSpec, SlotSpec

from .context import AppContext
from .preview_worker import PreviewCell, PreviewRequest, PreviewResult
from .widgets.forms import ModelForm
from .widgets.preview import OVERLAY_NAMES, PreviewView

__all__ = ["LayoutTab"]

_PREVIEW_KEY = "tab2.preview"

_NEW_LINE_PATTERN = "ABC-1234"

_SLOT_COLUMNS = ("mode", "value", "charset")

_OVERLAY_LABELS = {
    "char_semantic": "semantic character quads",
    "char_visible": "visible polygons",
    "line": "line quads",
    "code": "code quad",
    "dots": "dot centres",
    "dropped": "below-threshold objects",
}

# Dot centres cost an extra read-out in the pipeline, so that overlay starts off; the two
# quad overlays that demonstrate the Revision-3 invariant start on.
_OVERLAY_DEFAULTS = {
    "char_semantic": True,
    "char_visible": False,
    "line": True,
    "code": True,
    "dots": False,
    "dropped": True,
}

_DEFECT_LABELS = {
    "missing": "Missing dots",
    "abnormal": "Abnormal dot size",
    "nozzle": "Nozzle band (print head, not a matrix row)",
    "displacement": "Dot displacement",
}


class LayoutTab(QWidget):
    """Code layout & defect generator (plan.md §9, Tab 2)."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ctx = ctx
        # Set while widgets are being repopulated from the model, so no handler writes back.
        self._loading = False
        self._line_index = 0
        self._token = 0
        self._deferred = False

        outer = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self._build_lines_panel())
        splitter.addWidget(self._build_params_panel())
        splitter.addWidget(self._build_preview_panel())
        splitter.setStretchFactor(2, 1)
        outer.addWidget(splitter, 1)

        ctx.projectChanged.connect(self._on_project_changed)
        ctx.worker.cellReady.connect(self._on_cell_ready)
        ctx.worker.ready.connect(self._on_ready)

        self.refresh_from_project()

    # -- construction ---------------------------------------------------------------------

    def _build_lines_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Lines", panel))
        self._line_list = QListWidget(panel)
        self._line_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._line_list.currentRowChanged.connect(self._on_line_selected)
        layout.addWidget(self._line_list, 1)

        buttons = QHBoxLayout()
        for text, slot in (
            ("Add", self._on_add_line),
            ("Remove", self._on_remove_line),
            ("Up", lambda: self._on_move_line(-1)),
            ("Down", lambda: self._on_move_line(+1)),
        ):
            button = QPushButton(text, panel)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        layout.addLayout(buttons)

        line_box = QGroupBox("Selected line", panel)
        line_layout = QVBoxLayout(line_box)

        pattern_row = QHBoxLayout()
        pattern_row.addWidget(QLabel("pattern", line_box))
        self._pattern_edit = QLineEdit(line_box)
        self._pattern_edit.setPlaceholderText("[A-Z]{3}-[0-9]{5}")
        self._pattern_edit.textEdited.connect(self._on_pattern_edited)
        pattern_row.addWidget(self._pattern_edit, 1)
        pattern_row.addWidget(QLabel("align", line_box))
        self._align_combo = QComboBox(line_box)
        self._align_combo.addItems(["left", "center", "right"])
        self._align_combo.currentTextChanged.connect(self._on_align_changed)
        pattern_row.addWidget(self._align_combo)
        line_layout.addLayout(pattern_row)

        detach_row = QHBoxLayout()
        self._detach_label = QLabel("", line_box)
        self._detach_label.setStyleSheet("color: rgb(200, 90, 30); font-weight: bold;")
        detach_row.addWidget(self._detach_label, 1)
        self._reapply_button = QPushButton("Re-apply pattern", line_box)
        self._reapply_button.setToolTip(
            "Re-parse pattern_hint into pattern and discard the hand-edited slots."
        )
        self._reapply_button.clicked.connect(lambda: self.reapply_pattern())
        detach_row.addWidget(self._reapply_button)
        line_layout.addLayout(detach_row)

        self._parse_status = QLabel("", line_box)
        self._parse_status.setWordWrap(True)
        line_layout.addWidget(self._parse_status)

        self._slot_table = QTableWidget(0, len(_SLOT_COLUMNS), line_box)
        self._slot_table.setHorizontalHeaderLabels(list(_SLOT_COLUMNS))
        self._slot_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self._slot_table.verticalHeader().setDefaultSectionSize(24)
        line_layout.addWidget(self._slot_table, 1)

        layout.addWidget(line_box, 2)
        return panel

    def _build_params_panel(self) -> QWidget:
        host = QWidget(self)
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)

        spacing_box = QGroupBox("Spacing & baseline", host)
        spacing_layout = QVBoxLayout(spacing_box)
        self._spacing_form = ModelForm(
            self._ctx.project.layout, exclude=frozenset({"lines"}), parent=spacing_box
        )
        self._spacing_form.changed.connect(self._on_spacing_changed)
        spacing_layout.addWidget(self._spacing_form)
        spacing_layout.addWidget(
            QLabel("per-line alignment lives on the selected line, above", spacing_box)
        )
        layout.addWidget(spacing_box)

        defect_box = QGroupBox("Defects (printing, before any camera effect)", host)
        defect_layout = QVBoxLayout(defect_box)
        self._defect_form = ModelForm(
            self._ctx.project.defects, labels=_DEFECT_LABELS, parent=defect_box
        )
        self._defect_form.changed.connect(self._on_defects_changed)
        defect_layout.addWidget(self._defect_form)

        cluster_row = QHBoxLayout()
        cluster_row.addWidget(QLabel("missing dot clustering", defect_box))
        self._cluster_slider = QSlider(Qt.Orientation.Horizontal, defect_box)
        self._cluster_slider.setRange(0, 100)
        self._cluster_slider.valueChanged.connect(self._on_cluster_slider)
        cluster_row.addWidget(self._cluster_slider, 1)
        defect_layout.addLayout(cluster_row)

        self._defect_status = QLabel("", defect_box)
        self._defect_status.setWordWrap(True)
        defect_layout.addWidget(self._defect_status)
        layout.addWidget(defect_box)
        layout.addStretch(1)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(host)
        return scroll

    def _build_preview_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        self._preview = PreviewView(panel)
        layout.addWidget(self._preview, 1)

        overlay_box = QGroupBox("Overlays", panel)
        overlay_layout = QVBoxLayout(overlay_box)
        self._overlay_checks: dict[str, QCheckBox] = {}
        for name in OVERLAY_NAMES:
            check = QCheckBox(_OVERLAY_LABELS.get(name, name), overlay_box)
            check.setChecked(_OVERLAY_DEFAULTS.get(name, True))
            check.toggled.connect(lambda on, n=name: self._on_overlay_toggled(n, on))
            overlay_layout.addWidget(check)
            self._overlay_checks[name] = check
            self._preview.set_overlay(name, check.isChecked())
        layout.addWidget(overlay_box)

        index_row = QHBoxLayout()
        index_row.addWidget(QLabel("sample index", panel))
        self._index_spin = QSpinBox(panel)
        self._index_spin.setRange(0, 10**9)
        self._index_spin.valueChanged.connect(lambda _v: self._render_now_or_defer())
        index_row.addWidget(self._index_spin)
        reroll = QPushButton("Re-roll", panel)
        reroll.setToolTip(
            "Advances sample_index by 1. Defect edits deliberately keep the same index, so "
            "the semantic boxes can be seen holding still while the ink degrades."
        )
        reroll.clicked.connect(self._on_reroll)
        index_row.addWidget(reroll)
        index_row.addStretch(1)
        layout.addLayout(index_row)

        self._preview_status = QLabel("", panel)
        self._preview_status.setWordWrap(True)
        layout.addWidget(self._preview_status)
        return panel

    # -- public API -----------------------------------------------------------------------

    def refresh_from_project(self) -> None:
        """Rebuild every control from ``ctx.project`` without writing back."""
        previous = self._loading
        self._loading = True
        try:
            self._spacing_form.set_value(self._ctx.project.layout)
            self._defect_form.set_value(self._ctx.project.defects)
            self._rebuild_line_list()
            self._load_line()
            self._sync_defect_enablement()
            self._sync_cluster_slider()
        finally:
            self._loading = previous
        self._update_quality_text()
        self._render_now_or_defer()

    def reapply_pattern(self, *, confirm: bool = True) -> bool:
        """Flip a detached line back to ``source="pattern"``, discarding hand-edited slots.

        ``confirm=False`` is the seam for scripted/automated use -- the button always
        confirms first, because this discards work (§9), and rule 10 forbids a modal ever
        appearing in an unattended run.
        """
        line = self._current_line()
        if line is None or line.source != "slots":
            return False
        hint = line.pattern_hint
        if not hint:
            self._parse_status.setText("no pattern_hint on this line -- nothing to re-apply")
            return False
        try:
            parse_pattern(hint)
        except ValueError as exc:
            self._parse_status.setText(f"cannot re-apply: {exc}")
            return False
        if confirm:
            answer = QMessageBox.question(
                self,
                "Re-apply pattern",
                f"Discard the hand-edited slots on line {self._line_index + 1} and "
                f"re-apply the pattern {hint!r}?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False
        # pattern_hint is cleared with the slots: the hint only exists to describe a
        # detached line, and a stale one would misdescribe the next detach.
        self._ctx.project.layout.lines[self._line_index] = LineSpec(
            source="pattern", pattern=hint, align=line.align
        )
        self._ctx.touch_project()
        self._refresh_line_row()
        self._load_line()
        return True

    # -- line list ------------------------------------------------------------------------

    def _lines(self) -> list[LineSpec]:
        return self._ctx.project.layout.lines

    def _current_line(self) -> LineSpec | None:
        lines = self._lines()
        if 0 <= self._line_index < len(lines):
            return lines[self._line_index]
        return None

    @staticmethod
    def _line_label(index: int, line: LineSpec) -> str:
        if line.source == "pattern":
            return f"{index + 1}: {line.pattern!r}"
        hint = line.pattern_hint or "-"
        return f"{index + 1}: {len(line.slots or [])} slots (detached from {hint!r})"

    def _rebuild_line_list(self) -> None:
        previous = self._loading
        self._loading = True
        try:
            self._line_list.clear()
            lines = self._lines()
            for i, line in enumerate(lines):
                self._line_list.addItem(self._line_label(i, line))
            if lines:
                self._line_index = max(0, min(self._line_index, len(lines) - 1))
                self._line_list.setCurrentRow(self._line_index)
            else:
                self._line_index = 0
        finally:
            self._loading = previous

    def _refresh_line_row(self) -> None:
        line = self._current_line()
        item = self._line_list.item(self._line_index)
        if line is not None and item is not None:
            item.setText(self._line_label(self._line_index, line))

    def _on_line_selected(self, row: int) -> None:
        if self._loading or row < 0:
            return
        self._line_index = row
        self._load_line()

    def _on_add_line(self) -> None:
        self._lines().append(LineSpec(source="pattern", pattern=_NEW_LINE_PATTERN))
        self._line_index = len(self._lines()) - 1
        self._ctx.touch_project()
        self._rebuild_line_list()
        self._load_line()

    def _on_remove_line(self) -> None:
        lines = self._lines()
        if len(lines) <= 1:
            self._parse_status.setText("a layout needs at least one line")
            return
        if not 0 <= self._line_index < len(lines):
            return
        del lines[self._line_index]
        self._line_index = max(0, min(self._line_index, len(lines) - 1))
        self._ctx.touch_project()
        self._rebuild_line_list()
        self._load_line()

    def _on_move_line(self, delta: int) -> None:
        lines = self._lines()
        i = self._line_index
        j = i + delta
        if not (0 <= i < len(lines) and 0 <= j < len(lines)):
            return
        lines[i], lines[j] = lines[j], lines[i]
        self._line_index = j
        self._ctx.touch_project()
        self._rebuild_line_list()
        self._load_line()

    # -- selected line / slots -------------------------------------------------------------

    def _slots_for_line(self, line: LineSpec) -> list[SlotSpec] | None:
        """The slots a line resolves to, whether it holds a pattern or concrete slots."""
        if line.source == "slots":
            return list(line.slots or [])
        try:
            return parse_pattern(line.pattern or "")
        except ValueError as exc:
            self._parse_status.setText(f"pattern does not parse: {exc}")
            return None

    def _load_line(self) -> None:
        previous = self._loading
        self._loading = True
        try:
            line = self._current_line()
            if line is None:
                self._pattern_edit.setText("")
                self._pattern_edit.setEnabled(False)
                self._detach_label.setText("")
                self._reapply_button.setEnabled(False)
                self._slot_table.setRowCount(0)
                return
            self._pattern_edit.setEnabled(True)
            self._pattern_edit.setText(
                line.pattern if line.source == "pattern" else (line.pattern_hint or "")
            )
            self._align_combo.setCurrentText(line.align)
            self._update_detach_indicator(line)
            slots = self._slots_for_line(line)
            if slots is not None:
                self._parse_status.setText(f"{len(slots)} slot(s)")
                self._rebuild_slot_table(slots)
        finally:
            self._loading = previous

    def _update_detach_indicator(self, line: LineSpec | None = None) -> None:
        line = line if line is not None else self._current_line()
        detached = line is not None and line.source == "slots"
        self._detach_label.setText("detached from pattern" if detached else "")
        self._reapply_button.setEnabled(bool(detached and line is not None and line.pattern_hint))

    def _rebuild_slot_table(self, slots: list[SlotSpec]) -> None:
        previous = self._loading
        self._loading = True
        try:
            self._slot_table.setRowCount(len(slots))
            for row, slot in enumerate(slots):
                mode = QComboBox(self._slot_table)
                mode.addItems(["fixed", "random"])
                mode.setCurrentText(slot.mode)
                mode.currentTextChanged.connect(
                    lambda text, r=row: self._on_slot_mode_changed(r, text)
                )
                self._slot_table.setCellWidget(row, 0, mode)

                value = QLineEdit(slot.value, self._slot_table)
                value.setMaxLength(1)
                value.textEdited.connect(lambda text, r=row: self._edit_slot(r, value=text))
                self._slot_table.setCellWidget(row, 1, value)

                charset = QLineEdit(slot.charset, self._slot_table)
                charset.textEdited.connect(lambda text, r=row: self._edit_slot(r, charset=text))
                self._slot_table.setCellWidget(row, 2, charset)
        finally:
            self._loading = previous

    def _on_slot_mode_changed(self, row: int, mode: str) -> None:
        if self._loading:
            return
        line = self._current_line()
        if line is None:
            return
        slots = self._slots_for_line(line)
        if slots is None or not 0 <= row < len(slots):
            return
        updates: dict[str, object] = {"mode": mode}
        if mode == "random" and not slots[row].charset:
            # resolve_text raises on a random slot with an empty charset, so seed one from
            # the literal the slot used to be rather than writing a model that cannot render.
            seed = slots[row].value or "0123456789"
            updates["charset"] = seed
            widget = self._slot_table.cellWidget(row, 2)
            if isinstance(widget, QLineEdit):
                widget.blockSignals(True)
                widget.setText(seed)
                widget.blockSignals(False)
        self._edit_slot(row, **updates)

    def _edit_slot(self, row: int, **updates: object) -> None:
        """Apply one slot edit -- and, by C6, detach the line from its pattern.

        A ``LineSpec`` forbids ``pattern`` and ``slots`` together, so there is no state in
        which a hand edit could coexist with the typed pattern: the pattern is parsed into
        the slots it described, the text is preserved as ``pattern_hint``, and the line is
        rebuilt as ``source="slots"``.
        """
        if self._loading:
            return
        line = self._current_line()
        if line is None:
            return
        slots = self._slots_for_line(line)
        if slots is None or not 0 <= row < len(slots):
            return
        slots = [s.model_copy(deep=True) for s in slots]
        try:
            # model_copy(update=...) skips validators; re-validate so a bad mode/charset
            # surfaces here instead of at render time.
            slots[row] = SlotSpec.model_validate({**slots[row].model_dump(), **updates})
            new_line = LineSpec(
                source="slots",
                slots=slots,
                pattern_hint=line.pattern_hint if line.source == "slots" else line.pattern,
                align=line.align,
            )
        except ValidationError as exc:
            self._parse_status.setText(f"invalid slot: {exc.errors()[0]['msg']}")
            return
        self._lines()[self._line_index] = new_line
        self._ctx.touch_project()
        self._parse_status.setText(f"{len(slots)} slot(s)")
        self._update_detach_indicator(new_line)
        self._refresh_line_row()

    def _on_pattern_edited(self, text: str) -> None:
        if self._loading:
            return
        line = self._current_line()
        if line is None:
            return
        if line.source == "slots":
            # Detached: the field edits the hint that "re-apply" will re-parse. Writing
            # `pattern` here would violate the one-source rule.
            line.pattern_hint = text or None
            self._update_detach_indicator(line)
            self._refresh_line_row()
            self._ctx.touch_project()
            return
        try:
            slots = parse_pattern(text)
        except ValueError as exc:
            # Half-typed patterns are normal; keep the last valid one in the model rather
            # than pushing an unrenderable project through the worker on every keystroke.
            self._parse_status.setText(f"not applied: {exc}")
            return
        line.pattern = text
        self._parse_status.setText(f"{len(slots)} slot(s)")
        self._rebuild_slot_table(slots)
        self._refresh_line_row()
        self._ctx.touch_project()

    def _on_align_changed(self, align: str) -> None:
        if self._loading:
            return
        line = self._current_line()
        if line is None or line.align == align:
            return
        line.align = align  # type: ignore[assignment]  # combo only offers the Literal values
        self._ctx.touch_project()

    # -- spacing / defects -------------------------------------------------------------------

    def _on_spacing_changed(self) -> None:
        if self._loading:
            return
        try:
            spec = self._spacing_form.value()
        except ValidationError as exc:
            self._defect_status.setText(f"invalid spacing: {exc.errors()[0]['msg']}")
            return
        assert isinstance(spec, LayoutSpec)
        # ModelForm.value() rebuilds excluded fields from the dump taken at set_value time,
        # so `lines` must be re-attached from the live model or a spacing edit would
        # resurrect the line list as it was when this form was last populated.
        self._ctx.project.layout = spec.model_copy(update={"lines": self._lines()})
        self._defect_status.setText("")
        self._ctx.touch_project()

    def _on_defects_changed(self) -> None:
        if self._loading:
            return
        try:
            spec = self._defect_form.value()
        except ValidationError as exc:
            self._defect_status.setText(f"invalid defects: {exc.errors()[0]['msg']}")
            return
        assert isinstance(spec, DefectSpec)
        self._ctx.project.defects = spec
        self._defect_status.setText("")
        self._sync_defect_enablement()
        self._sync_cluster_slider()
        self._ctx.touch_project()

    def _sync_defect_enablement(self) -> None:
        """Grey out the branch a count|percent switch is not using, so the live one is obvious."""
        defects = self._ctx.project.defects
        for group, spec in (("missing", defects.missing), ("abnormal", defects.abnormal)):
            for field, mode in ((f"{group}.count", "count"), (f"{group}.percent", "percent")):
                widget = self._defect_form.widget_for(field)
                if widget is not None:
                    widget.setEnabled(spec.enabled and spec.mode == mode)
        self._cluster_slider.setEnabled(defects.missing.enabled)

    def _cluster_spin(self) -> QDoubleSpinBox | None:
        widget = self._defect_form.widget_for("missing.clustering")
        return widget if isinstance(widget, QDoubleSpinBox) else None

    def _sync_cluster_slider(self) -> None:
        self._cluster_slider.blockSignals(True)
        self._cluster_slider.setValue(
            int(round(self._ctx.project.defects.missing.clustering * 100))
        )
        self._cluster_slider.blockSignals(False)

    def _on_cluster_slider(self, value: int) -> None:
        if self._loading:
            return
        spin = self._cluster_spin()
        if spin is None:
            return
        # Drive the form's own widget so the model write goes through one path only.
        spin.setValue(value / 100.0)

    # -- preview -----------------------------------------------------------------------------

    def _on_overlay_toggled(self, name: str, on: bool) -> None:
        self._preview.set_overlay(name, on)
        if name == "dots":
            # Dot centres are only carried through the pipeline when asked for.
            self._render_now_or_defer()

    def _on_reroll(self) -> None:
        self._index_spin.setValue(self._index_spin.value() + 1)

    def _update_quality_text(self) -> None:
        # §9 rule 4: previews render at OutputSpec.preview_ssaa and must say so, because a
        # different SSAA means the preview is not pixel-identical to batch output.
        self._preview.set_quality_text(
            f"preview quality (SSAA {self._ctx.project.output.preview_ssaa})"
        )

    def _on_project_changed(self) -> None:
        # The forms are not repopulated here: this signal is usually this tab's own edit
        # arriving 150 ms later, and re-setting a spin box under a user still typing into it
        # reformats the text mid-keystroke. Wholesale replacement comes via
        # refresh_from_project().
        self._update_quality_text()
        self._render_now_or_defer()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        if self._deferred:
            self._request_preview()

    def _render_now_or_defer(self) -> None:
        """Only the visible tab renders; a hidden one records that it owes a render."""
        if not self.isVisible():
            self._deferred = True
            return
        self._request_preview()

    def _request_preview(self) -> None:
        self._deferred = False
        self._update_quality_text()
        self._preview_status.setText("rendering...")
        self._token = self._ctx.worker.request(
            PreviewRequest(
                key=_PREVIEW_KEY,
                project=self._ctx.project,  # the worker deep-copies before it renders
                lib=self._ctx.lib,
                indices=(self._index_spin.value(),),
                want_dots=self._overlay_checks["dots"].isChecked(),
            )
        )

    def _on_cell_ready(self, ident: tuple[str, int], cell: PreviewCell) -> None:
        key, token = ident
        if key != _PREVIEW_KEY or token != self._token:
            return  # a stale result from a superseded request
        if cell.error:
            self._preview.set_image(None)
            self._preview.set_status_text(cell.error)
            return
        self._preview.set_status_text(None)
        self._preview.set_image(cell.image)
        self._preview.set_annotation(cell.annotation)
        self._preview.set_dot_centres(cell.dot_centres)

    def _on_ready(self, result: PreviewResult) -> None:
        if result.key != _PREVIEW_KEY or result.token != self._token:
            return
        errors = [c.error for c in result.cells if c.error]
        if errors:
            self._preview_status.setText(errors[0])
        elif result.cancelled:
            self._preview_status.setText("superseded")
        else:
            self._preview_status.setText(f"sample #{self._index_spin.value()}")
