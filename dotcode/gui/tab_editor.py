"""Tab 1 -- character / dot-matrix editor (plan.md §9, Tab 1).

Left: a picker over every character the library defines (plus the usual candidates, drawn
dimmed when undefined) and an "add char" box whose ``class_id`` is assigned by
``core.library.add_char`` and only ever *displayed*. Centre: the shared
:class:`~dotcode.gui.widgets.matrix_grid.MatrixGrid` plus the two per-template fields that
are not style (``advance_cols``, ``row_offset``). Right: a
:class:`~dotcode.gui.widgets.forms.ModelForm` over ``RenderStyle`` that edits either the
project-wide style or a per-character ``PartialRenderStyle``. Bottom: eight randomized
renders of the selected character, served by the one shared preview worker.

No generation logic lives here (§9 rule 1): the strip is built by handing a throwaway
``Project`` copy -- one line, one escaped literal character -- to ``PreviewWorker``.

Two invariants worth stating because they are easy to break:

- **Re-roll advances an integer sample index**, shown in a spin box. There is no hidden RNG
  and no reseed; reproducibility is the product's contract (§9 rule 5).
- **An override contains only the fields that actually differ from the global style.** The
  partial is recomputed as a diff on every edit rather than accumulated, so it can never
  silently grow into a full copy of the merged style.

Grid edits are deliberately *not* project mutations: they stay in this tab until Save
writes them into ``ctx.lib``, so they cannot ride ``AppContext``'s debounce. The local
single-shot timer below exists only to schedule the strip request for that unsaved state at
the same 150 ms interval -- it never renders anything itself, and every real model mutation
still goes through ``ctx.touch_project()`` / ``ctx.touch_library()``.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

from pydantic import ValidationError
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from dotcode.core.library import add_char
from dotcode.core.models import (
    CharacterLibrary,
    CharTemplate,
    LineSpec,
    PartialRenderStyle,
    RenderStyle,
)

from .context import AppContext
from .preview_worker import PreviewCell, PreviewRequest, PreviewResult
from .widgets.forms import ModelForm
from .widgets.matrix_grid import MatrixGrid
from .widgets.preview import PreviewGrid

__all__ = ["EditorTab"]

_PREVIEW_KEY = "tab1.strip"
_STRIP_N = 8
_LOCAL_DEBOUNCE_MS = 150

# parse_pattern's metacharacters; a literal one of these has to reach it escaped or the
# single-character preview line would be read as a class/repetition instead of a glyph.
_PATTERN_META = "\\[]{}"

_CANDIDATE_CHARS = (
    string.digits + string.ascii_uppercase + string.ascii_lowercase + ":-./+#*"
)

_PICKER_COLUMNS = 10

_STYLE_LABELS = {
    "dot_diameter": "Nominal dot size",
    "dot_diameter_jitter": "Dot size jitter (min/max)",
    "pitch_x": "Pitch x",
    "pitch_y": "Pitch y",
    "pitch_jitter_x": "Pitch jitter x",
    "pitch_jitter_y": "Pitch jitter y",
    "dot_aspect": "Dot aspect",
    "dot_angle": "Dot angle",
    "dot_alpha_jitter": "Dot alpha jitter",
    "ink_gray_jitter": "Ink gray jitter",
}


def _escape_for_pattern(char: str) -> str:
    return "\\" + char if char in _PATTERN_META else char


@dataclass(frozen=True)
class _TemplateEdit:
    """The editable, non-style half of a ``CharTemplate``, as the widgets currently hold it.

    Comparing this against the library's template is how "unsaved" is *derived* rather than
    tracked with a flag that can drift out of step with the widgets.
    """

    rows: int
    cols: int
    grid: tuple[str, ...]
    advance_cols: float | None
    row_offset: float


class EditorTab(QWidget):
    """Character / dot-matrix editor (plan.md §9, Tab 1)."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ctx = ctx
        # Set while widgets are being repopulated from the model, so no handler writes back.
        self._loading = False
        self._char: str | None = None
        self._pending_edits: dict[str, _TemplateEdit] = {}
        self._picker_buttons: dict[str, QToolButton] = {}

        self._token = 0
        self._strip_base = 0
        self._deferred = False

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(_LOCAL_DEBOUNCE_MS)
        self._debounce.timeout.connect(self._render_now_or_defer)

        outer = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self._build_picker_panel())
        splitter.addWidget(self._build_centre_panel())
        splitter.addWidget(self._build_style_panel())
        splitter.setStretchFactor(1, 1)
        outer.addWidget(splitter, 1)
        outer.addWidget(self._build_strip_panel())

        ctx.projectChanged.connect(self._on_project_changed)
        ctx.libraryChanged.connect(self._on_library_changed)
        ctx.worker.cellReady.connect(self._on_cell_ready)
        ctx.worker.ready.connect(self._on_ready)

        self.refresh_from_project()

    # -- construction ---------------------------------------------------------------------

    def _build_picker_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Characters", panel))

        self._picker_host = QWidget(panel)
        self._picker_layout = QGridLayout(self._picker_host)
        self._picker_layout.setContentsMargins(2, 2, 2, 2)
        self._picker_layout.setSpacing(2)

        scroll = QScrollArea(panel)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._picker_host)
        layout.addWidget(scroll, 1)

        # The class id is assigned by core.library.add_char and shown, never edited (§9).
        self._class_id_label = QLabel("class_id: -", panel)
        layout.addWidget(self._class_id_label)

        add_row = QHBoxLayout()
        self._add_edit = QLineEdit(panel)
        self._add_edit.setMaxLength(1)
        self._add_edit.setPlaceholderText("char")
        add_row.addWidget(self._add_edit)
        add_button = QPushButton("Add char", panel)
        add_button.clicked.connect(self._on_add_char)
        add_row.addWidget(add_button)
        layout.addLayout(add_row)

        self._picker_status = QLabel("", panel)
        self._picker_status.setWordWrap(True)
        layout.addWidget(self._picker_status)
        return panel

    def _build_centre_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        self._grid = MatrixGrid(7, 5, controls=True, parent=panel)
        self._grid.changed.connect(self._on_editor_edited)
        layout.addWidget(self._grid, 1)

        template_box = QGroupBox("Template fields", panel)
        template_layout = QHBoxLayout(template_box)
        self._auto_advance = QCheckBox("auto advance", template_box)
        self._auto_advance.setToolTip(
            "Unchecked pins advance_cols; checked leaves it None so the engine derives it."
        )
        self._auto_advance.toggled.connect(self._on_auto_advance_toggled)
        template_layout.addWidget(self._auto_advance)
        template_layout.addWidget(QLabel("advance cols", template_box))
        self._advance_spin = QDoubleSpinBox(template_box)
        self._advance_spin.setDecimals(3)
        self._advance_spin.setRange(0.0, 999.0)
        self._advance_spin.setSingleStep(0.5)
        self._advance_spin.valueChanged.connect(lambda _v: self._on_editor_edited())
        template_layout.addWidget(self._advance_spin)
        template_layout.addWidget(QLabel("row offset", template_box))
        self._row_offset_spin = QDoubleSpinBox(template_box)
        self._row_offset_spin.setDecimals(3)
        self._row_offset_spin.setRange(-99.0, 99.0)
        self._row_offset_spin.setSingleStep(0.5)
        self._row_offset_spin.valueChanged.connect(lambda _v: self._on_editor_edited())
        template_layout.addWidget(self._row_offset_spin)
        template_layout.addStretch(1)
        layout.addWidget(template_box)

        save_row = QHBoxLayout()
        save_button = QPushButton("Save to library", panel)
        save_button.clicked.connect(self._on_save)
        save_row.addWidget(save_button)
        self._unsaved_label = QLabel("", panel)
        save_row.addWidget(self._unsaved_label, 1)
        layout.addLayout(save_row)
        return panel

    def _build_style_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        self._override_check = QCheckBox("override for this character", panel)
        self._override_check.setToolTip(
            "Unchecked: these controls edit the project-wide style.\n"
            "Checked: they write a PartialRenderStyle into project.style_overrides[char]."
        )
        self._override_check.toggled.connect(self._on_override_toggled)
        layout.addWidget(self._override_check)

        self._scope_label = QLabel("editing: global style", panel)
        self._scope_label.setWordWrap(True)
        layout.addWidget(self._scope_label)

        self._style_form = ModelForm(
            self._ctx.project.style, labels=_STYLE_LABELS, parent=panel
        )
        self._style_form.changed.connect(self._on_style_changed)
        scroll = QScrollArea(panel)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._style_form)
        layout.addWidget(scroll, 1)

        self._style_status = QLabel("", panel)
        self._style_status.setWordWrap(True)
        layout.addWidget(self._style_status)
        return panel

    def _build_strip_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        header = QHBoxLayout()
        header.addWidget(QLabel(f"Preview strip -- {_STRIP_N} randomized renders", panel))
        header.addWidget(QLabel("sample index", panel))
        self._index_spin = QSpinBox(panel)
        self._index_spin.setRange(0, 10**9 - _STRIP_N)
        self._index_spin.setSingleStep(_STRIP_N)
        self._index_spin.valueChanged.connect(lambda _v: self._render_now_or_defer())
        header.addWidget(self._index_spin)
        reroll = QPushButton("Re-roll", panel)
        reroll.setToolTip(
            f"Advances sample_index by {_STRIP_N}. Never reseeds -- the same index always "
            "renders the same sample."
        )
        reroll.clicked.connect(self._on_reroll)
        header.addWidget(reroll)
        # §9 rule 4: previews render at OutputSpec.preview_ssaa and must say so.
        self._quality_label = QLabel("", panel)
        header.addWidget(self._quality_label)
        self._strip_status = QLabel("", panel)
        header.addWidget(self._strip_status, 1)
        layout.addLayout(header)

        self._strip = PreviewGrid(1, _STRIP_N, panel)
        self._strip.setMinimumHeight(140)
        layout.addWidget(self._strip, 1)
        return panel

    # -- public API -----------------------------------------------------------------------

    def refresh_from_project(self) -> None:
        """Rebuild every control from ``ctx.project`` / ``ctx.lib`` without writing back."""
        self._stash_current_edits()  # a wholesale refresh must not drop unsaved grid edits
        self._rebuild_picker()
        if self._char is not None and self._char not in self._ctx.lib.templates:
            self._char = None
        if self._char is None:
            self._char = self._first_char()
        self._load_char_into_editor(self._char)
        self._render_now_or_defer()

    # -- picker ---------------------------------------------------------------------------

    def _first_char(self) -> str | None:
        templates = self._ctx.lib.templates
        if not templates:
            return None
        return min(templates.values(), key=lambda t: t.class_id).char

    def _rebuild_picker(self) -> None:
        while self._picker_layout.count():
            item = self._picker_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._picker_buttons.clear()

        defined = [
            tpl.char
            for tpl in sorted(self._ctx.lib.templates.values(), key=lambda t: t.class_id)
        ]
        undefined = [c for c in _CANDIDATE_CHARS if c not in self._ctx.lib.templates]

        for i, char in enumerate(defined + undefined):
            is_defined = char in self._ctx.lib.templates
            button = QToolButton(self._picker_host)
            button.setText(char)
            button.setCheckable(True)
            button.setAutoExclusive(False)
            button.setFixedSize(28, 28)
            if is_defined:
                tpl = self._ctx.lib.templates[char]
                button.setToolTip(f"{char!r}  class_id={tpl.class_id}  {tpl.rows}x{tpl.cols}")
            else:
                # Dimmed, but still clickable: clicking an undefined slot pre-fills "add char".
                button.setStyleSheet("color: rgb(150, 150, 150);")
                button.setToolTip(f"{char!r} is not in the library yet")
            button.clicked.connect(lambda _checked=False, c=char: self._on_picker_clicked(c))
            self._picker_layout.addWidget(button, i // _PICKER_COLUMNS, i % _PICKER_COLUMNS)
            self._picker_buttons[char] = button

        self._sync_picker_selection()

    def _sync_picker_selection(self) -> None:
        for char, button in self._picker_buttons.items():
            button.blockSignals(True)
            button.setChecked(char == self._char)
            button.blockSignals(False)

    def _on_picker_clicked(self, char: str) -> None:
        if char not in self._ctx.lib.templates:
            self._add_edit.setText(char)
            self._picker_status.setText(f"{char!r} is undefined -- press Add char to create it")
            self._sync_picker_selection()
            return
        self._picker_status.setText("")
        if char == self._char:
            self._sync_picker_selection()
            return
        self._select_char(char)

    def _on_add_char(self) -> None:
        char = self._add_edit.text()
        if len(char) != 1:
            self._picker_status.setText("enter exactly one character to add")
            return
        if char in self._ctx.lib.templates:
            self._picker_status.setText(f"{char!r} already exists -- selecting it")
            self._select_char(char)
            return
        rows, cols = self._grid.dims()
        try:
            tpl = add_char(self._ctx.lib, char, rows, cols, ["0" * cols for _ in range(rows)])
        except (ValueError, ValidationError) as exc:  # never let it raise out of a Qt slot
            self._picker_status.setText(f"add failed: {exc}")
            return
        self._picker_status.setText(f"added {char!r} as class_id {tpl.class_id}")
        self._add_edit.clear()
        self._ctx.touch_library()
        self._select_char(char)

    # -- editor state ---------------------------------------------------------------------

    def _editor_state(self) -> _TemplateEdit:
        rows, cols = self._grid.dims()
        return _TemplateEdit(
            rows=rows,
            cols=cols,
            grid=tuple(self._grid.grid()),
            advance_cols=None if self._auto_advance.isChecked() else self._advance_spin.value(),
            row_offset=self._row_offset_spin.value(),
        )

    @staticmethod
    def _template_state(tpl: CharTemplate) -> _TemplateEdit:
        return _TemplateEdit(
            rows=tpl.rows,
            cols=tpl.cols,
            grid=tuple(tpl.grid),
            advance_cols=tpl.advance_cols,
            row_offset=tpl.row_offset,
        )

    def _saved_state(self, char: str | None) -> _TemplateEdit | None:
        if char is None:
            return None
        tpl = self._ctx.lib.templates.get(char)
        return None if tpl is None else self._template_state(tpl)

    def _stash_current_edits(self) -> None:
        """Park unsaved widget state under the character it belongs to.

        Switching characters must not silently lose hand edits (§9): they are kept here and
        restored the next time that character is selected, until Save commits them.
        """
        char = self._char
        if char is None or char not in self._ctx.lib.templates:
            return
        state = self._editor_state()
        if state == self._saved_state(char):
            self._pending_edits.pop(char, None)
        else:
            self._pending_edits[char] = state

    def _select_char(self, char: str | None) -> None:
        self._stash_current_edits()
        self._char = char
        self._load_char_into_editor(char)
        self._render_now_or_defer()

    def _load_char_into_editor(self, char: str | None) -> None:
        previous = self._loading
        self._loading = True
        try:
            tpl = self._ctx.lib.templates.get(char) if char is not None else None
            self._class_id_label.setText(
                "class_id: -" if tpl is None else f"class_id: {tpl.class_id}  (not editable)"
            )
            state = self._pending_edits.get(char) if char is not None else None
            if state is None and tpl is not None:
                state = self._template_state(tpl)
            if state is None:
                state = _TemplateEdit(7, 5, tuple("0" * 5 for _ in range(7)), None, 0.0)

            self._grid.set_grid(state.rows, state.cols, list(state.grid))
            self._auto_advance.setChecked(state.advance_cols is None)
            self._advance_spin.setEnabled(state.advance_cols is not None)
            self._advance_spin.setValue(
                float(state.cols) if state.advance_cols is None else state.advance_cols
            )
            self._row_offset_spin.setValue(state.row_offset)

            self._load_style_into_form(char)
            self._sync_picker_selection()
            self._update_unsaved_label()
        finally:
            self._loading = previous

    def _update_unsaved_label(self) -> None:
        pending = dict(self._pending_edits)
        char = self._char
        if char is not None and char in self._ctx.lib.templates:
            if self._editor_state() != self._saved_state(char):
                pending[char] = self._editor_state()
            else:
                pending.pop(char, None)
        if pending:
            chars = "".join(sorted(pending))
            self._unsaved_label.setText(f"unsaved grid edits: {chars} (press Save to library)")
        else:
            self._unsaved_label.setText("")

    def _on_editor_edited(self) -> None:
        if self._loading:
            return
        self._update_unsaved_label()
        # Unsaved template state is tab-local, so it cannot ride AppContext's debounce.
        self._debounce.start()

    def _on_auto_advance_toggled(self, checked: bool) -> None:
        self._advance_spin.setEnabled(not checked)
        self._on_editor_edited()

    def _on_save(self) -> None:
        char = self._char
        if char is None:
            self._picker_status.setText("no character selected")
            return
        tpl = self._ctx.lib.templates.get(char)
        if tpl is None:
            self._picker_status.setText(f"{char!r} is no longer in the library")
            return
        state = self._editor_state()
        try:
            # model_copy(update=...) skips validators, so re-validate the whole template:
            # rows/cols/grid must stay consistent (CharTemplate._check_grid).
            updated = CharTemplate.model_validate(
                {
                    **tpl.model_dump(),
                    "rows": state.rows,
                    "cols": state.cols,
                    "grid": list(state.grid),
                    "advance_cols": state.advance_cols,
                    "row_offset": state.row_offset,
                }
            )
        except ValidationError as exc:
            self._picker_status.setText(f"save failed: {exc.errors()[0]['msg']}")
            return
        self._ctx.lib.templates[char] = updated
        self._pending_edits.pop(char, None)
        self._picker_status.setText(f"saved {char!r} to the in-memory library")
        # File persistence is the main window's job (project save / Export library).
        self._ctx.touch_library()

    # -- style ------------------------------------------------------------------------------

    def _load_style_into_form(self, char: str | None) -> None:
        partial = self._ctx.project.style_overrides.get(char) if char is not None else None
        self._override_check.blockSignals(True)
        self._override_check.setChecked(partial is not None)
        self._override_check.setEnabled(char is not None)
        self._override_check.blockSignals(False)
        self._style_form.set_value(self._ctx.project.style.merge(partial))
        self._update_scope_label()

    def _update_scope_label(self) -> None:
        if self._char is not None and self._override_check.isChecked():
            self._scope_label.setText(f"editing: override for {self._char!r}")
        else:
            self._scope_label.setText("editing: global style (all characters)")

    def _override_diff(self, edited: RenderStyle) -> PartialRenderStyle:
        """Only the fields that genuinely differ from the global style stay non-``None``.

        Recomputed as a diff on every edit rather than accumulated, so an override can never
        drift into a full copy of the merged style (§9).
        """
        base = self._ctx.project.style
        data = {
            name: getattr(edited, name)
            for name in RenderStyle.model_fields
            if getattr(edited, name) != getattr(base, name)
        }
        return PartialRenderStyle(**data)

    def _on_override_toggled(self, checked: bool) -> None:
        if self._loading:
            return
        char = self._char
        if char is None:
            return
        if checked:
            try:
                partial = self._override_diff(self._current_style())
            except ValidationError as exc:
                self._style_status.setText(str(exc.errors()[0]["msg"]))
                return
            self._ctx.project.style_overrides[char] = partial
        else:
            self._ctx.project.style_overrides.pop(char, None)
            self._style_form.set_value(self._ctx.project.style)
        self._update_scope_label()
        self._style_status.setText("")
        self._ctx.touch_project()

    def _current_style(self) -> RenderStyle:
        value = self._style_form.value()
        assert isinstance(value, RenderStyle)
        return value

    def _on_style_changed(self) -> None:
        if self._loading:
            return
        try:
            style = self._current_style()
        except ValidationError as exc:
            self._style_status.setText(f"invalid style: {exc.errors()[0]['msg']}")
            return
        self._style_status.setText("")
        char = self._char
        if char is not None and self._override_check.isChecked():
            self._ctx.project.style_overrides[char] = self._override_diff(style)
        else:
            self._ctx.project.style = style
        self._ctx.touch_project()

    # -- preview strip -------------------------------------------------------------------

    def _on_reroll(self) -> None:
        # Advance the visible integer index -- never a hidden RNG, never a reseed (§9 rule 5).
        self._index_spin.setValue(self._index_spin.value() + _STRIP_N)

    def _on_project_changed(self) -> None:
        self._quality_label.setText(
            f"preview quality (SSAA {self._ctx.project.output.preview_ssaa})"
        )
        # The style form is deliberately *not* repopulated here: this signal is most often
        # this tab's own edit coming back 150 ms later, and re-setting a spin box under a
        # user who is still typing into it reformats the text mid-keystroke. Wholesale
        # project replacement arrives through refresh_from_project() instead.
        self._render_now_or_defer()

    def _on_library_changed(self) -> None:
        self._rebuild_picker()
        if self._char is not None and self._char in self._ctx.lib.templates:
            self._sync_picker_selection()
            self._update_unsaved_label()
            self._render_now_or_defer()
            return
        self._select_char(self._first_char())

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        if self._deferred:
            self._request_strip()

    def _render_now_or_defer(self) -> None:
        """Only the visible tab renders; a hidden one records that it owes a render."""
        if not self.isVisible():
            self._deferred = True
            return
        self._request_strip()

    def _preview_library(self, char: str) -> CharacterLibrary:
        """A library copy carrying this tab's unsaved edits, so the strip previews what you
        are drawing rather than what was last saved. Never mutates ``ctx.lib``."""
        lib = self._ctx.lib.model_copy(deep=True)
        state = self._editor_state() if char == self._char else self._pending_edits.get(char)
        if state is None:
            return lib
        tpl = lib.templates[char]
        lib.templates[char] = CharTemplate.model_validate(
            {
                **tpl.model_dump(),
                "rows": state.rows,
                "cols": state.cols,
                "grid": list(state.grid),
                "advance_cols": state.advance_cols,
                "row_offset": state.row_offset,
            }
        )
        return lib

    def _request_strip(self) -> None:
        self._deferred = False
        self._quality_label.setText(
            f"preview quality (SSAA {self._ctx.project.output.preview_ssaa})"
        )
        char = self._char
        if char is None or char not in self._ctx.lib.templates:
            self._ctx.worker.cancel(_PREVIEW_KEY)
            self._strip.clear()
            self._strip_status.setText("no character selected")
            return
        try:
            lib = self._preview_library(char)
        except ValidationError as exc:
            self._strip_status.setText(f"invalid template: {exc.errors()[0]['msg']}")
            return

        project = self._ctx.project.model_copy(deep=True)
        project.layout.lines = [
            LineSpec(source="pattern", pattern=_escape_for_pattern(char), align="left")
        ]
        base = self._index_spin.value()
        self._strip_base = base
        self._strip_status.setText("rendering...")
        self._token = self._ctx.worker.request(
            PreviewRequest(
                key=_PREVIEW_KEY,
                project=project,
                lib=lib,
                indices=tuple(range(base, base + _STRIP_N)),
            )
        )

    def _on_cell_ready(self, ident: tuple[str, int], cell: PreviewCell) -> None:
        key, token = ident
        if key != _PREVIEW_KEY or token != self._token:
            return  # a stale result from a superseded request
        slot = cell.index - self._strip_base
        if not 0 <= slot < self._strip.count():
            return
        self._strip.set_cell(slot, cell.image, cell.annotation)
        self._strip.set_cell_status(slot, cell.error if cell.error else f"#{cell.index}")

    def _on_ready(self, result: PreviewResult) -> None:
        if result.key != _PREVIEW_KEY or result.token != self._token:
            return
        errors = [c.error for c in result.cells if c.error]
        if errors:
            self._strip_status.setText(errors[0])
        elif result.cancelled:
            self._strip_status.setText("superseded")
        else:
            self._strip_status.setText("")
