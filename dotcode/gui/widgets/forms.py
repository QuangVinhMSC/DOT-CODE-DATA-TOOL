"""Generic pydantic-model -> Qt form widgets (plan.md §9).

Two families of widget live here:

- ``RangeWidget`` / ``IntRangeWidget`` render ``core.models.Range`` / ``IntRange`` as a pair
  of spin boxes that can never be pushed past each other (min <= max always holds), plus a
  uniform/normal combo box for ``Range``.
- ``ModelForm`` builds a ``QFormLayout`` by introspecting ``type(model).model_fields`` and
  dispatching on the field's annotation. Anything it cannot render (``list``, ``dict``, or an
  unrecognised type) is skipped and recorded in ``self.skipped`` rather than raised -- callers
  decide whether an incomplete form is acceptable.

No generation logic lives here (§9 rule 1): this module only edits pydantic models in memory.
"""

from __future__ import annotations

import types
import typing
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QSpinBox,
    QWidget,
)

from dotcode.core.models import IntRange, Range

__all__ = ["RangeWidget", "IntRangeWidget", "ModelForm"]

_PROB_BOUNDS = (0.0, 1.0)
_PROB_STEP = 0.01
_PROB_DECIMALS = 2

_DEFAULT_FLOAT_BOUNDS = (-1e6, 1e6)
_DEFAULT_INT_BOUNDS = (-(10**9), 10**9)


def _label_for(name: str) -> str:
    """``dot_diameter_jitter`` -> ``Dot diameter jitter``."""
    text = name.replace("_", " ")
    return text[:1].upper() + text[1:] if text else text


def _is_prob_field(name: str, owner: type[BaseModel] | None = None) -> bool:
    """True for a 0..1 probability control.

    Two ways to qualify: the field is named ``*_prob``, or it lives in one of the
    ``*Probs`` per-effect models (``InkAugProbs``/``ImageAugProbs``), whose fields are all
    probabilities but carry the effect's name (``dilate``, ``gaussian_blur``) rather than a
    ``_prob`` suffix -- the suffix sits one level up, on the ``each_prob`` field holding them.
    """
    if name.endswith("_prob"):
        return True
    return owner is not None and owner.__name__.endswith("Probs")


class RangeWidget(QWidget):
    """min/max double spin boxes + a uniform/normal combo, over ``models.Range``."""

    changed = Signal()

    def __init__(
        self,
        value: Range,
        *,
        decimals: int = 3,
        step: float = 0.05,
        bounds: tuple[float, float] = _DEFAULT_FLOAT_BOUNDS,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        lo, hi = bounds

        self._min = QDoubleSpinBox(self)
        self._min.setDecimals(decimals)
        self._min.setSingleStep(step)
        self._min.setRange(lo, hi)

        self._max = QDoubleSpinBox(self)
        self._max.setDecimals(decimals)
        self._max.setSingleStep(step)
        self._max.setRange(lo, hi)

        self._dist = QComboBox(self)
        self._dist.addItems(["uniform", "normal"])

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._min)
        layout.addWidget(self._max)
        layout.addWidget(self._dist)

        self.set_value(value)

        self._min.valueChanged.connect(self._on_min_changed)
        self._max.valueChanged.connect(self._on_max_changed)
        self._dist.currentIndexChanged.connect(lambda _i: self.changed.emit())

    def _on_min_changed(self, v: float) -> None:
        # min may never exceed max -- push max up instead of rejecting the edit.
        if v > self._max.value():
            self._max.blockSignals(True)
            self._max.setValue(v)
            self._max.blockSignals(False)
        self.changed.emit()

    def _on_max_changed(self, v: float) -> None:
        if v < self._min.value():
            self._min.blockSignals(True)
            self._min.setValue(v)
            self._min.blockSignals(False)
        self.changed.emit()

    def value(self) -> Range:
        return Range(min=self._min.value(), max=self._max.value(), dist=self._dist.currentText())

    def set_value(self, r: Range) -> None:
        for w in (self._min, self._max, self._dist):
            w.blockSignals(True)
        try:
            self._min.setValue(r.min)
            self._max.setValue(r.max)
            self._dist.setCurrentText(r.dist)
        finally:
            for w in (self._min, self._max, self._dist):
                w.blockSignals(False)


class IntRangeWidget(QWidget):
    """min/max integer spin boxes over ``models.IntRange``. No dist combo -- ints are uniform."""

    changed = Signal()

    def __init__(
        self,
        value: IntRange,
        *,
        bounds: tuple[int, int] = _DEFAULT_INT_BOUNDS,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        lo, hi = bounds

        self._min = QSpinBox(self)
        self._min.setRange(lo, hi)

        self._max = QSpinBox(self)
        self._max.setRange(lo, hi)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._min)
        layout.addWidget(self._max)

        self.set_value(value)

        self._min.valueChanged.connect(self._on_min_changed)
        self._max.valueChanged.connect(self._on_max_changed)

    def _on_min_changed(self, v: int) -> None:
        if v > self._max.value():
            self._max.blockSignals(True)
            self._max.setValue(v)
            self._max.blockSignals(False)
        self.changed.emit()

    def _on_max_changed(self, v: int) -> None:
        if v < self._min.value():
            self._min.blockSignals(True)
            self._min.setValue(v)
            self._min.blockSignals(False)
        self.changed.emit()

    def value(self) -> IntRange:
        return IntRange(min=self._min.value(), max=self._max.value())

    def set_value(self, r: IntRange) -> None:
        for w in (self._min, self._max):
            w.blockSignals(True)
        try:
            self._min.setValue(r.min)
            self._max.setValue(r.max)
        finally:
            for w in (self._min, self._max):
                w.blockSignals(False)


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    """Strip a ``X | None`` / ``Optional[X]`` union down to ``X``, reporting whether it was optional."""
    origin = get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return annotation, False


class ModelForm(QWidget):
    """A ``QFormLayout`` built by introspecting ``type(model).model_fields``.

    Field-type dispatch (via ``get_origin``/``get_args`` on the annotation, never string
    matching): bool -> QCheckBox, int -> QSpinBox, float -> QDoubleSpinBox, str -> QLineEdit,
    ``str | None`` -> QLineEdit (empty text == None), ``Literal[...]`` -> QComboBox,
    ``Range``/``Range | None`` -> RangeWidget, ``IntRange``/``IntRange | None`` ->
    IntRangeWidget, ``tuple[int, int]`` -> two QSpinBoxes, nested ``BaseModel`` -> nested
    ``ModelForm`` in a titled QGroupBox. Everything else (``list``, ``dict``, unrecognised) is
    skipped and recorded in ``self.skipped``.
    """

    changed = Signal()

    def __init__(
        self,
        model: BaseModel,
        *,
        exclude: frozenset[str] = frozenset(),
        labels: dict[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._model_type = type(model)
        self._labels = labels or {}
        self.skipped: list[str] = []
        # path -> (getter, setter) for value()/set_value(); path -> widget for widget_for().
        self._getters: dict[str, Any] = {}
        self._setters: dict[str, Any] = {}
        self._widgets: dict[str, QWidget] = {}

        self._form = QFormLayout(self)

        for name, field_info in self._model_type.model_fields.items():
            if name in exclude:
                continue
            self._build_field(name, field_info.annotation, getattr(model, name))

        self.set_value(model)

    # -- field construction ------------------------------------------------------------

    def _label(self, name: str) -> str:
        return self._labels.get(name, _label_for(name))

    def _build_field(self, name: str, annotation: Any, current: Any) -> None:
        inner, optional = _unwrap_optional(annotation)
        origin = get_origin(inner)

        if inner is bool:
            self._build_bool(name, current)
        elif inner is int:
            self._build_int(name, current)
        elif inner is float:
            self._build_float(name, current)
        elif inner is str:
            self._build_str(name, current, optional=optional)
        elif origin is Literal:
            self._build_literal(name, inner, current)
        elif isinstance(inner, type) and issubclass(inner, Range):
            self._build_range(name, current, optional=optional)
        elif isinstance(inner, type) and issubclass(inner, IntRange):
            self._build_int_range(name, current, optional=optional)
        elif origin is tuple and get_args(inner) == (int, int):
            self._build_int_pair(name, current)
        elif isinstance(inner, type) and issubclass(inner, BaseModel):
            self._build_nested(name, inner, current)
        else:
            self.skipped.append(name)

    def _add_row(self, name: str, widget: QWidget, label: str | None = None) -> None:
        self._form.addRow(label if label is not None else self._label(name), widget)
        self._widgets[name] = widget

    @staticmethod
    def _set_blocked(widget: QWidget, setter: Any, value: Any) -> None:
        """Call ``setter(value)`` with ``widget``'s signals blocked, so ``set_value`` never
        triggers ``changed`` (§9 rule: only user edits fire it)."""
        widget.blockSignals(True)
        try:
            setter(value)
        finally:
            widget.blockSignals(False)

    def _build_bool(self, name: str, current: bool) -> None:
        w = QCheckBox(self)
        w.toggled.connect(lambda _v: self.changed.emit())
        self._add_row(name, w)
        self._getters[name] = lambda: w.isChecked()
        self._setters[name] = lambda v: self._set_blocked(w, w.setChecked, bool(v))

    def _build_int(self, name: str, current: int) -> None:
        w = QSpinBox(self)
        w.setRange(*_DEFAULT_INT_BOUNDS)
        w.valueChanged.connect(lambda _v: self.changed.emit())
        self._add_row(name, w)
        self._getters[name] = lambda: w.value()
        self._setters[name] = lambda v: self._set_blocked(w, w.setValue, int(v))

    def _build_float(self, name: str, current: float) -> None:
        w = QDoubleSpinBox(self)
        if _is_prob_field(name, self._model_type):
            w.setRange(*_PROB_BOUNDS)
            w.setSingleStep(_PROB_STEP)
            w.setDecimals(_PROB_DECIMALS)
        else:
            w.setRange(*_DEFAULT_FLOAT_BOUNDS)
            w.setSingleStep(0.05)
            w.setDecimals(3)
        w.valueChanged.connect(lambda _v: self.changed.emit())
        self._add_row(name, w)
        self._getters[name] = lambda: w.value()
        self._setters[name] = lambda v: self._set_blocked(w, w.setValue, float(v))

    def _build_str(self, name: str, current: str | None, *, optional: bool) -> None:
        w = QLineEdit(self)
        w.textChanged.connect(lambda _v: self.changed.emit())
        self._add_row(name, w)
        if optional:
            self._getters[name] = lambda: (w.text() or None)
            self._setters[name] = lambda v: self._set_blocked(
                w, w.setText, v if v is not None else ""
            )
        else:
            self._getters[name] = lambda: w.text()
            self._setters[name] = lambda v: self._set_blocked(w, w.setText, v or "")

    def _build_literal(self, name: str, inner: Any, current: Any) -> None:
        options = get_args(inner)
        w = QComboBox(self)
        for opt in options:
            w.addItem(str(opt), opt)
        w.currentIndexChanged.connect(lambda _i: self.changed.emit())
        self._add_row(name, w)
        self._getters[name] = lambda: w.currentData()

        def _setter(v: Any) -> None:
            idx = w.findData(v)
            if idx < 0:
                idx = w.findText(str(v))
            self._set_blocked(w, w.setCurrentIndex, max(idx, 0))

        self._setters[name] = _setter

    def _range_bounds(self, name: str) -> tuple[tuple[float, float], float, int]:
        if _is_prob_field(name, self._model_type):
            return _PROB_BOUNDS, _PROB_STEP, _PROB_DECIMALS
        return _DEFAULT_FLOAT_BOUNDS, 0.05, 3

    def _build_range(self, name: str, current: Range | None, *, optional: bool) -> None:
        bounds, step, decimals = self._range_bounds(name)
        default = current if current is not None else Range(min=0.0, max=0.0)
        w = RangeWidget(default, decimals=decimals, step=step, bounds=bounds, parent=self)
        w.changed.connect(self.changed.emit)
        if optional:
            self._wire_optional(name, w, default)
        else:
            self._add_row(name, w)
            self._getters[name] = lambda: w.value()
            self._setters[name] = lambda v: w.set_value(v if v is not None else default)
        self._register_nested_widgets(name, w)

    def _build_int_range(self, name: str, current: IntRange | None, *, optional: bool) -> None:
        default = current if current is not None else IntRange(min=0, max=0)
        w = IntRangeWidget(default, bounds=_DEFAULT_INT_BOUNDS, parent=self)
        w.changed.connect(self.changed.emit)
        if optional:
            self._wire_optional(name, w, default)
        else:
            self._add_row(name, w)
            self._getters[name] = lambda: w.value()
            self._setters[name] = lambda v: w.set_value(v if v is not None else default)
        self._register_nested_widgets(name, w)

    def _wire_optional(self, name: str, w: RangeWidget | IntRangeWidget, default: Any) -> None:
        """Gate a Range/IntRange widget behind an "enabled" checkbox so an ``X | None`` field
        can genuinely round-trip to ``None`` -- a bare RangeWidget has no way to represent
        "unset", and §9's round-trip contract (e.g. ``BackgroundSpec.arc_hint``) requires one.
        Unchecked shows the model's default range, disabled, per the field spec's wording.
        """
        checkbox = QCheckBox(self)
        checkbox.setText("set")
        container = QWidget(self)
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(checkbox)
        layout.addWidget(w)
        self._form.addRow(self._label(name), container)
        self._widgets[name] = w

        checkbox.setChecked(False)
        w.setEnabled(False)

        def _on_toggle(checked: bool) -> None:
            w.setEnabled(checked)
            self.changed.emit()

        checkbox.toggled.connect(_on_toggle)

        self._getters[name] = lambda: (w.value() if checkbox.isChecked() else None)

        def _setter(v: Any) -> None:
            is_set = v is not None
            self._set_blocked(checkbox, checkbox.setChecked, is_set)
            w.setEnabled(is_set)
            w.set_value(v if v is not None else default)

        self._setters[name] = _setter

    def _build_int_pair(self, name: str, current: tuple[int, int]) -> None:
        a = QSpinBox(self)
        a.setRange(*_DEFAULT_INT_BOUNDS)
        b = QSpinBox(self)
        b.setRange(*_DEFAULT_INT_BOUNDS)
        a.valueChanged.connect(lambda _v: self.changed.emit())
        b.valueChanged.connect(lambda _v: self.changed.emit())

        container = QWidget(self)
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(a)
        layout.addWidget(b)
        self._add_row(name, container)
        self._widgets[f"{name}.0"] = a
        self._widgets[f"{name}.1"] = b

        self._getters[name] = lambda: (a.value(), b.value())

        def _setter(v: tuple[int, int]) -> None:
            for w, val in ((a, v[0]), (b, v[1])):
                w.blockSignals(True)
                w.setValue(int(val))
                w.blockSignals(False)

        self._setters[name] = _setter

    def _build_nested(self, name: str, inner_type: type[BaseModel], current: BaseModel) -> None:
        box = QGroupBox(self._label(name), self)
        box_layout = QFormLayout(box)
        box_layout.setContentsMargins(4, 4, 4, 4)
        nested = ModelForm(current, parent=box)
        # Reparent the nested form's own layout content into the group box by embedding the
        # whole nested widget rather than flattening its rows -- keeps widget_for() paths simple
        # and avoids fighting the nested QFormLayout's ownership of its rows.
        box_layout.addRow(nested)
        self._form.addRow(box)
        self._widgets[name] = nested
        self.skipped.extend(f"{name}.{p}" for p in nested.skipped)

        nested.changed.connect(self.changed.emit)
        self._getters[name] = lambda: nested.value()
        self._setters[name] = lambda v: nested.set_value(v)
        self._register_nested_widgets(name, nested)

    def _register_nested_widgets(self, prefix: str, nested: QWidget) -> None:
        inner_widgets = getattr(nested, "_widgets", None)
        if not isinstance(inner_widgets, dict):
            return
        for sub_path, sub_widget in inner_widgets.items():
            self._widgets[f"{prefix}.{sub_path}"] = sub_widget

    # -- public API ---------------------------------------------------------------------

    def value(self) -> BaseModel:
        """Re-validate: rendered fields are pulled from widgets, skipped fields come from the
        last-known model state via ``model_dump()``, and the merged dict is re-validated so
        cross-field validators on the model still run.
        """
        merged = self._base_dump.copy() if hasattr(self, "_base_dump") else {}
        for name, getter in self._getters.items():
            v = getter()
            merged[name] = v.model_dump() if isinstance(v, BaseModel) else v
        return self._model_type.model_validate(merged)

    def set_value(self, model: BaseModel) -> None:
        """Repopulate every widget from ``model`` with signals blocked (never emits ``changed``)."""
        self._base_dump = model.model_dump()
        for name, setter in self._setters.items():
            setter(getattr(model, name))

    def widget_for(self, path: str) -> QWidget | None:
        return self._widgets.get(path)
