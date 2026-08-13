"""Text -> laid-out dots + nominal geometry (plan.md §2.3, §4.1, §4.2).

This is the glyph -> code frame boundary of the §4.0 ledger. ``lay_out`` walks a pen across
each line turning ``CharTemplate``s into :class:`~dotcode.core.dots.Dot` lists (via
``dots.instantiate_char``), applies per-character rotation jitter about each character's own
centre, aligns each line against the widest line's content width, then translates the whole
layout so the code bounding box sits at ``(0, 0)``. It ends by calling
``polygons.build_nominal`` exactly once, on the complete pre-defect dot set, so the returned
:class:`~dotcode.core.types.Layout` already carries semantic (``nominal_quad``) geometry for
every character, line and the code.

Two RNG streams are threaded through, deliberately kept separate (plan.md §4.9):
``rng_layout`` draws spacing/baseline/rotation jitter, ``rng_style`` draws dot-level jitter
(diameter, aspect, alpha, gray, per-dot pitch wobble). A change to one must never reshuffle
draws from the other.
"""

from __future__ import annotations

import numpy as np
from numpy.random import Generator

from . import polygons
from .dots import Dot, dots_bbox, instantiate_char
from .models import (
    AnnotationSpec,
    CharacterLibrary,
    LayoutSpec,
    PartialRenderStyle,
    RenderStyle,
    SlotSpec,
)
from .types import CharInstance, CodeInstance, Layout, LineInstance

__all__ = ["parse_pattern", "resolve_text", "lay_out"]


# ----------------------------------------------------------------------------------------
# Pattern mini-language (plan.md §2.3)
# ----------------------------------------------------------------------------------------


def _expand_class(body: str) -> str:
    """Expand a ``[...]`` character-class body into its literal characters.

    **`-` escaping rule (C6):** ``-`` is a literal when it is the first or last character of
    the class body (``A-Z-`` -> range then literal, ``-0-9`` -> literal then range); anywhere
    else it is the range operator. ``\\-`` is an explicit literal anywhere.
    """
    chars: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        c = body[i]
        if c == "\\" and i + 1 < n:
            chars.append(body[i + 1])
            i += 2
            continue
        if c == "-" and (i == 0 or i == n - 1):
            chars.append("-")
            i += 1
            continue
        if i + 1 < n and body[i + 1] == "-" and (i + 1) != n - 1:
            lo, hi = c, body[i + 2]
            if ord(lo) > ord(hi):
                raise ValueError(
                    f"parse_pattern: invalid character class range '{lo}-{hi}' (lo > hi)"
                )
            chars.extend(chr(o) for o in range(ord(lo), ord(hi) + 1))
            i += 3
            continue
        chars.append(c)
        i += 1
    return "".join(chars)


def parse_pattern(pattern: str) -> list[SlotSpec]:
    """Parse the layout pattern mini-language into a flat list of per-character slots.

    Supports literals, ``[A-Z0-9:-]`` character classes and ``{n}`` repetition of the
    immediately preceding literal or class. Outside a class, ``-`` is always a literal.
    ``\\`` escapes the next character as a literal anywhere.
    """
    slots: list[SlotSpec] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 >= n:
                raise ValueError(
                    f"parse_pattern: dangling escape at end of pattern {pattern!r}"
                )
            unit = SlotSpec(mode="fixed", value=pattern[i + 1])
            i += 2
        elif ch == "[":
            close = pattern.find("]", i + 1)
            if close == -1:
                raise ValueError(f"parse_pattern: unterminated '[' in pattern {pattern!r}")
            body = pattern[i + 1 : close]
            charset = _expand_class(body)
            if not charset:
                raise ValueError(f"parse_pattern: empty character class in pattern {pattern!r}")
            unit = SlotSpec(mode="random", charset=charset)
            i = close + 1
        elif ch == "]":
            raise ValueError(f"parse_pattern: unmatched ']' in pattern {pattern!r}")
        elif ch == "{":
            raise ValueError(
                f"parse_pattern: '{{' with no preceding literal or class in pattern {pattern!r}"
            )
        else:
            unit = SlotSpec(mode="fixed", value=ch)
            i += 1

        count = 1
        if i < n and pattern[i] == "{":
            close = pattern.find("}", i + 1)
            if close == -1:
                raise ValueError(f"parse_pattern: unterminated '{{' in pattern {pattern!r}")
            count_str = pattern[i + 1 : close]
            if not count_str.isdigit():
                raise ValueError(
                    f"parse_pattern: invalid repetition count {count_str!r} in pattern {pattern!r}"
                )
            count = int(count_str)
            i = close + 1

        slots.extend(unit.model_copy(deep=True) for _ in range(count))

    return slots


# ----------------------------------------------------------------------------------------
# Slots -> concrete text (plan.md §4.2)
# ----------------------------------------------------------------------------------------


def resolve_text(layout: LayoutSpec, rng_text: Generator) -> list[str]:
    """Resolve every line's slots to a concrete string, honouring ``SlotSpec.weights``.

    A ``mode="random"`` slot with ``weights`` set draws from ``weights`` (its keys are the
    population, its values the -- possibly unnormalised -- relative probabilities);
    otherwise it draws uniformly from ``charset``. ``mode="fixed"`` slots never touch
    ``rng_text`` -- only genuine randomness advances the stream.
    """
    lines_out: list[str] = []
    for line_spec in layout.lines:
        slots = parse_pattern(line_spec.pattern) if line_spec.source == "pattern" else line_spec.slots
        chars: list[str] = []
        for slot in slots:
            if slot.mode == "fixed":
                chars.append(slot.value)
                continue
            if slot.weights:
                population = list(slot.weights.keys())
                w = np.array([slot.weights[k] for k in population], dtype=np.float64)
                total = float(w.sum())
                if total <= 0.0:
                    raise ValueError("resolve_text: slot weights must sum to a positive value")
                idx = int(rng_text.choice(len(population), p=w / total))
                chars.append(population[idx])
            else:
                if not slot.charset:
                    raise ValueError("resolve_text: random slot has an empty charset")
                idx = int(rng_text.integers(0, len(slot.charset)))
                chars.append(slot.charset[idx])
        lines_out.append("".join(chars))
    return lines_out


# ----------------------------------------------------------------------------------------
# Layout (plan.md §4.2)
# ----------------------------------------------------------------------------------------


def _rotate_char_dots(char_dots: list[Dot], angle_deg: float) -> None:
    """Rotate ``char_dots`` in place, rigidly, about their own extent centre."""
    x0, y0, x1, y1 = dots_bbox(char_dots)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    for d in char_dots:
        dx, dy = d.x - cx, d.y - cy
        d.x = cx + dx * cos_a - dy * sin_a
        d.y = cy + dx * sin_a + dy * cos_a
        d.angle = d.angle + angle_deg


def lay_out(
    text_lines: list[str],
    lib: CharacterLibrary,
    style: RenderStyle,
    overrides: dict[str, PartialRenderStyle],
    layout: LayoutSpec,
    rng_style: Generator,
    rng_layout: Generator,
    annotation: AnnotationSpec | None = None,
) -> Layout:
    """Lay out ``text_lines`` and return a :class:`Layout` with nominal geometry populated.

    Pen walk per line: ``x += advance + char_spacing + sample(char_spacing_jitter)``.
    Line ``k`` baseline ``= k * (line_spacing + sample(line_spacing_jitter))``, plus
    ``sample(char_baseline_jitter)`` per character. Per-char rotation jitter rotates that
    char's dots about its own centre. Each line is then aligned against the widest line's
    *content* width (the tight extent of its own dots, not the raw pen position, which
    sidesteps any ambiguity from the trailing spacing draw after a line's last character).
    Finally the whole layout is translated so the code bbox min sits at ``(0, 0)`` -- the
    glyph -> code frame boundary, and the reason ``GeometricSpec`` owns no translation (C3).

    ``annotation`` is not part of the plan.md §4.2 positional signature (all 7 documented
    parameters retain their meaning and order); it is an added trailing keyword, defaulting
    to ``AnnotationSpec()``, so ``polygons.build_nominal`` -- which the plan requires
    ``lay_out`` to call -- honours a project's configured char/line/code padding when the
    caller supplies one. See the implementation report for why this was necessary.
    """
    if len(text_lines) != len(layout.lines):
        raise ValueError(
            f"lay_out: {len(text_lines)} text line(s) but layout.lines describes "
            f"{len(layout.lines)} line spec(s)"
        )
    spec = annotation if annotation is not None else AnnotationSpec()

    all_dots: list[Dot] = []
    line_records: list[tuple[int, str, list[tuple[int, str, int, list[Dot]]]]] = []
    next_char_id = 0

    # Pass 1: instantiate every character's dots (pen walk, baseline_mode, rotation jitter).
    for line_idx, (text, line_spec) in enumerate(zip(text_lines, layout.lines)):
        for ch in text:
            if ch not in lib.templates:
                raise KeyError(f"lay_out: character {ch!r} not found in library {lib.name!r}")
        tpls = [lib.templates[ch] for ch in text]
        max_rows = max((t.rows for t in tpls), default=0)
        line_baseline_y = line_idx * (
            layout.line_spacing + layout.line_spacing_jitter.sample(rng_layout)
        )

        pen_x = 0.0
        per_char: list[tuple[int, str, int, list[Dot]]] = []
        for slot_idx, (ch, tpl) in enumerate(zip(text, tpls)):
            style_i = style.merge(overrides.get(ch))
            row_shift = (
                (max_rows - tpl.rows) / 2.0 if layout.baseline_mode == "center" else 0.0
            )
            char_baseline_y = (
                line_baseline_y
                + row_shift * style_i.pitch_y
                + layout.char_baseline_jitter.sample(rng_layout)
            )
            char_id = next_char_id
            next_char_id += 1
            char_dots, advance = instantiate_char(
                tpl, style_i, rng_style, pen_x, char_baseline_y, char_id=char_id
            )
            rot = layout.char_rotation_jitter.sample(rng_layout)
            if char_dots and rot != 0.0:
                _rotate_char_dots(char_dots, rot)
            per_char.append((char_id, ch, slot_idx, char_dots))
            all_dots.extend(char_dots)
            pen_x += advance + layout.char_spacing + layout.char_spacing_jitter.sample(rng_layout)

        line_records.append((line_idx, text, per_char))

    # Pass 2: per-line alignment against the widest line's own content (dot-extent) width.
    contents = []
    for _, _, per_char in line_records:
        line_dots = [d for (_, _, _, cd) in per_char for d in cd]
        lx0, _, lx1, _ = dots_bbox(line_dots)
        contents.append((lx0, (lx1 - lx0) if line_dots else 0.0))
    max_width = max((w for _, w in contents), default=0.0)

    for (line_idx, text, per_char), (lx0, width) in zip(line_records, contents):
        align = layout.lines[line_idx].align
        if align == "left":
            adj = 0.0
        elif align == "center":
            adj = (max_width - width) / 2.0
        else:  # "right"
            adj = max_width - width
        offset = adj - lx0
        if offset != 0.0:
            for _, _, _, cd in per_char:
                for d in cd:
                    d.x += offset

    # Pass 3: build CharInstance / LineInstance / CodeInstance with placeholder geometry.
    # A character with zero ON cells is not emitted at all (plan.md §4.3).
    chars: list[CharInstance] = []
    line_instances: list[LineInstance] = []
    for line_idx, text, per_char in line_records:
        char_ids_for_line: list[int] = []
        for char_id, ch, slot_idx, char_dots in per_char:
            if not char_dots:
                continue
            tpl = lib.templates[ch]
            chars.append(
                CharInstance(
                    id=char_id,
                    char=ch,
                    class_id=tpl.class_id,
                    line_id=line_idx,
                    slot=slot_idx,
                    geometry=polygons.new_char_geometry(),
                    total_dots=len(char_dots),
                )
            )
            char_ids_for_line.append(char_id)
        line_instances.append(
            LineInstance(
                line_id=line_idx,
                text=text,
                char_ids=char_ids_for_line,
                geometry=polygons.new_group_geometry(),
            )
        )

    code = CodeInstance(text=" ".join(text_lines), geometry=polygons.new_group_geometry())

    # Glyph -> code frame boundary: translate so the code bbox min sits at (0, 0).
    if all_dots:
        x0, y0, _, _ = dots_bbox(all_dots)
        if x0 != 0.0 or y0 != 0.0:
            for d in all_dots:
                d.x -= x0
                d.y -= y0

    polygons.build_nominal(all_dots, chars, line_instances, code, spec)

    result = Layout(dots=all_dots, chars=chars, lines=line_instances, code=code)
    result.refresh_dot_counts()
    return result
