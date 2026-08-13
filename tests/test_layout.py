"""Tests for dotcode.core.layout (plan.md §2.3, §4.1, §4.2).

Expected values here are hand-derived from the plan's own formulas -- never by feeding the
pipeline's output back in as its own expectation.
"""

from __future__ import annotations

import numpy as np
import pytest

from dotcode.core.layout import lay_out, parse_pattern, resolve_text
from dotcode.core.library import load_library
from dotcode.core.models import (
    CharacterLibrary,
    CharTemplate,
    LayoutSpec,
    LineSpec,
    Range,
    RenderStyle,
    SlotSpec,
)
from dotcode.core.rng import sample_rngs

LIBRARY_PATH = "data/characters/default.json"


def _zero_style(**kw) -> RenderStyle:
    """A RenderStyle with every jitter range collapsed to a single deterministic value."""
    base = dict(
        dot_diameter=2.0,
        dot_diameter_jitter=Range(min=1.0, max=1.0),
        pitch_x=10.0,
        pitch_y=10.0,
        pitch_jitter_x=Range(min=0.0, max=0.0),
        pitch_jitter_y=Range(min=0.0, max=0.0),
        dot_aspect=Range(min=1.0, max=1.0),
        dot_angle=Range(min=0.0, max=0.0),
        dot_alpha_jitter=Range(min=1.0, max=1.0),
        ink_gray_jitter=Range(min=1.0, max=1.0),
    )
    base.update(kw)
    return RenderStyle(**base)


def _zero_layout(pattern: str, **kw) -> LayoutSpec:
    base = dict(
        lines=[LineSpec(source="pattern", pattern=pattern)],
        char_spacing=3.0,
        char_spacing_jitter=Range(min=0.0, max=0.0),
        line_spacing=20.0,
        line_spacing_jitter=Range(min=0.0, max=0.0),
        char_baseline_jitter=Range(min=0.0, max=0.0),
        char_rotation_jitter=Range(min=0.0, max=0.0),
        baseline_mode="top",
    )
    base.update(kw)
    return LayoutSpec(**base)


def _tiny_library() -> CharacterLibrary:
    """X is a single dot (1x1); Y is two dots side by side (1x2, rows == cols would be a
    coincidence we deliberately avoid -- 1 != 2)."""
    return CharacterLibrary(
        name="tiny",
        next_class_id=2,
        templates={
            "X": CharTemplate(char="X", class_id=0, rows=1, cols=1, grid=["1"]),
            "Y": CharTemplate(char="Y", class_id=1, rows=1, cols=2, grid=["11"]),
        },
    )


# ------------------------------------------------------------------------------------------
# parse_pattern
# ------------------------------------------------------------------------------------------


def test_parse_pattern_literals():
    slots = parse_pattern("AB9")
    assert [(s.mode, s.value) for s in slots] == [
        ("fixed", "A"),
        ("fixed", "B"),
        ("fixed", "9"),
    ]


def test_parse_pattern_repetition():
    slots = parse_pattern("A{3}B")
    assert [(s.mode, s.value) for s in slots] == [
        ("fixed", "A"),
        ("fixed", "A"),
        ("fixed", "A"),
        ("fixed", "B"),
    ]


def test_parse_pattern_class_repetition():
    slots = parse_pattern("[0-9]{2}")
    assert len(slots) == 2
    for s in slots:
        assert s.mode == "random"
        assert s.charset == "0123456789"


def test_parse_pattern_dash_first_char_is_literal():
    # [-0-9]: literal '-' then the range 0-9.
    slots = parse_pattern("[-0-9]")
    assert len(slots) == 1
    assert slots[0].charset == "-0123456789"


def test_parse_pattern_dash_last_char_is_literal():
    # [A-Z-]: the range A-Z then a literal '-'.
    slots = parse_pattern("[A-Z-]")
    assert len(slots) == 1
    assert slots[0].charset == "ABCDEFGHIJKLMNOPQRSTUVWXYZ-"


def test_parse_pattern_dash_middle_is_range_operator():
    slots = parse_pattern("[A-Z0-9:-]")
    assert slots[0].charset == "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:-"


def test_parse_pattern_escaped_dash_anywhere_is_literal():
    slots = parse_pattern(r"[A\-Z]")
    # '\-' is an explicit literal even in the middle of the class.
    assert slots[0].charset == "A-Z"


def test_parse_pattern_dash_outside_class_is_always_literal():
    slots = parse_pattern("AB-12")
    assert [(s.mode, s.value) for s in slots] == [
        ("fixed", "A"),
        ("fixed", "B"),
        ("fixed", "-"),
        ("fixed", "1"),
        ("fixed", "2"),
    ]


def test_parse_pattern_invalid_range_raises():
    with pytest.raises(ValueError):
        parse_pattern("[Z-A]")


def test_parse_pattern_unterminated_class_raises():
    with pytest.raises(ValueError):
        parse_pattern("[A-Z")


def test_parse_pattern_unterminated_repetition_raises():
    with pytest.raises(ValueError):
        parse_pattern("A{3")


def test_parse_pattern_dangling_escape_raises():
    with pytest.raises(ValueError):
        parse_pattern("AB\\")


# ------------------------------------------------------------------------------------------
# resolve_text
# ------------------------------------------------------------------------------------------


def test_resolve_text_fixed_slots_ignore_rng():
    layout = LayoutSpec(lines=[LineSpec(source="pattern", pattern="ABC-123")])
    rng = sample_rngs(1, 0).text
    assert resolve_text(layout, rng) == ["ABC-123"]


def test_resolve_text_random_slot_draws_from_charset():
    layout = LayoutSpec(lines=[LineSpec(source="pattern", pattern="[A-C]{5}")])
    rng = sample_rngs(1, 0).text
    (line,) = resolve_text(layout, rng)
    assert len(line) == 5
    assert set(line) <= {"A", "B", "C"}


def test_resolve_text_is_deterministic_for_same_seed():
    layout = LayoutSpec(lines=[LineSpec(source="pattern", pattern="[A-Z0-9]{8}")])
    r1 = resolve_text(layout, sample_rngs(42, 7).text)
    r2 = resolve_text(layout, sample_rngs(42, 7).text)
    assert r1 == r2


def test_resolve_text_weighted_slot_uses_weights_population():
    slot = SlotSpec(mode="random", charset="", weights={"Z": 1.0})
    layout = LayoutSpec(lines=[LineSpec(source="slots", slots=[slot])])
    rng = sample_rngs(1, 0).text
    assert resolve_text(layout, rng) == ["Z"]


# ------------------------------------------------------------------------------------------
# lay_out: pen-walk / advance / spacing arithmetic (hand-computed, zero jitter)
# ------------------------------------------------------------------------------------------


def test_advance_and_spacing_arithmetic():
    lib = _tiny_library()
    style = _zero_style()
    layout = _zero_layout("XY")
    rngs = sample_rngs(1, 0)

    result = lay_out(["XY"], lib, style, {}, layout, rngs.style, rngs.layout)

    assert len(result.dots) == 3  # X: 1 dot, Y: 2 dots

    # Hand-derived pen walk (advance_cols defaults to tpl.cols; pitch_x=10, char_spacing=3):
    #   X: origin_x = 0, advance = 1 * 10 = 10          -> dot at local x = 0
    #      pen_x after X = 0 + 10(advance) + 3(spacing) = 13
    #   Y: origin_x = 13, two dots at local x = 13 + 0*10 = 13 and 13 + 1*10 = 23
    # Content bbox (dot extents, rx = dot_diameter/2 = 1.0): x in [-1, 24] -> width 25,
    # single line + align="left" so the alignment offset is `-lx0` = +1 (shifts min to 0):
    #   X -> 1, Y -> 14, 24
    # Final code-frame translate then subtracts the new bbox min: x0 = 1 - 1 = 0 (no shift);
    # y0 = 0 - 1 = -1, so every y shifts by +1.
    expected_x = sorted([1.0, 14.0, 24.0])
    actual_x = sorted(d.x for d in result.dots)
    assert actual_x == pytest.approx(expected_x)

    # All dots share the same y (single row, baseline_mode="top", zero jitter).
    ys = {round(d.y, 6) for d in result.dots}
    assert len(ys) == 1


def test_lay_out_char_spacing_jitter_changes_gap_deterministically():
    lib = _tiny_library()
    style = _zero_style()
    layout = _zero_layout("XY", char_spacing_jitter=Range(min=2.0, max=2.0))
    rngs = sample_rngs(1, 0)

    result = lay_out(["XY"], lib, style, {}, layout, rngs.style, rngs.layout)
    # X's dot and Y's first dot should now be 10 (advance) + 3 (char_spacing) + 2 (jitter)
    # = 15 px apart on x (jitter adds a fixed 2px gap deterministically).
    xs = sorted(d.x for d in result.dots)
    assert xs[1] - xs[0] == pytest.approx(15.0)


def test_lay_out_rows_ne_cols_case_does_not_crash_and_shapes_are_respected():
    lib = load_library(LIBRARY_PATH)
    style = _zero_style(pitch_x=5.0, pitch_y=5.0, dot_diameter=3.0)
    layout = _zero_layout("A-", baseline_mode="top")
    rngs = sample_rngs(3, 0)

    result = lay_out(["A-"], lib, style, {}, layout, rngs.style, rngs.layout)
    by_char = {c.char: c for c in result.chars}
    assert by_char["A"].total_dots == 18  # 7x5 grid, count of '1's in default.json
    assert by_char["-"].total_dots == 3  # 1x5 grid "01110"


# ------------------------------------------------------------------------------------------
# lay_out: alignment
# ------------------------------------------------------------------------------------------


def test_alignment_center_shifts_shorter_line_by_half_the_width_difference():
    lib = _tiny_library()
    style = _zero_style()
    layout = LayoutSpec(
        lines=[
            LineSpec(source="pattern", pattern="XYXY", align="left"),
            LineSpec(source="pattern", pattern="X", align="center"),
        ],
        char_spacing=0.0,
        char_spacing_jitter=Range(min=0.0, max=0.0),
        line_spacing=20.0,
        line_spacing_jitter=Range(min=0.0, max=0.0),
        char_baseline_jitter=Range(min=0.0, max=0.0),
        char_rotation_jitter=Range(min=0.0, max=0.0),
        baseline_mode="top",
    )
    rngs = sample_rngs(5, 0)
    result = lay_out(["XYXY", "X"], lib, style, {}, layout, rngs.style, rngs.layout)

    line0_char_ids = {c.id for c in result.chars if c.line_id == 0}
    line1_char_ids = {c.id for c in result.chars if c.line_id == 1}
    line0_dots = [d for d in result.dots if d.char_id in line0_char_ids]
    line1_dots = [d for d in result.dots if d.char_id in line1_char_ids]
    assert line0_dots and line1_dots

    # Hand computation: alignment does not depend on line 0's internal pen-walk arithmetic
    # at all -- the rule promises that a "center" line sits at the horizontal centre of the
    # *widest* line's own content extent (dot extents, i.e. x +- rx). Verify exactly that
    # relationship independently of how line 0's pixels got where they are.
    line0_x0 = min(d.x - d.rx for d in line0_dots)
    line0_x1 = max(d.x + d.rx for d in line0_dots)
    line0_center = (line0_x0 + line0_x1) / 2.0

    line1_x0 = min(d.x - d.rx for d in line1_dots)
    line1_x1 = max(d.x + d.rx for d in line1_dots)
    line1_center = (line1_x0 + line1_x1) / 2.0

    assert line1_center == pytest.approx(line0_center, abs=1e-4)


def test_alignment_left_is_a_noop_relative_to_single_line_bbox():
    lib = _tiny_library()
    style = _zero_style()
    layout = _zero_layout("XY", **{})
    rngs = sample_rngs(9, 0)
    result = lay_out(["XY"], lib, style, {}, layout, rngs.style, rngs.layout)
    # With a single line, the final code-bbox-to-origin translate makes "left" alignment's
    # absolute offset unobservable; what's observable is that the code bbox starts at 0.
    x0 = min(d.x - d.rx for d in result.dots)
    assert x0 == pytest.approx(0.0, abs=1e-4)


# ------------------------------------------------------------------------------------------
# baseline_mode with mixed row counts (rows != cols, 1-row '-' and 7-row 'A')
# ------------------------------------------------------------------------------------------


def test_baseline_mode_center_puts_dash_on_As_crossbar_row():
    lib = load_library(LIBRARY_PATH)
    style = _zero_style(pitch_x=5.0, pitch_y=5.0, dot_diameter=3.0)
    layout = _zero_layout("A-", baseline_mode="center")
    rngs = sample_rngs(11, 0)

    result = lay_out(["A-"], lib, style, {}, layout, rngs.style, rngs.layout)
    a_id = next(c.id for c in result.chars if c.char == "A")
    dash_id = next(c.id for c in result.chars if c.char == "-")

    # 'A' grid row 3 (0-indexed) is "11111" -- fully on, the crossbar.
    a_row3_ys = {d.y for d in result.dots if d.char_id == a_id and d.grid_rc[0] == 3}
    dash_ys = {d.y for d in result.dots if d.char_id == dash_id}

    # baseline_mode="center": max_rows over the line is 7 (from 'A'); '-' has 1 row, so its
    # row_shift = (7 - 1) / 2 = 3 grid rows -- landing its single row exactly on 'A' row 3,
    # both before any per-line jitter (which is zero here). This is the independently
    # hand-derived expectation, not something copied from the implementation.
    assert len(a_row3_ys) == 1 and len(dash_ys) == 1
    (ay,) = a_row3_ys
    (dy,) = dash_ys
    assert ay == pytest.approx(dy, abs=1e-4)


def test_baseline_mode_top_puts_dash_on_As_first_row():
    lib = load_library(LIBRARY_PATH)
    style = _zero_style(pitch_x=5.0, pitch_y=5.0, dot_diameter=3.0)
    layout = _zero_layout("A-", baseline_mode="top")
    rngs = sample_rngs(11, 0)

    result = lay_out(["A-"], lib, style, {}, layout, rngs.style, rngs.layout)
    a_id = next(c.id for c in result.chars if c.char == "A")
    dash_id = next(c.id for c in result.chars if c.char == "-")

    # 'A' grid row 0 is "01110".
    a_row0_ys = {round(d.y, 4) for d in result.dots if d.char_id == a_id and d.grid_rc[0] == 0}
    dash_ys = {round(d.y, 4) for d in result.dots if d.char_id == dash_id}

    assert len(a_row0_ys) == 1 and len(dash_ys) == 1
    assert a_row0_ys == dash_ys


# ------------------------------------------------------------------------------------------
# determinism
# ------------------------------------------------------------------------------------------


def test_lay_out_is_deterministic_for_same_master_seed_and_index():
    lib = load_library(LIBRARY_PATH)
    style = RenderStyle()
    layout = LayoutSpec(
        lines=[LineSpec(source="pattern", pattern="AB-12")],
        char_spacing=1.0,
        char_spacing_jitter=Range(min=-0.3, max=0.3),
        line_spacing=20.0,
        line_spacing_jitter=Range(min=0.0, max=0.0),
        char_baseline_jitter=Range(min=-0.2, max=0.2),
        char_rotation_jitter=Range(min=-3.0, max=3.0),
        baseline_mode="center",
    )

    rngs1 = sample_rngs(777, 3)
    rngs2 = sample_rngs(777, 3)
    text1 = resolve_text(layout, rngs1.text)
    text2 = resolve_text(layout, rngs2.text)
    assert text1 == text2 == ["AB-12"]

    r1 = lay_out(text1, lib, style, {}, layout, rngs1.style, rngs1.layout)
    r2 = lay_out(text2, lib, style, {}, layout, rngs2.style, rngs2.layout)

    xs1 = [d.x for d in r1.dots]
    ys1 = [d.y for d in r1.dots]
    xs2 = [d.x for d in r2.dots]
    ys2 = [d.y for d in r2.dots]
    assert xs1 == xs2
    assert ys1 == ys2
    for c1, c2 in zip(r1.chars, r2.chars):
        np.testing.assert_array_equal(c1.geometry.nominal_quad, c2.geometry.nominal_quad)
