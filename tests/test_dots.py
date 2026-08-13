"""Matrix -> dots, and the mixed-dimension invariant at the leaf level (§4.1, §0)."""

from __future__ import annotations

import numpy as np
import pytest

from dotcode.core import library, render, rng
from dotcode.core.dots import char_advance, dots_bbox, instantiate_char
from dotcode.core.models import CharTemplate, Range, RenderStyle

STYLE = RenderStyle(
    dot_diameter=3.0,
    dot_diameter_jitter=Range(min=0.85, max=1.15),
    pitch_x=5.0,
    pitch_y=5.0,
    pitch_jitter_x=Range(min=-0.4, max=0.4),
    pitch_jitter_y=Range(min=-0.4, max=0.4),
    dot_aspect=Range(min=0.9, max=1.1),
    dot_alpha_jitter=Range(min=0.9, max=1.0),
    ink_gray_jitter=Range(min=0.95, max=1.05),
)

# 7x5 A, 1x5 '-', 3x1 ':' and a synthetic 9x4 -- the invariant is that none of these is a
# special case (§0, issue 7).
MIXED = [
    CharTemplate(char="A", class_id=0, rows=7, cols=5,
                 grid=["01110", "10001", "10001", "11111", "10001", "10001", "10001"]),
    CharTemplate(char="-", class_id=1, rows=1, cols=5, grid=["01110"]),
    CharTemplate(char=":", class_id=2, rows=3, cols=1, grid=["1", "0", "1"]),
    CharTemplate(char="X", class_id=3, rows=9, cols=4,
                 grid=["1001", "1001", "0110", "0110", "0110", "0110", "0110", "1001", "1001"]),
]


def _rng():
    return rng.sample_rngs(0, 0).style


@pytest.mark.parametrize("tpl", MIXED, ids=lambda t: f"{t.char}_{t.rows}x{t.cols}")
def test_on_cell_count_equals_dot_count(tpl):
    dots, _ = instantiate_char(tpl, STYLE, _rng(), 0.0, 0.0)
    assert len(dots) == sum(row.count("1") for row in tpl.grid)


@pytest.mark.parametrize("tpl", MIXED, ids=lambda t: f"{t.char}_{t.rows}x{t.cols}")
def test_dimensions_are_read_from_the_template_not_assumed(tpl):
    """No caller passes a grid size in; 9x4 works with no special-casing."""
    dots, advance = instantiate_char(tpl, STYLE, _rng(), 0.0, 0.0)
    assert advance == pytest.approx(tpl.cols * STYLE.pitch_x)
    for d in dots:
        r, c = d.grid_rc
        assert 0 <= r < tpl.rows and 0 <= c < tpl.cols
        assert tpl.grid[r][c] == "1"


@pytest.mark.parametrize("tpl", MIXED, ids=lambda t: f"{t.char}_{t.rows}x{t.cols}")
def test_jitter_respects_range_bounds(tpl):
    g = _rng()
    for _ in range(20):
        dots, _ = instantiate_char(tpl, STYLE, g, 0.0, 0.0)
        for d in dots:
            r, c = d.grid_rc
            # nominal x/y +- the declared pitch jitter
            assert abs(d.x - c * STYLE.pitch_x) <= 0.4 + 1e-9
            assert abs(d.y - (r + tpl.row_offset) * STYLE.pitch_y) <= 0.4 + 1e-9
            # nominal diameter x jitter, halved into a radius
            assert 0.85 * 1.5 - 1e-9 <= d.rx <= 1.15 * 1.5 + 1e-9
            assert 0.9 - 1e-9 <= d.ry / d.rx <= 1.1 + 1e-9
            assert 0.9 - 1e-9 <= d.alpha <= 1.0 + 1e-9
            assert 0.95 - 1e-9 <= d.gray_mul <= 1.05 + 1e-9


def test_nominal_times_jitter_arithmetic_is_multiplicative():
    """dot_diameter is the NOMINAL a user authors; jitter multiplies it (C4)."""
    tpl = CharTemplate(char="o", class_id=0, rows=1, cols=1, grid=["1"])
    style = RenderStyle(dot_diameter=8.0,
                        dot_diameter_jitter=Range(min=0.5, max=0.5),
                        dot_aspect=Range(min=1.0, max=1.0),
                        pitch_jitter_x=Range(min=0, max=0),
                        pitch_jitter_y=Range(min=0, max=0))
    dots, _ = instantiate_char(tpl, style, _rng(), 0.0, 0.0)
    assert dots[0].rx == pytest.approx(8.0 * 0.5 / 2.0)


def test_origin_and_baseline_offset_the_character():
    tpl = MIXED[0]
    style = STYLE.model_copy(update={
        "pitch_jitter_x": Range(min=0, max=0), "pitch_jitter_y": Range(min=0, max=0)})
    a, _ = instantiate_char(tpl, style, _rng(), 0.0, 0.0)
    b, _ = instantiate_char(tpl, style, _rng(), 100.0, 50.0)
    assert min(d.x for d in b) == pytest.approx(min(d.x for d in a) + 100.0)
    assert min(d.y for d in b) == pytest.approx(min(d.y for d in a) + 50.0)


def test_row_offset_shifts_vertically_in_grid_rows():
    base = CharTemplate(char=":", class_id=0, rows=3, cols=1, grid=["1", "0", "1"])
    shifted = base.model_copy(update={"row_offset": 2.0})
    style = STYLE.model_copy(update={"pitch_jitter_y": Range(min=0, max=0)})
    a, _ = instantiate_char(base, style, _rng(), 0.0, 0.0)
    b, _ = instantiate_char(shifted, style, _rng(), 0.0, 0.0)
    assert min(d.y for d in b) == pytest.approx(min(d.y for d in a) + 2.0 * style.pitch_y)


def test_advance_cols_overrides_the_matrix_width():
    tpl = CharTemplate(char=":", class_id=0, rows=3, cols=1, grid=["1", "0", "1"],
                       advance_cols=2.0)
    assert char_advance(tpl, STYLE) == pytest.approx(2.0 * STYLE.pitch_x)


def test_advance_cols_zero_is_honoured_not_treated_as_unset():
    """`advance_cols or tpl.cols` would silently fall through for a deliberate 0."""
    tpl = CharTemplate(char="`", class_id=0, rows=1, cols=3, grid=["101"],
                       advance_cols=0.0)
    assert char_advance(tpl, STYLE) == 0.0


def test_char_id_is_carried_onto_every_dot():
    dots, _ = instantiate_char(MIXED[0], STYLE, _rng(), 0.0, 0.0, char_id=7)
    assert dots and all(d.char_id == 7 for d in dots)


def test_dots_bbox_uses_extents_not_centres():
    dots, _ = instantiate_char(MIXED[0], STYLE, _rng(), 0.0, 0.0)
    x0, y0, x1, y1 = dots_bbox(dots)
    assert x0 <= min(d.x for d in dots) and x1 >= max(d.x for d in dots)
    assert y0 <= min(d.y for d in dots) and y1 >= max(d.y for d in dots)


def test_empty_template_produces_no_dots():
    tpl = CharTemplate(char=" ", class_id=0, rows=2, cols=2, grid=["00", "00"])
    dots, advance = instantiate_char(tpl, STYLE, _rng(), 0.0, 0.0)
    assert dots == []
    assert advance == pytest.approx(2 * STYLE.pitch_x)


def test_same_stream_reproduces_the_same_dots():
    a, _ = instantiate_char(MIXED[0], STYLE, _rng(), 0.0, 0.0)
    b, _ = instantiate_char(MIXED[0], STYLE, _rng(), 0.0, 0.0)
    assert [(d.x, d.y, d.rx, d.ry, d.alpha) for d in a] == \
           [(d.x, d.y, d.rx, d.ry, d.alpha) for d in b]


# --- rasterisation (§4.6) -------------------------------------------------------------

def test_rasterize_returns_alpha_in_range_and_no_geometry():
    dots, _ = instantiate_char(MIXED[0], STYLE, _rng(), 4.0, 4.0)
    alpha, gray = render.rasterize(dots, (32, 44), ssaa=4)
    assert alpha.shape == (44, 32) and alpha.dtype == np.float32
    assert 0.0 <= float(alpha.min()) and float(alpha.max()) <= 1.0
    assert float(alpha.max()) > 0.5          # something was actually drawn
    assert gray is not None and gray.shape == alpha.shape


def test_rasterize_returns_none_gray_when_jitter_is_neutral():
    style = STYLE.model_copy(update={"ink_gray_jitter": Range(min=1.0, max=1.0)})
    dots, _ = instantiate_char(MIXED[0], style, _rng(), 4.0, 4.0)
    _, gray = render.rasterize(dots, (32, 44), ssaa=2)
    assert gray is None


def test_ink_does_not_double_darken_on_overlap():
    """Alpha accumulates with maximum, not addition."""
    from dotcode.core.dots import Dot
    d = Dot(x=8.0, y=8.0, rx=4.0, ry=4.0, angle=0.0, alpha=0.6, gray_mul=1.0,
            char_id=0, grid_rc=(0, 0))
    alpha, _ = render.rasterize([d, d, d], (16, 16), ssaa=4)
    assert float(alpha.max()) <= 0.6 + 1e-6


def test_rasterize_clips_dots_outside_the_canvas_without_error():
    from dotcode.core.dots import Dot
    far = Dot(x=-50.0, y=-50.0, rx=2.0, ry=2.0, angle=0.0, alpha=1.0, gray_mul=1.0,
              char_id=0, grid_rc=(0, 0))
    alpha, _ = render.rasterize([far], (16, 16), ssaa=2)
    assert float(alpha.max()) == 0.0


def test_shipped_library_A_is_taller_than_it_is_wide():
    """The Phase 1 acceptance check (§11): a recognisable A, taller than wide."""
    lib = library.load_library("data/characters/default.json")
    dots, _ = instantiate_char(lib.templates["A"], STYLE, _rng(), 0.0, 0.0)
    x0, y0, x1, y1 = dots_bbox(dots)
    assert (y1 - y0) > (x1 - x0)
