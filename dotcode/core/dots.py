"""Logical matrix -> dot instances (plan.md §4.1).

This is the glyph -> code frame boundary of the §4.0 ledger: grid ``(col, row)`` units
scale by ``pitch_x``/``pitch_y`` and offset by ``(origin_x, baseline_y)``.

``tpl.rows`` and ``tpl.cols`` are read from the template on every call; no caller passes a
grid size in. That is what makes mixed-dimension codes (``A`` 7x5, ``-`` 1x5, ``:`` 3x1,
a hypothetical 9x4) a normal case rather than a special case (§0).
"""

from __future__ import annotations

from dataclasses import dataclass

from numpy.random import Generator

from .models import CharTemplate, RenderStyle

__all__ = ["Dot", "instantiate_char", "char_advance", "dots_bbox"]


@dataclass
class Dot:
    """One printed dot, in whatever frame the pipeline has advanced it to."""

    x: float
    y: float  # centre
    rx: float
    ry: float  # radii (ellipse)
    angle: float  # deg
    alpha: float  # 0..1, RELATIVE opacity
    gray_mul: float  # RELATIVE luminance multiplier, ~1.0 (M2)
    char_id: int  # index into the CharInstance list; every dot has one (M7)
    grid_rc: tuple[int, int]  # source matrix cell (row, col)


def char_advance(tpl: CharTemplate, style: RenderStyle) -> float:
    """Advance width in px. ``advance_cols`` overrides the matrix width when set.

    Written as an explicit ``is None`` test: ``advance_cols or tpl.cols`` would silently
    fall through to ``tpl.cols`` for a deliberate ``advance_cols=0``.
    """
    cols = tpl.cols if tpl.advance_cols is None else tpl.advance_cols
    return float(cols) * style.pitch_x


def instantiate_char(
    tpl: CharTemplate,
    style: RenderStyle,
    rng_style: Generator,
    origin_x: float,
    baseline_y: float,
    char_id: int = -1,
) -> tuple[list[Dot], float]:
    """Turn one character's ON cells into dots. Returns ``(dots, advance_px)``.

    ``baseline_y`` is resolved by the caller from ``LayoutSpec.baseline_mode`` and the
    *line's* row extent -- which is how a 1-row ``-`` and a 7-row ``A`` end up on the same
    visual baseline without either character's row count leaking into the other's
    placement.

    ``dot_diameter`` is the NOMINAL a user reasons about when authoring a font (C4);
    ``AbnormalSizeSpec`` later multiplies the *sampled* diameter of the dot it hits, so an
    abnormal dot is abnormal relative to its own draw rather than to the nominal.
    """
    dots: list[Dot] = []
    for r in range(tpl.rows):
        row = tpl.grid[r]
        for c in range(tpl.cols):
            if row[c] != "1":
                continue
            x = origin_x + c * style.pitch_x + style.pitch_jitter_x.sample(rng_style)
            y = (
                baseline_y
                + (r + tpl.row_offset) * style.pitch_y
                + style.pitch_jitter_y.sample(rng_style)
            )
            d = style.dot_diameter * style.dot_diameter_jitter.sample(rng_style)
            rx = d / 2.0
            ry = rx * style.dot_aspect.sample(rng_style)
            dots.append(
                Dot(
                    x=float(x),
                    y=float(y),
                    rx=float(rx),
                    ry=float(ry),
                    angle=float(style.dot_angle.sample(rng_style)),
                    alpha=float(style.dot_alpha_jitter.sample(rng_style)),
                    gray_mul=float(style.ink_gray_jitter.sample(rng_style)),
                    char_id=char_id,
                    grid_rc=(r, c),
                )
            )
    return dots, char_advance(tpl, style)


def dots_bbox(dots: list[Dot]) -> tuple[float, float, float, float]:
    """Axis-aligned extent ``(min_x, min_y, max_x, max_y)`` over ``x+-rx`` / ``y+-ry``.

    Uses the ellipse *extents*, not the centres, because the nominal quad and the ink
    canvas both have to contain the drawn ink, not just its centres. Conservative for a
    rotated ellipse (it ignores ``angle``), which is the safe direction.
    """
    if not dots:
        return (0.0, 0.0, 0.0, 0.0)
    xs0 = min(d.x - d.rx for d in dots)
    ys0 = min(d.y - d.ry for d in dots)
    xs1 = max(d.x + d.rx for d in dots)
    ys1 = max(d.y + d.ry for d in dots)
    return (float(xs0), float(ys0), float(xs1), float(ys1))
