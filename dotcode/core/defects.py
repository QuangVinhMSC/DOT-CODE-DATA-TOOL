"""Printing defect simulation on the dot list (plan.md §2.4).

Runs strictly after the full code is laid out and after every ``CharInstance.geometry
.nominal_quad`` has been built and frozen (§4.3, §6). A defect may delete a dot, resize it,
displace it or attenuate its alpha -- it may **never** read, write or invalidate any
``CharacterGeometry`` field. That contract is enforced structurally: :func:`apply` and
:func:`apply_with_stats` take only ``(dots, spec, rng_defects)``, never a ``Layout`` or a
``CharInstance`` list, so there is nothing for a defect stage to reach into.

Stage order, all draws coming from the single ``rng_defects`` stream in this fixed order so
that the same seed always reproduces the same result:

1. missing dots   (``spec.missing``)
2. abnormal size  (``spec.abnormal``)
3. nozzle band    (``spec.nozzle``)
4. displacement   (``spec.displacement``)

``percent``/``count`` for both missing dots and abnormal size resolve against the **whole
code's** dot count (``len(dots)`` at entry), never per character -- resolving per character
would let a short code (e.g. a single ``-``) get disproportionately destroyed relative to a
long one.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from numpy.random import Generator

from .dots import Dot
from .models import AbnormalSizeSpec, DefectSpec, MissingDotSpec, NozzleSpec, Range, IntRange

__all__ = ["apply", "apply_with_stats"]


# --------------------------------------------------------------------------------------
# shared selection helpers
# --------------------------------------------------------------------------------------


def _resolve_count(
    mode: str, count_range: IntRange, percent_range: Range, total: int, rng: Generator
) -> int:
    """Resolve ``count``/``percent`` mode to an absolute dot count, clamped to ``total``.

    ``total`` is always the whole code's dot count (never a per-character count) per §2.4.
    """
    if total <= 0:
        return 0
    if mode == "count":
        k = count_range.sample(rng)
    else:
        pct = percent_range.sample(rng)
        k = round(total * pct / 100.0)
    return max(0, min(int(k), total))


def _select_uniform(n: int, k: int, rng: Generator) -> list[int]:
    """``k`` indices in ``[0, n)`` picked independently (clustering == 0 behaviour)."""
    if k <= 0 or n <= 0:
        return []
    if k >= n:
        return list(range(n))
    idx = rng.choice(n, size=k, replace=False)
    return sorted(int(i) for i in idx)


def _select_missing_indices(
    dots: list[Dot], k: int, clustering: float, rng: Generator
) -> list[int]:
    """Pick ``k`` indices into ``dots`` to drop, blending uniform and neighbour-biased picks.

    Documented deterministic scheme ("seed-and-grow"):

    - ``clustering <= 0``: every pick is an independent uniform draw (:func:`_select_uniform`).
    - ``clustering > 0``: draw one uniformly random *seed* dot, then grow the selected set
      one dot at a time. At each step, with probability ``clustering`` the next dot is the
      spatially nearest not-yet-selected dot to the current selected set (a k-nearest-
      neighbour search against the growing cluster); otherwise the next dot is picked
      uniformly at random from what remains. ``clustering == 1`` therefore always grows the
      nearest neighbour (a tight spatial blob); intermediate values interpolate smoothly
      between a blob and independent uniform picks.
    """
    n = len(dots)
    k = min(k, n)
    if k <= 0:
        return []
    if clustering <= 0.0:
        return _select_uniform(n, k, rng)

    remaining = list(range(n))
    seed_pos = int(rng.integers(0, n))
    selected = [remaining.pop(seed_pos)]
    while len(selected) < k and remaining:
        if rng.random() < clustering:
            best_pos = 0
            best_dist = None
            for pos, ri in enumerate(remaining):
                dx = dots[ri].x
                dy = dots[ri].y
                dist = min(
                    (dx - dots[si].x) ** 2 + (dy - dots[si].y) ** 2 for si in selected
                )
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_pos = pos
            chosen_pos = best_pos
        else:
            chosen_pos = int(rng.integers(0, len(remaining)))
        selected.append(remaining.pop(chosen_pos))
    return sorted(selected)


# --------------------------------------------------------------------------------------
# stage 1: missing dots
# --------------------------------------------------------------------------------------


def _apply_missing(
    dots: list[Dot], spec: MissingDotSpec, total: int, rng: Generator
) -> tuple[list[Dot], int]:
    if not spec.enabled or not dots:
        return dots, 0
    k = _resolve_count(spec.mode, spec.count, spec.percent, total, rng)
    if k == 0:
        return dots, 0
    drop = set(_select_missing_indices(dots, k, spec.clustering, rng))
    if not drop:
        return dots, 0
    survivors = [d for i, d in enumerate(dots) if i not in drop]
    return survivors, len(drop)


# --------------------------------------------------------------------------------------
# stage 2: abnormal size
# --------------------------------------------------------------------------------------


def _apply_abnormal(
    dots: list[Dot], spec: AbnormalSizeSpec, total: int, rng: Generator
) -> tuple[list[Dot], int]:
    if not spec.enabled or not dots:
        return dots, 0
    k = _resolve_count(spec.mode, spec.count, spec.percent, total, rng)
    k = min(k, len(dots))
    if k == 0:
        return dots, 0
    chosen = set(_select_uniform(len(dots), k, rng))
    if not chosen:
        return dots, 0
    out: list[Dot] = []
    for i, d in enumerate(dots):
        if i not in chosen:
            out.append(d)
            continue
        # The factor multiplies the dot's SAMPLED rx/ry (its own draw), not the nominal
        # diameter -- an abnormal dot is abnormal relative to itself (§2.4).
        enlarge = rng.random() < spec.enlarge_prob
        factor = (spec.enlarge_factor if enlarge else spec.shrink_factor).sample(rng)
        out.append(replace(d, rx=d.rx * factor, ry=d.ry * factor))
    return out, len(chosen)


# --------------------------------------------------------------------------------------
# stage 3: nozzle band -- keyed on y in CODE space, never on grid_rc (C2, §2.4)
# --------------------------------------------------------------------------------------


def _apply_nozzle(
    dots: list[Dot],
    spec: NozzleSpec,
    rng: Generator,
    y_min: float,
    y_max: float,
    stats: dict[str, Any],
) -> list[Dot]:
    if not spec.enabled or not dots:
        return dots
    if rng.random() >= spec.band_prob:
        return dots

    band_count = spec.band_count.sample(rng)
    out = list(dots)
    blocked_total = 0
    attenuated_total = 0
    for _ in range(band_count):
        y_c = float(rng.uniform(y_min, y_max))
        h = spec.band_half_height.sample(rng)
        blocked = rng.random() < spec.blocked_prob
        if blocked:
            kept: list[Dot] = []
            for d in out:
                if abs(d.y - y_c) < h:
                    blocked_total += 1
                else:
                    kept.append(d)
            out = kept
        else:
            band_alpha = spec.band_alpha.sample(rng)
            band_scale = spec.band_scale.sample(rng)
            attenuated: list[Dot] = []
            for d in out:
                if abs(d.y - y_c) < h:
                    attenuated_total += 1
                    attenuated.append(
                        replace(
                            d,
                            alpha=d.alpha * band_alpha,
                            rx=d.rx * band_scale,
                            ry=d.ry * band_scale,
                        )
                    )
                else:
                    attenuated.append(d)
            out = attenuated

    stats["nozzle_blocked_dots"] = blocked_total
    stats["nozzle_attenuated_dots"] = attenuated_total
    return out


# --------------------------------------------------------------------------------------
# stage 4: displacement
# --------------------------------------------------------------------------------------


def _apply_displacement(dots: list[Dot], spec: Range, rng: Generator) -> list[Dot]:
    """Extra per-dot positional error, magnitude ``spec`` (px), applied in a random direction.

    ``spec`` gives a magnitude range (default ``0..0``, i.e. off); the direction is drawn
    independently and uniformly in ``[0, 2*pi)`` per dot so the error does not bias any one
    axis.
    """
    if not dots:
        return dots
    out: list[Dot] = []
    for d in dots:
        mag = spec.sample(rng)
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        if mag == 0.0:
            out.append(d)
            continue
        out.append(
            replace(
                d,
                x=d.x + mag * math.cos(angle),
                y=d.y + mag * math.sin(angle),
            )
        )
    return out


# --------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------


def apply_with_stats(
    dots: list[Dot], spec: DefectSpec, rng_defects: Generator
) -> tuple[list[Dot], dict[str, Any]]:
    """Run all defect stages and return ``(new_dots, stats)``.

    ``stats`` feeds ``generation_parameters.missing_dots`` / ``abnormal_dots`` (§6); it is a
    plain diagnostic dict, not a second copy of any annotation geometry. The input list is
    never mutated -- every modified ``Dot`` is a copy (``dataclasses.replace``).
    """
    original = list(dots)
    total = len(original)
    if total:
        y_min = min(d.y for d in original)
        y_max = max(d.y for d in original)
    else:
        y_min = y_max = 0.0

    stats: dict[str, Any] = {
        "missing_dots": 0,
        "abnormal_dots": 0,
        "nozzle_blocked_dots": 0,
        "nozzle_attenuated_dots": 0,
    }

    working, missing_count = _apply_missing(original, spec.missing, total, rng_defects)
    stats["missing_dots"] = missing_count

    working, abnormal_count = _apply_abnormal(working, spec.abnormal, total, rng_defects)
    stats["abnormal_dots"] = abnormal_count

    working = _apply_nozzle(working, spec.nozzle, rng_defects, y_min, y_max, stats)

    working = _apply_displacement(working, spec.displacement, rng_defects)

    return working, stats


def apply(dots: list[Dot], spec: DefectSpec, rng_defects: Generator) -> list[Dot]:
    """Thin wrapper over :func:`apply_with_stats` -- signature is frozen, see module docstring.

    Never receives a ``Layout``/``CharInstance`` list/geometry object, and never will: that
    omission is what makes it structurally impossible for a defect to touch semantic
    annotation geometry.
    """
    new_dots, _stats = apply_with_stats(dots, spec, rng_defects)
    return new_dots
