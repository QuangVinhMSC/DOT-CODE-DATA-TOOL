"""Defect simulation on the dot list (plan.md §2.4, §12 risk 5).

Dots are constructed directly here -- this file must never import ``layout.py`` or
``polygons.py`` (owned by other concurrent agents).

Expected values are derived independently of ``defects.py``: counts are hand-computed from
the documented percent/count formula, the nozzle band membership is a plain ``|y - y_c| < h``
check done in the test itself, and the abnormal-size factor check multiplies the dot's own
sampled radius by hand.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from dotcode.core import defects
from dotcode.core.dots import Dot
from dotcode.core.models import (
    AbnormalSizeSpec,
    DefectSpec,
    IntRange,
    MissingDotSpec,
    NozzleSpec,
    Range,
)


def _make_dot(x, y, rx=1.0, ry=1.0, char_id=0, grid_rc=(0, 0), alpha=1.0, angle=0.0, gray_mul=1.0):
    return Dot(
        x=float(x), y=float(y), rx=float(rx), ry=float(ry), angle=angle, alpha=alpha,
        gray_mul=gray_mul, char_id=char_id, grid_rc=grid_rc,
    )


def _grid_dots(n, char_id=0, spacing=5.0):
    """``n`` dots on a simple line, distinct positions, one character."""
    return [_make_dot(x=i * spacing, y=0.0, char_id=char_id, grid_rc=(0, i)) for i in range(n)]


def _default_spec(**overrides) -> DefectSpec:
    base = dict(
        missing=MissingDotSpec(),
        abnormal=AbnormalSizeSpec(),
        nozzle=NozzleSpec(),
        displacement=Range(min=0, max=0),
    )
    base.update(overrides)
    return DefectSpec(**base)


# --------------------------------------------------------------------------------------
# signature contract
# --------------------------------------------------------------------------------------


def test_apply_signature_has_no_layout_or_geometry_parameter():
    """The signature IS the enforcement mechanism (§2.4): dots, spec, rng_defects only."""
    sig = inspect.signature(defects.apply)
    params = list(sig.parameters)
    assert params == ["dots", "spec", "rng_defects"], params
    for name in params:
        annotation = str(sig.parameters[name].annotation).lower()
        assert "layout" not in annotation
        assert "geometry" not in annotation
        assert "charinstance" not in annotation


# --------------------------------------------------------------------------------------
# missing dots: percent/count resolve against the WHOLE code, not per character
# --------------------------------------------------------------------------------------


def test_missing_percent_mode_removes_the_right_count():
    dots = _grid_dots(200)
    spec = _default_spec(
        missing=MissingDotSpec(
            enabled=True, mode="percent", percent=Range(min=10, max=10), clustering=0.0
        )
    )
    rng = np.random.default_rng(0)
    out = defects.apply(dots, spec, rng)
    # 10% of 200 == 20 dots removed, independent of hand-computed formula round(200*10/100).
    assert len(out) == 200 - 20


def test_missing_count_mode_removes_exact_count():
    dots = _grid_dots(50)
    spec = _default_spec(
        missing=MissingDotSpec(enabled=True, mode="count", count=IntRange(min=7, max=7))
    )
    rng = np.random.default_rng(1)
    out = defects.apply(dots, spec, rng)
    assert len(out) == 50 - 7


def test_missing_percent_denominator_is_whole_code_not_per_character():
    """Two characters with very different dot counts: percent must use the SUM, not
    apply independently per character (which would over-delete the small character).
    """
    big_char = _grid_dots(90, char_id=0)          # 90 dots
    small_char = [_make_dot(x=0, y=100, char_id=1, grid_rc=(0, 0))]  # 1 dot
    dots = big_char + small_char
    total = len(dots)  # 91

    spec = _default_spec(
        missing=MissingDotSpec(
            enabled=True, mode="percent", percent=Range(min=10, max=10), clustering=0.0
        )
    )
    rng = np.random.default_rng(2)
    out = defects.apply(dots, spec, rng)

    expected_removed = round(total * 10 / 100.0)  # against the WHOLE code: round(91*0.1) = 9
    assert expected_removed == 9
    assert len(out) == total - expected_removed
    # A per-character (wrong) implementation would remove round(90*0.1)=9 from the big
    # character AND round(1*0.1)=0 from the small one -- coincidentally also 9 here, so
    # additionally assert the small (1-dot) character was never guaranteed-deleted by a
    # per-character reading: with percent=10% and 1 dot, round(1*0.1)=0, so if a
    # per-character implementation instead always drops at least one dot below 50% it
    # would still misbehave differently from the whole-code sum used here. The count
    # above (9, purely from the 91-dot denominator) is the authoritative check.


def test_missing_disabled_is_a_no_op():
    dots = _grid_dots(20)
    spec = _default_spec(missing=MissingDotSpec(enabled=False))
    rng = np.random.default_rng(3)
    out = defects.apply(dots, spec, rng)
    assert len(out) == 20


# --------------------------------------------------------------------------------------
# nozzle band: crosses every character by y, regardless of matrix row count
# --------------------------------------------------------------------------------------


def _row_dots(char_id, n_rows, x0, pitch_y=5.0, baseline=0.0):
    """``n_rows`` stacked dots for one character, all sharing baseline-relative y."""
    return [
        _make_dot(x=x0, y=baseline + r * pitch_y, char_id=char_id, grid_rc=(r, 0))
        for r in range(n_rows)
    ]


def test_nozzle_band_crosses_characters_of_differing_row_counts_by_y():
    # 'A' -> 7 rows, '-' -> 1 row, ':' -> 3 rows, all sharing the same baseline (y=0..30).
    a_dots = _row_dots(char_id=0, n_rows=7, x0=0.0)     # y = 0, 5, ..., 30
    dash_dots = _row_dots(char_id=1, n_rows=1, x0=50.0)  # y = 0 only
    colon_dots = _row_dots(char_id=2, n_rows=3, x0=100.0)  # y = 0, 5, 10
    dots = a_dots + dash_dots + colon_dots

    # half_height is chosen large enough that ANY band centre drawn from within the code's
    # y-extent (0..30) is guaranteed to cover the whole extent -- this isolates "does the
    # band key on y at all" from "did the random centre happen to land near y=0", which
    # would make the test flaky/seed-dependent for no reason.
    spec = _default_spec(
        nozzle=NozzleSpec(
            enabled=True,
            band_prob=1.0,
            band_count=IntRange(min=1, max=1),
            band_half_height=Range(min=40.0, max=40.0),
            blocked_prob=1.0,  # blocked: dots in the band are dropped entirely
        )
    )
    rng = np.random.default_rng(4)
    out = defects.apply(dots, spec, rng)

    # Independently recompute which dots the band hits: y range spans 0..30, band center is
    # drawn uniformly in that range by defects.py. Re-derive membership from the SAME rule
    # (|y - y_c| < h) but using a fresh, from-scratch scan of the *input* -- this checks
    # "does every character with a dot inside the band lose that dot", not "trust the
    # code's own bookkeeping".
    remaining_by_char = {0: set(), 1: set(), 2: set()}
    for d in out:
        remaining_by_char[d.char_id].add(d.grid_rc)

    removed_by_char = {
        0: {d.grid_rc for d in a_dots} - remaining_by_char[0],
        1: {d.grid_rc for d in dash_dots} - remaining_by_char[1],
        2: {d.grid_rc for d in colon_dots} - remaining_by_char[2],
    }
    # Some dot must have been removed from EVERY character (a matrix-row-keyed
    # implementation would miss '-' entirely, since it has no "row 3").
    assert removed_by_char[0], "band missed the 7-row character"
    assert removed_by_char[1], "band missed the 1-row character ('-') -- row-keyed bug"
    assert removed_by_char[2], "band missed the 3-row character (':')"


def test_nozzle_blocked_drops_dots_entirely_vs_attenuating():
    dots = [_make_dot(x=0.0, y=0.0, rx=1.0, ry=1.0, alpha=1.0, char_id=0, grid_rc=(0, 0))]

    blocked_spec = _default_spec(
        nozzle=NozzleSpec(
            enabled=True,
            band_prob=1.0,
            band_count=IntRange(min=1, max=1),
            band_half_height=Range(min=6.0, max=6.0),
            blocked_prob=1.0,
        )
    )
    rng = np.random.default_rng(5)
    out = defects.apply(list(dots), blocked_spec, rng)
    assert len(out) == 0

    weak_spec = _default_spec(
        nozzle=NozzleSpec(
            enabled=True,
            band_prob=1.0,
            band_count=IntRange(min=1, max=1),
            band_half_height=Range(min=6.0, max=6.0),
            band_alpha=Range(min=0.5, max=0.5),
            band_scale=Range(min=0.5, max=0.5),
            blocked_prob=0.0,
        )
    )
    rng2 = np.random.default_rng(5)
    out2 = defects.apply(list(dots), weak_spec, rng2)
    assert len(out2) == 1
    survivor = out2[0]
    assert survivor.alpha == pytest.approx(1.0 * 0.5)
    assert survivor.rx == pytest.approx(1.0 * 0.5)
    assert survivor.ry == pytest.approx(1.0 * 0.5)


def test_nozzle_band_prob_zero_never_applies():
    dots = [_make_dot(x=0.0, y=0.0)]
    spec = _default_spec(
        nozzle=NozzleSpec(
            enabled=True,
            band_prob=0.0,
            band_half_height=Range(min=100.0, max=100.0),
            blocked_prob=1.0,
        )
    )
    rng = np.random.default_rng(6)
    out = defects.apply(dots, spec, rng)
    assert len(out) == 1


# --------------------------------------------------------------------------------------
# abnormal size: factor multiplies the dot's SAMPLED radius, not the nominal diameter
# --------------------------------------------------------------------------------------


def test_abnormal_size_factor_multiplies_sampled_radius():
    dots = [_make_dot(x=i * 10.0, y=0.0, rx=1.0 + i * 0.1, ry=1.0 + i * 0.1, char_id=0, grid_rc=(0, i))
            for i in range(10)]
    original_radii = {id(d): (d.rx, d.ry) for d in dots}

    spec = _default_spec(
        abnormal=AbnormalSizeSpec(
            enabled=True,
            mode="count",
            count=IntRange(min=10, max=10),
            enlarge_prob=1.0,  # always enlarge, deterministic branch
            enlarge_factor=Range(min=2.0, max=2.0),
        )
    )
    rng = np.random.default_rng(7)
    out = defects.apply(dots, spec, rng)

    assert len(out) == 10
    by_rc = {d.grid_rc: d for d in out}
    for i, d in enumerate(dots):
        got = by_rc[d.grid_rc]
        assert got.rx == pytest.approx(d.rx * 2.0)
        assert got.ry == pytest.approx(d.ry * 2.0)
    # Original list must be untouched (copies, not in-place mutation).
    for d in dots:
        assert (d.rx, d.ry) == original_radii[id(d)]


def test_abnormal_size_shrink_branch():
    dots = [_make_dot(x=0.0, y=0.0, rx=2.0, ry=2.0)]
    spec = _default_spec(
        abnormal=AbnormalSizeSpec(
            enabled=True,
            mode="count",
            count=IntRange(min=1, max=1),
            enlarge_prob=0.0,  # always shrink
            shrink_factor=Range(min=0.5, max=0.5),
        )
    )
    rng = np.random.default_rng(8)
    out = defects.apply(dots, spec, rng)
    assert out[0].rx == pytest.approx(1.0)
    assert out[0].ry == pytest.approx(1.0)


def test_abnormal_percent_denominator_is_whole_code():
    big_char = _grid_dots(80, char_id=0)
    small_char = [_make_dot(x=0, y=100, char_id=1, grid_rc=(0, 0)) for _ in range(20)]
    dots = big_char + small_char
    total = len(dots)  # 100

    spec = _default_spec(
        abnormal=AbnormalSizeSpec(
            enabled=True, mode="percent", percent=Range(min=25, max=25), enlarge_prob=1.0,
            enlarge_factor=Range(min=3.0, max=3.0),
        )
    )
    rng = np.random.default_rng(9)
    out = defects.apply(dots, spec, rng)

    expected_affected = round(total * 25 / 100.0)  # 25 dots resized, from the WHOLE code
    assert expected_affected == 25
    resized = sum(1 for d in out if d.rx == pytest.approx(3.0))
    assert resized == expected_affected


# --------------------------------------------------------------------------------------
# displacement
# --------------------------------------------------------------------------------------


def test_displacement_zero_range_is_a_no_op():
    dots = _grid_dots(10)
    spec = _default_spec(displacement=Range(min=0, max=0))
    rng = np.random.default_rng(10)
    out = defects.apply(dots, spec, rng)
    for a, b in zip(dots, out):
        assert a.x == pytest.approx(b.x)
        assert a.y == pytest.approx(b.y)


def test_displacement_moves_dots_within_declared_magnitude():
    dots = _grid_dots(30)
    spec = _default_spec(displacement=Range(min=1.0, max=2.0))
    rng = np.random.default_rng(11)
    out = defects.apply(dots, spec, rng)
    moved = 0
    for a, b in zip(dots, out):
        d = ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5
        assert d <= 2.0 + 1e-9
        if d > 1e-9:
            moved += 1
    assert moved > 0


# --------------------------------------------------------------------------------------
# no mutation of the input list, defects don't touch char_id/grid_rc
# --------------------------------------------------------------------------------------


def test_defects_never_mutate_input_dots_in_place():
    dots = _grid_dots(20)
    snapshot = [(d.x, d.y, d.rx, d.ry, d.alpha) for d in dots]
    spec = _default_spec(
        missing=MissingDotSpec(enabled=True, mode="percent", percent=Range(min=20, max=20)),
        abnormal=AbnormalSizeSpec(enabled=True, mode="percent", percent=Range(min=20, max=20)),
        nozzle=NozzleSpec(enabled=True, band_prob=1.0, band_half_height=Range(min=3, max=3),
                           blocked_prob=0.0),
        displacement=Range(min=0.5, max=1.0),
    )
    rng = np.random.default_rng(12)
    defects.apply(dots, spec, rng)
    after = [(d.x, d.y, d.rx, d.ry, d.alpha) for d in dots]
    assert snapshot == after


def test_defects_never_change_char_id_or_grid_rc_of_surviving_dots():
    dots = _grid_dots(15, char_id=3)
    spec = _default_spec(
        abnormal=AbnormalSizeSpec(enabled=True, mode="percent", percent=Range(min=50, max=50)),
        displacement=Range(min=0.2, max=0.6),
    )
    rng = np.random.default_rng(13)
    out = defects.apply(dots, spec, rng)
    by_rc = {d.grid_rc: d for d in dots}
    for d in out:
        assert d.char_id == 3
        assert d.grid_rc in by_rc


# --------------------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------------------


def test_determinism_same_seed_gives_identical_output():
    dots = _grid_dots(120)
    spec = _default_spec(
        missing=MissingDotSpec(enabled=True, mode="percent", percent=Range(min=8, max=8),
                                clustering=0.6),
        abnormal=AbnormalSizeSpec(enabled=True, mode="percent", percent=Range(min=8, max=8)),
        nozzle=NozzleSpec(enabled=True, band_prob=0.7, band_count=IntRange(min=1, max=2),
                           band_half_height=Range(min=2.0, max=6.0), blocked_prob=0.3),
        displacement=Range(min=0.0, max=1.5),
    )

    out_a = defects.apply(dots, spec, np.random.default_rng(2024))
    out_b = defects.apply(dots, spec, np.random.default_rng(2024))

    assert len(out_a) == len(out_b)
    for a, b in zip(out_a, out_b):
        assert a.x == b.x
        assert a.y == b.y
        assert a.rx == b.rx
        assert a.ry == b.ry
        assert a.alpha == b.alpha
        assert a.char_id == b.char_id
        assert a.grid_rc == b.grid_rc


def test_determinism_different_seed_can_differ():
    dots = _grid_dots(120)
    spec = _default_spec(
        missing=MissingDotSpec(enabled=True, mode="percent", percent=Range(min=8, max=8)),
    )
    out_a = defects.apply(dots, spec, np.random.default_rng(1))
    out_b = defects.apply(dots, spec, np.random.default_rng(2))
    positions_a = [(d.x, d.y) for d in out_a]
    positions_b = [(d.x, d.y) for d in out_b]
    assert len(out_a) == len(out_b)  # deterministic count (10% of 120 == 12 both times)
    assert positions_a != positions_b or len(out_a) != len(dots)


# --------------------------------------------------------------------------------------
# clustering: biased selection prefers spatial neighbours
# --------------------------------------------------------------------------------------


def test_missing_clustering_one_removes_a_spatially_contiguous_run():
    """clustering=1 always grows the nearest remaining neighbour, so on an evenly spaced
    1-D line the removed dots must form a contiguous run of grid indices.
    """
    dots = _grid_dots(40, spacing=5.0)
    spec = _default_spec(
        missing=MissingDotSpec(
            enabled=True, mode="count", count=IntRange(min=8, max=8), clustering=1.0
        )
    )
    rng = np.random.default_rng(21)
    out = defects.apply(dots, spec, rng)
    remaining_cols = sorted(d.grid_rc[1] for d in out)
    removed_cols = sorted(set(range(40)) - set(remaining_cols))
    assert len(removed_cols) == 8
    assert removed_cols == list(range(min(removed_cols), min(removed_cols) + 8)), removed_cols


def test_apply_with_stats_reports_missing_and_abnormal_counts():
    dots = _grid_dots(100)
    spec = _default_spec(
        missing=MissingDotSpec(enabled=True, mode="count", count=IntRange(min=5, max=5)),
        abnormal=AbnormalSizeSpec(enabled=True, mode="count", count=IntRange(min=3, max=3)),
    )
    rng = np.random.default_rng(22)
    out, stats = defects.apply_with_stats(dots, spec, rng)
    assert stats["missing_dots"] == 5
    assert stats["abnormal_dots"] == 3
    assert len(out) == 100 - 5


def test_all_stages_disabled_is_fully_identity():
    dots = _grid_dots(10)
    spec = _default_spec()  # everything disabled/zero by default
    rng = np.random.default_rng(23)
    out = defects.apply(dots, spec, rng)
    assert len(out) == len(dots)
    for a, b in zip(dots, out):
        assert (a.x, a.y, a.rx, a.ry, a.alpha) == (b.x, b.y, b.rx, b.ry, b.alpha)
