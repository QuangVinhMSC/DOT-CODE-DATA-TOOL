"""Tests for dotcode.core.transform (plan.md §4.4, §4.5).

``layout.py`` is being written concurrently by another agent, so every ``Layout`` here is
built directly from ``types.py`` dataclasses with hand-made quads, per the task brief.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from dotcode.core import geometry as geo
from dotcode.core import transform as tr
from dotcode.core.dots import Dot
from dotcode.core.models import BackgroundSpec, DeformSpec, GeometricSpec, Range
from dotcode.core.types import (
    CharacterGeometry,
    CharInstance,
    CodeInstance,
    GroupGeometry,
    Layout,
    LineInstance,
)


# ---------------------------------------------------------------------------------------
# Layout builder -- mixed rows x cols so the (row, col) grid can't hide a transposition.
# ---------------------------------------------------------------------------------------


def _make_layout(
    char_quads: list[np.ndarray], dots_per_char: list[list[Dot]]
) -> Layout:
    """Build a Layout with N side-by-side characters, each with its own quad and dots."""
    chars: list[CharInstance] = []
    all_dots: list[Dot] = []
    for i, (quad, dots) in enumerate(zip(char_quads, dots_per_char)):
        geom = CharacterGeometry(
            nominal_quad=quad.copy().astype(np.float32),
            transformed_quad=quad.copy().astype(np.float32),
            corner_ids=np.array([0, 1, 2, 3]),
        )
        chars.append(
            CharInstance(
                id=i,
                char=chr(ord("A") + i),
                class_id=i,
                line_id=0,
                slot=i,
                geometry=geom,
                total_dots=len(dots),
                visible_dots=len(dots),
            )
        )
        all_dots.extend(dots)

    all_x = np.concatenate([q[:, 0] for q in char_quads])
    all_y = np.concatenate([q[:, 1] for q in char_quads])
    code_quad = np.array(
        [
            [all_x.min(), all_y.min()],
            [all_x.max(), all_y.min()],
            [all_x.max(), all_y.max()],
            [all_x.min(), all_y.max()],
        ],
        dtype=np.float32,
    )
    line_geom = GroupGeometry(
        nominal_quad=code_quad.copy(), transformed_quad=code_quad.copy(),
        corner_ids=np.array([0, 1, 2, 3]),
    )
    line = LineInstance(
        line_id=0, text="".join(c.char for c in chars), char_ids=[c.id for c in chars],
        geometry=line_geom,
    )
    code_geom = GroupGeometry(
        nominal_quad=code_quad.copy(), transformed_quad=code_quad.copy(),
        corner_ids=np.array([0, 1, 2, 3]),
    )
    code = CodeInstance(text=line.text, geometry=code_geom)
    return Layout(dots=all_dots, chars=chars, lines=[line], code=code)


def _dot(x, y, rx=1.0, ry=1.0, angle=0.0, char_id=0, rc=(0, 0)) -> Dot:
    return Dot(
        x=x, y=y, rx=rx, ry=ry, angle=angle, alpha=1.0, gray_mul=1.0, char_id=char_id,
        grid_rc=rc,
    )


def _two_char_layout() -> Layout:
    """Two characters with DIFFERENT matrix shapes (7x5 'A' vs 1x5 '-') -- rows != cols,
    and rows != cols differs *between* characters too, so a transposition bug would show
    up as a shape/position mismatch rather than being invisible."""
    quad_a = np.array([[0, 0], [20, 0], [20, 28], [0, 28]], dtype=np.float64)  # tall, 5x7
    quad_dash = np.array([[20, 20], [40, 20], [40, 24], [20, 24]], dtype=np.float64)  # short, 5x1

    dots_a = [
        _dot(4 + c * 4, 4 + r * 4, char_id=0, rc=(r, c)) for r in range(7) for c in range(5)
    ]
    dots_dash = [_dot(24 + c * 4, 22, char_id=1, rc=(0, c)) for c in range(5)]

    return _make_layout([quad_a, quad_dash], [dots_a, dots_dash])


# ---------------------------------------------------------------------------------------
# build_homography / apply_h
# ---------------------------------------------------------------------------------------


def test_h_inverse_roundtrip():
    spec = GeometricSpec(
        rotation=Range(min=15, max=15),
        aspect=Range(min=1.2, max=1.2),
        shear_x=Range(min=5, max=5),
        shear_y=Range(min=-3, max=-3),
        perspective=Range(min=0.2, max=0.2),
    )
    rng = np.random.default_rng(0)
    H = tr.build_homography(spec, rng, (100.0, 40.0))
    pts = np.array([[10.0, 10.0], [90.0, 5.0], [50.0, 35.0], [0.0, 0.0], [100.0, 40.0]])
    mapped = geo.apply_h_points(H, pts)
    back = geo.apply_h_points(np.linalg.inv(H), mapped)
    assert np.allclose(back, pts, atol=1e-6)


def test_build_homography_is_deterministic():
    spec = GeometricSpec(
        rotation=Range(min=-30, max=30),
        aspect=Range(min=0.8, max=1.3),
        shear_x=Range(min=-10, max=10),
        shear_y=Range(min=-10, max=10),
        perspective=Range(min=0.0, max=0.4),
        flip_h_prob=0.5,
        flip_v_prob=0.5,
    )
    H1 = tr.build_homography(spec, np.random.default_rng(42), (80.0, 30.0))
    H2 = tr.build_homography(spec, np.random.default_rng(42), (80.0, 30.0))
    assert np.array_equal(H1, H2)


def test_aspect_preserves_code_area_when_isolated():
    # Only `aspect` active: a affects the code footprint's *proportions*, not its area.
    spec = GeometricSpec(aspect=Range(min=2.25, max=2.25))
    rng = np.random.default_rng(5)
    code_size = (40.0, 20.0)
    H = tr.build_homography(spec, rng, code_size)
    quad = np.array([[0, 0], [40, 0], [40, 20], [0, 20]], dtype=np.float64)
    warped = geo.apply_h_points(H, quad)
    assert geo.polygon_area(warped) == pytest.approx(geo.polygon_area(quad), rel=1e-6)


def test_perspective_at_p_half_produces_measurable_trapezoid():
    spec = GeometricSpec(perspective=Range(min=0.5, max=0.5))
    rng = np.random.default_rng(2)
    code_size = (100.0, 50.0)
    H = tr.build_homography(spec, rng, code_size)
    quad = np.array([[0, 0], [100, 0], [100, 50], [0, 50]], dtype=np.float64)
    warped = geo.apply_h_points(H, quad)
    top = np.hypot(*(warped[1] - warped[0]))
    bottom = np.hypot(*(warped[2] - warped[3]))
    left = np.hypot(*(warped[3] - warped[0]))
    right = np.hypot(*(warped[2] - warped[1]))
    h_ratio = max(top, bottom) / min(top, bottom)
    v_ratio = max(left, right) / min(left, right)
    assert max(h_ratio, v_ratio) > 1.1


def test_ellipse_jacobian_matches_bruteforce_circle_warp():
    spec = GeometricSpec(
        rotation=Range(min=20, max=20),
        aspect=Range(min=1.5, max=1.5),
        shear_x=Range(min=10, max=10),
        perspective=Range(min=0.3, max=0.3),
    )
    rng = np.random.default_rng(1)
    code_size = (100.0, 60.0)
    H = tr.build_homography(spec, rng, code_size)

    cx, cy, r = 60.0, 25.0, 3.0
    theta = np.linspace(0.0, 2 * np.pi, 1440, endpoint=False)
    circle = np.stack([cx + r * np.cos(theta), cy + r * np.sin(theta)], axis=1)
    warped = geo.apply_h_points(H, circle).astype(np.float32)

    # Brute-force reference: the tightest rectangle enclosing the warped circle samples.
    # For a (near-)ellipse this rectangle's sides are exactly 2*rx and 2*ry.
    rect = geo.min_area_quad(warped)
    side_a = np.hypot(*(rect[1] - rect[0]))
    side_b = np.hypot(*(rect[2] - rect[1]))
    brute_major, brute_minor = max(side_a, side_b) / 2.0, min(side_a, side_b) / 2.0

    J = geo.jacobian_at(H, cx, cy)
    rx2, ry2, _ = geo.transform_ellipse(r, r, 0.0, J)
    exact_major, exact_minor = max(rx2, ry2), min(rx2, ry2)

    assert abs(exact_major - brute_major) / brute_major < 0.02
    assert abs(exact_minor - brute_minor) / brute_minor < 0.02


def test_apply_h_nominal_quad_untouched():
    layout = _two_char_layout()
    nominal_before = [c.geometry.nominal_quad.copy() for c in layout.chars]
    spec = GeometricSpec(rotation=Range(min=25, max=25), perspective=Range(min=0.2, max=0.2))
    H = tr.build_homography(spec, np.random.default_rng(3), layout.code_size())
    tr.apply_h(layout, H)
    for c, before in zip(layout.chars, nominal_before):
        assert np.array_equal(c.geometry.nominal_quad, before)


def test_apply_h_case_c_matches_independent_computation():
    """Case (C): transformed_quad must equal H . nominal_corner, computed independently
    of apply_h, for every tracked geometry (chars, line, code)."""
    layout = _two_char_layout()
    nominal_quads = {id(c): c.geometry.transformed_quad.copy() for c in layout.chars}
    line_nominal = layout.lines[0].geometry.transformed_quad.copy()
    code_nominal = layout.code.geometry.transformed_quad.copy()

    spec = GeometricSpec(
        rotation=Range(min=25, max=25),
        aspect=Range(min=1.3, max=1.3),
        shear_x=Range(min=8, max=8),
        perspective=Range(min=0.2, max=0.2),
    )
    H = tr.build_homography(spec, np.random.default_rng(3), layout.code_size())
    tr.apply_h(layout, H)

    for c in layout.chars:
        expected = geo.apply_h_points(H, nominal_quads[id(c)].astype(np.float64))
        assert np.allclose(c.geometry.transformed_quad, expected, atol=1e-4)

    expected_line = geo.apply_h_points(H, line_nominal.astype(np.float64))
    assert np.allclose(layout.lines[0].geometry.transformed_quad, expected_line, atol=1e-4)

    expected_code = geo.apply_h_points(H, code_nominal.astype(np.float64))
    assert np.allclose(layout.code.geometry.transformed_quad, expected_code, atol=1e-4)


def test_apply_h_dot_centers_match_independent_computation():
    layout = _two_char_layout()
    dot_xy_before = np.array([[d.x, d.y] for d in layout.dots])
    spec = GeometricSpec(rotation=Range(min=-40, max=-40), perspective=Range(min=0.15, max=0.15))
    H = tr.build_homography(spec, np.random.default_rng(9), layout.code_size())
    tr.apply_h(layout, H)
    expected = geo.apply_h_points(H, dot_xy_before)
    actual = np.array([[d.x, d.y] for d in layout.dots])
    assert np.allclose(actual, expected, atol=1e-6)


def test_apply_h_dots_false_leaves_dots_untouched():
    layout = _two_char_layout()
    dots_before = [(d.x, d.y, d.rx, d.ry, d.angle) for d in layout.dots]
    spec = GeometricSpec(rotation=Range(min=30, max=30))
    H = tr.build_homography(spec, np.random.default_rng(4), layout.code_size())
    tr.apply_h(layout, H, dots=False)
    dots_after = [(d.x, d.y, d.rx, d.ry, d.angle) for d in layout.dots]
    assert dots_before == dots_after
    # Geometry still moved.
    assert not np.allclose(layout.code.geometry.transformed_quad, layout.code.geometry.nominal_quad)


def test_apply_h_rejects_degenerate_h():
    pts = np.array([[0.0, 0.0], [10.0, 0.0]])
    # H that sends (10, 0) to w == 0.
    H = np.array([[1, 0, 0], [0, 1, 0], [-0.1, 0, 1]], dtype=np.float64)
    with pytest.raises(ValueError):
        geo.apply_h_points(H, pts)


def test_resample_homography_avoids_degenerate_draw():
    # perspective strong enough that some draws are degenerate for a probe far from centre.
    spec = GeometricSpec(perspective=Range(min=0.6, max=0.6))
    code_size = (20.0, 20.0)
    probe = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], dtype=np.float64)
    H, n_resamples = tr.resample_homography(
        spec, np.random.default_rng(11), code_size, probe, max_tries=32
    )
    assert n_resamples >= 0
    # Whatever H came back, it must map the probe without raising.
    geo.apply_h_points(H, probe)


# ---------------------------------------------------------------------------------------
# build_deformation / deform
# ---------------------------------------------------------------------------------------


def test_build_deformation_is_deterministic():
    spec = DeformSpec(
        arc=Range(min=5, max=25),
        wave_amplitude=Range(min=1, max=4),
        wave_length=Range(min=10, max=40),
        wave_phase=Range(min=0, max=6.28),
        elastic_alpha=Range(min=1, max=3),
        elastic_sigma=Range(min=4, max=10),
    )
    bg = BackgroundSpec()
    f1 = tr.build_deformation(spec, bg, np.random.default_rng(7), (80.0, 30.0))
    f2 = tr.build_deformation(spec, bg, np.random.default_rng(7), (80.0, 30.0))
    assert f1.arc_theta == f2.arc_theta
    assert f1.wave_amplitude == f2.wave_amplitude
    assert f1.wave_length == f2.wave_length
    assert f1.wave_phase == f2.wave_phase
    assert f1.elastic_alpha == f2.elastic_alpha
    assert f1.elastic_sigma == f2.elastic_sigma
    assert np.array_equal(f1._dx_field, f2._dx_field)
    assert np.array_equal(f1._dy_field, f2._dy_field)

    pts = np.array([[1.0, 2.0], [30.0, 15.0], [79.0, 29.0]])
    assert np.array_equal(f1.apply(pts), f2.apply(pts))


def test_deform_same_seed_twice_gives_identical_layout():
    def run():
        layout = _two_char_layout()
        spec = DeformSpec(
            arc=Range(min=10, max=10),
            wave_amplitude=Range(min=3, max=3),
            wave_length=Range(min=12, max=12),
            wave_phase=Range(min=1.0, max=1.0),
            elastic_alpha=Range(min=2, max=2),
            elastic_sigma=Range(min=5, max=5),
        )
        bg = BackgroundSpec()
        field = tr.build_deformation(spec, bg, np.random.default_rng(21), layout.code_size())
        return tr.deform(layout, field)

    l1, l2 = run(), run()
    for c1, c2 in zip(l1.chars, l2.chars):
        assert np.array_equal(c1.geometry.transformed_quad, c2.geometry.transformed_quad)
    for d1, d2 in zip(l1.dots, l2.dots):
        assert (d1.x, d1.y, d1.rx, d1.ry, d1.angle) == (d2.x, d2.y, d2.rx, d2.ry, d2.angle)


def test_deform_inherits_background_arc_when_hinted():
    spec = DeformSpec(arc=Range(min=0, max=0))  # spec's own arc is deterministic zero
    bg = BackgroundSpec(arc_hint=Range(min=40, max=40))
    field = tr.build_deformation(spec, bg, np.random.default_rng(0), (50.0, 20.0))
    assert field.arc_theta == pytest.approx(np.deg2rad(40.0))


def test_deform_ignores_background_arc_when_not_inherited():
    spec = DeformSpec(arc=Range(min=0, max=0), inherit_background_arc=False)
    bg = BackgroundSpec(arc_hint=Range(min=40, max=40))
    field = tr.build_deformation(spec, bg, np.random.default_rng(0), (50.0, 20.0))
    assert field.arc_theta == 0.0


def test_deform_nominal_quad_untouched():
    layout = _two_char_layout()
    nominal_before = [c.geometry.nominal_quad.copy() for c in layout.chars]
    spec = DeformSpec(wave_amplitude=Range(min=3, max=3), wave_length=Range(min=15, max=15))
    field = tr.build_deformation(spec, BackgroundSpec(), np.random.default_rng(2), layout.code_size())
    tr.deform(layout, field)
    for c, before in zip(layout.chars, nominal_before):
        assert np.array_equal(c.geometry.nominal_quad, before)


def test_deform_case_d_high_frequency_wave_matches_hand_computation():
    """Case (D): sweep the high-frequency end of wave_length (lambda ~ character width)
    so fixed-rate (8/edge) densification cannot pass vacuously -- it would cut inside the
    true deformed region for a wave this tight."""
    quad = np.array([[0, 0], [40, 0], [40, 10], [0, 10]], dtype=np.float64)  # 40 wide
    dots = [_dot(20.0, 5.0, char_id=0)]
    layout = _make_layout([quad], [dots])

    wave_length = 8.0  # << 40: several full periods across one edge
    spec = DeformSpec(
        arc=Range(min=0, max=0),
        wave_amplitude=Range(min=4, max=4),
        wave_length=Range(min=wave_length, max=wave_length),
        wave_phase=Range(min=0.3, max=0.3),
        elastic_alpha=Range(min=0, max=0),
        elastic_sigma=Range(min=10, max=10),
    )
    bg = BackgroundSpec()
    field = tr.build_deformation(spec, bg, np.random.default_rng(5), layout.code_size())
    deformed_layout = tr.deform(layout, field)
    got_quad = deformed_layout.chars[0].geometry.transformed_quad

    # --- Fully independent hand computation, mirroring the plan's literal formula but
    # calling neither `deform` nor the module's private `_deform_quad`/`_densify_edges`. ---
    origin = np.array([quad[:, 0].min(), quad[:, 1].min()])

    def map_fn(pts: np.ndarray) -> np.ndarray:
        return field.apply(pts - origin) + origin

    min_scale = max(min(field.wave_length, field.elastic_sigma), 1e-6)
    edge_pts = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        edge_len = float(np.hypot(*(b - a)))
        n = int(np.clip(np.ceil(4.0 * edge_len / min_scale), 8, 64))
        t = np.linspace(0.0, 1.0, n)[:, None]
        edge_pts.append(a * (1 - t) + b * t)
    edge_pts = np.concatenate(edge_pts, axis=0)

    # Sanity: the high-frequency wave really does force n above the 8-sample floor.
    n_top_edge = int(np.clip(np.ceil(4.0 * 40.0 / min_scale), 8, 64))
    assert n_top_edge > 8

    deformed_samples = map_fn(edge_pts)
    rect = geo.min_area_quad(deformed_samples.astype(np.float32))
    deformed_corners = map_fn(quad)
    expected_quad, expected_ids = geo.canonicalise_quad(rect, deformed_corners, np.array([0, 1, 2, 3]))

    assert np.allclose(got_quad, expected_quad, atol=1e-3)
    assert np.array_equal(deformed_layout.chars[0].geometry.corner_ids, expected_ids)

    # The recovered quad must actually contain the deformed corners (it is their
    # minimum-area bounding rectangle by construction).
    for pt in deformed_corners:
        d = cv2.pointPolygonTest(got_quad.astype(np.float32).reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), True)
        assert d >= -1e-2


def test_deform_undersampling_would_cut_inside_region_at_8_per_edge():
    """Demonstrates why adaptive densification matters: at a fixed 8 samples/edge, the
    recovered quad for a high-frequency wave is measurably smaller than the adaptively
    densified (correct) one."""
    quad = np.array([[0, 0], [80, 0], [80, 10], [0, 10]], dtype=np.float64)
    origin = np.array([0.0, 0.0])
    wave_length = 6.0
    spec = DeformSpec(
        wave_amplitude=Range(min=5, max=5),
        wave_length=Range(min=wave_length, max=wave_length),
        wave_phase=Range(min=0.0, max=0.0),
        elastic_alpha=Range(min=0, max=0),
    )
    field = tr.build_deformation(spec, BackgroundSpec(), np.random.default_rng(1), (80.0, 10.0))

    def map_fn(pts):
        return field.apply(pts - origin) + origin

    def fit(n_per_edge):
        pts = []
        for i in range(4):
            a, b = quad[i], quad[(i + 1) % 4]
            t = np.linspace(0.0, 1.0, n_per_edge)[:, None]
            pts.append(a * (1 - t) + b * t)
        pts = np.concatenate(pts, axis=0)
        deformed = map_fn(pts)
        return geo.polygon_area(geo.min_area_quad(deformed.astype(np.float32)))

    min_scale = max(min(field.wave_length, field.elastic_sigma), 1e-6)
    n_adaptive = int(np.clip(np.ceil(4.0 * 80.0 / min_scale), 8, 64))
    assert n_adaptive > 8

    area_fixed_8 = fit(8)
    area_adaptive = fit(n_adaptive)
    assert area_adaptive > area_fixed_8 * 1.01


def test_deform_dot_radii_change_under_wave():
    quad = np.array([[0, 0], [40, 0], [40, 10], [0, 10]], dtype=np.float64)
    dots = [_dot(20.0, 5.0, rx=1.5, ry=1.5, char_id=0)]
    layout = _make_layout([quad], [dots])
    spec = DeformSpec(
        wave_amplitude=Range(min=6, max=6), wave_length=Range(min=8, max=8),
        wave_phase=Range(min=0.5, max=0.5),
    )
    field = tr.build_deformation(spec, BackgroundSpec(), np.random.default_rng(3), layout.code_size())
    tr.deform(layout, field)
    d = layout.dots[0]
    # A steep wave shears a circular dot into a visibly non-circular ellipse.
    assert abs(d.rx - d.ry) > 1e-3


def test_deform_mixed_matrix_shapes_geometry_advances_independently():
    """rows != cols across two characters -- their quads must deform independently and
    not get swapped or transposed onto each other."""
    layout = _two_char_layout()
    spec = DeformSpec(
        arc=Range(min=15, max=15),
        wave_amplitude=Range(min=2, max=2),
        wave_length=Range(min=10, max=10),
        wave_phase=Range(min=0.0, max=0.0),
    )
    field = tr.build_deformation(spec, BackgroundSpec(), np.random.default_rng(6), layout.code_size())
    tr.deform(layout, field)

    q_a = layout.chars[0].geometry.transformed_quad
    q_dash = layout.chars[1].geometry.transformed_quad
    # The tall 'A' quad must remain taller than the short '-' quad after deformation.
    height_a = q_a[:, 1].max() - q_a[:, 1].min()
    height_dash = q_dash[:, 1].max() - q_dash[:, 1].min()
    assert height_a > height_dash
