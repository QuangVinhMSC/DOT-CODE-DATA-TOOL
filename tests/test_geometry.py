"""Tests for dotcode.core.geometry (plan.md §4.4, §4.5, §4.10).

``clip_polygon_to_image`` is checked against ``cv2.intersectConvexConvex`` -- an
independent, differently-implemented clipping algorithm -- rather than a hand-rolled
Sutherland-Hodgman that could share the same bug. ``canonicalise_quad`` is checked against
quads built by direct, closed-form rotation/mirror formulas, never by calling
``canonicalise_quad`` itself to produce the "expected" value.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from dotcode.core.geometry import canonicalise_quad, clip_polygon_to_image, polygon_area

RECT_W, RECT_H = 100.0, 100.0
IMAGE_RECT = np.array([[0, 0], [RECT_W, 0], [RECT_W, RECT_H], [0, RECT_H]], dtype=np.float32)


def _oracle_clip(poly: np.ndarray) -> tuple[float, int]:
    """Independent reference: OpenCV's convex-convex intersection.

    Returns ``(area, vertex_count)``; ``vertex_count == 0`` for an empty intersection.
    """
    area, pts = cv2.intersectConvexConvex(
        np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2), IMAGE_RECT.reshape(-1, 1, 2)
    )
    if pts is None or area <= 1e-6:
        return 0.0, 0
    return float(area), int(len(pts))


# Quads found by an offline random search over cv2.intersectConvexConvex, verified to
# clip against IMAGE_RECT to exactly 3 / 4 / 5 / 6 vertices respectively (see task report).
QUAD_3V = np.array(
    [[128.50339, 181.01122], [-38.394596, 142.55843], [-24.247597, 81.155716], [142.65038, 119.608505]],
    dtype=np.float32,
)
QUAD_4V = np.array(
    [[73.19264, 145.86267], [-9.597542, 83.86475], [-0.7951209, 72.11026], [81.99506, 134.10818]],
    dtype=np.float32,
)
QUAD_5V = np.array(
    [[142.96837, 119.25617], [17.826809, 47.946564], [48.29635, -5.5245776], [173.43791, 65.785034]],
    dtype=np.float32,
)
QUAD_6V = np.array(
    [[16.329596, 52.5966], [-0.025002476, 9.6184616], [141.39835, -44.197784], [157.75294, -1.2196455]],
    dtype=np.float32,
)


@pytest.mark.parametrize(
    "quad,expected_n",
    [(QUAD_3V, 3), (QUAD_4V, 4), (QUAD_5V, 5), (QUAD_6V, 6)],
)
def test_clip_matches_oracle_and_variable_vertex_count(quad, expected_n):
    oracle_area, oracle_n = _oracle_clip(quad)
    assert oracle_n == expected_n, "test fixture no longer matches the independent oracle"

    result = clip_polygon_to_image(quad, int(RECT_W), int(RECT_H))
    assert result is not None
    assert result.shape[0] == expected_n
    assert polygon_area(result) == pytest.approx(oracle_area, rel=1e-4, abs=1e-3)


def test_clip_fully_inside_returns_original_area():
    quad = np.array([[10, 10], [40, 10], [40, 30], [10, 30]], dtype=np.float32)
    result = clip_polygon_to_image(quad, 100, 100)
    assert result is not None
    assert result.shape[0] == 4
    assert polygon_area(result) == pytest.approx(polygon_area(quad), rel=1e-6)


def test_clip_fully_outside_returns_none():
    quad = np.array([[200, 200], [250, 200], [250, 250], [200, 250]], dtype=np.float32)
    assert clip_polygon_to_image(quad, 100, 100) is None


def test_clip_random_convex_polygons_match_oracle():
    rng = np.random.default_rng(123)
    for _ in range(200):
        n = int(rng.integers(3, 9))
        cx, cy = rng.uniform(-30, 130, 2)
        radius = rng.uniform(10, 120)
        angles = np.sort(rng.uniform(0, 2 * np.pi, n))
        poly = np.stack(
            [cx + radius * np.cos(angles), cy + radius * np.sin(angles)], axis=1
        ).astype(np.float32)

        oracle_area, oracle_n = _oracle_clip(poly)
        result = clip_polygon_to_image(poly, int(RECT_W), int(RECT_H))

        if oracle_n == 0:
            assert result is None
            continue
        assert result is not None
        assert polygon_area(result) == pytest.approx(oracle_area, rel=1e-3, abs=1e-2)


# --------------------------------------------------------------------------------------
# canonicalise_quad
# --------------------------------------------------------------------------------------


def _rotate(points: np.ndarray, angle_deg: float, center: np.ndarray) -> np.ndarray:
    th = np.deg2rad(angle_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (points - center) @ R.T + center


def test_canonicalise_quad_recovers_identity_past_90_degrees():
    # A non-square rectangle (20 x 8), clockwise TL, TR, BR, BL, ids 0..3.
    base = np.array([[0, 0], [20, 0], [20, 8], [0, 8]], dtype=np.float64)
    center = base.mean(axis=0)
    ids = np.array([0, 1, 2, 3])

    # Rotate past 90 degrees by a closed-form rotation -- this is the independently
    # derived "true" identity-ordered quad, computed without calling canonicalise_quad.
    rotated_identity_order = _rotate(base, 137.0, center)

    # Simulate what minAreaRect hands back: the same 4 points with NO correspondence to
    # the input order (here: reversed and rolled).
    rect_pts = rotated_identity_order[::-1].copy()
    rect_pts = np.roll(rect_pts, 2, axis=0)

    out_quad, out_ids = canonicalise_quad(rect_pts, rotated_identity_order, ids)

    assert np.allclose(out_quad, rotated_identity_order, atol=1e-6)
    assert np.array_equal(out_ids, ids)


def test_canonicalise_quad_recovers_identity_under_flip():
    base = np.array([[0, 0], [20, 0], [20, 8], [0, 8]], dtype=np.float64)
    ids = np.array([0, 1, 2, 3])

    # Horizontal mirror about x=10: reverses winding (clockwise -> counter-clockwise), but
    # each corner id still identifies the SAME physical corner (id 0 is still the corner
    # that started top-left in the character's own frame, just relocated by the mirror).
    flipped_identity_order = base.copy()
    flipped_identity_order[:, 0] = 20.0 - flipped_identity_order[:, 0]
    id_to_point = {int(i): flipped_identity_order[k] for k, i in enumerate(ids)}

    # Shuffle order the way minAreaRect would.
    rect_pts = np.roll(flipped_identity_order, 1, axis=0)

    out_quad, out_ids = canonicalise_quad(rect_pts, flipped_identity_order, ids)

    # Corner identity survives the flip: every id still maps to its correct point,
    # regardless of the output's start index / winding direction.
    for k, i in enumerate(out_ids):
        assert np.allclose(out_quad[k], id_to_point[int(i)], atol=1e-6)
    assert set(int(i) for i in out_ids) == {0, 1, 2, 3}

    # Winding must be restored to clockwise (positive signed area, y-down frame), even
    # though the reference itself (a mirrored quad) is counter-clockwise.
    from dotcode.core.geometry import signed_area

    assert signed_area(out_quad) > 0


def test_canonicalise_quad_custom_ids_roll_to_lowest():
    base = np.array([[0, 0], [20, 0], [20, 8], [0, 8]], dtype=np.float64)
    ids = np.array([5, 2, 9, 7])  # lowest id (2) is at index 1
    rect_pts = np.roll(base, -3, axis=0)  # arbitrary reorder, winding preserved

    out_quad, out_ids = canonicalise_quad(rect_pts, base, ids)

    assert out_ids[0] == 2
    assert np.array_equal(out_quad[0], base[1])
