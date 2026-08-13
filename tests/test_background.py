"""Tests for dotcode.core.background (plan.md §2.6, §4.7).

Inputs are constructed directly with numpy -- no ``layout.py``/``polygons.py``/
``transform.py``/``defects.py``/``pipeline.py`` imports, which other agents are writing
concurrently.
"""

from __future__ import annotations

import numpy as np
import pytest
import cv2

from dotcode.core import background
from dotcode.core.geometry import apply_h_points
from dotcode.core.models import BackgroundSpec, Range, IntRange


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _make_alpha(h: int, w: int) -> np.ndarray:
    """A plausible ink alpha map: a filled ellipse blob, not all-zero/all-one."""
    alpha = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        alpha,
        center=(w // 2, h // 2),
        axes=(max(1, w // 3), max(1, h // 4)),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=1.0,
        thickness=-1,
    )
    return alpha


# ------------------------------------------------------------------------------------------
# Materials
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("material", ["carton", "paper", "plastic", "metal"])
def test_material_produces_plausible_image_of_requested_size(material):
    out_w, out_h = 200, 120  # w != h to catch a shape transposition
    spec = BackgroundSpec(mode="synthetic", material=material, out_size=(out_w, out_h))
    alpha = _make_alpha(60, 40)

    img, m_total, info = background.compose(alpha, None, spec, _rng(1), _rng(2))

    assert img.shape == (out_h, out_w, 3)
    assert img.dtype == np.uint8
    assert m_total.shape == (3, 3)
    # plausible: not a flat/degenerate image
    assert img.std() > 0.5
    assert info["material"] == material


def test_metal_resolves_to_light_polarity_under_auto():
    spec = BackgroundSpec(mode="synthetic", material="metal", ink_polarity="auto", out_size=(80, 60))
    alpha = _make_alpha(30, 20)
    _, _, info = background.compose(alpha, None, spec, _rng(1), _rng(2))
    assert info["polarity"] == "light"


@pytest.mark.parametrize("material", ["carton", "paper", "plastic"])
def test_non_metal_materials_resolve_to_dark_polarity_under_auto(material):
    spec = BackgroundSpec(mode="synthetic", material=material, ink_polarity="auto", out_size=(80, 60))
    alpha = _make_alpha(30, 20)
    _, _, info = background.compose(alpha, None, spec, _rng(1), _rng(2))
    assert info["polarity"] == "dark"


# ------------------------------------------------------------------------------------------
# images mode: G5 determinism regardless of directory iteration order
# ------------------------------------------------------------------------------------------


def test_images_mode_listing_is_sorted_regardless_of_raw_listdir_order(tmp_path, monkeypatch):
    names = ["banana.png", "apple.png", "cherry.png", "date.jpg"]
    for n in names:
        cv2.imwrite(str(tmp_path / n), np.full((30, 30, 3), 100, dtype=np.uint8))

    real_listdir = background.os.listdir

    def reversed_listdir(path):
        return list(reversed(real_listdir(path)))

    monkeypatch.setattr(background.os, "listdir", reversed_listdir)
    reversed_order_listing = background._list_images(str(tmp_path))

    monkeypatch.setattr(background.os, "listdir", real_listdir)
    natural_order_listing = background._list_images(str(tmp_path))

    assert reversed_order_listing == natural_order_listing
    assert reversed_order_listing == sorted(reversed_order_listing)


def test_images_mode_pick_is_stable_under_shuffled_listdir(tmp_path, monkeypatch):
    names = ["z.png", "m.png", "a.png"]
    colors = [30, 150, 220]
    for n, c in zip(names, colors):
        cv2.imwrite(str(tmp_path / n), np.full((50, 50, 3), c, dtype=np.uint8))

    spec = BackgroundSpec(mode="images", image_dir=str(tmp_path), out_size=(40, 40))
    alpha = _make_alpha(20, 15)

    real_listdir = background.os.listdir

    def shuffled_listdir(path):
        result = real_listdir(path)
        return [result[-1], *result[:-1]]  # rotate -- a different raw OS order

    _, _, info_natural = background.compose(alpha, None, spec, _rng(42), _rng(1))

    monkeypatch.setattr(background.os, "listdir", shuffled_listdir)
    _, _, info_shuffled = background.compose(alpha, None, spec, _rng(42), _rng(1))

    assert info_natural["background_file"] == info_shuffled["background_file"]


# ------------------------------------------------------------------------------------------
# min_contrast retry
# ------------------------------------------------------------------------------------------


def test_min_contrast_retry_fires_and_is_recorded():
    # Background and ink both pinned to the same gray -> contrast can never satisfy
    # min_contrast, so the retry loop must run to its 8-try cap every time.
    spec = BackgroundSpec(
        mode="solid",
        solid_gray=Range(min=128.0, max=128.0),
        ink_gray=Range(min=128.0, max=128.0),
        min_contrast=0.5,
        out_size=(60, 60),
    )
    alpha = _make_alpha(20, 15)
    _, _, info = background.compose(alpha, None, spec, _rng(5), _rng(6))
    assert info["contrast_retries"] == 8


def test_min_contrast_retry_does_not_fire_when_contrast_is_already_satisfied():
    spec = BackgroundSpec(
        mode="solid",
        solid_gray=Range(min=250.0, max=250.0),
        ink_gray=Range(min=0.0, max=0.0),
        min_contrast=0.15,
        out_size=(60, 60),
    )
    alpha = _make_alpha(20, 15)
    _, _, info = background.compose(alpha, None, spec, _rng(5), _rng(6))
    assert info["contrast_retries"] == 0


# ------------------------------------------------------------------------------------------
# allow_offscreen
# ------------------------------------------------------------------------------------------


def test_allow_offscreen_false_keeps_code_quad_in_frame():
    out_w, out_h = 100, 80
    spec = BackgroundSpec(
        mode="solid",
        out_size=(out_w, out_h),
        code_scale=Range(min=0.2, max=0.2),
        code_pos_x=Range(min=-0.3, max=1.3),  # deliberately allows off-frame draws
        code_pos_y=Range(min=-0.3, max=1.3),
        allow_offscreen=False,
    )
    alpha = _make_alpha(20, 15)

    for seed in range(20):
        _, m_total, info = background.compose(alpha, None, spec, _rng(seed), _rng(seed + 100))
        corners = np.array([[0, 0], [15, 0], [0, 20], [15, 20]], dtype=np.float64)
        mapped = apply_h_points(m_total, corners)
        assert mapped[:, 0].min() >= -1e-6
        assert mapped[:, 0].max() <= out_w + 1e-6
        assert mapped[:, 1].min() >= -1e-6
        assert mapped[:, 1].max() <= out_h + 1e-6


# ------------------------------------------------------------------------------------------
# M_total correctness -- the misalignment tripwire
# ------------------------------------------------------------------------------------------


def test_m_total_maps_code_quad_onto_the_composited_ink():
    # Code-space geometry: a rectangle from (10, 20) to (50, 80).
    dot_extent_bbox = (10.0, 20.0, 50.0, 80.0)
    code_quad = np.array([[10.0, 20.0], [50.0, 20.0], [50.0, 80.0], [10.0, 80.0]])

    origin, (w, h) = background.ink_canvas_size(dot_extent_bbox, code_quad)
    assert (w, h) == (40, 60)
    assert origin == (10.0, 20.0)

    # Ink canvas (ink-canvas frame): a filled disk in the middle of the buffer.
    ink_alpha = np.zeros((h, w), dtype=np.float32)
    cv2.circle(ink_alpha, (w // 2, h // 2), min(w, h) // 3, 1.0, thickness=-1)

    spec = BackgroundSpec(
        mode="solid",
        solid_gray=Range(min=200.0, max=200.0),
        out_size=(300, 300),
        code_scale=Range(min=0.3, max=0.3),
        code_pos_x=Range(min=0.5, max=0.5),
        code_pos_y=Range(min=0.5, max=0.5),
        ink_gray=Range(min=0.0, max=0.0),
        ink_opacity=Range(min=1.0, max=1.0),
        blend="normal",
        min_contrast=0.0,
    )

    img, m_total, info = background.compose(
        ink_alpha, None, spec, _rng(1), _rng(2), ink_origin=origin
    )
    assert info["contrast_retries"] == 0

    mapped_quad = apply_h_points(m_total, code_quad).astype(np.float32)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark_mask = gray < 190.0  # ink_gray=0 painted onto solid_gray=200 background
    assert dark_mask.any(), "compose produced no visible ink -- cannot test alignment"
    ys, xs = np.nonzero(dark_mask)
    centroid = (float(xs.mean()), float(ys.mean()))

    inside = cv2.pointPolygonTest(mapped_quad, centroid, False)
    assert inside >= 0, (
        f"ink centroid {centroid} lands outside the M_total-mapped code quad "
        f"{mapped_quad.tolist()} -- label misalignment"
    )


def test_m_total_is_deterministic_for_same_seeds():
    dot_extent_bbox = (0.0, 0.0, 30.0, 20.0)
    code_quad = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 20.0], [0.0, 20.0]])
    origin, (w, h) = background.ink_canvas_size(dot_extent_bbox, code_quad)
    alpha = _make_alpha(h, w)
    spec = BackgroundSpec(mode="synthetic", material="carton", out_size=(120, 90))

    img1, m1, _ = background.compose(alpha, None, spec, _rng(9), _rng(10), ink_origin=origin)
    img2, m2, _ = background.compose(alpha, None, spec, _rng(9), _rng(10), ink_origin=origin)

    assert np.array_equal(img1, img2)
    assert np.array_equal(m1, m2)
