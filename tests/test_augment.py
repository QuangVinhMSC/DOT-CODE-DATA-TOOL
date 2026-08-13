"""Tests for dotcode.core.augment (plan.md §2.5, §4.8).

Inputs are constructed directly with numpy -- no ``layout.py``/``polygons.py``/
``transform.py``/``defects.py``/``pipeline.py`` imports, which other agents are writing
concurrently.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from dotcode.core import augment, background
from dotcode.core.models import (
    BackgroundSpec,
    ImageAugProbs,
    ImageAugSpec,
    InkAugProbs,
    InkAugSpec,
    IntRange,
    Range,
)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _disk_alpha(h: int = 40, w: int = 40, r: int = 8) -> np.ndarray:
    alpha = np.zeros((h, w), dtype=np.float32)
    cv2.circle(alpha, (w // 2, h // 2), r, 1.0, thickness=-1)
    return alpha


# ------------------------------------------------------------------------------------------
# run_ink: neither function may take a Layout -- structural check via signature inspection.
# ------------------------------------------------------------------------------------------


def test_run_ink_and_run_image_signatures_have_no_layout_parameter():
    import inspect

    for fn in (augment.run_ink, augment.run_image):
        params = list(inspect.signature(fn).parameters)
        assert "layout" not in [p.lower() for p in params]
        assert len(params) == 3


# ------------------------------------------------------------------------------------------
# run_ink: dilate grows, erode shrinks -- same direction for dark and light polarity.
# ------------------------------------------------------------------------------------------


def test_dilate_grows_ink_area():
    alpha = _disk_alpha()
    spec = InkAugSpec(
        dilate=Range(min=2.0, max=2.0),
        each_prob=InkAugProbs(dilate=1.0),
    )
    out = augment.run_ink(alpha, spec, _rng(1))
    assert out.dtype == np.float32
    assert (out > 0).sum() > (alpha > 0).sum()


def test_erode_shrinks_ink_area():
    alpha = _disk_alpha()
    spec = InkAugSpec(
        erode=Range(min=2.0, max=2.0),
        each_prob=InkAugProbs(erode=1.0),
    )
    out = augment.run_ink(alpha, spec, _rng(1))
    assert (out > 0).sum() < (alpha > 0).sum()


def test_dilate_no_op_at_prob_zero():
    alpha = _disk_alpha()
    spec = InkAugSpec(dilate=Range(min=3.0, max=3.0), each_prob=InkAugProbs(dilate=0.0))
    out = augment.run_ink(alpha, spec, _rng(1))
    assert np.array_equal(out, alpha)


@pytest.mark.parametrize("ink_gray, bg_gray", [(0.0, 220.0), (255.0, 20.0)], ids=["dark", "light"])
def test_dilate_grows_visible_ink_area_regardless_of_polarity(ink_gray, bg_gray):
    """run_ink acts on alpha pre-composite, so dilation grows the ink footprint the same way
    whether the composited ink ends up darker (dark polarity) or lighter (light polarity)
    than its substrate."""
    alpha = _disk_alpha()
    dilate_spec = InkAugSpec(dilate=Range(min=2.0, max=2.0), each_prob=InkAugProbs(dilate=1.0))
    dilated = augment.run_ink(alpha, dilate_spec, _rng(3))

    bg_spec = BackgroundSpec(
        mode="solid",
        solid_gray=Range(min=bg_gray, max=bg_gray),
        ink_gray=Range(min=ink_gray, max=ink_gray),
        ink_opacity=Range(min=1.0, max=1.0),
        min_contrast=0.0,
        out_size=(80, 80),
        code_scale=Range(min=1.0, max=1.0),
        code_pos_x=Range(min=0.5, max=0.5),
        code_pos_y=Range(min=0.5, max=0.5),
        # "multiply" blend can only darken (out = bg*(1 - a*(1-ink/255))): it is
        # structurally a no-op for ink_gray == 255, independent of alpha. Use "normal"
        # so both polarity directions are actually paintable, per the compose() formula.
        blend="normal",
    )

    def ink_pixel_count(a):
        img, _, _ = background.compose(a, None, bg_spec, _rng(10), _rng(11))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return int((np.abs(gray - bg_gray) > 5.0).sum())

    before = ink_pixel_count(alpha)
    after = ink_pixel_count(dilated)
    assert after > before


def test_run_ink_determinism_same_seed_twice():
    alpha = _disk_alpha()
    spec = InkAugSpec(
        dilate=Range(min=1.0, max=3.0),
        erode=Range(min=0.0, max=2.0),
        bleed=Range(min=0.5, max=2.0),
        fragment_strength=Range(min=0.1, max=0.4),
        each_prob=InkAugProbs(dilate=1.0, erode=0.5, bleed=0.5, fragment=0.5),
    )
    out1 = augment.run_ink(alpha, spec, _rng(123))
    out2 = augment.run_ink(alpha, spec, _rng(123))
    assert np.array_equal(out1, out2)


# ------------------------------------------------------------------------------------------
# run_image: each effect fires at prob 1.0 and is a no-op at prob 0.0.
# ------------------------------------------------------------------------------------------


def _base_image() -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.full((60, 80, 3), 150, dtype=np.uint8)
    # a bit of structure so blur/noise/jpeg have something to act on
    cv2.rectangle(img, (10, 10), (40, 30), (60, 60, 60), -1)
    cv2.circle(img, (60, 40), 10, (220, 220, 220), -1)
    return img


_NON_NEUTRAL_OVERRIDES: dict[str, dict] = {
    "gaussian_blur": dict(gaussian_blur=Range(min=3.0, max=3.0)),
    "motion_blur": dict(motion_blur_len=Range(min=9.0, max=9.0), motion_blur_angle=Range(min=30.0, max=30.0)),
    "defocus": dict(defocus_radius=Range(min=4.0, max=4.0)),
    "illumination": dict(illumination_gradient=Range(min=0.9, max=0.9)),
    "shadow": dict(shadow_strength=Range(min=0.9, max=0.9)),
    "exposure": dict(exposure=Range(min=1.8, max=1.8)),
    "contrast": dict(contrast=Range(min=2.5, max=2.5)),
    "gamma": dict(gamma=Range(min=2.5, max=2.5)),
    "brightness": dict(brightness=Range(min=60.0, max=60.0)),
    "color_shift": dict(color_shift=Range(min=0.4, max=0.4)),
    "gauss_noise": dict(gauss_noise_sigma=Range(min=25.0, max=25.0)),
    "poisson_noise": dict(poisson_scale=Range(min=20.0, max=20.0)),
    "jpeg": dict(jpeg_quality=IntRange(min=5, max=5)),
}


@pytest.mark.parametrize("effect", sorted(_NON_NEUTRAL_OVERRIDES))
def test_each_image_effect_fires_at_prob_one(effect):
    kwargs = dict(_NON_NEUTRAL_OVERRIDES[effect])
    kwargs["each_prob"] = ImageAugProbs(**{effect: 1.0})
    spec = ImageAugSpec(**kwargs)
    img = _base_image()

    out = augment.run_image(img, spec, _rng(7))
    assert out.dtype == np.uint8
    assert out.shape == img.shape
    assert not np.array_equal(out, img), f"{effect} at prob=1.0 was a no-op"


@pytest.mark.parametrize("effect", sorted(_NON_NEUTRAL_OVERRIDES))
def test_each_image_effect_is_noop_at_prob_zero(effect):
    kwargs = dict(_NON_NEUTRAL_OVERRIDES[effect])
    kwargs["each_prob"] = ImageAugProbs(**{effect: 0.0})
    spec = ImageAugSpec(**kwargs)
    img = _base_image()

    out = augment.run_image(img, spec, _rng(7))
    assert np.array_equal(out, img), f"{effect} at prob=0.0 changed the image"


def test_run_image_all_neutral_defaults_is_a_noop_even_with_all_probs_one():
    # jpeg is excluded: even at its default 90-95 quality range, JPEG is lossy, so it is
    # never a true no-op regardless of gating -- that behaviour is exercised separately by
    # test_each_image_effect_fires_at_prob_one / test_each_image_effect_is_noop_at_prob_zero.
    probs = {f: 1.0 for f in ImageAugProbs.model_fields}
    probs["jpeg"] = 0.0
    spec = ImageAugSpec(each_prob=ImageAugProbs(**probs))
    img = _base_image()
    out = augment.run_image(img, spec, _rng(1))
    assert np.array_equal(out, img)


def test_run_image_determinism_same_seed_twice():
    kwargs = {}
    for d in _NON_NEUTRAL_OVERRIDES.values():
        kwargs.update(d)
    kwargs["each_prob"] = ImageAugProbs(**{f: 0.5 for f in ImageAugProbs.model_fields})
    spec = ImageAugSpec(**kwargs)
    img = _base_image()

    out1 = augment.run_image(img, spec, _rng(99))
    out2 = augment.run_image(img, spec, _rng(99))
    assert np.array_equal(out1, out2)


def test_exposure_and_brightness_are_visually_distinguishable():
    """G1: exposure is a pre-gamma linear gain, brightness a post-gamma additive offset --
    they must not collapse into the same operation."""
    img = np.full((20, 20, 3), 200, dtype=np.uint8)  # near-specular (bright, low headroom)

    exposure_spec = ImageAugSpec(
        exposure=Range(min=1.3, max=1.3), each_prob=ImageAugProbs(exposure=1.0)
    )
    brightness_spec = ImageAugSpec(
        brightness=Range(min=60.0, max=60.0), each_prob=ImageAugProbs(brightness=1.0)
    )

    exposed = augment.run_image(img, exposure_spec, _rng(1))
    brightened = augment.run_image(img, brightness_spec, _rng(1))

    # exposure*1.3 clips 200 -> 255 (saturates); brightness+60 also clips to 255 here, so
    # use a lower base to separate them without both saturating.
    img2 = np.full((20, 20, 3), 120, dtype=np.uint8)
    exposed2 = augment.run_image(img2, exposure_spec, _rng(1))
    brightened2 = augment.run_image(img2, brightness_spec, _rng(1))
    assert not np.array_equal(exposed2, brightened2)
    assert int(exposed2[0, 0, 0]) == 156  # 120*1.3
    assert int(brightened2[0, 0, 0]) == 180  # 120+60
