"""Two augmentation stages, ink-domain and image-domain (plan.md §2.5, §4.8).

``run_ink`` acts on the float alpha map **before** compositing; ``run_image`` acts on the
finished BGR frame **after** compositing. Both take an array and return an array -- neither
has (or may gain) a ``Layout`` parameter, which is how the invariant "no semantic box is
redrawn after a pixel operation" is enforced structurally rather than by documentation.

Effect gating has exactly one mechanism: ``spec.each_prob.<name>``. There are no individual
``*_prob`` fields. Each effect is ``def name(arr, rng, spec) -> arr``, registered in an
ordered dict so the fixed order in the plan is data, not control flow.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import cv2
import numpy as np

from .models import ImageAugSpec, InkAugSpec

__all__ = ["run_ink", "run_image"]


def _roll(rng: np.random.Generator, prob: float) -> bool:
    """Gate roll. ``prob<=0`` never fires (and never burns a draw); ``prob>=1`` always does."""
    if prob <= 0.0:
        return False
    if prob >= 1.0:
        return True
    return bool(rng.random() < prob)


# ==========================================================================================
# Ink-domain effects -- operate on the float alpha map, direction-independent of polarity
# because they never see the composite (C7).
# ==========================================================================================


def _morph_alpha(alpha: np.ndarray, radius: float, grow: bool) -> np.ndarray:
    r = int(round(float(radius)))
    if r <= 0:
        return alpha
    ksize = 2 * r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    fn = cv2.dilate if grow else cv2.erode
    return fn(alpha, kernel)


def _dilate(alpha: np.ndarray, rng: np.random.Generator, spec: InkAugSpec) -> np.ndarray:
    """Grows ink -- always, regardless of final ink-vs-substrate polarity (C7)."""
    if not _roll(rng, spec.each_prob.dilate):
        return alpha
    radius = spec.dilate.sample(rng)
    return _morph_alpha(alpha, radius, grow=True)


def _erode(alpha: np.ndarray, rng: np.random.Generator, spec: InkAugSpec) -> np.ndarray:
    """Shrinks ink -- always, regardless of final ink-vs-substrate polarity (C7)."""
    if not _roll(rng, spec.each_prob.erode):
        return alpha
    radius = spec.erode.sample(rng)
    return _morph_alpha(alpha, radius, grow=False)


def _bleed(alpha: np.ndarray, rng: np.random.Generator, spec: InkAugSpec) -> np.ndarray:
    """Blur + re-threshold on the alpha map only -- never sees paper texture (C7)."""
    if not _roll(rng, spec.each_prob.bleed):
        return alpha
    sigma = float(spec.bleed.sample(rng))
    if sigma <= 0.0:
        return alpha
    blurred = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma)
    threshold = 0.15
    bled = np.where(blurred > threshold, np.maximum(alpha, blurred), alpha)
    return np.clip(bled, 0.0, 1.0).astype(np.float32)


def _fragment(alpha: np.ndarray, rng: np.random.Generator, spec: InkAugSpec) -> np.ndarray:
    """Random per-pixel alpha erosion, approximating per-dot fragmentation on the raster.

    ``run_ink`` receives only the rasterised alpha map (no per-dot identity survives
    rasterisation), so "per-dot" erosion is approximated as spatially random erosion whose
    density is ``fragment_strength`` -- every ink pixel independently has that probability of
    being knocked out, which fragments contiguous dots into speckled remnants without ever
    touching geometry.
    """
    if not _roll(rng, spec.each_prob.fragment):
        return alpha
    strength = float(np.clip(spec.fragment_strength.sample(rng), 0.0, 1.0))
    if strength <= 0.0:
        return alpha
    keep = rng.random(alpha.shape).astype(np.float32) >= strength
    return (alpha * keep.astype(np.float32)).astype(np.float32)


_INK_EFFECTS: "OrderedDict[str, Callable[[np.ndarray, np.random.Generator, InkAugSpec], np.ndarray]]" = (
    OrderedDict(
        [
            ("dilate", _dilate),
            ("erode", _erode),
            ("bleed", _bleed),
            ("fragment", _fragment),
        ]
    )
)


def run_ink(alpha: np.ndarray, spec: InkAugSpec, rng_ink_aug: np.random.Generator) -> np.ndarray:
    """``dilate/erode -> bleed -> fragment``, fixed order, on the float alpha map."""
    out = np.asarray(alpha, dtype=np.float32).copy()
    for fn in _INK_EFFECTS.values():
        out = fn(out, rng_ink_aug, spec)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ==========================================================================================
# Image-domain (camera / channel) effects -- operate on the finished BGR frame.
# ==========================================================================================


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    length = max(1, int(length))
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2.0 - 0.5, length / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (length, length))
    s = float(kernel.sum())
    if s > 1e-6:
        kernel /= s
    else:
        kernel[length // 2, length // 2] = 1.0
    return kernel


def _disk_kernel(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    mask = (xx * xx + yy * yy) <= r * r
    kernel = mask.astype(np.float32)
    kernel /= float(kernel.sum())
    return kernel


def _low_freq_field(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    small = rng.normal(0.0, 1.0, size=(6, 8)).astype(np.float32)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    field -= float(field.mean())
    peak = float(np.abs(field).max())
    if peak > 1e-6:
        field /= peak
    return field


def _gaussian_blur(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.gaussian_blur):
        return img
    sigma = float(spec.gaussian_blur.sample(rng))
    if sigma <= 0.0:
        return img
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def _motion_blur(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.motion_blur):
        return img
    length = spec.motion_blur_len.sample(rng)
    angle = spec.motion_blur_angle.sample(rng)
    if length < 1.0:
        return img
    kernel = _motion_blur_kernel(int(round(length)), angle)
    return cv2.filter2D(img, -1, kernel)


def _defocus(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.defocus):
        return img
    radius = spec.defocus_radius.sample(rng)
    if radius < 1.0:
        return img
    kernel = _disk_kernel(int(round(radius)))
    return cv2.filter2D(img, -1, kernel)


def _illumination(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.illumination):
        return img
    strength = float(np.clip(spec.illumination_gradient.sample(rng), 0.0, 1.0))
    if strength <= 0.0:
        return img
    h, w = img.shape[:2]
    field = _low_freq_field(rng, h, w) * strength * 80.0
    return img + field[..., None]


def _shadow(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.shadow):
        return img
    strength = float(np.clip(spec.shadow_strength.sample(rng), 0.0, 1.0))
    if strength <= 0.0:
        return img
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    proj = xx * np.cos(angle) + yy * np.sin(angle)
    denom = float(proj.max() - proj.min()) or 1e-6
    proj = (proj - proj.min()) / denom
    center = float(rng.uniform(0.0, 1.0))
    width = float(rng.uniform(0.2, 0.5))
    shade = np.exp(-((proj - center) ** 2) / (2.0 * width**2)) * strength * 150.0
    return img - shade[..., None]


def _exposure(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    """G1: linear gain applied BEFORE gamma -- ``img * e``, clipped by the caller."""
    if not _roll(rng, spec.each_prob.exposure):
        return img
    e = float(spec.exposure.sample(rng))
    return img * e


def _contrast(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.contrast):
        return img
    c = float(spec.contrast.sample(rng))
    return (img - 128.0) * c + 128.0


def _gamma(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.gamma):
        return img
    g = float(spec.gamma.sample(rng))
    if g <= 0.0:
        return img
    normed = np.clip(img, 0.0, 255.0) / 255.0
    return 255.0 * np.power(normed, g)


def _brightness(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    """G1: additive offset applied AFTER gamma -- see the suborder note on ``_IMAGE_EFFECTS``."""
    if not _roll(rng, spec.each_prob.brightness):
        return img
    b = float(spec.brightness.sample(rng))
    return img + b


def _color_shift(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.color_shift):
        return img
    m = float(np.clip(spec.color_shift.sample(rng), 0.0, 1.0))
    if m <= 0.0:
        return img
    gains = 1.0 + rng.uniform(-m, m, size=3).astype(np.float32)
    return img * gains[None, None, :]


def _gauss_noise(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.gauss_noise):
        return img
    sigma = float(spec.gauss_noise_sigma.sample(rng))
    if sigma <= 0.0:
        return img
    return img + rng.normal(0.0, sigma, size=img.shape).astype(np.float32)


def _poisson_noise(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    if not _roll(rng, spec.each_prob.poisson_noise):
        return img
    scale = float(spec.poisson_scale.sample(rng))
    if scale <= 0.0:
        return img
    vals = np.clip(img, 0.0, 255.0) / 255.0 * scale
    noisy = rng.poisson(np.clip(vals, 0.0, None)).astype(np.float32)
    return noisy / scale * 255.0


def _jpeg(img: np.ndarray, rng: np.random.Generator, spec: ImageAugSpec) -> np.ndarray:
    """The only compression applied when ``image_format == 'jpg'`` (M3); runs last."""
    if not _roll(rng, spec.each_prob.jpeg):
        return img
    q = int(spec.jpeg_quality.sample(rng))
    im8 = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", im8, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return img
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return dec.astype(np.float32)


# Fixed order per plan.md §4.8: "blur (gaussian/motion/defocus) -> illumination -> shadow ->
# exposure -> brightness/contrast/gamma -> color -> noise (gauss/poisson) -> JPEG".
#
# Suborder note (G1): the plan's prose lists "brightness/contrast/gamma" together but its own
# G1 clarification is explicit that exposure is pre-gamma and brightness is POST-gamma
# ("brightness (an additive offset after gamma)"). Exposure already precedes this whole
# bucket. Within the bucket the only way to satisfy "brightness after gamma" is the suborder
# below: contrast, then gamma, then brightness.
_IMAGE_EFFECTS: "OrderedDict[str, Callable[[np.ndarray, np.random.Generator, ImageAugSpec], np.ndarray]]" = (
    OrderedDict(
        [
            ("gaussian_blur", _gaussian_blur),
            ("motion_blur", _motion_blur),
            ("defocus", _defocus),
            ("illumination", _illumination),
            ("shadow", _shadow),
            ("exposure", _exposure),
            ("contrast", _contrast),
            ("gamma", _gamma),
            ("brightness", _brightness),
            ("color_shift", _color_shift),
            ("gauss_noise", _gauss_noise),
            ("poisson_noise", _poisson_noise),
            ("jpeg", _jpeg),
        ]
    )
)


def run_image(
    img: np.ndarray, spec: ImageAugSpec, rng_image_aug: np.random.Generator
) -> np.ndarray:
    """``blur -> illumination -> shadow -> exposure -> contrast/gamma/brightness -> color ->
    noise -> JPEG``, fixed order, on the finished BGR frame. Returns uint8 BGR."""
    out = np.asarray(img, dtype=np.float32)
    for fn in _IMAGE_EFFECTS.values():
        out = np.clip(fn(out, rng_image_aug, spec), 0.0, 255.0)
    return out.astype(np.uint8)
