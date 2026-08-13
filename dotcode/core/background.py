"""Background synthesis + ink-layer compositing (plan.md §2.6, §4.7).

``compose`` is the code <-> ink-canvas <-> image frame boundary of the §4.0 ledger. It is
also, per the plan, "the single easiest place in the whole project to introduce a silent
label-misalignment bug" -- so the frame arithmetic below is written out in full rather than
folded into one expression, and every step says which frame its inputs/outputs live in.

Frame recap (plan.md §4.0):

* **code** frame -- px, origin at the code bbox min. ``transformed_quad`` (chars/lines/code)
  lives here after ``transform.py`` has applied ``H`` and the deformation field, and it
  *stays* in this frame; nothing in ``transform.py`` shifts it.
* **ink-canvas** frame -- px, origin at ``ink_origin`` (a code-space point -- the min corner
  of the union of the transformed dot extents and the transformed code quad, see
  :func:`ink_canvas_size`). ``render.rasterize`` draws dots into a buffer addressed in this
  frame, i.e. buffer pixel ``(0, 0)`` corresponds to code-space point ``ink_origin``. The
  translation ``code -> ink-canvas`` is therefore ``T_ink(p) = p - ink_origin``.
* **image** frame -- px, the final output canvas. ``compose`` places the ink-canvas buffer
  onto the background with a similarity transform ``M`` (uniform scale from ``code_scale``,
  translation from ``code_pos_x``/``code_pos_y``): ``M(p) = s*p + t``, mapping **ink-canvas**
  points to **image** points.

Callers (the pipeline) hold geometry in **code** frame (``transformed_quad``), not
ink-canvas frame -- ``T_ink`` is an internal rasterisation bookkeeping detail that never
touches ``Layout``. So the single matrix a caller needs is the composition
``code -> ink-canvas -> image``, i.e. ``M_total(p) = M(T_ink(p)) = M(p - ink_origin)``.
That is what this module returns as ``M_total``; a caller applies it exactly once to every
``transformed_quad`` and dot centre, in code space, to land in image space.
"""

from __future__ import annotations

import os
from typing import Callable

import cv2
import numpy as np

from .models import BackgroundSpec

__all__ = ["compose", "ink_canvas_size"]

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ----------------------------------------------------------------------------------------
# Ink-canvas sizing (geometry-object-free: plain arrays/tuples only, see plan.md §4.7)
# ----------------------------------------------------------------------------------------


def ink_canvas_size(
    dot_extent_bbox: tuple[float, float, float, float],
    code_quad: np.ndarray,
) -> tuple[tuple[float, float], tuple[int, int]]:
    """Union bbox of the transformed dot extents and the transformed code quad.

    Returns ``(origin_xy, (w, h))``: ``origin_xy`` is the code-space point that becomes the
    ink-canvas frame's origin (``ink_origin`` above); ``(w, h)`` is the integer raster size
    ``render.rasterize`` should allocate. Taking the union (not just the dot extents) means a
    nominal region extending past the outermost *surviving* dot -- exactly the missing-dot
    case -- still has its full nominal geometry inside the recorded canvas frame.
    """
    bx0, by0, bx1, by1 = (float(v) for v in dot_extent_bbox)
    quad = np.asarray(code_quad, dtype=np.float64).reshape(-1, 2)

    if quad.size:
        qx0, qy0 = float(quad[:, 0].min()), float(quad[:, 1].min())
        qx1, qy1 = float(quad[:, 0].max()), float(quad[:, 1].max())
        ox, oy = min(bx0, qx0), min(by0, qy0)
        x1, y1 = max(bx1, qx1), max(by1, qy1)
    else:
        ox, oy, x1, y1 = bx0, by0, bx1, by1

    w = max(1, int(np.ceil(x1 - ox)))
    h = max(1, int(np.ceil(y1 - oy)))
    return (ox, oy), (w, h)


# ----------------------------------------------------------------------------------------
# Material texture recipes (plan.md §2.6 G2). Hyperparameters (noise sigma, blur length,
# gradient width, ...) are not exposed as model fields -- the plan names the recipe, not its
# constants -- so reasonable fixed ranges are chosen here and documented inline.
# ----------------------------------------------------------------------------------------


def _low_freq_field(
    rng: np.random.Generator, h: int, w: int, grid: tuple[int, int] = (6, 8)
) -> np.ndarray:
    """A smooth random field in roughly ``[-1, 1]``, for illumination / mottling."""
    gh, gw = grid
    small = rng.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    field -= float(field.mean())
    peak = float(np.abs(field).max())
    if peak > 1e-6:
        field /= peak
    return field


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    """A normalised line kernel of ``length`` px rotated by ``angle_deg``."""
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


def _material_carton(rng: np.random.Generator, h: int, w: int, base_gray: float) -> np.ndarray:
    """Base gray + fibrous noise (gaussian + motion blur) + low-freq illumination."""
    img = np.full((h, w), base_gray, dtype=np.float32)
    noise = rng.normal(0.0, 10.0, size=(h, w)).astype(np.float32)
    angle = float(rng.uniform(0.0, 180.0))
    kernel = _motion_blur_kernel(int(rng.integers(5, 12)), angle)
    noise = cv2.filter2D(noise, -1, kernel)
    field = _low_freq_field(rng, h, w) * 12.0
    return np.clip(img + noise + field, 0, 255).astype(np.uint8)


def _material_paper(rng: np.random.Generator, h: int, w: int, base_gray: float) -> np.ndarray:
    """Finer, lower-amplitude noise, lighter base."""
    base = min(255.0, base_gray + float(rng.uniform(5.0, 15.0)))
    img = np.full((h, w), base, dtype=np.float32)
    noise = rng.normal(0.0, 4.0, size=(h, w)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (3, 3), 0)
    field = _low_freq_field(rng, h, w) * 6.0
    return np.clip(img + noise + field, 0, 255).astype(np.uint8)


def _material_plastic(rng: np.random.Generator, h: int, w: int, base_gray: float) -> np.ndarray:
    """Smooth base + broad specular gradient + faint mottling."""
    img = np.full((h, w), base_gray, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    proj = xx * np.cos(angle) + yy * np.sin(angle)
    denom = float(proj.max() - proj.min()) or 1e-6
    proj = (proj - proj.min()) / denom
    center = float(rng.uniform(0.3, 0.7))
    width = float(rng.uniform(0.15, 0.35))
    gradient = np.exp(-((proj - center) ** 2) / (2.0 * width**2))
    img += gradient * float(rng.uniform(20.0, 50.0))
    mottle = _low_freq_field(rng, h, w) * 4.0
    sigma = max(h, w) / 20.0
    mottle = cv2.GaussianBlur(mottle, (0, 0), sigmaX=max(sigma, 1.0))
    return np.clip(img + mottle, 0, 255).astype(np.uint8)


def _material_metal(rng: np.random.Generator, h: int, w: int, base_gray: float) -> np.ndarray:
    """Anisotropic brushed streaks + strong specular band. Default polarity is light (G2)."""
    img = np.full((h, w), base_gray, dtype=np.float32)
    noise = rng.normal(0.0, 14.0, size=(h, w)).astype(np.float32)
    brush_angle = float(rng.uniform(0.0, 180.0))
    kernel = _motion_blur_kernel(int(rng.integers(15, 35)), brush_angle)
    img += cv2.filter2D(noise, -1, kernel)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    band_rad = np.deg2rad(brush_angle + 90.0)
    proj = xx * np.cos(band_rad) + yy * np.sin(band_rad)
    denom = float(proj.max() - proj.min()) or 1e-6
    proj = (proj - proj.min()) / denom
    center = float(rng.uniform(0.3, 0.7))
    width = float(rng.uniform(0.05, 0.15))
    band = np.exp(-((proj - center) ** 2) / (2.0 * width**2)) * float(rng.uniform(40.0, 90.0))
    return np.clip(img + band, 0, 255).astype(np.uint8)


_MATERIALS: dict[str, Callable[[np.random.Generator, int, int, float], np.ndarray]] = {
    "carton": _material_carton,
    "paper": _material_paper,
    "plastic": _material_plastic,
    "metal": _material_metal,
}


def _list_images(image_dir: str) -> list[str]:
    """Sorted absolute-order file listing (G5). Directory iteration order is never used."""
    names = [n for n in os.listdir(image_dir) if os.path.splitext(n)[1].lower() in _IMAGE_EXTS]
    return sorted(os.path.join(image_dir, n) for n in names)


def _images_background(
    spec: BackgroundSpec, out_w: int, out_h: int, rng: np.random.Generator
) -> tuple[np.ndarray, str]:
    if not spec.image_dir:
        raise ValueError("background.compose: mode='images' requires image_dir")
    files = _list_images(spec.image_dir)
    if not files:
        raise ValueError(f"background.compose: no images found in {spec.image_dir!r}")
    path = files[int(rng.integers(len(files)))]
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"background.compose: failed to read image {path!r}")

    ih, iw = img.shape[:2]
    scale = max(1.0, out_w / iw, out_h / ih)
    if scale > 1.0:
        img = cv2.resize(
            img, (int(np.ceil(iw * scale)), int(np.ceil(ih * scale))), interpolation=cv2.INTER_LINEAR
        )
        ih, iw = img.shape[:2]

    max_x, max_y = iw - out_w, ih - out_h
    x0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
    y0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
    crop = img[y0 : y0 + out_h, x0 : x0 + out_w].copy()

    if bool(rng.uniform() < 0.5):
        crop = cv2.flip(crop, 1)
    if bool(rng.uniform() < 0.5):
        crop = cv2.flip(crop, 0)
    return crop, path


def _make_background(
    spec: BackgroundSpec, out_w: int, out_h: int, rng: np.random.Generator
) -> tuple[np.ndarray, str | None]:
    """All background pixel draws come from ``rng`` (== ``rng_background``)."""
    if spec.mode == "solid":
        gray = float(np.clip(spec.solid_gray.sample(rng), 0, 255))
        return np.full((out_h, out_w, 3), gray, dtype=np.uint8), None

    if spec.mode == "images":
        return _images_background(spec, out_w, out_h, rng)

    # synthetic
    recipe = _MATERIALS.get(spec.material)
    if recipe is None:
        raise ValueError(f"background.compose: unknown material {spec.material!r}")
    base_gray = float(spec.solid_gray.sample(rng))
    gray_img = recipe(rng, out_h, out_w, base_gray)
    return cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR), None


# ----------------------------------------------------------------------------------------
# compose
# ----------------------------------------------------------------------------------------


def compose(
    ink_alpha: np.ndarray,
    ink_gray_mul: np.ndarray | None,
    spec: BackgroundSpec,
    rng_background: np.random.Generator,
    rng_placement: np.random.Generator,
    ink_origin: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Composite the rasterised ink layer onto a background.

    ``ink_alpha``/``ink_gray_mul`` are the ``render.rasterize`` outputs, addressed in the
    **ink-canvas** frame (buffer pixel ``(0, 0)`` == code-space point ``ink_origin``).
    ``ink_origin`` is the ``origin_xy`` returned by :func:`ink_canvas_size` for the same
    geometry -- it is taken explicitly rather than assumed to be ``(0, 0)`` because guessing
    it is exactly how this module could silently misalign every label (see module docstring).

    Returns ``(img, M_total, info)``:

    * ``img`` -- ``(H, W, 3)`` uint8 BGR, ``H, W == spec.out_size[1], spec.out_size[0]``.
    * ``M_total`` -- ``3x3``, maps **code**-space points (i.e. ``transformed_quad`` /
      ``Dot.x, Dot.y`` as they exist right after ``transform.py``) directly to **image**
      space in one application: ``M_total(p) = M(p - ink_origin)``.
    * ``info`` -- diagnostics (ink_gray, ink_opacity, contrast_retries, polarity, material,
      background_file, placement, clamped, offscreen_retries).
    """
    ink_alpha = np.asarray(ink_alpha, dtype=np.float32)
    ink_h, ink_w = ink_alpha.shape[:2]
    out_w, out_h = int(spec.out_size[0]), int(spec.out_size[1])

    bg, bg_file = _make_background(spec, out_w, out_h, rng_background)

    polarity = spec.ink_polarity
    if polarity == "auto":
        polarity = "light" if spec.material == "metal" else "dark"

    ink_opacity = float(np.clip(spec.ink_opacity.sample(rng_background), 0.0, 1.0))

    # -- placement: sample the ink-canvas -> image similarity M = (scale s, translate t) --
    corners_local = np.array(
        [[0.0, 0.0], [ink_w, 0.0], [0.0, ink_h], [ink_w, ink_h]], dtype=np.float64
    )

    def _sample_placement() -> tuple[float, float, float]:
        return (
            spec.code_scale.sample(rng_placement),
            spec.code_pos_x.sample(rng_placement),
            spec.code_pos_y.sample(rng_placement),
        )

    def _affine(scale_v: float, px: float, py: float) -> tuple[float, float, float]:
        s_px = (scale_v * out_h) / max(ink_h, 1e-6)
        cx_img, cy_img = px * out_w, py * out_h
        return s_px, cx_img - s_px * (ink_w / 2.0), cy_img - s_px * (ink_h / 2.0)

    def _fits(s_px: float, tx: float, ty: float) -> bool:
        xs = corners_local[:, 0] * s_px + tx
        ys = corners_local[:, 1] * s_px + ty
        return bool(
            xs.min() >= -1e-6 and xs.max() <= out_w + 1e-6 and ys.min() >= -1e-6 and ys.max() <= out_h + 1e-6
        )

    scale_v, pos_x, pos_y = _sample_placement()
    s, tx, ty = _affine(scale_v, pos_x, pos_y)

    offscreen_retries = 0
    clamped = False
    if not spec.allow_offscreen:
        while not _fits(s, tx, ty) and offscreen_retries < 16:
            scale_v, pos_x, pos_y = _sample_placement()
            s, tx, ty = _affine(scale_v, pos_x, pos_y)
            offscreen_retries += 1
        if not _fits(s, tx, ty):
            lo_x, hi_x = min(0.0, out_w - s * ink_w), max(0.0, out_w - s * ink_w)
            lo_y, hi_y = min(0.0, out_h - s * ink_h), max(0.0, out_h - s * ink_h)
            tx = float(np.clip(tx, lo_x, hi_x))
            ty = float(np.clip(ty, lo_y, hi_y))
            clamped = True

    m2x3 = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float64)

    # -- contrast reject/resample (M2: scalar retry, not a re-rasterisation) --
    gray_img = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rx0, ry0 = int(np.floor(max(0.0, tx))), int(np.floor(max(0.0, ty)))
    rx1 = int(np.ceil(min(float(out_w), tx + s * ink_w)))
    ry1 = int(np.ceil(min(float(out_h), ty + s * ink_h)))
    if rx1 > rx0 and ry1 > ry0:
        bg_mean = float(gray_img[ry0:ry1, rx0:rx1].mean())
    else:
        bg_mean = float(gray_img.mean())

    ink_gray = float(np.clip(spec.ink_gray.sample(rng_background), 0.0, 255.0))
    contrast_retries = 0
    threshold = spec.min_contrast * 255.0
    while abs(bg_mean - ink_gray) < threshold and contrast_retries < 8:
        ink_gray = float(np.clip(spec.ink_gray.sample(rng_background), 0.0, 255.0))
        contrast_retries += 1

    # -- warp the ink layer into image space and composite --
    warped_alpha = cv2.warpAffine(
        ink_alpha, m2x3, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=0.0
    )
    if ink_gray_mul is not None:
        warped_gray = cv2.warpAffine(
            np.asarray(ink_gray_mul, dtype=np.float32),
            m2x3,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderValue=1.0,
        )
    else:
        warped_gray = np.ones((out_h, out_w), dtype=np.float32)

    a = np.clip(warped_alpha * ink_opacity, 0.0, 1.0)[..., None]
    ink_val = np.clip(ink_gray * warped_gray, 0.0, 255.0)[..., None]
    bg_f = bg.astype(np.float32)

    if spec.blend == "normal":
        out = bg_f * (1.0 - a) + ink_val * a
    else:  # "multiply"
        out = bg_f * (1.0 - a * (1.0 - ink_val / 255.0))
    img = np.clip(out, 0, 255).astype(np.uint8)

    # -- M_total: code space -> image space in one matrix. See module docstring for the
    # frame derivation: M_total(p) = M(p - ink_origin), expanded so it is one 3x3 product.
    ox, oy = float(ink_origin[0]), float(ink_origin[1])
    m_total = np.array(
        [[s, 0.0, tx - s * ox], [0.0, s, ty - s * oy], [0.0, 0.0, 1.0]], dtype=np.float64
    )

    info = {
        "ink_gray": ink_gray,
        "ink_opacity": ink_opacity,
        "contrast_retries": contrast_retries,
        "polarity": polarity,
        "material": spec.material,
        "background_file": bg_file,
        "placement": {
            "code_scale": scale_v,
            "code_pos_x": pos_x,
            "code_pos_y": pos_y,
            "scale_px": s,
            "translate_px": (tx, ty),
        },
        "clamped": clamped,
        "offscreen_retries": offscreen_retries,
    }
    return img, m_total, info
