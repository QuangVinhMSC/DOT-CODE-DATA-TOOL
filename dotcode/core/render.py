"""Dot list -> anti-aliased ink alpha map (plan.md §4.6).

``rasterize`` receives no ``Layout`` and returns no geometry. That is structural, not
stylistic: a function that cannot see annotation geometry cannot redraw a semantic box
after a pixel operation (§4.8).

Rasterise **alpha only**; gray stays *relative* (M2). Absolute ink luminance is applied at
composite as a scalar, which is what makes ``min_contrast`` reject-and-resample a cheap
scalar retry instead of a full re-rasterisation.
"""

from __future__ import annotations

import cv2
import numpy as np

from .dots import Dot

__all__ = ["rasterize"]

_SHIFT = 3  # cv2 sub-pixel fixed-point bits: coordinates are multiplied by 8
_SCALE = 1 << _SHIFT


def rasterize(
    dots: list[Dot], size_wh: tuple[int, int], ssaa: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Draw ``dots`` into an ink alpha map.

    Returns ``(alpha, gray_mul)``:

    * ``alpha``  -- ``(H, W)`` float32 in 0..1.
    * ``gray_mul`` -- ``(H, W)`` float32 multiplier around 1.0, or ``None`` when every dot
      carries the neutral 1.0 (i.e. ``ink_gray_jitter`` was deterministic at 1.0), so the
      composite can skip a whole array multiply.

    Ink accumulates with ``np.maximum``, not addition: overlapping dots do not
    double-darken. Sub-pixel dot centres survive via ``cv2.ellipse(..., shift=3)``, and the
    supersampled buffer is resolved with ``INTER_AREA``, which is an exact box filter for
    integer downscale factors.
    """
    w, h = int(size_wh[0]), int(size_wh[1])
    s = max(1, int(ssaa))
    if w <= 0 or h <= 0:
        raise ValueError(f"rasterize: non-positive canvas size {size_wh!r}")

    hi_w, hi_h = w * s, h * s
    alpha = np.zeros((hi_h, hi_w), dtype=np.float32)
    # Weighted accumulation for the relative gray map: gray = sum(g*a) / sum(a).
    g_sum = np.zeros((hi_h, hi_w), dtype=np.float32)
    a_sum = np.zeros((hi_h, hi_w), dtype=np.float32)
    any_gray = False

    for d in dots:
        if d.alpha <= 0.0 or d.rx <= 0.0 or d.ry <= 0.0:
            continue
        cx, cy = d.x * s, d.y * s
        rx, ry = d.rx * s, d.ry * s

        # Conservative integer ROI: the rotated ellipse never leaves the circumscribed
        # square of its major axis, +1 px of slack for the anti-aliased edge.
        rmax = max(rx, ry) + 1.0
        x0, y0 = int(np.floor(cx - rmax)), int(np.floor(cy - rmax))
        x1, y1 = int(np.ceil(cx + rmax)) + 1, int(np.ceil(cy + rmax)) + 1
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(hi_w, x1), min(hi_h, y1)
        if x0c >= x1c or y0c >= y1c:
            continue  # entirely off the ink canvas

        mask = np.zeros((y1c - y0c, x1c - x0c), dtype=np.uint8)
        cv2.ellipse(
            mask,
            center=(
                int(round((cx - x0c) * _SCALE)),
                int(round((cy - y0c) * _SCALE)),
            ),
            axes=(max(1, int(round(rx * _SCALE))), max(1, int(round(ry * _SCALE)))),
            angle=d.angle,
            startAngle=0,
            endAngle=360,
            color=1,
            thickness=-1,
            lineType=cv2.LINE_8,
            shift=_SHIFT,
        )
        if not mask.any():
            continue

        m = mask.astype(np.float32)
        contrib = m * float(d.alpha)
        sub = alpha[y0c:y1c, x0c:x1c]
        np.maximum(sub, contrib, out=sub)

        g_sum[y0c:y1c, x0c:x1c] += contrib * float(d.gray_mul)
        a_sum[y0c:y1c, x0c:x1c] += contrib
        if d.gray_mul != 1.0:
            any_gray = True

    alpha_lo = (
        cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA) if s > 1 else alpha
    )
    alpha_lo = np.clip(alpha_lo, 0.0, 1.0).astype(np.float32)

    if not any_gray:
        return alpha_lo, None

    gray = np.divide(
        g_sum, a_sum, out=np.ones_like(g_sum), where=a_sum > 1e-6
    ).astype(np.float32)
    gray_lo = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA) if s > 1 else gray
    return alpha_lo, gray_lo.astype(np.float32)
