"""Nominal annotation geometry -- built once, before any defect (plan.md §4.3).

**What a nominal quad is.** For each character, the oriented bounding box
(``cv2.minAreaRect``) of that character's *pre-defect* dot extents (``x +- rx``, ``y +- ry``
for every ON cell), inflated by ``spec.char_pad``. It is oriented rather than axis-aligned
because ``char_rotation_jitter`` rotates each character about its own centre, and an
axis-aligned box over a rotated character is loose and unrecoverable (C5). Line and code
quads are built the same way, one level up, from the union of their children's *nominal*
corners -- never from a dot, let alone a surviving one.

**What it is not.** It is never rebuilt from surviving dots after defects, and never rebuilt
from the ink raster after morphology/bleed/fragmentation (plan.md's Revision-3 rule). This
module runs exactly once, from ``layout.lay_out``, and refuses to run twice (see
``build_nominal``'s idempotency guard).

**Corner identity.** ``cv2.minAreaRect`` returns corners with no correspondence to any input
ordering (C5), so every quad is re-ordered by ``geometry.canonicalise_quad`` before it is
stored. Because this module builds the *first* nominal quad in the chain, there is no prior
"reference" quad to carry an identity forward from; the reference used here is the
axis-aligned bounding box of the same point cloud the oriented quad was fit to, in a fixed
clockwise ``[top-left, top-right, bottom-right, bottom-left]`` order. For the small rotations
``char_rotation_jitter`` produces this reliably recovers "top-left in the character's own
frame"; canonicalise_quad's nearest-corner matching is what makes that recovery robust to the
jitter instead of exact.
"""

from __future__ import annotations

import cv2
import numpy as np

from .dots import Dot
from .geometry import Quad, canonicalise_quad, min_area_quad
from .models import AnnotationSpec
from .types import CharacterGeometry, CharInstance, CodeInstance, GroupGeometry, LineInstance

__all__ = ["build_nominal", "new_char_geometry", "new_group_geometry"]

# Sentinel "not yet built" quad -- NaN can never equal a real coordinate, so its presence
# unambiguously means build_nominal has not populated this geometry yet.
_UNBUILT = np.full((4, 2), np.nan, dtype=np.float32)
_IDENTITY_IDS = np.array([0, 1, 2, 3], dtype=int)


def new_char_geometry() -> CharacterGeometry:
    """A :class:`CharacterGeometry` placeholder, not yet populated by ``build_nominal``."""
    return CharacterGeometry(
        nominal_quad=_UNBUILT.copy(),
        transformed_quad=_UNBUILT.copy(),
        corner_ids=_IDENTITY_IDS.copy(),
    )


def new_group_geometry() -> GroupGeometry:
    """A :class:`GroupGeometry` placeholder for a line or the code, not yet populated."""
    return GroupGeometry(
        nominal_quad=_UNBUILT.copy(),
        transformed_quad=_UNBUILT.copy(),
        corner_ids=_IDENTITY_IDS.copy(),
    )


def _is_unbuilt(nominal_quad: np.ndarray) -> bool:
    return bool(np.isnan(np.asarray(nominal_quad, dtype=np.float64)).any())


def _dot_extent_points(dots: list[Dot]) -> np.ndarray:
    """The 4 axis-aligned extent corners of every dot, stacked -- the point cloud a
    character's nominal quad is fit to."""
    pts = np.empty((len(dots) * 4, 2), dtype=np.float64)
    for i, d in enumerate(dots):
        x0, x1 = d.x - d.rx, d.x + d.rx
        y0, y1 = d.y - d.ry, d.y + d.ry
        pts[4 * i] = (x0, y0)
        pts[4 * i + 1] = (x1, y0)
        pts[4 * i + 2] = (x1, y1)
        pts[4 * i + 3] = (x0, y1)
    return pts


def _canonical_reference(points: np.ndarray) -> Quad:
    """Axis-aligned bbox of ``points``, as ``[top-left, top-right, bottom-right,
    bottom-left]`` -- clockwise in the y-down image frame. Used as the "identity" reference
    for the very first ``canonicalise_quad`` call on a freshly built oriented quad."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x0, y0 = float(p[:, 0].min()), float(p[:, 1].min())
    x1, y1 = float(p[:, 0].max()), float(p[:, 1].max())
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def _inflate_quad(quad: np.ndarray, pad: float) -> Quad:
    """Expand an oriented rectangle outward by ``pad`` px on every side, preserving its
    orientation (grows width and height by ``2*pad`` about its own centre)."""
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    if pad == 0.0:
        return q.copy()
    (cx, cy), (w, h), ang = cv2.minAreaRect(q)
    w2 = max(float(w) + 2.0 * pad, 1e-3)
    h2 = max(float(h) + 2.0 * pad, 1e-3)
    return cv2.boxPoints(((cx, cy), (w2, h2), ang)).astype(np.float32)


def _oriented_quad(points: np.ndarray, pad: float) -> tuple[Quad, np.ndarray]:
    """Fit, pad and canonicalise an oriented quad over a point cloud."""
    raw = min_area_quad(points)
    padded = _inflate_quad(raw, pad)
    reference = _canonical_reference(points)
    return canonicalise_quad(padded, reference)


def build_nominal(
    dots: list[Dot],
    chars: list[CharInstance],
    lines: list[LineInstance],
    code: CodeInstance,
    spec: AnnotationSpec,
) -> None:
    """Populate ``nominal_quad`` / ``transformed_quad`` / ``corner_ids`` for every character,
    line and the code, in place. Called ONCE, from ``layout.lay_out``, on the complete
    pre-defect dot set; never called again for the same Layout (idempotency is enforced
    below -- a second call raises rather than silently rebuilding from whatever the dot set
    has become by then).
    """
    if not _is_unbuilt(code.geometry.nominal_quad):
        raise RuntimeError(
            "polygons.build_nominal: geometry is already populated for this code instance; "
            "build_nominal must run exactly once, before any defect or transform stage"
        )

    dots_by_char: dict[int, list[Dot]] = {}
    for d in dots:
        dots_by_char.setdefault(d.char_id, []).append(d)

    for ch in chars:
        cdots = dots_by_char.get(ch.id, [])
        if not cdots:
            raise ValueError(
                f"polygons.build_nominal: CharInstance id={ch.id} ({ch.char!r}) has no dots; "
                "a zero-ON-cell character must never be handed to build_nominal"
            )
        points = _dot_extent_points(cdots)
        quad, ids = _oriented_quad(points, spec.char_pad)
        ch.geometry.nominal_quad = quad
        ch.geometry.transformed_quad = quad.copy()
        ch.geometry.corner_ids = ids

    chars_by_id = {ch.id: ch for ch in chars}
    for ln in lines:
        char_quads = [
            chars_by_id[cid].geometry.nominal_quad
            for cid in ln.char_ids
            if cid in chars_by_id
        ]
        if not char_quads:
            raise ValueError(
                f"polygons.build_nominal: line {ln.line_id} has no characters with geometry; "
                "cannot build a line quad"
            )
        points = np.concatenate(char_quads, axis=0)
        quad, ids = _oriented_quad(points, spec.line_pad)
        ln.geometry.nominal_quad = quad
        ln.geometry.transformed_quad = quad.copy()
        ln.geometry.corner_ids = ids

    if not lines:
        raise ValueError("polygons.build_nominal: the code has no lines")
    points = np.concatenate([ln.geometry.nominal_quad for ln in lines], axis=0)
    quad, ids = _oriented_quad(points, spec.code_pad)
    code.geometry.nominal_quad = quad
    code.geometry.transformed_quad = quad.copy()
    code.geometry.corner_ids = ids
