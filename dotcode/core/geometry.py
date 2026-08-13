"""Quads, projective maps, clipping (plan.md §4.0, §4.4, §4.5, §4.10).

Three things in this module are load-bearing and easy to get subtly wrong:

1. **Clipping is polygon intersection, not coordinate clamping** (§12.3). ``np.clip`` on a
   rotated quad's corners produces a plausible-looking, geometrically meaningless shape
   that can enclose background or exclude ink. Only :func:`clip_polygon_to_image` exists.
2. **Corner identity is load-bearing, not cosmetic** (§12.9). ``cv2.minAreaRect`` returns
   corners in its own convention with no correspondence to the input, so every quad that
   passes through it goes through :func:`canonicalise_quad`.
3. **Dot radii under a projective map need the local Jacobian**, not an isotropic scale
   (§12.5), or high-perspective samples look wrong.

Winding convention: positive shoelace area == clockwise on screen, because the image frame
is y-down (§0). A canonical quad is clockwise and starts at corner id 0.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

__all__ = [
    "Quad",
    "polygon_area",
    "signed_area",
    "bbox_of",
    "clip_polygon_to_image",
    "canonicalise_quad",
    "min_area_quad",
    "apply_h_points",
    "jacobian_at",
    "transform_ellipse",
]

Quad = np.ndarray  # shape (4, 2), float32

_EPS = 1e-9


def signed_area(poly: np.ndarray) -> float:
    """Shoelace signed area. Positive == clockwise in a y-down image frame."""
    p = np.asarray(poly, dtype=np.float64)
    if p.shape[0] < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def polygon_area(poly: np.ndarray | None) -> float:
    """Absolute polygon area. ``None`` or a degenerate ring is 0.0."""
    if poly is None:
        return 0.0
    return abs(signed_area(poly))


def bbox_of(poly: np.ndarray | None) -> tuple[float, float, float, float] | None:
    """Axis-aligned ``(x, y, w, h)`` of a polygon, or ``None`` for ``None``."""
    if poly is None:
        return None
    p = np.asarray(poly, dtype=np.float64)
    if p.size == 0:
        return None
    x0, y0 = float(p[:, 0].min()), float(p[:, 1].min())
    x1, y1 = float(p[:, 0].max()), float(p[:, 1].max())
    return (x0, y0, x1 - x0, y1 - y0)


def _clip_half_plane(
    poly: np.ndarray, inside, intersect
) -> np.ndarray:
    """One Sutherland-Hodgman pass against a single half-plane."""
    out: list[np.ndarray] = []
    n = poly.shape[0]
    for i in range(n):
        cur = poly[i]
        prv = poly[i - 1]
        cur_in = inside(cur)
        prv_in = inside(prv)
        if cur_in:
            if not prv_in:
                out.append(intersect(prv, cur))
            out.append(cur)
        elif prv_in:
            out.append(intersect(prv, cur))
    return np.asarray(out, dtype=np.float64).reshape(-1, 2)


def clip_polygon_to_image(
    poly: np.ndarray, w: int, h: int
) -> np.ndarray | None:
    """Sutherland-Hodgman clip of a convex polygon against the image rectangle.

    Returns an ``(N, 2)`` float32 array with ``N >= 3``, or ``None`` when the intersection
    is empty.

    ``N`` is NOT constrained to 4: a rotated quad crossing a corner yields 5, crossing two
    edges yields 5 or 6, and a quad containing a corner of the image can yield 5. Never
    returns a "clamped quad" -- per-corner clamping is not clipping and is not used
    anywhere in this codebase.
    """
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if p.shape[0] < 3:
        return None

    # (inside test, edge intersection) for each of the four half-planes.
    def _mk(axis: int, limit: float, keep_ge: bool):
        def inside(pt: np.ndarray) -> bool:
            return pt[axis] >= limit if keep_ge else pt[axis] <= limit

        def intersect(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            denom = b[axis] - a[axis]
            t = 0.0 if abs(denom) < _EPS else (limit - a[axis]) / denom
            t = min(1.0, max(0.0, t))
            return a + t * (b - a)

        return inside, intersect

    for axis, limit, keep_ge in (
        (0, 0.0, True),
        (0, float(w), False),
        (1, 0.0, True),
        (1, float(h), False),
    ):
        if p.shape[0] < 3:
            return None
        inside, intersect = _mk(axis, limit, keep_ge)
        p = _clip_half_plane(p, inside, intersect)

    if p.shape[0] < 3:
        return None

    # Drop consecutive duplicates introduced by clipping exactly through a vertex.
    keep = [p[0]]
    for pt in p[1:]:
        if np.hypot(*(pt - keep[-1])) > 1e-7:
            keep.append(pt)
    if len(keep) >= 2 and np.hypot(*(keep[0] - keep[-1])) <= 1e-7:
        keep.pop()
    if len(keep) < 3:
        return None

    out = np.asarray(keep, dtype=np.float32)
    if abs(signed_area(out)) <= _EPS:
        return None
    return out


def canonicalise_quad(
    rect_pts: np.ndarray,
    reference: np.ndarray,
    reference_ids: np.ndarray | None = None,
) -> tuple[Quad, np.ndarray]:
    """Re-order ``minAreaRect`` output to match the identity of four tracked corners.

    ``reference`` holds the four tracked corners *in identity order* -- typically the
    nominal corners pushed through the same transform by hand -- and ``reference_ids``
    their ids (defaulting to ``[0, 1, 2, 3]``).

    1. Optimally match each rect corner to a reference corner (brute force over the 24
       permutations; 4x4 makes that free and avoids a scipy dependency).
    2. Restore clockwise winding, which ``flip_h``/``flip_v`` invert. Quad and ids are
       reversed *together*, so the pairing survives.
    3. Roll so index 0 carries the lowest corner id -- the corner that was top-left in the
       character's own frame. This is the property the OCR rectifier and YOLO-OBB depend
       on; without it a character rotated past 90 deg emits a quad whose first point is its
       bottom-right and a silent minority of OCR crops come out upside down.
    """
    rect = np.asarray(rect_pts, dtype=np.float64).reshape(4, 2)
    ref = np.asarray(reference, dtype=np.float64).reshape(4, 2)
    ids = (
        np.arange(4, dtype=int)
        if reference_ids is None
        else np.asarray(reference_ids, dtype=int).reshape(4)
    )

    # Step 1: assignment minimising total squared distance.
    d2 = ((rect[:, None, :] - ref[None, :, :]) ** 2).sum(axis=2)  # [rect, ref]
    best_perm, best_cost = None, np.inf
    for perm in itertools.permutations(range(4)):
        # perm[i] == index of the rect corner assigned to reference corner i
        cost = sum(d2[perm[i], i] for i in range(4))
        if cost < best_cost:
            best_cost, best_perm = cost, perm
    quad = rect[list(best_perm)]
    out_ids = ids.copy()

    # Step 2: winding.
    if signed_area(quad) < 0:
        quad = quad[::-1].copy()
        out_ids = out_ids[::-1].copy()

    # Step 3: canonical start.
    k = int(np.argmin(out_ids))
    quad = np.roll(quad, -k, axis=0)
    out_ids = np.roll(out_ids, -k)

    return quad.astype(np.float32), out_ids.astype(int)


def min_area_quad(points: np.ndarray) -> Quad:
    """Oriented bounding box of a point set, as raw ``cv2.minAreaRect`` corners.

    The result has NO corner correspondence to the input -- always pass it through
    :func:`canonicalise_quad` before storing it anywhere.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] == 0:
        raise ValueError("min_area_quad: empty point set")
    return cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)


def apply_h_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 projective map to ``(N, 2)`` points.

    Raises when any point's homogeneous ``w`` is non-positive: such a point has crossed the
    line at infinity and its image is meaningless. The caller resamples ``H`` and records
    it in ``generation_parameters.h_resamples`` (§4.10).
    """
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((p.shape[0], 1), dtype=np.float64)
    hom = np.hstack([p, ones]) @ np.asarray(H, dtype=np.float64).T
    w = hom[:, 2]
    if np.any(w <= _EPS):
        raise ValueError("apply_h_points: homogeneous w crossed zero (degenerate H)")
    return (hom[:, :2] / w[:, None]).astype(np.float64)


def jacobian_at(H: np.ndarray, x: float, y: float) -> np.ndarray:
    """Local 2x2 Jacobian of the projective map at ``(x, y)``."""
    m = np.asarray(H, dtype=np.float64)
    a, b, c = m[0]
    d, e, f = m[1]
    g, hh, i = m[2]
    w = g * x + hh * y + i
    if abs(w) < _EPS:
        raise ValueError("jacobian_at: degenerate point (w == 0)")
    u = (a * x + b * y + c) / w
    v = (d * x + e * y + f) / w
    return np.array(
        [[(a - u * g) / w, (b - u * hh) / w], [(d - v * g) / w, (e - v * hh) / w]],
        dtype=np.float64,
    )


def transform_ellipse(
    rx: float, ry: float, angle_deg: float, J: np.ndarray
) -> tuple[float, float, float]:
    """Push an ellipse through a local linear map. Returns ``(rx', ry', angle_deg')``.

    An ellipse is ``{R(angle) @ diag(rx, ry) @ u : |u| = 1}``; under ``J`` its shape matrix
    is ``M = J @ R @ diag(rx, ry)``, whose singular values are exactly the new semi-axes
    and whose left singular vectors give the new orientation. This is the exact result --
    the plan's ``svd(J)`` shorthand (§4.4) coincides with it for circular dots and is a
    first-order approximation for pre-rotated elliptical ones, so computing it exactly is
    strictly safer and costs one 2x2 SVD either way.
    """
    th = np.deg2rad(angle_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float64)
    M = np.asarray(J, dtype=np.float64) @ R @ np.diag([float(rx), float(ry)])
    U, S, _ = np.linalg.svd(M)
    return (
        float(S[0]),
        float(S[1]),
        float(np.rad2deg(np.arctan2(U[1, 0], U[0, 0]))),
    )
