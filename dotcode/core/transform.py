"""Geometric transform and non-linear deformation (plan.md §4.4, §4.5).

Two things are load-bearing here:

1. **One function applies each transform to both dots and geometry** (:func:`apply_h`,
   :func:`deform`), so a stage can never update the pixels and forget the label, or vice
   versa. Every geometry object is reached through :meth:`Layout.iter_geometries`, the one
   place transform stages enumerate geometry.
2. ``nominal_quad`` is never touched by anything in this module. It is the pre-transform
   audit trail (plan.md §0 "Nominal vs visible geometry"); only ``transformed_quad`` moves.

Both :func:`apply_h` and :func:`deform` route every re-ordered quad through
``geometry.canonicalise_quad`` so corner identity and winding survive flips, rotation past
90 deg, and re-fitting through ``minAreaRect``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.random import Generator

from .geometry import (
    apply_h_points,
    canonicalise_quad,
    jacobian_at,
    min_area_quad,
    transform_ellipse,
)
from .models import BackgroundSpec, DeformSpec, GeometricSpec
from .types import Layout

__all__ = [
    "build_homography",
    "resample_homography",
    "apply_h",
    "DeformField",
    "build_deformation",
    "deform",
]

_EPS = 1e-9


# ---------------------------------------------------------------------------------------
# §4.4 -- homography
# ---------------------------------------------------------------------------------------


def _translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def build_homography(
    spec: GeometricSpec, rng_geometry: Generator, code_size: tuple[float, float]
) -> np.ndarray:
    """Build the 3x3 homography ``H = C^-1 . P . R . Sh . A . F . C`` (plan.md §4.4).

    ``code_size`` is the code's extent **before** ``H`` is applied (``(width, height)``);
    ``C`` centres that box on the origin so every linear factor (flip, aspect, shear,
    rotation) pivots about the code's own centre, and ``C^-1`` restores the offset.

    Sampling order (fixed, for determinism given ``rng_geometry``): flip_h, flip_v,
    aspect, shear_x, shear_y, rotation, perspective h20, perspective h21.
    """
    w, h = float(code_size[0]), float(code_size[1])
    cx, cy = w / 2.0, h / 2.0
    C = _translation(-cx, -cy)
    C_inv = _translation(cx, cy)

    # F -- flips.
    fx = -1.0 if rng_geometry.random() < spec.flip_h_prob else 1.0
    fy = -1.0 if rng_geometry.random() < spec.flip_v_prob else 1.0
    F = np.diag([fx, fy, 1.0])

    # A -- aspect. Area-preserving: a = sqrt(sample(aspect)).
    a = float(np.sqrt(max(spec.aspect.sample(rng_geometry), _EPS)))
    A = np.diag([a, 1.0 / a, 1.0])

    # Sh -- shear, degrees -> tan() off-diagonals.
    shx = np.deg2rad(spec.shear_x.sample(rng_geometry))
    shy = np.deg2rad(spec.shear_y.sample(rng_geometry))
    Sh = np.array(
        [[1.0, np.tan(shx), 0.0], [np.tan(shy), 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    # R -- rotation, degrees.
    theta = np.deg2rad(spec.rotation.sample(rng_geometry))
    ct, st = float(np.cos(theta)), float(np.sin(theta))
    R = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # P -- perspective. Dimensionless strength p; h20/h21 sampled independently in
    # U(-p, p) and normalised by the code diagonal so p == 1 halves/doubles w one
    # diagonal away from the centre.
    p = float(spec.perspective.sample(rng_geometry))
    diag = float(np.hypot(w, h))
    diag = diag if diag > _EPS else 1.0
    h20 = float(rng_geometry.uniform(-p, p)) / diag
    h21 = float(rng_geometry.uniform(-p, p)) / diag
    P = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [h20, h21, 1.0]], dtype=np.float64)

    return C_inv @ P @ R @ Sh @ A @ F @ C


def resample_homography(
    spec: GeometricSpec,
    rng_geometry: Generator,
    code_size: tuple[float, float],
    quad_probe: np.ndarray,
    max_tries: int = 8,
) -> tuple[np.ndarray, int]:
    """Build ``H``, rejecting draws that send ``quad_probe`` behind the horizon.

    ``quad_probe`` is typically the code's ``nominal_quad``. Returns ``(H, n_resamples)``
    -- ``n_resamples`` is the number of degenerate draws discarded before an acceptable
    (or the final, best-effort) ``H`` was returned, for ``generation_parameters``.
    """
    probe = np.asarray(quad_probe, dtype=np.float64).reshape(-1, 2)
    H = build_homography(spec, rng_geometry, code_size)
    for attempt in range(max_tries):
        try:
            apply_h_points(H, probe)
            return H, attempt
        except ValueError:
            H = build_homography(spec, rng_geometry, code_size)
    # Best effort: exhausted max_tries, hand back the last draw regardless.
    return H, max_tries


def apply_h(layout: Layout, H: np.ndarray, dots: bool = True) -> Layout:
    """Apply ``H`` to dots and to every ``transformed_quad`` in ``layout`` (plan.md §4.4).

    ``dots=False`` is used when the pipeline reuses this call to fold in the placement
    matrix ``M_total`` (§4.0/§6) after rasterisation, when the dots are already pixels and
    only the annotation geometry still needs to move.

    Mutates ``layout`` in place (the sole geometry owner per character/group) and returns
    it. ``nominal_quad`` is never read or written here.
    """
    Hm = np.asarray(H, dtype=np.float64)

    if dots:
        for d in layout.dots:
            new_xy = apply_h_points(Hm, np.array([[d.x, d.y]], dtype=np.float64))[0]
            J = jacobian_at(Hm, d.x, d.y)
            rx, ry, angle = transform_ellipse(d.rx, d.ry, d.angle, J)
            d.x, d.y = float(new_xy[0]), float(new_xy[1])
            d.rx, d.ry, d.angle = rx, ry, angle

    for geom in layout.iter_geometries():
        mapped = apply_h_points(Hm, geom.transformed_quad)
        # The mapped corners are the reference themselves: a homography maps a
        # quadrilateral to exactly 4 points in the SAME identity order, up to a possible
        # winding flip (F, or an orientation-reversing perspective draw). Canonicalising
        # against the mapped points fixes winding/start without needing a separate
        # correspondence search.
        new_quad, new_ids = canonicalise_quad(mapped, mapped, geom.corner_ids)
        geom.transformed_quad = new_quad
        geom.corner_ids = new_ids

    return layout


# ---------------------------------------------------------------------------------------
# §4.5 -- non-linear deformation
# ---------------------------------------------------------------------------------------


def _bilinear_sample(field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample a ``(H, W)`` grid at scattered float coordinates, edge-clamped."""
    gh, gw = field.shape
    x = np.clip(xs, 0.0, gw - 1.0)
    y = np.clip(ys, 0.0, gh - 1.0)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, gw - 1)
    y1 = np.minimum(y0 + 1, gh - 1)
    fx = x - x0
    fy = y - y0
    v00 = field[y0, x0]
    v01 = field[y0, x1]
    v10 = field[y1, x0]
    v11 = field[y1, x1]
    top = v00 * (1.0 - fx) + v01 * fx
    bot = v10 * (1.0 - fx) + v11 * fx
    return top * (1.0 - fy) + bot * fy


@dataclass
class DeformField:
    """A pure, repeatable point map, built once per sample from ``rng_deform``.

    ``apply`` composes arc -> wave -> elastic in **local** coordinates: the frame whose
    origin is the code's bbox-min at the moment ``code_size`` was measured (matching
    ``code_w``/``code_h``). :func:`deform` is the only caller that knows the corresponding
    *global* origin, and re-derives it from the layout at call time so dots and geometry
    are shifted into/out of this local frame identically.

    All fields besides the elastic grids are the actual sampled scalars (not the
    ``Range``s), so the densification formula (plan.md §4.5) and tests can read them back.
    """

    code_w: float
    code_h: float
    arc_theta: float  # radians; 0.0 == disabled
    wave_amplitude: float
    wave_length: float
    wave_phase: float  # radians
    elastic_alpha: float
    elastic_sigma: float
    _dx_field: np.ndarray | None  # (gh, gw) float64 displacement grids, or None
    _dy_field: np.ndarray | None

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Map ``(N, 2)`` local points. Pure: no RNG draws, no side effects."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
        p = self._apply_arc(p)
        p = self._apply_wave(p)
        p = self._apply_elastic(p)
        return p

    def _apply_arc(self, p: np.ndarray) -> np.ndarray:
        if self.arc_theta == 0.0 or self.code_w <= _EPS:
            return p
        R = self.code_w / self.arc_theta
        x = p[:, 0] - self.code_w / 2.0
        y = p[:, 1]
        phi = x / R
        out = p.copy()
        out[:, 0] = R * np.sin(phi) + self.code_w / 2.0
        out[:, 1] = y + R * (1.0 - np.cos(phi))
        return out

    def _apply_wave(self, p: np.ndarray) -> np.ndarray:
        if self.wave_amplitude == 0.0 or self.wave_length == 0.0:
            return p
        out = p.copy()
        out[:, 1] = p[:, 1] + self.wave_amplitude * np.sin(
            2.0 * np.pi * p[:, 0] / self.wave_length + self.wave_phase
        )
        return out

    def _apply_elastic(self, p: np.ndarray) -> np.ndarray:
        if self._dx_field is None or self._dy_field is None:
            return p
        out = p.copy()
        out[:, 0] = p[:, 0] + _bilinear_sample(self._dx_field, p[:, 0], p[:, 1])
        out[:, 1] = p[:, 1] + _bilinear_sample(self._dy_field, p[:, 0], p[:, 1])
        return out


def build_deformation(
    spec: DeformSpec,
    background: BackgroundSpec,
    rng_deform: Generator,
    code_size: tuple[float, float],
) -> DeformField:
    """Build a :class:`DeformField` from one draw of every ``DeformSpec`` range.

    If ``spec.inherit_background_arc`` and ``background.arc_hint`` is set, the arc angle
    is sampled from the background's range instead of ``spec.arc`` -- a code arced onto a
    flat carton photo is a physically inconsistent sample (plan.md §4.5, G3).

    Sampling order (fixed, for determinism): arc, wave_amplitude, wave_length,
    wave_phase, elastic_alpha, elastic_sigma, then (if elastic_alpha != 0) the two
    low-res elastic noise grids.
    """
    w, h = float(code_size[0]), float(code_size[1])

    if spec.inherit_background_arc and background.arc_hint is not None:
        arc_deg = background.arc_hint.sample(rng_deform)
    else:
        arc_deg = spec.arc.sample(rng_deform)
    arc_theta = float(np.deg2rad(arc_deg))

    amplitude = float(spec.wave_amplitude.sample(rng_deform))
    wave_length = float(spec.wave_length.sample(rng_deform))
    wave_phase = float(spec.wave_phase.sample(rng_deform))

    alpha = float(spec.elastic_alpha.sample(rng_deform))
    sigma = float(spec.elastic_sigma.sample(rng_deform))

    dx_field: np.ndarray | None = None
    dy_field: np.ndarray | None = None
    if alpha != 0.0:
        gw = max(2, int(np.ceil(w)) + 1)
        gh = max(2, int(np.ceil(h)) + 1)
        low_w = max(2, gw // 8)
        low_h = max(2, gh // 8)
        dx_low = rng_deform.standard_normal((low_h, low_w)).astype(np.float32)
        dy_low = rng_deform.standard_normal((low_h, low_w)).astype(np.float32)
        dx_full = cv2.resize(dx_low, (gw, gh), interpolation=cv2.INTER_CUBIC)
        dy_full = cv2.resize(dy_low, (gw, gh), interpolation=cv2.INTER_CUBIC)
        sigma_px = max(float(sigma), 1e-6)
        dx_blur = cv2.GaussianBlur(dx_full, (0, 0), sigmaX=sigma_px).astype(np.float64)
        dy_blur = cv2.GaussianBlur(dy_full, (0, 0), sigmaX=sigma_px).astype(np.float64)
        dx_std = float(dx_blur.std())
        dy_std = float(dy_blur.std())
        # Normalise to unit std before scaling so `alpha` is the displacement magnitude
        # in px regardless of grid resolution or blur sigma.
        dx_field = (dx_blur / dx_std * alpha) if dx_std > 1e-9 else np.zeros_like(dx_blur)
        dy_field = (dy_blur / dy_std * alpha) if dy_std > 1e-9 else np.zeros_like(dy_blur)

    return DeformField(
        code_w=w,
        code_h=h,
        arc_theta=arc_theta,
        wave_amplitude=amplitude,
        wave_length=wave_length,
        wave_phase=wave_phase,
        elastic_alpha=alpha,
        elastic_sigma=sigma,
        _dx_field=dx_field,
        _dy_field=dy_field,
    )


def _densify_edges(quad: np.ndarray, min_scale: float) -> np.ndarray:
    """Adaptive per-edge sampling (plan.md §4.5): ``n = clip(ceil(4*edge_len/scale), 8, 64)``."""
    scale = max(float(min_scale), 1e-6)
    pts = []
    for i in range(4):
        a = quad[i]
        b = quad[(i + 1) % 4]
        edge_len = float(np.hypot(*(b - a)))
        n = int(np.clip(np.ceil(4.0 * edge_len / scale), 8, 64))
        t = np.linspace(0.0, 1.0, n)[:, None]
        pts.append(a[None, :] * (1.0 - t) + b[None, :] * t)
    return np.concatenate(pts, axis=0)


def _deform_quad(
    quad: np.ndarray,
    corner_ids: np.ndarray,
    map_fn,
    min_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Push a quad through ``map_fn`` and re-fit a 4-point quad (plan.md §4.5, C5).

    A deformation is not projective, so the deformed region is genuinely curved. The
    4-point contract is kept by densifying each edge, mapping every sample, taking
    ``min_area_quad`` of the deformed samples, and re-ordering against the deformed
    *corners* (not the rect) as the identity reference. This is the only approximation
    in the geometry chain.
    """
    quad = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    corners_deformed = map_fn(quad)
    samples = _densify_edges(quad, min_scale)
    deformed_samples = map_fn(samples)
    rect = min_area_quad(deformed_samples.astype(np.float32))
    new_quad, new_ids = canonicalise_quad(rect, corners_deformed, corner_ids)
    return new_quad, new_ids


def deform(layout: Layout, field: DeformField) -> Layout:
    """Apply ``field`` to every dot and every geometry in ``layout`` (plan.md §4.5).

    Dot radii scale by the local Jacobian, estimated with central finite differences at
    +-0.5 px, through the same ``transform_ellipse`` treatment as :func:`apply_h`.
    Mutates ``layout`` in place and returns it.
    """
    q = np.asarray(layout.code.geometry.transformed_quad, dtype=np.float64)
    origin = np.array([q[:, 0].min(), q[:, 1].min()], dtype=np.float64)

    def map_global(pts: np.ndarray) -> np.ndarray:
        local = np.asarray(pts, dtype=np.float64).reshape(-1, 2) - origin
        return field.apply(local) + origin

    eps = 0.5
    for d in layout.dots:
        probe = np.array(
            [
                [d.x, d.y],
                [d.x + eps, d.y],
                [d.x - eps, d.y],
                [d.x, d.y + eps],
                [d.x, d.y - eps],
            ],
            dtype=np.float64,
        )
        mapped = map_global(probe)
        new_xy, xp, xm, yp, ym = mapped
        dfdx = (xp - xm) / (2.0 * eps)
        dfdy = (yp - ym) / (2.0 * eps)
        J = np.array([[dfdx[0], dfdy[0]], [dfdx[1], dfdy[1]]], dtype=np.float64)
        rx, ry, angle = transform_ellipse(d.rx, d.ry, d.angle, J)
        d.x, d.y = float(new_xy[0]), float(new_xy[1])
        d.rx, d.ry, d.angle = rx, ry, angle

    min_scale = max(min(field.wave_length, field.elastic_sigma), 1e-6)
    for geom in layout.iter_geometries():
        new_quad, new_ids = _deform_quad(
            geom.transformed_quad, geom.corner_ids, map_global, min_scale
        )
        geom.transformed_quad = new_quad
        geom.corner_ids = new_ids

    return layout
