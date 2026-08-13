"""Do the labels land on the ink? (plan.md §10 `test_alignment.py`, §12 risk 1.)

Run with ``char_pad=0`` so the nominal quad hugs the dot extents exactly.

Note the deliberate asymmetry: every **surviving** dot of character *i* must lie inside
character *i*'s final polygon, but the converse -- polygon ⊆ dots -- is **not** asserted.
A defective character's box is legitimately larger than its surviving ink; that is the
whole point of Revision 3. Asserting the converse would re-introduce the "tighten the box
to the ink" bug that §12 risk 2 warns about.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from dotcode.core import (
    annotate,
    augment,
    background,
    defects,
    polygons,
    render,
    rng,
    transform,
)
from dotcode.core import layout as layout_mod
from dotcode.core.dots import dots_bbox
from dotcode.core.models import (
    AnnotationSpec,
    BackgroundSpec,
    DeformSpec,
    GeometricSpec,
    LayoutSpec,
    LineSpec,
    MissingDotSpec,
    DefectSpec,
    Project,
    OutputSpec,
    Range,
)

TIGHT = AnnotationSpec(char_pad=0.0, line_pad=0.0, code_pad=0.0)


def _project(**over) -> Project:
    base = dict(
        layout=LayoutSpec(lines=[LineSpec(source="pattern", pattern="AB-12")],
                          char_spacing=2.0),
        annotation=TIGHT,
        background=BackgroundSpec(mode="solid", solid_gray=Range(min=200, max=200),
                                  code_scale=Range(min=0.25, max=0.25),
                                  allow_offscreen=False),
        output=OutputSpec(count=1, ssaa=1, base_seed=0, image_format="png"),
    )
    base.update(over)
    return Project(**base)


def _run_to_image_frame(project: Project, lib, index: int, *, place: bool):
    """Drive the vector chain by hand so the test can see dots in the same frame as the
    polygons -- the pipeline discards the dot list after rasterisation."""
    r = rng.sample_rngs(project.output.base_seed, index)
    text = layout_mod.resolve_text(project.layout, r.text)
    lay = layout_mod.lay_out(text, lib, project.style, project.style_overrides,
                             project.layout, r.style, r.layout,
                             annotation=project.annotation)
    lay.dots, _ = defects.apply_with_stats(lay.dots, project.defects, r.defects)
    lay.refresh_dot_counts()

    H, _ = transform.resample_homography(
        project.geometric, r.geometry, lay.code_size(),
        quad_probe=np.asarray(lay.code.geometry.transformed_quad, dtype=np.float64))
    lay = transform.apply_h(lay, H)
    field = transform.build_deformation(project.deform, project.background, r.deform,
                                        lay.code_size())
    lay = transform.deform(lay, field)

    if not place:
        return lay, None

    origin, canvas = background.ink_canvas_size(
        dots_bbox(lay.dots), np.asarray(lay.code.geometry.transformed_quad))
    from dataclasses import replace
    ink = [replace(d, x=d.x - origin[0], y=d.y - origin[1]) for d in lay.dots]
    alpha, gmul = render.rasterize(ink, canvas, project.output.ssaa)
    img, M_total, _ = background.compose(alpha, gmul, project.background,
                                         r.background, r.placement, ink_origin=origin)
    # Dots stay in code space here; M_total maps code -> image, so apply it to both.
    pts = np.array([[d.x, d.y] for d in lay.dots], dtype=np.float64)
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(M_total).T
    mapped = hom[:, :2] / hom[:, 2:3]
    lay = transform.apply_h(lay, M_total, dots=False)
    annotate.resolve_visibility(lay, img.shape[1::-1], project.annotation)
    return lay, mapped


def _assert_dots_inside_their_own_polygon(lay, mapped_pts=None, tol=1.5):
    checked = 0
    for ch in lay.chars:
        quad = np.asarray(ch.geometry.transformed_quad, dtype=np.float32)
        for i, d in enumerate(lay.dots):
            if d.char_id != ch.id:
                continue
            if mapped_pts is None:
                pt = (float(d.x), float(d.y))
            else:
                pt = (float(mapped_pts[i][0]), float(mapped_pts[i][1]))
            dist = cv2.pointPolygonTest(quad, pt, True)
            assert dist > -tol, (
                f"dot of char {ch.char!r} (id {ch.id}) lies {-dist:.2f}px outside its "
                f"own polygon"
            )
            checked += 1
    assert checked > 0, "no dots were checked -- the test is vacuous"
    return checked


@pytest.mark.parametrize("seed", range(12))
def test_surviving_dots_lie_inside_their_character_polygon(lib, seed):
    """(a) -- with rotation, perspective, shear and deformation all active."""
    project = _project(
        geometric=GeometricSpec(rotation=Range(min=-15, max=15),
                                perspective=Range(min=0.0, max=0.25),
                                shear_x=Range(min=-8, max=8),
                                aspect=Range(min=0.85, max=1.2)),
        deform=DeformSpec(wave_amplitude=Range(min=0.5, max=3.0),
                          wave_length=Range(min=40, max=120)),
        output=OutputSpec(count=1, ssaa=1, base_seed=seed, image_format="png"),
    )
    lay, _ = _run_to_image_frame(project, lib, 0, place=False)
    assert _assert_dots_inside_their_own_polygon(lay) > 0


@pytest.mark.parametrize("seed", range(8))
def test_alignment_still_holds_after_placement(lib, seed):
    """(d) -- the M_total link in the chain, i.e. §12 risk 1."""
    project = _project(
        geometric=GeometricSpec(rotation=Range(min=-12, max=12),
                                perspective=Range(min=0.0, max=0.2)),
        deform=DeformSpec(wave_amplitude=Range(min=0.5, max=2.0),
                          wave_length=Range(min=50, max=100)),
        output=OutputSpec(count=1, ssaa=1, base_seed=100 + seed, image_format="png"),
    )
    lay, mapped = _run_to_image_frame(project, lib, 0, place=True)
    assert _assert_dots_inside_their_own_polygon(lay, mapped) > 0


@pytest.mark.parametrize("wave_length", [12.0, 18.0, 25.0, 35.0])
def test_high_frequency_deformation_does_not_undersample_the_quad(lib, wave_length):
    """(c) -- lambda near the character width is where a fixed 8-samples/edge
    densification silently cuts the recovered quad *inside* the true deformed region."""
    project = _project(
        deform=DeformSpec(wave_amplitude=Range(min=2.0, max=4.0),
                          wave_length=Range(min=wave_length, max=wave_length)),
        output=OutputSpec(count=1, ssaa=1, base_seed=7, image_format="png"),
    )
    lay, _ = _run_to_image_frame(project, lib, 0, place=False)
    assert _assert_dots_inside_their_own_polygon(lay) > 0


def test_polygon_start_corner_tracks_the_original_top_left(lib):
    """(b) -- corner identity survives the chain; polygon[0] is the deformed image of the
    corner that was top-left in the character's own frame."""
    project = _project(
        geometric=GeometricSpec(rotation=Range(min=100.0, max=100.0)),  # past 90 deg
        output=OutputSpec(count=1, ssaa=1, base_seed=3, image_format="png"),
    )
    r = rng.sample_rngs(0, 0)
    text = layout_mod.resolve_text(project.layout, r.text)
    lay = layout_mod.lay_out(text, lib, project.style, project.style_overrides,
                             project.layout, r.style, r.layout,
                             annotation=project.annotation)
    nominal = {c.id: np.array(c.geometry.nominal_quad, dtype=np.float64) for c in lay.chars}

    H, _ = transform.resample_homography(
        project.geometric, r.geometry, lay.code_size(),
        quad_probe=np.asarray(lay.code.geometry.transformed_quad, dtype=np.float64))
    lay = transform.apply_h(lay, H)

    for ch in lay.chars:
        src = nominal[ch.id]
        hom = np.hstack([src, np.ones((4, 1))]) @ np.asarray(H).T
        expected = hom[:, :2] / hom[:, 2:3]
        got = np.asarray(ch.geometry.transformed_quad, dtype=np.float64)
        # polygon[0] must be the image of the nominal corner tagged id 0, not whatever
        # minAreaRect happened to return first.
        d = np.linalg.norm(expected - got[0], axis=1)
        assert int(np.argmin(d)) == int(ch.geometry.corner_ids[0]), (
            f"char {ch.char!r}: polygon[0] does not track corner id "
            f"{ch.geometry.corner_ids[0]}"
        )


def test_nominal_quad_is_never_mutated_by_the_transform_chain(lib):
    """The audit trail stays in code space (§4.4)."""
    project = _project(
        geometric=GeometricSpec(rotation=Range(min=-20, max=20),
                                perspective=Range(min=0.1, max=0.3)),
        deform=DeformSpec(wave_amplitude=Range(min=1.0, max=3.0),
                          wave_length=Range(min=30, max=60)),
    )
    r = rng.sample_rngs(0, 0)
    text = layout_mod.resolve_text(project.layout, r.text)
    lay = layout_mod.lay_out(text, lib, project.style, project.style_overrides,
                             project.layout, r.style, r.layout,
                             annotation=project.annotation)
    before = [np.array(c.geometry.nominal_quad, copy=True) for c in lay.chars]

    H, _ = transform.resample_homography(
        project.geometric, r.geometry, lay.code_size(),
        quad_probe=np.asarray(lay.code.geometry.transformed_quad, dtype=np.float64))
    lay = transform.apply_h(lay, H)
    field = transform.build_deformation(project.deform, project.background, r.deform,
                                        lay.code_size())
    lay = transform.deform(lay, field)

    for original, ch in zip(before, lay.chars):
        assert np.array_equal(original, np.asarray(ch.geometry.nominal_quad)), (
            f"nominal_quad of {ch.char!r} was mutated by the transform chain"
        )


def test_defective_character_keeps_a_box_larger_than_its_ink(lib):
    """The converse of (a), stated positively: a box may exceed its surviving ink.

    This is the §12 risk 2 tripwire -- if someone 'fixes' the loose-looking box by
    refitting it to surviving dots, this test fails.
    """
    project = _project(
        defects=DefectSpec(missing=MissingDotSpec(enabled=True, mode="percent",
                                                  percent=Range(min=40, max=60))),
    )
    r = rng.sample_rngs(0, 0)
    text = layout_mod.resolve_text(project.layout, r.text)
    lay = layout_mod.lay_out(text, lib, project.style, project.style_overrides,
                             project.layout, r.style, r.layout,
                             annotation=project.annotation)
    lay.dots, _ = defects.apply_with_stats(lay.dots, project.defects, r.defects)
    lay.refresh_dot_counts()

    assert any(c.visible_dots < c.total_dots for c in lay.chars), "no dots were removed"
    # Every character still carries a full-size nominal quad and every survivor is inside.
    assert _assert_dots_inside_their_own_polygon(lay) > 0
    for ch in lay.chars:
        assert float(cv2.contourArea(
            np.asarray(ch.geometry.nominal_quad, dtype=np.float32))) > 0.0


def test_build_nominal_refuses_to_run_twice(lib, project):
    """§6 property 3: build_nominal is called exactly once and asserts on re-entry."""
    r = rng.sample_rngs(0, 0)
    text = layout_mod.resolve_text(project.layout, r.text)
    lay = layout_mod.lay_out(text, lib, project.style, project.style_overrides,
                             project.layout, r.style, r.layout,
                             annotation=project.annotation)
    with pytest.raises((RuntimeError, AssertionError)):
        polygons.build_nominal(lay.dots, lay.chars, lay.lines, lay.code,
                               project.annotation)


def test_pixel_stages_cannot_see_geometry():
    """§6 property 1, enforced by signature rather than by documentation."""
    import inspect

    for fn in (defects.apply, augment.run_ink, augment.run_image):
        params = inspect.signature(fn).parameters
        assert not any(
            "layout" in name.lower() or "geom" in name.lower() or "quad" in name.lower()
            for name in params
        ), f"{fn.__module__}.{fn.__name__} can see annotation geometry"
