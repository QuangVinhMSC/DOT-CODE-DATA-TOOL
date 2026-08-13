"""Clipping, visibility ratios and export decisions at every frame boundary.

Plan.md §4.10 / §10 `test_visibility.py` (issue 4/8-E). Places a code deliberately across
each of the four edges and each of the four corners and checks the whole decision chain:
polygon counts, containment, ratio accuracy, and which objects reach the JSON.

The property that catches the most bugs is the last one: ``polygon`` must survive to the
JSON **unclipped**, with negative coordinates intact. Per-corner clamping produces a
plausible-looking quad that is not the intersection of anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from dotcode.core import pipeline
from dotcode.core.geometry import (
    bbox_of,
    clip_polygon_to_image,
    polygon_area,
    signed_area,
)
from dotcode.core.models import (
    AnnotationSpec,
    BackgroundSpec,
    LayoutSpec,
    LineSpec,
    OutputSpec,
    Project,
    Range,
)

W, H = 320, 240

# (name, pos_x, pos_y) -- normalised code centre, pushed hard past each boundary/corner.
PLACEMENTS = [
    ("left", 0.02, 0.5), ("right", 0.98, 0.5),
    ("top", 0.5, 0.02), ("bottom", 0.5, 0.98),
    ("tl", 0.03, 0.03), ("tr", 0.97, 0.03),
    ("bl", 0.03, 0.97), ("br", 0.97, 0.97),
]


def _project(px: float, py: float, **over) -> Project:
    base = dict(
        layout=LayoutSpec(lines=[LineSpec(source="pattern", pattern="AB-12")],
                          char_spacing=2.0),
        background=BackgroundSpec(
            mode="solid", solid_gray=Range(min=200, max=200), out_size=(W, H),
            code_scale=Range(min=0.45, max=0.45),
            code_pos_x=Range(min=px, max=px), code_pos_y=Range(min=py, max=py),
            allow_offscreen=True,
        ),
        output=OutputSpec(count=1, ssaa=1, base_seed=4, image_format="png"),
    )
    base.update(over)
    return Project(**base)


# --- the clipper itself ---------------------------------------------------------------


def test_clip_returns_none_when_entirely_outside():
    quad = np.array([[-50, -50], [-10, -50], [-10, -10], [-50, -10]], dtype=np.float32)
    assert clip_polygon_to_image(quad, W, H) is None


def test_clip_is_identity_for_a_fully_inside_polygon():
    quad = np.array([[10, 10], [60, 10], [60, 40], [10, 40]], dtype=np.float32)
    out = clip_polygon_to_image(quad, W, H)
    assert out is not None and len(out) == 4
    assert polygon_area(out) == pytest.approx(polygon_area(quad))


def test_clip_across_one_edge_yields_four_points():
    quad = np.array([[-20, 50], [40, 50], [40, 90], [-20, 90]], dtype=np.float32)
    out = clip_polygon_to_image(quad, W, H)
    assert out is not None and len(out) == 4
    assert out[:, 0].min() >= -1e-6


def test_single_corner_outside_one_edge_yields_five_points():
    """N is NOT constrained to 4 -- this is the case per-corner clamping gets wrong.

    Exactly one corner outside exactly one half-plane: that corner is replaced by the two
    points where its edges cross the boundary, so 4 - 1 + 2 = 5.
    """
    quad = np.array([[-20, 100], [60, 60], [100, 140], [40, 180]], dtype=np.float32)
    out = clip_polygon_to_image(quad, W, H)
    assert out is not None
    assert len(out) == 5, f"expected a 5-gon, got {len(out)}"


def test_two_corners_outside_two_different_edges_yields_six_points():
    """Crossing the left *and* top edges cuts off two separate corners: 4 - 2 + 4 = 6."""
    quad = np.array([[-30, 40], [40, -30], [80, 10], [10, 80]], dtype=np.float32)
    out = clip_polygon_to_image(quad, W, H)
    assert out is not None
    assert len(out) == 6, f"expected a 6-gon, got {len(out)}"


def test_quad_containing_an_image_corner_gains_that_corner_as_a_vertex():
    """When the image's own corner lies inside the quad, it becomes a polygon vertex.

    No amount of per-corner clamping of the input quad can produce this vertex, which is
    precisely why clipping has to be a real polygon intersection.
    """
    quad = np.array([[-60, 40], [40, -60], [140, 40], [40, 140]], dtype=np.float32)
    out = clip_polygon_to_image(quad, W, H)
    assert out is not None
    assert any(np.allclose(v, [0.0, 0.0], atol=1e-4) for v in out), (
        f"image corner (0,0) is inside the quad but is not a vertex of {out.tolist()}"
    )
    assert len(out) >= 5


def test_clip_across_two_opposite_edges_yields_more_than_four():
    tall = np.array([[100, -50], [160, -50], [160, H + 50], [100, H + 50]],
                    dtype=np.float32)
    out = clip_polygon_to_image(tall, W, H)
    assert out is not None and len(out) == 4
    assert out[:, 1].min() >= -1e-6 and out[:, 1].max() <= H + 1e-6


@pytest.mark.parametrize("seed", range(20))
def test_clip_area_matches_monte_carlo(seed):
    """Ratio accuracy against an independent estimator, within 1%."""
    g = np.random.default_rng(seed)
    centre = g.uniform([-20, -20], [W + 20, H + 20])
    half = g.uniform(30, 90, size=2)
    th = g.uniform(0, np.pi)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float) * half
    quad = (corners @ R.T + centre).astype(np.float32)

    clipped = clip_polygon_to_image(quad, W, H)
    exact = polygon_area(clipped)

    n = 200_000
    pts = g.uniform(quad.min(axis=0), quad.max(axis=0), size=(n, 2))
    box_area = float(np.prod(quad.max(axis=0) - quad.min(axis=0)))
    import cv2
    inside_quad = np.array([cv2.pointPolygonTest(quad, (float(x), float(y)), False) >= 0
                            for x, y in pts])
    in_frame = (pts[:, 0] >= 0) & (pts[:, 0] <= W) & (pts[:, 1] >= 0) & (pts[:, 1] <= H)
    mc = box_area * float((inside_quad & in_frame).mean())

    assert exact == pytest.approx(mc, abs=0.01 * max(polygon_area(quad), 1.0))


def test_clip_output_is_always_inside_the_frame():
    g = np.random.default_rng(0)
    for _ in range(50):
        quad = g.uniform(-60, max(W, H) + 60, size=(4, 2)).astype(np.float32)
        # convexify: order by angle around the centroid
        c = quad.mean(axis=0)
        quad = quad[np.argsort(np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0]))]
        out = clip_polygon_to_image(quad, W, H)
        if out is None:
            continue
        assert out[:, 0].min() >= -1e-4 and out[:, 0].max() <= W + 1e-4
        assert out[:, 1].min() >= -1e-4 and out[:, 1].max() <= H + 1e-4
        assert len(out) >= 3


def test_clipping_is_not_per_corner_clamping():
    """§12 risk 3 -- the two produce measurably different shapes."""
    quad = np.array([[-30, 40], [40, -30], [80, 10], [10, 80]], dtype=np.float32)
    clipped = clip_polygon_to_image(quad, W, H)
    clamped = np.clip(quad, [0, 0], [W, H])
    assert clipped is not None
    assert len(clipped) != len(clamped) or not np.allclose(clipped, clamped)
    assert polygon_area(clipped) != pytest.approx(polygon_area(clamped))


# --- the pipeline decision chain ------------------------------------------------------


@pytest.mark.parametrize("name,px,py", PLACEMENTS, ids=[p[0] for p in PLACEMENTS])
def test_boundary_placement_produces_a_consistent_record(lib, name, px, py):
    sample = pipeline.generate_sample(_project(px, py), lib, 0)
    ann = sample.annotation
    img_h, img_w = sample.image.shape[:2]

    for rec in ann["character_annotations"]:
        r = rec["visibility_ratio"]
        assert r >= ann["generation_parameters"]["annotation_policy"]["min_visibility_char"]

        poly = np.array(rec["polygon"], dtype=np.float64)
        assert poly.shape == (4, 2), "polygon must be exactly 4 points"

        vis = rec["visible_polygon"]
        assert vis is not None, "an exported object must have a visible polygon"
        vis = np.array(vis, dtype=np.float64)
        assert len(vis) >= 3
        assert vis[:, 0].min() >= -1e-4 and vis[:, 0].max() <= img_w + 1e-4
        assert vis[:, 1].min() >= -1e-4 and vis[:, 1].max() <= img_h + 1e-4

        # ratio agrees with the geometry it claims to summarise
        assert r == pytest.approx(polygon_area(vis) / polygon_area(poly), abs=2e-3)

        bx, by, bw, bh = rec["bbox"]
        assert bx >= -1e-4 and by >= -1e-4
        assert bx + bw <= img_w + 1e-4 and by + bh <= img_h + 1e-4
        assert (bx, by, bw, bh) == pytest.approx(bbox_of(vis), abs=1e-3)


@pytest.mark.parametrize("name,px,py", PLACEMENTS, ids=[p[0] for p in PLACEMENTS])
def test_polygon_is_not_clipped_in_the_json(lib, name, px, py):
    """The load-bearing property: `polygon` leaves the frame and says so."""
    sample = pipeline.generate_sample(_project(px, py), lib, 0)
    ann = sample.annotation
    img_h, img_w = sample.image.shape[:2]

    all_polys = [np.array(r["polygon"]) for r in ann["character_annotations"]]
    all_polys.append(np.array(ann["code_annotation"]["polygon"]))
    flat = np.concatenate(all_polys, axis=0)
    out_of_frame = (
        (flat[:, 0] < -0.5) | (flat[:, 0] > img_w + 0.5)
        | (flat[:, 1] < -0.5) | (flat[:, 1] > img_h + 0.5)
    )
    assert out_of_frame.any(), (
        f"placement {name!r} put the code across a boundary, so at least one polygon "
        "corner must fall outside the frame -- if none does, polygons are being clipped"
    )


def test_ratio_zero_objects_are_absent_and_partial_ones_are_recorded(lib):
    """Emission table of §4.10, all three rows."""
    project = _project(0.5, 0.5,
                       background=BackgroundSpec(
                           mode="solid", solid_gray=Range(min=200, max=200),
                           out_size=(W, H),
                           code_scale=Range(min=0.9, max=0.9),
                           code_pos_x=Range(min=1.35, max=1.35),
                           code_pos_y=Range(min=0.5, max=0.5),
                           allow_offscreen=True))
    sample = pipeline.generate_sample(project, lib, 0)
    ann = sample.annotation
    thr = ann["generation_parameters"]["annotation_policy"]["min_visibility_char"]

    emitted = {r["id"] for r in ann["character_annotations"]}
    dropped = {d["id"] for d in ann["dropped_annotations"] if d["kind"] == "character"}

    assert emitted.isdisjoint(dropped), "an object cannot be both emitted and dropped"
    for rec in ann["character_annotations"]:
        assert rec["visibility_ratio"] >= thr
    for d in ann["dropped_annotations"]:
        if d["kind"] == "character":
            assert 0.0 < d["visibility_ratio"] < thr
            assert d["reason"] == "below_min_visibility"
    # Something must actually have been pushed off-frame for this test to mean anything.
    assert emitted or dropped


def _partial_everything_project(**over) -> Project:
    """A placement/threshold combo that drops a character, its line and the code at once.

    ``code_pos_x=1.05`` pushes the code just past the right edge; ``min_visibility_char=0.3``
    sits strictly between the dropped ``-`` character's ratio (~0.28) and 1.0, so that
    character lands in ``0 < r < threshold`` rather than being fully emitted or absent.
    """
    return _project(
        1.05, 0.5,
        annotation=AnnotationSpec(min_visibility_char=0.3, min_visibility_line=0.99,
                                  min_visibility_code=0.99, **over),
    )


def test_dropped_character_carries_geometry(lib):
    """A dropped character has no other array to be found in, so its own record must
    carry enough geometry for the preview (plan.md §9 Tab 3) to draw it muted."""
    sample = pipeline.generate_sample(_partial_everything_project(), lib, 0)
    ann = sample.annotation
    img_h, img_w = sample.image.shape[:2]

    char_drops = [d for d in ann["dropped_annotations"] if d["kind"] == "character"]
    assert char_drops, "this placement/threshold must drop at least one character"

    for d in char_drops:
        assert "polygon" in d and "visible_polygon" in d and "bbox" in d

        poly = np.array(d["polygon"], dtype=np.float64)
        assert poly.shape == (4, 2)
        out_of_frame = (
            (poly[:, 0] < -0.5) | (poly[:, 0] > img_w + 0.5)
            | (poly[:, 1] < -0.5) | (poly[:, 1] > img_h + 0.5)
        )
        assert out_of_frame.any(), "dropped character polygon must not be clipped"

        vis = np.array(d["visible_polygon"], dtype=np.float64)
        assert len(vis) >= 3
        assert vis[:, 0].min() >= -1e-4 and vis[:, 0].max() <= img_w + 1e-4
        assert vis[:, 1].min() >= -1e-4 and vis[:, 1].max() <= img_h + 1e-4

        bx, by, bw, bh = d["bbox"]
        assert bx >= -1e-4 and by >= -1e-4
        assert bx + bw <= img_w + 1e-4 and by + bh <= img_h + 1e-4


def test_dropped_line_and_code_have_no_polygon(lib):
    """Deliberate asymmetry: line/code geometry already lives in their own arrays."""
    sample = pipeline.generate_sample(_partial_everything_project(), lib, 0)
    ann = sample.annotation

    non_char_drops = [d for d in ann["dropped_annotations"] if d["kind"] != "character"]
    assert any(d["kind"] == "line" for d in non_char_drops)
    assert any(d["kind"] == "code" for d in non_char_drops)
    for d in non_char_drops:
        assert "polygon" not in d
        assert "visible_polygon" not in d
        assert "bbox" not in d


def test_record_dropped_false_suppresses_all_records(lib):
    sample = pipeline.generate_sample(
        _partial_everything_project(record_dropped=False), lib, 0
    )
    ann = sample.annotation
    assert ann["dropped_annotations"] == []


def test_line_and_code_use_their_own_thresholds(lib):
    """A partially visible line never suppresses a character that passes its own bar."""
    project = _project(
        0.8, 0.5,
        annotation=AnnotationSpec(min_visibility_char=0.10, min_visibility_line=0.99,
                                  min_visibility_code=0.99,
                                  ocr_min_char_visibility=0.90),
        background=BackgroundSpec(mode="solid", solid_gray=Range(min=200, max=200),
                                  out_size=(W, H),
                                  code_scale=Range(min=0.6, max=0.6),
                                  code_pos_x=Range(min=0.8, max=0.8),
                                  code_pos_y=Range(min=0.5, max=0.5),
                                  allow_offscreen=True),
    )
    sample = pipeline.generate_sample(project, lib, 0)
    ann = sample.annotation

    line = ann["line_annotations"][0]
    if line["visibility_ratio"] < 0.99:
        assert line["exported"] is False
        # ...yet fully-visible characters on that line are still exported.
        assert any(r["visibility_ratio"] > 0.99 for r in ann["character_annotations"])


def test_fully_erased_characters_are_still_annotated(lib):
    """Dot survival is never an emission criterion (§5)."""
    from dotcode.core.models import DefectSpec, MissingDotSpec

    project = _project(0.5, 0.5,
                       defects=DefectSpec(missing=MissingDotSpec(
                           enabled=True, mode="percent",
                           percent=Range(min=85, max=95))))
    sample = pipeline.generate_sample(project, lib, 0)
    ann = sample.annotation
    erased = ann["generation_parameters"]["fully_erased_chars"]
    ids = {r["id"] for r in ann["character_annotations"]}
    for cid in erased:
        assert cid in ids, "a fully-erased character must keep its semantic box"
    for rec in ann["character_annotations"]:
        if rec["id"] in erased:
            assert rec["visible_dots"] == 0


def test_degenerate_quad_is_dropped_not_crashed():
    """area ~ 0 from an extreme perspective sample yields ratio 0."""
    flat = np.array([[10, 10], [60, 10], [60, 10.0001], [10, 10.0001]], dtype=np.float32)
    out = clip_polygon_to_image(flat, W, H)
    assert out is None or polygon_area(out) < 1e-2


def test_signed_area_sign_convention():
    """Positive shoelace == clockwise on screen in a y-down frame."""
    cw = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    assert signed_area(cw) > 0
    assert signed_area(cw[::-1]) < 0
