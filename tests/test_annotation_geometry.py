"""Tests for dotcode.core.polygons / dotcode.core.annotate (plan.md §4.3, §4.10, §5).

Two things this file exists to catch:

(A) **Semantic independence** -- ``nominal_quad`` is frozen at layout time and must never be
    affected by anything that happens to the dot list afterwards.
(B) **Ownership** -- geometry is reachable through exactly one path (``*.geometry``), no
    pipeline function threads a second, parallel quad collection alongside a ``Layout``, and
    a mutation made through one reference is visible through every other reference.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from dotcode.core import annotate, layout as layout_mod, polygons
from dotcode.core.geometry import bbox_of, polygon_area
from dotcode.core.library import load_library
from dotcode.core.models import (
    AnnotationSpec,
    LayoutSpec,
    LineSpec,
    Range,
    RenderStyle,
)
from dotcode.core.rng import sample_rngs
from dotcode.core.types import CharacterGeometry, GroupGeometry

LIBRARY_PATH = "data/characters/default.json"


def _build_layout(base_seed: int, sample_index: int, pattern: str = "AB-12"):
    lib = load_library(LIBRARY_PATH)
    style = RenderStyle()
    layout_spec = LayoutSpec(
        lines=[LineSpec(source="pattern", pattern=pattern)],
        char_spacing=1.0,
        char_spacing_jitter=Range(min=-0.3, max=0.3),
        line_spacing=20.0,
        line_spacing_jitter=Range(min=0.0, max=0.0),
        char_baseline_jitter=Range(min=-0.2, max=0.2),
        char_rotation_jitter=Range(min=-4.0, max=4.0),
        baseline_mode="center",
    )
    rngs = sample_rngs(base_seed, sample_index)
    text = layout_mod.resolve_text(layout_spec, rngs.text)
    result = layout_mod.lay_out(
        text, lib, style, {}, layout_spec, rngs.style, rngs.layout, AnnotationSpec()
    )
    return result, text


# ------------------------------------------------------------------------------------------
# (A) Semantic independence
# ------------------------------------------------------------------------------------------


def test_nominal_quad_bit_identical_across_two_identically_seeded_runs():
    lay1, text1 = _build_layout(101, 5)
    lay2, text2 = _build_layout(101, 5)
    assert text1 == text2

    assert len(lay1.chars) == len(lay2.chars)
    for c1, c2 in zip(lay1.chars, lay2.chars):
        np.testing.assert_array_equal(c1.geometry.nominal_quad, c2.geometry.nominal_quad)
        np.testing.assert_array_equal(c1.geometry.corner_ids, c2.geometry.corner_ids)
    np.testing.assert_array_equal(
        lay1.code.geometry.nominal_quad, lay2.code.geometry.nominal_quad
    )


def test_nominal_quad_survives_deleting_the_dots():
    lay, _ = _build_layout(202, 1)
    saved_quads = [ch.geometry.nominal_quad.copy() for ch in lay.chars]
    saved_line_quads = [ln.geometry.nominal_quad.copy() for ln in lay.lines]
    saved_code_quad = lay.code.geometry.nominal_quad.copy()

    # Simulate defects.apply deleting every dot -- nominal geometry must not move.
    lay.dots.clear()
    lay.refresh_dot_counts()

    for ch, saved in zip(lay.chars, saved_quads):
        np.testing.assert_array_equal(ch.geometry.nominal_quad, saved)
        assert ch.visible_dots == 0
    for ln, saved in zip(lay.lines, saved_line_quads):
        np.testing.assert_array_equal(ln.geometry.nominal_quad, saved)
    np.testing.assert_array_equal(lay.code.geometry.nominal_quad, saved_code_quad)

    # And every character is still considered "fully erased" but NOT dropped from `chars`.
    assert set(lay.fully_erased_char_ids()) == {ch.id for ch in lay.chars}
    assert len(lay.chars) > 0


def test_build_nominal_never_rebuilds_from_a_different_dot_set():
    """Calling build_nominal a second time on the same objects must raise, not silently
    rebuild -- this is the mechanism that makes (A) hold structurally, not just by luck."""
    lay, _ = _build_layout(303, 2)
    with pytest.raises(RuntimeError):
        polygons.build_nominal(lay.dots, lay.chars, lay.lines, lay.code, AnnotationSpec())


def test_char_pad_actually_inflates_the_nominal_quad():
    """Independent oracle: the nominal quad's own minAreaRect area must grow by
    approximately the padding, not just its bbox (a loose sanity check that char_pad is
    wired through, not silently ignored)."""
    lib = load_library(LIBRARY_PATH)
    style = RenderStyle()
    layout_spec = LayoutSpec(lines=[LineSpec(source="pattern", pattern="A")])
    rngs = sample_rngs(9, 0)
    text = layout_mod.resolve_text(layout_spec, rngs.text)

    lay_small = layout_mod.lay_out(
        text, lib, style, {}, layout_spec, sample_rngs(9, 0).style, sample_rngs(9, 0).layout,
        AnnotationSpec(char_pad=0.0, line_pad=0.0, code_pad=0.0),
    )
    lay_big = layout_mod.lay_out(
        text, lib, style, {}, layout_spec, sample_rngs(9, 0).style, sample_rngs(9, 0).layout,
        AnnotationSpec(char_pad=5.0, line_pad=0.0, code_pad=0.0),
    )
    area_small = polygon_area(lay_small.chars[0].geometry.nominal_quad)
    area_big = polygon_area(lay_big.chars[0].geometry.nominal_quad)
    assert area_big > area_small


# ------------------------------------------------------------------------------------------
# (B) Ownership
# ------------------------------------------------------------------------------------------


def test_char_instance_has_exactly_one_geometry_field():
    lay, _ = _build_layout(404, 0)
    ch = lay.chars[0]
    quad_like_fields = [
        f
        for f in ch.__dataclass_fields__
        if f != "geometry" and ("quad" in f.lower() or "polygon" in f.lower() or "cid" in f.lower())
    ]
    assert quad_like_fields == []
    assert isinstance(ch.geometry, CharacterGeometry)


def test_line_and_code_have_exactly_one_geometry_field():
    lay, _ = _build_layout(404, 0)
    for ln in lay.lines:
        quad_like = [
            f
            for f in ln.__dataclass_fields__
            if f != "geometry" and ("quad" in f.lower() or "polygon" in f.lower())
        ]
        assert quad_like == []
        assert isinstance(ln.geometry, GroupGeometry)
    quad_like = [
        f
        for f in lay.code.__dataclass_fields__
        if f != "geometry" and ("quad" in f.lower() or "polygon" in f.lower())
    ]
    assert quad_like == []


_FORBIDDEN_PARAM_SUBSTRINGS = ("quads", "polygons", "cids", "quad_list", "polygon_list")


def test_no_function_signature_carries_a_bare_quad_collection_alongside_layout():
    """Namespace scan: for every public function in layout/polygons/annotate, if it accepts
    a `Layout` it must not *also* accept a bare parallel collection of quads/polygons/ids --
    geometry travels attached to the object that owns it, never as a sibling argument."""
    modules = (layout_mod, polygons, annotate)
    for mod in modules:
        for name in getattr(mod, "__all__", []):
            fn = getattr(mod, name)
            if not inspect.isfunction(fn):
                continue
            params = inspect.signature(fn).parameters
            param_names = [p.lower() for p in params]
            forbidden_hits = [
                p for p in param_names if any(sub in p for sub in _FORBIDDEN_PARAM_SUBSTRINGS)
            ]
            assert forbidden_hits == [], (
                f"{mod.__name__}.{name} takes forbidden bare-collection parameter(s) "
                f"{forbidden_hits}"
            )


def test_mutating_char_geometry_is_observable_through_iter_geometries():
    lay, _ = _build_layout(505, 0)
    ch = lay.chars[0]
    new_quad = np.array([[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]], dtype=np.float32)
    ch.geometry.transformed_quad = new_quad

    geoms = list(lay.iter_geometries())
    assert geoms[0] is ch.geometry
    np.testing.assert_array_equal(geoms[0].transformed_quad, new_quad)

    # And resolve_visibility, which only ever touches geometry via iter_geometries(), must
    # produce effects observable straight back through layout.chars[i].geometry.
    annotate.resolve_visibility(lay, (10_000, 10_000), AnnotationSpec())
    assert ch.geometry.visible_polygon is not None
    np.testing.assert_array_almost_equal(
        bbox_of(ch.geometry.visible_polygon), bbox_of(new_quad)
    )


def test_layout_chars_and_iter_geometries_share_the_same_objects():
    lay, _ = _build_layout(606, 0)
    geoms = list(lay.iter_geometries())
    expected = [c.geometry for c in lay.chars] + [l.geometry for l in lay.lines] + [
        lay.code.geometry
    ]
    assert len(geoms) == len(expected)
    for g1, g2 in zip(geoms, expected):
        assert g1 is g2


# ------------------------------------------------------------------------------------------
# annotate.resolve_visibility: independent numeric oracle
# ------------------------------------------------------------------------------------------


def test_resolve_visibility_ratio_matches_hand_computed_clip():
    lay, _ = _build_layout(707, 0)
    # Overwrite the code's transformed_quad with a hand-chosen 20x20 square centred on the
    # origin, then clip against a 10x10 image: only the [0,0]-[10,10] quadrant overlaps.
    lay.code.geometry.transformed_quad = np.array(
        [[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]], dtype=np.float32
    )
    annotate.resolve_visibility(lay, (10, 10), AnnotationSpec())

    # Independent hand computation: intersection area = 10*10 = 100, full quad area =
    # 20*20 = 400 -> ratio = 0.25; visible bbox = (0, 0, 10, 10).
    assert lay.code.geometry.visibility_ratio == pytest.approx(0.25, abs=1e-6)
    assert lay.code.geometry.visible_bbox == pytest.approx((0.0, 0.0, 10.0, 10.0), abs=1e-4)


def test_resolve_visibility_zero_for_quad_entirely_offscreen():
    lay, _ = _build_layout(808, 0)
    lay.code.geometry.transformed_quad = np.array(
        [[-100.0, -100.0], [-90.0, -100.0], [-90.0, -90.0], [-100.0, -90.0]], dtype=np.float32
    )
    annotate.resolve_visibility(lay, (50, 50), AnnotationSpec())
    assert lay.code.geometry.visibility_ratio == 0.0
    assert lay.code.geometry.visible_polygon is None
    assert lay.code.geometry.visible_bbox is None


# ------------------------------------------------------------------------------------------
# annotate.build: emission rules (§5 / §4.10)
# ------------------------------------------------------------------------------------------


def test_build_omits_character_below_threshold_but_keeps_it_in_dropped():
    lay, text = _build_layout(909, 0, pattern="AB")
    image = np.zeros((40, 200, 3), dtype=np.uint8)
    spec = AnnotationSpec(min_visibility_char=0.3)
    annotate.resolve_visibility(lay, (200, 40), spec)

    # Force a real, already-resolved ratio into the "dropped" band (0 < ratio < threshold)
    # for the first character, leaving its visible_polygon/bbox consistent with that ratio.
    ch0 = lay.chars[0]
    ch0.geometry.visibility_ratio = 0.05
    assert ch0.geometry.visible_polygon is not None  # sanity: still nonzero-area

    rec = annotate.build(
        0, image, text, lay, history=[], params={"annotation_policy": spec.model_dump()}
    )
    emitted_ids = {c["id"] for c in rec["character_annotations"]}
    assert ch0.id not in emitted_ids
    dropped_ids = {d["id"] for d in rec["dropped_annotations"]}
    assert ch0.id in dropped_ids


def test_build_never_drops_a_character_for_zero_visible_dots():
    lay, text = _build_layout(1010, 0, pattern="A")
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    annotate.resolve_visibility(lay, (200, 200), AnnotationSpec())

    lay.dots.clear()
    lay.refresh_dot_counts()

    rec = annotate.build(0, image, text, lay, history=[], params={})
    assert len(rec["character_annotations"]) == 1
    assert rec["character_annotations"][0]["visible_dots"] == 0
    assert rec["character_annotations"][0]["id"] in rec["generation_parameters"]["fully_erased_chars"]


def test_build_polygon_field_is_never_clipped_and_may_be_negative():
    lay, text = _build_layout(1111, 0, pattern="A")
    image = np.zeros((5, 5, 3), dtype=np.uint8)  # tiny image forces heavy off-frame extent
    lay.code.geometry.transformed_quad = np.array(
        [[-50.0, -50.0], [50.0, -50.0], [50.0, 50.0], [-50.0, 50.0]], dtype=np.float32
    )
    for ch in lay.chars:
        ch.geometry.transformed_quad = np.array(
            [[-50.0, -50.0], [-40.0, -50.0], [-40.0, -40.0], [-50.0, -40.0]], dtype=np.float32
        )
    annotate.resolve_visibility(lay, (5, 5), AnnotationSpec())
    rec = annotate.build(0, image, text, lay, history=[], params={})
    # The character is fully offscreen -> ratio 0 -> not emitted; verify the code polygon
    # (still emitted with exported: false) carries its true, unclipped negative coordinates.
    assert rec["code_annotation"]["polygon"][0][0] == pytest.approx(-50.0)
    assert rec["code_annotation"]["exported"] is False


def test_build_line_and_code_always_present_with_exported_flag():
    lay, text = _build_layout(1212, 0, pattern="AB-12")
    image = np.zeros((5, 5, 3), dtype=np.uint8)
    annotate.resolve_visibility(lay, (5, 5), AnnotationSpec())
    rec = annotate.build(0, image, text, lay, history=[], params={})
    assert len(rec["line_annotations"]) == len(lay.lines)
    assert "exported" in rec["code_annotation"]
    for ln_rec in rec["line_annotations"]:
        assert "exported" in ln_rec


def test_build_version_and_image_fields():
    lay, text = _build_layout(1313, 0, pattern="A1")
    image = np.zeros((60, 640, 3), dtype=np.uint8)
    annotate.resolve_visibility(lay, (640, 60), AnnotationSpec())
    rec = annotate.build(
        7, image, text, lay, history=[{"op": "homography", "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}],
        params={"seed": 42, "sample_index": 7},
    )
    assert rec["version"] == 3
    assert rec["image"] == {"file": "000007.jpg", "width": 640, "height": 60, "channels": 3}
    assert rec["generation_parameters"]["sample_index"] == 7
    assert rec["generation_parameters"]["seed"] == 42
    assert rec["transform_history"][0]["op"] == "homography"


def test_build_annotation_policy_defaults_when_params_omit_it():
    lay, text = _build_layout(1414, 0, pattern="A")
    image = np.zeros((60, 60, 3), dtype=np.uint8)
    annotate.resolve_visibility(lay, (60, 60), AnnotationSpec())
    rec = annotate.build(0, image, text, lay, history=[], params={})
    default_policy = AnnotationSpec().model_dump()
    assert rec["generation_parameters"]["annotation_policy"]["min_visibility_char"] == (
        default_policy["min_visibility_char"]
    )
