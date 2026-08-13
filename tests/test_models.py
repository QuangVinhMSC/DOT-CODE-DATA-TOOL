"""Schema validation, round-trips and the migration chain (plan.md §2, §2.9)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from dotcode.core import migrate
from dotcode.core.models import (
    AnnotationSpec,
    CharTemplate,
    GeometricSpec,
    LineSpec,
    OutputSpec,
    PartialRenderStyle,
    Project,
    Range,
    RenderStyle,
    SlotSpec,
    default_project,
)


# --- Range / IntRange -----------------------------------------------------------------

def test_range_rejects_inverted_bounds():
    with pytest.raises(ValidationError):
        Range(min=5.0, max=1.0)


def test_range_min_equals_max_is_deterministic():
    import numpy as np
    r = Range(min=2.5, max=2.5, dist="normal")
    g = np.random.default_rng(0)
    assert all(r.sample(g) == 2.5 for _ in range(10))


def test_normal_distribution_stays_inside_bounds():
    import numpy as np
    r = Range(min=-1.0, max=1.0, dist="normal")
    g = np.random.default_rng(0)
    assert all(-1.0 <= r.sample(g) <= 1.0 for _ in range(500))


# --- CharTemplate ---------------------------------------------------------------------

def test_grid_dims_are_validated_not_trusted():
    """rows/cols are redundant with grid; validate, don't trust (M10)."""
    with pytest.raises(ValidationError):  # too few rows
        CharTemplate(char="X", class_id=0, rows=3, cols=2, grid=["11", "00"])
    with pytest.raises(ValidationError):  # wrong row width
        CharTemplate(char="X", class_id=0, rows=2, cols=2, grid=["11", "000"])
    with pytest.raises(ValidationError):  # bad alphabet
        CharTemplate(char="X", class_id=0, rows=1, cols=2, grid=["1x"])


def test_rows_by_cols_is_height_by_width():
    tpl = CharTemplate(char="-", class_id=0, rows=1, cols=5, grid=["01110"])
    assert tpl.rows == 1 and tpl.cols == 5


def test_char_template_forbids_extra_fields():
    with pytest.raises(ValidationError):
        CharTemplate(char="X", class_id=0, rows=1, cols=1, grid=["1"], dot_size=3)


# --- LineSpec (C6) --------------------------------------------------------------------

def test_line_spec_round_trips_in_both_source_modes():
    a = LineSpec(source="pattern", pattern="[A-Z]{3}-[0-9]{5}")
    b = LineSpec(source="slots", slots=[SlotSpec(mode="fixed", value="A")],
                 pattern_hint="[A-Z]")
    for spec in (a, b):
        assert LineSpec.model_validate(json.loads(spec.model_dump_json())) == spec


def test_line_spec_rejects_pattern_and_slots_together():
    with pytest.raises(ValidationError):
        LineSpec(source="pattern", pattern="A", slots=[SlotSpec(mode="fixed", value="A")])
    with pytest.raises(ValidationError):
        LineSpec(source="slots", pattern="A", slots=[SlotSpec(mode="fixed", value="A")])


def test_line_spec_requires_the_field_its_source_names():
    with pytest.raises(ValidationError):
        LineSpec(source="pattern")
    with pytest.raises(ValidationError):
        LineSpec(source="slots")


# --- RenderStyle merge (M5) -----------------------------------------------------------

def test_partial_style_merge_is_field_level_replacement():
    base = RenderStyle(dot_diameter=3.0, pitch_x=5.0)
    merged = base.merge(PartialRenderStyle(dot_diameter=9.0))
    assert merged.dot_diameter == 9.0
    assert merged.pitch_x == 5.0          # untouched field falls through
    assert base.dot_diameter == 3.0       # merge does not mutate


def test_partial_style_overrides_a_range_whole():
    base = RenderStyle(dot_diameter_jitter=Range(min=0.8, max=1.2))
    merged = base.merge(PartialRenderStyle(dot_diameter_jitter=Range(min=1.0, max=1.0)))
    assert (merged.dot_diameter_jitter.min, merged.dot_diameter_jitter.max) == (1.0, 1.0)


def test_merge_with_none_is_identity():
    base = RenderStyle()
    assert base.merge(None) is base


def test_ssaa_is_not_a_render_style_field():
    """ssaa is a canvas property, not a property of the letter A (M4)."""
    assert "ssaa" not in RenderStyle.model_fields
    assert "ssaa" in OutputSpec.model_fields


def test_geometric_spec_owns_no_translation_or_uniform_scale():
    """Placement owns those; a second set of knobs would be silently dead (C3)."""
    fields = set(GeometricSpec.model_fields)
    assert not fields & {"translate_x", "translate_y", "scale", "zoom"}


def test_each_prob_is_a_declared_model_not_a_free_dict():
    """A free-form dict defeats extra='forbid', so a typo'd key silently disables an
    effect (M1)."""
    from dotcode.core.models import ImageAugSpec
    with pytest.raises(ValidationError):
        ImageAugSpec(each_prob={"guasian_blur": 1.0})  # typo must be rejected


# --- Project validators ---------------------------------------------------------------

def test_project_round_trips():
    p = default_project()
    assert Project.model_validate(json.loads(p.model_dump_json())) == p


def test_flip_plus_ocr_validator_fires():
    """Flips produce mirrored glyphs; code_text labels would be wrong (G4)."""
    with pytest.raises(ValidationError, match="mirrored"):
        Project(
            geometric=GeometricSpec(flip_h_prob=0.5),
            output=OutputSpec(exporters=["ocr"]),
        )


def test_flip_without_ocr_is_fine():
    Project(geometric=GeometricSpec(flip_h_prob=0.5), output=OutputSpec(exporters=["yolo"]))


def test_visibility_sanity_validator_fires():
    with pytest.raises(ValidationError, match="less character visibility"):
        Project(annotation=AnnotationSpec(min_visibility_char=0.9,
                                          ocr_min_char_visibility=0.5))
    with pytest.raises(ValidationError):
        Project(annotation=AnnotationSpec(min_visibility_char=0.0))


def test_project_forbids_extra_fields():
    with pytest.raises(ValidationError):
        Project(unknown_knob=1)


# --- Migration chain (G6) -------------------------------------------------------------

def test_migration_chain_lifts_a_v1_file_to_v3(tmp_path):
    """The v1 file carries the pre-Revision-2 shapes: ssaa in style, GUI-local split
    fields, one fused augment block, a bare poisson bool -- and no annotation block."""
    v1 = {
        "version": 1,
        "library_path": "data/characters/default.json",
        "style": {"dot_diameter": 3.0, "pitch_x": 5.0, "pitch_y": 5.0, "ssaa": 8},
        "val_ratio": 0.2,
        "split_seed": 777,
        "layout": {"lines": [{"source": "pattern", "pattern": "AB"}]},
        "augment": {
            "dilate": {"min": 0.0, "max": 1.0},
            "gaussian_blur": {"min": 0.0, "max": 2.0},
            "poisson_noise": True,
            "each_prob": {"dilate": 0.5, "gaussian_blur": 0.3},
        },
    }
    p = tmp_path / "old.dcgen.json"
    p.write_text(json.dumps(v1), encoding="utf-8")

    project = migrate.load_project(p)

    assert project.version == 3
    assert project.output.ssaa == 8              # M4: moved out of style
    assert project.output.val_ratio == 0.2       # M8: moved into OutputSpec
    assert project.output.split_seed == 777
    assert project.ink_aug.dilate.max == 1.0     # C7: split out of the fused block
    assert project.ink_aug.each_prob.dilate == 0.5
    assert project.image_aug.gaussian_blur.max == 2.0
    assert project.image_aug.each_prob.gaussian_blur == 0.3
    assert project.image_aug.poisson_scale.max > 0.0   # M9: bool became a Range
    assert project.annotation == AnnotationSpec()      # inserted by _v2_to_v3
    assert project.background.allow_offscreen is True


def test_v2_to_v3_inserts_the_annotation_block():
    raw = migrate._v2_to_v3({"version": 2, "background": {"material": "metal"}})
    assert raw["version"] == 3
    assert raw["annotation"] == {}
    assert raw["background"]["allow_offscreen"] is True
    assert raw["background"]["material"] == "metal"


def test_migrate_refuses_a_future_version():
    with pytest.raises(ValueError, match="upgrade dotcode"):
        migrate.migrate_raw({"version": 99})


def test_current_version_matches_the_model():
    assert migrate.CURRENT_VERSION == Project().version == 3


def test_save_and_load_project_round_trip(tmp_path):
    p = default_project()
    path = tmp_path / "p.dcgen.json"
    migrate.save_project(p, path)
    assert migrate.load_project(path) == p
