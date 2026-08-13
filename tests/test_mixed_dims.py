"""Mixed matrix dimensions, end to end (plan.md §0 invariant, §10, issue 7/8-G).

One code containing `A` (7x5), `-` (1x5), `:` (3x1) and a synthetic `%` (9x4) must pass
through rendering, advance, spacing, baseline, nozzle band, transform, annotation and all
five exporters. The shipped font's 7x5 letters are library *data*, not an engine
constraint: no core algorithm may assume a fixed row count, a fixed column count, or
globally uniform character matrix dimensions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from dotcode.core import defects, library, pipeline, rng
from dotcode.core import layout as layout_mod
from dotcode.core.dots import instantiate_char
from dotcode.core.export import get_exporter
from dotcode.core.models import (
    BackgroundSpec,
    DefectSpec,
    GeometricSpec,
    LayoutSpec,
    LineSpec,
    NozzleSpec,
    OutputSpec,
    Project,
    Range,
)

# rows x cols -- deliberately all different, including a column count of 4 that no
# shipped glyph uses.
CUSTOM_GRID = ["1001", "1001", "0110", "0110", "1111", "0110", "0110", "1001", "1001"]


@pytest.fixture
def mixed_lib():
    lib = library.load_library("data/characters/default.json")
    library.add_char(lib, "%", rows=9, cols=4, grid=CUSTOM_GRID, tags=["custom"])
    return lib


def _project(**over) -> Project:
    base = dict(
        layout=LayoutSpec(lines=[LineSpec(source="pattern", pattern="A-:%")],
                          char_spacing=2.0, baseline_mode="center"),
        background=BackgroundSpec(mode="solid", solid_gray=Range(min=205, max=205),
                                  code_scale=Range(min=0.3, max=0.3),
                                  allow_offscreen=False),
        output=OutputSpec(count=2, ssaa=1, base_seed=13, image_format="png"),
    )
    base.update(over)
    return Project(**base)


EXPECTED_DIMS = {"A": (7, 5), "-": (1, 5), ":": (3, 1), "%": (9, 4)}


def test_library_carries_four_distinct_shapes(mixed_lib):
    for ch, dims in EXPECTED_DIMS.items():
        tpl = mixed_lib.templates[ch]
        assert (tpl.rows, tpl.cols) == dims


def test_dot_counts_and_advances_are_per_character(mixed_lib):
    project = _project()
    g = rng.sample_rngs(0, 0).style
    for ch, (rows, cols) in EXPECTED_DIMS.items():
        tpl = mixed_lib.templates[ch]
        dots, advance = instantiate_char(tpl, project.style, g, 0.0, 0.0)
        assert len(dots) == sum(row.count("1") for row in tpl.grid)
        expected_cols = tpl.cols if tpl.advance_cols is None else tpl.advance_cols
        assert advance == pytest.approx(expected_cols * project.style.pitch_x)


def test_layout_places_all_four_on_a_consistent_baseline(mixed_lib):
    """`center` centres each character's row band on the line's band height, so a 1-row
    `-` and a 9-row `%` share a visual centre line rather than a top edge."""
    project = _project()
    r = rng.sample_rngs(0, 0)
    text = layout_mod.resolve_text(project.layout, r.text)
    lay = layout_mod.lay_out(text, mixed_lib, project.style, project.style_overrides,
                             project.layout, r.style, r.layout,
                             annotation=project.annotation)
    assert [c.char for c in lay.chars] == ["A", "-", ":", "%"]

    centres = {}
    for ch in lay.chars:
        ys = [d.y for d in lay.dots if d.char_id == ch.id]
        centres[ch.char] = (min(ys) + max(ys)) / 2.0
    span = max(centres.values()) - min(centres.values())
    tallest = max(
        max(d.y for d in lay.dots if d.char_id == c.id)
        - min(d.y for d in lay.dots if d.char_id == c.id)
        for c in lay.chars
    )
    assert span < 0.5 * tallest, f"characters are not sharing a baseline: {centres}"


def test_characters_advance_left_to_right_without_overlap(mixed_lib):
    project = _project()
    r = rng.sample_rngs(0, 0)
    text = layout_mod.resolve_text(project.layout, r.text)
    lay = layout_mod.lay_out(text, mixed_lib, project.style, project.style_overrides,
                             project.layout, r.style, r.layout,
                             annotation=project.annotation)
    lefts = []
    for ch in lay.chars:
        xs = [d.x for d in lay.dots if d.char_id == ch.id]
        lefts.append(min(xs))
    assert lefts == sorted(lefts), f"characters are not laid out in order: {lefts}"


def test_nozzle_band_crosses_every_row_count(mixed_lib):
    """C2 -- the band is keyed on y in code space, so it must hit a 1-row `-` and a
    9-row `%` alike. Keyed on matrix row index instead, 'weak row 3' would cross the
    middle of `%` and miss `-` entirely."""
    project = _project(
        defects=DefectSpec(nozzle=NozzleSpec(enabled=True, band_prob=1.0,
                                             band_half_height=Range(min=200, max=200),
                                             band_alpha=Range(min=0.1, max=0.1),
                                             band_scale=Range(min=0.5, max=0.5))),
    )
    r = rng.sample_rngs(0, 0)
    text = layout_mod.resolve_text(project.layout, r.text)
    lay = layout_mod.lay_out(text, mixed_lib, project.style, project.style_overrides,
                             project.layout, r.style, r.layout,
                             annotation=project.annotation)
    before = {d.char_id: [] for d in lay.dots}
    for d in lay.dots:
        before[d.char_id].append(d.alpha)

    after_dots = defects.apply(lay.dots, project.defects, r.defects)
    after = {}
    for d in after_dots:
        after.setdefault(d.char_id, []).append(d.alpha)

    for ch in lay.chars:
        assert max(after[ch.id]) < max(before[ch.id]), (
            f"the nozzle band missed {ch.char!r} ({EXPECTED_DIMS[ch.char]}) -- it is "
            "probably keyed on matrix row index rather than on y"
        )


def test_full_pipeline_annotates_all_four_characters(mixed_lib):
    project = _project(
        geometric=GeometricSpec(rotation=Range(min=-6, max=6),
                                perspective=Range(min=0.0, max=0.12)),
    )
    sample = pipeline.generate_sample(project, mixed_lib, 0)
    ann = sample.annotation
    chars = [r["char"] for r in ann["character_annotations"]]
    assert chars == ["A", "-", ":", "%"]
    for rec in ann["character_annotations"]:
        assert np.array(rec["polygon"]).shape == (4, 2)
        assert rec["total_dots"] > 0
        assert rec["class_id"] == mixed_lib.templates[rec["char"]].class_id


def test_all_five_exporters_write_valid_files(mixed_lib, tmp_path):
    project = _project(
        output=OutputSpec(out_dir=str(tmp_path / "ds"), count=3, ssaa=1, base_seed=13,
                          image_format="png",
                          exporters=["yolo", "yolo_obb", "coco", "voc", "ocr"]),
    )
    result = pipeline.generate_dataset(project, mixed_lib, workers=1)
    assert result["count"] == 3
    out = tmp_path / "ds"

    assert len(list((out / "labels").rglob("*.txt"))) == 3
    assert len(list((out / "labels_obb").rglob("*.txt"))) == 3
    assert len(list(out.glob("*.xml"))) == 3
    assert (out / "instances.json").exists()
    assert (out / "labels.jsonl").exists()

    coco = json.loads((out / "instances.json").read_text(encoding="utf-8"))
    assert len(coco["annotations"]) == 3 * 4  # four characters per sample
    for a in coco["annotations"]:
        assert len(a["segmentation"][0]) >= 6  # >= 3 points, flattened
        assert a["area"] > 0

    # every exporter left its own report -- none overwrote another's
    for name in ("yolo", "yolo_obb", "coco", "voc", "ocr"):
        report = out / f"export_report_{name}.json"
        assert report.exists(), f"{name} wrote no report"
        assert json.loads(report.read_text(encoding="utf-8"))["counts"]["emitted"] > 0


def test_custom_class_id_is_appended_not_renumbered(mixed_lib):
    """Adding a 9x4 glyph must not disturb the shipped 64."""
    base = library.load_library("data/characters/default.json")
    for ch, tpl in base.templates.items():
        assert mixed_lib.templates[ch].class_id == tpl.class_id
    assert mixed_lib.templates["%"].class_id == 64


def test_no_source_file_hardcodes_the_shipped_glyph_dimensions():
    """The shipped 7x5 is library data, not an engine constant.

    Scans the package for `rows=7` / `cols=5` style literals. `data/`, the tests
    themselves and default-library construction are legitimately allowed to name them.
    """
    pattern = re.compile(r"\b(rows\s*=\s*7|cols\s*=\s*5)\b")
    offenders = []
    for path in Path("dotcode").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith(("*", '"""', "'''")):
                continue
            if pattern.search(line):
                offenders.append(f"{path}:{lineno}: {stripped}")
    assert offenders == [], (
        "matrix dimensions are hard-coded outside data/ and tests:\n" + "\n".join(offenders)
    )
