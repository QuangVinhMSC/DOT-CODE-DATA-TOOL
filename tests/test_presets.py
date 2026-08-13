"""Shipped project presets under data/presets/ load, round-trip and generate (plan.md §2.9).

Presets are discovered by globbing rather than hardcoded so an empty or partially-removed
directory fails loudly instead of silently passing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dotcode.core.library import load_library
from dotcode.core.migrate import CURRENT_VERSION, load_project
from dotcode.core.pipeline import generate_sample

PRESET_DIR = Path(__file__).resolve().parent.parent / "data" / "presets"
PRESET_PATHS = sorted(PRESET_DIR.glob("*.dcgen.json"))


def test_at_least_three_presets_found():
    assert len(PRESET_PATHS) >= 3, (
        f"expected at least 3 presets in {PRESET_DIR}, found {len(PRESET_PATHS)}"
    )


@pytest.mark.parametrize("preset_path", PRESET_PATHS, ids=lambda p: p.name)
def test_preset_on_disk_is_current_version(preset_path: Path):
    raw = json.loads(preset_path.read_text(encoding="utf-8"))
    assert raw.get("version") == CURRENT_VERSION == 3


@pytest.mark.parametrize("preset_path", PRESET_PATHS, ids=lambda p: p.name)
def test_preset_loads(preset_path: Path):
    project = load_project(preset_path)
    assert project.version == 3
    assert project.output.ssaa <= 4


@pytest.mark.parametrize("preset_path", PRESET_PATHS, ids=lambda p: p.name)
def test_preset_round_trip_is_stable(preset_path: Path):
    project = load_project(preset_path)
    reparsed = json.loads(json.dumps(project.model_dump()))
    reloaded = load_project(preset_path)
    reparsed_again = json.loads(json.dumps(reloaded.model_dump()))
    assert reparsed == reparsed_again


@pytest.mark.parametrize("preset_path", PRESET_PATHS, ids=lambda p: p.name)
def test_preset_generates_a_sample(preset_path: Path):
    project = load_project(preset_path)
    lib = load_library(project.library_path)

    # Keep the test fast regardless of the preset's own supersampling; the on-disk value
    # (asserted <= 4 above) is what matters for "ready to run as shipped".
    fast_output = project.output.model_copy(update={"ssaa": 1})
    fast_project = project.model_copy(update={"output": fast_output})

    sample = generate_sample(fast_project, lib, 0)

    expected_w, expected_h = project.background.out_size
    assert sample.image.shape == (expected_h, expected_w, 3)

    # A character only ever appears in character_annotations once it clears
    # min_visibility_char (annotate._emit_char returns None otherwise) -- so presence in
    # the list *is* "exported". Recompute against the recorded policy threshold anyway so
    # this test would fail loudly if that contract ever changed.
    chars = sample.annotation["character_annotations"]
    assert len(chars) > 0
    min_visibility_char = sample.annotation["generation_parameters"]["annotation_policy"][
        "min_visibility_char"
    ]
    assert any(c["visibility_ratio"] >= min_visibility_char for c in chars)


_CHECK_INDICES = range(8)


@pytest.mark.parametrize("preset_path", PRESET_PATHS, ids=lambda p: p.name)
def test_preset_keeps_every_character_in_frame(preset_path: Path):
    """No character may vanish off-frame entirely (plan.md risk #11).

    A character with zero overlap with the image gets *no* record at all (neither
    ``character_annotations`` nor ``dropped_annotations`` -- see
    ``annotate._emit_char``), so a shipped preset whose ``background.code_scale`` is too
    large for its line count silently teaches a detector that part of the code is
    background. Checked per index (not on average) over several sample indices, at the
    preset's own on-disk ``ssaa`` and ``code_scale`` -- exactly the "ready to run as
    shipped" configuration.
    """
    project = load_project(preset_path)
    lib = load_library(project.library_path)

    total_chars = sum(len(line.pattern) for line in project.layout.lines if line.pattern)
    assert total_chars > 0, f"{preset_path.name}: no pattern characters to check"

    for index in _CHECK_INDICES:
        sample = generate_sample(project, lib, index)
        kept = len(sample.annotation["character_annotations"])
        # dropped_annotations also carries line/code drops (kind="line"/"code"); only
        # "character" entries count towards "every character in the code is accounted for".
        dropped_chars = sum(
            1
            for d in sample.annotation["dropped_annotations"]
            if d.get("kind") == "character"
        )
        accounted = kept + dropped_chars
        assert accounted == total_chars, (
            f"{preset_path.name} index={index}: only {accounted}/{total_chars} "
            f"characters accounted for (kept={kept}, dropped={dropped_chars}) -- "
            f"{total_chars - accounted} vanished fully off-frame"
        )


_LINE_OVERLAP_CHECK_INDICES = range(12)


@pytest.mark.parametrize("preset_path", PRESET_PATHS, ids=lambda p: p.name)
def test_preset_multiline_codes_do_not_overlap_vertically(preset_path: Path):
    """Consecutive lines in a multi-line code must not vertically overlap.

    A ``line_spacing`` that only clears the nominal font extent (rows * pitch_y) is not
    enough: ``geometric.rotation``/``shear``/``perspective`` apply to the whole layout as
    one homography, and a line that is much wider than it is tall gains extra bounding-box
    height under rotation (~width * sin(theta)), which can eat a nominally-positive gap
    entirely. Checked per index, at the preset's own on-disk settings, over several sample
    indices -- exactly the configuration a user gets by loading the preset as shipped.
    Presets with a single line (or none) skip cleanly so this keeps working as more
    presets are added.
    """
    project = load_project(preset_path)
    if len(project.layout.lines) < 2:
        pytest.skip(f"{preset_path.name}: single-line (or no-line) preset, nothing to overlap")

    lib = load_library(project.library_path)

    for index in _LINE_OVERLAP_CHECK_INDICES:
        sample = generate_sample(project, lib, index)
        lines = sample.annotation["line_annotations"]
        assert len(lines) == len(project.layout.lines)

        extents = []
        for ln in lines:
            ys = [pt[1] for pt in ln["polygon"]]
            y_min, y_max = min(ys), max(ys)
            extents.append((y_min, y_max, (y_min + y_max) / 2.0))
        extents.sort(key=lambda e: e[2])  # order by polygon y-centre, top to bottom

        for (_, y_max_above, _), (y_min_below, _, _) in zip(extents, extents[1:]):
            assert y_max_above < y_min_below, (
                f"{preset_path.name} index={index}: consecutive lines overlap "
                f"vertically (max-y {y_max_above:.1f} >= next min-y {y_min_below:.1f})"
            )
