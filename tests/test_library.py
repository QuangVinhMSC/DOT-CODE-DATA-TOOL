"""Character library and class-id stability (plan.md §2.1, §7, X1/X2)."""

from __future__ import annotations

import json

import pytest

from dotcode.core import library
from dotcode.core.models import CharacterLibrary, CharTemplate

LIB_PATH = "data/characters/default.json"


@pytest.fixture
def lib():
    return library.load_library(LIB_PATH)


def test_shipped_library_loads_and_has_64_glyphs(lib):
    assert len(lib.templates) == 64
    assert lib.next_class_id == 64


def test_shipped_library_uses_rows_by_cols_convention(lib):
    """The draft's '5 x 7' A is rows=7, cols=5 -- taller than it is wide (§0)."""
    a = lib.templates["A"]
    assert (a.rows, a.cols) == (7, 5)
    assert (lib.templates["-"].rows, lib.templates["-"].cols) == (1, 5)
    assert (lib.templates[":"].rows, lib.templates[":"].cols) == (3, 1)


def test_shipped_class_ids_are_dense_and_documented(lib):
    ids = sorted(t.class_id for t in lib.templates.values())
    assert ids == list(range(64))
    assert lib.templates["A"].class_id == 36  # the §5 example
    assert lib.templates["0"].class_id == 0
    assert lib.templates["z"].class_id == 35
    assert lib.templates[":"].class_id == 62
    assert lib.templates["-"].class_id == 63


def test_class_id_is_stable_when_a_character_is_added(lib):
    """Adding a character must not invalidate datasets already exported (X1)."""
    before = library.classes_map(lib)
    before_txt = library.classes_list(lib)

    library.add_char(lib, "#", rows=5, cols=5, grid=["01010", "11111", "01010", "11111", "01010"])

    after = library.classes_map(lib)
    for class_id, char in before.items():
        assert after[class_id] == char, f"class {class_id} was renumbered"
    assert after[64] == "#"
    assert lib.next_class_id == 65
    # classes.txt indices are unchanged; the file only grew.
    assert library.classes_list(lib)[: len(before_txt)] == before_txt


def test_add_char_rejects_a_duplicate(lib):
    with pytest.raises(ValueError, match="already exists"):
        library.add_char(lib, "A", rows=1, cols=1, grid=["1"])


def test_add_char_accepts_unusual_dimensions(lib):
    """The engine imposes no preferred dimensions -- 9x4 is a normal case (§0)."""
    tpl = library.add_char(lib, "§", rows=9, cols=4, grid=["1010"] * 9)
    assert (tpl.rows, tpl.cols) == (9, 4)


def test_classes_list_leaves_placeholders_for_gaps():
    lib = CharacterLibrary(
        name="sparse",
        next_class_id=4,
        templates={
            "A": CharTemplate(char="A", class_id=0, rows=1, cols=1, grid=["1"]),
            "B": CharTemplate(char="B", class_id=3, rows=1, cols=1, grid=["1"]),
        },
    )
    assert library.classes_list(lib) == ["A", "__unused_1__", "__unused_2__", "B"]


def test_loader_rejects_a_key_char_mismatch(tmp_path):
    raw = {
        "version": 1, "name": "bad", "next_class_id": 1,
        "templates": {"A": {"char": "B", "class_id": 0, "rows": 1, "cols": 1,
                            "grid": ["1"], "advance_cols": None, "row_offset": 0.0,
                            "tags": []}},
    }
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        library.load_library(p)


def test_loader_rejects_duplicate_class_ids(tmp_path):
    tpl = {"class_id": 0, "rows": 1, "cols": 1, "grid": ["1"],
           "advance_cols": None, "row_offset": 0.0, "tags": []}
    raw = {"version": 1, "name": "bad", "next_class_id": 1,
           "templates": {"A": {"char": "A", **tpl}, "B": {"char": "B", **tpl}}}
    p = tmp_path / "dup.json"
    p.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate class_id"):
        library.load_library(p)


def test_round_trip(tmp_path, lib):
    out = tmp_path / "rt.json"
    library.save_library(lib, out)
    again = library.load_library(out)
    assert again.model_dump() == lib.model_dump()


def test_write_classes_txt(tmp_path, lib):
    out = tmp_path / "classes.txt"
    library.write_classes_txt(lib, out)
    lines = out.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 64
    assert lines[36] == "A"
