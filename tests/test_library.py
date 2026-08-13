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


def test_remove_char_leaves_unused_placeholder_and_keeps_other_indices(lib):
    before = library.classes_map(lib)
    a_id = lib.templates["A"].class_id

    removed = library.remove_char(lib, "A")

    assert removed.char == "A"
    assert removed.class_id == a_id
    assert "A" not in lib.templates
    after_list = library.classes_list(lib)
    assert after_list[a_id] == f"__unused_{a_id}__"
    for class_id, char in before.items():
        if class_id == a_id:
            continue
        assert after_list[class_id] == char
    library._check_consistency(lib)


def test_remove_char_does_not_lower_next_class_id(lib):
    next_before = lib.next_class_id
    library.remove_char(lib, "A")
    assert lib.next_class_id == next_before

    tpl = library.add_char(lib, "#", rows=1, cols=1, grid=["1"])
    assert tpl.class_id == next_before  # fresh id, never the retired one


def test_remove_char_rejects_missing_character(lib):
    with pytest.raises(ValueError, match="not found"):
        library.remove_char(lib, "?")


def test_rename_char_preserves_class_id_and_key(lib, tmp_path):
    a_id = lib.templates["A"].class_id

    tpl = library.rename_char(lib, "A", "Alpha")

    assert tpl.char == "Alpha"
    assert tpl.class_id == a_id
    assert "A" not in lib.templates
    assert lib.templates["Alpha"] is tpl
    library._check_consistency(lib)

    out = tmp_path / "renamed.json"
    library.save_library(lib, out)
    again = library.load_library(out)
    assert again.templates["Alpha"].class_id == a_id


def test_rename_char_rejects_missing_source(lib):
    with pytest.raises(ValueError, match="not found"):
        library.rename_char(lib, "?", "Y")


def test_rename_char_rejects_existing_target(lib):
    with pytest.raises(ValueError, match="already exists"):
        library.rename_char(lib, "A", "B")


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


# --------------------------------------------------------------------------------------
# CLI: lib remove / lib rename
# --------------------------------------------------------------------------------------


def test_cli_lib_remove_end_to_end(tmp_path, lib):
    from dotcode import cli

    a_id = lib.templates["A"].class_id
    lib_path = tmp_path / "lib.json"
    library.save_library(lib, lib_path)

    assert cli.main(["lib", "--library", str(lib_path), "remove", "--char", "A"]) == 0

    on_disk = library.load_library(lib_path)
    assert "A" not in on_disk.templates
    assert on_disk.next_class_id == lib.next_class_id
    assert library.classes_list(on_disk)[a_id] == f"__unused_{a_id}__"


def test_cli_lib_remove_missing_char_errors(tmp_path, lib):
    from dotcode import cli

    lib_path = tmp_path / "lib.json"
    library.save_library(lib, lib_path)

    assert cli.main(["lib", "--library", str(lib_path), "remove", "--char", "?"]) == 1


def test_cli_lib_rename_end_to_end(tmp_path, lib):
    from dotcode import cli

    a_id = lib.templates["A"].class_id
    lib_path = tmp_path / "lib.json"
    library.save_library(lib, lib_path)

    assert cli.main(
        ["lib", "--library", str(lib_path), "rename", "--from", "A", "--to", "Alpha"]
    ) == 0

    on_disk = library.load_library(lib_path)
    assert "A" not in on_disk.templates
    assert on_disk.templates["Alpha"].class_id == a_id


def test_cli_lib_rename_onto_existing_errors(tmp_path, lib):
    from dotcode import cli

    lib_path = tmp_path / "lib.json"
    library.save_library(lib, lib_path)

    assert cli.main(
        ["lib", "--library", str(lib_path), "rename", "--from", "A", "--to", "B"]
    ) == 1


# --------------------------------------------------------------------------------------
# resolve_library_path: one resolution rule shared by every caller
# --------------------------------------------------------------------------------------


def test_resolve_library_path_absolute_wins_regardless_of_project(tmp_path):
    target = tmp_path / "somewhere" / "lib.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}", encoding="utf-8")

    project_dir = tmp_path / "project_dir"
    project_dir.mkdir()
    project_path = project_dir / "p.dcgen.json"

    resolved = library.resolve_library_path(str(target), project_path)
    assert resolved == target


def test_resolve_library_path_prefers_project_relative_over_cwd(tmp_path, monkeypatch):
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    project_path = project_dir / "p.dcgen.json"
    (project_dir / "lib.json").write_text('{"project": true}', encoding="utf-8")

    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / "lib.json").write_text('{"cwd": true}', encoding="utf-8")
    monkeypatch.chdir(cwd_dir)

    resolved = library.resolve_library_path("lib.json", project_path)
    assert resolved == project_dir / "lib.json"


def test_resolve_library_path_falls_back_to_cwd_when_project_relative_missing(
    tmp_path, monkeypatch
):
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    project_path = project_dir / "p.dcgen.json"
    # no lib.json next to the project

    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / "lib.json").write_text('{"cwd": true}', encoding="utf-8")
    monkeypatch.chdir(cwd_dir)

    resolved = library.resolve_library_path("lib.json", project_path)
    assert resolved == cwd_dir / "lib.json"


def test_resolve_library_path_with_no_project_path_uses_cwd(tmp_path, monkeypatch):
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / "lib.json").write_text('{"cwd": true}', encoding="utf-8")
    monkeypatch.chdir(cwd_dir)

    resolved = library.resolve_library_path("lib.json", None)
    assert resolved == cwd_dir / "lib.json"


def test_resolve_library_path_returns_cwd_candidate_when_nothing_exists(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    resolved = library.resolve_library_path("missing/lib.json", None)
    assert resolved == tmp_path / "missing" / "lib.json"
