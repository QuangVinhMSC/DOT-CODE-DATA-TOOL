"""Character library I/O and class-id assignment (plan.md §2.1, §7).

The one rule that matters here: **class ids are append-only**. ``add_char`` assigns
``next_class_id`` and increments it; nothing ever sorts or renumbers. Sorting library keys
would renumber every class after an insertion point the first time a character is added --
which the draft explicitly plans for -- silently invalidating every previously exported
label. ``classes.txt`` is a *projection* of ``{class_id: char}``, never a source of truth.
"""

from __future__ import annotations

import json
from pathlib import Path

from .models import CharacterLibrary, CharTemplate

__all__ = [
    "load_library",
    "save_library",
    "resolve_library_path",
    "add_char",
    "remove_char",
    "rename_char",
    "classes_map",
    "classes_list",
    "write_classes_txt",
]


def resolve_library_path(
    library_path: str, project_path: str | Path | None
) -> Path:
    """Resolve a recorded ``library_path`` to a concrete file, one rule for every caller.

    ``Project.library_path`` is a bare string with no resolution rule of its own, and the
    CLI and the GUI used to disagree about what it was relative to -- the CLI resolved it
    against the current working directory, the GUI against the project file's directory --
    so a shipped preset opened with a populated library from the CLI and an empty one from
    the GUI, silently. This is the one place that ambiguity is resolved, in order, first
    existing file wins:

      1. an absolute ``library_path`` is used as-is;
      2. relative to ``project_path``'s directory, if a project path is known -- a project
         and its library should move together;
      3. relative to the current working directory -- what the CLI already did, so every
         existing project and script keeps working.

    Callers that also want the packaged default (``data/characters/default.json``) as a
    last resort supply it as ``library_path`` themselves when the recorded path is falsy;
    that fallback stays caller-specific rather than living here, since not every caller
    wants it (the GUI must not silently substitute the shipped default for a project's own,
    possibly-missing, library).

    If none of the candidates exist, the cwd-relative candidate is returned anyway so the
    caller's own error handling (``load_library`` raises on a missing file) reports a
    sensible path rather than this function inventing a "not found" of its own.
    """
    raw = Path(library_path)
    if raw.is_absolute():
        return raw
    candidates: list[Path] = []
    if project_path is not None:
        candidates.append(Path(project_path).resolve().parent / raw)
    cwd_candidate = Path.cwd() / raw
    candidates.append(cwd_candidate)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return cwd_candidate


def load_library(path: str | Path) -> CharacterLibrary:
    """Load and fully validate a library JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    lib = CharacterLibrary.model_validate(raw)
    _check_consistency(lib)
    return lib


def save_library(lib: CharacterLibrary, path: str | Path) -> None:
    _check_consistency(lib)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(lib.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _check_consistency(lib: CharacterLibrary) -> None:
    """Invariants the per-template validators cannot see."""
    seen: dict[int, str] = {}
    for key, tpl in lib.templates.items():
        if key != tpl.char:
            raise ValueError(
                f"library key {key!r} does not match template char {tpl.char!r}"
            )
        if tpl.class_id in seen:
            raise ValueError(
                f"duplicate class_id {tpl.class_id} on {tpl.char!r} and "
                f"{seen[tpl.class_id]!r}; class ids must be unique and append-only"
            )
        if tpl.class_id >= lib.next_class_id:
            raise ValueError(
                f"template {tpl.char!r} has class_id {tpl.class_id} >= "
                f"next_class_id {lib.next_class_id}; next_class_id must stay ahead"
            )
        seen[tpl.class_id] = tpl.char


def add_char(
    lib: CharacterLibrary,
    char: str,
    rows: int,
    cols: int,
    grid: list[str],
    *,
    advance_cols: float | None = None,
    row_offset: float = 0.0,
    tags: list[str] | None = None,
) -> CharTemplate:
    """Add a character, assigning ``class_id = next_class_id`` then incrementing.

    Mutates ``lib`` in place and returns the new template. Any ``rows``/``cols``
    combination is accepted -- the engine imposes no preferred dimensions (§0).
    """
    if char in lib.templates:
        raise ValueError(f"character {char!r} already exists in library {lib.name!r}")
    tpl = CharTemplate(
        char=char,
        class_id=lib.next_class_id,
        rows=rows,
        cols=cols,
        grid=list(grid),
        advance_cols=advance_cols,
        row_offset=row_offset,
        tags=list(tags or []),
    )
    lib.templates[char] = tpl
    lib.next_class_id += 1
    return tpl


def remove_char(lib: CharacterLibrary, char: str) -> CharTemplate:
    """Remove a character, retiring its ``class_id`` permanently.

    Mutates ``lib`` in place and returns the removed template. ``next_class_id`` is
    **never** decremented and no other ``class_id`` is renumbered -- the gap left behind
    becomes an ``__unused_N__`` placeholder in ``classes_list`` so indices never shift.
    """
    if char not in lib.templates:
        raise ValueError(f"character {char!r} not found in library {lib.name!r}")
    return lib.templates.pop(char)


def rename_char(lib: CharacterLibrary, old: str, new: str) -> CharTemplate:
    """Rename a character, preserving its ``class_id``.

    A rename relabels an existing glyph class -- it does not create a new one -- so the
    ``class_id`` stays the same. Mutates ``lib`` in place and returns the renamed template.
    """
    if old not in lib.templates:
        raise ValueError(f"character {old!r} not found in library {lib.name!r}")
    if new in lib.templates:
        raise ValueError(f"character {new!r} already exists in library {lib.name!r}")
    tpl = lib.templates.pop(old)
    tpl.char = new
    lib.templates[new] = tpl
    return tpl


def classes_map(lib: CharacterLibrary) -> dict[int, str]:
    """``{class_id: char}`` straight from the library -- never derived by sorting (X1)."""
    return {tpl.class_id: tpl.char for tpl in lib.templates.values()}


def classes_list(lib: CharacterLibrary) -> list[str]:
    """Dense ``classes.txt`` projection indexed by ``class_id``.

    Gaps -- if a character is ever removed -- become ``__unused_N__`` placeholders so
    indices never shift.
    """
    mapping = classes_map(lib)
    if not mapping:
        return []
    return [mapping.get(i, f"__unused_{i}__") for i in range(lib.next_class_id)]


def write_classes_txt(lib: CharacterLibrary, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(classes_list(lib)) + "\n", encoding="utf-8")
