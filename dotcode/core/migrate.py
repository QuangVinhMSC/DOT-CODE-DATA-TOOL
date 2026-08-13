"""Project-file version upgrades (plan.md §2.9, G6).

``extra="forbid"`` means any field added after a release hard-fails every saved project.
So every model change bumps ``Project.version`` and adds one migration function here.

Migrations operate on the raw dict, never on a validated model -- a v1 dict cannot be
validated by the v3 schema, which is the whole point.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .models import Project

__all__ = ["MIGRATIONS", "CURRENT_VERSION", "migrate_raw", "load_project", "save_project"]

CURRENT_VERSION: int = Project.model_fields["version"].default


def _v1_to_v2(raw: dict[str, Any]) -> dict[str, Any]:
    """v1 -> v2: the Revision 2 model corrections (M4, M8, M5, C7, M9, M1).

    * ``ssaa`` moves out of ``style`` into ``output`` -- supersampling is a canvas
      property, not a property of the letter ``A``.
    * ``val_ratio`` / ``split_seed`` move from GUI-local top-level keys into ``output``.
    * a single legacy ``augment`` block splits into ``ink_aug`` (pre-composite, on the
      alpha map) and ``image_aug`` (post-composite, on the frame).
    * the legacy ``poisson_noise`` bool becomes a ``poisson_scale`` Range.
    """
    raw = dict(raw)

    style = dict(raw.get("style") or {})
    output = dict(raw.get("output") or {})

    if "ssaa" in style:  # M4
        output.setdefault("ssaa", style.pop("ssaa"))
    for key in ("val_ratio", "split_seed"):  # M8
        if key in raw:
            output.setdefault(key, raw.pop(key))

    legacy = dict(raw.pop("augment", None) or {})
    if legacy:  # C7 -- one blob becomes two stages
        ink_keys = {"dilate", "erode", "bleed", "fragment_strength"}
        ink = {k: v for k, v in legacy.items() if k in ink_keys}
        image = {k: v for k, v in legacy.items() if k not in ink_keys and k != "each_prob"}
        probs = dict(legacy.get("each_prob") or {})
        ink_prob_keys = {"dilate", "erode", "bleed", "fragment"}
        ink["each_prob"] = {k: v for k, v in probs.items() if k in ink_prob_keys}
        image["each_prob"] = {k: v for k, v in probs.items() if k not in ink_prob_keys}
        raw.setdefault("ink_aug", ink)
        raw.setdefault("image_aug", image)

    image_aug = dict(raw.get("image_aug") or {})
    if isinstance(image_aug.get("poisson_noise"), bool):  # M9
        on = image_aug.pop("poisson_noise")
        image_aug.setdefault("poisson_scale", {"min": 1.0, "max": 1.0} if on else {"min": 0.0, "max": 0.0})
    if image_aug:
        raw["image_aug"] = image_aug

    # M5: style_overrides was dict[str, dict]; the shape is unchanged on the wire, but
    # drop any key that is not a PartialRenderStyle field rather than hard-failing later.
    overrides = raw.get("style_overrides")
    if isinstance(overrides, dict):
        allowed = {
            "dot_diameter", "dot_diameter_jitter", "pitch_x", "pitch_y",
            "pitch_jitter_x", "pitch_jitter_y", "dot_aspect", "dot_angle",
            "dot_alpha_jitter", "ink_gray_jitter",
        }
        raw["style_overrides"] = {
            ch: {k: v for k, v in (od or {}).items() if k in allowed}
            for ch, od in overrides.items()
        }

    if style:
        raw["style"] = style
    if output:
        raw["output"] = output
    raw["version"] = 2
    return raw


def _v2_to_v3(raw: dict[str, Any]) -> dict[str, Any]:
    """v2 -> v3: the Revision 3 nominal/visible annotation split.

    Inserts a default ``annotation`` block and ``background.allow_offscreen``. This is the
    first migration that exists for a real reason -- which is exactly why the v1->v2
    template was written in Phase 1.

    A v2 project's ``polygon`` semantics (clipped, 4 points, centre-inside emission) are
    *not* recoverable, so the migration only restores schema validity; previously exported
    label files stay v2 and must not be read with v3 tooling (§5).
    """
    raw = dict(raw)
    raw.setdefault("annotation", {})

    bg = dict(raw.get("background") or {})
    bg.setdefault("allow_offscreen", True)
    raw["background"] = bg

    raw["version"] = 3
    return raw


MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {
    1: _v1_to_v2,
    2: _v2_to_v3,
}


def migrate_raw(raw: dict[str, Any]) -> dict[str, Any]:
    """Lift a raw project dict to ``CURRENT_VERSION``."""
    version = int(raw.get("version", 1))
    if version > CURRENT_VERSION:
        raise ValueError(
            f"project file is version {version}, but this build only understands up to "
            f"{CURRENT_VERSION}; upgrade dotcode"
        )
    while version < CURRENT_VERSION:
        if version not in MIGRATIONS:
            raise ValueError(f"no migration registered from project version {version}")
        raw = MIGRATIONS[version](raw)
        new_version = int(raw.get("version", version))
        if new_version <= version:
            raise RuntimeError(
                f"migration from v{version} did not advance the version field"
            )
        version = new_version
    return raw


def load_project(path: str | Path) -> Project:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Project.model_validate(migrate_raw(raw))


def save_project(project: Project, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(project.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
