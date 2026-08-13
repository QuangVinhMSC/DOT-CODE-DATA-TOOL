"""Runtime types, not persisted (plan.md §3).

**Geometry ownership rule (issue 2).** :class:`Layout` is the only container. A character's
geometry is reachable by exactly one path -- ``layout.chars[i].geometry`` -- and every
transform stage takes and returns a ``Layout``. There is no ``quads``/``cids`` list, no
``CharInstance.quad``, and no stage signature that accepts geometry separately from the
instance that owns it. Two mutable copies of the same geometry diverge the first time a
stage forgets one of them, and the failure is silent.

**Nominal vs visible (issue 1).** ``nominal_quad`` is the intended semantic region, built
in ``lay_out`` from the *pre-defect* dot set and frozen. ``transformed_quad`` carries it
through H, deformation and placement, is always exactly 4 points, and is **never clipped**.
``visible_polygon`` is the image intersection, computed at annotation time for clipping and
diagnostics only. Printing defects, ink morphology, bleed and fragmentation may change the
visible ink but never redefine semantic geometry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .dots import Dot
from .geometry import Quad

__all__ = [
    "CharacterGeometry",
    "CharInstance",
    "GroupGeometry",
    "LineInstance",
    "CodeInstance",
    "Layout",
    "Sample",
]


@dataclass
class CharacterGeometry:
    """The ONE owner of a character's annotation geometry. Nothing else stores a quad."""

    nominal_quad: Quad
    """(4,2) -- the intended semantic region, frozen pre-defect, in CODE space.
    Never mutated after creation; it is the audit trail."""

    transformed_quad: Quad
    """(4,2) -- ``nominal_quad`` carried through H, deformation and placement.
    Always exactly 4 points. NEVER clipped."""

    corner_ids: np.ndarray
    """(4,) int -- identity of each corner in the original character frame."""

    visible_polygon: np.ndarray | None = None
    """(N,2), N >= 3, or None -- ``image ∩ transformed_quad``. Variable vertex count."""

    visible_bbox: tuple[float, float, float, float] | None = None
    """x, y, w, h derived from ``visible_polygon``; already inside the frame."""

    visibility_ratio: float = 1.0
    """``area(visible) / area(transformed)``; 0.0 == entirely offscreen."""


@dataclass
class CharInstance:
    id: int
    char: str
    class_id: int
    line_id: int
    slot: int
    geometry: CharacterGeometry
    total_dots: int = 0
    """ON cells at layout time."""
    visible_dots: int = 0
    """Survivors after defects -- DIAGNOSTIC ONLY, never a label source."""


@dataclass
class GroupGeometry:
    """Lines and the whole code; same rules, no per-corner character identity needed."""

    nominal_quad: Quad
    transformed_quad: Quad
    corner_ids: np.ndarray
    visible_polygon: np.ndarray | None = None
    visible_bbox: tuple[float, float, float, float] | None = None
    visibility_ratio: float = 1.0


@dataclass
class LineInstance:
    line_id: int
    text: str
    char_ids: list[int]
    geometry: GroupGeometry


@dataclass
class CodeInstance:
    text: str
    """Lines joined with " "."""
    geometry: GroupGeometry


@dataclass
class Layout:
    """The single mutable object the pipeline threads through."""

    dots: list[Dot]
    chars: list[CharInstance]
    lines: list[LineInstance]
    code: CodeInstance

    def iter_geometries(self):
        """Every geometry object in the layout, in a fixed order.

        The one place transform stages should enumerate geometry, so a new group type can
        never be silently skipped by a stage that hand-rolled its own loop.
        """
        for ch in self.chars:
            yield ch.geometry
        for ln in self.lines:
            yield ln.geometry
        yield self.code.geometry

    def code_size(self) -> tuple[float, float]:
        """``(width, height)`` of the code's current ``transformed_quad`` extent."""
        q = np.asarray(self.code.geometry.transformed_quad, dtype=np.float64)
        return (
            float(q[:, 0].max() - q[:, 0].min()),
            float(q[:, 1].max() - q[:, 1].min()),
        )

    def refresh_dot_counts(self) -> None:
        """Recount surviving dots per character. Diagnostics only -- never a label source.

        A character with zero survivors keeps its full semantic box; ``visible_dots == 0``
        is recorded so a consumer who wants such characters filtered can filter them.
        """
        counts: dict[int, int] = {}
        for d in self.dots:
            counts[d.char_id] = counts.get(d.char_id, 0) + 1
        for ch in self.chars:
            ch.visible_dots = counts.get(ch.id, 0)

    def fully_erased_char_ids(self) -> list[int]:
        return [c.id for c in self.chars if c.total_dots > 0 and c.visible_dots == 0]


@dataclass
class Sample:
    index: int
    seed: int
    """The sample's base_seed; streams derive from (seed, index)."""
    image: np.ndarray
    """HxWx3 uint8, BGR (OpenCV order)."""
    annotation: dict
    """Exactly the §5 record."""
    image_path: Path | None = None
    """Set once written; the OCR exporter needs the pixels."""

    dot_centres: np.ndarray | None = None
    """(N,2) image-space dot centres, or None. Populated only on request (GUI overlays);
    never written to the annotation record and never read by an exporter."""

    @staticmethod
    def load(json_path: str | Path) -> "Sample":
        """Reconstruct a Sample from ``000001.json`` + the image it references.

        The internal JSON is a complete, image-referencing record:
        ``annotation["image"]["file"]`` is resolved relative to ``json_path.parent``.
        This is what makes ``dotcode export --from DIR`` implementable without
        regenerating -- the OCR exporter cuts crops and therefore needs pixels.
        """
        import cv2  # local import: keeps `Sample` usable in geometry-only contexts

        jp = Path(json_path)
        ann = json.loads(jp.read_text(encoding="utf-8"))
        img_file = ann["image"]["file"]
        img_path = (jp.parent / img_file).resolve()
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Sample.load: cannot read image {img_path}")
        params = ann.get("generation_parameters", {})
        return Sample(
            index=int(params.get("sample_index", 0)),
            seed=int(params.get("seed", 0)),
            image=image,
            annotation=ann,
            image_path=img_path,
        )
