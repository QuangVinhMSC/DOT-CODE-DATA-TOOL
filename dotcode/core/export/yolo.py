"""YOLO detect + YOLO-OBB exporters (plan.md §7).

**yolo** (detect) reads ``bbox`` -- axis-aligned, derived from ``visible_polygon`` and
therefore already inside the frame -- and normalises *after* clipping.

**yolo_obb** reads ``polygon`` (the unclipped ``transformed_quad``) when the object is
(numerically) fully visible, and falls back to a genuine oriented rect of the *visible*
region -- ``canonicalise_quad(min_area_quad(visible_polygon), polygon)`` -- under the
default ``min_area_rect`` partial policy. ``reject`` skips partially-visible objects
outright. **No corner is ever independently clamped**: a per-corner ``np.clip`` of a
rotated quad is not the intersection of anything (see ``core/geometry.py``). A final
post-check drops (and counts) any emitted quad with a corner more than 1 px outside the
frame -- possible in principle for a min-area rect of a badly clipped sliver.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geometry import canonicalise_quad, min_area_quad
from ..types import Sample
from .base import Exporter, assert_v3, dense_classes_list

__all__ = ["YoloDetectExporter", "YoloObbExporter"]

_FULLY_VISIBLE = 1.0 - 1e-6
_CORNER_TOL_PX = 1.0


def _label_dir(base: Path, split: str | None) -> Path:
    d = base / split if split else base
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_classes_txt(out_dir: Path, classes: dict[int, str]) -> list[str]:
    classes_list = dense_classes_list(classes)
    (out_dir / "classes.txt").write_text(
        ("\n".join(classes_list) + "\n") if classes_list else "", encoding="utf-8"
    )
    return classes_list


class YoloDetectExporter(Exporter):
    """``class cx cy w h``, normalised by image size, from the clipped ``bbox``."""

    name = "yolo"

    def begin(self, out_dir, classes, spec, **kw) -> None:  # noqa: D102 -- see base
        super().begin(out_dir, classes, spec, **kw)
        (self.out_dir / "labels").mkdir(parents=True, exist_ok=True)
        classes_list = _write_classes_txt(self.out_dir, self.classes)
        self._write_data_yaml(classes_list)

    def _write_data_yaml(self, classes_list: list[str]) -> None:
        split_paths = self._is_val is not None
        lines = [
            f"path: {self.out_dir.resolve().as_posix()}",
            f"train: images/{'train' if split_paths else ''}".rstrip("/"),
            f"val: images/{'val' if split_paths else ''}".rstrip("/"),
            f"nc: {len(classes_list)}",
            "names: [" + ", ".join(repr(c) for c in classes_list) + "]",
        ]
        (self.out_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def add(self, sample: Sample) -> None:
        ann = assert_v3(sample)
        img_w = float(ann["image"]["width"])
        img_h = float(ann["image"]["height"])
        stem = Path(ann["image"]["file"]).stem
        out_lines: list[str] = []
        for ch in ann["character_annotations"]:
            r = float(ch["visibility_ratio"])
            if r < self.spec.min_visibility_char:
                self.counts["dropped_visibility"] += 1
                continue
            x, y, w, h = (float(v) for v in ch["bbox"])
            cx = (x + w / 2.0) / img_w
            cy = (y + h / 2.0) / img_h
            nw = w / img_w
            nh = h / img_h
            for v in (cx, cy, nw, nh):
                assert -1e-6 <= v <= 1.0 + 1e-6, f"yolo: normalised value {v} out of [0,1]"
            cx, cy, nw, nh = (min(1.0, max(0.0, v)) for v in (cx, cy, nw, nh))
            out_lines.append(f"{ch['class_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            self.counts["emitted"] += 1
        label_dir = _label_dir(self.out_dir / "labels", self.split_name(sample.index))
        (label_dir / f"{stem}.txt").write_text(
            ("\n".join(out_lines) + "\n") if out_lines else "", encoding="utf-8"
        )

    def finish(self) -> None:
        self._write_report()


class YoloObbExporter(Exporter):
    """``class x1 y1 x2 y2 x3 y3 x4 y4``, normalised, from the oriented quad."""

    name = "yolo_obb"

    #: OBB labels live in their own directory. ``OutputSpec.exporters`` routinely names
    #: both ``yolo`` and ``yolo_obb``, and both emit one ``.txt`` per image; sharing
    #: ``labels/`` means whichever runs second overwrites the other's file with a
    #: differently-shaped record (5 fields vs 9). Nothing downstream would complain --
    #: a YOLO detect trainer reading a 9-field line fails obscurely or silently mis-parses.
    LABEL_DIR = "labels_obb"

    def begin(self, out_dir, classes, spec, **kw) -> None:  # noqa: D102 -- see base
        super().begin(out_dir, classes, spec, **kw)
        (self.out_dir / self.LABEL_DIR).mkdir(parents=True, exist_ok=True)
        _write_classes_txt(self.out_dir, self.classes)

    def _quad_for(self, ch: dict) -> np.ndarray | None:
        """The (4,2) quad to emit for one character, or ``None`` to skip it.

        Updates ``self.counts`` for every path that does *not* return a quad.
        """
        r = float(ch["visibility_ratio"])
        polygon = np.asarray(ch["polygon"], dtype=np.float64).reshape(4, 2)
        if r >= _FULLY_VISIBLE:
            return polygon
        if r < self.spec.min_visibility_char:
            self.counts["dropped_visibility"] += 1
            return None
        # min_visibility_char <= r < _FULLY_VISIBLE: obb_partial_policy decides.
        if self.spec.obb_partial_policy == "reject":
            self.counts["policy_rejected"] += 1
            return None
        vis = ch.get("visible_polygon")
        if vis is None or len(vis) < 3:
            self.counts["policy_rejected"] += 1
            return None
        rect = min_area_quad(np.asarray(vis, dtype=np.float64))
        quad, _ids = canonicalise_quad(rect, polygon)
        return quad.astype(np.float64)

    def add(self, sample: Sample) -> None:
        ann = assert_v3(sample)
        img_w = float(ann["image"]["width"])
        img_h = float(ann["image"]["height"])
        stem = Path(ann["image"]["file"]).stem
        out_lines: list[str] = []
        for ch in ann["character_annotations"]:
            quad = self._quad_for(ch)
            if quad is None:
                continue
            # Post-check: never emit a corner more than 1 px outside the frame -- possible
            # in principle for a min-area rect of a clipped sliver. Skip, don't clamp.
            if (
                np.any(quad[:, 0] < -_CORNER_TOL_PX)
                or np.any(quad[:, 0] > img_w + _CORNER_TOL_PX)
                or np.any(quad[:, 1] < -_CORNER_TOL_PX)
                or np.any(quad[:, 1] > img_h + _CORNER_TOL_PX)
            ):
                self.counts["policy_rejected"] += 1
                continue
            coords = []
            for px, py in quad:
                coords.append(f"{px / img_w:.6f}")
                coords.append(f"{py / img_h:.6f}")
            out_lines.append(f"{ch['class_id']} " + " ".join(coords))
            self.counts["emitted"] += 1
        label_dir = _label_dir(self.out_dir / self.LABEL_DIR, self.split_name(sample.index))
        (label_dir / f"{stem}.txt").write_text(
            ("\n".join(out_lines) + "\n") if out_lines else "", encoding="utf-8"
        )

    def finish(self) -> None:
        self._write_report()
