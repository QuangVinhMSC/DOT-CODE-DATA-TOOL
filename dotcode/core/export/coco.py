"""COCO ``instances.json`` exporter (plan.md §7).

``bbox`` for ``bbox``; ``visible_polygon`` for ``segmentation`` -- a single flat ring of
*variable* length (``[x1,y1,...,xN,yN]``, ``N >= 3``, never fixed at 4). ``area`` is
``polygon_area(visible_polygon)`` -- the area of the exact shape being emitted, not
re-derived from ``bbox`` -- so a clipped sliver's area matches its own polygon exactly.
"""

from __future__ import annotations

import json

from ..geometry import polygon_area
from ..types import Sample
from .base import Exporter, assert_v3

__all__ = ["CocoExporter"]


class CocoExporter(Exporter):
    name = "coco"

    def begin(self, out_dir, classes, spec, **kw) -> None:  # noqa: D102 -- see base
        super().begin(out_dir, classes, spec, **kw)
        self._images: list[dict] = []
        self._annotations: list[dict] = []
        self._next_ann_id = 1

    def add(self, sample: Sample) -> None:
        ann = assert_v3(sample)
        img_w = int(ann["image"]["width"])
        img_h = int(ann["image"]["height"])
        image_id = sample.index
        self._images.append(
            {
                "id": image_id,
                "file_name": ann["image"]["file"],
                "width": img_w,
                "height": img_h,
            }
        )
        for ch in ann["character_annotations"]:
            r = float(ch["visibility_ratio"])
            if r < self.spec.min_visibility_char:
                self.counts["dropped_visibility"] += 1
                continue
            vis = ch.get("visible_polygon")
            if vis is None or len(vis) < 3:
                # r >= threshold should imply a real visible_polygon; guard anyway.
                self.counts["dropped_visibility"] += 1
                continue
            seg = [float(c) for pt in vis for c in pt]
            self._annotations.append(
                {
                    "id": self._next_ann_id,
                    "image_id": image_id,
                    "category_id": int(ch["class_id"]),
                    "bbox": [float(v) for v in ch["bbox"]],
                    "segmentation": [seg],
                    "area": polygon_area(vis),
                    "iscrowd": 0,
                }
            )
            self._next_ann_id += 1
            self.counts["emitted"] += 1

    def finish(self) -> None:
        # Sorted purely for stable JSON output order -- ids stay exactly `class_id` (X1),
        # never re-derived from this ordering.
        categories = [{"id": cid, "name": ch} for cid, ch in sorted(self.classes.items())]
        record = {
            "images": self._images,
            "annotations": self._annotations,
            "categories": categories,
        }
        (self.out_dir / "instances.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        self._write_report()
