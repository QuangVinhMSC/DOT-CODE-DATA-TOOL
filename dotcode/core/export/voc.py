"""Pascal-VOC XML exporter (plan.md §7).

One XML file per image. ``bbox`` -> integer ``xmin/ymin/xmax/ymax``, clamped to
``[0, w-1]``/``[0, h-1]`` (``bbox`` is already inside the frame -- the clamp only guards
float-rounding at the very edge). ``<truncated>1</truncated>`` marks any object with
``visibility_ratio < 1``.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ..types import Sample
from .base import Exporter, assert_v3

__all__ = ["VocExporter"]


def _sub(parent: ET.Element, tag: str, text) -> ET.Element:
    el = ET.SubElement(parent, tag)
    el.text = str(text)
    return el


class VocExporter(Exporter):
    name = "voc"

    def add(self, sample: Sample) -> None:
        ann = assert_v3(sample)
        img_w = int(ann["image"]["width"])
        img_h = int(ann["image"]["height"])
        stem = Path(ann["image"]["file"]).stem

        root = ET.Element("annotation")
        _sub(root, "folder", self.out_dir.name)
        _sub(root, "filename", ann["image"]["file"])
        size = ET.SubElement(root, "size")
        _sub(size, "width", img_w)
        _sub(size, "height", img_h)
        _sub(size, "depth", ann["image"].get("channels", 3))
        _sub(root, "segmented", 0)

        for ch in ann["character_annotations"]:
            r = float(ch["visibility_ratio"])
            if r < self.spec.min_visibility_char:
                self.counts["dropped_visibility"] += 1
                continue
            x, y, w, h = ch["bbox"]
            xmin = min(max(int(round(x)), 0), img_w - 1)
            ymin = min(max(int(round(y)), 0), img_h - 1)
            xmax = min(max(int(round(x + w)), 0), img_w - 1)
            ymax = min(max(int(round(y + h)), 0), img_h - 1)

            obj = ET.SubElement(root, "object")
            _sub(obj, "name", ch["char"])
            _sub(obj, "pose", "Unspecified")
            _sub(obj, "truncated", 0 if r >= 1.0 else 1)
            _sub(obj, "difficult", 0)
            box = ET.SubElement(obj, "bndbox")
            _sub(box, "xmin", xmin)
            _sub(box, "ymin", ymin)
            _sub(box, "xmax", xmax)
            _sub(box, "ymax", ymax)
            self.counts["emitted"] += 1

        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        tree.write(self.out_dir / f"{stem}.xml", encoding="utf-8", xml_declaration=True)

    def finish(self) -> None:
        self._write_report()
