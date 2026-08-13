"""Exporter registry (plan.md §7).

``get_exporter(name)`` resolves one of ``OutputSpec.exporters``'s five literal names to a
fresh :class:`~dotcode.core.export.base.Exporter` instance, so ``pipeline.py``/``cli.py``
never need to import each exporter module by hand.
"""

from __future__ import annotations

from .base import Exporter, assert_v3, compute_split, dense_classes_list
from .coco import CocoExporter
from .ocr import OcrExporter
from .voc import VocExporter
from .yolo import YoloDetectExporter, YoloObbExporter

__all__ = [
    "Exporter",
    "assert_v3",
    "compute_split",
    "dense_classes_list",
    "EXPORTERS",
    "get_exporter",
    "YoloDetectExporter",
    "YoloObbExporter",
    "CocoExporter",
    "VocExporter",
    "OcrExporter",
]

EXPORTERS: dict[str, type[Exporter]] = {
    "yolo": YoloDetectExporter,
    "yolo_obb": YoloObbExporter,
    "coco": CocoExporter,
    "voc": VocExporter,
    "ocr": OcrExporter,
}


def get_exporter(name: str) -> Exporter:
    """Instantiate the exporter registered under ``name`` (one of ``OutputSpec.exporters``)."""
    try:
        cls = EXPORTERS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown exporter {name!r}; expected one of {sorted(EXPORTERS)}"
        ) from exc
    return cls()
