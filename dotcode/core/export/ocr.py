"""OCR crop + label exporter (plan.md §7).

A line is cropped **only if** ``line.visibility_ratio >= ocr_min_line_visibility`` (default
0.98) **and** every character belonging to that line has
``visibility_ratio >= ocr_min_char_visibility`` (default 0.90); otherwise the line is
skipped and counted. A missing character (dropped upstream by ``min_visibility_char``, so
absent from ``character_annotations``) also fails the line, since
``ocr_min_char_visibility >= min_visibility_char`` is a model-level invariant
(``_visibility_sanity``) -- a dropped character was already below the OCR threshold too.

Rectification always uses the intended (unclipped) line ``polygon`` via
``cv2.warpPerspective``, so the crop is geometrically the full intended strip; the
strictness of the two thresholds is what keeps that crop from containing mostly
out-of-frame area. A recognition label is a *string* -- cropping a partly-visible line and
keeping the full text would teach the recogniser to hallucinate, so OCR opts out of partial
visibility entirely rather than inventing a truncated label.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..types import Sample
from .base import Exporter, assert_v3

__all__ = ["OcrExporter"]


def _line_quad_size(quad: np.ndarray) -> tuple[int, int]:
    """Target ``(width, height)`` of the rectified crop for an oriented line quad.

    ``quad`` is canonical (``canonicalise_quad``, §4.5): corner 0 is the one that was
    top-left in the line's own frame, winding clockwise. Width/height take the longer of
    the two parallel-edge estimates, so a slightly non-parallelogram quad (post-deformation)
    still yields a sane target size instead of a squashed crop.
    """
    p0, p1, p2, p3 = quad
    w = max(float(np.hypot(*(p1 - p0))), float(np.hypot(*(p2 - p3))))
    h = max(float(np.hypot(*(p3 - p0))), float(np.hypot(*(p2 - p1))))
    return max(1, int(round(w))), max(1, int(round(h)))


class OcrExporter(Exporter):
    name = "ocr"

    def begin(self, out_dir, classes, spec, **kw) -> None:  # noqa: D102 -- see base
        super().begin(out_dir, classes, spec, **kw)
        (self.out_dir / "crops").mkdir(parents=True, exist_ok=True)
        self._labels_fh = open(self.out_dir / "labels.jsonl", "w", encoding="utf-8")

    def add(self, sample: Sample) -> None:
        ann = assert_v3(sample)
        stem = Path(ann["image"]["file"]).stem

        chars_by_line: dict[int, list[dict]] = {}
        for ch in ann["character_annotations"]:
            chars_by_line.setdefault(ch["line_id"], []).append(ch)

        for line in ann["line_annotations"]:
            r = float(line["visibility_ratio"])
            if r < self.spec.ocr_min_line_visibility:
                self.counts["dropped_visibility"] += 1
                continue

            line_chars = chars_by_line.get(line["line_id"], [])
            if len(line_chars) != len(line["text"]):
                # A missing character was dropped upstream for visibility -- it would have
                # failed the per-char check below too (ocr threshold >= char threshold).
                self.counts["dropped_visibility"] += 1
                continue
            if any(
                float(c["visibility_ratio"]) < self.spec.ocr_min_char_visibility
                for c in line_chars
            ):
                self.counts["dropped_visibility"] += 1
                continue

            quad = np.asarray(line["polygon"], dtype=np.float32).reshape(4, 2)
            w, h = _line_quad_size(quad)
            dst = np.array(
                [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32
            )
            m = cv2.getPerspectiveTransform(quad, dst)
            crop = cv2.warpPerspective(sample.image, m, (w, h))

            rel_path = f"crops/{stem}_{line['line_id']}.jpg"
            cv2.imwrite(str(self.out_dir / rel_path), crop)
            self._labels_fh.write(
                json.dumps({"file": rel_path, "text": line["text"]}) + "\n"
            )
            self.counts["emitted"] += 1

    def finish(self) -> None:
        self._labels_fh.close()
        self._write_report()
