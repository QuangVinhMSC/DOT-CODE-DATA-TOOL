"""Exporter tests (plan.md §7, test row `test_export.py`).

Fixtures are hand-built v3 annotation dicts (matching plan.md §5) plus small in-memory
numpy images -- this file does not import ``pipeline.py``/``layout.py``/``polygons.py``/
``annotate.py``/``transform.py``/``background.py``/``augment.py``, which other agents are
writing concurrently.

Where a fixture needs the *intersection* of a quad with the image frame (to build a
realistic ``visible_polygon``), the frozen ``core/geometry.py`` clipping/area primitives
are used directly -- they are not the code under test here (``core/export/*.py`` is), and
they are exactly what a real ``annotate.py`` would have produced. Expected exporter output
is always computed independently of the exporter code itself: by hand for simple cases, or
via those same frozen primitives composed exactly as plan.md §7 specifies (the plan gives
the formula; the test checks the exporter implements it, not the other way around).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from dotcode.core.export import EXPORTERS, get_exporter
from dotcode.core.export.coco import CocoExporter
from dotcode.core.export.ocr import OcrExporter
from dotcode.core.export.voc import VocExporter
from dotcode.core.export.yolo import YoloDetectExporter, YoloObbExporter
from dotcode.core.geometry import canonicalise_quad, clip_polygon_to_image, min_area_quad, polygon_area
from dotcode.core.models import AnnotationSpec
from dotcode.core.types import Sample

# --------------------------------------------------------------------------------------
# Fixture builders -- hand-rolled v3 records, matching plan.md §5 exactly.
# --------------------------------------------------------------------------------------


def _pts(poly) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in poly]


def char_ann(
    id_: int,
    char: str,
    class_id: int,
    line_id: int,
    slot: int,
    polygon,
    visible_polygon,
    bbox,
    ratio: float,
) -> dict:
    return {
        "id": id_,
        "char": char,
        "class_id": class_id,
        "line_id": line_id,
        "slot": slot,
        "polygon": _pts(polygon),
        "visible_polygon": None if visible_polygon is None else _pts(visible_polygon),
        "bbox": [float(v) for v in bbox],
        "visibility_ratio": float(ratio),
        "visible_dots": 1,
        "total_dots": 1,
    }


def line_ann(line_id: int, text: str, polygon, visible_polygon, bbox, ratio: float) -> dict:
    return {
        "line_id": line_id,
        "text": text,
        "polygon": _pts(polygon),
        "visible_polygon": None if visible_polygon is None else _pts(visible_polygon),
        "bbox": [float(v) for v in bbox],
        "visibility_ratio": float(ratio),
        "exported": ratio >= 0.5,
    }


def make_sample(
    index: int,
    width: int,
    height: int,
    char_anns: list[dict],
    line_anns: list[dict] | None = None,
    image: np.ndarray | None = None,
    seed: int = 0,
) -> Sample:
    if image is None:
        image = np.zeros((height, width, 3), dtype=np.uint8)
    if line_anns is None:
        line_anns = [
            line_ann(
                0,
                "".join(c["char"] for c in char_anns),
                [[0, 0], [width, 0], [width, height], [0, height]],
                [[0, 0], [width, 0], [width, height], [0, height]],
                [0, 0, width, height],
                1.0,
            )
        ]
    ann = {
        "version": 3,
        "image": {"file": f"{index:06d}.jpg", "width": width, "height": height, "channels": 3},
        "code_text": ["".join(c["char"] for c in char_anns)],
        "character_annotations": char_anns,
        "dropped_annotations": [],
        "line_annotations": line_anns,
        "code_annotation": {
            "text": "",
            "polygon": [[0, 0], [width, 0], [width, height], [0, height]],
            "visible_polygon": [[0, 0], [width, 0], [width, height], [0, height]],
            "bbox": [0, 0, width, height],
            "visibility_ratio": 1.0,
            "exported": True,
        },
        "transform_history": [],
        "generation_parameters": {
            "seed": seed,
            "sample_index": index,
            "project_hash": "sha1:test",
            "stream_ids": {},
            "missing_dots": 0,
            "abnormal_dots": 0,
            "fully_erased_chars": [],
            "ink_gray": 40.0,
            "contrast_retries": 0,
            "h_resamples": 0,
            "annotation_policy": {},
        },
    }
    return Sample(index=index, seed=seed, image=image, annotation=ann, image_path=None)


def axis_bbox(poly) -> list[float]:
    p = np.asarray(poly, dtype=float)
    x0, y0 = p[:, 0].min(), p[:, 1].min()
    x1, y1 = p[:, 0].max(), p[:, 1].max()
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


# --------------------------------------------------------------------------------------
# YOLO detect
# --------------------------------------------------------------------------------------


def test_yolo_detect_values_in_unit_range_from_clipped_bbox(tmp_path):
    w, h = 100, 80
    chars = [
        char_ann(0, "A", 3, 0, 0, [[10, 10], [30, 10], [30, 25], [10, 25]], None, [10, 10, 20, 15], 1.0),
        char_ann(1, "B", 5, 0, 1, [[50, 60], [60, 60], [60, 75], [50, 75]], None, [50, 60, 10, 15], 0.5),
        char_ann(2, "C", 7, 0, 2, [[80, 5], [90, 5], [90, 20], [80, 20]], None, [80, 5, 10, 15], 0.1),
    ]
    sample = make_sample(1, w, h, chars)

    exp = YoloDetectExporter()
    exp.begin(tmp_path, {3: "A", 5: "B", 7: "C"}, AnnotationSpec())
    exp.add(sample)
    exp.finish()

    lines = (tmp_path / "labels" / "000001.txt").read_text().strip().splitlines()
    assert len(lines) == 2  # C (ratio 0.1 < 0.3) is dropped

    parsed = {}
    for ln in lines:
        parts = ln.split()
        cid = int(parts[0])
        vals = [float(v) for v in parts[1:]]
        parsed[cid] = vals
        for v in vals:
            assert 0.0 <= v <= 1.0

    # Independently hand-computed cx, cy, w, h from the (already-clipped) bbox field.
    expected_a = [(10 + 20 / 2) / w, (10 + 15 / 2) / h, 20 / w, 15 / h]
    expected_b = [(50 + 10 / 2) / w, (60 + 15 / 2) / h, 10 / w, 15 / h]
    assert parsed[3] == pytest.approx(expected_a, abs=1e-6)
    assert parsed[5] == pytest.approx(expected_b, abs=1e-6)
    assert exp.counts == {"emitted": 2, "dropped_visibility": 1, "policy_rejected": 0}


# --------------------------------------------------------------------------------------
# YOLO OBB
# --------------------------------------------------------------------------------------


def _rotated_rect(cx, cy, w, h, theta_deg) -> np.ndarray:
    th = np.deg2rad(theta_deg)
    r = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return pts @ r.T + np.array([cx, cy])


def test_yolo_obb_fully_visible_emits_unclipped_quad(tmp_path):
    w, h = 100, 80
    polygon = np.array([[20.0, 20.0], [40.0, 20.0], [40.0, 50.0], [20.0, 50.0]])
    chars = [char_ann(0, "A", 3, 0, 0, polygon, polygon, axis_bbox(polygon), 1.0)]
    sample = make_sample(1, w, h, chars)

    exp = YoloObbExporter()
    exp.begin(tmp_path, {3: "A"}, AnnotationSpec())
    exp.add(sample)
    exp.finish()

    line = (tmp_path / "labels_obb" / "000001.txt").read_text().strip()
    parts = line.split()
    assert int(parts[0]) == 3
    coords = np.array([float(v) for v in parts[1:]]).reshape(4, 2)
    coords[:, 0] *= w
    coords[:, 1] *= h
    assert coords == pytest.approx(polygon, abs=1e-3)
    assert exp.counts == {"emitted": 1, "dropped_visibility": 0, "policy_rejected": 0}


def test_yolo_obb_partial_default_policy_min_area_rect_never_clamps(tmp_path):
    w, h = 100, 80
    polygon = _rotated_rect(80, 40, 50, 20, 2)  # clipped ~10% off the right edge
    visible = clip_polygon_to_image(polygon, w, h)
    ratio = polygon_area(visible) / polygon_area(polygon)
    assert 0.3 <= ratio < 1.0  # sanity: lands in the "partial" band

    chars = [char_ann(0, "A", 3, 0, 0, polygon, visible, axis_bbox(visible), ratio)]
    sample = make_sample(1, w, h, chars)

    exp = YoloObbExporter()
    exp.begin(tmp_path, {3: "A"}, AnnotationSpec())  # default obb_partial_policy
    exp.add(sample)
    exp.finish()

    line = (tmp_path / "labels_obb" / "000001.txt").read_text().strip()
    parts = line.split()
    coords = np.array([float(v) for v in parts[1:]]).reshape(4, 2)
    coords[:, 0] *= w
    coords[:, 1] *= h

    # Independent reference: the exact formula plan.md §7 specifies, computed here rather
    # than inside the exporter.
    expected, _ids = canonicalise_quad(min_area_quad(visible), polygon)
    assert coords == pytest.approx(expected.astype(np.float64), abs=1e-2)

    naive_clamped = np.clip(polygon, [0, 0], [w, h])
    assert not np.allclose(coords, naive_clamped, atol=1e-2), (
        "yolo_obb must never emit a per-corner-clamped quad"
    )
    assert exp.counts["emitted"] == 1
    assert exp.counts["policy_rejected"] == 0


def test_yolo_obb_partial_reject_policy_emits_nothing(tmp_path):
    w, h = 100, 80
    polygon = _rotated_rect(80, 40, 50, 20, 2)
    visible = clip_polygon_to_image(polygon, w, h)
    ratio = polygon_area(visible) / polygon_area(polygon)
    assert 0.3 <= ratio < 1.0

    chars = [char_ann(0, "A", 3, 0, 0, polygon, visible, axis_bbox(visible), ratio)]
    sample = make_sample(1, w, h, chars)

    exp = YoloObbExporter()
    exp.begin(tmp_path, {3: "A"}, AnnotationSpec(obb_partial_policy="reject"))
    exp.add(sample)
    exp.finish()

    text = (tmp_path / "labels_obb" / "000001.txt").read_text()
    assert text.strip() == ""
    assert exp.counts == {"emitted": 0, "dropped_visibility": 0, "policy_rejected": 1}


def test_yolo_obb_post_check_rejects_overshooting_min_area_rect(tmp_path):
    """A min-area rect of a badly clipped sliver can itself poke back out of frame; the
    exporter must skip (and count) it rather than clamp it."""
    w, h = 100, 80
    d = 28.284271247461902
    center = np.array([95.0, 40.0])
    polygon = np.array(
        [
            [center[0], center[1] - d],
            [center[0] + d, center[1]],
            [center[0], center[1] + d],
            [center[0] - d, center[1]],
        ]
    )
    visible = clip_polygon_to_image(polygon, w, h)
    ratio = polygon_area(visible) / polygon_area(polygon)
    assert 0.3 <= ratio < 1.0
    rect, _ids = canonicalise_quad(min_area_quad(visible), polygon)
    assert rect[:, 0].max() > w + 1.0  # confirm the fixture actually overshoots

    chars = [char_ann(0, "A", 3, 0, 0, polygon, visible, axis_bbox(visible), ratio)]
    sample = make_sample(1, w, h, chars)

    exp = YoloObbExporter()
    exp.begin(tmp_path, {3: "A"}, AnnotationSpec())
    exp.add(sample)
    exp.finish()

    assert (tmp_path / "labels_obb" / "000001.txt").read_text().strip() == ""
    assert exp.counts == {"emitted": 0, "dropped_visibility": 0, "policy_rejected": 1}


# --------------------------------------------------------------------------------------
# COCO
# --------------------------------------------------------------------------------------


def _shoelace_area(poly) -> float:
    """Reference polygon area, written independently of ``core/geometry.py``."""
    p = np.asarray(poly, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))) / 2.0


def test_coco_segmentation_variable_length_rings_and_area(tmp_path):
    w, h = 60, 60
    pentagon = [[10, 10], [30, 8], [35, 20], [25, 35], [8, 25]]
    hexagon = [[10, 10], [25, 5], [35, 12], [35, 28], [20, 35], [8, 22]]
    chars = [
        char_ann(0, "A", 1, 0, 0, pentagon, pentagon, axis_bbox(pentagon), 1.0),
        char_ann(1, "B", 2, 0, 1, hexagon, hexagon, axis_bbox(hexagon), 1.0),
    ]
    sample = make_sample(1, w, h, chars)

    exp = CocoExporter()
    exp.begin(tmp_path, {1: "A", 2: "B"}, AnnotationSpec())
    exp.add(sample)
    exp.finish()

    record = json.loads((tmp_path / "instances.json").read_text())
    assert len(record["annotations"]) == 2
    by_cat = {a["category_id"]: a for a in record["annotations"]}

    seg5 = by_cat[1]["segmentation"][0]
    seg6 = by_cat[2]["segmentation"][0]
    assert len(seg5) == 2 * 5
    assert len(seg6) == 2 * 6

    assert by_cat[1]["area"] == pytest.approx(_shoelace_area(pentagon), abs=1e-6)
    assert by_cat[2]["area"] == pytest.approx(_shoelace_area(hexagon), abs=1e-6)
    assert by_cat[1]["iscrowd"] == 0
    assert by_cat[1]["bbox"] == pytest.approx(axis_bbox(pentagon))

    try:
        from pycocotools.coco import COCO

        coco = COCO(str(tmp_path / "instances.json"))
        assert len(coco.anns) == 2
    except ImportError:
        pass  # pycocotools not installed -- skip this assertion only, per plan.md §10


# --------------------------------------------------------------------------------------
# VOC
# --------------------------------------------------------------------------------------


def test_voc_boxes_integral_in_frame_and_truncated(tmp_path):
    w, h = 100, 80
    chars = [
        char_ann(0, "A", 1, 0, 0, [[9, 9], [30, 9], [30, 25], [9, 25]], None, [9.6, 9.4, 20.7, 15.2], 1.0),
        char_ann(1, "B", 2, 0, 1, [[40, 40], [55, 40], [55, 55], [40, 55]], None, [40.2, 40.4, 15.4, 14.6], 0.6),
        # Below threshold -- must not appear at all.
        char_ann(2, "C", 3, 0, 2, [[1, 1], [5, 1], [5, 5], [1, 5]], None, [1, 1, 4, 4], 0.1),
        # Deliberately out-of-frame bbox to exercise the clamp.
        char_ann(3, "D", 4, 0, 3, [[-5, -3], [105, -3], [105, 87], [-5, 87]], None, [-5, -3, 110, 90], 1.0),
    ]
    sample = make_sample(1, w, h, chars)

    exp = VocExporter()
    exp.begin(tmp_path, {1: "A", 2: "B", 3: "C", 4: "D"}, AnnotationSpec())
    exp.add(sample)
    exp.finish()

    import xml.etree.ElementTree as ET

    root = ET.fromstring((tmp_path / "000001.xml").read_text())
    objects = root.findall("object")
    assert len(objects) == 3  # C dropped for visibility

    by_name = {}
    for obj in objects:
        name = obj.findtext("name")
        box = obj.find("bndbox")
        vals = {tag: box.findtext(tag) for tag in ("xmin", "ymin", "xmax", "ymax")}
        for v in vals.values():
            assert v == str(int(v))  # integral
        xmin, ymin, xmax, ymax = (int(vals[t]) for t in ("xmin", "ymin", "xmax", "ymax"))
        assert 0 <= xmin <= w - 1 and 0 <= xmax <= w - 1
        assert 0 <= ymin <= h - 1 and 0 <= ymax <= h - 1
        by_name[name] = obj

    assert by_name["A"].findtext("truncated") == "0"
    assert by_name["B"].findtext("truncated") == "1"
    # D's bbox was clamped from [-5,-3,110,90] into frame.
    d_box = by_name["D"].find("bndbox")
    assert int(d_box.findtext("xmin")) == 0
    assert int(d_box.findtext("ymin")) == 0
    assert int(d_box.findtext("xmax")) == w - 1
    assert int(d_box.findtext("ymax")) == h - 1


# --------------------------------------------------------------------------------------
# OCR
# --------------------------------------------------------------------------------------


def test_ocr_skips_lines_below_threshold_and_crop_count_matches(tmp_path):
    w, h = 200, 100
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)

    # Line 0: accepted -- line and every char clear their thresholds.
    l0_poly = [[10, 10], [50, 10], [50, 30], [10, 30]]
    l0_chars = [
        char_ann(0, "A", 1, 0, 0, [[10, 10], [30, 10], [30, 30], [10, 30]], None, [10, 10, 20, 20], 0.95),
        char_ann(1, "B", 2, 0, 1, [[30, 10], [50, 10], [50, 30], [30, 30]], None, [30, 10, 20, 20], 0.99),
    ]
    # Line 1: rejected -- line visibility below ocr_min_line_visibility.
    l1_poly = [[10, 40], [50, 40], [50, 60], [10, 60]]
    l1_chars = [
        char_ann(2, "C", 3, 1, 0, [[10, 40], [30, 40], [30, 60], [10, 60]], None, [10, 40, 20, 20], 1.0),
        char_ann(3, "D", 4, 1, 1, [[30, 40], [50, 40], [50, 60], [30, 60]], None, [30, 40, 20, 20], 1.0),
    ]
    # Line 2: rejected -- line visible enough, but one char is below ocr_min_char_visibility.
    l2_poly = [[10, 70], [50, 70], [50, 90], [10, 90]]
    l2_chars = [
        char_ann(4, "E", 5, 2, 0, [[10, 70], [30, 70], [30, 90], [10, 90]], None, [10, 70, 20, 20], 0.99),
        char_ann(5, "F", 6, 2, 1, [[30, 70], [50, 70], [50, 90], [30, 90]], None, [30, 70, 20, 20], 0.50),
    ]

    lines = [
        line_ann(0, "AB", l0_poly, l0_poly, axis_bbox(l0_poly), 0.99),
        line_ann(1, "CD", l1_poly, l1_poly, axis_bbox(l1_poly), 0.50),
        line_ann(2, "EF", l2_poly, l2_poly, axis_bbox(l2_poly), 0.99),
    ]
    chars = l0_chars + l1_chars + l2_chars
    sample = make_sample(1, w, h, chars, line_anns=lines, image=image)

    exp = OcrExporter()
    exp.begin(tmp_path, {1: "A", 2: "B", 3: "C", 4: "D", 5: "E", 6: "F"}, AnnotationSpec())
    exp.add(sample)
    exp.finish()

    crop_files = sorted((tmp_path / "crops").glob("*.jpg"))
    labels = [json.loads(ln) for ln in (tmp_path / "labels.jsonl").read_text().splitlines()]

    assert len(crop_files) == 1
    assert len(labels) == 1
    assert labels[0]["text"] == "AB"
    assert exp.counts["emitted"] == len(crop_files) == 1
    assert exp.counts["dropped_visibility"] == 2  # line 1 (line-level) + line 2 (char-level)


# --------------------------------------------------------------------------------------
# Class-id integrity
# --------------------------------------------------------------------------------------


def test_class_ids_match_library_not_sorted_order(tmp_path):
    # Deliberately out of alphabetical/insertion order -- classes.txt indices must still
    # land at class_id, never at a re-sorted position (X1).
    classes = {5: "B", 2: "A", 9: "C"}
    w, h = 50, 50
    quad = [[5, 5], [15, 5], [15, 15], [5, 15]]
    chars = [char_ann(0, "B", 5, 0, 0, quad, quad, [5, 5, 10, 10], 1.0)]
    sample = make_sample(1, w, h, chars)

    exp = YoloDetectExporter()
    exp.begin(tmp_path, classes, AnnotationSpec())
    exp.add(sample)
    exp.finish()

    label_line = (tmp_path / "labels" / "000001.txt").read_text().strip()
    assert label_line.split()[0] == "5"

    classes_txt = (tmp_path / "classes.txt").read_text().splitlines()
    assert len(classes_txt) == 10  # max(keys) + 1 == 9 + 1
    assert classes_txt[5] == "B"
    assert classes_txt[2] == "A"
    assert classes_txt[9] == "C"
    assert classes_txt[0] == "__unused_0__"

    coco_exp = CocoExporter()
    coco_exp.begin(tmp_path / "coco", classes, AnnotationSpec())
    coco_exp.add(sample)
    coco_exp.finish()
    record = json.loads((tmp_path / "coco" / "instances.json").read_text())
    cat_by_id = {c["id"]: c["name"] for c in record["categories"]}
    assert cat_by_id == {5: "B", 2: "A", 9: "C"}
    assert record["annotations"][0]["category_id"] == 5


# --------------------------------------------------------------------------------------
# Sample.load round trip
# --------------------------------------------------------------------------------------


def test_sample_load_round_trips(tmp_path):
    w, h = 40, 30
    image = np.random.default_rng(1).integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    sample = make_sample(1, w, h, [], seed=42)

    img_path = tmp_path / "000001.jpg"
    json_path = tmp_path / "000001.json"
    cv2.imwrite(str(img_path), image)
    json_path.write_text(json.dumps(sample.annotation), encoding="utf-8")

    loaded = Sample.load(json_path)
    assert loaded.index == 1
    assert loaded.seed == 42
    assert loaded.image.shape == (h, w, 3)
    assert loaded.annotation == sample.annotation
    assert loaded.image_path == img_path.resolve()


# --------------------------------------------------------------------------------------
# export_report.json reconciliation
# --------------------------------------------------------------------------------------


def test_export_report_counts_reconcile_with_internal_json(tmp_path):
    w, h = 100, 80
    chars_1 = [
        char_ann(0, "A", 1, 0, 0, [[10, 10], [30, 10], [30, 25], [10, 25]], None, [10, 10, 20, 15], 1.0),
        char_ann(1, "B", 2, 0, 1, [[40, 10], [50, 10], [50, 25], [40, 25]], None, [40, 10, 10, 15], 0.1),
    ]
    chars_2 = [
        char_ann(0, "C", 3, 0, 0, [[10, 10], [30, 10], [30, 25], [10, 25]], None, [10, 10, 20, 15], 0.9),
        char_ann(1, "D", 4, 0, 1, [[40, 10], [50, 10], [50, 25], [40, 25]], None, [40, 10, 10, 15], 0.05),
        char_ann(2, "E", 5, 0, 2, [[60, 10], [70, 10], [70, 25], [60, 25]], None, [60, 10, 10, 15], 1.0),
    ]
    s1 = make_sample(1, w, h, chars_1)
    s2 = make_sample(2, w, h, chars_2)

    exp = YoloDetectExporter()
    exp.begin(tmp_path, {1: "A", 2: "B", 3: "C", 4: "D", 5: "E"}, AnnotationSpec())
    exp.add(s1)
    exp.add(s2)
    exp.finish()

    report = json.loads((tmp_path / "export_report_yolo.json").read_text())
    counts = report["counts"]
    total_chars = len(s1.annotation["character_annotations"]) + len(
        s2.annotation["character_annotations"]
    )
    assert counts["emitted"] + counts["dropped_visibility"] + counts["policy_rejected"] == total_chars
    assert counts["emitted"] == exp.counts["emitted"]
    assert counts == exp.counts


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------


def test_registry_has_all_five_exporters():
    assert set(EXPORTERS) == {"yolo", "yolo_obb", "coco", "voc", "ocr"}
    for name in EXPORTERS:
        assert get_exporter(name).name in {"yolo", "yolo_obb", "coco", "voc", "ocr"}


def test_exporters_reject_non_v3_records(tmp_path):
    sample = make_sample(1, 20, 20, [])
    sample.annotation["version"] = 2
    for name in EXPORTERS:
        exp = get_exporter(name)
        exp.begin(tmp_path / name, {}, AnnotationSpec())
        with pytest.raises(ValueError):
            exp.add(sample)
