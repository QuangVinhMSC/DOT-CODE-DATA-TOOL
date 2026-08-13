"""Visibility, clipping and the internal annotation record (plan.md §4.10, §5).

Two independent jobs live here:

* :func:`resolve_visibility` fills ``visible_polygon`` / ``visible_bbox`` /
  ``visibility_ratio`` on every geometry object reachable from a :class:`Layout`
  (``layout.iter_geometries()`` -- the one place that enumerates them, so a new group type
  can never be silently skipped).
* :func:`build` assembles the exact §5 JSON record: ``polygon`` is always ``transformed_quad``
  (4 points, clockwise, never clipped -- negative or out-of-frame coordinates are preserved);
  ``visible_polygon`` is the variable-length image intersection or ``null``; ``bbox`` is
  axis-aligned and derived from ``visible_polygon``, never carried forward from anywhere else.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import bbox_of, clip_polygon_to_image, polygon_area
from .models import AnnotationSpec
from .types import CharInstance, CodeInstance, Layout, LineInstance

__all__ = ["resolve_visibility", "build"]

_EPS = 1e-9


def resolve_visibility(
    layout: Layout, image_wh: tuple[int, int], spec: AnnotationSpec
) -> None:
    """Fill visibility fields for every char, line and the code, in place.

    ``spec`` is accepted for signature symmetry with the rest of the annotation pipeline and
    because a future per-object clipping policy would read it from here; the clip/ratio
    computation itself (plan.md §4.10) takes no threshold -- thresholding is an *export*
    decision made in :func:`build`, not a visibility-computation one.
    """
    w, h = int(image_wh[0]), int(image_wh[1])
    for geom in layout.iter_geometries():
        visible = clip_polygon_to_image(geom.transformed_quad, w, h)
        geom.visible_polygon = visible
        geom.visible_bbox = bbox_of(visible)
        denom = max(polygon_area(geom.transformed_quad), _EPS)
        geom.visibility_ratio = 0.0 if visible is None else polygon_area(visible) / denom


def _poly_list(poly: np.ndarray | None) -> list[list[float]] | None:
    if poly is None:
        return None
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    return [[float(x), float(y)] for x, y in p]


def _bbox_list(bbox: tuple[float, float, float, float] | None) -> list[float] | None:
    if bbox is None:
        return None
    x, y, w, h = bbox
    return [float(x), float(y), float(w), float(h)]


def _record_dropped(
    dropped: list[dict],
    policy: dict,
    *,
    obj_id: int,
    label: str,
    label_key: str,
    kind: str,
    ratio: float,
    geometry: dict | None = None,
) -> None:
    if not policy.get("record_dropped", True):
        return
    record = {
        "id": obj_id,
        label_key: label,
        "kind": kind,
    }
    if geometry:
        record.update(geometry)
    record["visibility_ratio"] = ratio
    record["reason"] = "below_min_visibility"
    dropped.append(record)


def _emit_char(ch: CharInstance, policy: dict, dropped: list[dict]) -> dict | None:
    geom = ch.geometry
    ratio = float(geom.visibility_ratio)
    if ratio <= 0.0:
        return None  # entirely outside the frame: not exported, not recorded
    if ratio < policy["min_visibility_char"]:
        _record_dropped(
            dropped,
            policy,
            obj_id=ch.id,
            label=ch.char,
            label_key="char",
            kind="character",
            ratio=ratio,
            geometry={
                # A dropped character has no other array carrying its geometry (unlike
                # lines/code, which stay in their own arrays with exported=false), so the
                # preview (plan.md §9 Tab 3) needs it here to draw the muted outline.
                "polygon": _poly_list(geom.transformed_quad),
                "visible_polygon": _poly_list(geom.visible_polygon),
                "bbox": _bbox_list(geom.visible_bbox),
            },
        )
        return None
    return {
        "id": ch.id,
        "char": ch.char,
        "class_id": ch.class_id,
        "line_id": ch.line_id,
        "slot": ch.slot,
        "polygon": _poly_list(geom.transformed_quad),
        "visible_polygon": _poly_list(geom.visible_polygon),
        "bbox": _bbox_list(geom.visible_bbox),
        "visibility_ratio": ratio,
        "visible_dots": ch.visible_dots,
        "total_dots": ch.total_dots,
    }


def _emit_line(ln: LineInstance, policy: dict, dropped: list[dict]) -> dict:
    geom = ln.geometry
    ratio = float(geom.visibility_ratio)
    exported = ratio > 0.0 and ratio >= policy["min_visibility_line"]
    if not exported and ratio > 0.0:
        _record_dropped(
            dropped,
            policy,
            obj_id=ln.line_id,
            label=ln.text,
            label_key="text",
            kind="line",
            ratio=ratio,
        )
    return {
        "line_id": ln.line_id,
        "text": ln.text,
        "polygon": _poly_list(geom.transformed_quad),
        "visible_polygon": _poly_list(geom.visible_polygon),
        "bbox": _bbox_list(geom.visible_bbox),
        "visibility_ratio": ratio,
        "exported": bool(exported),
    }


def _emit_code(code: CodeInstance, policy: dict, dropped: list[dict]) -> dict:
    geom = code.geometry
    ratio = float(geom.visibility_ratio)
    exported = ratio > 0.0 and ratio >= policy["min_visibility_code"]
    if not exported and ratio > 0.0:
        _record_dropped(
            dropped,
            policy,
            obj_id=0,
            label=code.text,
            label_key="text",
            kind="code",
            ratio=ratio,
        )
    return {
        "text": code.text,
        "polygon": _poly_list(geom.transformed_quad),
        "visible_polygon": _poly_list(geom.visible_polygon),
        "bbox": _bbox_list(geom.visible_bbox),
        "visibility_ratio": ratio,
        "exported": bool(exported),
    }


def build(
    index: int,
    image: np.ndarray,
    text_lines: list[str],
    layout: Layout,
    history: list[dict] | None,
    params: dict[str, Any] | None,
) -> dict:
    """Assemble the §5 internal annotation record for one sample.

    ``history`` and ``params`` are accepted as already-built lists/dicts from the pipeline
    and passed through with minimal interpretation:

    * ``history`` becomes ``transform_history`` verbatim.
    * ``params`` supplies ``generation_parameters``. Its optional ``"annotation_policy"``
      sub-dict is layered over ``AnnotationSpec()``'s own defaults (so an absent or partial
      policy still yields the documented thresholds, single-sourced from ``models.py``
      rather than duplicated here); any other keys are copied straight into
      ``generation_parameters``. ``params["sample_index"]`` and ``params["image_file"]``
      default to ``index`` and ``f"{index:06d}.jpg"`` respectively when absent.

    Dot survival is never an emission criterion: ``visible_dots == 0`` is recorded on an
    otherwise-eligible character but does not suppress its label; its id is also present in
    ``generation_parameters.fully_erased_chars`` (derived from ``layout``, the single source
    of truth for that count -- never recomputed here).
    """
    params = dict(params or {})
    history = list(history or [])

    policy = AnnotationSpec().model_dump()
    policy.update(params.get("annotation_policy") or {})

    if image.ndim >= 2:
        h, w = int(image.shape[0]), int(image.shape[1])
    else:
        raise ValueError(f"annotate.build: image has unexpected shape {image.shape!r}")
    channels = int(image.shape[2]) if image.ndim == 3 else 1

    dropped: list[dict] = []
    character_annotations = [
        rec for ch in layout.chars if (rec := _emit_char(ch, policy, dropped)) is not None
    ]
    line_annotations = [_emit_line(ln, policy, dropped) for ln in layout.lines]
    code_annotation = _emit_code(layout.code, policy, dropped)

    gen_params: dict[str, Any] = {
        "seed": params.get("seed", 0),
        "sample_index": params.get("sample_index", index),
        "project_hash": params.get("project_hash", ""),
        "stream_ids": params.get("stream_ids", {}),
        "missing_dots": params.get("missing_dots", 0),
        "abnormal_dots": params.get("abnormal_dots", 0),
        "fully_erased_chars": layout.fully_erased_char_ids(),
        "ink_gray": params.get("ink_gray", 0.0),
        "contrast_retries": params.get("contrast_retries", 0),
        "h_resamples": params.get("h_resamples", 0),
        "annotation_policy": {
            "min_visibility_char": policy["min_visibility_char"],
            "min_visibility_line": policy["min_visibility_line"],
            "min_visibility_code": policy["min_visibility_code"],
            "obb_partial_policy": policy["obb_partial_policy"],
        },
    }
    _reserved = {
        "annotation_policy",
        "seed",
        "sample_index",
        "project_hash",
        "stream_ids",
        "missing_dots",
        "abnormal_dots",
        "ink_gray",
        "contrast_retries",
        "h_resamples",
        "image_file",
    }
    for key, value in params.items():
        if key not in _reserved:
            gen_params[key] = value

    return {
        "version": 3,
        "image": {
            "file": params.get("image_file", f"{index:06d}.jpg"),
            "width": w,
            "height": h,
            "channels": channels,
        },
        "code_text": list(text_lines),
        "character_annotations": character_annotations,
        "dropped_annotations": dropped,
        "line_annotations": line_annotations,
        "code_annotation": code_annotation,
        "transform_history": history,
        "generation_parameters": gen_params,
    }
