"""Sample and dataset orchestration (plan.md §6).

Three properties of this module are **structural rather than conventional**, and changing
any of them reintroduces a class of silent label corruption:

1. ``defects.apply``, ``augment.run_ink`` and ``augment.run_image`` have no ``Layout``
   parameter, so they cannot mutate semantic geometry even by accident.
2. ``transform.apply_h`` and ``transform.deform`` each take the whole ``Layout``, so dots
   and geometry cannot receive different transforms.
3. ``polygons.build_nominal`` is called exactly once, from inside ``lay_out``, and asserts
   on re-entry -- nominal geometry exists before the first defect and is frozen after.

The frame chain (§4.0) is the other thing to be careful with. Geometry stays in **code**
space right up until placement; only the dots are shifted into the **ink-canvas** frame,
and only so ``rasterize`` can draw them into a buffer whose origin is the post-transform
code bbox min. ``compose`` then returns ``M_total = M · T_ink`` -- placement with that
ink-canvas origin already folded in -- which is applied to geometry in a single call.
Forgetting that call is §12's risk 1, the most likely source of silently wrong labels.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import annotate, augment, background, defects, geometry, render, rng, transform
from . import layout as layout_mod
from .dots import dots_bbox
from .export import get_exporter
from .library import classes_map
from .models import CharacterLibrary, Project
from .types import Layout, Sample

__all__ = ["generate_sample", "generate_dataset", "project_hash", "write_sample"]


#: Output-location fields excluded from :func:`project_hash`. They say *where* a dataset
#: was written, not *how* it was generated, and including them would make the hash differ
#: between two runs of the same recipe into different directories -- which is precisely
#: the comparison the hash exists to support.
_HASH_EXCLUDED_OUTPUT_FIELDS = ("out_dir",)


def project_hash(project: Project) -> str:
    """Stable content hash of the generation recipe, recorded in every sample's JSON.

    One project file plus a seed fully determines a dataset; the hash is what lets a
    consumer notice that two directories were *not* produced by the same recipe. Note
    that this covers the recipe only -- see :data:`_HASH_EXCLUDED_OUTPUT_FIELDS`.
    """
    data = project.model_dump()
    for field in _HASH_EXCLUDED_OUTPUT_FIELDS:
        data.get("output", {}).pop(field, None)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return "sha1:" + hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _deform_history(field: transform.DeformField) -> dict[str, Any] | None:
    """Describe the deformation actually applied, for ``transform_history``."""
    kinds = []
    params: dict[str, float] = {}
    if field.arc_theta:
        kinds.append("arc")
        params["theta"] = float(field.arc_theta)
    if field.wave_amplitude:
        kinds.append("wave")
        params["A"] = float(field.wave_amplitude)
        params["lambda"] = float(field.wave_length)
        params["phase"] = float(field.wave_phase)
    if field.elastic_alpha:
        kinds.append("elastic")
        params["alpha"] = float(field.elastic_alpha)
        params["sigma"] = float(field.elastic_sigma)
    if not kinds:
        return None
    return {"op": "deform", "kind": "+".join(kinds), "params": params}


def generate_sample(
    project: Project,
    lib: CharacterLibrary,
    index: int,
    *,
    collect_dot_centres: bool = False,
) -> Sample:
    """Generate one fully annotated sample.

    Deterministic in ``(project, project.output.base_seed, index)`` alone -- never in
    worker count, chunking or call order, because every stage draws from its own
    ``SeedSequence``-derived stream (§4.9).

    ``collect_dot_centres`` additionally carries the surviving dot centres into image
    space and attaches them to ``Sample.dot_centres`` for the GUI's dot-centre overlay.
    It is a pure read-out: it draws nothing, mutates no geometry, and does not touch the
    annotation record, so a sample generated with it on is byte-identical to one with it
    off.
    """
    r = rng.sample_rngs(project.output.base_seed, index)

    # --- vector domain ----------------------------------------------------------------
    text = layout_mod.resolve_text(project.layout, r.text)
    lay: Layout = layout_mod.lay_out(
        text, lib, project.style, project.style_overrides, project.layout,
        r.style, r.layout, annotation=project.annotation,
    )
    # lay_out() ended by calling polygons.build_nominal(): nominal geometry for every
    # char / line / code exists NOW, before any defect, and is frozen from here on.

    lay.dots, defect_stats = defects.apply_with_stats(lay.dots, project.defects, r.defects)
    lay.refresh_dot_counts()  # diagnostics only -- never a label source

    H, h_resamples = transform.resample_homography(
        project.geometric, r.geometry, lay.code_size(),
        quad_probe=np.asarray(lay.code.geometry.transformed_quad, dtype=np.float64),
    )
    lay = transform.apply_h(lay, H)  # dots AND transformed_quads, one call

    field = transform.build_deformation(
        project.deform, project.background, r.deform, lay.code_size()
    )
    lay = transform.deform(lay, field)  # dots AND transformed_quads, one field

    # --- pixel domain -----------------------------------------------------------------
    # The ink canvas spans the union of the transformed dot extents AND the transformed
    # code quad, so a nominal region that reaches past the outermost *surviving* dot --
    # exactly the missing-dot case -- still lies inside the recorded canvas frame.
    ink_origin, canvas_wh = background.ink_canvas_size(
        dots_bbox(lay.dots), np.asarray(lay.code.geometry.transformed_quad)
    )
    ox, oy = ink_origin
    # Only the DOTS move into the ink-canvas frame. Geometry stays in code space and is
    # carried to image space in one step by M_total below.
    ink_dots = [replace(d, x=d.x - ox, y=d.y - oy) for d in lay.dots]

    alpha, gmul = render.rasterize(ink_dots, canvas_wh, project.output.ssaa)
    alpha = augment.run_ink(alpha, project.ink_aug, r.ink_aug)  # no geometry in scope

    img, M_total, bg_info = background.compose(
        alpha, gmul, project.background, r.background, r.placement, ink_origin=ink_origin,
    )

    # --- annotation -------------------------------------------------------------------
    lay = transform.apply_h(lay, M_total, dots=False)  # folds in T_ink (§4.0)
    annotate.resolve_visibility(lay, img.shape[1::-1], project.annotation)

    img = augment.run_image(img, project.image_aug, r.image_aug)  # no geometry in scope

    history: list[dict[str, Any]] = [
        {"op": "homography", "matrix": np.asarray(H, dtype=float).tolist()}
    ]
    if (deform_rec := _deform_history(field)) is not None:
        history.append(deform_rec)
    history.append({"op": "place", "matrix": np.asarray(M_total, dtype=float).tolist()})

    ext = project.output.image_format
    params: dict[str, Any] = {
        "seed": project.output.base_seed,
        "sample_index": index,
        "project_hash": project_hash(project),
        "stream_ids": dict(rng.STREAM_IDS),
        "missing_dots": int(defect_stats.get("missing_dots", 0)),
        "abnormal_dots": int(defect_stats.get("abnormal_dots", 0)),
        "ink_gray": float(bg_info.get("ink_gray", 0.0)),
        "contrast_retries": int(bg_info.get("contrast_retries", 0)),
        "h_resamples": int(h_resamples),
        "image_file": f"{index:06d}.{ext}",
        "annotation_policy": project.annotation.model_dump(),
        "background": {
            k: bg_info.get(k)
            for k in ("material", "polarity", "file", "clamped", "ink_opacity")
            if k in bg_info
        },
    }

    ann = annotate.build(index, img, text, lay, history, params)

    centres = None
    if collect_dot_centres and lay.dots:
        # lay.dots are still in code space (apply_h above ran with dots=False); M_total is
        # exactly the code -> image map, so this is the same chain the geometry took.
        centres = geometry.apply_h_points(
            M_total, np.array([[d.x, d.y] for d in lay.dots], dtype=np.float64)
        )

    return Sample(
        index=index,
        seed=project.output.base_seed,
        image=img,
        annotation=ann,
        dot_centres=centres,
    )


def _jpeg_save_quality(project: Project) -> int:
    """M3 -- JPEG is applied once.

    When the augmentation chain already compresses and the output format is jpg, the saver
    writes at quality 100 so the sample is not double-compressed.
    """
    if project.output.image_format == "jpg" and project.image_aug.each_prob.jpeg > 0:
        return 100
    return int(project.output.jpeg_quality)


def write_sample(sample: Sample, out_dir: Path, project: Project) -> Sample:
    """Write image (+ internal JSON) and record ``image_path`` on the sample."""
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    ext = project.output.image_format
    img_path = out_dir / "images" / f"{sample.index:06d}.{ext}"

    if ext == "jpg":
        cv2.imwrite(str(img_path), sample.image,
                    [int(cv2.IMWRITE_JPEG_QUALITY), _jpeg_save_quality(project)])
    else:
        cv2.imwrite(str(img_path), sample.image)

    sample.image_path = img_path
    if project.output.save_internal_json:
        json_path = img_path.with_suffix(".json")
        json_path.write_text(
            json.dumps(sample.annotation, indent=2) + "\n", encoding="utf-8"
        )
    return sample


def _worker(args: tuple[str, str, int]) -> tuple[int, dict]:
    """Process-pool entry point.

    Takes serialised project/library JSON rather than live models so the payload pickles
    cleanly on Windows spawn semantics. Each worker rebuilds its streams from
    ``(base_seed, index)``, so worker count never changes the output.
    """
    project_json, lib_json, index = args
    project = Project.model_validate_json(project_json)
    lib = CharacterLibrary.model_validate_json(lib_json)
    sample = generate_sample(project, lib, index)
    ok, buf = cv2.imencode(".png", sample.image)
    if not ok:
        raise RuntimeError(f"worker: failed to encode sample {index}")
    return index, {"annotation": sample.annotation, "png": buf.tobytes()}


def generate_dataset(
    project: Project,
    lib: CharacterLibrary,
    progress_cb: Callable[[int, int], None] | None = None,
    workers: int = 1,
    cancel_cb: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Generate ``project.output.count`` samples, writing images and feeding exporters.

    Exporters are fed incrementally, in ascending sample index, so a dataset of 100k
    images never has to be held in memory. The train/val assignment is computed once, in
    the parent, from ``SeedSequence([split_seed])`` -- so it too is worker-count
    independent.
    """
    out_dir = Path(project.output.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    count = int(project.output.count)

    classes = classes_map(lib)
    exporters = [get_exporter(name) for name in project.output.exporters]
    for exp in exporters:
        exp.begin(out_dir, classes, project.annotation, output_spec=project.output)

    written = 0

    def _consume(sample: Sample) -> None:
        nonlocal written
        write_sample(sample, out_dir, project)
        for exp in exporters:
            exp.add(sample)
        written += 1
        if progress_cb is not None:
            progress_cb(written, count)

    if workers <= 1:
        for index in range(count):
            if cancel_cb is not None and cancel_cb():
                break
            _consume(generate_sample(project, lib, index))
    else:
        from concurrent.futures import ProcessPoolExecutor

        project_json = project.model_dump_json()
        lib_json = lib.model_dump_json()
        payload: Iterable[tuple[str, str, int]] = (
            (project_json, lib_json, i) for i in range(count)
        )
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # chunksize keeps ordering stable per chunk while amortising IPC; results are
            # consumed in index order regardless, so the dataset is identical either way.
            for index, blob in pool.map(_worker, payload, chunksize=8):
                if cancel_cb is not None and cancel_cb():
                    break
                image = cv2.imdecode(
                    np.frombuffer(blob["png"], dtype=np.uint8), cv2.IMREAD_COLOR
                )
                _consume(
                    Sample(
                        index=index,
                        seed=project.output.base_seed,
                        image=image,
                        annotation=blob["annotation"],
                    )
                )

    for exp in exporters:
        exp.finish()

    return {"count": written, "out_dir": str(out_dir),
            "exporters": list(project.output.exporters)}
