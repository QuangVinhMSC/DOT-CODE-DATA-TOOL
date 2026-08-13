"""Command-line interface (plan.md §8).

```
dotcode gen      --project p.dcgen.json [--count N] [--seed S] [--out DIR] [--workers K]
dotcode preview  --project p.dcgen.json [--index I] [--char C] [--show-boxes]
                 [--show-visible] [--save out.png]
dotcode export   --project p.dcgen.json --from DIR --format yolo|yolo_obb|coco|voc|ocr
dotcode lib      list | show --char A | add --char A --rows 7 --cols 5 --grid 10001,...
                 | remove --char A | rename --from A --to B
```

``remove`` retires the character's ``class_id`` permanently rather than reusing it, and
``rename`` keeps it -- both for the same reason ``add`` only ever appends: a class id that
moves silently invalidates every label exported before it moved.

**This module must produce a dataset with no GUI import.** ``tests/test_headless.py``
imports it with ``PySide6`` blocked from ``sys.modules``; nothing here may reach into
``dotcode.gui``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .core import library as lib_mod
from .core import pipeline
from .core.export import get_exporter
from .core.migrate import load_project, save_project
from .core.models import Project, RenderStyle, default_project
from .core.types import Sample

DEFAULT_LIB = "data/characters/default.json"

# Overlay colours (BGR): semantic quad solid, visible polygon dashed, code/line distinct.
_C_CHAR = (0, 200, 255)
_C_VISIBLE = (80, 255, 80)
_C_LINE = (255, 160, 0)
_C_CODE = (255, 80, 200)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _load(args) -> tuple[Project, object]:
    project = load_project(args.project) if args.project else default_project()
    explicit = getattr(args, "library", None)
    if explicit:
        # An explicit --library is the user pointing at a file from where they are
        # standing; it is never reinterpreted against the project's directory.
        lib_path: str | Path = Path(explicit)
    else:
        lib_path = lib_mod.resolve_library_path(
            project.library_path or DEFAULT_LIB, getattr(args, "project", None)
        )
    return project, lib_mod.load_library(lib_path)


def _draw_poly(img, pts, colour, thickness=1, dashed=False) -> None:
    p = np.asarray(pts, dtype=np.int32).reshape(-1, 2)
    if not dashed:
        cv2.polylines(img, [p], True, colour, thickness, cv2.LINE_AA)
        return
    for i in range(len(p)):
        a, b = p[i], p[(i + 1) % len(p)]
        n = max(2, int(np.hypot(*(b - a)) / 6))
        for k in range(0, n, 2):
            s = a + (b - a) * (k / n)
            e = a + (b - a) * (min(k + 1, n) / n)
            cv2.line(img, tuple(s.astype(int)), tuple(e.astype(int)), colour,
                     thickness, cv2.LINE_AA)


def _overlay(img, ann: dict, show_boxes: bool, show_visible: bool) -> np.ndarray:
    """Draw `polygon` solid and `visible_polygon` dashed.

    Having both on one image is the fastest way to see that a degraded character still
    carries its full intended box -- the ink shrinks, the semantic quad does not.
    """
    out = img.copy()
    groups = [
        (ann.get("character_annotations", []), _C_CHAR),
        (ann.get("line_annotations", []), _C_LINE),
        ([ann["code_annotation"]] if ann.get("code_annotation") else [], _C_CODE),
    ]
    for records, colour in groups:
        for rec in records:
            if show_boxes and rec.get("polygon"):
                _draw_poly(out, rec["polygon"], colour, 1)
            if show_visible and rec.get("visible_polygon"):
                _draw_poly(out, rec["visible_polygon"], _C_VISIBLE, 1, dashed=True)
    return out


def _print_ratios(ann: dict) -> None:
    for rec in ann.get("character_annotations", []):
        print(f"  char {rec['id']:>3} {rec['char']!r:>4}  "
              f"ratio={rec['visibility_ratio']:.3f}  "
              f"dots={rec['visible_dots']}/{rec['total_dots']}")
    for rec in ann.get("line_annotations", []):
        print(f"  line {rec['line_id']}  ratio={rec['visibility_ratio']:.3f}  "
              f"exported={rec['exported']}  {rec['text']!r}")
    code = ann.get("code_annotation")
    if code:
        print(f"  code     ratio={code['visibility_ratio']:.3f}  "
              f"exported={code['exported']}")
    dropped = ann.get("dropped_annotations", [])
    if dropped:
        print(f"  dropped: {len(dropped)} object(s) below threshold")


# --------------------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------------------


def cmd_gen(args) -> int:
    project, lib = _load(args)
    updates = {}
    if args.count is not None:
        updates["count"] = args.count
    if args.seed is not None:
        updates["base_seed"] = args.seed
    if args.out is not None:
        updates["out_dir"] = args.out
    if updates:
        project = project.model_copy(
            update={"output": project.output.model_copy(update=updates)}
        )

    total = project.output.count
    width = len(str(total))

    def progress(done: int, n: int) -> None:
        print(f"\r  {done:>{width}}/{n} samples", end="", flush=True)

    result = pipeline.generate_dataset(
        project, lib, progress_cb=progress, workers=max(1, args.workers)
    )
    print()
    print(f"wrote {result['count']} samples to {result['out_dir']}")
    if result["exporters"]:
        print(f"exporters: {', '.join(result['exporters'])}")
    return 0


def cmd_preview(args) -> int:
    project, lib = _load(args)

    if args.char:
        # X3: render a single character with the project's render style and no layout,
        # defects, transform or background. The Phase 1 bootstrap check, still useful for
        # library authoring.
        img = _render_single_char(args.char, lib, project.style, project.output.preview_ssaa)
        _emit(img, args.save)
        return 0

    sample = pipeline.generate_sample(project, lib, args.index)
    img = sample.image
    if args.show_boxes or args.show_visible:
        img = _overlay(img, sample.annotation, args.show_boxes, args.show_visible)
    if args.show_visible:
        _print_ratios(sample.annotation)
    _emit(img, args.save)
    return 0


def _render_single_char(char: str, lib, style: RenderStyle, ssaa: int) -> np.ndarray:
    from .core.dots import dots_bbox, instantiate_char
    from .core.render import rasterize
    from .core.rng import stream_rng

    if char not in lib.templates:
        raise SystemExit(f"character {char!r} is not in the library")
    tpl = lib.templates[char]
    dots, _ = instantiate_char(tpl, style, stream_rng(0, 0, "style"), 0.0, 0.0)
    if not dots:
        raise SystemExit(f"character {char!r} has no ON cells")
    pad = style.dot_diameter
    x0, y0, x1, y1 = dots_bbox(dots)
    from dataclasses import replace

    shifted = [replace(d, x=d.x - x0 + pad, y=d.y - y0 + pad) for d in dots]
    w = int(np.ceil(x1 - x0 + 2 * pad))
    h = int(np.ceil(y1 - y0 + 2 * pad))
    alpha, _ = rasterize(shifted, (w, h), max(1, ssaa))
    return (255 * (1.0 - alpha)).astype(np.uint8)


def _emit(img: np.ndarray, save: str | None) -> None:
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(save, img)
        print(f"wrote {save}  ({img.shape[1]}x{img.shape[0]})")
    else:
        print(f"rendered {img.shape[1]}x{img.shape[0]} (pass --save to write it out)")


def cmd_export(args) -> int:
    """Re-export a finished directory without regenerating (X6)."""
    project, lib = _load(args)
    src = Path(getattr(args, "from"))
    json_paths = sorted(src.rglob("*.json"))
    json_paths = [p for p in json_paths if p.name != "export_report.json"]
    if not json_paths:
        raise SystemExit(f"no sample JSON files found under {src}")

    out_dir = Path(args.out) if args.out else src
    exporter = get_exporter(args.format)
    exporter.begin(out_dir, lib_mod.classes_map(lib), project.annotation,
                   output_spec=project.output)
    n = 0
    for jp in json_paths:
        exporter.add(Sample.load(jp))
        n += 1
    exporter.finish()
    print(f"re-exported {n} samples to {out_dir} as {args.format}")
    return 0


def cmd_lib(args) -> int:
    path = args.library or DEFAULT_LIB
    lib = lib_mod.load_library(path)

    if args.lib_cmd == "list":
        print(f"{lib.name}: {len(lib.templates)} characters, "
              f"next_class_id={lib.next_class_id}")
        for tpl in sorted(lib.templates.values(), key=lambda t: t.class_id):
            print(f"  {tpl.class_id:>3}  {tpl.char!r:>4}  "
                  f"rows={tpl.rows} cols={tpl.cols}  tags={','.join(tpl.tags)}")
        return 0

    if args.lib_cmd == "add":
        grid = [g.strip() for g in args.grid.split(",") if g.strip()]
        tpl = lib_mod.add_char(lib, args.char, rows=args.rows, cols=args.cols, grid=grid)
        lib_mod.save_library(lib, path)
        print(f"added {tpl.char!r} as class_id {tpl.class_id} "
              f"(rows={tpl.rows} cols={tpl.cols}) -> {path}")
        return 0

    if args.lib_cmd == "remove":
        tpl = lib_mod.remove_char(lib, args.char)
        lib_mod.save_library(lib, path)
        print(f"removed {tpl.char!r}, retired class_id {tpl.class_id} -> {path}")
        print(f"  warning: class_id {tpl.class_id} is permanently retired and will "
              f"appear as __unused_{tpl.class_id}__ in classes.txt")
        return 0

    if args.lib_cmd == "rename":
        tpl = lib_mod.rename_char(lib, args.from_char, args.to)
        lib_mod.save_library(lib, path)
        print(f"renamed {args.from_char!r} -> {tpl.char!r}  "
              f"(class_id {tpl.class_id} preserved) -> {path}")
        return 0

    if args.lib_cmd == "show":
        tpl = lib.templates.get(args.char)
        if tpl is None:
            raise SystemExit(f"character {args.char!r} is not in the library")
        print(f"{tpl.char!r}  class_id={tpl.class_id}  rows={tpl.rows} cols={tpl.cols}")
        for row in tpl.grid:
            print("  " + row.replace("1", "#").replace("0", "."))
        return 0

    raise SystemExit("unknown lib subcommand")


def cmd_init(args) -> int:
    """Write a starter project file so `gen` has something to run."""
    project = default_project()
    save_project(project, args.out)
    print(f"wrote starter project to {args.out}")
    return 0


# --------------------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="dotcode", description="Synthetic dot-matrix code dataset generator"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p, project_required=True):
        p.add_argument("--project", required=project_required,
                       help="path to a *.dcgen.json project file")
        p.add_argument("--library", default=None,
                       help=f"character library JSON (default: {DEFAULT_LIB})")

    g = sub.add_parser("gen", help="generate a dataset")
    add_common(g)
    g.add_argument("--count", type=int, default=None)
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--out", default=None)
    g.add_argument("--workers", type=int, default=1)
    g.set_defaults(func=cmd_gen)

    p = sub.add_parser("preview", help="render one sample or one character")
    add_common(p, project_required=False)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--char", default=None,
                   help="render a single character with no layout/defects/transform/bg")
    p.add_argument("--show-boxes", action="store_true",
                   help="overlay the semantic quads (solid; may run off-frame)")
    p.add_argument("--show-visible", action="store_true",
                   help="also overlay visible polygons (dashed) and print ratios")
    p.add_argument("--save", default=None)
    p.set_defaults(func=cmd_preview)

    e = sub.add_parser("export", help="re-export a finished directory")
    add_common(e)
    e.add_argument("--from", required=True, dest="from",
                   help="directory of previously generated samples")
    e.add_argument("--format", required=True,
                   choices=["yolo", "yolo_obb", "coco", "voc", "ocr"])
    e.add_argument("--out", default=None)
    e.set_defaults(func=cmd_export)

    lb = sub.add_parser("lib", help="inspect or edit a character library")
    lb.add_argument("--library", default=None)
    lsub = lb.add_subparsers(dest="lib_cmd", required=True)
    lsub.add_parser("list")
    show = lsub.add_parser("show")
    show.add_argument("--char", required=True)
    add = lsub.add_parser("add")
    add.add_argument("--char", required=True)
    add.add_argument("--rows", type=int, required=True, help="matrix HEIGHT")
    add.add_argument("--cols", type=int, required=True, help="matrix WIDTH")
    add.add_argument("--grid", required=True,
                     help="comma-separated rows of 0/1, e.g. 10001,11111,10001")
    remove = lsub.add_parser("remove")
    remove.add_argument("--char", required=True)
    rename = lsub.add_parser("rename")
    rename.add_argument("--from", required=True, dest="from_char")
    rename.add_argument("--to", required=True)
    lb.set_defaults(func=cmd_lib)

    i = sub.add_parser("init", help="write a starter project file")
    i.add_argument("--out", default="project.dcgen.json")
    i.set_defaults(func=cmd_init)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except SystemExit:
        raise
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
