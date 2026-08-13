# dotcode

A synthetic dataset generator for **dot-matrix printed codes** — the inkjet/pin-printed
expiry dates, batch codes and lot numbers found on cartons, metal cans, and plastic
bottles. It renders codes from a library of character dot matrices, degrades them with
realistic print defects (missing dots, oversized/undersized dots, nozzle banding), warps
and composites them onto a substrate, and emits images together with correct
annotations in five common dataset formats — ready to train a detector or OCR model.

| Carton (two-line date/lot) | Brushed metal (perspective) | Curved plastic bottle |
|---|---|---|
| ![carton sample](docs/images/sample-carton.png) | ![metal sample](docs/images/sample-metal.png) | ![curved bottle sample](docs/images/sample-curved.png) |

Two entry points ship with the package: `dotcode`, a CLI for generation and export, and
`dotcode-gui`, a PySide6 desktop app for authoring the character library and tuning a
project interactively.

## Install

```bash
pip install -e .
```

For running the test suite:

```bash
pip install -e ".[dev]"
```

Requires Python ≥3.11. Runtime dependencies: `numpy`, `opencv-python`, `pillow`,
`pydantic>=2`, `PySide6`.

## The central design decision: frozen annotation geometry

**Every character, line and code's annotation box is computed once, before any print
defect or camera effect is applied — and it is never recomputed from what ink survives.**

A character that loses half its dots to a simulated missing-dot defect still carries the
box that reflects its full, intended shape. Shrinking the box to fit the surviving ink is
the intuitive thing to do, and it is wrong: it teaches a detector that a degraded
character is a *smaller* character, when what actually happened is that a character got
harder to read at the same size. So the pipeline builds nominal geometry exactly once
(`core/polygons.py`, called from inside `core/layout.py`), and every later stage —
defects, non-rigid deformation, perspective, camera noise — is forbidden from touching it.

The one thing later stages *do* affect is **visibility**: how much of that frozen box
survives image-edge clipping. Clipping is real polygon intersection
(`core/geometry.py::clip_polygon_to_image`), never coordinate-clamping a rotated quad's
corners — clamping a rotated rectangle's corners independently does not produce the
rectangle's intersection with the frame, it produces a shape that can enclose background
or exclude ink. Each annotation record therefore carries both geometries side by side:

- `polygon` — the full intended quad, unclipped, may extend outside the frame.
- `visible_polygon` — the actual image-frame intersection (variable point count), or
  `null` if nothing survives.
- `visibility_ratio` — `area(visible_polygon) / area(polygon)`.

Exporters decide what to do with a partially-visible object from `visibility_ratio` and
`visible_polygon` — never by re-measuring ink. See [Export formats](#export-formats)
below for what each format does with a partial object.

## Character classes are append-only

`class_id` in the character library is assigned once, on `lib add`, and never reused or
renumbered. Removing a character (`lib remove`) retires its `class_id` permanently — it
shows up as `__unused_N__` in `classes.txt` rather than letting every later id shift down
to fill the gap. Renaming (`lib rename`) keeps the `class_id`, because a rename relabels
the same glyph class rather than creating a new one.

This is what lets you edit the library — add a new symbol, drop one you don't need — after
you've already exported a dataset, without invalidating the labels you already have. If
class ids were resorted or reused, adding one character anywhere but the end would
silently renumber everything downstream of it.

## Quickstart

Write a starter project, then generate a small dataset from it:

```bash
dotcode init --out project.dcgen.json
dotcode gen --project project.dcgen.json --count 20 --out output/quickstart
```

`gen` writes `output/quickstart/images/000000.jpg … 000019.jpg`, plus one `.json`
annotation record written alongside it (`images/000000.json`, …, from
`save_internal_json`, on by default) and one
`export_report_<name>.json` per configured exporter. The starter project has no exporters
configured — see [Export formats](#export-formats) to add one, or re-export an existing
run:

```bash
dotcode export --project project.dcgen.json --from output/quickstart --format coco
```

Or skip authoring a project entirely and start from a shipped preset — see
[Presets](#presets):

```bash
dotcode gen --project data/presets/expiry_date_carton.dcgen.json --count 50 --out output/expiry
```

Render one sample (or a single character) without writing a whole dataset:

```bash
dotcode preview --project project.dcgen.json --index 0 --show-boxes --show-visible --save preview.png
```

`--show-boxes` overlays the frozen `polygon` (solid); `--show-visible` also overlays
`visible_polygon` (dashed) and prints each object's `visibility_ratio` — the fastest way
to see the frozen-geometry behavior described above on an actual sample.

## The GUI

```bash
dotcode-gui
```

One window, four tabs, sharing a single project + library in memory (`AppContext`);
edits debounce into a live preview.

### Character / Dot Matrix

![Character / Dot Matrix tab](docs/images/tab1-editor.png)

Edit the dot matrix for any character in the library (any rows × cols, no fixed grid
size), plus per-character style overrides layered over the project-wide render style
(dot diameter, pitch, jitter, …). The bottom strip renders eight re-rollable samples of
the selected character so you can see the effect of a style change across draws, not just
one lucky render.

### Code Layout & Defects

![Code Layout & Defects tab](docs/images/tab2-layout.png)

Compose each line either as a fixed pattern string or as per-slot random charsets, tune
character/line spacing and jitter, and configure print defects — missing dots, abnormal
(enlarged/shrunk) dots, and nozzle bands (a print-head artifact, not a matrix row). A live
overlay preview shows the frozen semantic quads next to the degraded ink, so a defect
setting is visibly changing the ink without moving the annotation box.

### Augmentation

![Augmentation tab](docs/images/tab3-augment.png)

Geometric transforms (rotation, shear, perspective, flips), non-rigid deformation (arc,
wave, elastic), ink-domain effects (dilate/erode/bleed/fragment, pre-composite) and
camera-domain effects (blur, noise, exposure, JPEG, pre/post-composite as appropriate),
shown over a 3×3 grid of samples so you can judge the *distribution* an effect produces,
not a single draw.

### Batch & Export

![Batch & Export tab](docs/images/tab4-batch.png)

Output directory, image format, exporter selection, train/val split ratio, and a
worker-count spin box (machine-local only — see [Determinism](#determinism--reproducibility)).
Runs with live progress, a thumbnail of the most recently written image, cancel support,
and a post-run report table drawn straight from each exporter's `export_report_<name>.json`
(objects emitted vs. dropped for visibility).

## CLI reference

All from `dotcode/cli.py::build_parser`.

```
dotcode gen      --project P [--count N] [--seed S] [--out DIR] [--workers K] [--library L]
dotcode preview  --project P [--index I] [--char C] [--show-boxes] [--show-visible]
                 [--save OUT] [--library L]
dotcode export   --project P --from DIR --format {yolo,yolo_obb,coco,voc,ocr} [--out DIR]
                 [--library L]
dotcode lib      [--library L] list
dotcode lib      [--library L] show   --char C
dotcode lib      [--library L] add    --char C --rows R --cols COLS --grid "row,row,..."
dotcode lib      [--library L] remove --char C
dotcode lib      [--library L] rename --from C --to C2
dotcode init     [--out project.dcgen.json]
```

Notes:

- `--library` on `lib` sits on the `lib` subparser itself, so it must come **before** the
  sub-subcommand: `dotcode lib --library mylib.json remove --char X`, not
  `dotcode lib remove --library mylib.json --char X`.
- `gen`/`preview`/`export` accept `--library` too, overriding whatever `library_path` the
  project records — pointing at a file relative to where you're standing, never
  reinterpreted against the project's own directory.
- `--project` is optional on `preview` (falls back to an in-memory default project) but
  required on `gen`/`export`.
- `preview --char C` renders one character with the project's render style only — no
  layout, defects, transform or background — for quickly checking a library edit.
- `lib add --rows/--cols` are matrix **height**/**width**; `--grid` is comma-separated
  rows of `0`/`1`, e.g. `--grid 10001,11111,10001`.
- `export` re-exports an already-generated directory (reading back its per-sample `.json`
  records) without regenerating images — useful for adding a format after the fact.

## Presets

Three complete, runnable projects ship under `data/presets/`:

| Preset | Substrate | What it demonstrates |
|---|---|---|
| `expiry_date_carton.dcgen.json` | carton | two-line date + lot code, mild defects/perspective |
| `batch_code_metal.dcgen.json` | brushed metal | single line, heavier defects, strong perspective |
| `serial_curved_bottle.dcgen.json` | plastic | single line with arc/wave deformation around a curved surface |

Run one directly — no `dotcode init` needed:

```bash
dotcode gen --project data/presets/batch_code_metal.dcgen.json --count 30 --out output/metal
```

## Export formats

Pass one or more via `output.exporters` in the project file, or `--format` to
`dotcode export`. Every exporter writes its own `export_report_<name>.json` in the output
directory — `{"exporter": ..., "counts": {"emitted", "dropped_visibility", "policy_rejected"}}`
— so a run that silently lost labels to a threshold is discoverable without re-running
anything. Each format has its own partial-visibility policy, driven by the
`annotation.*` thresholds in the project file:

- **`yolo`** — axis-aligned `class cx cy w h`, normalized, one `.txt` per image under
  `labels/`. Built from `bbox` (already the visible, clipped region), so a partially
  visible character is exported with the smaller box that actually reflects the visible
  area — objects below `annotation.min_visibility_char` are dropped
  (`dropped_visibility`). Writes `classes.txt` and a YOLO `data.yaml`; if `output.val_ratio`
  is set, labels/images split into `train/`/`val/` subfolders.
- **`yolo_obb`** — oriented `class x1 y1 x2 y2 x3 y3 x4 y4`, normalized, under
  `labels_obb/`. A fully-visible object emits the exact frozen `polygon`. A partially
  visible one is governed by `annotation.obb_partial_policy`: `"min_area_rect"` (default)
  fits a genuine minimum-area oriented rectangle to the *visible* region and canonicalizes
  its corner order against the original quad; `"reject"` drops it instead
  (`policy_rejected`). No corner is ever independently clamped. A final post-check also
  drops (and counts under `policy_rejected`) any emitted quad with a corner more than 1px
  outside the frame.
- **`coco`** — one `instances.json` with COCO `images`/`annotations`/`categories`.
  `segmentation` is the exact `visible_polygon` ring (variable vertex count, not fixed at
  4), and `area` is computed from that same polygon — never re-derived from `bbox` — so a
  clipped sliver's reported area matches the shape actually emitted. Objects below
  `min_visibility_char` are dropped.
- **`voc`** — one Pascal-VOC XML per image, integer `bndbox` from the clipped `bbox`.
  `<truncated>1</truncated>` marks any object with `visibility_ratio < 1`, so a
  visible-but-partial object is still emitted, just flagged. Objects below
  `min_visibility_char` are dropped.
- **`ocr`** — rectified line-image crops (`crops/*.jpg`) plus `labels.jsonl` (one
  `{"file", "text"}` per line). A recognition label is a string, so OCR opts out of
  partial visibility entirely rather than emitting a truncated label: a line is cropped
  only if the line's own `visibility_ratio >= annotation.ocr_min_line_visibility`
  (default `0.98`) **and** every character in it has
  `visibility_ratio >= annotation.ocr_min_char_visibility` (default `0.90`); a missing
  character (already dropped upstream) fails the line too. The crop is rectified from the
  full, unclipped line polygon via a perspective warp, so it is geometrically the whole
  intended strip — the two thresholds are what keep that from including much out-of-frame
  area.

A project cannot combine flips (`geometric.flip_h_prob`/`flip_v_prob` > 0) with the
`ocr` exporter — a flipped glyph's rendered shape no longer matches its `code_text`
label, and this is rejected at load/validation time, not silently produced.

## Determinism / reproducibility

Every value drawn during generation comes from one of ten named RNG streams (`text`,
`style`, `layout`, `defects`, `geometry`, `deform`, `background`, `placement`,
`ink_aug`, `image_aug` — `core/rng.py::STREAM_IDS`), each seeded from
`(output.base_seed, sample_index, stream_id)`. No stream is threaded through another, so
adding a draw to one subsystem never perturbs any other subsystem's numbers, and no
worker carries state between samples — `dotcode gen --workers 8` produces byte-identical
output to `--workers 1`, in any completion order.

The train/val split is computed once, from `(output.count, output.val_ratio,
output.split_seed)` alone (`np.random.default_rng(SeedSequence([split_seed])).permutation(count)`)
— never from how many samples have actually been written or in what order, so it too is
worker-count independent.

`--workers` (CLI) and the workers spin box (GUI) are a machine-local runtime setting, not
part of the project schema — deliberately excluded from `project_hash`
(`pipeline.py::project_hash`, a stable content hash over everything else in the project),
so how many processes rendered a dataset can never affect whether two runs are considered
the same recipe.

## Project files

`*.dcgen.json`, currently `version: 3`. Loading migrates older versions forward
(`core/migrate.py`); a v1/v2 file loads cleanly, but a v2 file's exported *labels* are not
recoverable to v3 semantics (no `visible_polygon` existed yet) — only the project schema
is upgraded, not any dataset already produced under it.

`library_path` is a bare string resolved in order, first match wins: absolute path used
as-is; relative to the project file's own directory; relative to the current working
directory. This lets a project and its character library be moved around together as long
as their relative position is preserved.

## Development

Run the test suite:

```bash
pytest
```

GUI tests construct real `QWidget`s and need a display; on a headless machine (CI, a
container, a server over SSH) set:

```bash
QT_QPA_PLATFORM=offscreen pytest
```

Regenerate the four GUI screenshots embedded above:

```bash
python scripts/capture_screenshots.py
```

## Repo layout

```
dotcode/
  cli.py                        CLI entry point (dotcode gen/preview/export/lib/init)
  core/
    models.py                   Pydantic schema — single source of truth for the project file
    migrate.py                  Project-file version migrations
    library.py                  Character library I/O, append-only class_id assignment
    rng.py                      Deterministic, isolated per-subsystem RNG streams
    dots.py                     Logical matrix -> dot instances
    layout.py                   Text -> laid-out dots + frozen nominal geometry
    polygons.py                 Nominal annotation geometry (built once, before defects)
    defects.py                  Print-defect simulation on the dot list
    render.py                   Dot list -> anti-aliased ink alpha map
    geometry.py                 Quads, projective maps, polygon clipping
    transform.py                Geometric transform + non-rigid deformation
    background.py               Background synthesis + ink compositing
    augment.py                  Ink-domain and image-domain augmentation
    annotate.py                 Visibility resolution + internal annotation record
    pipeline.py                 Sample/dataset orchestration, project_hash
    export/                     The five dataset exporters + shared Exporter base
  gui/
    app.py                      Main window, QTabWidget over a shared AppContext
    tab_editor.py               Tab 1 — Character / Dot Matrix
    tab_layout.py               Tab 2 — Code Layout & Defects
    tab_augment.py              Tab 3 — Augmentation
    tab_batch.py                Tab 4 — Batch & Export
    preview_worker.py           Shared, coalescing preview render thread
    widgets/                    Reusable matrix grid / pydantic-driven form widgets
data/
  characters/default.json       Shipped character library
  presets/                      Three complete, runnable example projects
tests/                          pytest suite (unit + cross-module invariant tests)
scripts/capture_screenshots.py  Regenerates the four GUI screenshots above
```
