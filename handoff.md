# Handoff

Section numbers below are `plan.md` sections (§), not build-order phase numbers — the two
numbering schemes disagree (the GUI is build-order "phase 7" but `plan.md §9`).

## Where things stand

| Area | State |
|---|---|
| Core engine, §2–§8 (models → pipeline → exporters → CLI) | complete, 95% core coverage |
| §9 GUI — shared layer (`context`, `preview_worker`, `widgets/`) | complete |
| **§9 GUI — the four tabs + `app.py`** | **complete and verified** (this stage) |
| **§10 GUI smoke tests** | **complete** (this stage) |
| Build-order **Phase 7 (GUI)** | **done — all three exit criteria met** |
| Build-order Phase 8 (polish: presets, README, worker tuning) | not started |

Tests: **350 passing** (`$env:QT_QPA_PLATFORM='offscreen'; python -m pytest -q`), incl.
`test_headless.py` — no `dotcode/core/**` module reaches for Qt.
`ruff check dotcode/gui` is clean.

## Completed this stage

### The blocker from last stage is resolved — option (a) was chosen

Dropped **character** records now carry geometry. `annotate._record_dropped` gained an
optional `geometry` kwarg (it stays the single funnel); `_emit_char`'s below-threshold
branch passes `polygon` (unclipped `transformed_quad`), `visible_polygon` and `bbox`.
Deliberate asymmetry, now locked in by tests: dropped **line/code** records get *no*
geometry, because those objects stay in `line_annotations`/`code_annotation` with
`exported=false`. `ratio <= 0.0` objects are still absent entirely; `record_dropped=False`
still suppresses everything. No exporter reads `dropped_annotations` (grep-verified).
`plan.md` §5 example + note updated; `PreviewView._draw_dropped` now prefers the record's
own polygon and falls back to the HUD chip only when there is none.

### Four tabs + main window

| File | Contains |
|---|---|
| `dotcode/gui/tab_editor.py` | `EditorTab` — char picker, `MatrixGrid`, per-char style override, 1×8 re-rollable preview strip |
| `dotcode/gui/tab_layout.py` | `LayoutTab` — line list, pattern↔slots detach (C6), spacing, defects, overlay preview |
| `dotcode/gui/tab_augment.py` | `AugmentTab` — 4 collapsible aug groups, background, annotation thresholds, 3×3 grid + enlarge pane |
| `dotcode/gui/tab_batch.py` | `BatchTab` — output/exporters/split, threaded `generate_dataset` with progress/cancel/log/thumbnail, report table, estimate |
| `dotcode/gui/app.py` | `MainWindow` + `main()` — menus, seed box, project/library I/O, shutdown |
| `tests/test_gui_smoke.py` | 7 smoke tests (§10: "GUI is smoke-tested only") |

Two shared-layer additions made during integration:
- `PreviewGrid.set_quality_text()` — a tiling had no HUD of its own, so the SSAA
  disclosure could only be painted *outside* the grid and was lost when a cell was
  enlarged. `AugmentTab` now stamps every cell **and** keeps the full explanatory label.
- `tests/test_visibility.py` — dropped an unused `annotate` import (ruff F401).

### Contracts every tab honours (keep these — `app.py` depends on them)

`__init__(self, ctx: AppContext, parent=None)` + `refresh_from_project()`; mutations write
into `ctx.project`/`ctx.lib` in place then call `ctx.touch_project()`/`touch_library()`.
`BatchTab` adds `shutdown()` (idempotent). `LayoutTab` adds
`reapply_pattern(*, confirm: bool = True)` — `confirm=False` is the seam that lets
automation avoid a modal.

Preview coalescing keys, one per pane: `tab1.strip`, `tab2.preview`, `tab3.grid`,
`tab4.estimate`. `ready`/`cellReady` are global signals, so **every tab filters on its own
key and drops stale tokens**.

## Decisions worth not re-litigating

1. **`app.py` must NOT wire `projectChanged → refresh_from_project()`.** That signal is
   usually the tab's own edit arriving 150 ms later, and `set_value` on a spin box under a
   user mid-keystroke reformats the text. `refresh_tabs()` is called only on
   New / Open / Import. There is a smoke-test-adjacent check for this in
   `scratchpad/verify_app.py`.
2. **Tabs defer while hidden** and cancel their key on hide — the shared worker runs one
   job at a time, so a nine-cell grid left running in a background tab would sit in front
   of the active tab's preview.
3. **Tab 1 keeps a tab-local 150 ms timer.** Grid edits are *unsaved library* edits, not
   project mutations, so they cannot ride `AppContext`'s debounce. The timer only schedules
   a worker request; the strip renders an unsaved template through a
   `ctx.lib.model_copy(deep=True)`, never mutating `ctx.lib`.
4. **Style overrides are a pure diff** against `project.style`, recomputed per edit, so a
   `PartialRenderStyle` can never grow into a copy of the merged style. Consequence: a
   field set back to the global value drops out of the override.
5. **Tab 4's estimate requests `ssaa=project.output.ssaa`.** The worker otherwise
   substitutes `preview_ssaa`, which would skew the projection by roughly the square of the
   ratio.
6. Pydantic does **not** re-run `Project`'s cross-field validators on attribute assignment,
   so both Tab 3 and Tab 4 re-validate a whole candidate `Project` before committing, catch
   `ValidationError` in the slot, show it inline and revert the widget.

## One real bug found and fixed during integration

`MainWindow._adopt_project` — `AppContext.set_project`/`set_library` only *record* a path
when one is given (correct for them), so **File > New kept the previously opened path** and
the next Ctrl+S would have silently overwritten the file the user had navigated away from.
Both paths are now set explicitly. Locked in by
`test_gui_smoke.py::test_main_window_new_project_resets_the_tabs`.

## Verification actually run (not asserted)

- Full suite **350 passed**; `tests/test_headless.py` 5 passed with PySide6 blocked.
- `scratchpad/verify_app.py` — **22/22**: four tabs built; `touch_project` triggers no tab
  refresh; dirty/title bookkeeping; seed box writes `output.base_seed` and re-roll is
  visible; save writes project **and** library with `library_path` resolved relative to the
  project file; both round-trip through `migrate.load_project`/`library.load_library` with
  `next_class_id=64` intact; open/New rebuild all four tabs; a missing library degrades to
  an empty one instead of crashing; shutdown idempotent.
- `scratchpad/verify_tabs.py` — **40/40**, incl. `add_char` append-only (`class_id 64`,
  `A` still 36); 9×4 resize preserves the overlap; slot edit flips to `source="slots"` with
  `pattern_hint` set and `pattern=None`; re-apply flips back; **defects up → semantic char
  quads bit-identical while the ink differs at the same sample index** (the Revision-3
  invariant, visibly demonstrated); strip renders `[`, `-` (1×5) and `:` (3×1).
- `scratchpad/verify_tab3_tab4.py` — **28/28**, incl. a **real 3-sample batch run**
  (`ssaa=1`, solid bg, `yolo`+`coco`) reaching 3/3 with images on disk and both
  `export_report_<name>.json` files read back and tabulated; a 40-sample run cancelled at 3
  with the thread joined; `ocr` + a non-zero flip probability surfacing the validator
  message in both directions instead of raising.
- **Real platform launch** (not offscreen): `app.main([])` → `MainWindow` visible, 4 tabs,
  title `untitled - dotcode`, returns 0.

## Blockers

None.

## Known gaps (deliberate, not defects)

- `ruff check dotcode` still reports 2 pre-existing F401s from earlier phases —
  `cli.py:19` (`json`) and `core/types.py:21` (`dataclasses.field`). Untouched because they
  are outside this stage; `tests/` has ~9 more of the same kind.
- Batch runs with `workers=1`: `Project` has no workers field and §9 does not ask for one.
  The estimate label says "single worker" so the projection is not misread. Exposing it is
  build-order Phase 8 ("batch multiprocessing tuning").
- `SlotSpec.weights` is preserved across slot edits but not exposed in Tab 2's slot table —
  §9 asks only for fixed↔random and charset.

## Exact next step

`plan.md` §9 and §10 are done; the next unfinished work is **build-order Phase 8 — Polish**
(`plan.md` line ~1387), which has four independent items:

1. Ship presets in `data/presets/` (e.g. `expiry_date_carton.dcgen.json`). `data/` currently
   holds only `characters/default.json`. Route them through `migrate.save_project` so they
   are born at `version: 3`, and add a test that every shipped preset loads and generates.
2. README with screenshots (the GUI now runs, so screenshots are finally possible).
3. Batch multiprocessing tuning — decide whether `workers` becomes an `OutputSpec` field
   (it would then change `project_hash`, so think before adding it) or stays a
   CLI/GUI-local argument, then expose it in Tab 4.
4. Round out the `dotcode lib` editing commands. `cli.py` already has
   `lib list|show|add`; removal/rename are the obvious gaps, and both interact with the
   append-only `class_id` rule (`classes_list` already emits `__unused_N__` placeholders,
   which is the mechanism a removal must use).

**Next relevant plan.md section: Phase 11 — Build order, "Phase 8 — Polish".**

---

## Earlier findings worth not re-discovering

Four real bugs found during §2–§8, three invisible to any single module's tests:

1. `plan.md §4.0` had `M_total = M · T_ink⁻¹`, contradicting its own definition of `T_ink`;
   it would displace every annotation by twice the ink-canvas origin — corrected in the spec
   with an errata note.
2. `yolo` and `yolo_obb` both wrote `labels/`, silently overwriting each other with 5-field vs
   9-field records.
3. All five exporters wrote one shared `export_report.json`; only the last survived. They now
   write `export_report_<name>.json` each.
4. `project_hash` included `out_dir`, so two runs of the same recipe could never match — the one
   question the hash exists to answer.

Also verified end to end: 780 dot centres across 12 samples land inside their own character
polygon under rotation + perspective + shear + wave; 1-worker and 2-worker runs are byte-identical
across the process-spawn boundary; a 9×4 custom glyph mixed with 7×5 / 1×5 / 3×1 passes through
all five exporters.

Scratchpad verification scripts (not part of the repo) live in
`C:\Users\dangq\AppData\Local\Temp\claude\D--I-C-DOT-CODE-DATA-TOOL\871f28be-34d2-416a-8375-7a8c6d2df956\scratchpad\`.
