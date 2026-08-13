# Implementation Plan — Dot Code Synthetic Data Generator

Derived from `draft-plan.md`. This document is written to be executed directly: it fixes the
stack, the coordinate conventions, the data schemas, the module boundaries, the function
signatures, and the build order with per-phase acceptance checks.

**Revision 3** — targeted revision addressing the annotation-correctness and determinism issues
raised in `evaluate.md` (items 1–12). The stack, GUI structure, CLI structure, vector-first
architecture, exporter list and phased build order are unchanged. What changed: **semantic
annotation geometry is now defined before printing defects and owned by exactly one object**,
**clipping and visibility are modelled properly**, and **randomness is split into isolated
per-subsystem streams**. See §13 for the change table and §14 for the audit.

Revision 2 (retained) incorporated the earlier review: conflicts C1–C7, model redundancies M1–M10,
cross-section contradictions X1–X6, draft gaps G1–G6.

---

## Phase Index

- Phase 0 — Decisions (made here, not left open)
- Phase 1 — Repository layout
- Phase 2 — Data model (`core/models.py`)
- Phase 3 — Runtime types (not persisted)
- Phase 4 — Algorithms — the parts worth specifying before coding
- Phase 5 — Internal annotation format (`annotate.py`)
- Phase 6 — Pipeline (`pipeline.py`)
- Phase 7 — Exporters (`core/export/`)
- Phase 8 — CLI (`cli.py`)
- Phase 9 — GUI
- Phase 10 — Tests (`tests/`)
- Phase 11 — Build order
- Phase 12 — Risks / notes for whoever implements this
- Phase 13 — Revision 3 Changes
- Phase 14 — Final Architecture Audit

---

## Phase 0 — Decisions (made here, not left open)

| Topic | Decision | Why |
|---|---|---|
| Language | Python 3.13 (already installed via Anaconda) | numpy/OpenCV ecosystem is the whole job |
| GUI | **PySide6** (Qt 6, LGPL) | needs a clickable matrix grid + live image preview + dockable param forms; Tkinter would fight us on all three |
| Imaging | OpenCV (`opencv-python`), NumPy, Pillow (I/O + JPEG quality control) | |
| Schemas | `pydantic` v2 dataclass-style models | free validation + JSON (de)serialization for presets and project files |
| Core/GUI split | **Headless `dotcode.core` library + thin GUI + CLI.** GUI never contains generation logic. | batch generation of 100k images must run without Qt; also makes core testable |
| Pipeline order | **Vector-first.** Dots stay as `(x, y, rx, ry, angle, alpha)` records through layout, defects, geometric transform *and* non-linear deformation. Rasterization happens **once**, late. Only image-space effects (blur/noise/JPEG/illumination) run on pixels. | avoids resample-on-resample mush; a warped raster of a 3px dot looks nothing like a real printed dot |
| **Nominal vs visible geometry** | **The semantic label geometry (`nominal_quad`) is created from the laid-out character *before* any printing defect is applied, and travels through the same transform chain as the dots. Printing defects, ink morphology, bleed and fragmentation may change the visible ink but never redefine semantic geometry.** Visible geometry is computed separately, for clipping/diagnostics only. | a character whose left column of dots failed to print is still an `A` occupying its intended region; shrinking the box to the surviving ink teaches the detector that broken glyphs are smaller objects, which is exactly the wrong lesson |
| **Geometry ownership** | **One authoritative owner: `CharInstance.geometry: CharacterGeometry`.** There is no parallel `quads[]` / `cids[]` list anywhere in the pipeline. Transform stages mutate `char.geometry` in place (or return new `CharInstance`s); nothing else stores a quad. | two mutable copies of the same geometry diverge the first time a stage forgets one of them, and the failure is silent |
| **Clipping model** | **`transformed_quad` is always exactly 4 points and is never clipped. `visible_polygon = clip_polygon_to_image(transformed_quad)` has a variable vertex count (0, 3, 4, 5, 6, …). `bbox` is axis-aligned and derived from the visible polygon.** | independently clamping the four corners of a rotated quad produces a quad that is not the intersection of anything — it is a fabricated shape that can enclose background or exclude ink |
| **Frame-edge acceptance** | **`visibility_ratio = area(visible_polygon) / area(transformed_quad)`, thresholded by `AnnotationSpec.min_visibility_*`. Polygon-centre-inside-image is not used anywhere.** | a long rotated character can have its centre outside the frame while 60 % of it is visible, and vice versa |
| **Matrix convention** | **Every matrix is described `rows × cols` (height × width) everywhere: models, CLI, JSON, GUI, prose.** The draft's "`A` is 5 × 7" is width × height and becomes **`rows=7, cols=5`**; "`-` is 5 × 1" becomes `rows=1, cols=5`. | the draft uses w×h, the code uses row-major arrays; picking one and stating it stops the shipped library from being transcribed transposed |
| **Matrix-dimension invariant** | **No core algorithm may assume a fixed row count, a fixed column count, or globally uniform character matrix dimensions.** Every character carries its own `rows`/`cols`/`row_offset`; the shipped font's 7×5 letters are library data, not an engine constraint. | mixing `A` (7×5), `-` (1×5), `:` (3×1) and a hypothetical 9×4 glyph in one code must work end-to-end; §10 tests it explicitly |
| **Ink-domain vs camera-domain effects** | **Deliberate deviation from the draft diagram.** Morphology / bleed / fragmentation act on the **ink alpha map before compositing** (`InkAugSpec`); blur / noise / illumination / JPEG act on the **finished frame after compositing** (`ImageAugSpec`). Neither stage touches annotations. | dilating a composite mangles background texture; bleed's "blur+threshold" would threshold the paper; erode/dilate direction would silently invert on light-ink-on-metal backgrounds |
| **Randomness** | **One `SeedSequence`-derived `Generator` per subsystem per sample**, keyed `(base_seed, sample_index, stream_id)` with append-only `stream_id`s. No single RNG is threaded through the pipeline; no global `random`. | a new random draw in layout must not change which background image is picked. Same project + base_seed + index reproduces the sample; worker count is irrelevant |
| Units | Float pixels at nominal scale. Origin top-left, +x right, +y down. | matches OpenCV; no mm/DPI conversion layer until someone asks |
| Placement ownership | **`BackgroundSpec.code_scale` / `code_pos_x` / `code_pos_y` are the only owners of final scale and position.** `GeometricSpec` carries no translation and no uniform scale. | placement renormalises the code bbox anyway, so a second set of knobs would be silently dead |

Non-goals for v1: real-time video, GPU rendering, non-Latin scripts, distributed batch.

---

## Phase 1 — Repository layout

```
DOT-CODE-DATA-TOOL/
├── plan.md
├── draft-plan.md
├── evaluate.md
├── pyproject.toml
├── README.md
├── dotcode/
│   ├── __init__.py
│   ├── core/
│   │   ├── models.py        # all pydantic schemas (single source of truth)
│   │   ├── migrate.py       # project-file version upgrades (see §2.9)
│   │   ├── rng.py           # SeedSequence stream registry + RngBundle  (§4.9)
│   │   ├── geometry.py      # Quad, homography build/apply, jacobian, corner IDs,
│   │   │                    #   clip_polygon_to_image, polygon_area, bbox_of
│   │   ├── library.py       # CharacterLibrary: load/save/validate, class-id assignment
│   │   ├── dots.py          # matrix -> DotInstance list, size/pitch jitter
│   │   ├── layout.py        # slots -> text, text -> positioned dots + CharInstances
│   │   ├── polygons.py      # NOMINAL char/line/code geometry (pre-defect); visible geometry
│   │   ├── defects.py       # missing dots, abnormal size, nozzle band (dots only)
│   │   ├── transform.py     # affine/homography + deformation fields (arc, wave, elastic)
│   │   ├── render.py        # dot list -> anti-aliased ink alpha map (+ relative gray map)
│   │   ├── background.py    # background sourcing + compositing
│   │   ├── augment.py       # run_ink() (pre-composite) + run_image() (post-composite)
│   │   ├── annotate.py      # visibility resolution + internal annotation record; Sample.load
│   │   ├── pipeline.py      # generate_sample(): orchestrates everything
│   │   └── export/
│   │       ├── base.py      # Exporter ABC
│   │       ├── yolo.py      # YOLO detect + YOLO-OBB
│   │       ├── coco.py
│   │       ├── voc.py
│   │       └── ocr.py       # crops + labels.jsonl for recognition training
│   ├── gui/
│   │   ├── app.py           # QMainWindow, 4 tabs, project open/save
│   │   ├── preview_worker.py # shared preview thread w/ request coalescing (see §9)
│   │   ├── tab_editor.py    # Tab 1 — character / dot matrix editor
│   │   ├── tab_layout.py    # Tab 2 — code layout & defects
│   │   ├── tab_augment.py   # Tab 3 — transforms, augmentation, background
│   │   ├── tab_batch.py     # Tab 4 — batch generation & export
│   │   └── widgets/
│   │       ├── matrix_grid.py     # clickable rows×cols ON/OFF grid
│   │       ├── preview.py         # image preview w/ zoom, polygon overlay toggle
│   │       └── forms.py           # pydantic-model -> Qt form generator
│   └── cli.py               # `dotcode gen`, `dotcode export`, `dotcode preview`, `dotcode lib`
├── data/
│   ├── characters/default.json    # shipped character library
│   ├── presets/                   # saved project/recipe files (*.dcgen.json)
│   └── backgrounds/               # user-dropped background images
└── tests/
```

`pyproject.toml` deps: `numpy`, `opencv-python`, `pillow`, `pydantic>=2`, `PySide6`;
dev: `pytest`, `pytest-cov`. Console scripts: `dotcode = dotcode.cli:main`,
`dotcode-gui = dotcode.gui.app:main`.

---

## Phase 2 — Data model (`core/models.py`)

All models are pydantic `BaseModel` with `model_config = ConfigDict(extra="forbid")`.

Three invariants the whole model obeys:

1. **Matrices are always `rows × cols`** (height × width). See §0. The draft's `5 × 7` `A` is
   `rows=7, cols=5`; its `5 × 1` `-` is `rows=1, cols=5`; `:` is `rows=3, cols=1`.
   **Dimensions are per character. Nothing in the engine may assume they agree.**
2. **Every randomised quantity is "nominal + jitter" or a bare `Range`, never a bare bool and
   never a nominal with no home.** One widget type renders the whole model (the GUI generates its
   forms from it).
3. **Annotation policy is data, not code** — thresholds and per-exporter partial-visibility
   behaviour live in `AnnotationSpec` (§2.7), so a dataset's labelling rules are recoverable from
   its project file.

```python
class Range(BaseModel):          # inclusive; min==max means deterministic
    min: float
    max: float
    dist: Literal["uniform", "normal"] = "uniform"   # normal -> truncated at min/max

class IntRange(BaseModel):
    min: int
    max: int
```

### 2.1 Character template (logical only — no rendering params)

```python
class CharTemplate(BaseModel):
    char: str                      # "A", "0", ":", "-"
    class_id: int                  # append-only, assigned at creation, never re-derived (§7)
    rows: int                      # matrix height  (A -> 7,  '-' -> 1,  ':' -> 3)
    cols: int                      # matrix width   (A -> 5,  '-' -> 5,  ':' -> 1)
    grid: list[str]                # len == rows, each len == cols, chars "0"/"1"
    advance_cols: float | None = None   # override advance width in grid columns
    row_offset: float = 0.0        # vertical shift in grid rows (e.g. ':' or '-' centering)
    tags: list[str] = []

    @model_validator(mode="after")
    def _check_grid(self):         # M10: rows/cols are redundant with grid; validate, don't trust
        assert len(self.grid) == self.rows
        assert all(len(r) == self.cols and set(r) <= {"0", "1"} for r in self.grid)
        return self
```

> The draft's key requirement — **logical matrix stored separately from rendering
> parameters** — is enforced here: `CharTemplate` has no dot size, no pitch, no color.
> There is also **no library-level `rows`/`cols`**: dimensions are a property of each template,
> which is what makes mixed-dimension codes a normal case rather than a special case.

`CharacterLibrary` = `{version, name, next_class_id: int, templates: dict[str, CharTemplate]}`,
one JSON file. `next_class_id` monotonically increases; `library.add_char()` assigns
`class_id = next_class_id` then increments. **Class IDs are never sorted, never renumbered** —
adding a character (which the draft explicitly plans for) must not invalidate datasets already
exported. `classes.txt` is a *projection* of `{class_id: char}`, never a source of truth.

### 2.2 Render style (how a logical matrix becomes dots)

```python
class RenderStyle(BaseModel):
    dot_diameter: float            # NOMINAL dot diameter, px          (C4)
    dot_diameter_jitter: Range     # multiplicative, e.g. 0.85..1.15
    pitch_x: float                 # nominal centre-to-centre spacing, px
    pitch_y: float
    pitch_jitter_x: Range          # additive offset per dot, px  (e.g. -0.4..0.4)
    pitch_jitter_y: Range
    dot_aspect: Range              # ry/rx, 1.0 = circle
    dot_angle: Range               # ellipse rotation, deg
    dot_alpha_jitter: Range        # per-dot RELATIVE opacity multiplier, ~0.9..1.0   (M2)
    ink_gray_jitter: Range         # per-dot RELATIVE luminance multiplier, ~0.95..1.05 (M2)

class PartialRenderStyle(BaseModel):   # M5 — every field optional; merged over RenderStyle
    dot_diameter: float | None = None
    dot_diameter_jitter: Range | None = None
    pitch_x: float | None = None
    pitch_y: float | None = None
    pitch_jitter_x: Range | None = None
    pitch_jitter_y: Range | None = None
    dot_aspect: Range | None = None
    dot_angle: Range | None = None
    dot_alpha_jitter: Range | None = None
    ink_gray_jitter: Range | None = None
```

**Merge rule (M5):** field-level replacement, not element-level. A `Range` is overridden whole —
you cannot override only its `min`. `style.merge(overrides.get(char))` returns a new
`RenderStyle`; `None` fields fall through to the global style.

**Ink darkness has exactly one owner per role (M2):**

| Role | Owner | When applied |
|---|---|---|
| per-dot relative opacity | `RenderStyle.dot_alpha_jitter` | baked into the alpha map at rasterisation |
| per-dot relative luminance | `RenderStyle.ink_gray_jitter` | baked into a *relative* gray-multiplier map |
| global absolute ink luminance | `BackgroundSpec.ink_gray` | scalar, at composite — resampleable |
| global opacity | `BackgroundSpec.ink_opacity` | scalar, at composite |

`ssaa` is **not** here — supersampling is a canvas property, not a property of the letter `A`.
It lives in `OutputSpec` (M4).

### 2.3 Layout

```python
class SlotSpec(BaseModel):
    mode: Literal["fixed", "random"]
    value: str = ""                # when fixed
    charset: str = ""              # when random, e.g. "A-Z0-9" (expanded by parser)
    weights: dict[str, float] | None = None

class LineSpec(BaseModel):         # C6 — discriminated on `source`; the other field is forbidden
    source: Literal["pattern", "slots"]
    pattern: str | None = None     # required iff source == "pattern"
    slots: list[SlotSpec] | None = None   # required iff source == "slots"
    pattern_hint: str | None = None  # inert; the pattern the slots were expanded from
    align: Literal["left", "center", "right"] = "left"

    @model_validator(mode="after")
    def _one_source(self):
        if self.source == "pattern":
            assert self.pattern is not None and self.slots is None
        else:
            assert self.slots is not None and self.pattern is None
        return self

class LayoutSpec(BaseModel):
    lines: list[LineSpec]
    char_spacing: float            # extra gap after each char advance, px
    char_spacing_jitter: Range
    line_spacing: float            # baseline-to-baseline, px
    line_spacing_jitter: Range
    char_baseline_jitter: Range    # per-char vertical wobble
    char_rotation_jitter: Range    # per-char rotation, deg
    baseline_mode: Literal["top", "center"] = "center"   # how a char's rows sit on the line
```

`pattern` mini-language (parsed in `layout.parse_pattern`): literals, `[A-Z0-9:-]` classes,
`{n}` repetition. Patterns expand into slots at load time so there is exactly one runtime
representation — but the **stored** form is whichever `source` says, and they can never both be
present.

**`-` escaping rule (C6):** inside a `[...]` class, `-` is a literal when it is the **first or
last** character (`[A-Z-]`, `[-0-9]`); elsewhere it is the range operator. `\-` is also accepted
as an explicit literal anywhere. Outside a class, `-` is always a literal.

**`baseline_mode` and mixed row counts.** Because `rows` differs per character, "the baseline" has
to be defined explicitly or `-` (1 row) will sit wherever the array indexing happens to put it.
`center`: the character's `rows` band is centred on the line's nominal band height
(`max(rows)` over the *line*, in grid rows), then shifted by `row_offset`. `top`: row 0 sits on the
line's top edge, then shifted by `row_offset`. Either way the rule is expressed in grid rows and
multiplied by `pitch_y` — no character's row count leaks into another character's placement.

**GUI contract:** the moment a user hand-edits a slot row, the line flips to `source="slots"`, the
typed pattern text moves to `pattern_hint`, and `pattern` is cleared. `test_models.py` round-trips
both forms.

### 2.4 Defects

```python
class MissingDotSpec(BaseModel):
    enabled: bool = False
    mode: Literal["count", "percent"] = "percent"
    count: IntRange = IntRange(min=0, max=3)
    percent: Range = Range(min=0, max=5)
    clustering: float = 0.0        # 0 = uniform picks; 1 = strongly neighbour-biased

class AbnormalSizeSpec(BaseModel):
    enabled: bool = False
    mode: Literal["count", "percent"] = "percent"
    count: IntRange = IntRange(min=0, max=3)
    percent: Range = Range(min=0, max=5)
    enlarge_prob: float = 0.5
    enlarge_factor: Range = Range(min=1.3, max=2.0)   # multiplies the dot's SAMPLED diameter
    shrink_factor: Range = Range(min=0.4, max=0.7)    # ditto

class NozzleSpec(BaseModel):       # C2 — a physical print-head band, NOT a matrix row
    enabled: bool = False
    band_prob: float = 0.0         # probability the code has a weak band at all
    band_count: IntRange = IntRange(min=1, max=1)
    band_half_height: Range        # px, in CODE space; typical 0.3..0.8 * pitch_y
    band_alpha: Range = Range(min=0.2, max=0.6)   # multiplier on dot alpha inside the band
    band_scale: Range = Range(min=0.5, max=0.85)  # multiplier on dot radii inside the band
    blocked_prob: float = 0.0      # a band that drops its dots entirely instead of weakening

class DefectSpec(BaseModel):
    missing: MissingDotSpec
    abnormal: AbnormalSizeSpec
    nozzle: NozzleSpec
    displacement: Range = Range(min=0, max=0)   # extra per-dot positional error, px
```

**Defects operate on the dot list only.** By the time `defects.apply` runs, every
`CharInstance.geometry.nominal_quad` already exists and is frozen (§4.3, §6). A defect may delete a
dot, resize it, displace it or attenuate its alpha; it may not read, write or invalidate any
`CharacterGeometry` field. This is enforced by signature — `defects.apply(dots, spec, rng_defects)`
never receives the `CharInstance` list — and asserted in `test_annotation_geometry.py::test_defects_do_not_touch_nominal`.

**Why the nozzle band is in code space, not matrix rows (C2):** a weak or blocked nozzle is a
physical device row — it lays a horizontal band across the *whole code*, hitting every character
at the same **y**. Matrix row index only maps to a physical band if every character has identical
row count and vertical origin, which the library forbids (`A` is 7 rows, `-` is 1) and which
`row_offset` and per-character `pitch_y` overrides break again. Keyed on matrix rows, "weak row 3"
would cross the middle of `A` and miss `-` entirely — the opposite of a blocked nozzle. So:
sample a band centre `y_c` and half-height `h` after layout, then attenuate/drop every dot whose
centre satisfies `|y - y_c| < h`. `Dot.grid_rc` stays available for per-character effects but is
not the nozzle key. This is one of the concrete places the mixed-dimension invariant bites.

Defects run **after** the full code is laid out (draft requirement). `percent` and `count` both
resolve against the **whole code's** dot count, never per character (§12 risk 5; asserted in
`test_defects.py`).

### 2.5 Transform / augmentation

```python
class GeometricSpec(BaseModel):    # C3 — no translate, no uniform scale; placement owns those
    rotation: Range                # deg
    aspect: Range                  # sx/sy, non-uniform scaling
    shear_x: Range; shear_y: Range # deg
    perspective: Range             # DIMENSIONLESS strength, 0..0.5 typical (see §4.4)
    flip_h_prob: float = 0.0
    flip_v_prob: float = 0.0

class DeformSpec(BaseModel):
    arc: Range                     # total bend angle across the code, deg
    wave_amplitude: Range; wave_length: Range; wave_phase: Range
    elastic_alpha: Range           # displacement magnitude, px
    elastic_sigma: Range           # gaussian smoothing of the field, px
    inherit_background_arc: bool = True   # G3 — a curved background overrides `arc`

class InkAugSpec(BaseModel):       # C7 — runs on the float alpha map, BEFORE compositing
    dilate: Range                  # kernel radius in px (fractional, applied at ink resolution)
    erode: Range
    bleed: Range                   # blur sigma before re-threshold => fattened, merged dots
    fragment_strength: Range       # random per-dot alpha erosion
    each_prob: InkAugProbs

class ImageAugSpec(BaseModel):     # camera / channel effects, AFTER compositing
    gaussian_blur: Range; motion_blur_len: Range; motion_blur_angle: Range
    defocus_radius: Range
    gauss_noise_sigma: Range
    poisson_scale: Range           # M9 — was a bare bool; now a Range like everything else
    exposure: Range                # G1 — pre-gamma linear gain; distinct from `brightness`
    brightness: Range; contrast: Range; gamma: Range
    illumination_gradient: Range   # 0..1 strength of a random low-freq light field
    shadow_strength: Range
    color_shift: Range             # per-channel gain jitter
    jpeg_quality: IntRange
    each_prob: ImageAugProbs
```

**Effect gating has exactly one mechanism (M1).** `each_prob` is a *declared model*, not a
free-form `dict[str, float]` — a free-form dict defeats `extra="forbid"`, so a typo'd key would
silently disable an effect. There are no individual `*_prob` fields alongside it.

```python
class InkAugProbs(BaseModel):
    dilate: float = 0.0; erode: float = 0.0
    bleed: float = 0.0; fragment: float = 0.0

class ImageAugProbs(BaseModel):
    gaussian_blur: float = 0.0; motion_blur: float = 0.0; defocus: float = 0.0
    gauss_noise: float = 0.0; poisson_noise: float = 0.0
    exposure: float = 0.0; brightness: float = 0.0; contrast: float = 0.0; gamma: float = 0.0
    illumination: float = 0.0; shadow: float = 0.0; color_shift: float = 0.0
    jpeg: float = 0.0
```

**G1 note:** `exposure` is a linear gain applied *before* gamma (`img * e`, clipped), which rolls
highlights differently from `brightness` (an additive offset after gamma). Both are kept because
the draft lists them separately and they are visually distinguishable on specular backgrounds.

**Neither augmentation stage may write annotation geometry** — see the invariant in §4.8.

### 2.6 Background & output

```python
class BackgroundSpec(BaseModel):
    mode: Literal["solid", "synthetic", "images"] = "synthetic"
    material: Literal["carton", "paper", "plastic", "metal"] = "carton"   # G2
    solid_gray: Range
    image_dir: str | None
    arc_hint: Range | None = None  # G3 — curved substrate; DeformSpec picks this up
    out_size: tuple[int, int]      # final image w,h
    code_scale: Range              # code height as fraction of image height
    code_pos_x: Range; code_pos_y: Range   # 0..1 normalised centre
    allow_offscreen: bool = True   # if False, pos/scale are resampled until the code quad fits
    ink_gray: Range                # absolute ink luminance 0..255, scalar per sample (M2)
    ink_opacity: Range             # global scalar opacity (M2)
    ink_polarity: Literal["auto", "dark", "light"] = "auto"   # G2 — "auto" from material
    blend: Literal["normal", "multiply"] = "multiply"
    min_contrast: float = 0.15     # reject/retry ink-vs-bg contrast below this

class OutputSpec(BaseModel):
    out_dir: str
    count: int
    base_seed: int = 0
    ssaa: int = 4                  # M4 — canvas property, moved here from RenderStyle
    preview_ssaa: int = 2          # GUI-only; batch never reads it
    image_format: Literal["jpg", "png"] = "jpg"
    jpeg_quality: int = 92         # save quality; see the double-compression rule below (M3)
    val_ratio: float = 0.0         # M8 — train/val split, previously GUI-only
    split_seed: int = 12345
    save_internal_json: bool = True
    exporters: list[Literal["yolo", "yolo_obb", "coco", "voc", "ocr"]] = []
```

`allow_offscreen=True` is the default because partially-framed codes are a real and valuable
augmentation; §4.10 and §7 define exactly what gets labelled when it happens. Setting it to
`False` makes every sample fully visible and is the right choice for a first smoke dataset.

**G2 — materials.** `material` selects both a synthetic texture recipe and a default ink polarity:

| material | synthetic texture | default polarity |
|---|---|---|
| `carton` | base gray + fibrous noise (gaussian + motion blur) + low-freq illumination | dark ink |
| `paper` | finer, lower-amplitude noise, lighter base | dark ink |
| `plastic` | smooth base + broad specular gradient + faint mottling | dark ink |
| `metal` | anisotropic brushed streaks + strong specular band | **light ink** |

`ink_polarity` resolves `auto` → the material default. Polarity is what makes ink-domain
morphology direction-independent: `dilate` always *grows* ink because it operates on the alpha
map, never on the composite (C7).

**M3 — JPEG is applied once.** `ImageAugSpec.jpeg_quality` is the realistic, randomised one and it
runs last in the augmentation chain. When `each_prob.jpeg > 0` **and** `image_format == "jpg"`,
the saver writes at quality 100 so the sample is not double-compressed; a validator emits a
warning if both are configured to compress. Equivalently: set `image_format="png"` and let the
augmentation own all compression. State the chosen mode in the preset.

**G5 — determinism of `images` mode.** The background file list is `sorted()` at load time and
indexed by `rng_background`; directory iteration order is never used. Without this,
`test_determinism.py` passes on one machine and fails on another.

### 2.7 Annotation policy (`AnnotationSpec`) — new in Revision 3

```python
class AnnotationSpec(BaseModel):
    char_pad: float = 1.0          # px, added around the nominal char extent, in CODE space
    line_pad: float = 1.0
    code_pad: float = 2.0

    min_visibility_char: float = 0.30   # visibility_ratio thresholds, §4.10
    min_visibility_line: float = 0.50
    min_visibility_code: float = 0.10

    obb_partial_policy: Literal["reject", "min_area_rect"] = "min_area_rect"
    ocr_min_line_visibility: float = 0.98   # OCR crops require a near-complete line
    ocr_min_char_visibility: float = 0.90   # ...and near-complete characters within it

    record_dropped: bool = True    # write 0 < ratio < threshold objects to `dropped_annotations`
    record_visible_dot_counts: bool = True   # diagnostics only, never a label source
```

Every number an exporter uses to decide *whether* and *how* to emit an object lives here, so a
dataset's labelling policy is fully described by its project file. The defaults are a starting
point, not a law — but they are explicit and configurable, which is the actual requirement.

### 2.8 Project file

```python
class Project(BaseModel):
    version: int = 3
    library_path: str
    style: RenderStyle
    style_overrides: dict[str, PartialRenderStyle] = {}   # M5 — typed, was dict[str, dict]
    layout: LayoutSpec
    defects: DefectSpec
    geometric: GeometricSpec
    deform: DeformSpec
    ink_aug: InkAugSpec            # C7
    image_aug: ImageAugSpec
    background: BackgroundSpec
    annotation: AnnotationSpec = AnnotationSpec()    # Revision 3
    output: OutputSpec

    @model_validator(mode="after")
    def _flip_vs_ocr(self):        # G4
        flips = self.geometric.flip_h_prob + self.geometric.flip_v_prob
        if flips > 0 and "ocr" in self.output.exporters:
            raise ValueError("flips produce mirrored glyphs; code_text labels would be wrong. "
                             "Disable flips or drop the 'ocr' exporter.")
        return self

    @model_validator(mode="after")
    def _visibility_sanity(self):  # Revision 3
        a = self.annotation
        assert 0.0 < a.min_visibility_char <= 1.0
        assert a.ocr_min_char_visibility >= a.min_visibility_char, (
            "OCR crops cannot require less character visibility than detection labels do")
        return self
```

Saved as `*.dcgen.json`. **One project file fully determines a dataset** given the seed — this is
the contract that makes results reproducible and shareable. `val_ratio`/`split_seed` living in
`OutputSpec` (M8) and the thresholds living in `AnnotationSpec` are both part of honouring it.

### 2.9 Schema migration (`core/migrate.py`) — G6

`extra="forbid"` means any field added after a release hard-fails every saved project. So:

```python
MIGRATIONS: dict[int, Callable[[dict], dict]] = {1: _v1_to_v2, 2: _v2_to_v3}

def load_project(path) -> Project:
    raw = json.loads(Path(path).read_text())
    while raw.get("version", 1) < Project.model_fields["version"].default:
        raw = MIGRATIONS[raw["version"]](raw)
    return Project.model_validate(raw)
```

Every model change bumps `Project.version` and adds one migration function. `_v2_to_v3` inserts a
default `AnnotationSpec` and `background.allow_offscreen`, and is the first migration that exists
for a real reason — which is exactly why the v1→v2 template was written in Phase 1.
`test_models.py::test_migration_chain` lifts a v1 file all the way to v3.

---

## Phase 3 — Runtime types (not persisted)

```python
@dataclass
class Dot:
    x: float; y: float           # centre
    rx: float; ry: float         # radii (ellipse)
    angle: float                 # deg
    alpha: float                 # 0..1, relative
    gray_mul: float              # relative luminance multiplier, ~1.0  (M2)
    char_id: int                 # index into the CharInstance list; every dot has one  (M7)
    grid_rc: tuple[int, int]     # source matrix cell (row, col), for per-character effects

@dataclass
class CharacterGeometry:
    """The ONE owner of a character's annotation geometry. Nothing else stores a quad."""
    nominal_quad: Quad           # (4,2) — the intended semantic region, frozen pre-defect,
                                 #         expressed in CODE space. Never mutated after creation.
    transformed_quad: Quad       # (4,2) — nominal_quad carried through H, deformation and
                                 #         placement. Always exactly 4 points. NEVER clipped.
    corner_ids: np.ndarray       # (4,) int — identity of each corner in the original char frame
    visible_polygon: np.ndarray | None = None   # (N,2), N >= 3 or None; image ∩ transformed_quad
    visible_bbox: tuple[float, float, float, float] | None = None   # x,y,w,h from visible_polygon
    visibility_ratio: float = 1.0                # area(visible) / area(transformed); 0 == offscreen

@dataclass
class CharInstance:
    id: int; char: str; class_id: int; line_id: int; slot: int
    geometry: CharacterGeometry
    total_dots: int              # ON cells at layout time
    visible_dots: int            # survivors after defects — DIAGNOSTIC ONLY, never a label source

@dataclass
class GroupGeometry:             # lines and the whole code; same rules, no corner identity needed
    nominal_quad: Quad
    transformed_quad: Quad
    corner_ids: np.ndarray
    visible_polygon: np.ndarray | None = None
    visible_bbox: tuple[float, float, float, float] | None = None
    visibility_ratio: float = 1.0

@dataclass
class LineInstance:
    line_id: int; text: str
    char_ids: list[int]
    geometry: GroupGeometry

@dataclass
class CodeInstance:
    text: str                    # lines joined with " "
    geometry: GroupGeometry

@dataclass
class Layout:                    # the single mutable object the pipeline threads through
    dots: list[Dot]
    chars: list[CharInstance]
    lines: list[LineInstance]
    code: CodeInstance

@dataclass
class Sample:                    # M6
    index: int
    seed: int                    # the sample's base_seed; streams derive from (seed, index)
    image: np.ndarray            # HxWx3 uint8, BGR (OpenCV order)
    annotation: dict             # exactly the §5 record
    image_path: Path | None = None   # set once written; OCR exporter needs the pixels

    @staticmethod
    def load(json_path: Path) -> "Sample":     # X6 — re-export from a finished directory
        """Reconstruct a Sample from 000001.json + the image it references.
        The internal JSON is a complete, image-referencing record: annotation["image"]["file"]
        is resolved relative to json_path.parent."""

Quad = np.ndarray  # shape (4, 2), float32
```

**Geometry ownership rule (issue 2).** `Layout` is the only container. A character's geometry is
reachable by exactly one path — `layout.chars[i].geometry` — and every transform stage takes and
returns a `Layout`. There is no `quads`/`cids` list, no `CharInstance.quad`, and no stage signature
that accepts geometry separately from the instance that owns it. `test_annotation_geometry.py::test_single_geometry_owner`
walks the module namespace and fails if any pipeline function signature contains a bare quad
collection parameter alongside a `Layout`.

`Sample.load` is what makes `dotcode export --from DIR` (§8) implementable: the OCR exporter cuts
crops and therefore needs pixels, not just geometry.

---

## Phase 4 — Algorithms — the parts worth specifying before coding

### 4.0 Coordinate frames — the ledger

Four frames exist. Every transform in the pipeline maps between two adjacent ones, and **the whole
chain must be applied to `nominal_quad`/`transformed_quad`, not just to dots.** This table exists
because a forgotten link is the single likeliest source of silently wrong labels (§12 risk 1).

| Frame | Origin / units | Produced by | Transform to the next frame |
|---|---|---|---|
| **glyph** | one character, `(col, row)` grid units, origin at that character's own top-left cell | `CharTemplate` | `dots.instantiate_char`: scale by `pitch_x/pitch_y`, offset by `(origin_x, baseline_y)` per `baseline_mode`, plus per-char rotation about the char centre |
| **code** | px, origin at the code bbox min, +y down | `layout.lay_out` (ends with the normalising translate) | `H` (§4.4) then the deformation field (§4.5) — both stay in code space |
| **ink-canvas** | px, origin at the *post-transform* code bbox min; the raster buffer is allocated at this size, not at image size | `render.rasterize` | `T_ink`: pure translation `-bbox_min` — **recorded, not implicit** |
| **image** | px, final output image | `background.compose` | `M`: similarity (scale + translate) from `code_scale`, `code_pos_x/y` |

`nominal_quad` is created in **code** frame and is never re-expressed; `transformed_quad` starts as
a copy of it and is advanced frame-by-frame until it is in **image** frame.
`background.compose` returns `M_total = M · T_ink` so callers apply **one** matrix to geometry,
i.e. `M_total(p_code) = M(p_code − ink_origin)`.
This ledger is written in **Phase 2**, before Phase 4 starts composing transforms.

> **Errata (implementation).** Revision 3 wrote this as `M · T_ink⁻¹`, which contradicts this
> table's own definition of `T_ink` as "pure translation `−bbox_min`" (a code→ink-canvas map).
> With that definition `M · T_ink⁻¹` evaluates to `M(p_code + ink_origin)` — it *adds* the origin
> offset that placement needs subtracted, so every annotation would be displaced by twice the
> ink-canvas origin. The correct composition is `M · T_ink`. `background.compose` takes
> `ink_origin` as an explicit parameter rather than inferring it, and
> `test_background.py::test_m_total_maps_code_quad_onto_the_composited_ink` is the tripwire.

### 4.1 Matrix → dots (`dots.py`)

```python
def instantiate_char(tpl, style, rng_style, origin_x, baseline_y) -> tuple[list[Dot], float]:
```
For each `grid[r][c] == "1"`:
`x = origin_x + c*pitch_x + jitter_x`, `y = baseline_y + (r + row_offset)*pitch_y + jitter_y`,
`d = style.dot_diameter * sample(style.dot_diameter_jitter)`, `rx = d/2`,
`ry = rx * sample(dot_aspect)`.
`alpha = sample(dot_alpha_jitter)`, `gray_mul = sample(ink_gray_jitter)`.
Returns dots and the **advance** `= (advance_cols or tpl.cols) * pitch_x`.

`tpl.rows` and `tpl.cols` are read from the template on every call; no caller passes a grid size in.
`baseline_y` is resolved by the caller from `LayoutSpec.baseline_mode` and the *line's* row extent,
which is how a 1-row `-` and a 7-row `A` end up on the same visual baseline.

Note the C4 shape: `dot_diameter` is the nominal a user reasons about when authoring a font, and
`AbnormalSizeSpec.enlarge_factor` / `shrink_factor` multiply the **sampled** diameter of the dot
they hit (so an abnormal dot is abnormal relative to its own draw, not to the nominal).

### 4.2 Layout (`layout.py`)

```python
def resolve_text(layout, rng_text) -> list[str]     # slots -> concrete strings per line
def lay_out(text_lines, lib, style, overrides, layout, rng_style, rng_layout) -> Layout
```
Pen walks x per line: `x += advance + char_spacing + sample(char_spacing_jitter)`.
Line `k` baseline `= k * (line_spacing + sample(line_spacing_jitter))`, plus
`sample(char_baseline_jitter)` per character.
Per-char rotation jitter rotates that char's dots about its own centre.
Alignment applied per line after the line's width is known.
Finally translate everything so the code bbox min is at (0,0) — this is the glyph→code frame
boundary in §4.0, and the reason `GeometricSpec` owns no translation (C3).

`lay_out` returns a `Layout` whose `chars`, `lines` and `code` already carry **nominal geometry**
(built by `polygons.build_nominal`, §4.3) and whose `transformed_quad` is initialised to a copy of
`nominal_quad`. Spacing/baseline/rotation jitter draws come from `rng_layout`; dot-level jitter
draws come from `rng_style`. Two streams, because a change to spacing jitter must not reshuffle
every dot's diameter.

### 4.3 Nominal geometry (`polygons.py`) — rewritten in Revision 3

```python
def build_nominal(dots, chars, lines, code, spec: AnnotationSpec) -> None
    """Populate nominal_quad / transformed_quad / corner_ids for every char, line and the code.
    Called ONCE, in layout, on the complete pre-defect dot set. Idempotent; never called again."""
```

**What the nominal quad is.** For each character, the oriented bounding box (`cv2.minAreaRect`) of
that character's **pre-defect dot extents** (`x±rx`, `y±ry` for every ON cell), inflated by
`spec.char_pad`. It is oriented rather than axis-aligned because `char_rotation_jitter` rotates each
character about its own centre and an axis-aligned box over a rotated character is loose and
unrecoverable (C5). Corner order is canonicalised by `canonicalise_quad` (§4.5) so index 0 is the
top-left *in the character's own frame*; `corner_ids` records that identity and is carried through
every later stage.

**What it is not.** It is **not** rebuilt from surviving dots after defects, and it is **not**
rebuilt from the ink raster after morphology/bleed/fragmentation. A character that loses its whole
left column still gets its full intended box. This is the core of Revision 3 and the reason
`polygons.build_nominal` runs before `defects.apply` in §6 and can never be called after it.

**Line and code geometry (issue 10).** Same rule, same timing, one level up:

- `LineInstance.geometry.nominal_quad` = oriented box over the **nominal quads of that line's
  characters** (the union of their 4 corner points), inflated by `spec.line_pad`.
- `CodeInstance.geometry.nominal_quad` = oriented box over **all line nominal quads**, inflated by
  `spec.code_pad`.

So line and code geometry is derived from nominal character geometry, transformed through the same
chain, clipped by the same `clip_polygon_to_image`, and filtered by its own visibility threshold.
Nothing in the line/code path ever looks at a dot, let alone a surviving dot. In practice the line
and code quads are near-axis-aligned in code space (before `H`), because only per-character jitter
rotates anything at this stage — but they are stored as oriented quads so the transform chain is
uniform.

**Empty characters.** A character with zero ON cells in its template (a space, if one is ever
added) has no nominal quad and is not emitted. A character whose dots are all *removed by defects*
still has a nominal quad and **is still emitted** — with `visible_dots == 0` recorded as a
diagnostic. This reverses the Revision 2 rule; `generation_parameters.fully_erased_chars` records
the ids so a consumer who wants them filtered can filter them.

### 4.4 Geometric transform (`transform.py`)

```python
def build_homography(spec, rng_geometry, code_size) -> np.ndarray   # 3x3
```
Composition order (right-to-left application):

```
H = C⁻¹ · P · R · Sh · A · F · C
```

where `C` centres the code at the origin and `C⁻¹` restores it, and:

- `F` — **flips**: `diag(±1, ±1, 1)`, sampled from `flip_h_prob` / `flip_v_prob`.
- `A` — **aspect**: `diag(a, 1/a, 1)` with `a = sqrt(sample(aspect))`, so the code's *area* is
  preserved and only its proportions change. (Uniform scale is placement's job — C3.)
- `Sh` — shear from `shear_x` / `shear_y`, in degrees, as `tan()` off-diagonals.
- `R` — rotation.
- `P` — **perspective**: `h20, h21 = U(-p, p) / code_diagonal` where `p = sample(perspective)` is
  **dimensionless** — at `p = 1`, a point one code-diagonal from the centre halves or doubles its
  homogeneous `w`. Typical useful range is `0.0 .. 0.5`.

`F` and `A` are named explicitly in the composition because flips invert polygon winding — see the
re-canonicalisation requirement in §4.5.

```python
def apply_h(layout: Layout, H: np.ndarray) -> Layout
```
**One function applies `H` to both dots and geometry**, so they cannot be applied to one and
forgotten on the other. It maps:

- every `Dot` centre exactly; **radii** via the local 2×2 Jacobian `J` of the projective map at the
  dot centre, `U, S, Vt = svd(J)`, new axes `rx*S[0], ry*S[1]`, new angle `atan2(U[1,0], U[0,0])`.
  This turns circles into correctly oriented ellipses under shear/perspective instead of faking it
  with an isotropic scale.
- every `transformed_quad` (chars, lines, code) as 4 projective point maps — **exact**, no
  resampling, no minAreaRect. A homography maps a quadrilateral to a quadrilateral, so the result is
  still exactly 4 points and corner identity is preserved by construction (up to the winding flip,
  which `canonicalise_quad` fixes).
- `nominal_quad` is **not** touched. It stays in code space as the audit trail.

### 4.5 Non-linear deformation (`transform.py`)

```python
def build_deformation(spec, background, rng_deform, code_size) -> DeformField
def deform(layout: Layout, field: DeformField) -> Layout
```

All three deformations are pure point maps `f(x, y) -> (x', y')`:

- **arc**: map x to an angle over the code width, wrap onto a circle of radius `W/θ`. If
  `DeformSpec.inherit_background_arc` and the chosen background carries `arc_hint`, the arc is
  sampled from the background's range instead of `DeformSpec.arc` — a code arced onto a flat
  carton photo, or laid flat on a bottle, is a physically inconsistent sample (G3).
- **wave**: `y' = y + A·sin(2π·x/λ + φ)`.
- **elastic**: two low-res random fields upsampled and gaussian-blurred (`sigma`), scaled by
  `alpha`, sampled bilinearly at each point.

**The same `DeformField` object is applied to dots and to geometry** — it is built once per sample
and passed to a single `deform(layout, field)` call, so there is no way for the two to see
different fields. `test_annotation_geometry.py::test_deform_consistency` (issue 8-D) asserts that
annotation corners equal the field applied to the nominal control points, computed independently.

Because a deformation is not projective, a deformed quad is genuinely curved. We keep the 4-point
contract by **densifying and re-fitting**: each edge of `transformed_quad` is sampled, every sample
point is pushed through `field`, and `cv2.minAreaRect` over the deformed samples gives the new
4-point quad, re-ordered by `canonicalise_quad`. The recovered quad is the tightest oriented
rectangle containing the deformed nominal region — documented as an approximation, and the only
approximation in the geometry chain.

Dot radii under deformation are scaled by the local Jacobian estimated with finite differences
(±0.5 px), same SVD treatment as §4.4.

**Corner identity through `minAreaRect` (C5).** `minAreaRect` returns corners in its own
convention with **no correspondence to the input corners**. Left alone, a character rotated past
90° emits a quad whose first point is its bottom-right, and the OCR rectifier (§7) produces
upside-down crops for a subset of samples. Flips compound it by reversing winding. So every call
goes through one helper:

```python
def canonicalise_quad(rect_pts: Quad, deformed_labelled: Quad) -> tuple[Quad, np.ndarray]:
    """Re-order minAreaRect output to match the identity of the four tracked corners.

    1. Nearest-neighbour match each rect corner to the deformed labelled corners
       (Hungarian on a 4x4 distance matrix; 4x4 makes brute force fine).
    2. Check the signed area / determinant; if winding flipped (flip_h/flip_v), reverse
       the order so the result is clockwise again.
    3. Return the reordered quad and its corner_ids.
    """
```

**Edge densification is adaptive, not fixed.** A flat 8 samples/edge undersamples a wave whose
wavelength approaches the character width, and the recovered quad then cuts *inside* the true
deformed region. Use `n = clip(ceil(4 * edge_len / min(wave_length, elastic_sigma)), 8, 64)`
samples per edge. `test_alignment.py` sweeps the high-frequency end of `wave_length` so this
cannot pass vacuously on gentle deformations only.

### 4.6 Rasterisation (`render.py`)

```python
def rasterize(dots, size_wh, ssaa) -> tuple[np.ndarray, np.ndarray | None]
    # (alpha (H,W) float32 0..1,  gray_mul (H,W) float32 ~1.0 or None)
```
Allocate `(H*S, W*S)`, draw each dot with `cv2.ellipse(..., shift=3)` for sub-pixel centres
(coords multiplied by 8), accumulate alpha with `np.maximum` (ink doesn't double-darken), then
`cv2.resize(..., INTER_AREA)` back down.

**Rasterise alpha only; keep gray *relative* (M2).** The second returned map is a multiplier
around 1.0, `None` when `ink_gray_jitter` is deterministic. Absolute ink luminance is applied at
composite as a scalar — which is what makes `min_contrast` reject-and-resample a cheap scalar
retry instead of a full re-rasterisation.

**The ink-canvas size is computed from the union of the transformed dot extents *and* the
transformed code quad**, so a nominal region that extends slightly past the outermost surviving dot
(exactly the missing-dot case) still has its geometry inside the recorded canvas frame. The buffer
is allocated at ink-canvas size, not image size — see §4.0 and §12 risk 3. `ssaa` comes from
`OutputSpec.ssaa`; the GUI passes `OutputSpec.preview_ssaa` and **labels the preview as
reduced-fidelity**, because a different SSAA means the preview is not pixel-identical to batch
output even at the same seed (M4).

`rasterize` receives no `Layout` and returns no geometry.

### 4.7 Background & composite (`background.py`)

```python
def compose(ink_alpha, ink_gray_mul, spec, rng_background, rng_placement)
        -> tuple[np.ndarray, np.ndarray, dict]     # img, M_total, info
```

- `synthetic`: the `material` recipe from §2.6 — base gray + material texture + low-freq
  illumination. `images`: pick from the **sorted** file list by `rng_background` (G5), random crop
  at `out_size`, random flip. Both draw from `rng_background`.
- Resolve `ink_polarity` (`auto` → material default), sample scalar `ink_gray` and `ink_opacity`
  from `rng_background`.
- Sample `code_scale`, `code_pos_x`, `code_pos_y` from `rng_placement`. If
  `allow_offscreen == False`, resample (up to 16 tries) until the transformed code quad lies wholly
  inside the frame, then clamp position as a last resort and record it.
- Place the ink layer: scale so code height = `code_scale * out_H`, paste at the sampled centre,
  then `out = bg*(1-a) + ink*a` (normal) or `bg * (1 - a*(1-ink/255))` (multiply), where
  `a = alpha * ink_opacity` and `ink = ink_gray * gray_mul`. The ink layer is pasted with clipping
  at the frame edge; this is a pixel operation and has no bearing on geometry.
- Reject-and-resample the scalar `ink_gray` if `|mean(bg_under_code) - ink_gray| < min_contrast*255`,
  using `rng_background`. Because gray is scalar here and only *relative* variation was baked in,
  this is a retry loop over one number (M2). Cap at 8 retries, then accept and record it.
- The paste offset/scale is itself a similarity transform — **it is returned as `M_total` and
  applied to every `transformed_quad` too** (§4.0, §6). This is the single easiest place to
  introduce a label misalignment bug; it gets its own test (§10).

### 4.8 Augmentation (`augment.py`) — two stages

```python
def run_ink(alpha, spec: InkAugSpec, rng_ink_aug) -> np.ndarray     # BEFORE compose
def run_image(img, spec: ImageAugSpec, rng_image_aug) -> np.ndarray # AFTER compose
```

**`run_ink`** — fixed order `dilate/erode → bleed → fragment`, each gated by
`spec.each_prob.<name>`, operating on the float alpha map. Morphology on the alpha map grows or
shrinks *ink* regardless of whether the final ink is darker or lighter than the substrate; bleed's
blur+threshold sees only ink, never paper texture; fragmentation erodes individual dots. This is
the C7 correction and the §0 declared deviation from the draft's diagram.

**`run_image`** — fixed order `blur (gaussian/motion/defocus) → illumination → shadow → exposure →
brightness/contrast/gamma → color → noise (gauss/poisson) → JPEG`, each gated by
`spec.each_prob.<name>`. JPEG is last, via encode/decode through `cv2.imencode`, and is the only
compression applied when `image_format == "jpg"` (M3).

**Invariant (issue 9), stated once and enforced by signature:**

> **Image-space printing degradation is allowed to change the visible ink without changing semantic
> character annotation geometry.** This covers dilation, erosion, bleed and fragmentation, and by
> extension every camera-domain effect. These simulate printing and imaging appearance, not
> character identity. No semantic box is redrawn after any pixel operation.

Both functions take an array and return an array. Neither has access to a `Layout`, so the
invariant is not merely documented. Visible pixel masks may be recorded for diagnostics
(`AnnotationSpec.record_visible_dot_counts` covers the cheap version — a dot-survival count taken
in the *vector* domain before rasterisation), but they are never the detection annotation source.

Each effect is `def name(img, rng, spec) -> img`, registered in an ordered dict.

### 4.9 Deterministic RNG streams (`core/rng.py`) — issue 6

A single `Generator` threaded through every stage is reproducible but not *isolated*: one extra
draw in layout shifts every subsequent subsystem's numbers, so an unrelated tweak silently changes
which background was chosen and what noise was added. Revision 3 replaces it.

```python
STREAM_IDS: dict[str, int] = {      # APPEND-ONLY. Never renumber. Same policy as class_id (§2.1).
    "text": 0, "style": 1, "layout": 2, "defects": 3, "geometry": 4, "deform": 5,
    "background": 6, "placement": 7, "ink_aug": 8, "image_aug": 9,
}

@dataclass
class RngBundle:
    text: Generator; style: Generator; layout: Generator; defects: Generator
    geometry: Generator; deform: Generator; background: Generator
    placement: Generator; ink_aug: Generator; image_aug: Generator

def sample_rngs(base_seed: int, sample_index: int) -> RngBundle:
    return RngBundle(**{
        name: np.random.default_rng(
            np.random.SeedSequence([base_seed, sample_index, sid]))
        for name, sid in STREAM_IDS.items()
    })
```

Deriving each stream from an explicit `stream_id` rather than from `root.spawn(n)` **position**
means a stream can be added anywhere in the dict without perturbing the existing ones — `spawn()`
order would make insertion a breaking change.

The dataset-level split stream is separate and not per-sample:
`rng_split = default_rng(np.random.SeedSequence([output.split_seed]))`, used once for
`permutation(count)`.

Guarantees, each with a test in `test_rng_streams.py`:

1. **Reproducibility.** Same project + `base_seed` + `sample_index` ⇒ byte-identical sample.
2. **Worker-count independence.** Streams derive from the index alone; a worker never carries state
   between samples. Any worker count and any chunking produce the same dataset.
3. **Subsystem isolation.** An extra draw inside one subsystem cannot change another's output.
   Tested by mutating a stream in place (`rng.random(7)`) before a stage and asserting the other
   stages' outputs are bit-identical — e.g. burning draws on `rng_layout` must not change the
   selected background file, the JPEG quality, or the noise field.

Each stage function takes exactly the streams it uses, by name. No function takes an unnamed `rng`.

### 4.10 Visibility and clipping (`geometry.py` + `annotate.py`) — issues 3 & 4

```python
def clip_polygon_to_image(poly: np.ndarray, w: int, h: int) -> np.ndarray | None:
    """Sutherland-Hodgman clip of a convex polygon against the axis-aligned image rectangle.
    Returns an (N,2) float32 array with N >= 3, or None when the intersection is empty.
    N is NOT constrained to 4: a rotated quad crossing a corner yields 5, crossing two edges
    yields 5 or 6, and a quad containing a corner of the image can yield 5.
    Never returns a 'clamped quad' — per-corner clamping is not clipping and is not used anywhere."""

def polygon_area(poly) -> float                 # shoelace, absolute value
def bbox_of(poly) -> tuple[float, float, float, float]   # x, y, w, h, axis-aligned
```

`transformed_quad` is convex (it is a minAreaRect output or a projective image of a rectangle), so
Sutherland–Hodgman is exact and sufficient. A projective map can in principle send a quad across
the line at infinity; `apply_h` rejects any sample where a corner's homogeneous `w` changes sign and
resamples `H` (recorded as `generation_parameters.h_resamples`).

`annotate.resolve_visibility(layout, image_wh, spec)` fills, for every char, line and the code:

```
visible_polygon  = clip_polygon_to_image(transformed_quad, W, H)      # may be None
visible_bbox     = bbox_of(visible_polygon)                            # None if no polygon
visibility_ratio = 0.0 if visible_polygon is None
                   else polygon_area(visible_polygon) / max(polygon_area(transformed_quad), eps)
```

Export decision, applied per object against its own threshold
(`min_visibility_char` / `min_visibility_line` / `min_visibility_code`):

| `visibility_ratio` | Behaviour |
|---|---|
| `== 0` | object is entirely outside the frame → not exported, not recorded (except as a count) |
| `0 < r < threshold` | **not exported as a detection annotation**; recorded in `dropped_annotations` with its ratio when `record_dropped` is true |
| `>= threshold` | eligible for export; each exporter then applies its §7 geometry policy |

A degenerate `transformed_quad` (area ≈ 0, from an extreme perspective sample) yields ratio 0 and is
dropped, with the sample flagged in `generation_parameters`.

**Lines and the code** follow the identical rule with their own thresholds. A line whose ratio falls
below `min_visibility_line` is not emitted as a line annotation, but its *characters* are still
judged individually — a half-visible line can legitimately contribute fully-visible characters.
If the code annotation falls below `min_visibility_code`, the sample is still written (its visible
characters are real training signal) and `code_annotation` is emitted with
`"exported": false`. Nothing about line/code visibility ever suppresses a character that passes its
own threshold, except in the OCR exporter, which has a stricter, explicitly documented policy (§7).

**Polygon-centre-inside-image is not used anywhere in the codebase.** The Revision 2 rule is
deleted, not softened.

---

## Phase 5 — Internal annotation format (`annotate.py`)

`000001.json`, next to `000001.jpg`:

```json
{
  "version": 3,
  "image": {"file": "000001.jpg", "width": 640, "height": 480, "channels": 3},
  "code_text": ["ABC-12345", "12:35"],
  "character_annotations": [
    {"id": 0, "char": "A", "class_id": 36, "line_id": 0, "slot": 0,
     "polygon": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],
     "visible_polygon": [[x,y],[x,y],[x,y],[x,y],[x,y]],
     "bbox": [x, y, w, h],
     "visibility_ratio": 0.87,
     "visible_dots": 17, "total_dots": 19}
  ],
  "dropped_annotations": [
    {"id": 11, "char": "5", "kind": "character",
     "polygon": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],
     "visible_polygon": [[x,y],[x,y],[x,y]],
     "bbox": [x, y, w, h],
     "visibility_ratio": 0.12, "reason": "below_min_visibility"}
  ],
  "line_annotations": [
    {"line_id": 0, "text": "ABC-12345", "polygon": [...], "visible_polygon": [...],
     "bbox": [...], "visibility_ratio": 1.0, "exported": true}
  ],
  "code_annotation": {"text": "ABC-12345 12:35", "polygon": [...], "visible_polygon": [...],
                      "bbox": [...], "visibility_ratio": 0.94, "exported": true},
  "transform_history": [
    {"op": "homography", "matrix": [[...],[...],[...]]},
    {"op": "deform", "kind": "wave", "params": {"A": 3.1, "lambda": 120.0}},
    {"op": "place", "matrix": [[...],[...],[...]]}
  ],
  "generation_parameters": {
    "seed": 1001, "sample_index": 1, "project_hash": "sha1:...",
    "stream_ids": {"text": 0, "style": 1, "...": "..."},
    "missing_dots": 4, "abnormal_dots": 2, "fully_erased_chars": [],
    "ink_gray": 41.0, "contrast_retries": 0, "h_resamples": 0,
    "annotation_policy": {"min_visibility_char": 0.30, "min_visibility_line": 0.50,
                          "min_visibility_code": 0.10, "obb_partial_policy": "min_area_rect"}
  }
}
```

Rules — the three representations are named differently so they cannot be confused:

- **`polygon` is `transformed_quad`**: always exactly 4 points, clockwise, starting at the corner
  that was top-left in the original character frame (guaranteed by `canonicalise_quad`, §4.5).
  It is the oriented semantic region and **it is not clipped** — coordinates may be negative or
  exceed the image size. This is the property YOLO-OBB and the OCR rectifier depend on.
- **`visible_polygon` is the image intersection**: 3 or more points, variable count, in image
  coordinates, always inside the frame. Absent (`null`) when `visibility_ratio == 0`.
- **`bbox` is axis-aligned `[x, y, w, h]` derived from `visible_polygon`** and therefore already
  inside the image. It is recomputed at annotation time, never carried forward.
- `visibility_ratio` is `area(visible_polygon) / area(polygon)`, in `[0, 1]`.
- `class_id` is read from `CharTemplate.class_id` in the library — **never** derived by sorting
  (X1/X2). The example's `36` is whatever the shipped library assigned `A`.
- A character is emitted when `visibility_ratio >= min_visibility_char`. **Dot survival is not an
  emission criterion**: `visible_dots == 0` is recorded but does not suppress the label, because the
  semantic region of a fully-erased character is still where that character was printed. Its id also
  appears in `generation_parameters.fully_erased_chars` for consumers who want to filter.
- Coordinates are final image pixels, as floats.

A dropped **character** record carries geometry (unclipped `polygon`, plus `visible_polygon` and
`bbox`) because it is filtered out of `character_annotations` outright and has nowhere else to be
found; dropped **line** and **code** records carry no such keys because those objects remain in
their own annotation arrays (`line_annotations` / `code_annotation`) with `"exported": false`,
where their full geometry is already present.

`Sample.load` reads this record back; `version: 3` records that the file uses the
nominal/visible split. Readers of a v2 record (which has neither `visible_polygon` nor
`visibility_ratio`, and whose `polygon` *was* clipped) must not be pointed at v3 tooling — the
exporters assert on `version`.

---

## Phase 6 — Pipeline (`pipeline.py`)

```python
def generate_sample(project: Project, lib: CharacterLibrary, index: int) -> Sample:
    r = rng.sample_rngs(project.output.base_seed, index)          # §4.9 — isolated streams

    # --- vector domain -------------------------------------------------------
    text   = layout_mod.resolve_text(project.layout, r.text)
    lay    = layout_mod.lay_out(text, lib, project.style, project.style_overrides,
                                project.layout, r.style, r.layout)
    #   lay_out() ends by calling polygons.build_nominal(...): nominal geometry for every
    #   char / line / code exists NOW, before any defect, and is frozen from here on.

    lay.dots = defects.apply(lay.dots, project.defects, r.defects)   # dots only; no geometry arg
    lay.refresh_dot_counts()                                         # diagnostics only

    H      = transform.build_homography(project.geometric, r.geometry, lay.code_size())
    lay    = transform.apply_h(lay, H)          # dots AND transformed_quads, one call
    field  = transform.build_deformation(project.deform, project.background, r.deform,
                                         lay.code_size())
    lay    = transform.deform(lay, field)       # dots AND transformed_quads, one field

    # --- pixel domain --------------------------------------------------------
    canvas = render.ink_canvas_size(lay)        # union of dot extents and code quad
    alpha, gmul = render.rasterize(lay.dots, canvas.size, project.output.ssaa)
    alpha  = augment.run_ink(alpha, project.ink_aug, r.ink_aug)      # no geometry in scope
    img, M, bg_info = background.compose(alpha, gmul, project.background,
                                         r.background, r.placement)

    # --- annotation ----------------------------------------------------------
    lay    = transform.apply_h(lay, M, dots=False)   # M = M_total, folds in T_ink (§4.0)
    annotate.resolve_visibility(lay, img.shape[1::-1], project.annotation)   # §4.10

    img    = augment.run_image(img, project.image_aug, r.image_aug)  # no geometry in scope
    return annotate.build(index, img, text, lay, history, params)
```

Reading the order against `evaluate.md` item 1: resolve text → lay out dots and character
instances → create nominal geometry → apply printing defects to dots → apply geometric transform to
both dots and nominal geometry → apply nonlinear deformation to both → rasterise → ink-domain
degradation → compose onto background → apply the placement transform to annotation geometry →
compute visibility/clipping → camera-domain augmentation → build annotations → export.

Three properties are structural rather than conventional:

1. `defects.apply`, `run_ink` and `run_image` have no `Layout` parameter, so they cannot mutate
   semantic geometry even by accident.
2. `apply_h` and `deform` each take the whole `Layout`, so dots and geometry cannot receive
   different transforms.
3. `build_nominal` is called exactly once, from inside `lay_out`, and asserts on re-entry.

Deviations from the draft's diagram remain the two declared in §0: rasterisation moved late
(vector-first), and the augmentation stage split into ink-domain and camera-domain (C7).

Batch: `pipeline.generate_dataset(project, lib, progress_cb)` over a
`concurrent.futures.ProcessPoolExecutor` (chunked by index range; each worker builds its streams
from `(base_seed, index)`, so worker count never changes the output). Exporters are fed
incrementally. The train/val assignment is `default_rng(SeedSequence([split_seed])).permutation(count)`,
computed once in the parent, so it too is worker-count independent.

---

## Phase 7 — Exporters (`core/export/`)

```python
class Exporter(ABC):
    def begin(self, out_dir: Path, classes: dict[int, str], spec: AnnotationSpec) -> None
    def add(self, sample: Sample) -> None
    def finish(self) -> None
```

Every exporter receives the `AnnotationSpec` so its partial-visibility behaviour is policy-driven,
and every exporter asserts `annotation["version"] == 3`.

**Which representation each format uses (issue 5):**

| Exporter | Geometry source | Partial-visibility policy |
|---|---|---|
| **yolo** (detect) | `bbox` — axis-aligned, derived from `visible_polygon`, already inside the frame | emit iff `visibility_ratio >= min_visibility_char`; normalise **after** clipping, by image w/h; values asserted in `[0,1]` |
| **yolo_obb** | `polygon` (`transformed_quad`) when `visibility_ratio >= 1 - 1e-6` | when `min_visibility_char <= r < 1`: `obb_partial_policy` decides — `min_area_rect` (default) emits `canonicalise_quad(cv2.minAreaRect(visible_polygon), polygon)`, a genuine oriented rect derived from the visible region; `reject` skips the object. Either way **no corner is ever independently clamped**. Post-check: if any emitted corner lies more than 1 px outside the frame (possible in principle for a min-area rect of a clipped sliver), the object is skipped and counted in `finish()`'s report |
| **coco** | `bbox` for `bbox`, `visible_polygon` for `segmentation` | emit iff `r >= min_visibility_char`; `segmentation` is a single flat ring of **variable** length (`[x1,y1,...,xN,yN]`, N ≥ 3 — not fixed at 4); `area` = `polygon_area(visible_polygon)`; `iscrowd = 0` |
| **voc** | `bbox` → `xmin/ymin/xmax/ymax`, rounded to int, clamped to `[0, w-1]`/`[0, h-1]` | emit iff `r >= min_visibility_char`; `<truncated>1</truncated>` when `r < 1` |
| **ocr** | line `polygon` (the 4-point oriented line quad) via `cv2.warpPerspective` | a line is cropped **only if** `line.visibility_ratio >= ocr_min_line_visibility` (default 0.98) **and** every character in the line has `visibility_ratio >= ocr_min_char_visibility` (default 0.90). Otherwise the line is skipped and counted. Rectification always uses the intended (unclipped) line quad, so the crop is geometrically the intended strip; the strictness of the two thresholds is what keeps that crop from containing mostly out-of-frame area |

Rationale for the OCR rule: a recognition label is a *string*, and a string is only correct if all
its characters are actually in the crop. Cropping a 60 %-visible line and labelling it with the full
text teaches the recogniser to hallucinate. So OCR opts out of partial visibility entirely rather
than inventing a truncated label — and it does so through named, configurable thresholds instead of
an implicit rule.

Common details:

- **yolo** writes `labels/000001.txt` (`class cx cy w h`, normalised), `data.yaml` and `classes.txt`;
  `train/val` split from `OutputSpec.val_ratio` / `split_seed`.
- **yolo_obb** writes `class x1 y1 x2 y2 x3 y3 x4 y4`, normalised — this is why we keep quads and
  why corner order must be canonical.
- **coco** writes one `instances.json`; **voc** one XML per image; **ocr** `crops/000001_0.jpg` +
  `labels.jsonl` (`{"file":..., "text":...}`).
- Each `finish()` writes a small `export_report.json`: counts of emitted, dropped-for-visibility and
  policy-rejected objects. A dataset that silently lost 30 % of its labels to a threshold should be
  discoverable without re-running anything.

**Class IDs come from the library, not from `sorted()` (X1).** `classes` is
`{tpl.class_id: char for tpl in lib.templates.values()}`; `classes.txt` is written as a dense list
indexed by `class_id` (gaps, if a character is ever removed, become `__unused_N__` placeholders so
indices never shift). Sorting library keys would renumber every class after an insertion point the
first time a character is added — which the draft explicitly plans for — silently invalidating
every previously exported label.

`dotcode export --from DIR` reconstructs each sample via `Sample.load` (§3), so re-export never
requires regeneration.

---

## Phase 8 — CLI (`cli.py`)

```
dotcode gen      --project p.dcgen.json [--count N] [--seed S] [--out DIR] [--workers K]
dotcode preview  --project p.dcgen.json [--index I] [--char C] [--show-boxes]
                 [--show-visible] [--save out.png]
dotcode export   --project p.dcgen.json --from DIR --format yolo|yolo_obb|coco|voc|ocr
dotcode lib      list | add --char A --rows 7 --cols 5 --grid 10001,...
```

`--char C` (X3) renders a single character with the project's render style and no layout, defects,
transform or background — it is the Phase 1 bootstrap check and stays useful for library authoring.
`--project` may be omitted with `--char`, in which case built-in defaults are used.

`--show-boxes` overlays `polygon` (the semantic quad, drawn solid, possibly running off-frame);
`--show-visible` additionally overlays `visible_polygon` (dashed) and prints each object's
`visibility_ratio`. Having both on one image is the fastest way to see that a degraded character
still carries its full intended box.

`dotcode lib add --rows 7 --cols 5` is the rows×cols convention from §0, stated explicitly so it
cannot be read as the draft's `5 × 7`. Any `rows`/`cols` combination is accepted — the command
refuses only on grid/dimension mismatch, never on "unusual" dimensions.

The CLI must be able to produce a dataset with **no GUI import** — enforced by a test that imports
`dotcode.cli` with `PySide6` blocked from `sys.modules`.

---

## Phase 9 — GUI

`app.py`: `QMainWindow` + `QTabWidget`, menu bar (New/Open/Save project, Import/Export library),
status bar with a seed box and a "re-roll" button. All tabs read/write one shared `Project`
instance and emit `projectChanged` → the active preview re-renders (debounced 150 ms).

**One shared preview worker (`preview_worker.py`).** Every preview in every tab goes through a
single `QThread` with **request coalescing**: a new request supersedes any queued-but-unstarted
request, and the in-flight one is cancel-checked between pipeline stages. Nothing calls
`generate_sample` on the Qt main thread. Previews render at `OutputSpec.preview_ssaa` and the
preview pane carries a small "preview quality (SSAA 2)" label so nobody is surprised that batch
output differs pixel-wise.

### Tab 1 — Character / Dot Matrix Editor
- Left: character picker (grid of all defined chars, undefined ones dimmed) + "add char"
  (assigns the next `class_id`; the ID is shown and is not editable).
- Centre: `MatrixGrid` widget — spin boxes for `rows`/`cols`, labelled in that order and in that
  wording (resizing preserves the overlapping region), click to toggle, drag to paint, right-drag
  to erase; shift-click for rectangle fill; row/column insert/delete buttons. The grid imposes no
  preferred dimensions and shows no warning for a 9×4 or 1×5 character.
- Right: render params — **nominal dot size** and **dot size jitter min/max** (two controls over a
  two-field model, matching §2.2 exactly), pitch x/y, pitch jitter, aspect, alpha/gray jitter. A
  checkbox switches between "use global style" and "override for this character" (writing a
  `PartialRenderStyle` into `style_overrides`).
- Bottom: **preview strip** showing N=8 randomized renders of this character side by side, with a
  re-roll button (which advances the preview's `sample_index`, not a hidden RNG).
- Save button writes into the in-memory library; library persists on project save or explicit
  "Export library".

### Tab 2 — Code Layout & Defect Generator
- Line list (add/remove/reorder). Per line: a pattern field (`[A-Z]{3}-[0-9]{5}`) with a
  live-parsed slot table beneath it; each slot row lets you switch fixed ↔ random and edit the
  charset. **Editing any slot flips the line to `source="slots"`** and moves the pattern text to
  `pattern_hint`, with a visible indicator ("detached from pattern") — see C6. A "re-apply pattern"
  button flips it back and discards hand edits after confirmation.
- Spacing panel: char spacing + jitter, line spacing + jitter, alignment, baseline mode, baseline
  jitter, per-char rotation jitter.
- Defect panel: missing dots (count | percent, clustering slider), abnormal size (count | percent,
  enlarge/shrink probability and factor ranges), **nozzle band** (probability, band count, band
  half-height, alpha/scale attenuation, blocked probability), displacement.
- Preview with overlay toggles: **semantic character quads / visible polygons / line quads / code
  quad / dot centres**. Toggling defects up and down with the semantic overlay on visibly
  demonstrates the Revision 3 invariant: the ink degrades, the boxes do not move. Overlay drawing
  lives in `widgets/preview.py` and consumes the same `Sample` an exporter would.

### Tab 3 — Data Augmentation & Transformation
- Four collapsible groups: Geometric, Deformation, **Ink effects**, Image effects — each control is
  a min/max double-slider bound to a `Range`, plus its `each_prob` spin box. The Ink/Image split is
  labelled in the UI ("applied to the print, before the substrate" / "applied to the photograph")
  so the pipeline position is discoverable.
- Background group: mode, material, image folder picker, out size, code scale/pos, allow-offscreen,
  ink gray, opacity, polarity, blend, min contrast.
- Annotation group: `min_visibility_*` sliders and `obb_partial_policy`. Objects below threshold are
  drawn in the preview in a muted colour with their ratio, so the effect of the threshold is visible
  rather than inferred.
- Preview: 3×3 grid of nine randomized samples so the *distribution* is visible, not one lucky
  draw — served by the shared worker above. Click a cell to enlarge with overlays.

### Tab 4 — Batch & Export
- Output dir, count, base seed, SSAA, image format/quality, exporter checkboxes, train/val split
  (bound to `OutputSpec.val_ratio` / `split_seed` — a real model field, not a GUI-local value).
- Run button → `QThread` driving `generate_dataset`, progress bar, cancel, log pane, live thumbnail
  of the most recent sample.
- After a run, the per-exporter `export_report.json` counts are shown, including how many objects
  each format dropped for visibility.
- "Estimate" button renders 5 samples to time and extrapolate.

---

## Phase 10 — Tests (`tests/`)

| Test | Asserts |
|---|---|
| `test_models.py` | project JSON round-trips; bad grid dims rejected; `LineSpec` round-trips in both `source` modes and rejects pattern+slots together; migration chain lifts a v1 file to v3; flip+ocr validator fires; `_visibility_sanity` fires on `ocr_min_char_visibility < min_visibility_char` |
| `test_library.py` | `class_id` is stable when a character is added; `classes.txt` indices unchanged after insertion |
| `test_dots.py` | ON-cell count == dot count; jitter respects range bounds; nominal×jitter arithmetic; `instantiate_char` reads dimensions from the template for 7×5, 1×5, 3×1 and 9×4 without special-casing |
| `test_layout.py` | pattern parser incl. the `-` escaping rule; advance/spacing arithmetic; alignment; `baseline_mode` puts a 1-row `-` and a 7-row `A` on a consistent baseline |
| `test_defects.py` | percent mode removes the right count; **percent/count resolve against the whole code's dot count, not per character** (§12 risk 5); nozzle band hits every character crossing the band regardless of matrix row count; fully-erased characters are reported but still annotated |
| `test_geometry.py` | `H⁻¹·H·p == p`; jacobian-SVD radii match a brute-force warp of a sampled circle within 2%; perspective at `p=0.5` produces a visible, measurable trapezoid; `clip_polygon_to_image` matches a reference implementation on random convex polygons and returns 3/4/5/6-vertex results where geometry demands |
| **`test_annotation_geometry.py`** | **the Revision 3 core (issue 8 A–D).** (A) *semantic independence*: two samples with identical `text/style/layout` streams and different `defects` streams — one clean, one with the outer dot column removed — have **bit-identical `nominal_quad` for every character**, while their dot lists differ. (B) *ownership*: `Layout` exposes exactly one geometry path per object; a namespace scan asserts no pipeline function takes a bare quad collection; mutating `chars[i].geometry` is observable everywhere the geometry is read. (C) *transform consistency*: apply a known `H` to the layout, **independently** compute `H · nominal_corner` for each control point in a separate expression, and assert `transformed_quad` matches within 1e-4 — this does **not** rebuild a polygon from transformed dots and check containment. (D) *deform consistency*: push the nominal control points through the same `DeformField` by hand and assert the recovered quad contains them and matches the minAreaRect of them exactly. Also: `run_ink`/`run_image`/`defects.apply` signatures contain no `Layout` |
| **`test_visibility.py`** | **issue 4/8-E.** For a code deliberately placed across each of the left, right, top and bottom boundaries and each of the four corners: `visible_polygon` vertex counts are correct (including 5- and 6-gon cases), `visible_polygon ⊆ image rect`, `visibility_ratio` matches a Monte-Carlo area estimate within 1 %, ratio 0 objects are absent from `character_annotations`, `0 < r < min_visibility_char` objects appear only in `dropped_annotations`, `r >= threshold` objects are exported, `bbox` is inside the image, and `polygon` is **not** clipped (negative coordinates survive to the JSON). Line and code thresholds are exercised independently of the character threshold |
| **`test_rng_streams.py`** | **issue 6/8-F.** Same `(project, base_seed, index)` → identical bytes; different `index` → different sample; burning draws on `rng_layout` leaves the chosen background file, JPEG quality, noise field and defect selection bit-identical (and symmetrically for each other stream); adding a new entry to `STREAM_IDS` does not change existing streams; 1-worker and 4-worker runs produce identical datasets |
| **`test_mixed_dims.py`** | **issue 7/8-G.** One code containing `A` (7×5), `-` (1×5), `:` (3×1) and a synthetic `X_custom` (9×4) passes end-to-end: correct dot counts per character, correct advances, correct baseline placement, nozzle band crosses all four, homography + deformation applied, annotations produced, and all five exporters write valid files. A grep-style assertion additionally fails the suite if the literals `rows=7`/`cols=5` appear outside `data/`, tests, and default-library construction |
| **`test_alignment.py`** | for 50 random seeds, *with `char_pad=0`*: (a) every **surviving** dot of char *i* lies inside char *i*'s final `polygon` (the converse — polygon ⊆ dots — is deliberately **not** asserted, since a defective character's box is legitimately larger than its ink); (b) `polygon[0]` is the corner nearest the deformed original top-left, including under flips; (c) the sweep covers the high-frequency end of `wave_length` (λ ≈ character width) where fixed-rate edge densification would fail; (d) alignment still holds after placement, i.e. with `M_total` in the chain |
| `test_determinism.py` | same seed → byte-identical PNG and identical JSON; worker count doesn't change output; `images` mode is stable across shuffled directory listings |
| `test_export.py` | per-policy, one case each: YOLO detect values in `[0,1]` and derived from clipped geometry; **YOLO-OBB emits the unclipped quad when fully visible, a min-area rect of the visible polygon under the default partial policy, and nothing under `reject`** — and never a per-corner-clamped quad (asserted by comparing against the clamped result and requiring inequality on a partially-visible case); COCO segmentation accepts a 5- and 6-vertex ring and validates in `pycocotools` if available; VOC boxes are integral, in-frame, and `truncated` is set for partial objects; OCR skips lines below `ocr_min_line_visibility` and emits crop count == accepted line count; class IDs match the library, not sorted order; `Sample.load` round-trips; `export_report.json` counts reconcile with the internal JSON |
| `test_headless.py` | `dotcode.cli` imports with PySide6 blocked |

Target: core ≥80% line coverage. GUI is smoke-tested only (constructs each tab with a default
project under `QT_QPA_PLATFORM=offscreen`).

---

## Phase 11 — Build order

**Phase 0 — Scaffold.** `pyproject.toml`, package skeleton, pytest wired, `dotcode --help` runs.
✅ when `pip install -e .` and `pytest` both succeed on an empty suite.

**Phase 1 — Characters & rendering.** `models.py`, `migrate.py`, `rng.py`, `library.py`, `dots.py`,
`render.py`, plus a hand-authored `data/characters/default.json` covering 0–9, a–z, A–Z, `:`, `-`.
**In the §0 convention: `rows=7, cols=5` for letters and digits; `rows=1, cols=5` for `-`;
`rows=3, cols=1` for `:`.** Transcribe the matrices only after this convention is settled in
writing. `rng.py` lands here so every later stage takes named streams from day one — retrofitting
stream isolation after the pipeline exists means re-threading every signature.
✅ `dotcode preview --char A` writes a recognizable dotted "A" that is taller than it is wide;
`test_rng_streams.py`'s reproducibility and isolation cases pass on the two stages that exist.

**Phase 2 — Layout, nominal geometry, annotations.** `layout.py`, `polygons.py`, `annotate.py`,
`geometry.py` (incl. `clip_polygon_to_image`), minimal `pipeline.py` (no defects/transform/bg).
**This phase establishes the annotation model before anything can degrade it:**

- `CharInstance` / `CharacterGeometry` ownership, with `Layout` as the only container;
- `nominal_quad` construction (pre-defect, from the full dot set) for chars, lines and code;
- `transformed_quad` initialised and the transform contract fixed;
- corner identity (`corner_ids`) and `canonicalise_quad`;
- the §4.0 coordinate-frame ledger, written down before Phase 4 composes transforms.

✅ `dotcode preview` renders `ABC-12345` over two lines and emits a v3 JSON whose char boxes land on
the characters; `test_annotation_geometry.py` cases (B) and the trivial half of (C) are green;
`test_mixed_dims.py` passes up to the annotation stage.

**Phase 3 — Defects.** `defects.py`. ✅ percent/count modes verified (whole-code denominator);
nozzle band verified to cross characters of differing row counts; **`test_annotation_geometry.py`
case (A) green — printing defects do not mutate nominal semantic geometry**, proven with identical
non-defect streams and a bit-comparison of every `nominal_quad`; fully-erased characters are still
annotated and reported.

**Phase 4 — Geometry.** `transform.py` (homography + arc/wave/elastic), adaptive quad
densification, single-call `apply_h` / `deform`. ✅ **`test_annotation_geometry.py` cases (C) and
(D) green — the same transform chain demonstrably reaches dots and semantic geometry**, verified
against independently transformed control points, not by dot-containment; `test_alignment.py` and
`test_geometry.py` green.

**Phase 5 — Background, placement & augmentation.** `background.py`, `augment.py` (`run_ink` and
`run_image`), `annotate.resolve_visibility`. ✅ full-pipeline sample looks like a photo of a printed
code; a `metal` light-ink sample dilates in the correct direction; **`test_visibility.py` green for
all four boundaries and all four corners** — clipping, visibility ratios and export decisions
correct with placement in the chain; `test_alignment.py` still green after placement.

**Phase 6 — Export.** All five exporters + train/val split + `Sample.load` + `export_report.json`.
✅ **each format demonstrably follows its documented partial-visibility policy** (`test_export.py`,
including the assertion that YOLO-OBB never emits a per-corner-clamped quad); a 20-image dataset
exports to YOLO and COCO and re-exports from disk without regenerating.

**Phase 7 — GUI.** `preview_worker.py` first, then tabs in order 1 → 2 → 3 → 4, sharing
`widgets/preview.py`. ✅ a dataset can be produced end-to-end without touching the CLI; Tab 3's 3×3
grid stays interactive while re-rendering; Tab 2's overlay visibly shows boxes holding still as
defects increase.

**Phase 8 — Polish.** Presets shipped in `data/presets/` (e.g. `expiry_date_carton.dcgen.json`),
README with screenshots, batch multiprocessing tuning, `dotcode lib` editing commands.

Phases 1–6 are the product; 7 is the interface; each phase ends with its tests green before the
next starts.

---

## Phase 12 — Risks / notes for whoever implements this

1. **Placement transform forgotten on polygons** — the most likely source of silently wrong labels.
   `background.compose` returns `M_total` (which already folds in the ink-canvas origin offset,
   §4.0) for exactly this reason; it is not optional and `test_alignment.py` runs *after* placement.
2. **Reflex to "tighten the box to the ink."** It is the intuitive thing to do and it is wrong here
   (issue 1). Nominal geometry is frozen before defects and is never recomputed from surviving dots
   or from pixels. Anyone who "fixes" a loose-looking box on a degraded character has reintroduced
   the Revision 2 bug; `test_annotation_geometry.py` case (A) is the tripwire.
3. **Clipping is polygon intersection, not coordinate clamping.** `np.clip` on a rotated quad's
   corners produces a plausible-looking, geometrically meaningless shape. Only
   `clip_polygon_to_image` exists, and the OBB exporter's policy test compares against the clamped
   result to prove they differ.
4. **Two geometry copies.** The moment someone adds a `quads` local "just for this stage", the
   divergence bug is back. `Layout` is the container; stages take and return it.
5. **Dot radius under perspective** — an isotropic radius scale will look wrong at high perspective.
   Use the SVD path from §4.4 from the start; retrofitting it means redoing `render.rasterize`'s
   ellipse call anyway.
6. **SSAA memory** — a 640×480 canvas at SSAA 4 is ~20 MB per float32 layer per worker; **at SSAA 8
   it is ~78 MB** (5120×3840×4 B). That is the reason for the SSAA≤4 batch cap, and it must be
   multiplied by worker count when sizing a batch run.
7. **Character library authoring is the real bootstrap cost** — 64 matrices by hand. Do it once as
   JSON in Phase 1, *after* the rows×cols convention in §0 is settled, and make Tab 1 good enough
   that fixing them is pleasant rather than doing it perfectly up front.
8. **`percent` vs `count` defect modes** must resolve against the *total* dot count of the whole
   code, not per character, or short codes get disproportionately destroyed. Asserted in
   `test_defects.py`, not merely documented here.
9. **Corner identity is load-bearing, not cosmetic.** `cv2.minAreaRect` will happily return a quad
   whose first point is the bottom-right; nothing downstream will complain, and the OCR dataset will
   contain a silent minority of upside-down crops. `canonicalise_quad` (§4.5) is the only path to a
   quad.
10. **RNG stream ids are append-only.** Renumbering `STREAM_IDS` silently changes every previously
    generated dataset while every test still passes. Treat it exactly like `class_id`.
11. **Visibility thresholds change dataset composition, not just labels.** Raising
    `min_visibility_char` from 0.30 to 0.60 removes real objects from images that still contain
    them, which teaches the detector that edge objects are background. `export_report.json` exists
    so this is measured rather than assumed.
12. **GUI preview cost.** Nine full samples per keystroke-debounce is the one place the GUI can be
    made unusable by an otherwise-correct implementation. The shared coalescing worker (§9) is part
    of Phase 7's definition of done, not a later optimisation.

---

## Phase 13 — Revision 3 Changes

| Issue | Sections Changed | Final Decision |
|---|---|---|
| 1. Nominal vs visible geometry | §0 (new decision rows), §2.4, §2.7, §3, §4.3, §4.6, §4.8, §5, §6, §7, §10, §11 (Ph. 2–3), §12.2 | `nominal_quad` is built in `lay_out` from the **pre-defect** dot set and frozen. `transformed_quad` carries it through H/deform/placement. `visible_polygon`/`visible_bbox`/`visibility_ratio` are computed at annotation time for clipping and diagnostics only. Defects, ink morphology, bleed, fragmentation and all camera effects are structurally denied access to geometry (no `Layout` in their signatures). Semantic boxes are never rebuilt from surviving dots or from pixels. |
| 2. Single-source-of-truth geometry | §0, §3, §4.2–§4.5, §6, §10, §12.4 | Option B, strengthened: `CharInstance.geometry: CharacterGeometry` is the only owner; `LineInstance`/`CodeInstance` use the parallel `GroupGeometry`; a `Layout` dataclass is the single container threaded through the pipeline. `CharInstance.quad`, `corner_ids` as a loose field, and the `quads`/`cids` lists are deleted. `apply_h`/`deform` take the whole `Layout` so dots and geometry cannot receive different transforms. |
| 3. Clipping model | §0, §3, §4.10, §5, §7, §10 (`test_geometry.py`, `test_visibility.py`), §12.3 | Three distinct, differently-named representations: `polygon` (= `transformed_quad`, exactly 4 points, **never clipped**, may leave the frame), `visible_polygon` (Sutherland–Hodgman intersection, **variable** vertex count, may be `None`), `bbox` (axis-aligned, from the visible polygon, in-frame). One clipping function, `clip_polygon_to_image`. Per-corner clamping is banned and the ban is tested. |
| 4. Visibility ratio replaces centre-inside | §0, §2.7, §4.10, §5, §7, §10, §11 (Ph. 5), §12.11 | `visibility_ratio = area(visible)/area(transformed)`. `AnnotationSpec.min_visibility_char = 0.30` (line 0.50, code 0.10), all configurable. `r == 0` → absent; `0 < r < threshold` → `dropped_annotations` only; `r >= threshold` → eligible. Lines and code get their own thresholds and their own `exported` flag; a partially visible line never suppresses a character that passes its own threshold. The polygon-centre rule is deleted. |
| 5. Exporter geometry policies | §2.7, §7 (policy table), §10 (`test_export.py`) | YOLO detect → clipped `bbox`, normalise after clipping. YOLO-OBB → unclipped quad when fully visible; when partial, `obb_partial_policy` = `min_area_rect` (default; canonicalised min-area rect of the visible polygon, with a 1 px out-of-frame post-check that skips rather than clamps) or `reject`. COCO → `bbox` + variable-length `segmentation` from the visible polygon. VOC → integral in-frame `bbox` with `truncated`. OCR → line accepted only at `ocr_min_line_visibility ≥ 0.98` with every character at `≥ 0.90`; rectification always uses the intended line quad. Every exporter gets `AnnotationSpec` and writes an `export_report.json`. |
| 6. Isolated RNG streams | §0, §1 (`core/rng.py`), §4.1–§4.9, §5 (`generation_parameters`), §6, §10 (`test_rng_streams.py`), §11 (Ph. 1), §12.10 | Ten named streams derived as `default_rng(SeedSequence([base_seed, sample_index, stream_id]))` with an **append-only** `STREAM_IDS` map — explicit ids rather than `spawn()` position, so inserting a stream never perturbs existing ones. Split uses `SeedSequence([split_seed])` at dataset level. Every stage signature names the streams it consumes; no function takes a bare `rng`. Isolation, reproducibility and worker-count independence each have a test. |
| 7. Mixed matrix dimensions | §0 (invariant), §2.1, §2.3 (`baseline_mode`), §2.4, §4.1, §9 (Tab 1), §10 (`test_mixed_dims.py`), §11 (Ph. 2) | Stated as an architecture invariant: *no core algorithm may assume a fixed row count, fixed column count, or global character matrix dimensions.* `baseline_mode` makes cross-row-count baseline placement explicit instead of accidental. An end-to-end test uses `A` 7×5, `-` 1×5, `:` 3×1 and `X_custom` 9×4 in one code through rendering, advance, spacing, baseline, nozzle band, transform, annotation and all five exporters. |
| 8. Annotation-correctness tests | §10 (three new files, three rewritten rows) | `test_annotation_geometry.py` (A semantic independence via bit-identical `nominal_quad` under differing defect streams; B ownership via namespace scan; C transform consistency against **independently** transformed control points, explicitly not dot-containment; D deformation consistency against the same field), `test_visibility.py` (E, all four edges + four corners), `test_rng_streams.py` (F), `test_mixed_dims.py` (G). `test_alignment.py` keeps dots-inside-polygon but drops the converse, which is no longer true by design. |
| 9. Ink-domain augmentation semantics | §0, §2.5, §4.8, §12.2 | Invariant stated verbatim and enforced structurally: `run_ink`/`run_image` take arrays and return arrays, with no `Layout` in scope, so no semantic box can be redrawn after a pixel operation. Dot-survival counts remain as vector-domain diagnostics and are explicitly not a label source. |
| 10. Line and code geometry | §3 (`GroupGeometry`), §4.3, §4.10, §5, §7 | Line nominal geometry = oriented box over its characters' **nominal** quads; code nominal geometry = oriented box over the line nominal quads. Both are built pre-defect, transformed through the identical chain, clipped by the same function, and filtered by their own visibility thresholds. Neither ever reads a dot, surviving or otherwise. |
| 11. Build order | §11 (Phases 1–6) | `rng.py` moves into Phase 1. Phase 2 is renamed and now establishes geometry ownership, nominal geometry, transformed geometry, corner identity and the frame ledger before defects exist. Phases 3/4/5/6 each carry an explicit proof obligation: defects don't mutate nominal geometry; one transform chain reaches dots and geometry; visibility/clipping correct at every boundary and corner; each exporter follows its documented partial-visibility policy. |
| 12. Contradiction audit | throughout | Removed: "boxes stay tight around surviving dots" (§4.3 and Phase 3), "polygon built after defects is the semantic annotation" (§6 order), "polygons are always 4 points **and** clipped to the image" (§5 rules), "a char is emitted only if its polygon centre is inside the image" and "only if ≥1 dot survives" (§5), "one `Generator` per sample threaded down the pipeline" (§0 and §6). Annotation JSON bumped to `version: 3` and `Project.version` to 3 with a `_v2_to_v3` migration so the removed semantics cannot be read back in silently. |

---

## Phase 14 — Final Architecture Audit

Checked pairwise for consistency: Decisions ↔ data models ↔ runtime types ↔ coordinate frames ↔
nominal/visible geometry ↔ defects ↔ transform ↔ rasterisation ↔ augmentation ↔ background
composition ↔ annotation schema ↔ pipeline ↔ exporters ↔ CLI ↔ GUI ↔ tests ↔ build phases ↔ risks.

**BLOCKER:** none.

**MAJOR:** none.

**MINOR** (accepted, documented, not blocking):

1. **Deformed quads are an approximation.** A non-projective deformation genuinely curves the
   nominal region; the 4-point contract is preserved by min-area-rect over adaptively densified
   edges (§4.5). At extreme `elastic_alpha` the recovered quad is slightly loose. Accepted: the
   4-point contract is what YOLO-OBB and the OCR rectifier require, the looseness is bounded by the
   densification rate, and `test_alignment.py` sweeps the failure-prone high-frequency regime.
2. **`nominal_quad` includes per-dot style jitter.** It is built from the pre-defect dot set, so it
   reflects sampled dot sizes and pitch jitter rather than the ideal lattice. This is intentional —
   the box hugs the *intended print*, and stream isolation (§4.9) guarantees it is invariant to
   every defect and downstream change, which is what the correctness tests actually require.
3. **YOLO-OBB `min_area_rect` policy is not area-exact.** The min-area rect of a clipped polygon can
   be slightly larger than the visible region and, for pathological slivers, can poke outside the
   frame; the exporter's 1 px post-check skips such objects rather than clamping. Users who want
   strictness set `obb_partial_policy = "reject"`.
4. **`ocr_min_line_visibility = 0.98` is close to "reject partial lines".** That is deliberate for
   label correctness, and the knob exists for anyone who disagrees.
5. **Fully-erased characters are still labelled.** A character whose every dot was removed keeps its
   semantic box. This follows directly from issue 1's semantics and is recorded in
   `fully_erased_chars` so it can be filtered downstream, but a consumer expecting "every box
   contains ink" will need that filter.
6. **`baseline_mode` is a new field not present in the draft.** It was required to make the
   mixed-row-count invariant well-defined rather than emergent; it is additive and defaulted.

PLAN READY FOR IMPLEMENTATION