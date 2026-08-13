"""Pydantic data model for the dot-code synthetic dataset generator.

Single source of truth for every persisted schema (§2 of plan.md). All models are
``extra="forbid"`` so that a project file that no longer matches the current schema fails
loudly instead of silently dropping fields (see ``core/migrate.py`` for the upgrade path).

Matrix convention (see plan.md §0): every matrix is described ``rows x cols``
(height x width). Nothing in this module or downstream may assume a fixed or globally
uniform ``rows``/``cols`` -- each :class:`CharTemplate` carries its own.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "Range",
    "IntRange",
    "CharTemplate",
    "CharacterLibrary",
    "RenderStyle",
    "PartialRenderStyle",
    "SlotSpec",
    "LineSpec",
    "LayoutSpec",
    "MissingDotSpec",
    "AbnormalSizeSpec",
    "NozzleSpec",
    "DefectSpec",
    "GeometricSpec",
    "DeformSpec",
    "InkAugProbs",
    "ImageAugProbs",
    "InkAugSpec",
    "ImageAugSpec",
    "BackgroundSpec",
    "OutputSpec",
    "AnnotationSpec",
    "Project",
    "default_project",
]


def _sample_uniform_or_normal(
    lo: float, hi: float, dist: Literal["uniform", "normal"], rng: np.random.Generator
) -> float:
    """Draw one value from ``[lo, hi]`` per ``dist``.

    ``min == max`` is always deterministic, regardless of ``dist``. ``"normal"`` truncates
    a normal distribution (mean at the range midpoint, std = range/6, i.e. +-3 sigma spans
    the range) at ``[lo, hi]`` by rejection sampling, falling back to a clip after a bounded
    number of attempts so this can never loop forever.
    """
    if lo == hi:
        return float(lo)
    if dist == "uniform":
        return float(rng.uniform(lo, hi))
    mean = (lo + hi) / 2.0
    std = (hi - lo) / 6.0
    for _ in range(32):
        value = rng.normal(mean, std)
        if lo <= value <= hi:
            return float(value)
    return float(np.clip(rng.normal(mean, std), lo, hi))


class Range(BaseModel):
    """Inclusive float range. ``min == max`` means deterministic."""

    model_config = ConfigDict(extra="forbid")

    min: float
    max: float
    dist: Literal["uniform", "normal"] = "uniform"

    @model_validator(mode="after")
    def _check_bounds(self) -> "Range":
        if self.min > self.max:
            raise ValueError(f"Range: min ({self.min}) must be <= max ({self.max})")
        return self

    def sample(self, rng: np.random.Generator) -> float:
        return _sample_uniform_or_normal(self.min, self.max, self.dist, rng)


class IntRange(BaseModel):
    """Inclusive int range. ``min == max`` means deterministic."""

    model_config = ConfigDict(extra="forbid")

    min: int
    max: int

    @model_validator(mode="after")
    def _check_bounds(self) -> "IntRange":
        if self.min > self.max:
            raise ValueError(f"IntRange: min ({self.min}) must be <= max ({self.max})")
        return self

    def sample(self, rng: np.random.Generator) -> int:
        if self.min == self.max:
            return self.min
        return int(rng.integers(self.min, self.max + 1))


# --------------------------------------------------------------------------------------
# 2.1 Character template
# --------------------------------------------------------------------------------------


class CharTemplate(BaseModel):
    """Logical dot matrix for one character. No rendering parameters live here."""

    model_config = ConfigDict(extra="forbid")

    char: str
    class_id: int
    rows: int  # matrix height  (A -> 7,  '-' -> 1,  ':' -> 3)
    cols: int  # matrix width   (A -> 5,  '-' -> 5,  ':' -> 1)
    grid: list[str]  # len == rows, each len == cols, chars "0"/"1"
    advance_cols: float | None = None
    row_offset: float = 0.0
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_grid(self) -> "CharTemplate":
        # M10: rows/cols are redundant with grid; validate, don't trust.
        if len(self.grid) != self.rows:
            raise ValueError(
                f"CharTemplate {self.char!r}: grid has {len(self.grid)} row(s), "
                f"expected rows={self.rows}"
            )
        for r in self.grid:
            if len(r) != self.cols:
                raise ValueError(
                    f"CharTemplate {self.char!r}: grid row {r!r} has length "
                    f"{len(r)}, expected cols={self.cols}"
                )
            if not set(r) <= {"0", "1"}:
                raise ValueError(
                    f"CharTemplate {self.char!r}: grid row {r!r} contains characters "
                    f"other than '0'/'1'"
                )
        return self


class CharacterLibrary(BaseModel):
    """Persisted shape of a character library JSON file.

    ``next_class_id`` monotonically increases; ``class_id`` is never sorted or renumbered
    (see ``core/library.py::add_char``). ``classes.txt`` is a *projection*, never a source
    of truth.
    """

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    name: str = "default"
    next_class_id: int = 0
    templates: dict[str, CharTemplate] = Field(default_factory=dict)


# --------------------------------------------------------------------------------------
# 2.2 Render style
# --------------------------------------------------------------------------------------


class RenderStyle(BaseModel):
    """How a logical matrix becomes dots. ``ssaa`` is NOT here -- see ``OutputSpec``."""

    model_config = ConfigDict(extra="forbid")

    dot_diameter: float = 3.0
    dot_diameter_jitter: Range = Field(default_factory=lambda: Range(min=0.85, max=1.15))
    pitch_x: float = 5.0
    pitch_y: float = 5.0
    pitch_jitter_x: Range = Field(default_factory=lambda: Range(min=-0.4, max=0.4))
    pitch_jitter_y: Range = Field(default_factory=lambda: Range(min=-0.4, max=0.4))
    dot_aspect: Range = Field(default_factory=lambda: Range(min=1.0, max=1.0))
    dot_angle: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    dot_alpha_jitter: Range = Field(default_factory=lambda: Range(min=0.9, max=1.0))
    ink_gray_jitter: Range = Field(default_factory=lambda: Range(min=0.95, max=1.05))

    def merge(self, partial: "PartialRenderStyle | None") -> "RenderStyle":
        """Field-level replacement merge (M5): a whole field is overridden, never a
        sub-field like ``Range.min``. Returns a new ``RenderStyle``; does not mutate self.
        """
        if partial is None:
            return self
        data = self.model_dump()
        data.update(partial.model_dump(exclude_none=True))
        return RenderStyle.model_validate(data)


class PartialRenderStyle(BaseModel):
    """Every field optional; merged over ``RenderStyle`` (M5)."""

    model_config = ConfigDict(extra="forbid")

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


# --------------------------------------------------------------------------------------
# 2.3 Layout
# --------------------------------------------------------------------------------------


class SlotSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["fixed", "random"]
    value: str = ""
    charset: str = ""
    weights: dict[str, float] | None = None


class LineSpec(BaseModel):
    """Discriminated on ``source``; the other field is forbidden (C6)."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["pattern", "slots"]
    pattern: str | None = None
    slots: list[SlotSpec] | None = None
    pattern_hint: str | None = None
    align: Literal["left", "center", "right"] = "left"

    @model_validator(mode="after")
    def _one_source(self) -> "LineSpec":
        if self.source == "pattern":
            if self.pattern is None or self.slots is not None:
                raise ValueError(
                    "LineSpec(source='pattern') requires 'pattern' and forbids 'slots'"
                )
        else:
            if self.slots is None or self.pattern is not None:
                raise ValueError(
                    "LineSpec(source='slots') requires 'slots' and forbids 'pattern'"
                )
        return self


class LayoutSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lines: list[LineSpec] = Field(default_factory=list)
    char_spacing: float = 1.0
    char_spacing_jitter: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    line_spacing: float = 20.0
    line_spacing_jitter: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    char_baseline_jitter: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    char_rotation_jitter: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    baseline_mode: Literal["top", "center"] = "center"


# --------------------------------------------------------------------------------------
# 2.4 Defects
# --------------------------------------------------------------------------------------


class MissingDotSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    mode: Literal["count", "percent"] = "percent"
    count: IntRange = Field(default_factory=lambda: IntRange(min=0, max=3))
    percent: Range = Field(default_factory=lambda: Range(min=0, max=5))
    clustering: float = 0.0


class AbnormalSizeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    mode: Literal["count", "percent"] = "percent"
    count: IntRange = Field(default_factory=lambda: IntRange(min=0, max=3))
    percent: Range = Field(default_factory=lambda: Range(min=0, max=5))
    enlarge_prob: float = 0.5
    enlarge_factor: Range = Field(default_factory=lambda: Range(min=1.3, max=2.0))
    shrink_factor: Range = Field(default_factory=lambda: Range(min=0.4, max=0.7))


class NozzleSpec(BaseModel):
    """A physical print-head band, NOT a matrix row (C2)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    band_prob: float = 0.0
    band_count: IntRange = Field(default_factory=lambda: IntRange(min=1, max=1))
    band_half_height: Range = Field(default_factory=lambda: Range(min=1.5, max=4.0))
    band_alpha: Range = Field(default_factory=lambda: Range(min=0.2, max=0.6))
    band_scale: Range = Field(default_factory=lambda: Range(min=0.5, max=0.85))
    blocked_prob: float = 0.0


class DefectSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    missing: MissingDotSpec = Field(default_factory=MissingDotSpec)
    abnormal: AbnormalSizeSpec = Field(default_factory=AbnormalSizeSpec)
    nozzle: NozzleSpec = Field(default_factory=NozzleSpec)
    displacement: Range = Field(default_factory=lambda: Range(min=0, max=0))


# --------------------------------------------------------------------------------------
# 2.5 Transform / augmentation
# --------------------------------------------------------------------------------------


class GeometricSpec(BaseModel):
    """No translation, no uniform scale (C3) -- placement (``BackgroundSpec``) owns those."""

    model_config = ConfigDict(extra="forbid")

    rotation: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    aspect: Range = Field(default_factory=lambda: Range(min=1.0, max=1.0))
    shear_x: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    shear_y: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    perspective: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    flip_h_prob: float = 0.0
    flip_v_prob: float = 0.0


class DeformSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arc: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    wave_amplitude: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    wave_length: Range = Field(default_factory=lambda: Range(min=50.0, max=50.0))
    wave_phase: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    elastic_alpha: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    elastic_sigma: Range = Field(default_factory=lambda: Range(min=10.0, max=10.0))
    inherit_background_arc: bool = True


class InkAugProbs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dilate: float = 0.0
    erode: float = 0.0
    bleed: float = 0.0
    fragment: float = 0.0


class ImageAugProbs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gaussian_blur: float = 0.0
    motion_blur: float = 0.0
    defocus: float = 0.0
    gauss_noise: float = 0.0
    poisson_noise: float = 0.0
    exposure: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    gamma: float = 0.0
    illumination: float = 0.0
    shadow: float = 0.0
    color_shift: float = 0.0
    jpeg: float = 0.0


class InkAugSpec(BaseModel):
    """Runs on the float alpha map, BEFORE compositing (C7)."""

    model_config = ConfigDict(extra="forbid")

    dilate: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    erode: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    bleed: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    fragment_strength: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    each_prob: InkAugProbs = Field(default_factory=InkAugProbs)


class ImageAugSpec(BaseModel):
    """Camera / channel effects, AFTER compositing."""

    model_config = ConfigDict(extra="forbid")

    gaussian_blur: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    motion_blur_len: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    motion_blur_angle: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    defocus_radius: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    gauss_noise_sigma: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    poisson_scale: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    exposure: Range = Field(default_factory=lambda: Range(min=1.0, max=1.0))
    brightness: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    contrast: Range = Field(default_factory=lambda: Range(min=1.0, max=1.0))
    gamma: Range = Field(default_factory=lambda: Range(min=1.0, max=1.0))
    illumination_gradient: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    shadow_strength: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    color_shift: Range = Field(default_factory=lambda: Range(min=0.0, max=0.0))
    jpeg_quality: IntRange = Field(default_factory=lambda: IntRange(min=90, max=95))
    each_prob: ImageAugProbs = Field(default_factory=ImageAugProbs)


# --------------------------------------------------------------------------------------
# 2.6 Background & output
# --------------------------------------------------------------------------------------


class BackgroundSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["solid", "synthetic", "images"] = "synthetic"
    material: Literal["carton", "paper", "plastic", "metal"] = "carton"
    solid_gray: Range = Field(default_factory=lambda: Range(min=200.0, max=220.0))
    image_dir: str | None = None
    arc_hint: Range | None = None
    out_size: tuple[int, int] = (640, 480)
    code_scale: Range = Field(default_factory=lambda: Range(min=0.5, max=0.7))
    code_pos_x: Range = Field(default_factory=lambda: Range(min=0.4, max=0.6))
    code_pos_y: Range = Field(default_factory=lambda: Range(min=0.4, max=0.6))
    allow_offscreen: bool = True
    ink_gray: Range = Field(default_factory=lambda: Range(min=0.0, max=30.0))
    ink_opacity: Range = Field(default_factory=lambda: Range(min=0.85, max=1.0))
    ink_polarity: Literal["auto", "dark", "light"] = "auto"
    blend: Literal["normal", "multiply"] = "multiply"
    min_contrast: float = 0.15


class OutputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    out_dir: str = "output"
    count: int = 10
    base_seed: int = 0
    ssaa: int = 4  # M4 -- canvas property, moved here from RenderStyle
    preview_ssaa: int = 2  # GUI-only; batch never reads it
    image_format: Literal["jpg", "png"] = "jpg"
    jpeg_quality: int = 92
    val_ratio: float = 0.0
    split_seed: int = 12345
    save_internal_json: bool = True
    exporters: list[Literal["yolo", "yolo_obb", "coco", "voc", "ocr"]] = Field(
        default_factory=list
    )


# --------------------------------------------------------------------------------------
# 2.7 Annotation policy
# --------------------------------------------------------------------------------------


class AnnotationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    char_pad: float = 1.0
    line_pad: float = 1.0
    code_pad: float = 2.0

    min_visibility_char: float = 0.30
    min_visibility_line: float = 0.50
    min_visibility_code: float = 0.10

    obb_partial_policy: Literal["reject", "min_area_rect"] = "min_area_rect"
    ocr_min_line_visibility: float = 0.98
    ocr_min_char_visibility: float = 0.90

    record_dropped: bool = True
    record_visible_dot_counts: bool = True


# --------------------------------------------------------------------------------------
# 2.8 Project file
# --------------------------------------------------------------------------------------


class Project(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 3
    library_path: str = "data/characters/default.json"
    style: RenderStyle = Field(default_factory=RenderStyle)
    style_overrides: dict[str, PartialRenderStyle] = Field(default_factory=dict)
    layout: LayoutSpec = Field(default_factory=LayoutSpec)
    defects: DefectSpec = Field(default_factory=DefectSpec)
    geometric: GeometricSpec = Field(default_factory=GeometricSpec)
    deform: DeformSpec = Field(default_factory=DeformSpec)
    ink_aug: InkAugSpec = Field(default_factory=InkAugSpec)
    image_aug: ImageAugSpec = Field(default_factory=ImageAugSpec)
    background: BackgroundSpec = Field(default_factory=BackgroundSpec)
    annotation: AnnotationSpec = Field(default_factory=AnnotationSpec)
    output: OutputSpec = Field(default_factory=OutputSpec)

    @model_validator(mode="after")
    def _flip_vs_ocr(self) -> "Project":  # G4
        flips = self.geometric.flip_h_prob + self.geometric.flip_v_prob
        if flips > 0 and "ocr" in self.output.exporters:
            raise ValueError(
                "flips produce mirrored glyphs; code_text labels would be wrong. "
                "Disable flips or drop the 'ocr' exporter."
            )
        return self

    @model_validator(mode="after")
    def _visibility_sanity(self) -> "Project":
        a = self.annotation
        if not (0.0 < a.min_visibility_char <= 1.0):
            raise ValueError("annotation.min_visibility_char must be in (0.0, 1.0]")
        if a.ocr_min_char_visibility < a.min_visibility_char:
            raise ValueError(
                "OCR crops cannot require less character visibility than detection "
                "labels do (annotation.ocr_min_char_visibility < "
                "annotation.min_visibility_char)"
            )
        return self


def default_project() -> Project:
    """A Project that constructs cleanly and is convenient for tests / bootstrap.

    Not a design recommendation for a shipped dataset -- just sane, fully-specified
    defaults so ``Project()`` (indirectly) always has at least one line to render.
    """
    return Project(
        layout=LayoutSpec(
            lines=[LineSpec(source="pattern", pattern="ABC-1234")],
        ),
    )
