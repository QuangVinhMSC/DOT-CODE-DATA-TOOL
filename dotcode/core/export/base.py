"""Exporter ABC, version guard, report counting and train/val split (plan.md §7).

Every exporter is driven by the same three-method interface -- ``begin``/``add``/``finish``
-- and every exporter asserts ``sample.annotation["version"] == 3`` before touching it: a v2
record has no ``visible_polygon`` and its ``polygon`` *was* clipped, so reading one with v3
tooling must fail loudly rather than silently mislabel a dataset.

**Report.** ``finish()`` writes ``export_report.json`` with counts of ``emitted``,
``dropped_visibility`` (rejected by a ``min_visibility_*``/``ocr_min_*`` threshold) and
``policy_rejected`` (rejected by a format-specific policy choice -- e.g. YOLO-OBB's
``reject`` partial policy, or its post-clip corner-tolerance check) objects, so a dataset
that silently lost labels to a threshold is discoverable without re-running anything.

**Train/val split.** The frozen ``Exporter.begin`` signature only carries an
``AnnotationSpec`` (partial-visibility policy), not an ``OutputSpec`` (``val_ratio`` /
``split_seed``). Those live on ``OutputSpec`` and only the batch driver (``pipeline.py``)
knows ``OutputSpec.count`` up front. ``begin`` therefore accepts an *additional,
purely-optional* ``output_spec`` keyword -- callers that only know the frozen 3-argument
form keep working unchanged; callers that want a split (currently ``yolo``/``yolo_obb``)
pass ``output_spec=project.output`` and get ``labels/train/`` + ``labels/val/`` for free.
The split itself is ``default_rng(SeedSequence([split_seed])).permutation(count)``,
computed once from ``OutputSpec.count`` (not from how many samples have actually been
``add()``-ed), so it is worker-count and completion-order independent (plan.md §6).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from ..models import AnnotationSpec, OutputSpec
from ..types import Sample

__all__ = ["Exporter", "assert_v3", "compute_split", "dense_classes_list"]


def assert_v3(sample: Sample) -> dict:
    """Return ``sample.annotation``, after asserting it is a v3 record.

    Every exporter calls this before reading anything -- a v2 record has no
    ``visible_polygon``/``visibility_ratio`` and its ``polygon`` *was* clipped, so v3
    exporters must never silently accept one (plan.md §5).
    """
    ann = sample.annotation
    version = ann.get("version")
    if version != 3:
        raise ValueError(
            "exporters require v3 annotation records (nominal/visible geometry split); "
            f"got version={version!r} for sample index {sample.index}"
        )
    return ann


def compute_split(count: int, val_ratio: float, split_seed: int) -> np.ndarray:
    """``bool`` array of length ``count``, ``True`` == val (plan.md §6).

    ``default_rng(SeedSequence([split_seed])).permutation(count)``, computed once, so the
    assignment depends only on ``(count, val_ratio, split_seed)`` -- never on worker count,
    completion order, or which samples happen to have been exported so far.
    """
    if count <= 0:
        return np.zeros(0, dtype=bool)
    perm = np.random.default_rng(np.random.SeedSequence([split_seed])).permutation(count)
    n_val = int(round(count * val_ratio))
    is_val = np.zeros(count, dtype=bool)
    is_val[perm[:n_val]] = True
    return is_val


def dense_classes_list(classes: dict[int, str]) -> list[str]:
    """Project ``{class_id: char}`` into a dense, gap-filled ``classes.txt`` list.

    Mirrors ``core/library.py::classes_list`` exactly, but exporters only receive the
    ``{class_id: char}`` mapping (the frozen ``Exporter.begin`` signature), not the
    ``CharacterLibrary`` itself. Under the library's append-only, never-renumbered
    invariant, ``max(classes) + 1 == next_class_id`` always holds (there is currently no
    delete path), so this is equivalent to ``classes_list(lib)`` for every reachable state.
    Gaps -- if a character is ever removed in the future -- become ``__unused_N__`` so
    indices never shift (X1).
    """
    if not classes:
        return []
    n = max(classes) + 1
    return [classes.get(i, f"__unused_{i}__") for i in range(n)]


class Exporter(ABC):
    """Shared exporter contract (plan.md §7): ``begin`` -> N x ``add`` -> ``finish``."""

    name: str = "exporter"

    def __init__(self) -> None:
        self.out_dir: Path = Path(".")
        self.classes: dict[int, str] = {}
        self.spec: AnnotationSpec | None = None
        self.output_spec: OutputSpec | None = None
        self.counts: dict[str, int] = {
            "emitted": 0,
            "dropped_visibility": 0,
            "policy_rejected": 0,
        }
        self._is_val: np.ndarray | None = None

    def begin(
        self,
        out_dir: Path,
        classes: dict[int, str],
        spec: AnnotationSpec,
        *,
        output_spec: OutputSpec | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.classes = dict(classes)
        self.spec = spec
        self.output_spec = output_spec
        self.counts = {"emitted": 0, "dropped_visibility": 0, "policy_rejected": 0}
        if output_spec is not None:
            self._is_val = compute_split(
                output_spec.count, output_spec.val_ratio, output_spec.split_seed
            )
        else:
            self._is_val = None

    @abstractmethod
    def add(self, sample: Sample) -> None:
        """Consume one :class:`Sample`, updating ``self.counts`` and writing output."""

    def finish(self) -> None:
        """Default ``finish``: just write the report. Subclasses with a single top-level
        file (e.g. COCO's ``instances.json``) override this and call ``_write_report()``
        after writing it."""
        self._write_report()

    def split_name(self, sample_index: int) -> str | None:
        """``"train"``/``"val"`` for ``sample_index``, or ``None`` when no split is
        configured (``output_spec`` was never passed to :meth:`begin`)."""
        if self._is_val is None:
            return None
        if sample_index < 0 or sample_index >= len(self._is_val):
            return None
        return "val" if self._is_val[sample_index] else "train"

    def _write_report(self) -> None:
        # Namespaced per exporter: OutputSpec.exporters routinely names several formats
        # into one out_dir, and a shared "export_report.json" means only the exporter that
        # happens to finish last leaves a report behind. The report exists so a dataset
        # that silently lost 30% of its labels is discoverable (§7) -- four fifths of that
        # signal vanishing to a filename collision defeats the point.
        path = self.out_dir / f"export_report_{self.name}.json"
        path.write_text(
            json.dumps({"exporter": self.name, "counts": dict(self.counts)}, indent=2)
            + "\n",
            encoding="utf-8",
        )
