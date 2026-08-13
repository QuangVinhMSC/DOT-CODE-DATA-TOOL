"""Tab 4 -- batch generation & export (plan.md §9).

This tab drives :func:`dotcode.core.pipeline.generate_dataset` and nothing else: it owns no
generation logic, it only fills in an ``OutputSpec`` and starts the core.

**Two threads, on purpose.** The batch run gets its *own* ``QThread``, not the shared
preview worker. The preview worker exists to keep the interactive previews responsive by
coalescing and cancelling them; a 100k-sample run is neither coalescable nor interruptible
at cell granularity, and parking it in that queue would block every preview in the
application for the duration. The one thing this tab does put through the shared worker is
the **estimate**, which is exactly five ordinary sample renders and must not write anything.
From that batch ``QThread``, ``generate_dataset`` may itself fan out to a ``ProcessPoolExecutor``
when the GUI-local worker-count spin box is above 1; the shared preview worker used by every
other tab stays single-threaded regardless, so interactive previews are never contended for
CPU by the pool.

**The progress callback runs on the batch thread.** ``generate_dataset`` calls
``progress_cb(written, count)`` from inside its own loop, so it may not touch a widget; it
emits Qt signals instead, which Qt queues to the GUI thread. The live thumbnail is read
from disk on that same batch thread (``cv2.imread`` of the most recently written image) and
throttled, because doing it per sample -- or on the GUI thread -- would make the run's own
I/O the bottleneck and stall the event loop.

**Reports.** Each exporter writes ``export_report_<name>.json`` into ``out_dir`` from
``Exporter._write_report`` (per exporter, not one shared file, so several formats in one
directory do not overwrite each other). Each holds
``{"exporter": ..., "counts": {"emitted", "dropped_visibility", "policy_rejected"}}``, and
that is what the table below the log shows after a run: how many objects each format
emitted, and how many it dropped for falling under a visibility threshold.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import cv2
from pydantic import ValidationError
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dotcode.core.models import CharacterLibrary, OutputSpec, Project
from dotcode.core.pipeline import generate_dataset

from .context import AppContext
from .preview_worker import PreviewCell, PreviewRequest, PreviewResult
from .widgets.forms import ModelForm
from .widgets.preview import OVERLAY_NAMES, PreviewView

__all__ = ["BatchTab"]

_EXPORTER_NAMES: tuple[str, ...] = ("yolo", "yolo_obb", "coco", "voc", "ocr")
_REPORT_COUNT_KEYS: tuple[str, ...] = ("emitted", "dropped_visibility", "policy_rejected")

#: Estimate renders this many samples at the *batch* SSAA through the shared worker.
_ESTIMATE_KEY = "tab4.estimate"
_ESTIMATE_SAMPLES = 5

#: Minimum wall time between two live-thumbnail reads, in seconds. A 100k run must not pay
#: an imread per sample just to animate a picture.
_THUMBNAIL_INTERVAL_S = 0.4

#: How long ``shutdown()`` waits for the batch thread after asking it to cancel. Cancellation
#: is checked once per sample, so the bound is "one sample", not "the rest of the run".
_SHUTDOWN_WAIT_MS = 30_000

#: Upper bound for the worker-count spin box. This is a machine-local runtime knob, not a
#: project field -- see the module docstring and _run_group().
_MAX_WORKERS = max(1, os.cpu_count() or 1)


def _format_duration(seconds: float) -> str:
    """``4512.0 -> '1 h 15 m 12 s'`` -- projected wall times are useless in raw seconds."""
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    minutes, sec = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes} m {sec} s"
    return f"{minutes} m {sec} s"


class _BatchRunner(QObject):
    """Lives on the batch ``QThread``; the only thing that calls ``generate_dataset``.

    It is handed a deep copy of the project and library, so edits made in other tabs while
    a run is in flight cannot change what is being generated.
    """

    progress = Signal(int, int)  # (written, count)
    logged = Signal(str)
    thumbnail = Signal(object, str)  # (BGR ndarray, caption)
    finished = Signal(object)  # generate_dataset's result dict
    failed = Signal(str)

    def __init__(
        self,
        project: Project,
        lib: CharacterLibrary,
        cancel_event: threading.Event,
        workers: int = 1,
    ) -> None:
        super().__init__()
        self._project = project
        self._lib = lib
        self._cancel = cancel_event
        self._workers = workers
        self._last_thumbnail_at = 0.0
        self._out_dir = Path(project.output.out_dir)
        self._ext = project.output.image_format

    def run(self) -> None:
        started = time.perf_counter()
        try:
            result = generate_dataset(
                self._project,
                self._lib,
                progress_cb=self._on_progress,
                workers=self._workers,
                cancel_cb=self._cancel.is_set,
            )
        except Exception as exc:  # a failed run reports, it does not take the GUI down
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        elapsed = time.perf_counter() - started
        written = int(result.get("count", 0))
        if written:
            # The throttle may have skipped the final sample; always show what was last written.
            self._emit_thumbnail(written - 1)
        self.logged.emit(f"finished {written} sample(s) in {_format_duration(elapsed)}")
        self.finished.emit(result)

    # -- batch thread only -----------------------------------------------------------------

    def _on_progress(self, written: int, count: int) -> None:
        """Called by ``generate_dataset`` on this thread -- signals only, never widgets."""
        self.progress.emit(written, count)
        now = time.monotonic()
        if now - self._last_thumbnail_at >= _THUMBNAIL_INTERVAL_S:
            self._last_thumbnail_at = now
            self._emit_thumbnail(written - 1)

    def _emit_thumbnail(self, index: int) -> None:
        if index < 0:
            return
        path = self._out_dir / "images" / f"{index:06d}.{self._ext}"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            self.thumbnail.emit(image, path.name)


class BatchTab(QWidget):
    """Output/exporter/split settings plus the run, progress, log, thumbnail and report."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ctx = ctx
        self._refreshing = False

        self._thread: QThread | None = None
        self._runner: _BatchRunner | None = None
        self._cancel_event: threading.Event | None = None
        self._run_workers = 1

        self._estimate_token = 0
        self._estimate_marks: list[float] = []

        self._exporter_boxes: dict[str, QCheckBox] = {}

        self._build_ui()
        self._ctx.worker.cellReady.connect(self._on_estimate_cell)
        self._ctx.worker.ready.connect(self._on_estimate_done)
        self.refresh_from_project()

    # -- construction --------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)

        left = QWidget(self)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self._output_group())
        left_layout.addWidget(self._exporters_group())
        left_layout.addWidget(self._split_group())
        left_layout.addWidget(self._run_group())
        left_layout.addStretch(1)

        self._status = QLabel(self)
        self._status.setWordWrap(True)
        self._status.setStyleSheet("color: #d05050;")
        left_layout.addWidget(self._status)
        left.setMinimumWidth(380)

        root.addWidget(left, 0)
        root.addWidget(self._right_pane(), 1)

    def _output_group(self) -> QWidget:
        box = QGroupBox("Output", self)
        layout = QVBoxLayout(box)

        # val_ratio/split_seed get their own group below; everything else in OutputSpec is
        # a plain scalar the generic form renders correctly. `exporters` is a list, which
        # ModelForm skips by design -- the checkbox row owns it.
        self._form = ModelForm(
            self._ctx.project.output,
            exclude=frozenset({"val_ratio", "split_seed"}),
            labels={
                "ssaa": "SSAA (batch)",
                "preview_ssaa": "SSAA (preview only)",
                "out_dir": "Out dir",
                "jpeg_quality": "JPEG quality",
            },
            parent=box,
        )
        self._form.changed.connect(self._on_settings_changed)
        layout.addWidget(self._form)

        browse = QPushButton("Choose output folder...", box)
        browse.clicked.connect(self._on_browse_out_dir)
        layout.addWidget(browse)
        return box

    def _exporters_group(self) -> QWidget:
        box = QGroupBox("Exporters", self)
        layout = QHBoxLayout(box)
        for name in _EXPORTER_NAMES:
            check = QCheckBox(name, box)
            check.toggled.connect(lambda _on: self._on_settings_changed())
            self._exporter_boxes[name] = check
            layout.addWidget(check)
        layout.addStretch(1)
        return box

    def _split_group(self) -> QWidget:
        box = QGroupBox("Train / val split", self)
        layout = QFormLayout(box)

        self._val_ratio = QDoubleSpinBox(box)
        self._val_ratio.setRange(0.0, 1.0)
        self._val_ratio.setSingleStep(0.05)
        self._val_ratio.setDecimals(3)
        self._val_ratio.valueChanged.connect(lambda _v: self._on_settings_changed())
        layout.addRow("val ratio", self._val_ratio)

        self._split_seed = QSpinBox(box)
        self._split_seed.setRange(0, 2**31 - 1)
        self._split_seed.valueChanged.connect(lambda _v: self._on_settings_changed())
        layout.addRow("split seed", self._split_seed)

        note = QLabel(
            "Both are OutputSpec fields, saved with the project: the assignment depends "
            "only on (count, val_ratio, split_seed), never on worker count or order.",
            box,
        )
        note.setWordWrap(True)
        note.setEnabled(False)
        layout.addRow(note)
        return box

    def _run_group(self) -> QWidget:
        box = QGroupBox("Run", self)
        layout = QVBoxLayout(box)

        workers_row = QFormLayout()
        self._workers_box = QSpinBox(box)
        self._workers_box.setRange(1, _MAX_WORKERS)
        self._workers_box.setValue(1)
        self._workers_box.setToolTip(
            "Process-pool worker count for this run. This is a machine-local runtime "
            "setting, not part of the project -- it is not saved with the project and "
            "does not change the generated dataset (project_hash, images, labels are "
            "identical either way), only how fast it is produced."
        )
        workers_row.addRow("workers (this machine only)", self._workers_box)
        layout.addLayout(workers_row)

        workers_note = QLabel(
            "Output is byte-identical regardless of worker count -- the train/val split "
            "and every sample's pixels depend only on OutputSpec fields, never on how many "
            "processes rendered it. Memory scales with workers × SSAA (roughly 20 MB "
            "per float32 layer per worker at SSAA 4, ~78 MB at SSAA 8).",
            box,
        )
        workers_note.setWordWrap(True)
        workers_note.setEnabled(False)
        layout.addWidget(workers_note)

        buttons = QHBoxLayout()
        self._run_button = QPushButton("Run", box)
        self._run_button.clicked.connect(self._on_run)
        buttons.addWidget(self._run_button)

        self._cancel_button = QPushButton("Cancel", box)
        self._cancel_button.setEnabled(False)
        self._cancel_button.clicked.connect(self._on_cancel)
        buttons.addWidget(self._cancel_button)

        self._estimate_button = QPushButton("Estimate", box)
        self._estimate_button.setToolTip(
            f"Render {_ESTIMATE_SAMPLES} samples at the batch SSAA to time them and "
            "extrapolate. Writes nothing to the output folder."
        )
        self._estimate_button.clicked.connect(self._on_estimate)
        buttons.addWidget(self._estimate_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self._progress = QProgressBar(box)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        layout.addWidget(self._progress)

        self._estimate_label = QLabel(box)
        self._estimate_label.setWordWrap(True)
        layout.addWidget(self._estimate_label)
        return box

    def _right_pane(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Vertical, self)

        top = QWidget(splitter)
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(QLabel("most recent written sample", top))
        self._thumbnail = PreviewView(top)
        # The thumbnail is a written image with no annotation alongside it; overlays would
        # have nothing to draw, so they are off rather than silently inert.
        for name in OVERLAY_NAMES:
            self._thumbnail.set_overlay(name, False)
        top_layout.addWidget(self._thumbnail, 1)
        splitter.addWidget(top)

        middle = QWidget(splitter)
        middle_layout = QVBoxLayout(middle)
        middle_layout.setContentsMargins(0, 0, 0, 0)
        middle_layout.addWidget(QLabel("log", middle))
        self._log = QPlainTextEdit(middle)
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(2000)  # a long run must not grow without bound
        middle_layout.addWidget(self._log, 1)
        splitter.addWidget(middle)

        bottom = QWidget(splitter)
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.addWidget(
            QLabel("export report -- 'dropped visibility' is objects a format refused "
                   "because they fell under a visibility threshold", bottom)
        )
        self._report = QTableWidget(0, 1 + len(_REPORT_COUNT_KEYS), bottom)
        self._report.setHorizontalHeaderLabels(
            ["exporter", *(k.replace("_", " ") for k in _REPORT_COUNT_KEYS)]
        )
        self._report.verticalHeader().setVisible(False)
        bottom_layout.addWidget(self._report, 1)
        splitter.addWidget(bottom)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 2)
        return splitter

    # -- project -> widgets ----------------------------------------------------------------

    def refresh_from_project(self) -> None:
        """Rebuild every control from ``ctx.project`` without emitting ``changed``."""
        output = self._ctx.project.output
        self._refreshing = True
        try:
            self._form.set_value(output)
            for name, check in self._exporter_boxes.items():
                check.blockSignals(True)
                try:
                    check.setChecked(name in output.exporters)
                finally:
                    check.blockSignals(False)
            for widget, value in (
                (self._val_ratio, float(output.val_ratio)),
                (self._split_seed, int(output.split_seed)),
            ):
                widget.blockSignals(True)
                try:
                    widget.setValue(value)
                finally:
                    widget.blockSignals(False)
        finally:
            self._refreshing = False

    # -- widgets -> project ------------------------------------------------------------------

    def _output_from_widgets(self) -> OutputSpec:
        spec = self._form.value()
        assert isinstance(spec, OutputSpec)
        # `exporters` is skipped by ModelForm and val_ratio/split_seed are excluded from it,
        # so all three come from their purpose-built widgets. The result is re-validated as
        # part of a whole candidate Project in _on_settings_changed.
        return spec.model_copy(
            update={
                "exporters": [n for n in _EXPORTER_NAMES if self._exporter_boxes[n].isChecked()],
                "val_ratio": self._val_ratio.value(),
                "split_seed": self._split_seed.value(),
            }
        )

    def _on_settings_changed(self) -> None:
        if self._refreshing:
            return
        try:
            spec = self._output_from_widgets()
        except ValidationError as exc:
            self._reject(exc)
            return
        data = self._ctx.project.model_dump()
        data["output"] = spec.model_dump()
        try:
            # Pydantic does not re-run Project's validators on assignment, so the candidate
            # project is what catches "ocr exporter + a non-zero flip probability" here,
            # at the click, rather than at generate_dataset time.
            candidate = Project.model_validate(data)
        except ValidationError as exc:
            self._reject(exc)
            return
        self._ctx.project.output = candidate.output
        self._status.clear()
        self._ctx.touch_project()

    def _reject(self, exc: ValidationError) -> None:
        """Report a rejected edit inline and revert the widgets. Never raises out of a slot."""
        try:
            message = exc.errors()[0].get("msg", str(exc))
        except Exception:  # pragma: no cover - pydantic always gives at least one error
            message = str(exc)
        self._status.setText(f"rejected: {message}")
        self._log_line(f"rejected: {message}")
        self.refresh_from_project()

    def _on_browse_out_dir(self) -> None:
        widget = self._form.widget_for("out_dir")
        current = widget.text() if isinstance(widget, QLineEdit) else ""
        chosen = QFileDialog.getExistingDirectory(self, "Output folder", current)
        if chosen and isinstance(widget, QLineEdit):
            widget.setText(chosen)  # emits the form's changed -> the normal commit path

    # -- the run --------------------------------------------------------------------------

    def _log_line(self, text: str) -> None:
        self._log.appendPlainText(text)

    def _on_run(self) -> None:
        if self._thread is not None:
            return  # already running; the button is disabled, this is belt and braces
        # Deep copies: the run must be immune to edits made in any tab while it is in flight.
        project = self._ctx.project.model_copy(deep=True)
        lib = self._ctx.lib.model_copy(deep=True)
        count = int(project.output.count)
        # Read once, at click time -- like the deep-copied project/lib, a mid-run change to
        # the spin box must not affect the run already handed to the batch thread.
        workers = self._workers_box.value()
        self._run_workers = workers

        self._report.setRowCount(0)
        self._progress.setRange(0, max(count, 1))
        self._progress.setValue(0)
        self._thumbnail.set_quality_text(f"batch output (SSAA {project.output.ssaa})")
        self._log_line(
            f"run: {count} sample(s) -> {project.output.out_dir} "
            f"[exporters: {', '.join(project.output.exporters) or 'none'}] "
            f"[workers: {workers}]"
        )

        self._cancel_event = threading.Event()
        self._runner = _BatchRunner(project, lib, self._cancel_event, workers=workers)
        self._thread = QThread(self)
        self._thread.setObjectName("dotcode-batch-run")
        self._runner.moveToThread(self._thread)

        self._thread.started.connect(self._runner.run)
        self._runner.progress.connect(self._on_progress)
        self._runner.logged.connect(self._log_line)
        self._runner.thumbnail.connect(self._on_thumbnail)
        self._runner.finished.connect(self._on_finished)
        self._runner.failed.connect(self._on_failed)

        self._set_running(True)
        self._thread.start()

    def _set_running(self, running: bool) -> None:
        self._run_button.setEnabled(not running)
        self._cancel_button.setEnabled(running)
        self._estimate_button.setEnabled(not running)
        self._workers_box.setEnabled(not running)

    def _on_cancel(self) -> None:
        if self._cancel_event is None:
            return
        self._cancel_event.set()
        self._cancel_button.setEnabled(False)
        if self._run_workers > 1:
            # With workers > 1, generate_dataset's pool branch only checks cancel_cb while
            # consuming pool.map results -- the pool has already been handed the whole
            # payload, and breaking out still waits on in-flight futures. So this can take
            # noticeably longer than "one sample" here.
            self._log_line(
                "cancel requested; with multiple workers this may take longer than one "
                "sample to stop (in-flight work in the process pool must finish)"
            )
        else:
            self._log_line("cancel requested; stopping after the current sample")

    def _on_progress(self, written: int, count: int) -> None:
        if self._progress.maximum() != max(count, 1):
            self._progress.setRange(0, max(count, 1))
        self._progress.setValue(written)

    def _on_thumbnail(self, image: object, caption: str) -> None:
        self._thumbnail.set_image(image)
        self._thumbnail.set_status_text(caption)

    def _on_finished(self, result: object) -> None:
        cancelled = self._cancel_event is not None and self._cancel_event.is_set()
        self._join_thread()
        self._set_running(False)
        if isinstance(result, dict):
            out_dir = Path(str(result.get("out_dir", ".")))
            exporters = list(result.get("exporters", []))
            if cancelled:
                self._log_line(
                    f"cancelled after {result.get('count', 0)} sample(s); "
                    "reports below cover only what was written"
                )
            self._show_reports(out_dir, exporters)

    def _on_failed(self, message: str) -> None:
        self._join_thread()
        self._set_running(False)
        self._status.setText(f"run failed: {message}")
        self._log_line(f"run failed: {message}")

    def _join_thread(self, timeout_ms: int | None = None) -> None:
        """Stop and join the batch thread, keeping the runner alive until it really has.

        The local references matter: dropping ``self._runner`` before ``wait()`` returns
        could free the object the batch thread is still returning out of.
        """
        thread, self._thread = self._thread, None
        runner, self._runner = self._runner, None
        if thread is None:
            return
        thread.quit()
        if timeout_ms is None:
            thread.wait()
        elif not thread.wait(timeout_ms):
            # Cancellation is polled once per sample, so this can only bite if a single
            # sample is pathologically slow. Closing the window must still terminate.
            thread.terminate()
            thread.wait()
        del runner  # only now is it certain the batch thread is done with it

    def shutdown(self) -> None:
        """Cancel any run and join the batch thread. Idempotent; safe on window close."""
        if self._cancel_event is not None:
            self._cancel_event.set()
        self._join_thread(timeout_ms=_SHUTDOWN_WAIT_MS)

    # -- export reports ---------------------------------------------------------------------

    def _show_reports(self, out_dir: Path, exporters: list[str]) -> None:
        """Read back each exporter's ``export_report_<name>.json`` and tabulate its counts."""
        self._report.setRowCount(0)
        for name in exporters:
            path = out_dir / f"export_report_{name}.json"
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                counts = payload.get("counts", {})
            except (OSError, ValueError) as exc:
                self._log_line(f"{name}: report unreadable ({exc})")
                counts = {}
            row = self._report.rowCount()
            self._report.insertRow(row)
            self._report.setItem(row, 0, QTableWidgetItem(name))
            for column, key in enumerate(_REPORT_COUNT_KEYS, start=1):
                value = counts.get(key)
                self._report.setItem(
                    row, column, QTableWidgetItem("-" if value is None else str(value))
                )
            self._log_line(
                f"{name}: "
                + ", ".join(f"{k}={counts.get(k, '-')}" for k in _REPORT_COUNT_KEYS)
            )
        self._report.resizeColumnsToContents()

    # -- estimate ------------------------------------------------------------------------------

    def _on_estimate(self) -> None:
        """Time ``_ESTIMATE_SAMPLES`` real renders on the shared worker and extrapolate.

        Uses the *batch* SSAA (the worker would otherwise substitute ``preview_ssaa``, which
        would make the projection wrong by roughly the square of the ratio) and writes
        nothing anywhere -- ``generate_sample`` produces an in-memory ``Sample``.
        """
        self._estimate_marks = []
        self._estimate_button.setEnabled(False)
        self._estimate_label.setText("estimating...")
        self._estimate_token = self._ctx.worker.request(
            PreviewRequest(
                key=_ESTIMATE_KEY,
                project=self._ctx.project,
                lib=self._ctx.lib,
                indices=tuple(range(_ESTIMATE_SAMPLES)),
                ssaa=self._ctx.project.output.ssaa,
            )
        )

    def _on_estimate_cell(self, ident: object, cell: PreviewCell) -> None:
        key, token = ident  # type: ignore[misc]
        if key != _ESTIMATE_KEY or token != self._estimate_token:
            return
        if cell.error is not None:
            self._log_line(f"estimate: sample {cell.index} failed: {cell.error}")
            return
        # Marked as each cell lands on the GUI thread. Intervals between marks -- not the
        # time since the request -- are what get averaged, so time spent queued behind
        # another tab's preview does not inflate the projection.
        self._estimate_marks.append(time.perf_counter())

    def _on_estimate_done(self, result: PreviewResult) -> None:
        if result.key != _ESTIMATE_KEY or result.token != self._estimate_token:
            return
        self._estimate_button.setEnabled(self._thread is None)
        marks = self._estimate_marks
        if result.cancelled or len(marks) < 2:
            self._estimate_label.setText("estimate: not enough samples completed")
            return
        per_sample = (marks[-1] - marks[0]) / (len(marks) - 1)
        count = int(self._ctx.project.output.count)
        workers = self._workers_box.value()
        text = (
            f"estimate: {per_sample:.3f} s/sample at SSAA {self._ctx.project.output.ssaa} "
            f"-> {_format_duration(per_sample * count)} for {count} sample(s) measured "
            "single-worker (through the shared preview worker), excluding export I/O"
            + (
                f"; the real run with {workers} workers should be faster, but this "
                "projection is not divided by worker count"
                if workers > 1
                else ""
            )
        )
        self._estimate_label.setText(text)
        self._log_line(text)
