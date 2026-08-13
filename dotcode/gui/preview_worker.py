"""The one shared preview thread every tab renders through (plan.md §9, §12.12).

Every preview -- Tab 1's strip, Tab 2's slot preview, Tab 3's 3x3 grid -- goes through a
single :class:`PreviewWorker`. There is exactly one ``QThread``; the object that actually
calls :func:`dotcode.core.pipeline.generate_sample` (``_Renderer``) lives in it via
``moveToThread``, and nothing on the GUI thread ever calls that render code directly --
:meth:`PreviewWorker.request` only mutates a mutex-protected pending-work table and wakes
the worker thread through a signal, which Qt auto-queues across the thread boundary.

**Coalescing.** ``_Renderer`` keeps a single ``dict[key, (token, PreviewRequest)]`` of work
that has been requested but not yet *started*. A new request for a key already present
simply overwrites that entry -- the older, still-queued request is discarded outright and
never rendered. The same table doubles as the cancellation signal for an *in-flight*
request: the render loop checks, between every cell, whether its own key has reappeared in
the table (meaning a newer request superseded it while it was running) or been explicitly
cancelled. Either way it stops rendering further cells, reports what it has as
``cancelled=True``, and the newer request (already sitting in the table) is picked up next.

**Thread safety.** All cross-thread state (the pending table and the explicit-cancel set)
lives behind one ``QMutex`` inside ``_Renderer`` and is touched directly by GUI-thread
callers (:meth:`PreviewWorker.request`, :meth:`PreviewWorker.cancel`) -- that is plain
mutex-protected bookkeeping, not the render call itself, so it does not violate "never call
the render method directly". Only the actual render work (``_Renderer._run_one``, and by
extension every ``generate_sample`` call) runs exclusively on the worker thread, kicked off
through the queued ``_wake`` signal.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

import numpy as np
from PySide6.QtCore import QMutex, QMutexLocker, QObject, QThread, Signal

from dotcode.core.models import CharacterLibrary, Project
from dotcode.core.pipeline import generate_sample

__all__ = ["PreviewCell", "PreviewRequest", "PreviewResult", "PreviewWorker"]


@dataclass
class PreviewCell:
    """One rendered (or failed) sample, addressed by its sample index."""

    index: int
    image: np.ndarray | None
    annotation: dict | None
    dot_centres: np.ndarray | None
    error: str | None


@dataclass(frozen=True)
class PreviewRequest:
    """One preview job: render ``indices`` from ``project``/``lib`` under coalescing ``key``.

    ``project`` is the caller's live model when passed to :meth:`PreviewWorker.request` --
    the worker deep-copies it before it ever crosses the thread boundary, so a tab that
    keeps editing ``ctx.project`` after calling ``request()`` cannot change what is being
    rendered underneath it.
    """

    key: str
    project: Project
    lib: CharacterLibrary
    indices: tuple[int, ...]
    want_dots: bool = False
    ssaa: int | None = None


@dataclass
class PreviewResult:
    """The outcome of one :class:`PreviewRequest`, in request order."""

    key: str
    token: int
    cells: list[PreviewCell] = field(default_factory=list)
    cancelled: bool = False


class _Renderer(QObject):
    """Lives on the worker thread. Owns the pending-work table and does the rendering."""

    cellReady = Signal(object, object)  # ((key, token), PreviewCell)
    readyResult = Signal(object)  # PreviewResult
    busyChanged = Signal(bool)
    _wake = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._mutex = QMutex()
        self._pending: dict[str, tuple[int, PreviewRequest]] = {}
        self._cancel_flags: set[str] = set()
        self._stopping = False
        self._busy = False
        self._wake.connect(self._kick)

    # -- called directly from the GUI thread; only touches mutex-protected state ---------

    def submit(self, key: str, token: int, req: PreviewRequest) -> None:
        with QMutexLocker(self._mutex):
            self._pending[key] = (token, req)
            self._cancel_flags.discard(key)
        self._wake.emit()

    def cancel(self, key: str) -> None:
        with QMutexLocker(self._mutex):
            self._pending.pop(key, None)
            self._cancel_flags.add(key)

    def stop(self) -> None:
        """Abandon everything at the next cell boundary.

        ``QThread.quit()`` alone only takes effect once the event loop regains control, so
        without this a window closed mid-render would block in ``wait()`` for the rest of a
        nine-cell grid.
        """
        with QMutexLocker(self._mutex):
            self._stopping = True
            self._pending.clear()

    # -- runs on the worker thread only ---------------------------------------------------

    def _kick(self) -> None:
        while True:
            with QMutexLocker(self._mutex):
                if not self._pending:
                    if self._busy:
                        self._busy = False
                        self.busyChanged.emit(False)
                    return
                if not self._busy:
                    self._busy = True
                    self.busyChanged.emit(True)
                key = next(iter(self._pending))
                token, req = self._pending.pop(key)
            self._run_one(key, token, req)

    def _should_abort(self, key: str) -> bool:
        with QMutexLocker(self._mutex):
            aborted = (
                self._stopping or key in self._pending or key in self._cancel_flags
            )
            self._cancel_flags.discard(key)
        return aborted

    def _run_one(self, key: str, token: int, req: PreviewRequest) -> None:
        cells: list[PreviewCell] = []
        cancelled = False
        for index in req.indices:
            if self._should_abort(key):
                cancelled = True
                break
            try:
                sample = generate_sample(
                    req.project, req.lib, index, collect_dot_centres=req.want_dots
                )
                cell = PreviewCell(
                    index=index,
                    image=sample.image,
                    annotation=sample.annotation,
                    dot_centres=sample.dot_centres,
                    error=None,
                )
            except Exception as exc:  # never let a render failure cross the thread as a raise
                cell = PreviewCell(
                    index=index, image=None, annotation=None, dot_centres=None, error=str(exc)
                )
            cells.append(cell)
            self.cellReady.emit((key, token), cell)
        self.readyResult.emit(PreviewResult(key=key, token=token, cells=cells, cancelled=cancelled))


class PreviewWorker(QObject):
    """Facade living on the GUI thread; owns the one ``QThread`` every preview shares."""

    ready = Signal(object)  # PreviewResult, delivered on the GUI thread
    cellReady = Signal(object, object)  # ((key, token), PreviewCell), streamed as cells land
    busyChanged = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._token_counter = itertools.count(1)
        self._token_mutex = QMutex()

        self._thread = QThread(self)
        self._thread.setObjectName("dotcode-preview-worker")
        self._renderer = _Renderer()
        self._renderer.moveToThread(self._thread)

        self._renderer.cellReady.connect(self.cellReady)
        self._renderer.readyResult.connect(self.ready)
        self._renderer.busyChanged.connect(self.busyChanged)

        self._thread.start()
        self._shut_down = False

    def request(self, req: PreviewRequest) -> int:
        """Submit ``req`` for rendering; returns a monotonic token identifying it.

        Deep-copies ``req.project`` and resolves the SSAA override on the copy *before*
        the request crosses the thread boundary, per the sharing contract: a tab is free
        to keep mutating its live ``Project`` immediately after calling this.
        """
        with QMutexLocker(self._token_mutex):
            token = next(self._token_counter)

        project_copy: Project = req.project.model_copy(deep=True)
        project_copy.output.ssaa = req.ssaa if req.ssaa is not None else project_copy.output.preview_ssaa
        resolved = replace(req, project=project_copy)

        self._renderer.submit(req.key, token, resolved)
        return token

    def cancel(self, key: str) -> None:
        """Drop any queued-but-unstarted request for ``key`` and abort it if in flight."""
        self._renderer.cancel(key)

    def shutdown(self) -> None:
        """Stop the worker thread. Idempotent; safe to call even mid-render."""
        if self._shut_down:
            return
        self._shut_down = True
        self._renderer.stop()  # abandon the in-flight render at the next cell boundary
        if self._thread.isRunning():
            self._thread.quit()
            self._thread.wait()
