"""The one shared ``Project``/``CharacterLibrary`` every tab reads and writes (plan.md §9).

``AppContext`` is the GUI's single source of truth: every tab mutates ``ctx.project`` or
``ctx.lib`` in place (or replaces them wholesale via ``set_project``/``set_library``) and
then calls ``touch_project()``/``touch_library()`` to announce it. It also owns the one
shared :class:`~dotcode.gui.preview_worker.PreviewWorker`, so a tab never has to construct
its own render thread.

``projectChanged`` is debounced 150 ms (plan.md §9, §12.12) so a slider being dragged does
not fire a re-render per pixel; ``libraryChanged`` is not debounced because library edits
are already discrete (add/remove a character), not continuous. ``metaChanged`` is for
window-title bookkeeping (path, dirty flag) and is independent of both.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from dotcode.core.models import CharacterLibrary, Project

from .preview_worker import PreviewWorker

__all__ = ["AppContext"]

_DEBOUNCE_MS = 150


class AppContext(QObject):
    """The one ``Project``/``CharacterLibrary`` every tab reads and writes, plus the shared worker."""

    projectChanged = Signal()
    libraryChanged = Signal()
    metaChanged = Signal()

    def __init__(
        self,
        project: Project,
        lib: CharacterLibrary,
        *,
        project_path: Path | None = None,
        library_path: Path | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.project = project
        self.lib = lib
        self.project_path = project_path
        self.library_path = library_path
        self.dirty = False

        self.worker = PreviewWorker(self)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(_DEBOUNCE_MS)
        self._debounce.timeout.connect(self.projectChanged.emit)

    def touch_project(self) -> None:
        """Mark the project dirty and (re)start the 150 ms debounce for ``projectChanged``."""
        self.dirty = True
        self._debounce.start()
        self.metaChanged.emit()

    def touch_library(self) -> None:
        """Mark the library dirty and emit ``libraryChanged`` immediately (no debounce)."""
        self.dirty = True
        self.libraryChanged.emit()
        self.metaChanged.emit()

    def set_project(self, project: Project, path: Path | None = None) -> None:
        """Replace the project wholesale (File > Open). Emits at once, clears dirty."""
        self._debounce.stop()
        self.project = project
        if path is not None:
            self.project_path = path
        self.dirty = False
        self.projectChanged.emit()
        self.metaChanged.emit()

    def set_library(self, lib: CharacterLibrary, path: Path | None = None) -> None:
        """Replace the library wholesale. Emits at once, clears dirty."""
        self.lib = lib
        if path is not None:
            self.library_path = path
        self.dirty = False
        self.libraryChanged.emit()
        self.metaChanged.emit()

    def mark_saved(self, project_path: Path | None = None) -> None:
        """Clear the dirty flag after a successful save, optionally recording the path."""
        if project_path is not None:
            self.project_path = project_path
        self.dirty = False
        self.metaChanged.emit()

    def shutdown(self) -> None:
        """Shut the shared preview worker's thread down. Safe to call more than once."""
        self._debounce.stop()
        self.worker.shutdown()
