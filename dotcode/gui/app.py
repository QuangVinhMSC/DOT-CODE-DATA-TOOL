"""The main window and application entry point (plan.md §9).

``MainWindow`` owns nothing about generation -- it owns the :class:`AppContext` that the
four tabs share, the menu bar that moves projects and libraries on and off disk, and the
status bar's seed box. Every tab is constructed against the same context and follows the
same two-method contract (``__init__(ctx, parent=None)`` + ``refresh_from_project()``),
which is what makes them interchangeable here: adding a fifth tab is one line.

Project I/O goes through :mod:`dotcode.core.migrate` rather than ``json.load`` so that
opening an older project file runs the migration chain instead of failing validation;
library I/O goes through :mod:`dotcode.core.library` so ``class_id`` stays append-only.
"""

from __future__ import annotations

import secrets
import sys
import warnings
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QWidget,
)

from dotcode.core import library as core_library
from dotcode.core import migrate
from dotcode.core.models import CharacterLibrary, Project, default_project

from .context import AppContext
from .tab_augment import AugmentTab
from .tab_batch import BatchTab
from .tab_editor import EditorTab
from .tab_layout import LayoutTab

__all__ = ["MainWindow", "main"]

PROJECT_FILTER = "dotcode project (*.dcgen.json *.json);;All files (*)"
LIBRARY_FILTER = "character library (*.json);;All files (*)"

#: ``base_seed`` is an ``int`` field with no declared upper bound, but the spin box needs
#: one and the value has to survive a JSON round-trip on every platform.
_MAX_SEED = 2**31 - 1


def _resolve_library_path(project: Project, project_path: Path | None) -> Path:
    """Resolve ``project.library_path`` via the shared, caller-agnostic rule (§2.8).

    Delegates to :func:`dotcode.core.library.resolve_library_path`, which tries an
    absolute path as-is, then relative to the project file's directory, then relative to
    the current working directory -- first existing file wins -- so the GUI and the CLI
    agree on where a project's library lives. The GUI deliberately does not add the
    packaged default (``data/characters/default.json``) as a further fallback; a missing
    library must surface as missing, not be silently swapped for the shipped one.
    """
    return core_library.resolve_library_path(project.library_path, project_path)


def _load_library_for(project: Project, project_path: Path | None) -> CharacterLibrary:
    """Load the project's library, degrading to an empty one rather than refusing to start.

    A missing or corrupt library is a recoverable editing situation -- the user can import
    one from the File menu -- so it must not be fatal at construction time. It also must
    not be *silent*: a library that fails to load is warned about, with the path that was
    tried and the underlying error, so the failure is discoverable instead of showing up
    only as an empty character list.
    """
    path = _resolve_library_path(project, project_path)
    try:
        return core_library.load_library(path)
    except (OSError, ValueError) as exc:
        warnings.warn(
            f"could not load character library from {path}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return CharacterLibrary()


class MainWindow(QMainWindow):
    """``QMainWindow`` + ``QTabWidget`` over one shared :class:`AppContext`."""

    def __init__(self, ctx: AppContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx

        self._tabs = QTabWidget(self)
        self.editor_tab = EditorTab(ctx, self._tabs)
        self.layout_tab = LayoutTab(ctx, self._tabs)
        self.augment_tab = AugmentTab(ctx, self._tabs)
        self.batch_tab = BatchTab(ctx, self._tabs)
        self._tabs.addTab(self.editor_tab, "Character / Dot Matrix")
        self._tabs.addTab(self.layout_tab, "Code Layout && Defects")
        self._tabs.addTab(self.augment_tab, "Augmentation")
        self._tabs.addTab(self.batch_tab, "Batch && Export")
        self.setCentralWidget(self._tabs)

        self._build_menus()
        self._build_status_bar()

        ctx.metaChanged.connect(self._sync_title)
        ctx.metaChanged.connect(self._sync_seed_box)
        self._sync_title()
        self.resize(1280, 860)

    # -- construction --------------------------------------------------------------------

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        for text, shortcut, slot in (
            ("&New project", "Ctrl+N", self.new_project),
            ("&Open project...", "Ctrl+O", self.open_project),
            ("&Save project", "Ctrl+S", self.save_project),
            ("Save project &as...", "Ctrl+Shift+S", self.save_project_as),
        ):
            action = QAction(text, self)
            action.setShortcut(shortcut)
            action.triggered.connect(slot)
            file_menu.addAction(action)

        file_menu.addSeparator()
        for text, slot in (
            ("&Import library...", self.import_library),
            ("&Export library...", self.export_library),
        ):
            action = QAction(text, self)
            action.triggered.connect(slot)
            file_menu.addAction(action)

        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    def _build_status_bar(self) -> None:
        bar = self.statusBar()

        self._seed_box = QSpinBox(self)
        self._seed_box.setRange(0, _MAX_SEED)
        self._seed_box.setToolTip(
            "output.base_seed -- one project plus this seed fully determines the dataset"
        )
        self._seed_box.valueChanged.connect(self._on_seed_edited)

        reroll = QPushButton("Re-roll", self)
        reroll.setToolTip("Draw a new base seed")
        reroll.clicked.connect(self.reroll_seed)

        self._status_label = QLabel("", self)

        bar.addWidget(QLabel("Base seed:", self))
        bar.addWidget(self._seed_box)
        bar.addWidget(reroll)
        bar.addPermanentWidget(self._status_label)
        self._sync_seed_box()

    # -- title / status ------------------------------------------------------------------

    def _sync_title(self) -> None:
        name = self.ctx.project_path.name if self.ctx.project_path else "untitled"
        self.setWindowTitle(f"{'*' if self.ctx.dirty else ''}{name} - dotcode")

    def _sync_seed_box(self) -> None:
        value = int(self.ctx.project.output.base_seed)
        if value != self._seed_box.value():
            self._seed_box.blockSignals(True)
            self._seed_box.setValue(min(value, _MAX_SEED))
            self._seed_box.blockSignals(False)

    def _flash(self, message: str) -> None:
        self._status_label.setText(message)

    def _on_seed_edited(self, value: int) -> None:
        self.ctx.project.output.base_seed = int(value)
        self.ctx.touch_project()

    def reroll_seed(self) -> None:
        """Draw a fresh ``base_seed``. Visible in the box -- never a hidden RNG (§9)."""
        self._seed_box.setValue(secrets.randbelow(_MAX_SEED))

    # -- project I/O ---------------------------------------------------------------------

    def _confirm_discard(self) -> bool:
        if not self.ctx.dirty:
            return True
        choice = QMessageBox.question(
            self,
            "Unsaved changes",
            "This project has unsaved changes. Discard them?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return choice == QMessageBox.StandardButton.Discard

    def _adopt_project(self, project: Project, path: Path | None) -> None:
        """Install a new project *and* its library, then rebuild every tab.

        ``set_project``/``set_library`` only *record* a path when one is given, which is
        the right behaviour for them but the wrong behaviour here: File > New passes
        ``None``, and leaving the previous path in place would point the next Ctrl+S at
        the file the user just navigated away from. So both paths are set explicitly.
        """
        lib_path = _resolve_library_path(project, path)
        self.ctx.set_project(project, path)
        self.ctx.set_library(_load_library_for(project, path))
        self.ctx.project_path = path
        self.ctx.library_path = lib_path if lib_path.is_file() else None
        self.ctx.metaChanged.emit()
        self.refresh_tabs()

    def refresh_tabs(self) -> None:
        for tab in (self.editor_tab, self.layout_tab, self.augment_tab, self.batch_tab):
            tab.refresh_from_project()

    def new_project(self) -> None:
        if not self._confirm_discard():
            return
        self._adopt_project(default_project(), None)
        self._flash("New project")

    def open_project(self) -> None:
        if not self._confirm_discard():
            return
        name, _ = QFileDialog.getOpenFileName(self, "Open project", "", PROJECT_FILTER)
        if not name:
            return
        path = Path(name)
        try:
            project = migrate.load_project(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Open project", f"Could not open {path.name}:\n{exc}")
            return
        self._adopt_project(project, path)
        self._flash(f"Opened {path.name}")

    def save_project(self) -> bool:
        if self.ctx.project_path is None:
            return self.save_project_as()
        return self._write_project(self.ctx.project_path)

    def save_project_as(self) -> bool:
        name, _ = QFileDialog.getSaveFileName(self, "Save project", "", PROJECT_FILTER)
        if not name:
            return False
        return self._write_project(Path(name))

    def _write_project(self, path: Path) -> bool:
        """Write the project and, alongside it, the in-memory library.

        Tab 1 edits the library in memory only, so a project saved without its library
        would reopen against stale glyphs -- and, worse, against stale ``class_id``s.
        """
        try:
            migrate.save_project(self.ctx.project, path)
            core_library.save_library(
                self.ctx.lib, _resolve_library_path(self.ctx.project, path)
            )
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Save project", f"Could not save {path.name}:\n{exc}")
            return False
        self.ctx.mark_saved(path)
        self._flash(f"Saved {path.name}")
        return True

    # -- library I/O ---------------------------------------------------------------------

    def import_library(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Import library", "", LIBRARY_FILTER)
        if not name:
            return
        path = Path(name)
        try:
            lib = core_library.load_library(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Import library", f"Could not import {path.name}:\n{exc}")
            return
        self.ctx.set_library(lib, path)
        self.refresh_tabs()
        self._flash(f"Imported {path.name} ({len(lib.templates)} characters)")

    def export_library(self) -> None:
        name, _ = QFileDialog.getSaveFileName(self, "Export library", "", LIBRARY_FILTER)
        if not name:
            return
        path = Path(name)
        try:
            core_library.save_library(self.ctx.lib, path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export library", f"Could not export {path.name}:\n{exc}")
            return
        self.ctx.library_path = path
        self._flash(f"Exported {path.name}")

    # -- shutdown ------------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override
        if not self._confirm_discard():
            event.ignore()
            return
        # Batch first: its thread may still be writing files, and the preview worker's
        # shutdown blocks in wait(). Both are idempotent.
        self.batch_tab.shutdown()
        self.ctx.shutdown()
        event.accept()


def build_context(project_path: Path | None = None) -> AppContext:
    """Construct the shared context, loading ``project_path`` if one was given."""
    if project_path is not None:
        project = migrate.load_project(project_path)
    else:
        project = default_project()
    lib = _load_library_for(project, project_path)
    return AppContext(project, lib, project_path=project_path)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``dotcode-gui`` console script."""
    args = list(sys.argv[1:] if argv is None else argv)
    project_path = Path(args[0]) if args else None

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("dotcode")

    try:
        ctx = build_context(project_path)
    except (OSError, ValueError) as exc:
        QMessageBox.critical(None, "dotcode", f"Could not open {project_path}:\n{exc}")
        return 1

    window = MainWindow(ctx)
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
    window.show()
    return int(app.exec())


if __name__ == "__main__":  # pragma: no cover - console-script shim
    raise SystemExit(main())
