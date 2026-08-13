"""GUI smoke tests (plan.md §10: "GUI is smoke-tested only").

The core is tested for behaviour; the GUI is tested for *existence*. What these assert is
that every tab and the main window construct against a default project, survive the two
calls the main window makes on them (``refresh_from_project`` at startup and again after
``set_project``), and shut their threads down cleanly. Anything deeper belongs in the core
suite, where it can be asserted without a widget in the way.

``QT_QPA_PLATFORM`` is forced to ``offscreen`` before Qt is imported so a plain ``pytest``
run works on a machine with no display, not only the documented
``QT_QPA_PLATFORM=offscreen pytest`` invocation.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6", reason="GUI smoke tests require PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from dotcode.core.models import default_project  # noqa: E402
from dotcode.gui.app import MainWindow  # noqa: E402
from dotcode.gui.context import AppContext  # noqa: E402
from dotcode.gui.tab_augment import AugmentTab  # noqa: E402
from dotcode.gui.tab_batch import BatchTab  # noqa: E402
from dotcode.gui.tab_editor import EditorTab  # noqa: E402
from dotcode.gui.tab_layout import LayoutTab  # noqa: E402

TAB_CLASSES = (EditorTab, LayoutTab, AugmentTab, BatchTab)


@pytest.fixture(scope="session")
def qapp():
    """One ``QApplication`` for the whole session -- Qt permits no more than one."""
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def ctx(qapp, lib):
    """A fresh context per test, with its preview thread torn down afterwards."""
    context = AppContext(default_project(), lib)
    yield context
    context.shutdown()


@pytest.mark.parametrize("tab_cls", TAB_CLASSES, ids=lambda c: c.__name__)
def test_tab_constructs_and_refreshes(ctx, tab_cls):
    """The whole tab contract: construct from a context, then rebuild from the project."""
    tab = tab_cls(ctx)
    try:
        tab.refresh_from_project()
        ctx.set_project(default_project())
        tab.refresh_from_project()
    finally:
        shutdown = getattr(tab, "shutdown", None)
        if shutdown is not None:
            shutdown()
        tab.deleteLater()


def test_main_window_constructs(qapp, lib):
    window = MainWindow(AppContext(default_project(), lib))
    try:
        assert window.centralWidget().count() == len(TAB_CLASSES)
        window.refresh_tabs()
    finally:
        window.batch_tab.shutdown()
        window.ctx.shutdown()
        window.deleteLater()


def test_main_window_new_project_resets_the_tabs(qapp, lib, tmp_path):
    """``File > New`` replaces the project and rebuilds every tab -- no dialog on a clean one."""
    window = MainWindow(AppContext(default_project(), lib))
    try:
        window.ctx.project.output.count = 77
        # Record a path first: New must *clear* it, or the next Ctrl+S would silently
        # overwrite the file the user just navigated away from.
        window.ctx.mark_saved(tmp_path / "previous.dcgen.json")
        window.new_project()
        assert window.ctx.project.output.count != 77
        assert window.ctx.project_path is None
        assert window.ctx.dirty is False
    finally:
        window.batch_tab.shutdown()
        window.ctx.shutdown()
        window.deleteLater()


def test_seed_box_round_trips_through_the_project(qapp, lib):
    """The status-bar seed edits ``output.base_seed`` -- a real model field, not GUI state."""
    window = MainWindow(AppContext(default_project(), lib))
    try:
        window._seed_box.setValue(4321)
        assert window.ctx.project.output.base_seed == 4321
        window.reroll_seed()
        assert window.ctx.project.output.base_seed == window._seed_box.value()
    finally:
        window.batch_tab.shutdown()
        window.ctx.shutdown()
        window.deleteLater()
