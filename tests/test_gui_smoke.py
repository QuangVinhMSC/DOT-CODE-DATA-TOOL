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
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6", reason="GUI smoke tests require PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from dotcode.core.migrate import load_project  # noqa: E402
from dotcode.core.models import default_project  # noqa: E402
from dotcode.gui.app import MainWindow, _load_library_for  # noqa: E402
from dotcode.gui.context import AppContext  # noqa: E402
from dotcode.gui.tab_augment import AugmentTab  # noqa: E402
from dotcode.gui.tab_batch import BatchTab  # noqa: E402
from dotcode.gui.tab_editor import EditorTab  # noqa: E402
from dotcode.gui.tab_layout import LayoutTab  # noqa: E402

TAB_CLASSES = (EditorTab, LayoutTab, AugmentTab, BatchTab)

PRESET_DIR = Path(__file__).resolve().parent.parent / "data" / "presets"
PRESET_PATHS = sorted(PRESET_DIR.glob("*.dcgen.json"))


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


def test_batch_workers_box_is_gui_local(ctx):
    """Tab 4's worker-count spin box is a machine-local runtime knob, not a project field.

    plan.md contract: OutputSpec feeds project_hash, so worker count must never land there
    or the same dataset would hash differently depending on the machine's core count.
    """
    tab = BatchTab(ctx)
    try:
        before = ctx.project.model_dump()
        was_dirty = ctx.dirty
        tab._workers_box.setValue(min(4, tab._workers_box.maximum()))
        assert ctx.project.model_dump() == before
        assert ctx.dirty == was_dirty

        tab.refresh_from_project()
        assert tab._workers_box.value() == min(4, tab._workers_box.maximum())
        assert "workers" not in ctx.project.output.model_dump()
    finally:
        tab.shutdown()
        tab.deleteLater()


def test_batch_runner_forwards_worker_count(ctx, monkeypatch):
    """The selected worker count must reach ``generate_dataset`` via ``_BatchRunner``."""
    import threading

    from dotcode.gui import tab_batch as tab_batch_module

    captured: dict[str, object] = {}

    def fake_generate_dataset(project, lib, progress_cb=None, workers=1, cancel_cb=None):
        captured["workers"] = workers
        return {"count": 0, "out_dir": str(project.output.out_dir), "exporters": []}

    monkeypatch.setattr(tab_batch_module, "generate_dataset", fake_generate_dataset)

    runner = tab_batch_module._BatchRunner(
        ctx.project.model_copy(deep=True),
        ctx.lib.model_copy(deep=True),
        threading.Event(),
        workers=3,
    )
    runner.run()
    assert captured["workers"] == 3


@pytest.mark.parametrize("preset_path", PRESET_PATHS, ids=lambda p: p.name)
def test_gui_loads_shipped_preset_library_with_all_characters(preset_path: Path):
    """Loading a shipped preset through the GUI path must find its full library (§2.8).

    ``Project.library_path`` in the shipped presets is recorded relative to the *project
    file's own directory* (e.g. ``data/characters/default.json`` from a project living in
    ``data/presets/``), not relative to the current working directory. Before the shared
    resolver, ``_resolve_library_path`` joined it to the cwd, which for a preset opened
    from ``data/presets/`` produced a nonexistent ``data/presets/data/characters/...`` path
    and silently degraded to an empty, 0-template library -- the same preset opened fine
    from the CLI. This must fail against that pre-fix behaviour.
    """
    project = load_project(preset_path)
    lib = _load_library_for(project, preset_path)
    assert len(lib.templates) == 64


def test_gui_missing_library_degrades_to_empty_and_warns(tmp_path):
    """A genuinely missing library must not be fatal, but it must not be silent either."""
    project = default_project()
    project.library_path = "no/such/library.json"
    with pytest.warns(RuntimeWarning, match="library.json"):
        lib = _load_library_for(project, tmp_path / "project.dcgen.json")
    assert len(lib.templates) == 0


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
