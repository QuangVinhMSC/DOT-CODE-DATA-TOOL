"""Regenerate the four GUI tab screenshots the README embeds (plan.md §9, §12.12).

Builds a real ``MainWindow`` against a shipped preset, activates each tab in turn, drives
its pane to a completed (non-cancelled) render through the one shared preview worker, and
grabs a PNG of the whole window. Re-running overwrites the same four files, so the images
can be regenerated after any UI change.

Usage::

    python scripts/capture_screenshots.py

Runs headless: forces ``QT_QPA_PLATFORM=offscreen`` before any Qt import if the caller has
not already set it, so this also works unattended in CI. Every wait loop below pumps the Qt
event loop under a hard timeout, so a stalled render can never hang the process.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtWidgets import QApplication  # noqa: E402

from dotcode.core import library as core_library  # noqa: E402
from dotcode.core import migrate  # noqa: E402
from dotcode.gui.app import MainWindow  # noqa: E402
from dotcode.gui.context import AppContext  # noqa: E402
from dotcode.gui.preview_worker import PreviewResult  # noqa: E402

#: The most representative shipped preset -- a realistic project beats the empty default.
PRESET_PATH = REPO_ROOT / "data" / "presets" / "expiry_date_carton.dcgen.json"

OUT_DIR = REPO_ROOT / "docs" / "images"

#: One coalescing key per pane (see AppContext/PreviewWorker docstrings) -- (tab index,
#: output file, key to wait on before grabbing).
_TABS: tuple[tuple[int, str, str], ...] = (
    (0, "tab1-editor.png", "tab1.strip"),
    (1, "tab2-layout.png", "tab2.preview"),
    (2, "tab3-augment.png", "tab3.grid"),
)

_ESTIMATE_KEY = "tab4.estimate"

#: Hard ceiling on every wait loop below, so a broken render can never hang this script.
_TIMEOUT_S = 20.0
_POLL_S = 0.02


def _load_context(preset_path: Path) -> AppContext:
    """Load ``preset_path`` and its library, both resolved against the repo root.

    Not ``dotcode.gui.app.build_context``: that resolves ``library_path`` relative to the
    *project file's* directory, but shipped presets record ``library_path`` relative to the
    repo root (as ``data/characters/default.json``, matching ``tests/test_presets.py`` and
    ``Project.library_path``'s own default) -- resolving it against ``data/presets/`` would
    silently fall back to an empty library. Loading it explicitly here sidesteps that.
    """
    project = migrate.load_project(preset_path)
    lib_path = REPO_ROOT / project.library_path
    lib = core_library.load_library(lib_path)
    return AppContext(project, lib, project_path=preset_path, library_path=lib_path)


def _pump(app: QApplication, condition, timeout_s: float = _TIMEOUT_S) -> bool:
    """Process events until ``condition()`` is true or ``timeout_s`` elapses (hard bound)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(_POLL_S)
    app.processEvents()
    return condition()


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("dotcode")

    ctx = _load_context(PRESET_PATH)
    window = MainWindow(ctx)
    window.resize(1280, 860)

    # Track completed (non-cancelled) renders per coalescing key. Connected before show()
    # so the initially-current tab's own on-show request can never land before we are
    # watching for it.
    completed: dict[str, PreviewResult] = {}

    def _on_ready(result: PreviewResult) -> None:
        if not result.cancelled and result.cells:
            completed[result.key] = result

    ctx.worker.ready.connect(_on_ready)

    window.show()
    if not _pump(app, window.isVisible):
        print("error: window never became visible", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for index, filename, key in _TABS:
        completed.pop(key, None)
        window._tabs.setCurrentIndex(index)  # only the current tab's preview ever runs
        if not _pump(app, lambda k=key: k in completed):
            print(f"warning: timed out waiting for preview key {key!r}", file=sys.stderr)
        # Let the tab's own ready-slot (which repaints the pane) finish before grabbing.
        for _ in range(5):
            app.processEvents()
        path = OUT_DIR / filename
        window.grab().save(str(path), "PNG")
        written.append(path)
        print(path)

    # Tab 4: pre-run state -- a real batch run must never be triggered just for a
    # screenshot -- but with the (cheap, five-sample, nothing-written) Estimate populated.
    window._tabs.setCurrentIndex(3)
    completed.pop(_ESTIMATE_KEY, None)
    window.batch_tab._estimate_button.click()
    if not _pump(app, lambda: _ESTIMATE_KEY in completed):
        print(f"warning: timed out waiting for preview key {_ESTIMATE_KEY!r}", file=sys.stderr)
    for _ in range(5):
        app.processEvents()
    tab4_path = OUT_DIR / "tab4-batch.png"
    window.grab().save(str(tab4_path), "PNG")
    written.append(tab4_path)
    print(tab4_path)

    window.batch_tab.shutdown()
    ctx.shutdown()
    app.processEvents()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
