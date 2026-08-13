"""The CLI must produce a dataset with no GUI import (plan.md §8, §10).

Batch generation of 100k images has to run without Qt -- on a headless box, in a
container, under a scheduler. If anything in the core or CLI import graph reaches into
``dotcode.gui``, that breaks, and it breaks at import time rather than at the point of
misuse. So the check is structural: block PySide6 outright and import the CLI.
"""

from __future__ import annotations

import builtins
import importlib
import sys

import pytest

GUI_MODULES = ("PySide6", "PySide6.QtCore", "PySide6.QtWidgets", "PySide6.QtGui")


@pytest.fixture
def pyside_blocked(monkeypatch):
    """Make any ``import PySide6...`` raise, and drop it from an already-warm cache."""
    for name in list(sys.modules):
        if name.startswith("PySide6") or name.startswith("dotcode"):
            monkeypatch.delitem(sys.modules, name, raising=False)

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith("PySide6"):
            raise ImportError(f"PySide6 is blocked in this test (tried to import {name})")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    yield


def test_cli_imports_without_pyside(pyside_blocked):
    cli = importlib.import_module("dotcode.cli")
    assert hasattr(cli, "main")


def test_core_pipeline_imports_without_pyside(pyside_blocked):
    pipeline = importlib.import_module("dotcode.core.pipeline")
    assert hasattr(pipeline, "generate_sample")


def test_every_exporter_imports_without_pyside(pyside_blocked):
    export = importlib.import_module("dotcode.core.export")
    for name in ("yolo", "yolo_obb", "coco", "voc", "ocr"):
        assert export.get_exporter(name) is not None


def test_cli_can_generate_a_dataset_without_pyside(pyside_blocked, tmp_path):
    """Not just importable -- actually usable end to end."""
    cli = importlib.import_module("dotcode.cli")
    migrate = importlib.import_module("dotcode.core.migrate")
    # Build the project from the *freshly imported* models module. The fixture purged
    # dotcode from sys.modules, so a Project class captured at collection time is a
    # different class object and pydantic would reject its sub-models.
    m = importlib.import_module("dotcode.core.models")

    project = m.Project(
        layout=m.LayoutSpec(lines=[m.LineSpec(source="pattern", pattern="AB-12")],
                            char_spacing=2.0),
        background=m.BackgroundSpec(mode="solid",
                                    solid_gray=m.Range(min=210, max=210),
                                    code_scale=m.Range(min=0.25, max=0.25),
                                    allow_offscreen=False),
        output=m.OutputSpec(out_dir=str(tmp_path / "ds"), count=2, ssaa=1, base_seed=1,
                            image_format="png", exporters=["yolo"]),
    )
    proj_path = tmp_path / "p.dcgen.json"
    migrate.save_project(project, proj_path)

    assert cli.main(["gen", "--project", str(proj_path)]) == 0
    assert len(list((tmp_path / "ds" / "images").glob("*.png"))) == 2
    assert (tmp_path / "ds" / "classes.txt").exists()


def test_no_core_module_imports_qt():
    """A static check, so the failure names the offending module."""
    import pkgutil

    import dotcode.core

    offenders = []
    for mod in pkgutil.walk_packages(dotcode.core.__path__, "dotcode.core."):
        src_mod = importlib.import_module(mod.name)
        src = getattr(src_mod, "__file__", None)
        if not src:
            continue
        text = open(src, encoding="utf-8").read()
        if "PySide6" in text or "from dotcode.gui" in text or "from ..gui" in text:
            offenders.append(mod.name)
    assert offenders == [], f"core modules reaching for Qt: {offenders}"
