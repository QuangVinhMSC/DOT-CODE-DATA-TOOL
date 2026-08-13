"""Shared fixtures for the integration-level tests."""

from __future__ import annotations

import pytest

from dotcode.core import library
from dotcode.core.models import (
    BackgroundSpec,
    LayoutSpec,
    LineSpec,
    OutputSpec,
    Project,
    Range,
)

LIB_PATH = "data/characters/default.json"


@pytest.fixture(scope="session")
def lib():
    return library.load_library(LIB_PATH)


def make_project(**overrides) -> Project:
    """A small, fast, fully-visible project: the base for integration tests.

    ``ssaa=1`` and a single short line keep the suite quick; individual tests override
    whatever they are actually exercising.
    """
    base = dict(
        layout=LayoutSpec(
            lines=[LineSpec(source="pattern", pattern="AB-12")],
            char_spacing=2.0,
        ),
        background=BackgroundSpec(
            mode="solid",
            solid_gray=Range(min=210, max=210),
            code_scale=Range(min=0.25, max=0.25),
            code_pos_x=Range(min=0.5, max=0.5),
            code_pos_y=Range(min=0.5, max=0.5),
            allow_offscreen=False,
        ),
        output=OutputSpec(count=2, ssaa=1, base_seed=5, image_format="png"),
    )
    base.update(overrides)
    return Project(**base)


@pytest.fixture
def project():
    return make_project()
