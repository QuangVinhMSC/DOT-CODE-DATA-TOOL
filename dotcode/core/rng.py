"""Deterministic, *isolated* RNG streams (plan.md §4.9).

A single ``Generator`` threaded through every stage is reproducible but not isolated: one
extra draw in layout shifts every subsequent subsystem's numbers, so an unrelated tweak
silently changes which background was chosen and what noise was added.

Instead each subsystem gets its own ``Generator`` derived from an explicit
``(base_seed, sample_index, stream_id)`` triple. Deriving from an explicit ``stream_id``
rather than from ``SeedSequence.spawn()`` *position* means a stream can be added anywhere
in the dict without perturbing the existing ones -- ``spawn()`` order would make insertion
a breaking change.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numpy.random import Generator

__all__ = ["STREAM_IDS", "RngBundle", "sample_rngs", "split_rng", "stream_rng"]


# APPEND-ONLY. Never renumber -- same policy as class_id (§2.1). Renumbering silently
# changes every previously generated dataset while every test still passes (§12.10).
STREAM_IDS: dict[str, int] = {
    "text": 0,
    "style": 1,
    "layout": 2,
    "defects": 3,
    "geometry": 4,
    "deform": 5,
    "background": 6,
    "placement": 7,
    "ink_aug": 8,
    "image_aug": 9,
}


@dataclass
class RngBundle:
    """One independent ``Generator`` per subsystem, for one sample."""

    text: Generator
    style: Generator
    layout: Generator
    defects: Generator
    geometry: Generator
    deform: Generator
    background: Generator
    placement: Generator
    ink_aug: Generator
    image_aug: Generator

    def stream_names(self) -> list[str]:
        return [f.name for f in fields(self)]


def stream_rng(base_seed: int, sample_index: int, stream: str) -> Generator:
    """One stream by name. Raises on an unknown stream rather than inventing an id."""
    if stream not in STREAM_IDS:
        raise KeyError(
            f"unknown RNG stream {stream!r}; known streams: {sorted(STREAM_IDS)}"
        )
    return np.random.default_rng(
        np.random.SeedSequence([base_seed, sample_index, STREAM_IDS[stream]])
    )


def sample_rngs(base_seed: int, sample_index: int) -> RngBundle:
    """Build every per-sample stream for ``sample_index``.

    Streams derive from the index alone, so a worker never carries state between samples:
    any worker count and any chunking produce the same dataset.
    """
    return RngBundle(
        **{
            name: np.random.default_rng(
                np.random.SeedSequence([base_seed, sample_index, sid])
            )
            for name, sid in STREAM_IDS.items()
        }
    )


def split_rng(split_seed: int) -> Generator:
    """The dataset-level train/val split stream -- not per sample.

    Used once for ``permutation(count)`` in the parent process, so the split is also
    worker-count independent.
    """
    return np.random.default_rng(np.random.SeedSequence([split_seed]))
