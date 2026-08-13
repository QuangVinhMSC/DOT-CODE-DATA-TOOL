"""Isolated RNG streams (plan.md §4.9, issue 6/8-F).

The property under test is not merely reproducibility -- a single threaded Generator gives
you that. It is *isolation*: an extra draw inside one subsystem must not change any other
subsystem's numbers, or an unrelated tweak to layout silently changes which background was
picked and what noise was added.
"""

from __future__ import annotations

import numpy as np
import pytest

from dotcode.core import rng


def test_stream_ids_are_the_documented_ten():
    assert rng.STREAM_IDS == {
        "text": 0, "style": 1, "layout": 2, "defects": 3, "geometry": 4,
        "deform": 5, "background": 6, "placement": 7, "ink_aug": 8, "image_aug": 9,
    }


def test_reproducibility_same_seed_and_index():
    a = rng.sample_rngs(1234, 7)
    b = rng.sample_rngs(1234, 7)
    for name in a.stream_names():
        assert np.array_equal(
            getattr(a, name).random(16), getattr(b, name).random(16)
        ), name


def test_different_index_gives_different_draws():
    a = rng.sample_rngs(1234, 7)
    b = rng.sample_rngs(1234, 8)
    assert not np.array_equal(a.style.random(16), b.style.random(16))


def test_different_base_seed_gives_different_draws():
    a = rng.sample_rngs(1234, 7)
    b = rng.sample_rngs(9999, 7)
    assert not np.array_equal(a.style.random(16), b.style.random(16))


def test_streams_are_mutually_independent():
    """Distinct streams of one sample must not be copies of each other."""
    bundle = rng.sample_rngs(42, 3)
    draws = {n: getattr(bundle, n).random(8) for n in bundle.stream_names()}
    names = list(draws)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not np.array_equal(draws[a], draws[b]), f"{a} and {b} are identical"


@pytest.mark.parametrize("burned", sorted(rng.STREAM_IDS))
def test_burning_draws_on_one_stream_leaves_every_other_bit_identical(burned):
    """The isolation guarantee, exercised for every stream in turn.

    Mutating one Generator in place before a stage must not perturb any other stage --
    e.g. burning draws on rng_layout must not change the selected background file, the
    JPEG quality, or the noise field.
    """
    reference = {
        n: getattr(rng.sample_rngs(7, 2), n).random(16) for n in rng.STREAM_IDS
    }
    bundle = rng.sample_rngs(7, 2)
    getattr(bundle, burned).random(7)  # burn an odd number of draws

    for name in rng.STREAM_IDS:
        if name == burned:
            continue
        assert np.array_equal(getattr(bundle, name).random(16), reference[name]), (
            f"burning {burned} perturbed {name}"
        )


def test_adding_a_stream_does_not_change_existing_ones(monkeypatch):
    """STREAM_IDS is append-only: inserting an id must not perturb the existing streams.

    Deriving each stream from an explicit stream_id rather than from spawn() *position* is
    what buys this; spawn() order would make insertion a breaking change.
    """
    before = {n: getattr(rng.sample_rngs(5, 1), n).random(8) for n in rng.STREAM_IDS}

    extended = dict(rng.STREAM_IDS)
    extended["future_stage"] = 10
    monkeypatch.setattr(rng, "STREAM_IDS", extended)

    for name, expected in before.items():
        got = rng.stream_rng(5, 1, name).random(8)
        assert np.array_equal(got, expected), f"{name} changed when a stream was added"


def test_stream_rng_matches_the_bundle():
    bundle = rng.sample_rngs(11, 4)
    for name in rng.STREAM_IDS:
        assert np.array_equal(
            rng.stream_rng(11, 4, name).random(8), getattr(bundle, name).random(8)
        ), name


def test_unknown_stream_raises_rather_than_inventing_an_id():
    with pytest.raises(KeyError):
        rng.stream_rng(0, 0, "not_a_stream")


def test_split_rng_is_dataset_level_and_stable():
    a = rng.split_rng(12345).permutation(50)
    b = rng.split_rng(12345).permutation(50)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, rng.split_rng(999).permutation(50))
