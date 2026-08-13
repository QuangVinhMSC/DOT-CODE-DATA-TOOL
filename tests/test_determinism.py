"""Reproducibility guarantees (plan.md §4.9, §10 `test_determinism.py`).

One project file plus a base seed fully determines a dataset. That contract has to hold
across process boundaries, worker counts and filesystem listing order -- otherwise
"reproducible" means "reproducible on the machine that made it".
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from dotcode.core import library, pipeline
from dotcode.core.models import (
    BackgroundSpec,
    DefectSpec,
    GeometricSpec,
    ImageAugProbs,
    ImageAugSpec,
    IntRange,
    LayoutSpec,
    LineSpec,
    MissingDotSpec,
    NozzleSpec,
    OutputSpec,
    Project,
    Range,
)


def _busy_project(**over) -> Project:
    """Every stochastic subsystem switched on, so determinism is a real claim."""
    base = dict(
        layout=LayoutSpec(
            lines=[LineSpec(source="pattern", pattern="[A-Z]{2}-[0-9]{3}")],
            char_spacing=2.0,
            char_rotation_jitter=Range(min=-4, max=4),
            char_baseline_jitter=Range(min=-1, max=1),
        ),
        defects=DefectSpec(
            missing=MissingDotSpec(enabled=True, mode="percent", percent=Range(min=2, max=8)),
            nozzle=NozzleSpec(enabled=True, band_prob=0.6,
                              band_half_height=Range(min=2, max=6)),
            displacement=Range(min=0.0, max=0.4),
        ),
        geometric=GeometricSpec(rotation=Range(min=-10, max=10),
                                perspective=Range(min=0.0, max=0.2),
                                shear_x=Range(min=-5, max=5)),
        background=BackgroundSpec(material="carton", code_scale=Range(min=0.2, max=0.3),
                                  allow_offscreen=False),
        image_aug=ImageAugSpec(
            gaussian_blur=Range(min=0.4, max=1.4),
            gauss_noise_sigma=Range(min=2, max=7),
            jpeg_quality=IntRange(min=65, max=90),
            each_prob=ImageAugProbs(gaussian_blur=0.8, gauss_noise=0.8, jpeg=0.6),
        ),
        output=OutputSpec(count=4, ssaa=1, base_seed=99, image_format="png"),
    )
    base.update(over)
    return Project(**base)


def _strip_volatile(ann: dict) -> dict:
    """Everything in the record is expected to be stable, including hashes."""
    return json.loads(json.dumps(ann, sort_keys=True))


def test_same_seed_and_index_reproduce_an_identical_sample(lib):
    project = _busy_project()
    a = pipeline.generate_sample(project, lib, 2)
    b = pipeline.generate_sample(project, lib, 2)
    assert np.array_equal(a.image, b.image), "images differ for the same (seed, index)"
    assert _strip_volatile(a.annotation) == _strip_volatile(b.annotation)


def test_encoded_png_bytes_are_identical(lib):
    project = _busy_project()
    a = pipeline.generate_sample(project, lib, 1)
    b = pipeline.generate_sample(project, lib, 1)
    ok_a, buf_a = cv2.imencode(".png", a.image)
    ok_b, buf_b = cv2.imencode(".png", b.image)
    assert ok_a and ok_b
    assert buf_a.tobytes() == buf_b.tobytes()


def test_different_index_produces_a_different_sample(lib):
    project = _busy_project()
    a = pipeline.generate_sample(project, lib, 0)
    b = pipeline.generate_sample(project, lib, 1)
    assert not np.array_equal(a.image, b.image)


def test_different_base_seed_produces_a_different_sample(lib):
    a = pipeline.generate_sample(_busy_project(), lib, 0)
    b = pipeline.generate_sample(
        _busy_project(output=OutputSpec(count=4, ssaa=1, base_seed=1234,
                                        image_format="png")), lib, 0)
    assert not np.array_equal(a.image, b.image)


def test_generation_order_does_not_matter(lib):
    """A worker never carries state between samples, so index 3 is the same whether it
    is produced first or last."""
    project = _busy_project()
    forward = [pipeline.generate_sample(project, lib, i).image for i in range(4)]
    backward = {i: pipeline.generate_sample(project, lib, i).image
                for i in reversed(range(4))}
    for i in range(4):
        assert np.array_equal(forward[i], backward[i]), f"sample {i} depends on order"


def test_project_hash_is_stable_and_content_sensitive(lib):
    p1 = _busy_project()
    p2 = _busy_project()
    assert pipeline.project_hash(p1) == pipeline.project_hash(p2)
    p3 = p1.model_copy(update={"style": p1.style.model_copy(update={"dot_diameter": 9.9})})
    assert pipeline.project_hash(p3) != pipeline.project_hash(p1)


def test_project_hash_ignores_the_output_directory(lib):
    """The hash identifies the *recipe*, so the same settings written to two different
    directories must hash the same -- otherwise the hash can never answer the question it
    exists for ("did these two directories come from the same recipe?")."""
    a = _busy_project(output=OutputSpec(out_dir="/one", count=4, ssaa=1, base_seed=99,
                                        image_format="png"))
    b = _busy_project(output=OutputSpec(out_dir="/two", count=4, ssaa=1, base_seed=99,
                                        image_format="png"))
    assert pipeline.project_hash(a) == pipeline.project_hash(b)
    # ...but a genuine output *setting* still changes it.
    c = _busy_project(output=OutputSpec(out_dir="/one", count=4, ssaa=2, base_seed=99,
                                        image_format="png"))
    assert pipeline.project_hash(c) != pipeline.project_hash(a)


def test_dataset_run_is_reproducible_on_disk(lib, tmp_path):
    project_a = _busy_project(
        output=OutputSpec(out_dir=str(tmp_path / "a"), count=3, ssaa=1, base_seed=7,
                          image_format="png", exporters=["yolo"]))
    project_b = _busy_project(
        output=OutputSpec(out_dir=str(tmp_path / "b"), count=3, ssaa=1, base_seed=7,
                          image_format="png", exporters=["yolo"]))
    pipeline.generate_dataset(project_a, lib, workers=1)
    pipeline.generate_dataset(project_b, lib, workers=1)

    for name in ("000000", "000001", "000002"):
        img_a = (tmp_path / "a" / "images" / f"{name}.png").read_bytes()
        img_b = (tmp_path / "b" / "images" / f"{name}.png").read_bytes()
        assert img_a == img_b, f"{name}.png differs between identical runs"

        lbl_a = next((tmp_path / "a" / "labels").rglob(f"{name}.txt")).read_text()
        lbl_b = next((tmp_path / "b" / "labels").rglob(f"{name}.txt")).read_text()
        assert lbl_a == lbl_b


def test_train_val_split_is_worker_count_independent(lib):
    from dotcode.core.export.base import compute_split

    a = compute_split(100, 0.25, 12345)
    b = compute_split(100, 0.25, 12345)
    assert np.array_equal(a, b)
    assert int(np.sum(a)) == 25
    assert not np.array_equal(a, compute_split(100, 0.25, 999))


@pytest.mark.slow
def test_multiprocess_run_matches_single_process(lib, tmp_path):
    """Worker count must not change the dataset (§4.9 guarantee 2).

    Uses a process pool for real -- the whole point is to exercise the spawn boundary,
    where a stream accidentally seeded from process-local state would diverge.
    """
    single = _busy_project(
        output=OutputSpec(out_dir=str(tmp_path / "s"), count=4, ssaa=1, base_seed=21,
                          image_format="png"))
    multi = _busy_project(
        output=OutputSpec(out_dir=str(tmp_path / "m"), count=4, ssaa=1, base_seed=21,
                          image_format="png"))

    pipeline.generate_dataset(single, lib, workers=1)
    pipeline.generate_dataset(multi, lib, workers=2)

    for i in range(4):
        name = f"{i:06d}.png"
        a = (tmp_path / "s" / "images" / name).read_bytes()
        b = (tmp_path / "m" / "images" / name).read_bytes()
        assert a == b, f"{name} differs between 1-worker and 2-worker runs"

        ja = json.loads((tmp_path / "s" / "images" / f"{i:06d}.json").read_text())
        jb = json.loads((tmp_path / "m" / "images" / f"{i:06d}.json").read_text())
        assert ja == jb


def test_images_mode_is_stable_across_shuffled_directory_listings(lib, tmp_path,
                                                                  monkeypatch):
    """G5 -- the file list is sorted() at load time; raw iteration order is never used.

    Without this, the suite passes on one machine and fails on another.
    """
    from dotcode.core import background as bg_mod

    img_dir = tmp_path / "bgs"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    for i in range(6):
        arr = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"bg_{i}.png"), arr)

    project = _busy_project(
        background=BackgroundSpec(mode="images", image_dir=str(img_dir),
                                  code_scale=Range(min=0.25, max=0.25),
                                  allow_offscreen=False),
        image_aug=ImageAugSpec(),  # keep it quiet so background choice dominates
    )
    reference = pipeline.generate_sample(project, lib, 0).image

    real_glob = Path.glob
    real_iterdir = Path.iterdir

    def shuffled_glob(self, pattern):
        items = list(real_glob(self, pattern))
        rng.shuffle(items)
        return iter(items)

    def shuffled_iterdir(self):
        items = list(real_iterdir(self))
        rng.shuffle(items)
        return iter(items)

    monkeypatch.setattr(Path, "glob", shuffled_glob)
    monkeypatch.setattr(Path, "iterdir", shuffled_iterdir)
    bg_mod._list_images.cache_clear() if hasattr(bg_mod._list_images, "cache_clear") else None

    for _ in range(4):
        again = pipeline.generate_sample(project, lib, 0).image
        assert np.array_equal(reference, again), (
            "background selection depends on directory listing order -- the file list "
            "is not being sorted()"
        )
