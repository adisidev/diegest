"""Shared fixtures: synthetic coin images and on-disk grouped datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def make_synthetic_coin(rng, size=260, level=0.55, n_blobs=14):
    """A disc with embossed blobs on a white ground, like a cropped coin photo.

    Deliberately not a real coin: what the pipeline needs from a fixture is a
    circular region with localised relief inside it and constant background
    outside, so ``im_cut`` crops, the region-of-interest mask bites, and the
    Laplacian has something to find.
    """
    yy, xx = np.mgrid[0:size, 0:size]
    centre = (size - 1) / 2.0
    radius = size * 0.46
    disc = ((xx - centre) ** 2 + (yy - centre) ** 2) <= radius**2
    image = np.ones((size, size), dtype=np.float64)
    image[disc] = level
    for _ in range(n_blobs):
        cx, cy = rng.uniform(0.25, 0.75, size=2) * size
        r = rng.uniform(6, 16)
        blob = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r**2
        image[blob & disc] = rng.uniform(0.15, 0.95)
    image += 0.01 * rng.standard_normal(image.shape)
    return np.clip(image, 0.0, 1.0)


@pytest.fixture
def synthetic_coin():
    """The generator above, as a fixture so tests can vary size and level."""
    return make_synthetic_coin


def write_grouped_dataset(
    root: Path, n_dies=2, per_die=3, size=200, seed=4242, shift=3
) -> Path:
    """Write ``n_dies`` folders of ``per_die`` JPEGs, one base coin per die.

    Coins of a die are the same base image rolled by a few pixels and re-noised,
    standing in for a second strike from the same die: same-die pairs should come
    out closer than different-die pairs.
    """
    from PIL import Image

    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for die in range(n_dies):
        folder = root / f"die_{chr(ord('a') + die)}"
        folder.mkdir(exist_ok=True)
        base = make_synthetic_coin(rng, size)
        for k in range(per_die):
            rolled = np.roll(base, shift=(k - per_die // 2) * shift, axis=1)
            noisy = np.clip(rolled + 0.02 * rng.standard_normal(base.shape), 0, 1)
            array = (noisy * 255).astype(np.uint8)
            Image.fromarray(array).save(folder / f"{folder.name}_{k}.jpg", quality=95)
    return root


@pytest.fixture
def grouped_dataset(tmp_path):
    """A 2-die, 3-image-per-die dataset on disk; returns its root path."""
    return write_grouped_dataset(tmp_path / "coins")


@pytest.fixture
def tiny_dataset(tmp_path):
    """A 2-die, 2-image-per-die dataset of small coins, for fast API tests."""
    return write_grouped_dataset(
        tmp_path / "tiny", n_dies=2, per_die=2, size=140, seed=7, shift=2
    )
