"""End-to-end tests: both dataset loaders, and a full small pipeline run."""

from __future__ import annotations

import numpy as np
import pytest

from diegest.dataset import load_image_dataset, read_grouped_images
from diegest.descriptors import compute_descriptors
from diegest.landmarks import LandmarkKernels
from diegest.pipeline import (
    PipelineConfig,
    run_pipeline,
    write_distance_csv,
    write_labels_csv,
)
from diegest.preprocess import PreprocessParams, prepare_image

REPO_MAT = "../data/mat/nero_reverse_ric55.mat"


def _mat_path():
    from pathlib import Path

    path = (Path(__file__).resolve().parents[2] / "data" / "mat" / "nero_reverse_ric55.mat")
    return path if path.is_file() else None


def _synthetic_coin(rng, size=260, seed_shift=0.0):
    """A disc with a few embossed blobs on a white ground, like a cropped coin."""
    yy, xx = np.mgrid[0:size, 0:size]
    centre = (size - 1) / 2.0
    radius = size * 0.46
    disc = ((xx - centre) ** 2 + (yy - centre) ** 2) <= radius**2
    image = np.ones((size, size), dtype=np.float64)
    image[disc] = 0.55 + seed_shift
    for _ in range(14):
        cx, cy = rng.uniform(0.25, 0.75, size=2) * size
        r = rng.uniform(6, 16)
        blob = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r**2
        image[blob & disc] = rng.uniform(0.15, 0.95)
    image += 0.01 * rng.standard_normal(image.shape)
    return np.clip(image, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# grouped image directory
# --------------------------------------------------------------------------- #

def test_read_grouped_images_assigns_group_labels_by_sorted_folder(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(0)
    layout = {"die_b": ["b1.jpg", "b2.jpg"], "die_a": ["a1.jpg"]}
    for folder, names in layout.items():
        (tmp_path / folder).mkdir()
        for name in names:
            arr = (_synthetic_coin(rng, 80) * 255).astype(np.uint8)
            Image.fromarray(arr).save(tmp_path / folder / name)

    images = read_grouped_images(tmp_path)
    assert [i.name for i in images] == ["a1.jpg", "b1.jpg", "b2.jpg"]
    assert [i.folder for i in images] == ["die_a", "die_b", "die_b"]
    # 1-based index into the sorted unique folders, as MATLAB's unique() gives.
    assert [i.group for i in images] == [1, 2, 2]
    for image in images:
        assert image.im.dtype == np.float32
        assert 0.0 <= image.im.min() and image.im.max() <= 1.0


def test_read_grouped_images_rejects_an_empty_directory(tmp_path):
    with pytest.raises(ValueError):
        read_grouped_images(tmp_path)


# --------------------------------------------------------------------------- #
# schema MAT file
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(_mat_path() is None, reason="dataset MAT not present (git lfs pull)")
def test_load_image_dataset_reads_the_shipped_ric55_dataset():
    images = load_image_dataset(_mat_path())
    assert len(images) == 130
    assert len({i.group for i in images}) == 35
    first = images[0]
    assert first.name.endswith(".jpg")
    assert len(first.sha256) == 64
    # load_image_dataset.m does double(uint8) / 255; we store the float32 of the
    # same value (see test_float32_storage_is_bit_identical_to_double below).
    assert first.im.dtype == np.float32
    assert 0.0 <= first.im.min() and first.im.max() <= 1.0
    # Coin photographs are roughly square and far larger than the 380-px target.
    rows, cols = first.im.shape
    assert min(rows, cols) > 380
    assert 0.5 < rows / cols < 2.0
    # Group labels are positive and every group is represented.
    groups = sorted({i.group for i in images})
    assert groups == list(range(1, 36))


@pytest.mark.skipif(_mat_path() is None, reason="dataset MAT not present (git lfs pull)")
def test_prepare_and_describe_a_real_coin():
    images = load_image_dataset(_mat_path())
    params = PreprocessParams(n_landmarks=60, rad_cut=150.0)
    kernels = LandmarkKernels(params.length_scale, params.c)
    prepared = prepare_image(images[0].im, params, kernels)

    assert prepared.im.shape[0] == 380
    assert prepared.im.dtype == np.float32
    assert prepared.landmarks.shape == (60, 2)
    assert len(np.unique(prepared.landmarks, axis=0)) == 60

    frames, descriptors = compute_descriptors(prepared.im, prepared.landmarks)
    assert frames.shape == (60, 2)
    assert descriptors.shape == (60, 128)
    # VLFeat/OpenCV descriptors are 0-255 integers held as floats.
    assert descriptors.min() >= 0.0
    assert descriptors.max() <= 255.0
    assert descriptors.max() > 0.0
    # Frames are (x, y) = (col, row) in the Laplacian-weight coordinate frame.
    np.testing.assert_allclose(frames[:, 0], prepared.landmarks[:, 1])
    np.testing.assert_allclose(frames[:, 1], prepared.landmarks[:, 0])


@pytest.mark.skipif(_mat_path() is None, reason="dataset MAT not present (git lfs pull)")
def test_float32_storage_is_bit_identical_to_double():
    """The loader's float32 must give the same result as MATLAB's double.

    prepare_images.m casts to single immediately; the only thing in between is
    im_cut, which tests for exact inequality. The 256 values k/255 stay distinct
    in float32, so every downstream array should match bit for bit. Checked on
    real coins because the claim is about the actual pixel value set.
    """
    import h5py

    from diegest.descriptors import compute_descriptors
    from diegest.landmarks import im_cut

    with h5py.File(_mat_path(), "r") as handle:
        refs = np.asarray(handle["image_data"]).ravel()
        raws = [np.asarray(handle[refs[i]]).T for i in range(8)]

    params = PreprocessParams(n_landmarks=60, rad_cut=150.0)
    kernels = LandmarkKernels(params.length_scale, params.c)
    for raw in raws:
        as_double = raw.astype(np.float64) / 255.0
        as_single = raw.astype(np.float32) / np.float32(255.0)
        assert im_cut(as_double).shape == im_cut(as_single).shape

        a = prepare_image(as_double, params, kernels)
        b = prepare_image(as_single, params, kernels)
        np.testing.assert_array_equal(a.im, b.im)
        np.testing.assert_array_equal(a.landmarks, b.landmarks)
        _, da = compute_descriptors(a.im, a.landmarks)
        _, db = compute_descriptors(b.im, b.landmarks)
        np.testing.assert_array_equal(da, db)


def test_load_image_dataset_rejects_a_non_dataset_file(tmp_path):
    import h5py

    path = tmp_path / "junk.mat"
    with h5py.File(path, "w") as handle:
        handle["something_else"] = np.zeros(3)
    with pytest.raises(ValueError, match="not a diegest image dataset"):
        load_image_dataset(path)


# --------------------------------------------------------------------------- #
# full pipeline
# --------------------------------------------------------------------------- #

def test_pipeline_end_to_end_on_synthetic_dies(tmp_path):
    """Two synthetic dies, three coins each: same-die pairs must come out closer.

    Runs the real driver (loader, preprocessing, landmarking, descriptors,
    pairwise matching, combination, CSV writing) single-process for determinism.
    """
    from PIL import Image

    rng = np.random.default_rng(4242)
    dies = {}
    for die in ("die_a", "die_b"):
        base = _synthetic_coin(rng, 240)
        (tmp_path / die).mkdir()
        for k in range(3):
            # Same die, slightly shifted and re-noised, like a second strike.
            shifted = np.roll(base, shift=(k - 1) * 3, axis=1)
            noisy = np.clip(shifted + 0.02 * rng.standard_normal(base.shape), 0, 1)
            arr = (noisy * 255).astype(np.uint8)
            Image.fromarray(arr).save(tmp_path / die / f"{die}_{k}.jpg")
        dies[die] = base

    config = PipelineConfig(
        image_dir=str(tmp_path),
        dataset_id="synthetic",
        n_landmarks=80,
        rad_cut=40.0,
        workers=1,
    )
    result = run_pipeline(config, verbose=False)

    assert result.output_name == "synthetic_(r40-l80)"
    assert result.distance.shape == (6, 6)
    assert len(result.images) == 6
    assert [i.group for i in result.images] == [1, 1, 1, 2, 2, 2]

    groups = np.array([i.group for i in result.images])
    iu = np.triu_indices(6, 1)
    values = result.distance[iu]
    same = groups[iu[0]] == groups[iu[1]]
    finite = np.isfinite(values)
    filled = np.where(finite, values, 1.01)
    assert filled[same].mean() < filled[~same].mean()

    # The written files must round-trip and carry the R stage's contract.
    matrix_path = tmp_path / f"{result.output_name}.csv"
    labels_path = tmp_path / f"{result.output_name}_labels.csv"
    write_distance_csv(matrix_path, result.distance)
    write_labels_csv(labels_path, result.images)
    back = np.genfromtxt(matrix_path, delimiter=",")
    assert back.shape == (6, 6)
    np.testing.assert_allclose(
        back[iu][finite], result.distance[iu][finite], rtol=1e-14
    )
    assert np.all(np.isinf(np.diag(back)))
    assert labels_path.read_text().splitlines()[0] == (
        "ImageNumber,Folder,Group,ImageName"
    )


def test_pipeline_limit_truncates_the_dataset(tmp_path):
    from PIL import Image

    rng = np.random.default_rng(7)
    (tmp_path / "die").mkdir()
    for k in range(4):
        arr = (_synthetic_coin(rng, 120) * 255).astype(np.uint8)
        Image.fromarray(arr).save(tmp_path / "die" / f"c{k}.jpg")
    config = PipelineConfig(
        image_dir=str(tmp_path), dataset_id="d", n_landmarks=30, rad_cut=20.0,
        workers=1, limit=2,
    )
    result = run_pipeline(config, verbose=False)
    assert result.distance.shape == (2, 2)
