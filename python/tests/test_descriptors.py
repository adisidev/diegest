"""The VLFeat → OpenCV keypoint mapping, and descriptor conventions."""

from __future__ import annotations

import numpy as np
import pytest

from diegest.descriptors import SiftParams, compute_descriptors


def test_keypoint_size_reproduces_vlfeat_bin_width():
    """VLFeat bin width is magnif*sigma = 3*sigma; OpenCV's is 3*size/2.

    So size must be 2*sigma for the two descriptors to cover the same support.
    """
    assert SiftParams(nhd_size=3.0).keypoint_size == pytest.approx(6.0)
    assert SiftParams(nhd_size=1.5).keypoint_size == pytest.approx(3.0)


def test_octave_field_packs_the_layer_into_the_high_byte():
    """OpenCV encodes the pyramid position as octave | layer << 8."""
    assert SiftParams(layer=0).octave_field == 0
    assert SiftParams(layer=3).octave_field == 3 << 8
    # Octave stays 0, so the low byte must be clear.
    assert SiftParams(layer=3).octave_field & 0xFF == 0


def test_default_layer_matches_vlfeats_effective_smoothing():
    """VLFeat's sigma=3 frame lands on a level smoothed to ~3.2.

    VLFeat: sigma0 = 1.6 * 2^(1/3), level index round(S*log2(sigma/sigma0)) = 2,
    giving sigma0 * 2^(2/3) = 3.2. OpenCV layer L of octave 0 has 1.6 * 2^(L/3),
    so L = 3 gives 3.2 as well.
    """
    sigma0_vlfeat = 1.6 * 2 ** (1 / 3)
    level = round(3 * np.log2(3.0 / sigma0_vlfeat))
    vlfeat_sigma = sigma0_vlfeat * 2 ** (level / 3)
    opencv_sigma = 1.6 * 2 ** (SiftParams().layer / 3)
    assert vlfeat_sigma == pytest.approx(opencv_sigma, rel=1e-9)
    assert opencv_sigma == pytest.approx(3.2, rel=0.01)


def _textured_image(rng, size=200):
    yy, xx = np.mgrid[0:size, 0:size]
    image = 0.5 + 0.25 * np.sin(xx / 5.0) * np.cos(yy / 7.0)
    image += 0.05 * rng.standard_normal(image.shape)
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def test_compute_descriptors_returns_one_row_per_landmark():
    rng = np.random.default_rng(0)
    image = _textured_image(rng)
    landmarks = rng.integers(20, 180, size=(40, 2))
    frames, descriptors = compute_descriptors(image, landmarks)
    assert frames.shape == (40, 2)
    assert descriptors.shape == (40, 128)
    assert descriptors.dtype == np.float32


def test_frames_are_x_y_from_row_col_landmarks():
    """calculate_descriptors.m builds frames as [landmarks(2,:); landmarks(1,:); ...]."""
    rng = np.random.default_rng(1)
    image = _textured_image(rng)
    landmarks = np.array([[30, 120], [90, 45], [150, 150]])
    frames, _ = compute_descriptors(image, landmarks)
    np.testing.assert_allclose(frames[:, 0], landmarks[:, 1])  # x == col
    np.testing.assert_allclose(frames[:, 1], landmarks[:, 0])  # y == row


def test_descriptors_are_in_the_vlfeat_uint8_range():
    """Both libraries L2-normalise, clamp at 0.2, renormalise, scale by 512, saturate."""
    rng = np.random.default_rng(2)
    image = _textured_image(rng)
    landmarks = rng.integers(20, 180, size=(30, 2))
    _, descriptors = compute_descriptors(image, landmarks)
    assert descriptors.min() >= 0.0
    assert descriptors.max() <= 255.0
    np.testing.assert_allclose(descriptors, np.rint(descriptors))


def test_keypoints_near_the_border_are_not_dropped():
    """Landmark indices must stay aligned with the MATLAB frame ordering."""
    rng = np.random.default_rng(3)
    image = _textured_image(rng)
    landmarks = np.array([[0, 0], [1, 1], [199, 199], [0, 199], [199, 0]])
    frames, descriptors = compute_descriptors(image, landmarks)
    assert frames.shape == (5, 2)
    assert descriptors.shape == (5, 128)
    np.testing.assert_allclose(frames[:, 1], landmarks[:, 0])


def test_descriptors_are_translation_equivariant():
    """The same texture shifted gives the same descriptor at the shifted keypoint."""
    rng = np.random.default_rng(4)
    image = _textured_image(rng, 220)
    shift = 10
    shifted = np.roll(image, shift, axis=1)
    _, a = compute_descriptors(image, np.array([[110, 100]]))
    _, b = compute_descriptors(shifted, np.array([[110, 100 + shift]]))
    # Interior keypoint, exact pixel shift: descriptors should agree closely.
    denom = max(np.linalg.norm(a[0]), 1e-9)
    assert np.linalg.norm(a[0] - b[0]) / denom < 0.05


def test_descriptor_layer_changes_the_result():
    """--sift-layer is a real knob, not a no-op: it selects the pyramid level."""
    rng = np.random.default_rng(5)
    image = _textured_image(rng)
    landmarks = np.array([[100, 100]])
    _, coarse = compute_descriptors(image, landmarks, SiftParams(layer=3))
    _, fine = compute_descriptors(image, landmarks, SiftParams(layer=0))
    assert not np.allclose(coarse, fine)
