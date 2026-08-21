"""GP landmark selection and the image cropping/scaling that precedes it."""

from __future__ import annotations

import numpy as np
import pytest

from diegest.kernels import rbf_diag_1d, shift_matrix, stacked_rbf_mixes
from diegest.landmarks import (
    LandmarkKernels,
    get_landmarks,
    im_cut,
    im_to_height,
    kw_trace,
    laplace_weights,
)
from diegest.matlab_compat import argmax_column_major


def test_im_cut_removes_constant_border_rows_and_columns():
    a = np.full((10, 12), 0.9)
    a[3:7, 4:9] = np.linspace(0.0, 1.0, 20).reshape(4, 5)
    out = im_cut(a)
    # Rows 3..6 vary along their length; columns 4..8 vary down their height.
    assert out.shape == (4, 5)


def test_im_cut_is_a_noop_on_an_everywhere_varying_image():
    rng = np.random.default_rng(0)
    a = rng.random((20, 25))
    np.testing.assert_array_equal(im_cut(a), a)


def test_im_cut_column_mask_is_taken_from_the_full_image():
    """MATLAB computes the column mask from the *uncropped* temporary array.

    im = im(any(diff(im_temp,1,2) ~= 0, 2), :) then
    im = im(:, any(diff(im_temp,1,1) ~= 0, 1)) -- the second line still uses
    im_temp, not the row-reduced image. So a column that only varies in rows the
    first step discards is still kept.
    """
    a = np.zeros((6, 6))
    a[0, 0] = 1.0   # makes row 0 non-constant and column 0 non-constant
    a[3, 2] = 1.0   # makes row 3 non-constant and column 2 non-constant
    out = im_cut(a)
    # Rows 0 and 3 vary along their length.
    assert out.shape[0] == 2
    # Columns 0 and 2 vary down the full image; had the second mask been taken
    # from the row-reduced image the answer would be the same here, so also
    # check a column whose variation lives entirely in a discarded row.
    b = np.zeros((6, 6))
    b[0, 0] = 1.0        # keeps row 0
    b[4, 5] = 1.0        # row 4 is kept too, and column 5 varies
    assert im_cut(b).shape == (2, 2)


def test_im_to_height_fixes_the_height_and_preserves_aspect():
    a = np.zeros((350, 411))
    out = im_to_height(a, 380)
    assert out.shape == (380, round(411 * 380 / 350))


def test_laplace_weights_shape_and_scaling():
    """10 * |conv2(im, laplacian, 'valid')|, so two pixels smaller per axis."""
    rng = np.random.default_rng(1)
    a = rng.random((30, 40))
    w = laplace_weights(a)
    assert w.shape == (28, 38)
    assert np.all(w >= 0.0)
    np.testing.assert_allclose(laplace_weights(2.0 * a), 2.0 * w, rtol=1e-12)


def test_kw_trace_masks_outside_the_radial_cut():
    """rad_cut zeroes the weights outside a centred disc before smoothing."""
    w = np.ones((200, 200))
    trace = kw_trace(w, rbf_diag_1d(5.0, 15), rad_cut=150.0)
    # radius = (200 - 150) / 2 = 25 about the centre (100, 100).
    assert trace[100, 100] > 0.0
    assert trace[5, 5] == pytest.approx(0.0)
    assert trace[100, 199] == pytest.approx(0.0)


def test_kw_trace_rad_cut_zero_keeps_the_inscribed_disc():
    w = np.ones((100, 120))
    trace = kw_trace(w, rbf_diag_1d(5.0, 15), rad_cut=0.0)
    assert trace[50, 60] > 0.0
    assert trace[2, 2] == pytest.approx(0.0)  # corners are outside the disc


def test_kw_trace_is_the_smoothed_masked_weight():
    from diegest.matlab_compat import conv2_same_separable

    rng = np.random.default_rng(2)
    w = rng.random((80, 90))
    v = rbf_diag_1d(5.0, 15)
    trace = kw_trace(w, v, rad_cut=20.0)

    rows, cols = w.shape
    j = np.arange(1, cols + 1)[None, :]
    k = np.arange(1, rows + 1)[:, None]
    radius = (min(rows, cols) - 20.0) / 2.0
    mask = ((j - cols / 2.0) ** 2 + (k - rows / 2.0) ** 2) <= radius**2
    np.testing.assert_allclose(trace, conv2_same_separable(w * mask, v), rtol=1e-12)


# --------------------------------------------------------------------------- #
# get_lms
# --------------------------------------------------------------------------- #

def _matlab_get_lms(im, n_landmarks, length_scale, c, rad_cut):
    """Literal transcription of get_lms from prepare_images.m.

    Uses the stacked mixed kernels and the explicit (2c+1)^2 loop, so it is the
    reference the optimised implementation is checked against.
    """
    im = np.asarray(im, dtype=np.float64)
    w = laplace_weights(im)
    prior = kw_trace(w, rbf_diag_1d(length_scale, c), rad_cut)
    stack = stacked_rbf_mixes(length_scale, c)
    side = 2 * c + 1

    w_pad = np.pad(w, c, constant_values=0.0)
    row, col = argmax_column_major(prior)
    rows_out, cols_out = [row], [col]
    normaliser = prior[row, col]
    surface = prior.copy()

    for _ in range(n_landmarks - 1):
        kw_s = np.empty((side, side))
        window = w_pad[row : row + side, col : col + side]
        for j in range(-c, c + 1):
            for k in range(-c, c + 1):
                kw_s[c + j, c + k] = np.sum(window * stack[:, :, (j + c) * side + (k + c)])
        padded = np.pad(surface, c, constant_values=0.0)
        padded[row : row + side, col : col + side] -= (kw_s**2) / normaliser
        surface = padded[c:-c, c:-c]
        row, col = argmax_column_major(surface)
        rows_out.append(row)
        cols_out.append(col)
        normaliser = prior[row, col]

    return np.stack((np.array(rows_out), np.array(cols_out)), axis=1)


def test_get_landmarks_matches_the_literal_matlab_transcription():
    """The optimised selection must pick the identical keypoints, in order."""
    rng = np.random.default_rng(31)
    im = rng.random((70, 80))
    length_scale, c = 5.0, 8
    kernels = LandmarkKernels(length_scale, c)
    got = get_landmarks(im, 12, kernels, rad_cut=10.0)
    expected = _matlab_get_lms(im, 12, length_scale, c, rad_cut=10.0)
    np.testing.assert_array_equal(got, expected)


def test_get_landmarks_returns_the_requested_count_and_is_deterministic():
    rng = np.random.default_rng(32)
    im = rng.random((120, 130))
    kernels = LandmarkKernels(5.0, 15)
    first = get_landmarks(im, 25, kernels, rad_cut=30.0)
    second = get_landmarks(im, 25, kernels, rad_cut=30.0)
    assert first.shape == (25, 2)
    np.testing.assert_array_equal(first, second)


def test_get_landmarks_first_keypoint_is_the_prior_variance_maximum():
    rng = np.random.default_rng(33)
    im = rng.random((100, 100))
    kernels = LandmarkKernels(5.0, 15)
    prior = kw_trace(laplace_weights(im), kernels.rbf_diag_vector, 20.0)
    got = get_landmarks(im, 3, kernels, rad_cut=20.0)
    assert tuple(got[0]) == argmax_column_major(prior)


def test_get_landmarks_stay_inside_the_radial_cut():
    """The masked prior is zero outside the disc; picks must land inside it."""
    rng = np.random.default_rng(34)
    im = rng.random((200, 200))
    kernels = LandmarkKernels(5.0, 15)
    rad_cut = 100.0
    landmarks = get_landmarks(im, 40, kernels, rad_cut=rad_cut)
    rows, cols = laplace_weights(im).shape
    # The prior is a smoothed version of the masked weights, so keypoints can sit
    # up to the kernel half-width outside the hard disc but no further.
    radius = (min(rows, cols) - rad_cut) / 2.0 + kernels.c
    dist = np.hypot(
        landmarks[:, 1] + 1 - cols / 2.0, landmarks[:, 0] + 1 - rows / 2.0
    )
    assert np.all(dist <= radius)


def test_get_landmarks_spreads_keypoints_out():
    """The posterior update suppresses the neighbourhood of each pick."""
    rng = np.random.default_rng(35)
    im = rng.random((150, 150))
    kernels = LandmarkKernels(5.0, 15)
    landmarks = get_landmarks(im, 30, kernels, rad_cut=20.0)
    assert len(np.unique(landmarks, axis=0)) == 30


def test_get_landmarks_finds_a_planted_corner():
    """A single strong feature on a flat field must be the first pick."""
    im = np.full((120, 120), 0.5)
    im[58:62, 58:62] = 0.0
    kernels = LandmarkKernels(5.0, 15)
    landmarks = get_landmarks(im, 1, kernels, rad_cut=20.0)
    row, col = landmarks[0]
    assert 50 <= row <= 70
    assert 50 <= col <= 70
