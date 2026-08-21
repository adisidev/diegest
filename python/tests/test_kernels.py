"""Kernels checked against the closed-form MATLAB expressions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import convolve2d

from diegest.kernels import (
    rbf_diag,
    rbf_diag_1d,
    rbf_mix,
    shift_matrix,
    stacked_rbf_mixes,
)
from diegest.matlab_compat import conv2_same_separable


def _g(t, length_scale):
    return np.exp(-(t**2) / (2.0 * length_scale**2))


@pytest.mark.parametrize("length_scale,c", [(5.0, 15), (3.0, 8), (8.0, 15)])
def test_rbf_diag_matches_closed_form(length_scale, c):
    """RBF_diag.m: RBF2 = RBF' * RBF with RBF = exp(-2/(2 l^2) (x - c)^2)."""
    got = rbf_diag(length_scale, c)
    idx = np.arange(2 * c + 1)
    expected = np.exp(-2.0 / (2.0 * length_scale**2) * (idx[:, None] - c) ** 2) * np.exp(
        -2.0 / (2.0 * length_scale**2) * (idx[None, :] - c) ** 2
    )
    assert got.shape == (2 * c + 1, 2 * c + 1)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-15)
    # The squared kernel is the product of two plain kernels, as the MATLAB
    # comment says ("extra factor 2 since prod of two exp kernels").
    plain = _g(idx - c, length_scale)
    np.testing.assert_allclose(got, np.outer(plain**2, plain**2), atol=1e-15)


def test_rbf_diag_is_separable():
    got = rbf_diag(5.0, 15)
    v = rbf_diag_1d(5.0, 15)
    np.testing.assert_allclose(np.outer(v, v), got, atol=1e-15)


@pytest.mark.parametrize("sx,sy", [(0, 0), (3, -4), (-15, 15), (7, 7)])
def test_rbf_mix_matches_closed_form(sx, sy):
    """RBF_mix.m: RBF2d_0 .* (RBF1d_sx' * RBF1d_sy)."""
    length_scale, c = 5.0, 15
    got = rbf_mix(sx, sy, length_scale, c)
    a = np.arange(2 * c + 1)[:, None]
    b = np.arange(2 * c + 1)[None, :]
    expected = (
        _g(a - c, length_scale)
        * _g(b - c, length_scale)
        * _g(a - c - sx, length_scale)
        * _g(b - c - sy, length_scale)
    )
    np.testing.assert_allclose(got, expected, atol=1e-15)


def test_rbf_mix_zero_shift_is_the_squared_kernel():
    np.testing.assert_allclose(rbf_mix(0, 0, 5.0, 15), rbf_diag(5.0, 15), atol=1e-15)


def test_stacked_rbf_mixes_index_layout():
    """stacked_RBF_mixes.m indexes slices by (j + c) * (2c + 1) + k + c + 1."""
    length_scale, c = 4.0, 5
    side = 2 * c + 1
    stack = stacked_rbf_mixes(length_scale, c)
    assert stack.shape == (side, side, side * side)
    for j in (-c, -2, 0, 3, c):
        for k in (-c, -1, 0, 4, c):
            slot = (j + c) * side + (k + c)
            np.testing.assert_allclose(
                stack[:, :, slot], rbf_mix(j, k, length_scale, c), atol=1e-15
            )


def test_shift_matrix_reproduces_the_matlab_triple_loop():
    """A @ (W * G0) @ A equals prepare_images.m's explicit (2c+1)^2 loop.

    This is the one optimisation in the port that changes *how* a quantity is
    computed rather than merely translating it, so it gets an exact-equivalence
    test against a literal transcription of the MATLAB loop.
    """
    length_scale, c = 5.0, 8
    side = 2 * c + 1
    rng = np.random.default_rng(20240613)
    window = rng.random((side, side)) * 3.0

    stack = stacked_rbf_mixes(length_scale, c)
    reference = np.empty((side, side))
    for j in range(-c, c + 1):
        for k in range(-c, c + 1):
            reference[c + j, c + k] = np.sum(
                window * stack[:, :, (j + c) * side + (k + c)]
            )

    shift = shift_matrix(length_scale, c)
    centre = shift[c]
    fast = shift @ (window * np.outer(centre, centre)) @ shift

    np.testing.assert_allclose(fast, reference, rtol=1e-12, atol=1e-12)


def test_shift_matrix_is_symmetric_toeplitz():
    a = shift_matrix(5.0, 6)
    np.testing.assert_allclose(a, a.T, atol=0)
    assert a[3, 3] == pytest.approx(1.0)
    for d in range(1, 7):
        diag = np.diagonal(a, offset=d)
        assert np.allclose(diag, diag[0])


def test_separable_same_convolution_matches_full_2d_kernel():
    """conv2_same_separable == MATLAB conv2(A, outer(v, v), 'same')."""
    rng = np.random.default_rng(7)
    a = rng.random((40, 33))
    v = rbf_diag_1d(5.0, 15)
    expected = convolve2d(a, np.outer(v, v), mode="same")
    np.testing.assert_allclose(conv2_same_separable(a, v), expected, rtol=1e-11, atol=1e-11)


def test_separable_same_convolution_rejects_even_kernels():
    with pytest.raises(ValueError):
        conv2_same_separable(np.zeros((4, 4)), np.ones(4))
