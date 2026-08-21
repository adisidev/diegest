"""Total-variation flow, and the MATLAB gradient/divergence it is built on."""

from __future__ import annotations

import numpy as np
import pytest

from diegest.matlab_compat import divergence, gradient_xy
from diegest.tv import adapt_tv_denoise, divergence_of_normalised_gradient, tv_norm


def test_gradient_matches_matlab_conventions():
    """MATLAB [gx, gy] = gradient(F): gx along columns, gy along rows."""
    f = np.array(
        [
            [1.0, 2.0, 4.0],
            [8.0, 16.0, 32.0],
        ]
    )
    gx, gy = gradient_xy(f)
    # Row 0: one-sided at the ends, central in the middle.
    np.testing.assert_allclose(gx[0], [2.0 - 1.0, (4.0 - 1.0) / 2.0, 4.0 - 2.0])
    np.testing.assert_allclose(gx[1], [16.0 - 8.0, (32.0 - 8.0) / 2.0, 32.0 - 16.0])
    # Only two rows, so gy is a plain forward difference everywhere.
    np.testing.assert_allclose(gy, np.array([[7.0, 14.0, 28.0], [7.0, 14.0, 28.0]]))


def test_gradient_of_linear_ramp_is_constant():
    rows, cols = np.mgrid[0:6, 0:7]
    f = 3.0 * cols + 5.0 * rows
    gx, gy = gradient_xy(f)
    np.testing.assert_allclose(gx, 3.0)
    np.testing.assert_allclose(gy, 5.0)


def test_divergence_matches_matlab_definition():
    """MATLAB divergence(U, V) = dU/dx + dV/dy."""
    rng = np.random.default_rng(3)
    u = rng.random((9, 11))
    v = rng.random((9, 11))
    expected = np.gradient(u, axis=1) + np.gradient(v, axis=0)
    np.testing.assert_allclose(divergence(u, v), expected, atol=0)


def test_tv_norm_reproduces_the_matlab_expression():
    """tv_norm.m: im1 = (im + min(im)) / max(im); sum of |grad im1|.

    The '+ min' (rather than '- min') and the division by the *original* max are
    reproduced deliberately; both are in the MATLAB source.
    """
    im = np.array([[0.0, 0.5], [0.25, 1.0]])
    im1 = (im + im.min()) / im.max()
    gx, gy = gradient_xy(im1)
    expected = float(np.sqrt(gx**2 + gy**2).sum())
    assert tv_norm(im) == pytest.approx(expected)


def test_tv_norm_of_constant_image_is_zero():
    assert tv_norm(np.full((10, 12), 0.4)) == pytest.approx(0.0)


def test_tv_norm_is_scale_covariant_in_the_matlab_sense():
    """Because the normalisation is affine, TV(im) == sum|grad im| / max(im)."""
    rng = np.random.default_rng(11)
    im = rng.random((15, 17)) + 0.1
    gx, gy = gradient_xy(im)
    assert tv_norm(im) == pytest.approx(float(np.sqrt(gx**2 + gy**2).sum()) / im.max())


def test_adapt_tv_denoise_reaches_the_target_ratio():
    rng = np.random.default_rng(5)
    im = np.clip(rng.random((64, 64)), 0.0, 1.0).astype(np.float32)
    before = tv_norm(im)
    out = adapt_tv_denoise(im, 0.8)
    after = tv_norm(out)
    assert after <= 0.8 * before
    # It stops as soon as it crosses, so it should not overshoot far.
    assert after > 0.5 * before
    assert out.shape == im.shape
    assert out.dtype == im.dtype


def test_adapt_tv_denoise_is_a_noop_on_a_constant_image():
    """TV == 0 means target == 0 and the while condition is false immediately."""
    im = np.full((20, 20), 0.3, dtype=np.float32)
    out = adapt_tv_denoise(im, 0.8)
    assert out is im


def test_adapt_tv_denoise_respects_the_iteration_cap():
    """thresh_scale = 0 can never be reached, so the flow must stop at max_iters."""
    rng = np.random.default_rng(9)
    im = rng.random((24, 24)).astype(np.float32)
    capped = adapt_tv_denoise(im, 0.0, max_iters=3)
    expected = im
    for _ in range(3):
        expected = expected + np.float32(0.0025) * divergence_of_normalised_gradient(
            expected, 0.01
        ).astype(np.float32)
    np.testing.assert_allclose(capped, expected, rtol=1e-6, atol=1e-7)


def test_adapt_tv_denoise_decreases_total_variation_monotonically():
    rng = np.random.default_rng(17)
    im = rng.random((32, 32)).astype(np.float32)
    history = [tv_norm(im)]
    work = im
    for _ in range(6):
        work = adapt_tv_denoise(work, 0.0, max_iters=1)
        history.append(tv_norm(work))
    assert all(b <= a + 1e-4 for a, b in zip(history, history[1:]))


def test_tv_flow_smooths_an_edge_without_moving_it():
    """TV flow is edge preserving: a step stays a step, but noise around it goes."""
    im = np.zeros((40, 40), dtype=np.float32)
    im[:, 20:] = 1.0
    noisy = np.clip(im + 0.05 * np.random.default_rng(2).standard_normal(im.shape), 0, 1)
    out = adapt_tv_denoise(noisy.astype(np.float32), 0.6)
    assert float(out[:, :15].mean()) < 0.2
    assert float(out[:, 25:].mean()) > 0.8
