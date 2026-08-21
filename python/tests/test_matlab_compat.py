"""The MATLAB primitives: argmax tie-breaking, imresize and adapthisteq."""

from __future__ import annotations

import numpy as np
import pytest

from diegest.matlab_compat import (
    adapthisteq,
    argmax_column_major,
    conv2_valid,
    imresize,
)


# --------------------------------------------------------------------------- #
# find(a == max(a))
# --------------------------------------------------------------------------- #

def test_argmax_column_major_finds_the_maximum():
    a = np.array([[1.0, 2.0], [7.0, 3.0]])
    assert argmax_column_major(a) == (1, 0)


def test_argmax_column_major_breaks_ties_the_way_matlab_does():
    """MATLAB's find scans down columns, so the lowest column index wins.

    numpy's argmax would return (0, 2) here; get_lms depends on the MATLAB order
    for reproducible landmark sequences.
    """
    a = np.zeros((3, 3))
    a[0, 2] = 5.0
    a[2, 0] = 5.0
    assert argmax_column_major(a) == (2, 0)
    assert np.unravel_index(np.argmax(a), a.shape) == (0, 2)


def test_argmax_column_major_ignores_nan_like_matlab_max():
    """MATLAB's max skips NaN and `NaN == x` is false, so NaN is never selected.

    numpy's argmax would return the NaN's position. The greedy landmark update
    produces NaNs once the region of interest is exhausted, so this matters.
    """
    a = np.array([[np.nan, 1.0], [2.0, np.nan]])
    assert argmax_column_major(a) == (1, 0)
    assert np.unravel_index(np.argmax(a), a.shape) == (0, 0)


def test_argmax_column_major_ignores_negative_infinity():
    a = np.array([[-np.inf, -5.0], [-np.inf, -np.inf]])
    assert argmax_column_major(a) == (0, 1)


def test_argmax_column_major_rejects_an_all_nan_surface():
    """MATLAB's find returns empty here and then errors on the index; we say why."""
    with pytest.raises(ValueError, match="entirely NaN"):
        argmax_column_major(np.full((3, 3), np.nan))


# --------------------------------------------------------------------------- #
# conv2
# --------------------------------------------------------------------------- #

def test_conv2_valid_shape_and_flipping():
    """MATLAB conv2 is a true convolution: the kernel is flipped."""
    a = np.zeros((5, 5))
    a[2, 2] = 1.0
    kernel = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    out = conv2_valid(a, kernel)
    assert out.shape == (3, 3)
    # The full convolution puts the impulse at (2 + 1, 2 + 2); the 'valid' window
    # starts at full index (2, 2), so it lands at (1, 2).
    assert out[1, 2] == pytest.approx(1.0)
    assert np.count_nonzero(out) == 1


def test_laplacian_of_a_constant_image_is_zero():
    a = np.full((10, 10), 0.37)
    kernel = np.array([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]])
    np.testing.assert_allclose(conv2_valid(a, kernel), 0.0, atol=1e-12)


# --------------------------------------------------------------------------- #
# imresize
# --------------------------------------------------------------------------- #

def test_imresize_returns_the_requested_shape():
    rng = np.random.default_rng(0)
    a = rng.random((400, 374))
    assert imresize(a, (380, 355)).shape == (380, 355)
    assert imresize(a, (800, 800)).shape == (800, 800)


def test_imresize_preserves_a_constant_image():
    """Weights are normalised to sum to one, so DC is preserved exactly."""
    a = np.full((123, 97), 0.42)
    for shape in [(380, 300), (50, 40), (200, 200)]:
        out = imresize(a, shape)
        np.testing.assert_allclose(out, 0.42, rtol=1e-12, atol=1e-12)


def test_imresize_identity_scale_is_a_near_identity():
    rng = np.random.default_rng(1)
    a = rng.random((37, 41))
    np.testing.assert_allclose(imresize(a, (37, 41)), a, rtol=1e-10, atol=1e-10)


def test_imresize_reproduces_a_linear_ramp():
    """Bicubic interpolation is exact on affine functions away from the border.

    Also pins down MATLAB's output-to-input coordinate mapping,
    ``u = x / scale + 0.5 (1 - 1 / scale)`` in 1-based coordinates. At the border
    MATLAB clamps the contributing indices into range, which breaks exactness
    there by a few 1e-4 -- reproduced faithfully, hence the interior-only check.
    """
    rows, cols = np.mgrid[0:60, 0:80]
    a = 0.01 * cols + 0.02 * rows + 0.5
    out = imresize(a, (30, 40))
    x = np.arange(1, 41)
    y = np.arange(1, 31)
    u_col = x / 0.5 + 0.5 * (1 - 1 / 0.5) - 1.0
    u_row = y / 0.5 + 0.5 * (1 - 1 / 0.5) - 1.0
    expected = 0.01 * u_col[None, :] + 0.02 * u_row[:, None] + 0.5
    np.testing.assert_allclose(out[3:-3, 3:-3], expected[3:-3, 3:-3], rtol=0, atol=1e-12)
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-3)


def test_imresize_antialiases_when_shrinking():
    """A one-pixel-wide stripe must survive as a blurred band, not vanish.

    Nearest-neighbour or plain bicubic sampling can miss it entirely; MATLAB's
    stretched kernel averages it in.
    """
    a = np.zeros((100, 100))
    a[:, 49] = 1.0
    out = imresize(a, (10, 10))
    assert out.sum() > 0.5
    assert out.max() < 0.5  # spread out, not preserved at full amplitude


def test_imresize_can_overshoot_the_input_range():
    """Bicubic ringing is why the pipeline clamps before handing over to CLAHE."""
    a = np.zeros((40, 40))
    a[10:30, 10:30] = 1.0
    out = imresize(a, (80, 80))
    assert out.max() > 1.0 or out.min() < 0.0


def test_imresize_is_separable_and_order_independent_for_equal_scales():
    rng = np.random.default_rng(3)
    a = rng.random((64, 64))
    out = imresize(a, (32, 32))
    np.testing.assert_allclose(out, imresize(a.T, (32, 32)).T, rtol=1e-10, atol=1e-10)


# --------------------------------------------------------------------------- #
# adapthisteq
# --------------------------------------------------------------------------- #

def test_adapthisteq_preserves_shape_and_range():
    rng = np.random.default_rng(4)
    a = rng.random((380, 410)).astype(np.float32)
    out = adapthisteq(a, clip_limit=0.001)
    assert out.shape == a.shape
    assert out.dtype == a.dtype
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_adapthisteq_maps_a_constant_image_to_a_constant():
    """A single occupied bin gives every tile the same mapping."""
    out = adapthisteq(np.full((160, 160), 0.3), clip_limit=0.001)
    assert out.std() == pytest.approx(0.0, abs=1e-12)
    assert 0.0 <= out.mean() <= 1.0


def _random_tile_histogram(rng, num_pix=2304, num_bins=256):
    """A histogram of ``num_pix`` pixels spread over a handful of bins."""
    hist = np.zeros(num_bins, dtype=np.int64)
    draws = rng.integers(90, 150, size=num_pix)
    for value in draws:
        hist[value] += 1
    return hist


def test_adapthisteq_tile_mappings_are_monotone():
    """Each tile mapping is a clipped cumulative histogram, hence non-decreasing."""
    from diegest.matlab_compat import _clip_histogram, _make_mapping

    rng = np.random.default_rng(12)
    hist = _random_tile_histogram(rng)
    mapping = _make_mapping(_clip_histogram(hist, 11, 256), 2304)
    assert np.all(np.diff(mapping) >= 0.0)
    assert mapping.max() <= 1.0


def test_adapthisteq_clipping_conserves_the_pixel_count():
    """Excess above the clip limit is redistributed, never discarded."""
    from diegest.matlab_compat import _clip_histogram

    rng = np.random.default_rng(13)
    for _ in range(5):
        hist = _random_tile_histogram(rng)
        clipped = _clip_histogram(hist, 11, 256)
        assert clipped.sum() == hist.sum()
        assert clipped.max() <= 11


def test_adapthisteq_clip_limit_of_zero_flattens_the_histogram_completely():
    """clip_limit 0 gives ceil(num_pix / num_bins) per bin, i.e. a linear ramp."""
    from diegest.matlab_compat import _clip_histogram, _make_mapping

    rng = np.random.default_rng(14)
    hist = _random_tile_histogram(rng)
    clipped = _clip_histogram(hist, 9, 256)  # ceil(2304 / 256) == 9
    assert clipped.max() == 9
    mapping = _make_mapping(clipped, 2304)
    # Every bin holds exactly 9 counts, so the mapping is the exact linear ramp.
    np.testing.assert_allclose(mapping, np.arange(1, 257) * 9.0 / 2304.0, atol=1e-12)


def test_adapthisteq_increases_local_contrast():
    """A low-contrast image comes out spanning much more of [0, 1].

    The clip limit has to be loose for this: the pipeline's 0.001 caps every bin
    at ``ceil(2304 / 256) + 2 = 11`` counts, which flattens the histogram so far
    that the mapping is close to a global linear ramp.
    """
    rng = np.random.default_rng(5)
    a = 0.45 + 0.02 * rng.random((240, 240))
    out = adapthisteq(a, clip_limit=1.0)
    assert (out.max() - out.min()) > 5.0 * (a.max() - a.min())


def test_adapthisteq_clip_limit_controls_the_amount_of_equalisation():
    rng = np.random.default_rng(6)
    a = 0.4 + 0.1 * rng.random((240, 240))
    gentle = adapthisteq(a, clip_limit=0.0)
    strong = adapthisteq(a, clip_limit=1.0)
    assert gentle.std() < strong.std()


def test_adapthisteq_uses_the_fixed_range_not_the_image_extremes():
    """MATLAB's 'Range' defaults to 'full' = [0, 1] for float images.

    skimage's equalize_adapthist instead rescales each image to its own min/max,
    which makes the result depend on the image's absolute brightness. Two images
    differing only by a global offset must therefore NOT come out identical here.
    """
    rng = np.random.default_rng(7)
    base = 0.1 + 0.2 * rng.random((160, 160))
    shifted = base + 0.5
    out_base = adapthisteq(base, clip_limit=0.001)
    out_shifted = adapthisteq(shifted, clip_limit=0.001)
    assert not np.allclose(out_base, out_shifted, atol=1e-3)


def test_adapthisteq_tiling_pads_a_380_row_image_the_way_matlab_does():
    """380 rows with 8 tiles pads to 384, giving the even tile height MATLAB needs."""
    from diegest.matlab_compat import _pad_for_tiles

    padded, (pad_r, pad_c) = _pad_for_tiles(np.zeros((380, 410)), (8, 8))
    assert padded.shape == (384, 416)
    assert (pad_r, pad_c) == (2, 3)
    assert padded.shape[0] // 8 % 2 == 0
    assert padded.shape[1] // 8 % 2 == 0
