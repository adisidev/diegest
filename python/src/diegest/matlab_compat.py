"""Faithful Python re-implementations of the MATLAB primitives the pipeline relies on.

The MATLAB stage leans on a handful of MathWorks routines whose exact numerical
behaviour matters for parity: ``gradient``/``divergence`` (used by the TV flow),
``imresize`` (bicubic with antialiasing, used to normalise image height) and
``adapthisteq`` (CLAHE). Rather than substituting the nearest library equivalent
we reproduce the MATLAB algorithms here, because the substitutes differ in ways
that propagate: OpenCV's resize uses a different antialiasing kernel, and
scikit-image's ``equalize_adapthist`` contrast-stretches each image to its own
min/max whereas MATLAB always maps the fixed range [0, 1].

Every function documents the MATLAB expression it stands in for.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "gradient_xy",
    "divergence",
    "imresize",
    "adapthisteq",
    "argmax_column_major",
    "conv2_valid",
    "conv2_same_separable",
]


# --------------------------------------------------------------------------- #
# gradient / divergence
# --------------------------------------------------------------------------- #

def gradient_xy(im: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MATLAB ``[gx, gy] = gradient(im)``.

    ``gx`` differentiates along dimension 2 (columns / x), ``gy`` along
    dimension 1 (rows / y); central differences in the interior and one-sided
    differences on the border, unit spacing. ``numpy.gradient`` with
    ``edge_order=1`` implements exactly this.
    """
    gx = np.gradient(im, axis=1)
    gy = np.gradient(im, axis=0)
    return gx, gy


def divergence(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """MATLAB ``divergence(gx, gy)`` = d(gx)/dx + d(gy)/dy with unit spacing."""
    return np.gradient(gx, axis=1) + np.gradient(gy, axis=0)


# --------------------------------------------------------------------------- #
# convolution helpers
# --------------------------------------------------------------------------- #

def conv2_valid(im: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """MATLAB ``conv2(im, kernel, 'valid')``.

    MATLAB's ``conv2`` is a true convolution (kernel flipped in both axes).
    """
    from scipy.signal import convolve2d

    return convolve2d(im, kernel, mode="valid")


def conv2_same_separable(im: np.ndarray, v: np.ndarray) -> np.ndarray:
    """MATLAB ``conv2(im, outer(v, v), 'same')`` for a symmetric 1-D kernel.

    The prior-covariance kernel ``RBF2 = RBF' * RBF`` is a rank-one outer
    product of a symmetric vector, so the 2-D ``'same'`` convolution separates
    into two 1-D convolutions with zero padding. Requires odd ``len(v)`` so that
    MATLAB's notion of the "central part" is unambiguous.
    """
    from scipy.ndimage import convolve1d

    if v.size % 2 == 0:
        raise ValueError("separable 'same' convolution requires an odd kernel length")
    out = convolve1d(im, v, axis=0, mode="constant", cval=0.0)
    out = convolve1d(out, v, axis=1, mode="constant", cval=0.0)
    return out


def argmax_column_major(a: np.ndarray) -> tuple[int, int]:
    """MATLAB ``[r, c] = find(a == max(max(a)))`` taking the first hit.

    Two MATLAB behaviours to match, both of which plain ``numpy.argmax`` gets
    wrong for this purpose:

    * MATLAB scans in **column-major** order, so on ties it returns the smallest
      column first, where ``numpy.argmax`` returns the smallest row.
    * MATLAB's ``max`` **ignores NaN**, and ``NaN == x`` is false, so a NaN can
      never be selected. ``numpy.argmax`` propagates NaN and would return the
      first NaN position instead. NaNs do arise here: the greedy landmark update
      divides by a prior variance that is zero once the region of interest is
      exhausted.

    Returns 0-based indices.
    """
    flat_view = a.ravel(order="F")
    if np.isnan(flat_view).all():
        raise ValueError(
            "no non-NaN maximum: the posterior variance surface is entirely NaN, "
            "which means the region of interest holds no usable pixels "
            "(try a smaller rad_cut or fewer landmarks)"
        )
    flat = int(np.nanargmax(flat_view))
    r, c = np.unravel_index(flat, a.shape, order="F")
    return int(r), int(c)


# --------------------------------------------------------------------------- #
# imresize (bicubic, antialiasing)
# --------------------------------------------------------------------------- #

def _cubic(x: np.ndarray) -> np.ndarray:
    """MATLAB's ``images.internal.resize.cubic`` interpolation kernel."""
    absx = np.abs(x)
    absx2 = absx * absx
    absx3 = absx2 * absx
    return (1.5 * absx3 - 2.5 * absx2 + 1.0) * (absx <= 1) + (
        -0.5 * absx3 + 2.5 * absx2 - 4.0 * absx + 2.0
    ) * ((absx > 1) & (absx <= 2))


def _contributions(
    in_length: int, out_length: int, scale: float, kernel_width: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """MATLAB ``images.internal.resize.contributions``.

    Returns ``(weights, indices)`` with one row per output sample. When
    ``scale < 1`` the kernel is stretched (antialiasing), which is what MATLAB's
    default ``imresize`` does when shrinking.
    """
    if scale < 1.0:
        def h(x):
            return scale * _cubic(scale * x)

        kernel_width = kernel_width / scale
    else:
        h = _cubic

    # Output-space coordinates mapped back to input space. MATLAB uses pixel
    # centres, hence the 0.5 * (1 - 1/scale) shift.
    x = np.arange(1, out_length + 1, dtype=np.float64)
    u = x / scale + 0.5 * (1.0 - 1.0 / scale)
    left = np.floor(u - kernel_width / 2.0)
    p = int(np.ceil(kernel_width)) + 2
    indices = left[:, None] + np.arange(p, dtype=np.float64)[None, :]
    weights = h(u[:, None] - indices)
    weights = weights / weights.sum(axis=1, keepdims=True)
    # Mirror MATLAB's index clamping to the valid range.
    indices = np.clip(indices, 1, in_length).astype(np.intp) - 1
    # Drop columns that are zero for every output sample.
    keep = np.any(weights != 0, axis=0)
    return weights[:, keep], indices[:, keep]


def _resize_along_dim(
    a: np.ndarray, dim: int, weights: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    """MATLAB ``imresizemex(a, weights', indices', dim)``."""
    if dim == 0:
        gathered = a[indices, :]                       # (out, p, cols)
        return np.einsum("op,opc->oc", weights, gathered)
    gathered = a[:, indices]                           # (rows, out, p)
    return np.einsum("op,rop->ro", weights, gathered)


def imresize(im: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """MATLAB ``imresize(im, [rows cols])`` with the default bicubic kernel.

    Antialiasing is enabled (MATLAB's default for the bicubic kernel), and the
    two dimensions are resized in order of increasing scale factor, as MATLAB
    does to save memory. No clipping or rounding is applied: the input here is
    always floating point, for which MATLAB likewise returns unclipped values.
    """
    out_rows, out_cols = int(out_shape[0]), int(out_shape[1])
    in_rows, in_cols = im.shape
    scales = (out_rows / in_rows, out_cols / in_cols)
    lengths = (in_rows, in_cols)
    outs = (out_rows, out_cols)

    contrib = [
        _contributions(lengths[d], outs[d], scales[d]) for d in range(2)
    ]
    order = np.argsort(scales, kind="stable")
    work = np.asarray(im, dtype=np.float64)
    for d in order:
        work = _resize_along_dim(work, int(d), contrib[d][0], contrib[d][1])
    return work


# --------------------------------------------------------------------------- #
# adapthisteq (CLAHE)
# --------------------------------------------------------------------------- #

def _clip_histogram(hist: np.ndarray, clip_limit: int, num_bins: int) -> np.ndarray:
    """MATLAB ``adapthisteq``'s private ``clipHistogram``.

    Excess counts above ``clip_limit`` are redistributed evenly, then the
    leftover is spread one count at a time. Reproduced statement for statement
    because the leftover pass is order dependent.
    """
    hist = hist.astype(np.int64).copy()
    total_excess = int(np.sum(np.maximum(hist - clip_limit, 0)))
    avg_bin_incr = total_excess // num_bins
    upper_limit = clip_limit - avg_bin_incr

    for k in range(num_bins):
        if hist[k] > clip_limit:
            hist[k] = clip_limit
        elif hist[k] > upper_limit:
            total_excess -= clip_limit - hist[k]
            hist[k] = clip_limit
        else:
            total_excess -= avg_bin_incr
            hist[k] += avg_bin_incr

    k = 0
    # MATLAB loops until the excess is exhausted; that terminates because
    # num_bins * clip_limit >= num_pix_in_tile always leaves spare capacity. The
    # capacity check below is a guard for pathological callers, not a behavioural
    # difference: when capacity exists the loop is identical to MATLAB's.
    while total_excess > 0:
        if int(np.sum(np.maximum(clip_limit - hist, 0))) == 0:
            break
        step_size = max(num_bins // total_excess, 1)
        for m in range(k, num_bins, step_size):
            if hist[m] < clip_limit:
                hist[m] += 1
                total_excess -= 1
                if total_excess == 0:
                    break
        k += 1
        if k >= num_bins:
            k = 0
    return hist


def _make_mapping(hist: np.ndarray, num_pix_in_tile: int) -> np.ndarray:
    """MATLAB ``adapthisteq``'s private ``makeMapping`` for the uniform distribution.

    ``selectedRange`` and ``fullRange`` are both [0, 1] here because the
    pipeline always hands ``adapthisteq`` a single/double image and leaves
    ``'Range'`` at its default ``'full'``.
    """
    hist_sum = np.cumsum(hist).astype(np.float64)
    val_spread = 1.0  # selectedRange(2) - selectedRange(1)
    scale = val_spread / num_pix_in_tile
    mapping = np.minimum(0.0 + hist_sum * scale, 1.0)
    return mapping / 1.0  # mapping / fullRange(2)


def _grayxform(values: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """MATLAB's private ``grayxform`` for floating-point images in [0, 1]."""
    n = lut.size
    idx = np.rint(np.clip(values, 0.0, 1.0) * (n - 1)).astype(np.intp)
    return lut[idx]


def _pad_for_tiles(im: np.ndarray, num_tiles: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """Symmetrically pad so every tile has an even, integral size.

    MATLAB pads the image so that each dimension is divisible by the tile count
    *and* the resulting tile size is even (its bilinear interpolation pass halves
    the tile size for the border strips). We pad to the next multiple of
    ``2 * num_tiles``, splitting the padding across the two borders. For the
    pipeline's fixed height of 380 with 8x8 tiles this reproduces MATLAB exactly
    (2 rows top, 2 rows bottom, tile height 48).
    """
    pads = []
    for d in range(2):
        period = 2 * num_tiles[d]
        total = (-im.shape[d]) % period
        pads.append((total // 2, total - total // 2))
    padded = np.pad(im, pads, mode="symmetric")
    return padded, (pads[0][0], pads[1][0])


def adapthisteq(
    im: np.ndarray,
    clip_limit: float = 0.01,
    num_tiles: tuple[int, int] = (8, 8),
    num_bins: int = 256,
) -> np.ndarray:
    """MATLAB ``adapthisteq(im, 'ClipLimit', clip_limit)`` for float images in [0, 1].

    Implements the MathWorks algorithm: an ``num_tiles`` grid of contextual
    regions, per-tile clipped histogram equalisation against the *fixed* range
    [0, 1] (not the image's own min/max), and bilinear interpolation of the four
    surrounding tile mappings for every pixel.
    """
    dtype = im.dtype
    work = np.asarray(im, dtype=np.float64)
    padded, (pad_r, pad_c) = _pad_for_tiles(work, num_tiles)
    dim_i = padded.shape
    dim_tile = (dim_i[0] // num_tiles[0], dim_i[1] // num_tiles[1])
    num_pix_in_tile = dim_tile[0] * dim_tile[1]

    min_clip_limit = int(np.ceil(num_pix_in_tile / num_bins))
    abs_clip_limit = min_clip_limit + int(
        round(clip_limit * (num_pix_in_tile - min_clip_limit))
    )

    # --- per-tile mappings -------------------------------------------------
    quantised = np.rint(np.clip(padded, 0.0, 1.0) * (num_bins - 1)).astype(np.intp)
    mappings: list[list[np.ndarray]] = []
    for row in range(num_tiles[0]):
        row_maps = []
        r0 = row * dim_tile[0]
        for col in range(num_tiles[1]):
            c0 = col * dim_tile[1]
            tile = quantised[r0 : r0 + dim_tile[0], c0 : c0 + dim_tile[1]]
            hist = np.bincount(tile.ravel(), minlength=num_bins)
            hist = _clip_histogram(hist, abs_clip_limit, num_bins)
            row_maps.append(_make_mapping(hist, num_pix_in_tile))
        mappings.append(row_maps)

    # --- bilinear interpolation of the mappings ----------------------------
    out = np.zeros_like(padded)
    img_tile_row = 0
    for k in range(num_tiles[0] + 1):
        if k == 0:
            n_rows = dim_tile[0] // 2
            map_rows = (0, 0)
        elif k == num_tiles[0]:
            n_rows = dim_tile[0] - dim_tile[0] // 2
            map_rows = (num_tiles[0] - 1, num_tiles[0] - 1)
        else:
            n_rows = dim_tile[0]
            map_rows = (k - 1, k)

        img_tile_col = 0
        for l in range(num_tiles[1] + 1):
            if l == 0:
                n_cols = dim_tile[1] // 2
                map_cols = (0, 0)
            elif l == num_tiles[1]:
                n_cols = dim_tile[1] - dim_tile[1] // 2
                map_cols = (num_tiles[1] - 1, num_tiles[1] - 1)
            else:
                n_cols = dim_tile[1]
                map_cols = (l - 1, l)

            ul = mappings[map_rows[0]][map_cols[0]]
            ur = mappings[map_rows[0]][map_cols[1]]
            bl = mappings[map_rows[1]][map_cols[0]]
            br = mappings[map_rows[1]][map_cols[1]]

            block = quantised[
                img_tile_row : img_tile_row + n_rows,
                img_tile_col : img_tile_col + n_cols,
            ]
            row_w = np.arange(n_rows, dtype=np.float64)[:, None]
            col_w = np.arange(n_cols, dtype=np.float64)[None, :]
            row_rev = np.arange(n_rows, 0, -1, dtype=np.float64)[:, None]
            col_rev = np.arange(n_cols, 0, -1, dtype=np.float64)[None, :]
            norm = float(n_rows * n_cols)

            out[
                img_tile_row : img_tile_row + n_rows,
                img_tile_col : img_tile_col + n_cols,
            ] = (
                row_rev * (col_rev * ul[block] + col_w * ur[block])
                + row_w * (col_rev * bl[block] + col_w * br[block])
            ) / norm

            img_tile_col += n_cols
        img_tile_row += n_rows

    unpadded = out[pad_r : pad_r + work.shape[0], pad_c : pad_c + work.shape[1]]
    return unpadded.astype(dtype, copy=False)
