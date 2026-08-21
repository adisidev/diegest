"""Gaussian-process keypoint (landmark) selection.

Port of the private functions in ``matlab/pipeline/helper_functions/prepare_images.m``:
``im_cut``, ``im_to_width``, ``get_w_laplace``, ``get_KWtrace`` and ``get_lms``.

What the MATLAB code actually computes
--------------------------------------
Let ``k`` be the RBF with length scale ``l`` and ``w`` the Laplacian response of
the preprocessed image (an "interest weight" per pixel). Treat ``w`` as a
diagonal weighting of a GP prior whose covariance is ``K W K``, i.e.

    ``(K W K)[p, q] = sum_r w[r] k(p, r) k(r, q)``.

* ``get_KWtrace`` computes the *diagonal* of that matrix, ``S[p] = (K W K)[p, p]``,
  as ``conv2(w_cut, RBF2, 'same')`` where ``RBF2`` is the squared RBF. This is the
  GP prior variance surface. ``w_cut`` first zeroes everything outside a disc of
  radius ``(min(H, W) - rad_cut) / 2`` centred on the image, which removes the
  coin edge and legend ring.
* ``get_lms`` then greedily picks ``n_landmarks`` maxima of the *posterior*
  variance surface. After selecting ``p*`` it applies the rank-one Schur
  complement update over a ``(2c+1) x (2c+1)`` window around ``p*``:

      ``S[q] <- S[q] - (K W K)[p*, q]^2 / (K W K)[p*, p*]``

  which is exactly the drop in GP posterior variance from observing ``p*``. The
  cross-covariances ``(K W K)[p*, q]`` are the ``KW_s`` block, built in MATLAB by
  a ``(2c+1)^2``-fold loop over the stacked mixed kernels.

Two faithful-but-noteworthy details of the MATLAB code, reproduced here:

1. The normaliser ``K`` is read from the *prior* surface ``KWtrace``, not from the
   running posterior ``S``. A textbook greedy GP would use the posterior value.
   We keep MATLAB's choice.
2. ``w`` comes from a ``'valid'`` convolution, so it is 2 pixels smaller than the
   image in each dimension and its index ``(r, c)`` is centred on image pixel
   ``(r+1, c+1)``. The landmark indices are nonetheless handed to SIFT as image
   coordinates, so every keypoint sits one pixel up and to the left of the
   Laplacian window that selected it. It is a uniform shift applied to every
   image, hence harmless -- and reproducing it keeps descriptor supports aligned
   with the MATLAB run.
"""

from __future__ import annotations

import numpy as np

from .kernels import rbf_diag_1d, shift_matrix
from .matlab_compat import (
    argmax_column_major,
    conv2_same_separable,
    conv2_valid,
    imresize,
)

__all__ = [
    "im_cut",
    "im_to_height",
    "laplace_weights",
    "kw_trace",
    "get_landmarks",
    "LandmarkKernels",
]

_LAPLACE_KERNEL = np.array([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]])


def im_cut(im: np.ndarray) -> np.ndarray:
    """MATLAB ``im_cut(im)``: drop rows and columns that are perfectly constant.

    The MATLAB source first does ``im_temp(im_temp > 200) = 255`` "since for some
    images the white outside is not really white". That threshold assumes 0-255
    pixel values, but both dataset loaders divide by 255 before the pipeline
    sees the image, so on real input the statement never fires. We reproduce the
    effective behaviour (it is a no-op for images in [0, 1]) and keep the
    threshold only for inputs that really are in 0-255.
    """
    im_temp = im.copy()
    im_temp[im_temp > 200] = 255

    row_keep = np.any(np.diff(im_temp, axis=1) != 0, axis=1)
    col_keep = np.any(np.diff(im_temp, axis=0) != 0, axis=0)
    return im[row_keep, :][:, col_keep]


def im_to_height(im: np.ndarray, height: int) -> np.ndarray:
    """MATLAB ``im_to_width(im, height)`` -- scales to a fixed *height*.

    The function name is a leftover from an earlier version that fixed the width;
    the MATLAB comment says as much. Aspect ratio is preserved with MATLAB's
    rounding of the derived width.
    """
    width = int(round(im.shape[1] * (height / im.shape[0])))
    return imresize(im, (height, width))


def laplace_weights(im: np.ndarray) -> np.ndarray:
    """MATLAB ``get_w_laplace(im)``: ``10 * abs(conv2(im, laplacian, 'valid'))``."""
    return 10.0 * np.abs(conv2_valid(im, _LAPLACE_KERNEL))


def kw_trace(w: np.ndarray, rbf_diag_vector: np.ndarray, rad_cut: float) -> np.ndarray:
    """MATLAB ``get_KWtrace(w, RBF2, rad_cut)``.

    ``rbf_diag_vector`` is the separable 1-D factor of ``RBF2`` (see
    :func:`diegest.kernels.rbf_diag_1d`); ``outer(v, v) == RBF2`` so the 2-D
    ``'same'`` convolution splits into two 1-D passes.
    """
    rows, cols = w.shape
    j = np.arange(1, cols + 1, dtype=np.float64)[None, :]  # meshgrid column index
    k = np.arange(1, rows + 1, dtype=np.float64)[:, None]  # meshgrid row index
    radius = (min(rows, cols) - rad_cut) / 2.0
    mask = ((j - cols / 2.0) ** 2 + (k - rows / 2.0) ** 2) <= radius**2
    w_cut = w * mask
    return conv2_same_separable(w_cut, rbf_diag_vector)


class LandmarkKernels:
    """Precomputed kernels for :func:`get_landmarks`, shared across all images."""

    __slots__ = ("length_scale", "c", "rbf_diag_vector", "shift", "gaussian_window")

    def __init__(self, length_scale: float, c: int) -> None:
        self.length_scale = length_scale
        self.c = c
        self.rbf_diag_vector = rbf_diag_1d(length_scale, c)
        self.shift = shift_matrix(length_scale, c)
        # G0[a, b] = g(a - c) g(b - c); row c of the shift matrix is g(a - c).
        centre = self.shift[c]
        self.gaussian_window = np.outer(centre, centre)


def get_landmarks(
    im: np.ndarray,
    n_landmarks: int,
    kernels: LandmarkKernels,
    rad_cut: float,
) -> np.ndarray:
    """MATLAB ``get_lms(im, no_of_lms, c, RBF2, R, rad_cut)``.

    Returns an ``(n_landmarks, 2)`` integer array of 0-based ``(row, col)``
    indices into the Laplacian-weight array ``w``. MATLAB returns the transpose
    with 1-based indices; the ordering of the landmarks (greedy selection order)
    is identical.
    """
    if n_landmarks < 1:
        return np.empty((0, 2), dtype=np.intp)

    c = kernels.c
    side = 2 * c + 1
    im = np.asarray(im, dtype=np.float64)

    w = laplace_weights(im)
    prior = kw_trace(w, kernels.rbf_diag_vector, rad_cut)

    w_pad = np.pad(w, c, mode="constant", constant_values=0.0)

    row, col = argmax_column_major(prior)
    rows_out = np.empty(n_landmarks, dtype=np.intp)
    cols_out = np.empty(n_landmarks, dtype=np.intp)
    rows_out[0] = row
    cols_out[0] = col

    normaliser = prior[row, col]
    surface = prior.copy()

    # A zero normaliser means the prior variance at the selected point is zero,
    # which happens when n_landmarks exceeds the number of pixels inside the
    # region of interest with any Laplacian response. MATLAB divides by zero
    # there just as silently, so stay quiet rather than diverge.
    for i in range(1, n_landmarks):
        # KW_s[m, n] = (K W K)[p*, p* + (m - c, n - c)] over the local window.
        window = w_pad[row : row + side, col : col + side] * kernels.gaussian_window
        kw_s = kernels.shift @ window @ kernels.shift

        padded = np.pad(surface, c, mode="constant", constant_values=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            padded[row : row + side, col : col + side] -= (kw_s * kw_s) / normaliser
        surface = padded[c:-c, c:-c]

        row, col = argmax_column_major(surface)
        rows_out[i] = row
        cols_out[i] = col
        normaliser = prior[row, col]

    return np.stack((rows_out, cols_out), axis=1)
