"""RBF kernels driving the Gaussian-process landmark selection.

Port of ``matlab/pipeline/helper_functions/RBF_diag.m``, ``RBF_mix.m`` and
``stacked_RBF_mixes.m``.

Writing ``g(t) = exp(-t^2 / (2 l^2))`` for the RBF with length scale ``l`` and
``x = 0 ... 2c``:

* ``RBF_diag``  ``RBF2[a, b] = g(a - c)^2 * g(b - c)^2`` -- the *squared* kernel
  (the MATLAB comment notes the "extra factor 2" in the exponent), used to build
  the GP prior variance ``trace(K W K)``.
* ``RBF_mix(sx, sy)`` ``= g(a-c) g(b-c) * g(a-c-sx) g(b-c-sy)`` -- the product of
  the kernel centred at the offset ``(sx, sy)`` with the kernel centred at 0,
  used to build the cross-covariance ``(K W K)[p, p + (sx, sy)]``.
* ``stacked_RBF_mixes`` stacks every offset in ``[-c, c]^2`` into a 3-D array with
  MATLAB's linear index ``(j + c) * (2c + 1) + k + c + 1``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["rbf_1d", "rbf_diag", "rbf_mix", "stacked_rbf_mixes", "shift_matrix"]


def rbf_1d(length_scale: float, c: int) -> np.ndarray:
    """``exp(-(x - c)^2 / (2 l^2))`` for ``x = 0 ... 2c``."""
    x = np.arange(0, 2 * c + 1, dtype=np.float64)
    return np.exp((-1.0 / (2.0 * length_scale**2)) * (x - c) ** 2)


def rbf_diag(length_scale: float, c: int) -> np.ndarray:
    """MATLAB ``RBF_diag(l, c)``: the 2-D squared-RBF kernel, shape (2c+1, 2c+1)."""
    x = np.arange(0, 2 * c + 1, dtype=np.float64)
    rbf = np.exp((-2.0 / (2.0 * length_scale**2)) * (x - c) ** 2)
    return np.outer(rbf, rbf)


def rbf_diag_1d(length_scale: float, c: int) -> np.ndarray:
    """The separable 1-D factor of :func:`rbf_diag` (``outer(v, v) == rbf_diag``)."""
    x = np.arange(0, 2 * c + 1, dtype=np.float64)
    return np.exp((-2.0 / (2.0 * length_scale**2)) * (x - c) ** 2)


def rbf_mix(sx: int, sy: int, length_scale: float, c: int) -> np.ndarray:
    """MATLAB ``RBF_mix(sx, sy, l, c)``.

    ``sx`` shifts along the first (row) axis, ``sy`` along the second (column)
    axis, matching the MATLAB outer product ``RBF1d_sx' * RBF1d_sy``.
    """
    x = np.arange(0, 2 * c + 1, dtype=np.float64)
    base = np.exp((-1.0 / (2.0 * length_scale**2)) * (x - c) ** 2)
    rbf2d_0 = np.outer(base, base)
    shifted_x = np.exp((-1.0 / (2.0 * length_scale**2)) * (x - c - sx) ** 2)
    shifted_y = np.exp((-1.0 / (2.0 * length_scale**2)) * (x - c - sy) ** 2)
    return rbf2d_0 * np.outer(shifted_x, shifted_y)


def stacked_rbf_mixes(length_scale: float, c: int) -> np.ndarray:
    """MATLAB ``stacked_RBF_mixes(l, c)``, shape (2c+1, 2c+1, (2c+1)^2).

    The third index follows MATLAB's ``(j + c) * (2c + 1) + k + c + 1`` with the
    trailing ``+ 1`` dropped for 0-based indexing.
    """
    side = 2 * c + 1
    out = np.empty((side, side, side * side), dtype=np.float64)
    for j in range(-c, c + 1):
        for k in range(-c, c + 1):
            out[:, :, (j + c) * side + (k + c)] = rbf_mix(j, k, length_scale, c)
    return out


def shift_matrix(length_scale: float, c: int) -> np.ndarray:
    """The matrix ``A[m, a] = g(a - m)`` that makes the mixed kernels separable.

    ``stacked_RBF_mixes`` exists only to evaluate, for every offset ``(j, k)``,

        ``KW_s[j+c, k+c] = sum_{a,b} W[a, b] G0[a, b] g(a - (j+c)) g(b - (k+c))``

    where ``W`` is the Laplacian-weight window and ``G0[a, b] = g(a-c) g(b-c)``.
    That double sum is separable, so the whole ``(2c+1)^2``-fold loop in
    ``prepare_images.m`` collapses to ``A @ (W * G0) @ A`` with ``A`` this
    symmetric Toeplitz matrix. Mathematically identical, but ~4 orders of
    magnitude cheaper than the MATLAB triple loop.
    """
    idx = np.arange(0, 2 * c + 1, dtype=np.float64)
    return np.exp(-((idx[None, :] - idx[:, None]) ** 2) / (2.0 * length_scale**2))
