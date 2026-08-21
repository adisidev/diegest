"""Adaptive total-variation denoising.

Port of ``matlab/pipeline/misc_functions/adaptTVdenoise.m``, ``tv_norm.m`` and
``divergence_of_normalised_gradient.m``.

This is *not* Chambolle TV denoising and ``skimage.restoration.denoise_tv_chambolle``
is not a drop-in substitute. The MATLAB routine runs an explicit **total-variation
flow** (mean-curvature motion): it repeatedly takes an Euler step along the
divergence of the normalised gradient,

    ``u <- u + step * div( grad u / sqrt(|grad u|^2 + eps^2) )``

with ``eps = 0.01`` and ``step = eps / 4 = 0.0025``, stopping as soon as the TV
seminorm has fallen to ``thresh_scale`` times its initial value, or after 100
iterations. So ``thresh_scale`` is a *target TV ratio*, not a regularisation
weight: 0.8 means "diffuse until 20% of the total variation is gone". Chambolle's
algorithm solves a completely different (ROF) variational problem and its weight
parameter has no comparable meaning, so we implement the flow directly.

``tv_norm`` is reproduced verbatim including its idiosyncratic normalisation
(``im + min(im)`` rather than ``im - min(im)``, divided by ``max`` of the
*original* array). Because the normalisation is affine in ``im`` the seminorm is
just ``sum |grad im| / max(im)``, but ``max(im)`` drifts as the flow proceeds and
therefore participates in the stopping rule, so we keep the expression as-is.
"""

from __future__ import annotations

import numpy as np

from .matlab_compat import divergence, gradient_xy

__all__ = ["tv_norm", "divergence_of_normalised_gradient", "adapt_tv_denoise"]

TV_EPS = 0.01
TV_MAX_ITERS = 100


def tv_norm(im: np.ndarray) -> float:
    """MATLAB ``tv_norm(im)``."""
    im1 = im + im.min()
    im1 = im1 / im.max()
    gx, gy = gradient_xy(im1)
    gnorm = np.sqrt(gx * gx + gy * gy)
    return float(gnorm.sum())


def divergence_of_normalised_gradient(im: np.ndarray, eps: float) -> np.ndarray:
    """MATLAB ``divergence_of_normalised_gradient(im, eps)``."""
    dx, dy = gradient_xy(im)
    gnorm = np.sqrt(dx * dx + dy * dy + eps * eps)
    return divergence(dx / gnorm, dy / gnorm)


def adapt_tv_denoise(
    im: np.ndarray,
    thresh_scale: float,
    eps: float = TV_EPS,
    max_iters: int = TV_MAX_ITERS,
) -> np.ndarray:
    """MATLAB ``adaptTVdenoise(im, thresh_scale)``.

    Runs the TV flow until ``TV(out) <= thresh_scale * TV(im)`` or ``max_iters``
    steps have been taken, whichever comes first.
    """
    out = im
    tvn = tv_norm(im)
    target = tvn * thresh_scale
    step = eps / 4.0
    iters = max_iters
    while tvn > target and iters > 0:
        out = out + step * divergence_of_normalised_gradient(out, eps).astype(
            out.dtype, copy=False
        )
        tvn = tv_norm(out)
        iters -= 1
    return out
