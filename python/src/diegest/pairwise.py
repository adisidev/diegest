"""Pairwise dissimilarities and their combination into the final distance matrix.

Ports ``matlab/pipeline/helper_functions/get_proc_and_n_matches.m`` and the
final min-max combination block of ``main.m``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .matching import filter_matches, prematches_for_descriptors
from .procrustes import procrustes

__all__ = ["MatchParams", "proc_and_n_matches_row", "combine_distances"]


@dataclass(frozen=True)
class MatchParams:
    """The matching constants from ``main.m``."""

    thresh: float = 1.3           # vl_ubcmatch ratio threshold (on squared distances)
    filter_thresh: float = 0.2    # geometric filter displacement fraction
    img_width: float = 380.0      # main.m sets img_width = img_height
    img_height: float = 380.0
    rotation_limit: float = math.pi / 3.0


def proc_and_n_matches_row(
    i: int,
    frames: list[np.ndarray],
    descriptors: list[np.ndarray],
    params: MatchParams,
) -> tuple[np.ndarray, np.ndarray]:
    """MATLAB ``get_proc_and_n_matches(n_images, i, fN, dN, ...)`` for row ``i``.

    Fills entries ``j > i`` of one row of the upper-triangular ``proc`` and
    ``n_matches`` matrices; the rest stay at zero, exactly as in MATLAB.

    The MATLAB control flow has two edge cases that are easy to "fix" by accident
    and are deliberately preserved:

    * geometric filtering only runs when there are **more than three**
      pre-matches, so a pair with exactly three pre-matches keeps
      ``n_matches = 0`` while ``proc`` is still computed from the unfiltered set;
    * a pair is declared maximally dissimilar (``proc = Inf``, ``n_matches = 0``)
      unless more than two matches survive *and* the fitted rotation is below
      ``pi / 3``. With two or fewer points Procrustes can drive the residual to
      zero and would spuriously claim a perfect match.
    """
    n = len(frames)
    proc = np.zeros(n, dtype=np.float64)
    n_matches = np.zeros(n, dtype=np.float64)

    frames_i = frames[i]
    desc_i = descriptors[i]

    for j in range(i + 1, n):
        pf, qf, _ = prematches_for_descriptors(
            frames_i, desc_i, frames[j], descriptors[j], params.thresh
        )

        if pf.shape[0] > 3:
            pf, qf = filter_matches(
                pf, qf, params.img_width, params.img_height, params.filter_thresh
            )
            n_matches[j] = pf.shape[0]

        result = procrustes(pf, qf, reflection=False)
        proc[j] = result.dissimilarity

        if not (pf.shape[0] > 2 and abs(result.rotation) < params.rotation_limit):
            proc[j] = np.inf
            n_matches[j] = 0.0

    return proc, n_matches


def combine_distances(proc: np.ndarray, n_matches: np.ndarray) -> np.ndarray:
    """The final combination block of ``main.m``.

    ``T1 = log(proc + 1e-5)`` and ``T2 = 1 / n_matches`` are each brought to
    [0, 1] by an affine min-max transform whose maximum is taken over the
    **finite** entries only, so ``Inf`` entries (maximally dissimilar pairs, and
    the whole lower triangle and diagonal where ``n_matches == 0``) map to ``Inf``
    and land above the [0, 1] range. The two are then averaged.

    The result is therefore *not* symmetric: only the strict upper triangle holds
    real distances, and the R clustering stage symmetrises it (``diag <- 0``,
    lower triangle zeroed, ``distM + t(distM)``, ``Inf -> 1.01``).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.log(proc + 0.00001)
        t2 = 1.0 / n_matches

    t1_min = float(np.min(t1))
    t1_max = float(np.max(t1[np.isfinite(t1)]))
    t2_min = float(np.min(t2))
    t2_max = float(np.max(t2[np.isfinite(t2)]))

    # A degenerate zero-range ingredient divides by zero; MATLAB produces NaN
    # here without complaint, so stay quiet too.
    with np.errstate(divide="ignore", invalid="ignore"):
        t1n = (t1 - t1_min) / (t1_max - t1_min)
        t2n = (t2 - t2_min) / (t2_max - t2_min)
        return (t1n + t2n) / 2.0
