"""MATLAB-compatible Procrustes analysis.

``get_proc_and_n_matches.m`` calls ``procrustes(Pf, Qf, 'reflection', false)`` from
the Statistics and Machine Learning Toolbox and uses two of its outputs: the
standardised dissimilarity ``d`` and the rotation angle
``atan2(tr.T(1,2), tr.T(1,1))``.

``scipy.spatial.procrustes`` is *not* equivalent: it standardises both
configurations to unit norm (so it is symmetric, whereas MATLAB normalises by the
dispersion of ``X`` only), always allows reflections, and does not expose the
transform. We therefore reproduce the MATLAB routine, including its
reflection-suppression branch and its degenerate (constant-configuration) cases.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ProcrustesResult", "procrustes"]


@dataclass
class ProcrustesResult:
    dissimilarity: float
    rotation: float           # atan2(T[0, 1], T[0, 0]), MATLAB's `rotation`
    scale: float
    transform: np.ndarray     # the orthogonal matrix T


_IDENTITY = np.eye(2)


def procrustes(x: np.ndarray, y: np.ndarray, reflection: bool = False) -> ProcrustesResult:
    """MATLAB ``[d, ~, tr] = procrustes(X, Y, 'reflection', reflection)``.

    Finds the similarity transform (scaling, rotation, translation; reflection
    only if ``reflection`` is True) of ``Y`` that best matches ``X``, and returns
    ``d = 1 - traceTA^2``, the sum of squared residuals normalised by the
    dispersion of ``X``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("X and Y must have the same shape")

    n = x.shape[0]
    if n == 0:
        # MATLAB errors here; the caller always overrides the result with Inf.
        return ProcrustesResult(float("nan"), 0.0, 0.0, _IDENTITY.copy())

    mu_x = x.mean(axis=0)
    mu_y = y.mean(axis=0)
    x0 = x - mu_x
    y0 = y - mu_y

    ssq_x = np.sum(x0**2, axis=0)
    ssq_y = np.sum(y0**2, axis=0)
    eps = np.finfo(np.float64).eps
    const_x = bool(np.all(ssq_x <= np.abs(eps * n * mu_x) ** 2))
    const_y = bool(np.all(ssq_y <= np.abs(eps * n * mu_y) ** 2))
    ssq_x_total = float(ssq_x.sum())
    ssq_y_total = float(ssq_y.sum())

    if not const_x and not const_y:
        norm_x = np.sqrt(ssq_x_total)
        norm_y = np.sqrt(ssq_y_total)
        x0 = x0 / norm_x
        y0 = y0 / norm_y

        a = x0.T @ y0
        u, s, vt = np.linalg.svd(a)
        # MATLAB's [L, D, M] = svd(A) means A = L*D*M', so L = u, M = vt.T.
        left, right = u, vt.T
        t = right @ left.T
        if not reflection and np.linalg.det(t) < 0:
            s = s.copy()
            s[-1] = -s[-1]
            left = left.copy()
            left[:, -1] = -left[:, -1]
            t = right @ left.T
        trace_ta = float(s.sum())

        d = 1.0 - trace_ta**2
        b = trace_ta * norm_x / norm_y
    elif const_x:
        d = 0.0
        t = _IDENTITY.copy()
        b = 0.0
    else:
        d = 1.0
        t = _IDENTITY.copy()
        b = 0.0

    rotation = float(np.arctan2(t[0, 1], t[0, 0]))
    return ProcrustesResult(float(d), rotation, float(b), t)
