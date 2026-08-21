"""Descriptor pre-matching and in-house geometric filtering.

Ports ``matlab/pipeline/helper_functions/prematches_for_descriptors.m`` (which
wraps VLFeat's ``vl_ubcmatch``) and ``filter_matches.m``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ubcmatch", "prematches_for_descriptors", "filter_matches"]


def ubcmatch(d1: np.ndarray, d2: np.ndarray, thresh: float = 1.5):
    """VLFeat ``vl_ubcmatch(D1, D2, THRESH)``.

    For every descriptor of ``d1`` finds the nearest and second-nearest
    descriptor in ``d2`` and keeps the match when
    ``thresh * best <= second``. Two details of the VLFeat implementation matter
    and are reproduced here:

    * the comparison is on **squared** Euclidean distances, not distances -- the
      C loop accumulates ``delta * delta`` and tests
      ``thresh * best < second_best``. With the pipeline's ``thresh = 1.3`` this
      is a distance ratio of ``sqrt(1.3) ~ 1.14``, not 1.3;
    * the test is strict (``<``), and the returned score is the squared distance
      of the accepted match.

    Parameters
    ----------
    d1, d2:
        ``(n, 128)`` descriptor arrays (rows are descriptors -- note MATLAB and
        VLFeat store descriptors in *columns*).

    Returns
    -------
    ``(idx1, idx2, scores)`` with ``idx1`` ascending, mirroring VLFeat's output
    ordering.
    """
    a = np.asarray(d1, dtype=np.float64)
    b = np.asarray(d2, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        empty_i = np.empty(0, dtype=np.intp)
        return empty_i, empty_i.copy(), np.empty(0, dtype=np.float64)

    # Squared Euclidean distances via the |a|^2 - 2 a.b + |b|^2 expansion. The
    # descriptors are small non-negative integers, so float64 accumulation is
    # exact enough that ties break identically to the direct sum.
    sq = (
        np.einsum("ij,ij->i", a, a)[:, None]
        - 2.0 * (a @ b.T)
        + np.einsum("ij,ij->i", b, b)[None, :]
    )
    np.maximum(sq, 0.0, out=sq)

    if b.shape[0] < 2:
        best_idx = np.zeros(a.shape[0], dtype=np.intp)
        best = sq[:, 0]
        second = np.full(a.shape[0], np.inf)
    else:
        part = np.argpartition(sq, 1, axis=1)[:, :2]
        rows = np.arange(a.shape[0])[:, None]
        cand = sq[rows, part]
        order = np.argsort(cand, axis=1, kind="stable")
        best_idx = part[rows, order][:, 0]
        best = cand[rows, order][:, 0]
        second = cand[rows, order][:, 1]

    keep = (thresh * best) < second
    idx1 = np.flatnonzero(keep).astype(np.intp)
    idx2 = best_idx[keep].astype(np.intp)
    return idx1, idx2, best[keep]


def prematches_for_descriptors(
    frames_i: np.ndarray,
    desc_i: np.ndarray,
    frames_j: np.ndarray,
    desc_j: np.ndarray,
    thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MATLAB ``prematches_for_descriptors(fI, dI, fJ, dJ, thresh)``.

    After the ratio test, matches are sorted by ascending descriptor distance and
    de-duplicated on the *second* image's keypoint index, keeping the smallest
    distance ("only the strongest match is retained"). MATLAB's ``unique``
    returns the surviving rows in ascending order of that index, not of the
    score, and we reproduce that ordering -- it does not affect any downstream
    quantity but keeps the intermediate arrays comparable.

    Returns ``(P, Q, scores)`` where ``P``/``Q`` are ``(m, 2)`` arrays of matched
    ``(x, y)`` coordinates in image i and j.
    """
    idx1, idx2, scores = ubcmatch(desc_i, desc_j, thresh)
    if idx1.size == 0:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)

    order = np.argsort(scores, kind="stable")  # MATLAB sortrows is stable
    idx1, idx2, scores = idx1[order], idx2[order], scores[order]

    # unique(...,'rows') on the image-j index: the first (i.e. lowest-score)
    # occurrence wins, and the surviving rows come out ordered by that index.
    # numpy's return_index likewise reports first occurrences, ordered by value.
    _, keep = np.unique(idx2, return_index=True)

    idx1, idx2, scores = idx1[keep], idx2[keep], scores[keep]
    return frames_i[idx1, :2], frames_j[idx2, :2], scores


def filter_matches(
    p: np.ndarray,
    q: np.ndarray,
    img_width: float,
    img_height: float,
    filter_thresh: float,
) -> tuple[np.ndarray, np.ndarray]:
    """MATLAB ``filter_matches(Pm, Qm, img_width, img_height, filter_thresh)``.

    Three stages, all reproduced literally:

    1. **Displacement bound.** Drop any match whose displacement ``q - p`` exceeds
       ``filter_thresh`` times the image dimensions in either coordinate
       (strict ``<``).
    2. **Opportunistic tightening.** Halve the bound; if *more than half* the
       remaining matches still satisfy it, keep only those. Otherwise leave the
       set alone.
    3. **Per-quadrant direction consistency.** Classify each match by the image
       quadrant of its source point and by the Cartesian quadrant of its
       displacement. For each image quadrant in turn, keep only the displacement
       quadrant with the largest sum of *reciprocal* L1 displacement lengths --
       i.e. the direction that the shortest, most trustworthy displacements
       agree on. Note the quadrant tests use mixed strict/non-strict comparisons
       exactly as in MATLAB, so points exactly on a midline can fall into no
       quadrant (label 0) and are then never eliminated.

    The loop runs over image quadrants sequentially and re-filters the working
    set each time, so later quadrants see the survivors of earlier ones. That
    ordering is preserved.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape[0] == 0:
        return p, q

    max_x = img_width * filter_thresh
    max_y = img_height * filter_thresh

    idx = np.arange(p.shape[0])
    disp = q - p
    keep = (np.abs(disp[:, 0]) < max_x) & (np.abs(disp[:, 1]) < max_y)
    idx = idx[keep]
    disp = disp[keep]

    half_x, half_y = 0.5 * max_x, 0.5 * max_y
    tighter = (np.abs(disp[:, 0]) < half_x) & (np.abs(disp[:, 1]) < half_y)
    if tighter.sum() > 0.5 * idx.shape[0]:
        idx = idx[tighter]
        disp = disp[tighter]

    if idx.shape[0] == 0:
        return p[idx], q[idx]

    pf = p[idx]
    img_x = img_width * 0.5
    img_y = img_height * 0.5

    image_quadrant = np.zeros(idx.shape[0], dtype=np.int64)
    image_quadrant[(pf[:, 0] > img_x) & (pf[:, 1] >= img_y)] = 1
    image_quadrant[(pf[:, 0] <= img_x) & (pf[:, 1] > img_y)] = 2
    image_quadrant[(pf[:, 0] < img_x) & (pf[:, 1] <= img_y)] = 3
    image_quadrant[(pf[:, 0] >= img_x) & (pf[:, 1] < img_y)] = 4

    disp_quadrant = np.zeros(idx.shape[0], dtype=np.int64)
    disp_quadrant[(disp[:, 0] > 0) & (disp[:, 1] >= 0)] = 1
    disp_quadrant[(disp[:, 0] <= 0) & (disp[:, 1] > 0)] = 2
    disp_quadrant[(disp[:, 0] < 0) & (disp[:, 1] <= 0)] = 3
    disp_quadrant[(disp[:, 0] >= 0) & (disp[:, 1] < 0)] = 4

    l1 = np.abs(disp[:, 0]) + np.abs(disp[:, 1])

    for i in range(1, 5):
        keep_quadrant = 0
        max_sum = 0.0
        for j in range(1, 5):
            sel = (image_quadrant == i) & (disp_quadrant == j)
            if not np.any(sel):
                continue
            with np.errstate(divide="ignore"):
                current = float(np.sum(1.0 / l1[sel]))
            if current > max_sum:
                max_sum = current
                keep_quadrant = j
        survive = (image_quadrant != i) | (
            (image_quadrant == i) & (disp_quadrant == keep_quadrant)
        )
        idx = idx[survive]
        image_quadrant = image_quadrant[survive]
        disp_quadrant = disp_quadrant[survive]
        l1 = l1[survive]

    return p[idx], q[idx]
