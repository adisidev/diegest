"""Ratio-test pre-matching and geometric filtering on synthetic correspondences."""

from __future__ import annotations

import numpy as np
import pytest

from diegest.matching import filter_matches, prematches_for_descriptors, ubcmatch


# --------------------------------------------------------------------------- #
# vl_ubcmatch
# --------------------------------------------------------------------------- #

def _basis(dim: int, index: int, scale: float = 1.0) -> np.ndarray:
    v = np.zeros(dim)
    v[index] = scale
    return v


def test_ubcmatch_accepts_a_distinctive_match():
    d1 = np.array([_basis(4, 0, 100.0)])
    d2 = np.array([_basis(4, 0, 100.0), _basis(4, 1, 100.0)])
    idx1, idx2, scores = ubcmatch(d1, d2, 1.3)
    assert idx1.tolist() == [0]
    assert idx2.tolist() == [0]
    assert scores[0] == pytest.approx(0.0)


def test_ubcmatch_rejects_an_ambiguous_match():
    """Two equally close candidates fail the ratio test."""
    d1 = np.array([[10.0, 0.0]])
    d2 = np.array([[0.0, 0.0], [20.0, 0.0]])
    idx1, _, _ = ubcmatch(d1, d2, 1.3)
    assert idx1.size == 0


def test_ubcmatch_threshold_applies_to_squared_distances():
    """VLFeat compares thresh * best_sq < second_sq, not the distances.

    With best distance 1 and second distance 1.2 the *squared* ratio is 1.44, so
    thresh = 1.3 accepts, while a distance-ratio reading of thresh would reject.
    """
    d1 = np.array([[0.0, 0.0]])
    d2 = np.array([[1.0, 0.0], [1.2, 0.0]])
    accepted, _, _ = ubcmatch(d1, d2, 1.3)
    assert accepted.size == 1
    # 1.44 < 1.5, so the VLFeat default threshold rejects the same pair.
    rejected, _, _ = ubcmatch(d1, d2, 1.5)
    assert rejected.size == 0


def test_ubcmatch_test_is_strict():
    """thresh * best < second, so exact equality is rejected."""
    d1 = np.array([[0.0, 0.0]])
    d2 = np.array([[1.0, 0.0], [2.0, 0.0]])  # squared distances 1 and 4
    assert ubcmatch(d1, d2, 4.0)[0].size == 0
    assert ubcmatch(d1, d2, 3.999)[0].size == 1


def test_ubcmatch_returns_squared_distance_scores():
    d1 = np.array([[3.0, 4.0]])
    d2 = np.array([[0.0, 0.0], [100.0, 100.0]])
    _, _, scores = ubcmatch(d1, d2, 1.3)
    assert scores[0] == pytest.approx(25.0)


def test_ubcmatch_query_indices_are_ascending():
    rng = np.random.default_rng(2)
    d1 = rng.random((20, 8)) * 255
    d2 = rng.random((25, 8)) * 255
    idx1, _, _ = ubcmatch(d1, d2, 5.0)
    assert np.all(np.diff(idx1) > 0)


def test_ubcmatch_handles_empty_and_singleton_inputs():
    assert ubcmatch(np.empty((0, 8)), np.ones((3, 8)), 1.3)[0].size == 0
    assert ubcmatch(np.ones((3, 8)), np.empty((0, 8)), 1.3)[0].size == 0
    # A single candidate has no second-nearest neighbour, so it always wins.
    idx1, idx2, _ = ubcmatch(np.ones((3, 8)), np.zeros((1, 8)), 1.3)
    assert idx1.tolist() == [0, 1, 2]
    assert idx2.tolist() == [0, 0, 0]


# --------------------------------------------------------------------------- #
# prematches_for_descriptors
# --------------------------------------------------------------------------- #

def test_prematches_keeps_only_the_strongest_claim_on_each_target():
    """Two source keypoints matching one target: the closer one survives."""
    dim = 8
    target = _basis(dim, 0, 200.0)
    near = target + _basis(dim, 1, 1.0)
    far = target + _basis(dim, 1, 5.0)
    desc_i = np.array([far, near])
    desc_j = np.array([target, _basis(dim, 2, 200.0), _basis(dim, 3, 200.0)])
    frames_i = np.array([[10.0, 10.0], [20.0, 20.0]])
    frames_j = np.array([[30.0, 30.0], [40.0, 40.0], [50.0, 50.0]])

    p, q, scores = prematches_for_descriptors(frames_i, desc_i, frames_j, desc_j, 1.3)
    assert p.shape == (1, 2)
    np.testing.assert_allclose(p[0], [20.0, 20.0])  # the nearer source keypoint
    np.testing.assert_allclose(q[0], [30.0, 30.0])
    assert scores[0] == pytest.approx(1.0)


def test_prematches_output_is_ordered_by_target_index():
    """MATLAB's unique() returns rows sorted by the image-j keypoint index."""
    dim = 16
    n = 6
    desc_i = np.stack([_basis(dim, k, 200.0) for k in range(n)])
    # Reverse the target ordering so score order and index order disagree.
    desc_j = np.stack([_basis(dim, n - 1 - k, 200.0) for k in range(n)])
    frames_i = np.arange(2 * n, dtype=float).reshape(n, 2)
    frames_j = 100.0 + np.arange(2 * n, dtype=float).reshape(n, 2)
    p, q, _ = prematches_for_descriptors(frames_i, desc_i, frames_j, desc_j, 1.3)
    assert p.shape[0] == n
    # q must come out in ascending frame order, i.e. ascending target index.
    assert np.all(np.diff(q[:, 0]) > 0)


def test_prematches_returns_empty_arrays_of_the_right_shape():
    d = np.array([[1.0, 1.0]])
    p, q, s = prematches_for_descriptors(
        np.array([[0.0, 0.0]]), d, np.array([[0.0, 0.0], [0.0, 0.0]]), np.tile(d, (2, 1)), 1.3
    )
    assert p.shape == (0, 2)
    assert q.shape == (0, 2)
    assert s.shape == (0,)


# --------------------------------------------------------------------------- #
# filter_matches
# --------------------------------------------------------------------------- #

W = H = 380.0
FILTER = 0.2


def test_filter_keeps_a_consistent_small_translation():
    rng = np.random.default_rng(1)
    p = rng.uniform(50, 330, size=(40, 2))
    q = p + np.array([4.0, 3.0])
    pf, qf = filter_matches(p, q, W, H, FILTER)
    assert pf.shape[0] == 40
    np.testing.assert_allclose(qf - pf, np.tile([4.0, 3.0], (40, 1)))


def test_filter_drops_displacements_beyond_the_bound():
    """|dx| < 0.2 * 380 = 76 and |dy| < 76 are required."""
    p = np.array([[100.0, 100.0]] * 3)
    q = np.array([[105.0, 103.0], [100.0 + 80.0, 100.0], [100.0, 100.0 + 200.0]])
    pf, _ = filter_matches(p, q, W, H, FILTER)
    assert pf.shape[0] == 1


def test_filter_bound_is_strict():
    p = np.array([[100.0, 100.0], [100.0, 100.0]])
    q = np.array([[176.0, 100.0], [175.9, 100.0]])
    pf, _ = filter_matches(p, q, W, H, FILTER)
    assert pf.shape[0] == 1


def test_filter_tightens_the_bound_when_a_majority_already_complies():
    """Stage 2 halves the bound, but only if more than half the matches survive it."""
    close = np.tile([[10.0, 5.0]], (8, 1))
    loose = np.tile([[50.0, 5.0]], (2, 1))  # inside 76 but outside 38
    p = np.tile([[150.0, 150.0]], (10, 1))
    q = p + np.vstack([close, loose])
    pf, _ = filter_matches(p, q, W, H, FILTER)
    assert pf.shape[0] == 8


def test_filter_leaves_the_set_alone_when_the_majority_fails_the_tighter_bound():
    close = np.tile([[10.0, 5.0]], (3, 1))
    loose = np.tile([[50.0, 5.0]], (7, 1))
    p = np.tile([[150.0, 150.0]], (10, 1))
    q = p + np.vstack([close, loose])
    pf, _ = filter_matches(p, q, W, H, FILTER)
    assert pf.shape[0] == 10


def test_filter_enforces_one_displacement_direction_per_image_quadrant():
    """The minority direction inside a quadrant is discarded."""
    # All source points in image quadrant 1 (x > 190, y >= 190).
    p = np.tile([[250.0, 250.0]], (7, 1))
    agree = np.tile([[6.0, 6.0]], (5, 1))       # displacement quadrant 1
    disagree = np.tile([[-6.0, -6.0]], (2, 1))  # displacement quadrant 3
    q = p + np.vstack([agree, disagree])
    pf, qf = filter_matches(p, q, W, H, FILTER)
    assert pf.shape[0] == 5
    assert np.all(qf - pf > 0)


def test_filter_weights_directions_by_reciprocal_displacement_length():
    """A few short displacements outvote many long ones (sum of 1 / L1)."""
    p = np.tile([[250.0, 250.0]], (9, 1))
    short = np.tile([[0.5, 0.5]], (2, 1))    # 1 / 1.0 each -> sum 2.0
    long = np.tile([[20.0, 20.0]], (7, 1))   # 1 / 40 each  -> sum 0.175
    # Put them in different displacement quadrants so they compete.
    q = p + np.vstack([short, -long])
    pf, qf = filter_matches(p, q, W, H, FILTER)
    assert pf.shape[0] == 2
    assert np.all(qf - pf > 0)


def test_filter_treats_image_quadrants_independently():
    p = np.vstack(
        [
            np.tile([[250.0, 250.0]], (4, 1)),  # quadrant 1
            np.tile([[100.0, 100.0]], (4, 1)),  # quadrant 3
        ]
    )
    q = p + np.vstack(
        [
            np.tile([[5.0, 5.0]], (3, 1)),
            np.tile([[-5.0, -5.0]], (1, 1)),
            np.tile([[-5.0, -5.0]], (3, 1)),
            np.tile([[5.0, 5.0]], (1, 1)),
        ]
    )
    pf, _ = filter_matches(p, q, W, H, FILTER)
    assert pf.shape[0] == 6


def test_filter_handles_an_empty_input():
    pf, qf = filter_matches(np.empty((0, 2)), np.empty((0, 2)), W, H, FILTER)
    assert pf.shape == (0, 2)
    assert qf.shape == (0, 2)


def test_filter_drops_zero_length_displacements():
    """A zero displacement matches none of MATLAB's four quadrant tests.

    dx > 0 fails, dx <= 0 & dy > 0 fails, dx < 0 fails, dx >= 0 & dy < 0 fails,
    so it keeps label 0 and is eliminated along with every other non-winning
    direction in its image quadrant.
    """
    p = np.tile([[250.0, 250.0]], (5, 1))
    q = p.copy()
    q[:3] += np.array([3.0, 3.0])
    pf, qf = filter_matches(p, q, W, H, FILTER)
    assert pf.shape[0] == 3
    np.testing.assert_allclose(qf - pf, np.tile([3.0, 3.0], (3, 1)))


def test_filter_keeps_unlabelled_displacements_when_no_direction_competes():
    """With only label-0 displacements, keep = 0 and the survival test passes.

    MATLAB initialises ``keep = 0`` and only ever assigns it a value from 1..4,
    so a quadrant containing nothing but unlabelled matches keeps all of them.
    """
    p = np.tile([[250.0, 250.0]], (4, 1))
    pf, _ = filter_matches(p, p.copy(), W, H, FILTER)
    assert pf.shape[0] == 4


def test_filter_preserves_correspondence_pairing():
    rng = np.random.default_rng(6)
    p = rng.uniform(60, 320, size=(60, 2))
    offsets = rng.normal(5.0, 1.0, size=(60, 2))
    q = p + offsets
    pf, qf = filter_matches(p, q, W, H, FILTER)
    for row_p, row_q in zip(pf, qf):
        i = int(np.argmin(np.abs(p - row_p).sum(axis=1)))
        np.testing.assert_allclose(row_q, q[i])
