"""The min-max combination and the per-row pairwise driver."""

from __future__ import annotations

import numpy as np
import pytest

from diegest.pairwise import MatchParams, combine_distances, proc_and_n_matches_row


def test_combine_reproduces_the_matlab_expression():
    proc = np.array(
        [
            [0.0, 0.01, 0.25],
            [0.0, 0.0, 0.04],
            [0.0, 0.0, 0.0],
        ]
    )
    n_matches = np.array(
        [
            [0.0, 50.0, 4.0],
            [0.0, 0.0, 20.0],
            [0.0, 0.0, 0.0],
        ]
    )
    got = combine_distances(proc, n_matches)

    t1 = np.log(proc + 1e-5)
    t2 = np.where(n_matches > 0, 1.0 / np.where(n_matches > 0, n_matches, 1), np.inf)
    t1n = (t1 - t1.min()) / (t1[np.isfinite(t1)].max() - t1.min())
    t2n = (t2 - t2[np.isfinite(t2)].min()) / (
        t2[np.isfinite(t2)].max() - t2[np.isfinite(t2)].min()
    )
    np.testing.assert_allclose(got, (t1n + t2n) / 2.0)


def test_combine_maps_the_least_similar_finite_pair_to_one():
    """Both ingredients hit 1 at their finite maximum, so their mean does too.

    The lower bound is *not* reached by any real pair: ``T1min`` is taken over the
    whole matrix, and the zero-filled lower triangle gives ``log(1e-5)``, well
    below any genuine Procrustes distance.
    """
    proc = np.zeros((4, 4))
    n_matches = np.zeros((4, 4))
    iu = np.triu_indices(4, 1)
    proc[iu] = [0.001, 0.01, 0.1, 0.2, 0.4, 0.9]
    n_matches[iu] = [100.0, 60.0, 30.0, 20.0, 8.0, 2.0]
    got = combine_distances(proc, n_matches)
    finite = got[np.isfinite(got)]
    assert finite.max() == pytest.approx(1.0)
    assert finite.min() > 0.0


def test_combine_sends_zero_matches_to_infinity():
    """1 / n_ij is Inf where no match survived, so the pair is maximally distant."""
    proc = np.zeros((3, 3))
    n_matches = np.zeros((3, 3))
    proc[0, 1] = 0.01
    n_matches[0, 1] = 10.0
    proc[0, 2] = np.inf
    n_matches[0, 2] = 0.0
    proc[1, 2] = 0.02
    n_matches[1, 2] = 5.0
    got = combine_distances(proc, n_matches)
    assert np.isinf(got[0, 2])
    assert np.isfinite(got[0, 1])
    assert np.isfinite(got[1, 2])


def test_combine_leaves_the_lower_triangle_and_diagonal_infinite():
    """MATLAB only fills the upper triangle; the rest carries n_matches == 0.

    The R stage relies on this: it zeroes the diagonal and lower triangle before
    symmetrising.
    """
    proc = np.zeros((5, 5))
    n_matches = np.zeros((5, 5))
    iu = np.triu_indices(5, 1)
    rng = np.random.default_rng(0)
    proc[iu] = rng.uniform(0.001, 0.5, size=iu[0].size)
    n_matches[iu] = rng.integers(3, 80, size=iu[0].size)
    got = combine_distances(proc, n_matches)
    assert np.all(np.isinf(np.diag(got)))
    assert np.all(np.isinf(got[np.tril_indices(5, -1)]))
    assert np.all(np.isfinite(got[iu]))


def test_combine_is_monotone_in_the_procrustes_distance():
    """Holding n_ij spread but ranked equally, a larger p_ij means a larger d_ij."""
    proc = np.zeros((4, 4))
    n_matches = np.zeros((4, 4))
    iu = np.triu_indices(4, 1)
    proc[iu] = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    n_matches[iu] = [40.0, 40.0, 40.0, 40.0, 40.0, 10.0]
    got = combine_distances(proc, n_matches)
    ordered = got[iu][:5]
    assert np.all(np.diff(ordered) > 0)


def test_combine_is_monotone_in_the_match_count():
    proc = np.zeros((4, 4))
    n_matches = np.zeros((4, 4))
    iu = np.triu_indices(4, 1)
    proc[iu] = [0.02, 0.02, 0.02, 0.02, 0.02, 0.5]
    n_matches[iu] = [90.0, 60.0, 30.0, 20.0, 10.0, 5.0]
    got = combine_distances(proc, n_matches)
    ordered = got[iu][:5]
    assert np.all(np.diff(ordered) > 0)


def test_combine_is_undefined_when_an_ingredient_has_no_spread():
    """A degenerate zero-range ingredient divides by zero, exactly as MATLAB does."""
    proc = np.zeros((3, 3))
    n_matches = np.zeros((3, 3))
    iu = np.triu_indices(3, 1)
    proc[iu] = [0.01, 0.02, 0.03]
    n_matches[iu] = 40.0
    got = combine_distances(proc, n_matches)
    assert np.all(np.isnan(got[iu]))


# --------------------------------------------------------------------------- #
# proc_and_n_matches_row
# --------------------------------------------------------------------------- #

def _descriptor_set(rng, n, dim=128):
    return (rng.random((n, dim)) * 255.0).astype(np.float32)


def test_row_only_fills_entries_above_the_diagonal():
    rng = np.random.default_rng(0)
    frames = [rng.uniform(20, 360, size=(30, 2)) for _ in range(4)]
    descriptors = [_descriptor_set(rng, 30) for _ in range(4)]
    proc, n_matches = proc_and_n_matches_row(1, frames, descriptors, MatchParams())
    assert proc[0] == 0.0 and proc[1] == 0.0
    assert n_matches[0] == 0.0 and n_matches[1] == 0.0
    assert np.all(np.isinf(proc[2:]) | np.isfinite(proc[2:]))


def test_row_marks_unmatchable_pairs_as_infinite():
    """Random descriptors produce almost no matches, so proc must be Inf."""
    rng = np.random.default_rng(1)
    frames = [rng.uniform(20, 360, size=(40, 2)) for _ in range(3)]
    descriptors = [_descriptor_set(rng, 40) for _ in range(3)]
    proc, n_matches = proc_and_n_matches_row(0, frames, descriptors, MatchParams())
    assert np.all(np.isinf(proc[1:]))
    assert np.all(n_matches[1:] == 0.0)


def test_row_recovers_a_translated_copy_of_itself():
    """A shifted duplicate should match nearly every keypoint with tiny residual."""
    rng = np.random.default_rng(2)
    n = 60
    frames_a = rng.uniform(60.0, 320.0, size=(n, 2))
    descriptors = _descriptor_set(rng, n)
    frames_b = frames_a + np.array([5.0, -4.0])

    proc, n_matches = proc_and_n_matches_row(
        0, [frames_a, frames_b], [descriptors, descriptors.copy()], MatchParams()
    )
    assert n_matches[1] > 0.8 * n
    assert proc[1] < 1e-6


def test_row_rejects_a_large_rotation():
    """|rotation| >= pi / 3 forces the pair to be maximally dissimilar."""
    rng = np.random.default_rng(3)
    n = 40
    frames_a = rng.uniform(60.0, 320.0, size=(n, 2))
    descriptors = _descriptor_set(rng, n)
    theta = 2.5
    rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    centre = np.array([190.0, 190.0])
    frames_b = (frames_a - centre) @ rot + centre

    params = MatchParams(filter_thresh=10.0)  # disable the displacement bound
    proc, n_matches = proc_and_n_matches_row(
        0, [frames_a, frames_b], [descriptors, descriptors.copy()], params
    )
    assert np.isinf(proc[1])
    assert n_matches[1] == 0.0


def test_row_treats_exactly_three_prematches_as_unmatched():
    """height(Pf) > 3 gates the filter, so three pre-matches leave n_ij at 0.

    This is a quirk of the MATLAB control flow, reproduced deliberately: the
    combined distance ends up Inf either way because 1 / 0 is Inf.
    """
    dim = 128
    # Three mutually distinctive descriptors shared by both images, plus noise
    # that cannot match anything.
    shared = np.zeros((3, dim), dtype=np.float32)
    for k in range(3):
        shared[k, k * 10] = 255.0
    rng = np.random.default_rng(4)
    noise_a = (rng.random((5, dim)) * 20.0 + 100.0).astype(np.float32)
    noise_b = (rng.random((5, dim)) * 20.0 + 100.0).astype(np.float32)
    desc_a = np.vstack([shared, noise_a])
    desc_b = np.vstack([shared, noise_b])
    frames_a = np.array([[100.0, 100.0], [120.0, 110.0], [140.0, 130.0]] + [[200.0, 200.0]] * 5)
    frames_b = frames_a + np.array([2.0, 2.0])

    proc, n_matches = proc_and_n_matches_row(
        0, [frames_a, frames_b], [desc_a, desc_b], MatchParams()
    )
    assert n_matches[1] == 0.0
    assert np.isfinite(proc[1])
