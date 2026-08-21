"""Procrustes analysis on configurations with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from diegest.procrustes import procrustes

_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


def _rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


def test_identical_configurations_give_zero_dissimilarity():
    result = procrustes(_SQUARE, _SQUARE)
    assert result.dissimilarity == pytest.approx(0.0, abs=1e-14)
    assert result.rotation == pytest.approx(0.0, abs=1e-14)
    assert result.scale == pytest.approx(1.0)


@pytest.mark.parametrize("theta", [0.0, 0.3, -0.7, 1.2, -np.pi / 2 + 0.1])
def test_similarity_transformed_configuration_is_recovered_exactly(theta):
    """Scaling, rotation and translation are all removed, so d == 0."""
    y = 2.5 * (_SQUARE @ _rotation(theta)) + np.array([13.0, -4.0])
    result = procrustes(_SQUARE, y)
    assert result.dissimilarity == pytest.approx(0.0, abs=1e-12)
    # MATLAB reports the rotation as atan2(T(1,2), T(1,1)); T undoes the applied
    # rotation, so the recovered angle is -theta.
    assert result.rotation == pytest.approx(-theta, abs=1e-9)
    assert result.scale == pytest.approx(1.0 / 2.5, rel=1e-9)


def test_reflection_is_suppressed_by_default():
    """With 'reflection', false a mirrored configuration cannot be matched."""
    mirrored = _SQUARE * np.array([1.0, -1.0])
    without = procrustes(_SQUARE, mirrored, reflection=False)
    with_reflection = procrustes(_SQUARE, mirrored, reflection=True)
    assert with_reflection.dissimilarity == pytest.approx(0.0, abs=1e-12)
    assert without.dissimilarity > 0.5
    assert np.linalg.det(without.transform) > 0


def test_dissimilarity_is_one_minus_trace_squared():
    """d = 1 - traceTA^2 with traceTA the sum of singular values of X0' Y0."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal((7, 2))
    y = rng.standard_normal((7, 2))
    x0 = x - x.mean(axis=0)
    y0 = y - y.mean(axis=0)
    x0 = x0 / np.linalg.norm(x0)
    y0 = y0 / np.linalg.norm(y0)
    s = np.linalg.svd(x0.T @ y0, compute_uv=False)
    t = np.linalg.svd(x0.T @ y0)
    left, _, vt = t
    if np.linalg.det(vt.T @ left.T) < 0:
        s = s.copy()
        s[-1] = -s[-1]
    assert procrustes(x, y).dissimilarity == pytest.approx(1.0 - s.sum() ** 2)


def test_dissimilarity_is_scale_invariant():
    rng = np.random.default_rng(8)
    x = rng.standard_normal((6, 2))
    y = rng.standard_normal((6, 2)) * 4.0 + 2.0
    forward = procrustes(x, y).dissimilarity
    assert procrustes(x, y * 100.0).dissimilarity == pytest.approx(forward)
    assert procrustes(x * 7.0 - 3.0, y).dissimilarity == pytest.approx(forward)


def test_dissimilarity_differs_from_scipy_procrustes():
    """scipy.spatial.procrustes is not a drop-in replacement.

    It reports ``sum((A - RB)^2)`` after standardising *both* configurations
    (2 - 2 traceTA), whereas MATLAB reports ``1 - traceTA^2``; and it always
    permits reflections, which ``get_proc_and_n_matches`` explicitly forbids.
    """
    from scipy.spatial import procrustes as scipy_procrustes

    rng = np.random.default_rng(23)
    x = rng.standard_normal((8, 2))
    y = rng.standard_normal((8, 2))
    ours = procrustes(x, y).dissimilarity
    _, _, theirs = scipy_procrustes(x, y)
    assert ours != pytest.approx(theirs, abs=1e-6)

    mirrored = x * np.array([1.0, -1.0])
    _, _, reflected = scipy_procrustes(x, mirrored)
    assert reflected == pytest.approx(0.0, abs=1e-12)
    assert procrustes(x, mirrored, reflection=False).dissimilarity > 0.1


def test_dissimilarity_lies_in_the_unit_interval():
    rng = np.random.default_rng(21)
    for _ in range(20):
        x = rng.standard_normal((5, 2))
        y = rng.standard_normal((5, 2))
        d = procrustes(x, y).dissimilarity
        assert -1e-12 <= d <= 1.0 + 1e-12


def test_constant_x_configuration_gives_zero():
    """MATLAB's constX branch: all of X coincides, so d = 0.

    This is the degeneracy the caller guards against by forcing p_ij = Inf when
    two or fewer matches survive.
    """
    x = np.tile([3.0, 4.0], (5, 1))
    y = np.arange(10.0).reshape(5, 2)
    assert procrustes(x, y).dissimilarity == pytest.approx(0.0)


def test_constant_y_configuration_gives_one():
    x = np.arange(10.0).reshape(5, 2)
    y = np.tile([3.0, 4.0], (5, 1))
    assert procrustes(x, y).dissimilarity == pytest.approx(1.0)


def test_two_point_configurations_always_match_perfectly():
    """Any two points can be mapped onto any other two by a similarity."""
    rng = np.random.default_rng(13)
    for _ in range(10):
        x = rng.standard_normal((2, 2))
        y = rng.standard_normal((2, 2))
        assert procrustes(x, y).dissimilarity == pytest.approx(0.0, abs=1e-12)


def test_large_rotation_is_reported():
    """get_proc_and_n_matches rejects |rotation| >= pi/3; the angle must be right."""
    theta = 2.0
    y = _SQUARE @ _rotation(theta)
    assert abs(procrustes(_SQUARE, y).rotation) > np.pi / 3


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        procrustes(np.zeros((3, 2)), np.zeros((4, 2)))


def test_empty_input_does_not_raise():
    """The caller overrides the result with Inf, so this must not blow up."""
    result = procrustes(np.empty((0, 2)), np.empty((0, 2)))
    assert np.isnan(result.dissimilarity)
