"""Why the obvious library substitutes are not substitutes.

Two steps of the MATLAB pipeline look like one-line calls into scikit-image or
OpenCV, and both would silently change the result. These tests run the
substitutes side by side with the port so the divergence is measured rather than
asserted, and so a future contributor tempted to "simplify" sees the cost.
"""

from __future__ import annotations

import numpy as np
import pytest

from diegest.matlab_compat import adapthisteq, imresize
from diegest.tv import adapt_tv_denoise, tv_norm


# --------------------------------------------------------------------------- #
# adaptTVdenoise vs Chambolle
# --------------------------------------------------------------------------- #

def test_chambolle_is_not_a_substitute_for_the_tv_flow():
    """denoise_tv_chambolle(weight=0.8) solves a different problem entirely.

    adaptTVdenoise's parameter is a *target TV ratio* ("diffuse until 20% of the
    total variation is gone"), Chambolle's is a regularisation weight. At the
    pipeline's tv1 = 0.8 the two outputs are nowhere near each other, and
    Chambolle removes far more of the total variation.
    """
    from skimage.restoration import denoise_tv_chambolle

    rng = np.random.default_rng(0)
    image = np.clip(0.5 + 0.2 * rng.standard_normal((96, 96)), 0, 1).astype(np.float32)

    ported = adapt_tv_denoise(image, 0.8)
    chambolle = denoise_tv_chambolle(image, weight=0.8)

    before = tv_norm(image)
    # The port lands just under the 0.8 target, by construction.
    assert 0.7 * before < tv_norm(ported) <= 0.8 * before
    # Chambolle at the same numeric weight nearly flattens the image.
    assert tv_norm(chambolle) < 0.1 * before
    assert np.abs(ported - chambolle).max() > 0.1


def test_chambolle_weight_cannot_be_retuned_to_match():
    """No single Chambolle weight reproduces the flow, because the flow is a
    fixed number of explicit steps and Chambolle is a converged minimiser.

    Even at the weight whose output TV matches the flow's target, the images
    differ substantially -- the flow keeps fine structure that the ROF minimiser
    has already merged into piecewise-constant regions.
    """
    from skimage.restoration import denoise_tv_chambolle

    rng = np.random.default_rng(1)
    image = np.clip(0.5 + 0.2 * rng.standard_normal((96, 96)), 0, 1).astype(np.float32)
    ported = adapt_tv_denoise(image, 0.8)
    target = tv_norm(ported)

    best = None
    for weight in np.geomspace(1e-4, 1.0, 40):
        candidate = denoise_tv_chambolle(image, weight=weight)
        error = abs(tv_norm(candidate) - target)
        if best is None or error < best[0]:
            best = (error, candidate)
    assert best is not None
    matched = best[1]
    # TV matched to within a few per cent, yet the pixels still disagree.
    assert abs(tv_norm(matched) - target) < 0.05 * target
    assert np.abs(ported - matched).max() > 0.05


# --------------------------------------------------------------------------- #
# adapthisteq vs equalize_adapthist
# --------------------------------------------------------------------------- #

def test_equalize_adapthist_rescales_per_image_and_matlab_does_not():
    """The decisive difference: scikit-image stretches each image to its own range.

    equalize_adapthist calls rescale_intensity first, so two images differing
    only by a global offset come out identical. MATLAB's adapthisteq maps the
    fixed range [0, 1] (its 'Range' default is 'full' for float input), so the
    offset survives. The pipeline compares descriptors *across* images, which is
    exactly where a per-image rescale would do damage.
    """
    from skimage.exposure import equalize_adapthist

    rng = np.random.default_rng(2)
    base = 0.1 + 0.2 * rng.random((160, 160))
    shifted = base + 0.5

    skimage_base = equalize_adapthist(base, kernel_size=(20, 20), clip_limit=0.01)
    skimage_shifted = equalize_adapthist(shifted, kernel_size=(20, 20), clip_limit=0.01)
    # Essentially identical: what little difference remains is 16-bit binning
    # noise from img_as_uint, not a response to the offset.
    assert np.abs(skimage_base - skimage_shifted).max() < 0.02

    ported_base = adapthisteq(base, clip_limit=0.01)
    ported_shifted = adapthisteq(shifted, clip_limit=0.01)
    assert np.abs(ported_base - ported_shifted).max() > 0.1


def test_equalize_adapthist_and_adapthisteq_differ_at_the_pipeline_clip_limit():
    """At clip1 = 0.001 the two disagree on the whole image, not just at edges."""
    from skimage.exposure import equalize_adapthist

    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:380, 0:380]
    image = np.clip(
        0.45 + 0.2 * np.sin(xx / 30.0) * np.cos(yy / 25.0)
        + 0.03 * rng.standard_normal((380, 380)),
        0,
        1,
    )
    ported = adapthisteq(image, clip_limit=0.001)
    theirs = equalize_adapthist(image, kernel_size=(48, 48), clip_limit=0.001)
    assert np.abs(ported - theirs).mean() > 0.02


# --------------------------------------------------------------------------- #
# imresize vs cv2.resize
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("interpolation", ["INTER_CUBIC", "INTER_AREA", "INTER_LINEAR"])
def test_cv2_resize_does_not_reproduce_matlab_imresize(interpolation):
    """None of OpenCV's modes match MATLAB's antialiased bicubic.

    INTER_CUBIC has no antialiasing (it point-samples a 4x4 neighbourhood
    regardless of the shrink factor), INTER_AREA is a box filter, and
    INTER_LINEAR is neither. The pipeline shrinks every image to height 380, so
    the resampling kernel is applied to every single pixel it later describes.
    """
    import cv2

    rng = np.random.default_rng(4)
    image = np.clip(0.5 + 0.25 * rng.standard_normal((900, 940)), 0, 1)
    ported = imresize(image, (380, 396))
    theirs = cv2.resize(
        image, (396, 380), interpolation=getattr(cv2, interpolation)
    )
    assert ported.shape == theirs.shape
    assert np.abs(ported - theirs).mean() > 0.005


def test_matlab_imresize_antialiases_where_inter_cubic_does_not():
    """A one-pixel line: MATLAB's stretched kernel keeps its mass, OpenCV's loses it.

    This is the failure mode that matters for coin relief -- fine incised lines
    are exactly the features the GP keypoints are placed on.
    """
    import cv2

    line = np.zeros((100, 100))
    line[:, 49] = 1.0

    ported = imresize(line, (10, 10))
    assert ported.sum() == pytest.approx(1.0, abs=1e-9)   # mass conserved
    assert ported.max() < 0.09                            # spread across the kernel

    for mode in ("INTER_CUBIC", "INTER_LINEAR", "INTER_NEAREST"):
        theirs = cv2.resize(line, (10, 10), interpolation=getattr(cv2, mode))
        assert theirs.sum() == pytest.approx(0.0), f"{mode} unexpectedly kept the line"

    # INTER_AREA keeps the mass but with a box profile, not a bicubic one.
    area = cv2.resize(line, (10, 10), interpolation=cv2.INTER_AREA)
    assert area.sum() == pytest.approx(1.0, abs=1e-6)
    assert area.max() > 1.5 * ported.max()
