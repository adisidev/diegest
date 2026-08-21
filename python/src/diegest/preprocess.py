"""Per-image preprocessing and landmarking.

Port of ``matlab/pipeline/helper_functions/prepare_images.m``'s main loop:

    im = im_cut(images(i).im)
    im = single(im)
    im = im_to_width(im, width)
    im = im(1+cut:end-cut, 1+cut:end-cut)
    im = adaptTVdenoise(im, tv1)
    im = adapthisteq(im, 'ClipLimit', clip1)
    im = adaptTVdenoise(im, tv2)
    landmarks = get_lms(im, ...)

MATLAB casts to ``single`` before resizing because VLFeat wants single-precision
input, so the whole denoise/CLAHE chain runs in float32. We match that: the TV
flow's stopping rule is data dependent, so doing it in float64 would take a
different number of iterations on some images. The landmark stage casts back to
double, as MATLAB's ``get_lms`` does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .landmarks import LandmarkKernels, get_landmarks, im_cut, im_to_height
from .matlab_compat import adapthisteq
from .tv import adapt_tv_denoise

__all__ = ["PreprocessParams", "PreparedImage", "preprocess_image", "prepare_image"]


@dataclass(frozen=True)
class PreprocessParams:
    """The preprocessing constants set at the top of ``main.m``."""

    img_height: int = 380
    tv1: float = 0.8
    clip1: float = 0.001
    tv2: float = 0.7
    cut: int = 0
    n_landmarks: int = 50
    rad_cut: float = 150.0
    length_scale: float = 5.0
    c: int = 15


@dataclass
class PreparedImage:
    """A preprocessed image plus its GP keypoints (MATLAB's ``prepared`` struct)."""

    im: np.ndarray            # float32, shape (img_height, width)
    landmarks: np.ndarray     # (n_landmarks, 2) 0-based (row, col) in Laplacian coords


def preprocess_image(im: np.ndarray, params: PreprocessParams) -> np.ndarray:
    """The crop/resize/denoise/CLAHE/denoise chain, without landmark selection.

    Split out from :func:`prepare_image` because it depends on none of the
    landmark parameters: the interactive preview in ``diegest.web`` caches this
    per image and re-runs only :func:`diegest.landmarks.get_landmarks` when a
    slider moves. MATLAB's app recomputed everything for every image on each
    parameter change.
    """
    work = im_cut(np.asarray(im))
    work = work.astype(np.float32)
    work = im_to_height(work, params.img_height).astype(np.float32)
    if params.cut:
        work = work[params.cut : -params.cut, params.cut : -params.cut]
    work = adapt_tv_denoise(work, params.tv1)
    # MATLAB's adapthisteq clamps single/double input to its 'full' range [0, 1];
    # bicubic resizing and the TV flow can overshoot marginally, so clamp first.
    work = adapthisteq(np.clip(work, 0.0, 1.0), clip_limit=params.clip1)
    work = adapt_tv_denoise(work.astype(np.float32), params.tv2)
    return work.astype(np.float32)


def prepare_image(
    im: np.ndarray, params: PreprocessParams, kernels: LandmarkKernels | None = None
) -> PreparedImage:
    """Run the MATLAB preprocessing chain on one image and pick its landmarks."""
    if kernels is None:
        kernels = LandmarkKernels(params.length_scale, params.c)

    work = preprocess_image(im, params)
    landmarks = get_landmarks(work, params.n_landmarks, kernels, params.rad_cut)
    return PreparedImage(im=work, landmarks=landmarks)
