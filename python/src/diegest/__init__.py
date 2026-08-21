"""diegest -- Python port of the MATLAB coin die-dissimilarity pipeline.

The public surface mirrors the stages of ``matlab/pipeline/main.m``. See the
module docstrings for the MATLAB function each piece replaces, and ``README.md``
for parity notes.
"""

from __future__ import annotations

from .dataset import CoinImage, load_image_dataset, load_images, read_grouped_images
from .descriptors import SiftParams, compute_descriptors
from .kernels import rbf_diag, rbf_mix, stacked_rbf_mixes
from .landmarks import LandmarkKernels, get_landmarks
from .matching import filter_matches, prematches_for_descriptors, ubcmatch
from .pairwise import MatchParams, combine_distances, proc_and_n_matches_row
from .pipeline import (
    PipelineConfig,
    PipelineResult,
    ProgressCallback,
    output_name_for,
    run_pipeline,
)
from .preprocess import (
    PreparedImage,
    PreprocessParams,
    prepare_image,
    preprocess_image,
)
from .procrustes import procrustes
from .tv import adapt_tv_denoise, tv_norm

__version__ = "0.1.0"

__all__ = [
    "CoinImage",
    "LandmarkKernels",
    "MatchParams",
    "PipelineConfig",
    "PipelineResult",
    "PreparedImage",
    "PreprocessParams",
    "ProgressCallback",
    "SiftParams",
    "adapt_tv_denoise",
    "combine_distances",
    "compute_descriptors",
    "filter_matches",
    "get_landmarks",
    "load_image_dataset",
    "load_images",
    "output_name_for",
    "prematches_for_descriptors",
    "prepare_image",
    "preprocess_image",
    "procrustes",
    "rbf_diag",
    "rbf_mix",
    "read_grouped_images",
    "run_pipeline",
    "stacked_rbf_mixes",
    "tv_norm",
    "ubcmatch",
    "__version__",
]
