"""End-to-end driver, mirroring ``matlab/pipeline/main.m``.

Stage order and every constant follow ``main.m``:

1. load the dataset (schema MAT file or grouped image directory);
2. write ``<output_name>_labels.csv`` so the R stage knows the row order;
3. preprocess + landmark every image (``prepare_images``);
4. compute SIFT descriptors at the landmarks (``calculate_descriptors``);
5. for every pair, pre-match / filter / Procrustes (``get_proc_and_n_matches``);
6. combine ``log(proc + 1e-5)`` and ``1 / n_matches`` by min-max normalisation and
   write the square distance CSV.

MATLAB parallelises stages 3-5 with ``parfor``; we use a process pool. Stage 5 is
the O(n^2) one and is chunked by row.
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dataset import CoinImage, load_images
from .descriptors import SiftParams, compute_descriptors
from .landmarks import LandmarkKernels
from .pairwise import MatchParams, combine_distances, proc_and_n_matches_row
from .preprocess import PreprocessParams, prepare_image

__all__ = [
    "PipelineConfig",
    "PipelineResult",
    "output_name_for",
    "run_pipeline",
    "write_distance_csv",
    "write_labels_csv",
]


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #

@dataclass
class PipelineConfig:
    """Everything ``main.m`` sets at the top of the script."""

    data_mat: str | None = None
    image_dir: str | None = None
    dataset_id: str | None = None
    output_dir: str | None = None
    n_landmarks: int = 50
    rad_cut: float = 150.0
    img_height: int = 380
    tv1: float = 0.8
    clip1: float = 0.001
    tv2: float = 0.7
    cut: int = 0
    length_scale: float = 5.0
    c: int = 15
    nhd_size: float = 3.0
    sift_layer: int = 3
    thresh: float = 1.3
    filter_thresh: float = 0.2
    workers: int | None = None
    limit: int | None = None      # debug aid: only process the first N images

    def preprocess_params(self) -> PreprocessParams:
        return PreprocessParams(
            img_height=self.img_height,
            tv1=self.tv1,
            clip1=self.clip1,
            tv2=self.tv2,
            cut=self.cut,
            n_landmarks=self.n_landmarks,
            rad_cut=self.rad_cut,
            length_scale=self.length_scale,
            c=self.c,
        )

    def sift_params(self) -> SiftParams:
        return SiftParams(nhd_size=self.nhd_size, layer=self.sift_layer)

    def match_params(self) -> MatchParams:
        return MatchParams(
            thresh=self.thresh,
            filter_thresh=self.filter_thresh,
            img_width=float(self.img_height),
            img_height=float(self.img_height),
        )


@dataclass
class PipelineResult:
    distance: np.ndarray
    proc: np.ndarray
    n_matches: np.ndarray
    images: list[CoinImage]
    output_name: str
    seconds: dict[str, float]


def output_name_for(dataset_id: str, rad_cut: float, n_landmarks: int) -> str:
    """MATLAB's ``output_name`` construction.

    ``lower(strcat(strrep(strrep(dataset_id, " ", "_"), "/", "-"),
    "_(r<rad_cut>-l<n_landmarks>)"))`` with ``int2str`` rounding.
    """
    description = f"r{int(round(rad_cut))}-l{int(round(n_landmarks))}"
    name = dataset_id.replace(" ", "_").replace("/", "-")
    return f"{name}_({description})".lower()


# --------------------------------------------------------------------------- #
# worker plumbing
# --------------------------------------------------------------------------- #

_PREP_STATE: dict = {}
_PAIR_STATE: dict = {}


def _init_prepare(params: PreprocessParams, sift: SiftParams) -> None:
    import cv2

    cv2.setNumThreads(1)
    _PREP_STATE["params"] = params
    _PREP_STATE["sift"] = sift
    _PREP_STATE["kernels"] = LandmarkKernels(params.length_scale, params.c)


def _prepare_one(payload: tuple[int, np.ndarray]) -> tuple[int, np.ndarray, np.ndarray]:
    index, pixels = payload
    prepared = prepare_image(pixels, _PREP_STATE["params"], _PREP_STATE["kernels"])
    frames, descriptors = compute_descriptors(
        prepared.im, prepared.landmarks, _PREP_STATE["sift"]
    )
    return index, frames, descriptors


def _init_pairs(
    frames: list[np.ndarray], descriptors: list[np.ndarray], params: MatchParams
) -> None:
    _PAIR_STATE["frames"] = frames
    _PAIR_STATE["descriptors"] = descriptors
    _PAIR_STATE["params"] = params


def _pair_row(i: int) -> tuple[int, np.ndarray, np.ndarray]:
    proc, n_matches = proc_and_n_matches_row(
        i, _PAIR_STATE["frames"], _PAIR_STATE["descriptors"], _PAIR_STATE["params"]
    )
    return i, proc, n_matches


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

_LAST_PROGRESS = [0.0]
_PROGRESS_INTERVAL = 0.5


def _progress(done: int, total: int, label: str, start: float) -> None:
    """MATLAB's textProgressBar equivalent.

    Throttled to twice a second, and line-buffered rather than carriage-returned
    when stderr is not a terminal, so redirected logs stay readable.
    """
    now = time.monotonic()
    final = done >= total
    if not final and now - _LAST_PROGRESS[0] < _PROGRESS_INTERVAL:
        return
    _LAST_PROGRESS[0] = now

    elapsed = now - start
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else float("nan")
    line = (
        f"{label}: {done}/{total} ({100.0 * done / total:5.1f}%) "
        f"elapsed {elapsed:7.1f}s eta {eta:7.1f}s"
    )
    if sys.stderr.isatty():
        sys.stderr.write("\r" + line + "   ")
        if final:
            sys.stderr.write("\n")
    else:
        sys.stderr.write(line + "\n")
    sys.stderr.flush()


ProgressCallback = Callable[[str, int, int], None]
"""``(stage, done, total)``. Stages are ``"load"``, ``"prepare"``, ``"pairs"``."""


def run_pipeline(
    config: PipelineConfig,
    verbose: bool = True,
    progress: ProgressCallback | None = None,
) -> PipelineResult:
    """Run the whole dissimilarity pipeline and return the matrices.

    ``progress`` is called with ``(stage, done, total)`` on every unit of work, so
    a caller that is not a terminal -- the web UI's polling endpoint, say -- can
    track the run without parsing the stderr progress bar. It is called from the
    driving process, not the workers.
    """
    seconds: dict[str, float] = {}

    def report(stage: str, done: int, total: int) -> None:
        if progress is not None:
            progress(stage, done, total)

    t0 = time.monotonic()
    images = load_images(config.data_mat, config.image_dir)
    if config.limit is not None:
        images = images[: config.limit]
    seconds["load"] = time.monotonic() - t0
    n_images = len(images)
    if verbose:
        print(f"Read {n_images} images.", file=sys.stderr)
    report("load", n_images, n_images)

    dataset_id = config.dataset_id
    if not dataset_id:
        source = config.data_mat or config.image_dir or "dataset"
        dataset_id = Path(source).stem
    output_name = output_name_for(dataset_id, config.rad_cut, config.n_landmarks)

    workers = config.workers or os.cpu_count() or 1
    prep_params = config.preprocess_params()
    sift_params = config.sift_params()
    match_params = config.match_params()

    # --- stages 3 + 4: preprocess, landmark, describe ----------------------
    frames: list[np.ndarray | None] = [None] * n_images
    descriptors: list[np.ndarray | None] = [None] * n_images
    t0 = time.monotonic()
    if verbose:
        print("Begin preparing images and computing landmarks.", file=sys.stderr)
    if workers > 1 and n_images > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_prepare,
            initargs=(prep_params, sift_params),
        ) as pool:
            done = 0
            for index, f, d in pool.map(
                _prepare_one,
                ((i, images[i].im) for i in range(n_images)),
                chunksize=1,
            ):
                frames[index] = f
                descriptors[index] = d
                done += 1
                if verbose:
                    _progress(done, n_images, "landmarks+descriptors", t0)
                report("prepare", done, n_images)
    else:
        _init_prepare(prep_params, sift_params)
        for i in range(n_images):
            _, f, d = _prepare_one((i, images[i].im))
            frames[i] = f
            descriptors[i] = d
            if verbose:
                _progress(i + 1, n_images, "landmarks+descriptors", t0)
            report("prepare", i + 1, n_images)
    seconds["prepare"] = time.monotonic() - t0

    # Free the source pixels; only the descriptors matter from here on.
    for image in images:
        image.im = np.empty((0, 0))

    frames_final = [np.asarray(f) for f in frames]
    descriptors_final = [np.asarray(d) for d in descriptors]

    # --- stage 5: O(n^2) pairwise -----------------------------------------
    proc = np.zeros((n_images, n_images), dtype=np.float64)
    n_matches = np.zeros((n_images, n_images), dtype=np.float64)
    t0 = time.monotonic()
    if verbose:
        print("Begin calculating procrustes distance and n_matches.", file=sys.stderr)
    total_pairs = n_images * (n_images - 1) // 2
    done_pairs = 0
    if workers > 1 and n_images > 2:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_pairs,
            initargs=(frames_final, descriptors_final, match_params),
        ) as pool:
            # Long rows first so the pool drains evenly.
            for i, row_proc, row_matches in pool.map(
                _pair_row, range(n_images), chunksize=1
            ):
                proc[i, :] = row_proc
                n_matches[i, :] = row_matches
                done_pairs += n_images - i - 1
                if verbose and total_pairs:
                    _progress(done_pairs, total_pairs, "pairs", t0)
                report("pairs", done_pairs, total_pairs)
    else:
        _init_pairs(frames_final, descriptors_final, match_params)
        for i in range(n_images):
            _, row_proc, row_matches = _pair_row(i)
            proc[i, :] = row_proc
            n_matches[i, :] = row_matches
            done_pairs += n_images - i - 1
            if verbose and total_pairs:
                _progress(done_pairs, total_pairs, "pairs", t0)
            report("pairs", done_pairs, total_pairs)
    seconds["pairs"] = time.monotonic() - t0

    distance = combine_distances(proc, n_matches)
    return PipelineResult(
        distance=distance,
        proc=proc,
        n_matches=n_matches,
        images=images,
        output_name=output_name,
        seconds=seconds,
    )


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #

def _format_matlab(value: float) -> str:
    """MATLAB ``writematrix`` formatting: ``%.15g`` with ``Inf`` / ``NaN`` spelled out."""
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    if math.isnan(value):
        return "NaN"
    return f"{value:.15g}"


def write_distance_csv(path: str | Path, matrix: np.ndarray) -> None:
    """Write the square distance matrix the way MATLAB's ``writematrix`` does.

    Comma separated, no header, 15 significant digits, literal ``Inf``.
    """
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        for row in matrix:
            handle.write(",".join(_format_matlab(float(v)) for v in row))
            handle.write("\n")


def write_labels_csv(path: str | Path, images: list[CoinImage]) -> None:
    """Write the ordering table the R stage reads (``writetable`` in ``main.m``)."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["ImageNumber", "Folder", "Group", "ImageName"])
        for i, image in enumerate(images, start=1):
            writer.writerow([i, image.folder, image.group, image.name])
