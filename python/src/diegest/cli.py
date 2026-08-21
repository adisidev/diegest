"""Command-line entry point, mirroring ``matlab/pipeline/main.m``'s interface.

``main.m`` is configured entirely through environment variables; this CLI honours
the same ones and additionally exposes them as flags, which take precedence.

    DIEGEST_DATA_MAT      schema MAT file to read
    DIEGEST_IMAGE_DIR     grouped image directory to read (alternative to the above)
    DIEGEST_DATASET_ID    dataset name used to build the output filenames
    DIEGEST_OUTPUT_DIR    where to write the CSVs (default: <repo>/results/python)
    DIEGEST_N_LANDMARKS   number of GP keypoints per image (default 50, as in main.m)
    DIEGEST_RAD_CUT       radial crop in pixels after scaling (default 150)

Outputs are named exactly as MATLAB names them, so the R clustering stage can
consume them unchanged:

    <dataset>_(r<rad_cut>-l<n_landmarks>).csv
    <dataset>_(r<rad_cut>-l<n_landmarks>)_labels.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .pipeline import (
    PipelineConfig,
    run_pipeline,
    write_distance_csv,
    write_labels_csv,
)

__all__ = ["build_parser", "config_from_args", "main"]


def _env_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return float(raw)
    except ValueError:
        # main.m uses str2double, which yields NaN on garbage and then falls back
        # to the default. Same behaviour here.
        return None


def _env_int(name: str) -> int | None:
    value = _env_float(name)
    return None if value is None else int(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diegest",
        description=(
            "Compute the pairwise coin die-dissimilarity matrix "
            "(Python port of matlab/pipeline/main.m)."
        ),
    )
    source = parser.add_argument_group("input (exactly one required)")
    source.add_argument(
        "--data-mat",
        metavar="PATH",
        help="dataset MAT file in the diegest schema (env DIEGEST_DATA_MAT)",
    )
    source.add_argument(
        "--image-dir",
        metavar="PATH",
        help="directory of per-die subfolders of .jpg images (env DIEGEST_IMAGE_DIR)",
    )

    parser.add_argument(
        "--dataset-id",
        help="name used to build the output filenames (env DIEGEST_DATASET_ID)",
    )
    parser.add_argument(
        "--output-dir",
        help="output directory (env DIEGEST_OUTPUT_DIR; default <repo>/results/python)",
    )
    parser.add_argument(
        "--n-landmarks",
        type=int,
        help="GP keypoints per image (env DIEGEST_N_LANDMARKS; default 50)",
    )
    parser.add_argument(
        "--rad-cut",
        type=float,
        help="radial crop in pixels after scaling (env DIEGEST_RAD_CUT; default 150)",
    )

    advanced = parser.add_argument_group("pipeline constants (main.m defaults)")
    advanced.add_argument("--img-height", type=int, default=380)
    advanced.add_argument("--tv1", type=float, default=0.8)
    advanced.add_argument("--clip1", type=float, default=0.001)
    advanced.add_argument("--tv2", type=float, default=0.7)
    advanced.add_argument("--cut", type=int, default=0)
    advanced.add_argument("--length-scale", type=float, default=5.0)
    advanced.add_argument("--kernel-half-width", dest="c", type=int, default=15)
    advanced.add_argument("--nhd-size", type=float, default=3.0)
    advanced.add_argument(
        "--sift-layer",
        type=int,
        default=3,
        help=(
            "OpenCV Gaussian-pyramid layer used for the descriptors; layer 3 of "
            "octave 0 has sigma 3.2, closest to VLFeat's frame sigma of 3"
        ),
    )
    advanced.add_argument("--thresh", type=float, default=1.3)
    advanced.add_argument("--filter-thresh", type=float, default=0.2)

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument(
        "--workers", type=int, help="process pool size (default: all cores)"
    )
    runtime.add_argument(
        "--limit",
        type=int,
        help="only process the first N images (for quick smoke runs)",
    )
    runtime.add_argument(
        "--save-raw",
        action="store_true",
        help="also write proc.csv and n_matches.csv next to the distance matrix",
    )
    runtime.add_argument("--quiet", action="store_true", help="suppress progress output")
    return parser


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    data_mat = args.data_mat or os.environ.get("DIEGEST_DATA_MAT") or None
    image_dir = args.image_dir or os.environ.get("DIEGEST_IMAGE_DIR") or None
    if not data_mat and not image_dir:
        raise SystemExit(
            "Set --data-mat/--image-dir or DIEGEST_DATA_MAT/DIEGEST_IMAGE_DIR."
        )

    n_landmarks = args.n_landmarks
    if n_landmarks is None:
        n_landmarks = _env_int("DIEGEST_N_LANDMARKS")
    if n_landmarks is None:
        n_landmarks = 50

    rad_cut = args.rad_cut
    if rad_cut is None:
        rad_cut = _env_float("DIEGEST_RAD_CUT")
    if rad_cut is None:
        rad_cut = 150.0

    return PipelineConfig(
        data_mat=data_mat,
        image_dir=image_dir,
        dataset_id=args.dataset_id or os.environ.get("DIEGEST_DATASET_ID") or None,
        output_dir=args.output_dir or os.environ.get("DIEGEST_OUTPUT_DIR") or None,
        n_landmarks=n_landmarks,
        rad_cut=rad_cut,
        img_height=args.img_height,
        tv1=args.tv1,
        clip1=args.clip1,
        tv2=args.tv2,
        cut=args.cut,
        length_scale=args.length_scale,
        c=args.c,
        nhd_size=args.nhd_size,
        sift_layer=args.sift_layer,
        thresh=args.thresh,
        filter_thresh=args.filter_thresh,
        workers=args.workers,
        limit=args.limit,
    )


def _default_output_dir() -> Path:
    # <repo>/python/src/diegest/cli.py -> <repo>/results/python
    return Path(__file__).resolve().parents[3] / "results" / "python"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    verbose = not args.quiet

    output_dir = Path(config.output_dir) if config.output_dir else _default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_pipeline(config, verbose=verbose)

    labels_path = output_dir / f"{result.output_name}_labels.csv"
    write_labels_csv(labels_path, result.images)
    matrix_path = output_dir / f"{result.output_name}.csv"
    write_distance_csv(matrix_path, result.distance)

    if args.save_raw:
        write_distance_csv(output_dir / f"{result.output_name}_proc.csv", result.proc)
        write_distance_csv(
            output_dir / f"{result.output_name}_n_matches.csv", result.n_matches
        )

    if verbose:
        for stage, elapsed in result.seconds.items():
            print(f"  {stage}: {elapsed:.1f}s", file=sys.stderr)
    print(labels_path)
    print(matrix_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
