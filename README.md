# diegest

**Di**e **e**stimation via unsupervised statistical learning: a MATLAB + R
pipeline for automatic die analysis of ancient coins, with ready-to-use
grayscale image datasets of Neronian denarii.

Point it at a folder of coin photographs and it produces pairwise
die-dissimilarity matrices and a Bayesian clustering of coins into dies. The
method is described in *Unsupervised Statistical Learning for Die Analysis in
Ancient Numismatics* ([arXiv:2112.00290](https://arxiv.org/abs/2112.00290);
see [Citing](#citing)).

## How it works

The pipeline has two stages:

1. **Image dissimilarities** (`matlab/`, or `python/` — same algorithm, no
   MATLAB needed). Each image is scaled, denoised (total variation + CLAHE), and
   landmarked with Gaussian-process keypoints; SIFT descriptors at those
   keypoints are matched and geometrically filtered between every pair of coins,
   yielding a Procrustes-based dissimilarity and a match count per pair. These
   are combined into a single normalized distance matrix.
2. **R — Bayesian microclustering** (`R/`). The distance matrix is clustered
   with a chaperones MCMC sampler over die partitions; a posterior
   co-clustering matrix is summarized to a point estimate with SALSO. When
   ground-truth die labels exist, normalized mutual information is reported.

## Repository layout

| Path | Purpose |
| --- | --- |
| `matlab/pipeline/` | Dissimilarity pipeline (GP keypoints → SIFT → Procrustes) |
| `matlab/data/` | Dataset exporter, schema validator, and loader |
| `python/` | Python port of the dissimilarity pipeline (no MATLAB required) |
| `R/clustering/` | Bayesian distance microclustering and SALSO summary |
| `config/` | Clustering hyperparameters |
| `data/mat/` | Nero denarii grayscale datasets (Git LFS) |
| `scripts/` | Python dataset exporter |
| `paper/` | Manuscript sources and figures |

## Requirements

For stage 1 you need *either* MATLAB or Python, not both:

- **MATLAB** (developed with R2021b) with the Image Processing, Statistics and
  Machine Learning, and Parallel Computing toolboxes, plus
  [VLFeat 0.9.21](https://www.vlfeat.org) (run its `vl_setup` before the driver).
- **or Python 3.11+** with [uv](https://docs.astral.sh/uv/): `cd python && uv sync`.
  See [`python/README.md`](python/README.md) for usage, parity notes, and the
  validation against a MATLAB reference matrix.
- **R** with `aricode`, `beepr`, `bmixture`, `cluster`, `cowplot`, `ggplot2`,
  `gtools`, `hms`, `import`, `msm`, `mvtnorm`, `optimx`, `plyr`, `readr`,
  `reshape2`, `rootSolve`, `salso`, `Rtsne`, `viridis`, and `viridisLite`.
- Optionally **Python 3** with `numpy<2`, `pillow`, and `hdf5storage` to build
  datasets on machines without MATLAB.

## Running on your own coins

Arrange one dataset as a folder of subfolders, one subfolder per die (or per
hypothesized group; use a single folder if no grouping is known):

```
my_coins/
  die_A/img_001.jpg
  die_A/img_002.jpg
  die_B/img_003.jpg
  ...
```

**1. Export to the dataset schema** (MATLAB, or Python without MATLAB):

```matlab
addpath('matlab/pipeline/helper_functions', 'matlab/data')
export_grouped_images('path/to/my_coins', 'data/mat/my_coins.mat', 'my_coins')
```

```sh
python scripts/export_grouped_images.py path/to/my_coins data/mat/my_coins.mat my_coins
```

**2. Compute dissimilarities** (MATLAB):

```matlab
run('path/to/vlfeat-0.9.21/toolbox/vl_setup.m')
setenv('DIEGEST_DATA_MAT', fullfile(pwd, 'data/mat/my_coins.mat'))
setenv('DIEGEST_DATASET_ID', 'my_coins')
setenv('DIEGEST_OUTPUT_DIR', fullfile(pwd, 'results/matlab'))
setenv('DIEGEST_N_LANDMARKS', '300')   % keypoints per image, see below
setenv('DIEGEST_RAD_CUT', '150')       % radial crop in pixels, see below
run('matlab/pipeline/main.m')
```

Or with the Python port, which honours the same environment variables and
writes the same filenames:

```sh
cd python && uv sync
uv run diegest \
  --data-mat ../data/mat/my_coins.mat --dataset-id my_coins \
  --n-landmarks 300 --rad-cut 150 --output-dir ../results/python
```

This writes a square distance CSV and a `_labels.csv` ordering table to the
output directory. Two parameters are dataset-dependent and worth tuning:
`DIEGEST_N_LANDMARKS` (number of GP keypoints; pick the largest value that does
not start placing keypoints in flat, uninformative regions — 300 was used for
the Nero obverses) and `DIEGEST_RAD_CUT` (radius removing the edge/legend
region after scaling to height 380). All other parameters (TV weights 0.8/0.7,
CLAHE clip 0.001, RBF length scale 5, match ratio 1.3, filter fraction 0.2,
rotation limit π/3) are the pipeline defaults described in the paper.

**3. Cluster into dies** (R, from `R/clustering` because of relative
`source()` calls):

```sh
cd R/clustering
Rscript diegest_cluster.R "../../results/matlab/DISTANCE.csv" \
  "../../results/matlab/DISTANCE_labels.csv" \
  "../../config/clustering_hyperparameters.csv" --restart
```

The hyperparameter file sets the expected cluster-size prior (mean 5, variance
15), maximum cluster size 25, and 750,000 MCMC iterations (half burn-in,
thinning 10). Outputs include diagnostic plots, checkpoints, and a final
`_prediction.csv` with the estimated die partition; NMI against the folder
grouping is printed when available.

## Included data: Nero denarii

`data/mat/` ships six die-labeled grayscale datasets of Neronian denarii,
stored via Git LFS, ready to run through the pipeline above. Obverses are
studied as a single set because the mint combined obverse dies with reverse
dies of several types; reverses are grouped by *RIC* I² type:

| File | Coin face | Images | Dies |
| --- | --- | ---: | ---: |
| `nero_obverse.mat` | Obverse | 1,606 | 303 |
| `nero_reverse_ric53.mat` | Reverse, RIC I² 53 | 586 | 171 |
| `nero_reverse_ric55.mat` | Reverse, RIC I² 55 | 130 | 35 |
| `nero_reverse_ric57.mat` | Reverse, RIC I² 57 | 112 | 20 |
| `nero_reverse_ric60.mat` | Reverse, RIC I² 60 | 532 | 167 |
| `nero_reverse_ric62.mat` | Reverse, RIC I² 62 | 243 | 55 |

Each MAT file (v7.3) contains source-resolution grayscale `uint8` images, die
group labels, filenames, SHA-256 checksums of the source photographs, and
dataset metadata. See `data/README.md` for the schema and rights notes. To
check a dataset's structure and counts:

```matlab
addpath('matlab/data')
validate_image_dataset('data/mat/nero_obverse.mat', 1606, 303)
```

## Runtime

On an Apple M1 Max (32 GB RAM): roughly 1 hour for the obverse dissimilarity
matrix (~1,600 images) and 3 hours for its microclustering. Runtime scales
quadratically in the number of images and depends on cores and MCMC settings.

## Related software

- [diegest-cluster](https://github.com/adisidev/diegest-cluster) — a newer
  R implementation of the clustering stage with a Shiny UI, resumable chunked
  runs, and progress/metrics tooling.
- [RedClust.jl](https://github.com/abhinavnatarajan/RedClust.jl) — Julia
  package for Bayesian clustering of high-dimensional data using pairwise
  dissimilarities.

## Citing

If you use this code or data, please cite the paper:

```bibtex
@article{heinecke2021unsupervised,
  title   = {Unsupervised Statistical Learning for Die Analysis in Ancient Numismatics},
  author  = {Heinecke, Andreas and Mayer, Emanuel and Natarajan, Abhinav and Singhania, Adi},
  journal = {arXiv preprint arXiv:2112.00290},
  year    = {2021}
}
```

## License

The software in this repository is released under the terms in `LICENSE`.
Third-party dependencies (VLFeat, R packages), coin photographs, and manuscript
content may carry their own licenses and rights; see `data/README.md` for the
image-rights note.
