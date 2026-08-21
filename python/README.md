# diegest — Python dissimilarity pipeline

A Python port of the MATLAB image-dissimilarity stage of [diegest](../README.md), the automatic die-analysis pipeline for ancient coins described in *Unsupervised Statistical Learning for Die Analysis in Ancient Numismatics* ([arXiv:2112.00290](https://arxiv.org/abs/2112.00290)).

It does everything `matlab/pipeline/main.m` does — load a dataset, preprocess and landmark every image with Gaussian-process keypoints, describe those keypoints with SIFT, match and geometrically filter every image pair, and combine the Procrustes distances and match counts into one distance matrix — and writes the same two CSV files, so the R clustering stage in `R/clustering/` consumes the output unchanged. No MATLAB, no VLFeat, no toolbox licences.

There is a [web UI](#web-ui) too, replacing the MATLAB App Designer front end: live sliders for the two dataset-dependent parameters with the keypoint overlay redrawing as you drag, then a one-button estimation run.

The MATLAB sources are untouched and remain the reference implementation. Every module here names the `.m` file it stands in for, and the judgement calls are documented below and in the module docstrings.

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
cd python
uv sync
```

That creates `.venv` with numpy, scipy, opencv-python, scikit-image, h5py and pillow, and installs `diegest` in editable mode with a `diegest` console script.

Add `--extra web` for the [web UI](#web-ui), which pulls in FastAPI and uvicorn and adds a `diegest-web` script:

```sh
uv sync --extra web
```

## Usage

The CLI honours the same environment variables as `main.m`, so an existing MATLAB invocation translates directly:

```sh
export DIEGEST_DATA_MAT="$PWD/../data/mat/nero_reverse_ric55.mat"
export DIEGEST_DATASET_ID=nero_reverse_ric55
export DIEGEST_OUTPUT_DIR="$PWD/../results/python"
export DIEGEST_N_LANDMARKS=300
export DIEGEST_RAD_CUT=150
uv run diegest
```

Every variable also has a flag, which takes precedence:

```sh
uv run diegest \
  --data-mat ../data/mat/nero_reverse_ric55.mat \
  --dataset-id nero_reverse_ric55 \
  --n-landmarks 300 --rad-cut 150 \
  --output-dir ../results/python
```

A directory of per-die subfolders of JPEGs works too, in place of a schema MAT file:

```sh
uv run diegest --image-dir path/to/my_coins --dataset-id my_coins
```

Useful extras: `--workers N` (default: all cores), `--limit N` to process only the first N images for a smoke run, `--save-raw` to also dump the raw `proc` and `n_matches` matrices, `--quiet` to silence progress. `uv run diegest --help` lists the pipeline constants (`--tv1`, `--clip1`, `--tv2`, `--thresh`, `--filter-thresh`, `--length-scale`, `--nhd-size`, `--sift-layer`, …), all defaulted to `main.m`'s values.

### Output

Two files, named exactly as MATLAB names them — `<dataset>_(r<rad_cut>-l<n_landmarks>).csv` and `<dataset>_(r<rad_cut>-l<n_landmarks>)_labels.csv`:

* the **distance matrix**, comma separated, no header, 15 significant digits, literal `Inf`. As in MATLAB it is *not* symmetric: only the strict upper triangle holds distances, and the diagonal and lower triangle are `Inf` (because `1 / n_matches` is `1 / 0` there). `diegest_cluster.R` zeroes the diagonal and lower triangle, adds the transpose, and maps `Inf` to 1.01.
* the **labels table** with `ImageNumber, Folder, Group, ImageName`, giving the row order and the ground-truth die grouping.

Feed both straight to the R stage:

```sh
cd ../R/clustering
Rscript diegest_cluster.R \
  "../../results/python/nero_reverse_ric55_(r150-l300).csv" \
  "../../results/python/nero_reverse_ric55_(r150-l300)_labels.csv" \
  "../../config/clustering_hyperparameters.csv" --restart
```

### Runtime

On an Apple M1 Max (10 cores):

| Dataset | Images | Pairs | Load | Prepare + describe | Pairs | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nero_reverse_ric55`, 190 landmarks | 130 | 8,385 | 0.3 s | 2.0 s | 1.3 s | **3.7 s** |
| `nero_reverse_ric55`, 300 landmarks | 130 | 8,385 | 0.3 s | 4.1 s | 1.8 s | **6.4 s** |
| `nero_obverse`, 300 landmarks | 1,606 | 1,288,815 | 3.3 s | 21.1 s | 88.9 s | **113 s** |

The top-level README reports roughly an hour for the MATLAB stage on the obverse set, so the port is about 30× faster on the same hardware — mostly from replacing `get_lms`'s 961-fold kernel loop with two small matrix products (see below) and from vectorising the pairwise descriptor distances.

Peak memory is dominated by holding the decoded dataset: 2.9 GiB for the 1,606 obverses (768 M pixels as `float32`), plus roughly `n_landmarks × 128 × 4` bytes of descriptors per image per worker for the pairwise stage — 250 MB per worker at 300 landmarks and 1,606 images. Use `--workers` to trade throughput for memory.

## Web UI

`diegest-web` is a local, single-user web front end for the same pipeline — the replacement for the MATLAB App Designer app (`diegest.mlapp`) that shipped with the original: point it at a dataset, scrub through the coins with the keypoint overlay drawn on top, tune the two dataset-dependent parameters until the keypoints look right, then launch the full estimation.

It is an optional extra so the library and CLI keep a numeric-only dependency set:

```sh
cd python
uv sync --extra web
uv run diegest-web
```

That prints `diegest web UI: http://127.0.0.1:8765/`. Open it. `--port` moves it, `--source PATH` loads a dataset at startup, `--open` launches your browser, and `--host` exists but should stay on loopback: the app reads the local filesystem by design and has no authentication, so don't expose the port.

### Controls

**Dataset.** A text field for a path, because this is a local tool reading the local filesystem — either a directory of per-die subfolders of `.jpg` files or a schema `.mat` dataset. **Load** decodes it and reports the image and group counts. Loading a second dataset replaces the first.

**n_landmarks** and **rad_cut** sliders, each paired with an editable number box (type a value and press Enter, or drag). These are the two parameters the paper says are dataset-dependent and worth tuning; everything else is a pipeline default and is not exposed. The overlay redraws as you drag.

**Navigation.** Prev/Next wrap around the dataset like the MATLAB app's buttons did, ← and → arrow keys do the same, and a "go to #" box jumps to an index. The bar above the image shows `i / N`, the filename, the frame size, the keypoint count, and how long landmark selection took; the panel shows the source folder and the group (die) label.

**Estimation.** An output directory field (default `results/python`) and **Run estimation**, which starts the full pipeline — descriptors, all pairs, combination — as a background job at the current slider values. A progress bar and a status line report the stage, pairs done/total, elapsed time and ETA; on completion the two output paths appear, ready to hand to the R clustering stage. Only one estimation runs at a time; a second request is refused rather than queued.

### What the overlay shows

Red dots are the GP keypoints, in the order the greedy selection picked them — so raising `n_landmarks` only ever adds dots, never moves the existing ones. The dashed circle is the region of interest: relief outside it is zeroed before selection, so a *larger* `rad_cut` gives a *smaller* circle and excludes more of the coin edge and legend. The radius is `(min(frame dimensions) − rad_cut) / 2` on the Laplacian-weight array, which is why 2 pixels of `rad_cut` buy 1 pixel of radius. Push `rad_cut` far enough and the region collapses; the payload flags that and the status line says so, because the keypoints it returns then mean nothing.

The image behind the dots is the *preprocessed* frame (cropped, scaled to height 380, TV-denoised, CLAHE'd, TV-denoised again) — what the landmark stage actually sees, not the source photograph.

### Why the sliders can be live

Preprocessing depends on none of the landmark parameters, so the server caches the preprocessed frame per image index and re-runs only `get_landmarks` when a slider moves. On the RIC I² 55 reverses a preview against a cached frame takes 40–90 ms over HTTP (300 keypoints at the upper end), and the browser debounces at 90 ms, so a drag tracks the cursor. The first visit to an image adds preprocessing, another ~30 ms.

The MATLAB app could not work this way: its "Calculate Keypoints" button ran landmark selection over the *whole dataset* before it could show you one coin, so trying a different `rad_cut` meant another full pass and another progress dialog. Reordering the work — lazily, per displayed image — is the entire difference.

### Endpoints

Handy if you want to script against it; `/api/docs` serves the generated OpenAPI page.

| Endpoint | Purpose |
| --- | --- |
| `GET /` | the single-page UI |
| `GET /api/defaults` | pipeline defaults and slider bounds, so the page has one source of truth |
| `GET /api/state` | dataset summary plus the estimation job snapshot |
| `POST /api/load` | `{"source": path}` — load a directory or `.mat` |
| `GET /api/image/{i}` | the preprocessed frame as an 8-bit greyscale PNG |
| `GET /api/preview/{i}?n_landmarks=&rad_cut=` | keypoints, ROI circle, and image metadata as JSON |
| `POST /api/run` | start the estimation: `n_landmarks`, `rad_cut`, `output_dir`, optional `workers` |
| `GET /api/run` | poll progress: stage, done/total, elapsed, ETA, output paths, error |

The web layer calls the same `run_pipeline`, `write_distance_csv` and `write_labels_csv` the CLI does; the only pipeline change it needed was an optional progress callback and splitting `preprocess_image` out of `prepare_image`. Matrices it writes are identical to the CLI's — the RIC I² 55 validation reproduces to the digit (Pearson 0.9732, Spearman 0.9775) through either entry point.

### Not carried over from the MATLAB app

The App Designer version had `inner_rad` and `outer_rad` fields alongside `rad_cut`, for an annulus-mask variant of the region of interest — keypoints restricted to a ring rather than a disc. That variant is not part of the public pipeline in `matlab/pipeline/` (`get_KWtrace` only implements the single-disc `rad_cut` mask), so it is not reproduced here. Its `Console` panel is replaced by the status line, and its clipboard copy of the output name by the output paths shown on completion.

### Checking the UI in a real browser

`uv run pytest` covers the API but cannot tell you whether a control has been pushed outside the panel or whether the keypoint overlay actually sits on the coin. `scripts/browser_check.py` drives the running page with Playwright and asserts exactly that: nothing inside the control panel escapes the panel's box at any viewport, the overlay's box and aspect ratio track the bitmap (sampled every animation frame through rapid navigation and a slider sweep, so transient states are caught, not just the settled one), the slider and its number box agree with the number of dots actually drawn, and the browser console stays clean.

Playwright is deliberately *not* a project dependency — it would put a browser download in the way of everyone running `uv sync`, for a check that needs a running server anyway:

```sh
pip install playwright && playwright install chromium
uv run diegest-web --port 8642 --source ../data/mat/nero_reverse_ric55.mat &
uv run --with playwright python scripts/browser_check.py --url http://localhost:8642/ --shots /tmp/shots
```

It exits non-zero and lists every violation. Worth running after any change to `web/static/index.html`: the four layout and state bugs it now guards against all passed the API suite without complaint.

## Architecture

| Module | Replaces | Notes |
| --- | --- | --- |
| `matlab_compat.py` | `gradient`, `divergence`, `imresize`, `adapthisteq`, `conv2`, `find(x == max(x))` | MathWorks routines reimplemented rather than substituted; see below |
| `tv.py` | `misc_functions/adaptTVdenoise.m`, `tv_norm.m`, `divergence_of_normalised_gradient.m` | explicit TV flow |
| `kernels.py` | `helper_functions/RBF_diag.m`, `RBF_mix.m`, `stacked_RBF_mixes.m` | plus the separability identity used to speed up landmarking |
| `landmarks.py` | the private functions of `helper_functions/prepare_images.m` | `im_cut`, `im_to_width`, `get_w_laplace`, `get_KWtrace`, `get_lms` |
| `preprocess.py` | the `parfor` body of `prepare_images.m` | resize → TV → CLAHE → TV → landmarks |
| `descriptors.py` | `helper_functions/calculate_descriptors.m` | `vl_sift` custom frames → `cv2.SIFT.compute` |
| `matching.py` | `helper_functions/prematches_for_descriptors.m`, `filter_matches.m` | includes a `vl_ubcmatch` reimplementation |
| `procrustes.py` | MATLAB `procrustes(X, Y, 'reflection', false)` | `scipy.spatial.procrustes` is not equivalent |
| `pairwise.py` | `helper_functions/get_proc_and_n_matches.m` + `main.m`'s combination block | |
| `dataset.py` | `matlab/data/load_image_dataset.m`, `helper_functions/read_grouped_images.m` | v7.3 MAT via h5py |
| `pipeline.py` | `main.m`'s driver | process pool in place of `parfor`, MATLAB-compatible CSV writers |
| `cli.py` | `main.m`'s `getenv` block | environment variables plus argparse flags |
| `web/app.py` | `diegest.mlapp`'s callbacks | FastAPI routes; see [Web UI](#web-ui) |
| `web/state.py` | the app's `images`/`prepared_images` properties | loaded dataset, preprocessed-frame cache, estimation job record |
| `web/serve.py` | `runStartupFcn` | `diegest-web` console script |
| `web/static/index.html` | `createComponents` | the whole front end: no build step, no external requests |
| `scripts/compare_with_matlab.py` | — | parity/quality report against a saved MATLAB matrix |
| `scripts/browser_check.py` | — | drives the web UI in a browser and asserts it is not visibly broken |

## Parity notes

These are the places where translating the MATLAB required a decision rather than a transcription.

### Total-variation denoising is *not* Chambolle

`adaptTVdenoise.m` looks like a call for `skimage.restoration.denoise_tv_chambolle`, and it is not. It runs an explicit **total-variation flow** (mean-curvature motion),

```
u ← u + step · div( ∇u / sqrt(|∇u|² + ε²) ),   ε = 0.01, step = ε/4 = 0.0025
```

stopping as soon as the TV seminorm has dropped to `thresh_scale` times its starting value, or after 100 iterations. So `tv1 = 0.8` is a *target TV ratio* — "diffuse until 20% of the total variation is gone" — not a regularisation weight. Chambolle's algorithm solves a different (ROF) problem and its `weight` has no comparable meaning, so `tv.py` implements the flow directly. On the Nero reverses the first pass typically converges in about 9 iterations.

`tv_norm.m` is reproduced verbatim including two oddities: it forms `im + min(im)` rather than `im - min(im)`, and divides by the `max` of the *original* array. Because the transform is affine the seminorm reduces to `sum |∇im| / max(im)`, but `max(im)` drifts as the flow proceeds and so participates in the stopping rule — hence no "tidying up".

### CLAHE is reimplemented, not delegated to scikit-image

`skimage.exposure.equalize_adapthist` is close to MATLAB's `adapthisteq` but differs in a way that propagates: it calls `rescale_intensity` first, contrast-stretching each image to its own min/max, whereas MATLAB (with `'Range'` at its default `'full'`) always maps the **fixed** range [0, 1]. Two images differing only by a global offset therefore come out identical under scikit-image and different under MATLAB. `matlab_compat.adapthisteq` implements the MathWorks algorithm instead: an 8×8 tile grid, per-tile clipped histogram equalisation against [0, 1] with

```
clip = ceil(numPixInTile / numBins) + round(clipLimit · (numPixInTile − ceil(numPixInTile / numBins)))
```

(so `ClipLimit = 0` gives a perfectly flat histogram and hence a global linear ramp, and `1` gives unclipped equalisation — matching the documented semantics), the order-dependent two-pass excess redistribution, and bilinear interpolation of the four surrounding tile mappings.

The one detail reconstructed rather than transcribed is the **padding**: MATLAB pads symmetrically so every tile has an integral *and even* size, and the exact split across the two borders is not documented. We pad to the next multiple of `2 × numTiles`, splitting the padding across the borders. For the pipeline's fixed height of 380 with 8×8 tiles this reproduces MATLAB exactly (2 rows top, 2 rows bottom, tile height 48); widths vary per image, so an occasional one-pixel difference in where the tile grid falls is possible.

Note that at the pipeline's `clip1 = 0.001` the clip is very tight — 11 counts per bin out of 2,304 pixels — so this CLAHE pass is much gentler than a default `ClipLimit = 0.01` run would be.

### `imresize` is reimplemented too

MATLAB's default `imresize` is bicubic **with antialiasing**: when shrinking, the cubic kernel is stretched by `1/scale` so the whole footprint is averaged in. OpenCV's `INTER_CUBIC` does not do this and `INTER_AREA` is a box filter, so neither reproduces it. `matlab_compat.imresize` implements MATLAB's `contributions`/`resizeAlongDim` pair, including the output-to-input coordinate mapping `u = x/scale + 0.5(1 − 1/scale)`, index clamping at the borders, and resizing the smaller-scale dimension first. It is exact on affine images away from the border (verified to 1e-12 in the tests) and, like MATLAB on floating-point input, does not clip bicubic overshoot — which is why `preprocess.py` clamps to [0, 1] before CLAHE, mirroring what `adapthisteq` does internally.

### The GP landmarking, and what the MATLAB actually computes

`get_lms` is the subtle core. Writing `k` for the RBF with length scale `l = 5` and `w` for the Laplacian interest weights, the MATLAB code treats `w` as a diagonal weighting of a GP prior with covariance `K W K`:

* `get_KWtrace` computes the **diagonal** `S[p] = (K W K)[p, p] = Σ_q w[q] k(p, q)²` as `conv2(w_cut, RBF2, 'same')`, where `RBF2` is the *squared* RBF (the MATLAB comment's "extra factor 2 since prod of two exp kernels"). `w_cut` first zeroes everything outside a disc of radius `(min(H, W) − rad_cut)/2` centred on the image, which is the region of interest that excludes the coin edge.
* the greedy loop picks the maximum of the running **posterior** variance and applies the rank-one Schur update `S[q] ← S[q] − (K W K)[p*, q]² / (K W K)[p*, p*]` over a 31×31 window around the pick.

Three faithful-but-noteworthy details are reproduced rather than corrected:

1. **The normaliser comes from the prior, not the posterior.** `K = KWtrace(new_x, new_y)` reads the prior variance at the newly selected point, where a textbook greedy GP would use the current posterior value. This is MATLAB's choice and we keep it. (The manuscript's own §"Gaussian process keypoints" notes that the exact and approximate posteriors gave no notable difference.)
2. **Keypoints are one pixel off.** `w` comes from a `'valid'` convolution, so it is 2 pixels smaller than the image and its index `(r, c)` is centred on image pixel `(r+1, c+1)`. MATLAB hands those indices to `vl_sift` as image coordinates, so every keypoint sits one pixel up and to the left of the Laplacian window that selected it. It is a uniform shift across every image and therefore harmless — and reproducing it keeps the descriptor supports aligned with a MATLAB run.
3. **Ties break in column-major order.** `find(S == max(max(S)))` returns MATLAB's first hit, which is the lowest *column* index; `numpy.argmax` would return the lowest row index. `matlab_compat.argmax_column_major` restores MATLAB's order so the greedy sequence is reproducible.

The one deliberate *algorithmic* change is a speedup. MATLAB evaluates the cross-covariance block with a `(2c+1)² = 961`-fold loop over `stacked_RBF_mixes`, each iteration summing a 31×31 elementwise product. That double sum separates:

```
KW_s[m, n] = Σ_{a,b} W[a,b] · G0[a,b] · g(a − m) · g(b − n)  =  (A (W ∘ G0) A)[m, n]
```

with `A[m, a] = g(a − m)` a symmetric Toeplitz matrix and `G0 = outer(A[c], A[c])`. Two 31×31 matrix products replace ~900k multiply-adds. `tests/test_kernels.py::test_shift_matrix_reproduces_the_matlab_triple_loop` and `tests/test_landmarks.py::test_get_landmarks_matches_the_literal_matlab_transcription` check this against a literal transcription of the MATLAB loops, so the equivalence is pinned rather than asserted. Similarly, `conv2(w_cut, RBF2, 'same')` is done as two 1-D passes because `RBF2` is a rank-one outer product.

Landmark placement was also checked visually against the manuscript's Fig. `paper/53187_190_5_95GP_red.png` (190 keypoints, `l = 5`, `rad_cut = 95` on obverse 53;187): the port reproduces the figure's spatial distribution — dense on the hair locks, eye, ear and nose profile, sparse on the flat cheek and neck, with the region of interest reaching just into the legend on the right.

### VLFeat `vl_sift` custom frames → OpenCV keypoints

`calculate_descriptors.m` uses SIFT purely as a local-gradient descriptor at fixed frames `(x, y, σ, θ) = (col, row, 3, 0)`. Mapping that onto `cv2.SIFT_create().compute` needed five conventions reconciled:

* **Orientation.** The MATLAB comment says a zero fourth row makes VLFeat "estimate the orientation also". It does not: `vl_sift` only recomputes orientations when the `'Orientations'` option is passed, which `calculate_descriptors.m` does not pass. The reported runs therefore used a *fixed* orientation. VLFeat's MEX converts the MATLAB angle as `angle = π/2 − θ`, so `θ = 0` actually means 90° internally — but a global 90° rotation of the sampling frame is an exact permutation of the 4×4×8 bins (the spatial grid maps onto itself, the orientation bins shift by two), applied identically to every keypoint of every image, so descriptor *distances* are unchanged. We therefore set `KeyPoint.angle = 0`.
* **Scale.** VLFeat's descriptor bin width is `magnif · σ = 3 · 3 = 9` px. OpenCV's is `SIFT_DESCR_SCL_FCTR · size/2 = 3 · size/2`, so `KeyPoint.size = 2σ = 6` gives the same support region.
* **Pyramid level.** VLFeat measures gradients on the scale-space level nearest the frame's σ; for σ = 3 with `sigma0 = 1.6·2^(1/3)` and `S = 3` that is level 2 of octave 0, smoothed to σ ≈ 3.2. OpenCV picks the level from `KeyPoint.octave`, packed as `octave | layer << 8`; layer 3 of octave 0 has `1.6 · 2^(3/3) = 3.2`. Hence the default `--sift-layer 3`. Layer 0 (σ = 1.6) is measurably different and is exposed as a flag rather than hard-coded.
* **Coordinates.** VLFeat's MEX subtracts 1 from the MATLAB frame coordinates to get 0-based pixel positions, and MATLAB passes 1-based indices into the Laplacian weight array — so the 0-based pixel position equals the 0-based index into that array, which is exactly what `get_landmarks` returns. (This is the mechanism of the one-pixel offset described above.)
* **Descriptor scaling.** Both libraries L2-normalise, clamp components at 0.2, renormalise, scale by 512 and saturate to 0–255. VLFeat returns `uint8`; OpenCV returns `float32` holding the same integers. Distances are directly comparable. The 4×4×8 bin *ordering* differs between the two, but only descriptors from the same implementation are ever compared, so it is irrelevant.

### `vl_ubcmatch`'s threshold is on **squared** distances

`prematches_for_descriptors.m` documents the ratio test as acting on "the distance d(D1,D2) multiplied by THRESH". VLFeat's C loop accumulates `Σ δ²` and tests `thresh · best < second_best` on those **squared** accumulators, so `thresh = 1.3` is a distance ratio of `√1.3 ≈ 1.14`, not 1.3. Taking the docstring at face value — applying 1.3 to distances, which is equivalent to 1.69 on squared distances — is far stricter: it cuts the surviving matches so hard that 68% of image pairs fall below the three-match floor and become maximally dissimilar (agreement with the reference drops from 0.978 to 0.554). `matching.ubcmatch` follows the C code, including the strict `<` and the squared-distance scores. The de-duplication that follows keeps, for each keypoint of image *j*, the lowest-distance claimant, and returns the survivors ordered by the image-*j* index — MATLAB's `unique` ordering, reproduced so intermediate arrays stay comparable.

### MATLAB `procrustes`, not `scipy.spatial.procrustes`

`scipy.spatial.procrustes` is not a substitute: it standardises *both* configurations, reports `Σ(A − RB)²` rather than `1 − traceTA²`, and always permits reflections, which `get_proc_and_n_matches.m` explicitly forbids. `procrustes.py` reproduces the MathWorks routine — the reflection-suppression branch that negates the last singular value and column, the `1 − traceTA²` dissimilarity, the degenerate constant-configuration branches (`d = 0` if `X` is constant, `d = 1` if only `Y` is), and the `atan2(T[0,1], T[0,0])` rotation the caller thresholds at π/3.

### Preserved MATLAB control-flow quirks

`get_proc_and_n_matches.m` has two edge cases that are easy to "fix" by accident:

* geometric filtering runs only when there are **more than three** pre-matches (`height(Pf) > 3`), so a pair with exactly three keeps `n_matches = 0` while `proc` is still computed from the *unfiltered* set. The combined distance is `Inf` either way, since `1/0 = Inf`.
* a pair is declared maximally dissimilar (`proc = Inf`, `n_matches = 0`) unless more than two matches survive **and** the fitted rotation is below π/3. With two or fewer points Procrustes can drive the residual to zero and spuriously claim a perfect match.

In `filter_matches.m`, the quadrant tests use mixed strict/non-strict comparisons, so a point exactly on a midline — or a displacement of exactly `(0, 0)` — falls into no quadrant, gets label 0, and can never win its quadrant. `im_cut`'s `im_temp(im_temp > 200) = 255` guard assumes 0–255 pixels but both loaders divide by 255 first, so on real input it never fires; the effective behaviour (drop perfectly constant rows and columns) is what we implement. And `im_cut`'s column mask is taken from the *uncropped* temporary array, not the row-reduced one.

## Validation against a MATLAB reference

MATLAB is not available on the development machine, so the port was validated against a saved MATLAB distance matrix for the RIC I² 55 reverses (`reverses_ric_i2_55.csv`, 125 images — an older revision of the dataset; the shipped `data/mat/nero_reverse_ric55.mat` has 130). Rows are matched by `ImageName` and compared on the 125-image intersection. Both matrices are symmetrised exactly as `diegest_cluster.R` does (zero the diagonal and lower triangle, add the transpose, `Inf → 1.01`) before anything is measured, so the comparison is on the values the clustering stage actually consumes.

Reproduce with:

```sh
uv run diegest --data-mat ../data/mat/nero_reverse_ric55.mat \
  --dataset-id nero_reverse_ric55 --n-landmarks 190 --rad-cut 50 \
  --output-dir /tmp/diegest-out
uv run python scripts/compare_with_matlab.py \
  "/tmp/diegest-out/nero_reverse_ric55_(r50-l190).csv" \
  "/tmp/diegest-out/nero_reverse_ric55_(r50-l190)_labels.csv" \
  reverses_ric_i2_55.csv reverses_ric_i2_55_labels.csv
```

### Recovering the reference's settings

The reference matrix predates `main.m`'s parameterised output naming, so the `n_landmarks` and `rad_cut` it was produced with are not recorded — and they are not free parameters for a parity check, because they change the feature set outright. A sweep over the two recovers them unambiguously. Agreement peaks sharply at **`n_landmarks = 190`, `rad_cut = 50`**, and 190 is exactly one of the keypoint counts the manuscript reports using:

| `rad_cut` → | 40 | 45 | 48 | **50** | 52 | 55 | 60 | 70 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spearman ρ at `n_landmarks = 190` | 0.906 | 0.932 | 0.954 | **0.978** | 0.955 | 0.932 | 0.908 | 0.872 |

with the ridge falling away in `n_landmarks` too (0.937 at 180 and 200, 0.958 at 185 and 195, all at `rad_cut = 50`).

### Results at the recovered settings (`n_landmarks = 190`, `rad_cut = 50`)

| | Python | MATLAB |
| --- | --- | --- |
| Pearson r, all pairs (`Inf → 1.01`) | **0.9732** | |
| Spearman ρ, all pairs | **0.9775** | |
| Spearman ρ, pairs finite in both | **0.9744** | |
| Spearman ρ, same-die pairs only | **0.9909** | |
| Spearman ρ, different-die pairs only | **0.9748** | |
| AUC of distance as a same-die classifier | **0.8966** | **0.8970** |
| mean within-die distance | 0.3803 | 0.3790 |
| mean between-die distance | 0.6694 | 0.6684 |
| within/between separation | 0.2891 | 0.2894 |
| `Inf` pairs of 7,750 | 927 | 880 |

The two matrices agree on which pairs are maximally dissimilar for 802 of the ~950 such pairs, with 70 `Inf` only in Python and 78 only in MATLAB. Runtime for that run: **3.7 s** wall clock for all 130 images and 8,385 pairs.

### The sweep as a check on the judgement calls

The optimum is sharp in every direction, which independently confirms the SIFT and matching decisions above — each was made from first principles by reading the VLFeat sources, then found to be the best-agreeing choice:

| Deviation from the ported settings | Spearman ρ |
| --- | --- |
| as ported (`--sift-layer 3`, `--thresh 1.3` on squared distances, `--nhd-size 3`) | **0.978** |
| `--sift-layer 0` (σ = 1.6 — the naive default) | 0.767 |
| `--sift-layer 1` / `2` / `4` | 0.803 / 0.864 / 0.841 |
| `--thresh 1.2` / `1.4` | 0.867 / 0.854 |
| `--nhd-size 2.5` / `3.5` (i.e. mis-mapping VLFeat's σ to OpenCV's `size`) | 0.790 / 0.843 |

Reading `thresh` as a distance ratio rather than a squared-distance ratio (1.3 → 1.69) collapses agreement to 0.554. `--filter-thresh` was swept separately at the 300 / 150 settings, where 0.1 and 0.3 score 0.533 and 0.653 against `main.m`'s 0.2 at 0.662 — the same picture, that the ported value is the best one.

### Results at the round 300 / 150 settings

At `n_landmarks = 300`, `rad_cut = 150` the two matrices agree far less closely — Pearson 0.628, Spearman 0.662, same-die Spearman 0.867 — simply because 300 keypoints on a much tighter region of interest is a different feature set from the reference's. The *quality* is if anything better than the reference's: AUC 0.922 vs 0.897, separation 0.196, and only 59 `Inf` pairs instead of 880. Runtime 6.4 s. Die-discrimination power is thus at least matched across the whole parameter range tested (AUC stayed in 0.88–0.96 over every configuration swept), while entry-by-entry agreement peaks where the settings coincide.

### Cross-check on the 1,606 Nero obverses

A second saved MATLAB matrix (`nero_obverses_300.csv`, 1,660 images) gives an independent check at 100× the pair count. Its filename records 300 keypoints; `rad_cut` is again unrecorded and sweeps best at 90. On the 1,447 shared images and 1,046,181 shared pairs:

| | Python | MATLAB |
| --- | --- | --- |
| Pearson r, all pairs | **0.747** | |
| Spearman ρ, all pairs | **0.789** | |
| Spearman ρ, same-die pairs only | **0.801** | |
| AUC of distance as a same-die classifier | **0.9155** | **0.8920** |
| mean within-die / between-die distance | 0.320 / 0.527 | 0.386 / 0.541 |
| within/between separation | **0.207** | 0.154 |

This is a weaker reference than the RIC I² 55 one and agrees less closely, for a reason visible in the numbers: it contains just **12** `Inf` pairs in 1.38 million, i.e. essentially every image pair kept at least three matches. No `rad_cut` reproduces that under `main.m`'s current `thresh = 1.3`; loosening the ratio test to 1.1 does (9 `Inf`, and agreement rises to 0.817), which suggests the obverse matrix was produced by an earlier vintage of the matching stage — its filename convention differs from the reverse reference's too. Even so, the port separates dies *better* than the reference here (AUC 0.916 vs 0.892, separation 0.207 vs 0.154).

Runtime for the full obverse set: **113 s** wall clock (3.3 s load, 21.1 s preprocessing + landmarking + descriptors, 88.9 s for 1,288,815 pairs) against the roughly one hour the top-level README reports for the MATLAB stage.

### End-to-end through the R clustering stage

The port's output was fed to `R/clustering/diegest_cluster.R` unmodified, which is the real test of the CSV contract. With no adaptation and no edits to the R sources the script read both files, symmetrised the matrix and substituted 1.01 for `Inf`, split the distances into the within- and cross-cluster sets `A` and `B`, and fitted a Gamma to each — reporting `delta1 is okay` and `delta2 is okay`, i.e. both shape parameters came out above 1. Those two checks are the script's own verdict on whether the distance distribution has a usable shape, so passing them on Python-produced distances is the substantive result. It then solved for the `r`/`p` priors (`p.guess is okay`) and entered the chaperones MCMC with the expected burn-in/sample split.

The MCMC itself is R-side and slow (roughly 20 iterations/second on 130 coins, so tens of minutes for a useful chain), and its output — a SALSO point estimate and an NMI — measures the clustering model rather than this port, so it is not reproduced here as a parity number. The paper's NMI figures remain the reference for that stage.

One incidental note if you reproduce this. `diegest_cluster.R` runs the MCMC in 100,000-iteration chunks and treats the first half of `n_iter` as burn-in, so any `n_iter` of 200,000 or more (including the shipped `config/clustering_hyperparameters.csv` value of 750,000) makes the *first* chunk pure burn-in. `microclustering` then computes `nsamp = floor((niter - burnin) / thin) = 0` and its co-clustering loop runs `for (i in 1:0)`, which in R is `c(1, 0)` — so it indexes row 1 of a zero-row matrix and dies with `subscript out of bounds`. This is a pre-existing bug in the R driver's chunking, unrelated to which pipeline produced the matrix; the validation run used `n_iter = 100,000` (one chunk, half burn-in, half samples) to stay clear of it.

## Known differences from MATLAB

Exact equality is impossible and was never the goal. The gaps, roughly in order of how much they move the numbers:

1. **SIFT implementation.** OpenCV's SIFT is not VLFeat's. Scale, smoothing level, support size and normalisation are matched (see above), but the two differ in gradient interpolation details and in bin layout. This is the irreducible difference.
2. **8-bit descriptor input.** `vl_sift` takes a single-precision image; OpenCV's SIFT only accepts `CV_8U`, so the preprocessed float image is quantised to 256 levels before descriptors are computed. Descriptors are contrast-normalised so the scale change is immaterial, but the quantisation is a real (small) loss.
3. **`BDMatch` is not ported.** `get_proc_and_n_matches.m` can route geometric filtering through Yaron Lipman's bounded-distortion matching instead of the in-house `filter_matches`; `main.m` passes `use_bd_match = false` and `BDMatch.m` is not in the repository, so only the in-house filter exists here. `--sift-layer`, `--thresh` and friends have no effect on that path because it does not exist; a MATLAB run that used it could not be reproduced. (The validated reference evidently did not: agreement reaches 0.973 without it.)
4. **Dataset revision.** The validation reference was computed on an older revision of the RIC I² 55 images (125 vs the shipped 130), so five images have no counterpart and any re-cropping of the shared ones contributes to the residual disagreement.
5. **CLAHE tile padding.** The exact border split MATLAB uses to make tile sizes integral and even is undocumented and reconstructed (see above). It agrees exactly for the fixed height of 380; image widths vary, so the tile grid can land one pixel differently.
6. **Floating-point paths.** MATLAB runs the resize/TV/CLAHE chain in `single`; so do we, but `imresize` accumulates in `float64` before the cast, and BLAS/reduction orders differ. The TV flow's stopping rule is data dependent, so a borderline image can take one iteration more or fewer. (The loaders' `float32` rather than `double` storage is *not* one of these: `prepare_images.m` casts to `single` immediately and the intervening `im_cut` only tests for exact inequality, so the result is bit-identical — checked on real coins in `tests/test_integration.py`.)
7. **Degenerate landmark surfaces.** If `n_landmarks` exceeds the number of pixels with non-zero prior variance (a very large `rad_cut`, or a nearly flat image), the Schur normaliser is zero and the update produces `inf`/`nan` in the posterior surface. MATLAB does this too and equally silently, and because its `max` skips NaN it keeps selecting real maxima; the port matches that (`argmax_column_major` is NaN-aware) and stays quiet. Only an *entirely* NaN surface is an error, and there the port raises a message naming the cause where MATLAB would fail on an empty index.
8. **Tie-breaking beyond the argmax.** `matlab_compat.argmax_column_major` restores MATLAB's order for the landmark search, and `numpy.unique`/stable sorts match MATLAB's `unique`/`sortrows` in the matching stage, but exact ties elsewhere (equal descriptor distances, equal quadrant scores) are not guaranteed to resolve identically.
9. **`im_cut`'s dead threshold.** Reproduced as a no-op for [0, 1] input, which is what both loaders produce. A caller passing 0–255 pixels would get MATLAB's intended near-white flattening; nothing in the pipeline does.

## Tests

```sh
uv run pytest
```

194 cases, all fast (about 5 s total) and none requiring MATLAB or a browser:

* **Kernels** — RBF kernels against their closed forms, the stacked-kernel index layout, and the separability identity against a literal transcription of the MATLAB triple loop.
* **TV flow** — MATLAB `gradient`/`divergence` conventions, `tv_norm`'s exact expression, and the flow's target-ratio, iteration-cap, monotonicity and edge-preservation behaviour.
* **MATLAB primitives** — `imresize` exactness on affine images and its antialiasing, CLAHE clipping and pixel-count conservation, mapping monotonicity, fixed-range semantics, the 380-row tile padding, and column-major and NaN-aware argmax tie-breaking.
* **Landmarks** — `im_cut`'s row/column masks, `im_to_width`'s aspect handling, the region-of-interest geometry, and the greedy selection checked keypoint-for-keypoint against the transcribed MATLAB loop.
* **Descriptors** — the VLFeat→OpenCV size, layer and frame-ordering mapping (including an arithmetic check that layer 3 is the level VLFeat itself would pick), the 0–255 descriptor range, border keypoints, and translation equivariance.
* **Matching** — the ratio test's squared-distance semantics and strictness, the strongest-claimant de-duplication and its output ordering, and the geometric filter's displacement bound, opportunistic tightening and per-quadrant direction voting on synthetic correspondences.
* **Procrustes** — identical, similarity-transformed, reflected, two-point and degenerate constant configurations, and the divergence from `scipy.spatial.procrustes`.
* **Combination and I/O** — the min-max transform's `Inf` handling, monotonicity in each ingredient, the upper-triangular structure the R stage expects, and the CSV/naming contract.
* **Substitute rejection** (`test_substitutes.py`) — runs `denoise_tv_chambolle`, `equalize_adapthist` and `cv2.resize` side by side with the port and measures how far they diverge, so the reimplementations are justified empirically rather than by assertion.
* **Integration** — both dataset loaders (the MAT case skips if Git LFS has not been pulled), preprocessing and describing a real coin, and a full driver run on synthetic dies that checks same-die pairs come out closer and the written CSVs round-trip.
* **Web API** (`test_web.py`, skipped without the `web` extra, 44 cases) — every endpoint through FastAPI's `TestClient` against a synthetic two-die dataset, with no browser automation: the page serves with its controls present, load classifies directories against `.mat` files and reports bad paths, previews honour both sliders and reuse the cached frame, the ROI geometry and the greedy-prefix and determinism properties of the keypoints hold, a full estimation is polled to completion and its CSVs checked against MATLAB's contract, the single-run lock refuses a second start and releases afterwards, and a failing pipeline surfaces in the job record instead of vanishing in the thread.
