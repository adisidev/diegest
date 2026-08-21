# diegest GUI (MATLAB App Designer)

`diegest.mlapp` is a small App Designer front end for the dissimilarity stage of the pipeline. It does what `matlab/pipeline/main.m` does, interactively: pick a folder of grouped coin images, set the keypoint parameters, look at the Gaussian-process keypoints overlaid on each pre-processed image before committing to a full run, then compute and write the distance matrix.

It is a convenience wrapper, not a separate method. The outputs are identical in format to `main.m`'s, and for the same parameters they are produced by the same computation.

## Running it

Requires MATLAB with the Image Processing, Statistics and Machine Learning, and Parallel Computing toolboxes, plus [VLFeat 0.9.21](https://www.vlfeat.org).

```matlab
run('/path/to/vlfeat-0.9.21/toolbox/vl_setup.m')   % VLFeat is not vendored
addpath('matlab/app')                              % from the repository root
diegest_setup                                      % puts the app and its helpers on the path
diegest                                            % opens the GUI
```

`diegest_setup.m` adds `matlab/pipeline/misc_functions`, `matlab/pipeline/helper_functions`, and `matlab/app` in that order. The order matters: five helpers here share a name with a pipeline helper but take different arguments (GUI progress handles instead of console printing), and `matlab/app` has to come last so it sits in front of the path and shadows them. `diegest_setup` verifies that each of those five actually resolves into `matlab/app` and errors if not, because `textProgressBar` in particular would otherwise misbehave silently rather than complain about the argument count. You can also open `diegest.mlapp` in App Designer and press Run, as long as the same three directories are on the path in the same order.

Do not run `matlab/pipeline/main.m` in a session where `diegest_setup` has been called; start a fresh MATLAB session for it instead.

### MATLAB version

The app was developed for and should be used with **MATLAB R2021b**, the version the paper's results were produced under. It has not been re-validated on later releases. A move to R2025 may happen later if the MATLAB code is still needed once the Python port lands — see the `python-port` branch — so for now treat R2021b as the supported target.

## Controls

| Control | Meaning |
| --- | --- |
| **Select Image Directory** | Root of the dataset: one subfolder per die or hypothesized group, `*.jpg` read recursively. Outputs go to an `output/` folder created next to it. |
| **Calculate Keypoints** | Reads and pre-processes the images on first press (and writes the `_labels.csv` ordering table), then computes GP keypoints. Press it again after changing parameters to recompute keypoints without re-reading the images. |
| **Previous** / **Next** | Step through the pre-processed images with their keypoints drawn on top, to check the parameters before a full run. |
| `landmarks` | Number of GP keypoints per image, the same for every image in a dataset (`n_landmarks` in `main.m`; default 150 here). Pick the largest value that does not start placing keypoints in flat, uninformative regions. |
| `rad_cut` | Radial crop in pixels after scaling to height 380 (`rad_cut` in `main.m`; default 60 here). Removes the coin edge and outer legend from keypoint placement. |
| `inner_rad` / `outer_rad` | **App-only feature, no counterpart in `main.m`.** When both are strictly positive the admissible keypoint region becomes an annulus, excluding a mid-radius band from keypoint placement. Leave both at 0 to reproduce the published `rad_cut` disc behaviour exactly. |
| **Begin Estimation** | Runs descriptors, matching, and the combined distance for every image pair, and writes the distance CSV. |

Fixed parameters (image height 380, TV weights 0.8/0.7, CLAHE clip 0.001, RBF length scale 5 and window 15, SIFT neighbourhood 3, match ratio 1.3, filter fraction 0.2, rotation limit π/3) match `main.m`'s defaults and are not exposed in the UI.

## Outputs

Written to an `output/` directory created beside the selected image directory, with the same names and formats `main.m` produces:

- `<dataset>_labels.csv` — the image ordering table (`ImageNumber`, `Folder`, `Group`, `ImageName`), written when keypoints are first calculated.
- `<dataset>_(r<rad_cut>-l<landmarks>).csv` — the square combined distance matrix, written by **Begin Estimation**. The output name is also copied to the clipboard, since the R clustering stage takes it as an argument.

Both feed straight into `R/clustering/diegest_cluster.R`; see the root README.

## Matcher provenance

The working copy of the app resolved its geometric match filtering through a third-party bounded-distortion filter (an implementation of Lipman et al. 2014, carrying a YALMIP dependency) behind a `use_bd_match` flag. That code has no redistribution grant, so it is not in this repository and the branch calling it has been removed from `get_proc_and_n_matches.m`.

The app always called that function with `use_bd_match = false`, so the removed branch was dead in practice. What remains is exactly the published matching path on which the paper's results were produced and validated: `vl_ubcmatch` pre-matching, the in-house `filter_matches`, then `procrustes`. The app now resolves `prematches_for_descriptors` and `filter_matches` from `matlab/pipeline/helper_functions/`, so it and `main.m` literally share those files.

**This adaptation has not been executed under MATLAB.** No MATLAB license was available on the machine where the app was added to the repository, so the checks performed were static only: every function the app calls resolves to exactly one file with a compatible argument count, and nothing in the committed set references the removed third-party code. It should be smoke-tested on a MATLAB machine — ideally by running one small dataset through both the app and `main.m` with matching parameters and comparing the distance CSVs — before its output is relied on.

## Files

App-specific variants, which differ from the identically named pipeline helpers only in progress reporting and in the split noted below:

| File | Provenance |
| --- | --- |
| `diegest.mlapp` | The App Designer app, byte-identical to the August 2024 working copy. |
| `read_grouped_images.m` | Pipeline version plus GUI progress arguments and an ImageMagick fallback for JPEGs `imread` refuses. |
| `prepare_images.m` | Pipeline version with the keypoint computation split out into `calculate_landmarks.m` and GUI progress arguments. |
| `calculate_landmarks.m` | The keypoint loop from the pipeline's `prepare_images.m`, plus the `inner_rad`/`outer_rad` annulus option. App-only file. |
| `calculate_descriptors.m` | Pipeline version with a `uiprogressdlg` handle in place of console printing. |
| `textProgressBar.m` | Pipeline version driving a `uiprogressdlg` instead of a command-window bar. |
| `get_proc_and_n_matches.m` | Pipeline version with the third-party bounded-distortion branch removed; see above. |
| `diegest_setup.m` | Path setup for the app. New with this directory. |

Everything else the app needs is shared, unmodified, with the pipeline: `RBF_diag.m`, `RBF_mix.m`, `stacked_RBF_mixes.m`, `prematches_for_descriptors.m`, `filter_matches.m`, and `GetFullPath.m` from `matlab/pipeline/helper_functions/`, and `adaptTVdenoise.m`, `divergence_of_normalised_gradient.m`, `tv_norm.m` from `matlab/pipeline/misc_functions/`.
