# MATLAB dissimilarity pipeline

`main.m` and its helpers compute the pairwise coin dissimilarity matrix:
preprocessing (scaling, total-variation denoising, CLAHE), Gaussian-process
keypoint construction, SIFT descriptors at the GP keypoints (VLFeat),
descriptor pre-matching, in-house geometric match filtering, and a combined
Procrustes/match-count distance.

The algorithm code is a frozen copy of the source used for the paper. `main.m`
carries portability-only changes: input, output, and per-dataset settings are
read from environment variables (`DIEGEST_DATA_MAT` or `DIEGEST_IMAGE_DIR`,
`DIEGEST_DATASET_ID`, `DIEGEST_OUTPUT_DIR`, `DIEGEST_RAD_CUT`,
`DIEGEST_N_LANDMARKS`) instead of hard-coded paths, and helpers are located
relative to the script. No algorithm defaults were changed. The in-file
defaults (`rad_cut=150`, `n_landmarks=50`) are starting points; both parameters
are dataset-dependent and documented in the root README.

An unused bounded-distortion filtering branch (requiring YALMIP and MOSEK) is
not included; `main.m` uses the in-house geometric filter described in the
paper. `read_grouped_images.m` reads a grouped image directory directly, but
the schema MAT exporter (`matlab/data/`) is the recommended ingestion path.

VLFeat 0.9.21 is an external dependency and is not vendored; run its
`vl_setup` before `main.m`.
