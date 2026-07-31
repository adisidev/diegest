# MATLAB dissimilarity pipeline

`main.m` and its helpers compute the pairwise coin dissimilarity matrix:
preprocessing (scaling, total-variation denoising, CLAHE), Gaussian-process
keypoint construction, SIFT descriptors at the GP keypoints (VLFeat),
descriptor pre-matching, in-house geometric match filtering, and a combined
Procrustes/match-count distance.

`main.m` reads its configuration from environment variables
(`DIEGEST_DATA_MAT` or `DIEGEST_IMAGE_DIR`, `DIEGEST_DATASET_ID`,
`DIEGEST_OUTPUT_DIR`, `DIEGEST_RAD_CUT`, `DIEGEST_N_LANDMARKS`) and locates
its helpers relative to itself, so it can be run from anywhere. The in-file
defaults (`rad_cut=150`, `n_landmarks=50`) are starting points; both
parameters are dataset-dependent and documented in the root README.

`read_grouped_images.m` reads a grouped image directory directly, but the
schema MAT exporter (`matlab/data/`) is the recommended ingestion path. The
method itself is described in the accompanying paper (see the root README).

VLFeat 0.9.21 is an external dependency and is not vendored; run its
`vl_setup` before `main.m`.
