# R clustering stage

`diegest_cluster.R` clusters a coin dissimilarity matrix into dies. It is a
command-line driver: pass a distance CSV, its `_labels.csv` companion, and a
hyperparameter CSV (see `config/clustering_hyperparameters.csv`), and run it
from this directory because it sources its companions by relative path:

```sh
Rscript diegest_cluster.R DISTANCE.csv DISTANCE_labels.csv \
  ../../config/clustering_hyperparameters.csv --restart
```

It fits within/between distance distributions, initializes with k-medoids,
runs chaperones microclustering, and summarizes the posterior co-clustering
matrix with SALSO. Outputs include diagnostic plots, MCMC checkpoints,
intermediate predictions, and a final `_prediction.csv` with the estimated die
partition; when the labels file carries a ground-truth grouping, normalized
mutual information is reported. Interrupted runs resume with `--restart`.

The MCMC runs in chunks of 100,000 iterations and the script exits after each chunk, so a full run means invoking the command repeatedly until it prints `MCMC completed`. A resuming chunk skips the prior fitting and takes the priors from the checkpoint, which is what earlier runs effectively did anyway — the checkpoint's `model.params` overwrote any refit — but without paying for it, 20+ minutes per chunk at obverse scale. Pass `--resume-full` to force the setup to run again, for a run that died before the MCMC started.

`MCMC_functions.r` computes the chaperones allocation logprobs with grouped per-cluster sums (`collapse::fsum`) rather than one loop per candidate cluster. This is an algebraic reassociation of exactly the same arithmetic and draws from exactly the same random stream: same-seed chains are bit-identical to the loop version through 750,000 iterations, including the terminal RNG state, the co-clustering matrix, and the SALSO point estimate. It is worth about 2.2x at 125 images and about 18-27x at 1,600, since the old inner loop was `O(K*n)` per candidate where the grouped pass is `O(n)` once.

It also guards the co-clustering matrix on `nsamp > 0` and saves the end-of-chunk chain state (`final_clusts`/`final_r`/`final_p`). Both are needed because the driver runs in fixed 100,000-iteration chunks with `burnin = n_iter / 2`, so for any `n_iter >= 200,000` — including the shipped 750,000 — the first chunk lies wholly inside burn-in and records no samples. Without the guard, `for (i in 1:res$nsamp)` with `nsamp = 0` counts *down* to `c(1, 0)` and indexes row 1 of a zero-row matrix; without the saved state, the next chunk has nothing to resume from.

Practical notes: the script does not set a random seed, so runs are
stochastic, and always pass an explicit hyperparameter CSV rather than relying
on internal defaults. The method is described in the accompanying paper (see
the root README). For an implementation of this stage with a UI, resumable
chunked runs, and progress tooling, see
[diegest-cluster](https://github.com/adisidev/diegest-cluster).
