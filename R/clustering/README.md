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
runs chaperones microclustering, and summarizes the posterior with SALSO.
Outputs include diagnostic plots, MCMC checkpoints, intermediate predictions,
and a final `_prediction.csv` with the estimated die partition; when the labels
file carries a ground-truth grouping, normalized mutual information is
reported. Interrupted runs resume with `--restart`.

## The point estimate

The partition is summarized with `salso(draws, loss = "VI")` over the retained draws. The alternative — binder loss on the mean co-clustering matrix — inflates the cluster count when the posterior has not tightened: across our test datasets it reported up to 48% more clusters than VI on the same draws, and the gap widens the more diffuse the posterior. VI lands closer to the number of dies present, with equal-or-better ARI and NMI unchanged to the third decimal, and on runs that have reached their plateau the two agree exactly.

Set `DIEGEST_SALSO_LOSS=binder` to restore the previous estimator verbatim; `VI` is the default and the only other accepted value. Each run prints the estimator it used and the resulting cluster count next to the NMI line, so a log says for itself how its numbers were produced.

VI reads the whole draws matrix and its cost grows with draws and coins together, so the driver thins the draws evenly to at most 10,000 rows before calling SALSO — uncapped, a 2,464-coin run reached 32 GB resident. The cap is a fixed internal constant rather than a user knob, and the thinning is deterministic so the estimate does not depend on the state of the random stream.

## How many iterations

The sampler proposes one pair of coins per iteration, so mixing depends on the iteration count *relative to* the pair count `n(n-1)/2`, not on the count alone. Budget a few multiples of `n(n-1)/2` rather than reusing a fixed number: the 750,000 in `config/clustering_hyperparameters.csv` is roughly 30× more than the small reverse types need and short of what the ~1,600-image obverses need. Measured plateaus ran from about 1× to 20× coverage, mostly low single digits — 20,000 iterations for 112 images, 25,000 for 125, 500,000 for 243 and for 532, 250,000 for 586, 1,000,000 for ~1,600. The root README carries the full table.

Past the plateau, longer chains buy stability rather than accuracy: the between-seed spread in NMI keeps shrinking while its mean stops improving. And judge a run by its cluster count and per-die sensitivity as well as its NMI — NMI penalises splitting a die far more gently than merging two, so an over-segmented partition can still score well. The driver prints the cluster count next to the NMI for that reason.

The MCMC runs in chunks of 100,000 iterations and the script exits after each chunk, so a full run means invoking the command repeatedly until it prints `MCMC completed`. A resuming chunk skips the prior fitting and takes the priors from the checkpoint, which is what earlier runs effectively did anyway — the checkpoint's `model.params` overwrote any refit — but without paying for it, 20+ minutes per chunk at obverse scale. Pass `--resume-full` to force the setup to run again, for a run that died before the MCMC started.

`MCMC_functions.r` computes the chaperones allocation logprobs with grouped per-cluster sums (`collapse::fsum`) rather than one loop per candidate cluster. This is an algebraic reassociation of exactly the same arithmetic and draws from exactly the same random stream: same-seed chains are bit-identical to the loop version through 750,000 iterations, including the terminal RNG state, the co-clustering matrix, and the SALSO point estimate. It is worth about 2.2x at 125 images and about 18-27x at 1,600, since the old inner loop was `O(K*n)` per candidate where the grouped pass is `O(n)` once.

It also guards the co-clustering matrix on `nsamp > 0` and saves the end-of-chunk chain state (`final_clusts`/`final_r`/`final_p`). Both are needed because the driver runs in fixed 100,000-iteration chunks with `burnin = n_iter / 2`, so for any `n_iter >= 200,000` — including the shipped 750,000 — the first chunk lies wholly inside burn-in and records no samples. Without the guard, `for (i in 1:res$nsamp)` with `nsamp = 0` counts *down* to `c(1, 0)` and indexes row 1 of a zero-row matrix; without the saved state, the next chunk has nothing to resume from.

Practical notes: the script does not set a random seed, so runs are
stochastic, and always pass an explicit hyperparameter CSV rather than relying
on internal defaults. The method is described in the accompanying paper (see
the root README). For an implementation of this stage with a UI, resumable
chunked runs, and progress tooling, see
[diegest-cluster](https://github.com/adisidev/diegest-cluster).
