# R clustering source

The clustering stage used for the paper, frozen as-is:

| File | SHA-256 |
| --- | --- |
| `diegest_cluster.R` | `e1d1821012005727d1d3b446d852212f8e6dec3d19107f6f6abf780412ac4641` |
| `MCMC_functions.r` | `798a7fb64c649499b03eeeae7f64bda9fb539b8e6efa2a739c1284cda7af899b` |
| `utility.r` | `3349a42635bada8cd0561ff42d02b9aa48ea230d57a2cb970c0c2beddd5e2e90` |

`diegest_cluster.R` is a command-line driver: pass a distance CSV, its
`_labels.csv` companion, and a hyperparameter CSV (see
`config/publication_hyperparameters.csv`), and run it from this directory
because it sources its companions by relative path. It fits within/between
distance distributions, initializes with k-medoids, runs chaperones
microclustering, and summarizes the posterior co-clustering matrix with SALSO.

Practical notes: the script does not set a random seed, so runs are stochastic;
always pass an explicit hyperparameter CSV rather than relying on internal
defaults; MCMC checkpoints and intermediate predictions are written alongside
the outputs and runs can be restarted with `--restart`.

For a maintained implementation of this stage with a UI, resumable runs, and
progress tooling, see
[diegest-cluster](https://github.com/adisidev/diegest-cluster).
