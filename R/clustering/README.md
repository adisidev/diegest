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

Practical notes: the script does not set a random seed, so runs are
stochastic, and always pass an explicit hyperparameter CSV rather than relying
on internal defaults. The method is described in the accompanying paper (see
the root README). For an implementation of this stage with a UI, resumable
chunked runs, and progress tooling, see
[diegest-cluster](https://github.com/adisidev/diegest-cluster).
