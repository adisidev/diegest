#!/usr/bin/env python3
"""Compare a Python distance matrix against a saved MATLAB reference.

Exact equality is impossible (OpenCV's SIFT is not VLFeat's), so this reports
the two things that actually matter for the downstream clustering:

* **Agreement** -- Pearson and Spearman correlation between the two matrices over
  the pairs they have in common.
* **Die-discrimination power** -- mean within-die vs between-die distance and the
  AUC of distance as a same-die classifier, computed independently for each
  matrix. A faithful port should score comparably even where individual entries
  differ.

Both matrices are symmetrised the way ``R/clustering/diegest_cluster.R`` does
(zero the diagonal and lower triangle, add the transpose, map ``Inf`` to 1.01)
before anything is measured, so the comparison is on exactly the values the
clustering stage consumes. Rows are matched by ``ImageName`` from the two
``_labels.csv`` files, which lets a newer dataset revision be compared against an
older reference on the intersection.

Usage:
    python compare_with_matlab.py PY_MATRIX.csv PY_LABELS.csv REF_MATRIX.csv REF_LABELS.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import unicodedata
from pathlib import Path

import numpy as np

INF_REPLACEMENT = 1.01  # what diegest_cluster.R substitutes for Inf


def read_matrix(path: Path) -> np.ndarray:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append([float(field) for field in line.split(",")])
    return np.array(rows, dtype=np.float64)


def read_labels(path: Path) -> tuple[list[str], np.ndarray]:
    names: list[str] = []
    groups: list[int] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            names.append(unicodedata.normalize("NFC", row["ImageName"]))
            groups.append(int(float(row["Group"])))
    return names, np.array(groups, dtype=np.int64)


def symmetrise(matrix: np.ndarray) -> np.ndarray:
    """The R stage's preparation: keep the upper triangle and mirror it."""
    work = matrix.copy()
    np.fill_diagonal(work, 0.0)
    work[np.tril_indices_from(work, -1)] = 0.0
    work[np.isnan(work)] = 0.0
    return work + work.T


def auc_same_die(distances: np.ndarray, same_die: np.ndarray) -> float:
    """Mann-Whitney AUC of -distance as a same-die score, with tie correction.

    1.0 means every same-die pair is strictly closer than every different-die
    pair; 0.5 is chance.
    """
    pos = distances[same_die]
    neg = distances[~same_die]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="stable")
    ranks = np.empty(order.size, dtype=np.float64)
    values = np.concatenate([pos, neg])[order]
    # Average ranks within tied groups.
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and values[j + 1] == values[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_sum_pos = float(ranks[: pos.size].sum())
    u = rank_sum_pos - pos.size * (pos.size + 1) / 2.0
    # Small distance == same die, so the AUC of the *similarity* is 1 - U / (n m).
    return 1.0 - u / (pos.size * neg.size)


def pair_vectors(matrix: np.ndarray, groups: np.ndarray):
    iu = np.triu_indices_from(matrix, 1)
    same = groups[iu[0]] == groups[iu[1]]
    return matrix[iu], same


def describe(name: str, matrix: np.ndarray, groups: np.ndarray) -> dict:
    values, same = pair_vectors(matrix, groups)
    finite = np.isfinite(values)
    filled = np.where(finite, values, INF_REPLACEMENT)
    stats = {
        "name": name,
        "n_images": matrix.shape[0],
        "n_pairs": int(values.size),
        "n_inf": int((~finite).sum()),
        "n_same_die_pairs": int(same.sum()),
        "mean_within": float(filled[same].mean()),
        "mean_between": float(filled[~same].mean()),
        "auc": auc_same_die(filled, same),
        "auc_finite_only": auc_same_die(values[finite], same[finite]),
        "inf_rate_within": float((~finite)[same].mean()),
        "inf_rate_between": float((~finite)[~same].mean()),
    }
    stats["separation"] = stats["mean_between"] - stats["mean_within"]
    return stats


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(a, b).statistic)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("py_matrix", type=Path)
    parser.add_argument("py_labels", type=Path)
    parser.add_argument("ref_matrix", type=Path)
    parser.add_argument("ref_labels", type=Path)
    args = parser.parse_args(argv)

    py = symmetrise(read_matrix(args.py_matrix))
    ref = symmetrise(read_matrix(args.ref_matrix))
    py_names, py_groups = read_labels(args.py_labels)
    ref_names, ref_groups = read_labels(args.ref_labels)

    if py.shape[0] != len(py_names) or ref.shape[0] != len(ref_names):
        raise SystemExit("matrix size does not match its labels file")

    # --- full-matrix quality, each on its own images -----------------------
    print("=" * 78)
    print("Die-discrimination quality (each matrix on its own image set)")
    print("=" * 78)
    for stats in (
        describe("python", py, py_groups),
        describe("matlab", ref, ref_groups),
    ):
        print(
            f"{stats['name']:>7}: {stats['n_images']} images, {stats['n_pairs']} pairs "
            f"({stats['n_same_die_pairs']} same-die), {stats['n_inf']} Inf"
        )
        print(
            f"         mean within-die {stats['mean_within']:.4f}   "
            f"mean between-die {stats['mean_between']:.4f}   "
            f"separation {stats['separation']:.4f}"
        )
        print(
            f"         AUC {stats['auc']:.4f} (finite pairs only {stats['auc_finite_only']:.4f})   "
            f"Inf rate within {stats['inf_rate_within']:.3f} / between {stats['inf_rate_between']:.3f}"
        )

    # --- intersection ------------------------------------------------------
    ref_index = {name: i for i, name in enumerate(ref_names)}
    common = [(i, ref_index[name]) for i, name in enumerate(py_names) if name in ref_index]
    if len(common) < 3:
        raise SystemExit(f"only {len(common)} images in common; nothing to compare")
    py_idx = np.array([i for i, _ in common])
    ref_idx = np.array([j for _, j in common])

    py_sub = py[np.ix_(py_idx, py_idx)]
    ref_sub = ref[np.ix_(ref_idx, ref_idx)]
    groups_sub = py_groups[py_idx]

    iu = np.triu_indices_from(py_sub, 1)
    a = py_sub[iu]
    b = ref_sub[iu]
    both_finite = np.isfinite(a) & np.isfinite(b)
    a_filled = np.where(np.isfinite(a), a, INF_REPLACEMENT)
    b_filled = np.where(np.isfinite(b), b, INF_REPLACEMENT)
    same = groups_sub[iu[0]] == groups_sub[iu[1]]

    print()
    print("=" * 78)
    print(f"Agreement on the intersection ({len(common)} images, {a.size} pairs)")
    print("=" * 78)
    print(f"  pairs finite in both      : {int(both_finite.sum())}")
    print(f"  Inf in python only        : {int((~np.isfinite(a) & np.isfinite(b)).sum())}")
    print(f"  Inf in matlab only        : {int((np.isfinite(a) & ~np.isfinite(b)).sum())}")
    print(f"  Inf in both               : {int((~np.isfinite(a) & ~np.isfinite(b)).sum())}")
    print()
    print("  finite-in-both pairs:")
    print(f"    Pearson  r = {pearson(a[both_finite], b[both_finite]):.4f}")
    print(f"    Spearman r = {spearman(a[both_finite], b[both_finite]):.4f}")
    print()
    print(f"  all pairs (Inf -> {INF_REPLACEMENT}, as the R stage does):")
    print(f"    Pearson  r = {pearson(a_filled, b_filled):.4f}")
    print(f"    Spearman r = {spearman(a_filled, b_filled):.4f}")
    print()
    print("  same-die pairs only:")
    if same.sum() >= 3:
        print(f"    Pearson  r = {pearson(a_filled[same], b_filled[same]):.4f}")
        print(f"    Spearman r = {spearman(a_filled[same], b_filled[same]):.4f}")
    print("  different-die pairs only:")
    print(f"    Pearson  r = {pearson(a_filled[~same], b_filled[~same]):.4f}")
    print(f"    Spearman r = {spearman(a_filled[~same], b_filled[~same]):.4f}")

    print()
    print("  quality restricted to the intersection:")
    for label, matrix in (("python", py_sub), ("matlab", ref_sub)):
        stats = describe(label, matrix, groups_sub)
        print(
            f"    {label:>7}: within {stats['mean_within']:.4f}  "
            f"between {stats['mean_between']:.4f}  "
            f"separation {stats['separation']:.4f}  AUC {stats['auc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
