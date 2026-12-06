#!/usr/bin/env python3
"""Scores of the cross-validation: MAE, Pearson r and a core-bootstrap 95 % interval of the MAE per target.

    python pairgnn/scripts/evaluate.py --cv DIR [--out metrics.csv]

Pair sets
    all        every within-family test pair of the folds found in DIR (the bar chart of the slides)
    reference  the subset that was a pair of the earlier reference-pair data set (b = H / Ph / anchor; the scatter plots)
    P_main     the H-reference pairs of the main evaluation set (data/reference_pairs.csv, in_P_main)
The reference and P_main sets are turned to the direction of reference_pairs.csv (a = substituted, b = reference) before
scoring, as in analysis/abl3; this changes r but not the MAE. The all set stays in the i < j direction.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pairgnn import constants as K  # noqa: E402

N_RESAMPLES, BOOTSTRAP_SEED = 2000, 20261019


def bootstrap_mae(errors, cores, n_resamples: int = N_RESAMPLES, seed: int = BOOTSTRAP_SEED):
    """MAE with its 2.5 / 97.5 percentiles over ``n_resamples`` resamples of the cores (with replacement)."""
    absolute = np.abs(np.asarray(errors, dtype=float))
    unique, index = np.unique(np.asarray(cores), return_inverse=True)
    sums, counts = np.bincount(index, absolute), np.bincount(index)
    rng = np.random.default_rng(seed)
    weights = np.stack([np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
                        for _ in range(n_resamples)])
    resampled = (weights @ sums) / (weights @ counts)
    low, high = np.percentile(resampled, [2.5, 97.5])
    return float(absolute.mean()), float(low), float(high)


def pair_sets(cv: Path, reference_pairs: Path) -> dict:
    frames = [pd.read_parquet(cv / f"fold{k}.parquet") for k in range(K.N_FOLDS) if (cv / f"fold{k}.parquet").is_file()]
    if not frames:
        raise SystemExit(f"no fold<k>.parquet in {cv}")
    every = pd.concat(frames, ignore_index=True)
    reference = pd.read_csv(reference_pairs)
    reference = pd.DataFrame(dict(i_rxn=np.minimum(reference.a_rxn, reference.b_rxn),
                                  j_rxn=np.maximum(reference.a_rxn, reference.b_rxn),
                                  sign=np.where(reference.a_rxn < reference.b_rxn, 1.0, -1.0),
                                  in_P_main=reference.in_P_main.astype(bool)))
    reference = reference.groupby(["i_rxn", "j_rxn"], as_index=False).agg(sign=("sign", "first"),
                                                                           in_P_main=("in_P_main", "max"))
    merged = every.merge(reference, on=["i_rxn", "j_rxn"], how="left")
    turned = merged[merged.sign.notna().to_numpy()].copy()
    for target in K.TARGETS:
        turned[f"y_{target}"] *= turned.sign
        turned[f"yhat_{target}"] *= turned.sign
    return {"all": merged, "reference": turned, "P_main": turned[turned.in_P_main.astype(bool).to_numpy()]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cv", type=Path, default=K.SCRATCH / "cv")
    parser.add_argument("--out", type=Path, default=None, help="default: <cv>/metrics.csv")
    parser.add_argument("--reference-pairs", type=Path, default=K.DATA / "reference_pairs.csv")
    args = parser.parse_args()
    sets = pair_sets(args.cv, args.reference_pairs)
    rows = []
    for name, frame in sets.items():
        if len(frame) == 0:
            print(f"set {name}: no pairs")
            continue
        for target in K.TARGETS:
            y, yhat = frame[f"y_{target}"].to_numpy(float), frame[f"yhat_{target}"].to_numpy(float)
            mae, low, high = bootstrap_mae(yhat - y, frame.core.to_numpy())
            rows.append(dict(set=name, target=target, n=int(len(frame)), n_cores=int(frame.core.nunique()),
                             folds=",".join(str(f) for f in sorted(frame.fold.unique())), mae=mae, mae_lo=low,
                             mae_hi=high, r=float(np.corrcoef(y, yhat)[0, 1]) if len(y) > 2 else np.nan,
                             mae_zero=float(np.abs(y).mean())))
    table = pd.DataFrame(rows)
    out = args.out or args.cv / "metrics.csv"
    table.to_csv(out, index=False)
    for k in range(K.N_FOLDS):
        path = args.cv / f"fold{k}.json"
        if path.is_file():
            record = json.loads(path.read_text())
            cell = record["chosen"]["cell"]
            print(f"fold {k}: {cell['n_layers']}x{cell['width']}, {record['chosen']['best_epoch']} epochs, "
                  f"{record['n_pairs']['train']} training pairs, {record['n_pairs']['test']} test pairs")
    print("\n| set | target | n | MAE [95 % CI] | r | MAE of 0 |\n|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['set']} | {row['target']} | {row['n']:,} | {row['mae']:.3f} [{row['mae_lo']:.3f}, {row['mae_hi']:.3f}] "
              f"| {row['r']:.3f} | {row['mae_zero']:.3f} |")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
