#!/usr/bin/env python3
"""evaluate_d1x.py - fixed-anchor surrogate evaluation on the D1X interior labels.

  python evaluate_d1x.py pairs    --labels labels_d1x_3ch.parquet --anchors anchors_d1x.csv --out pairs_d1x.csv
  python evaluate_d1x.py evaluate --labels labels_d1x_3ch.parquet --anchors anchors_d1x.csv \
                                  --axis reactions.csv --runs runs.csv --out DIR

pairs: one row per (interior reaction i, axis anchor j), j in {XH, HY} from anchor_map.py, for predict.py
       (pair_id, i_rxn = meta_rxn_id of i, j_rxn = rxn_id of j, anchor). The same file serves every model.

evaluate: runs.csv lists the predict.py outputs, one per trained ensemble, with the columns
    analysis  primary | swap | both   (which test half the ensemble may be scored on; lam 0 is trained on the axis
                                        only, so it is "both")
    lam       0, 50, 100, ..., or max (number of interior labels added to training)
    rep       repeat (ordering) number; at lam = max every repeat has the same training data, so their spread is
              pure seed noise
    pred      path of the predict.py csv (pair_id, i_rxn, j_rxn, strain, inter, solv, barrier, ...)
  Test rows: primary = split "eval" (pre-registered, PREREG_D1X 2); swap = split "train" scored by ensembles trained
  on the eval half (secondary cross-fitted analysis); crossfit = both, each row scored once by ensembles that never
  saw it. The primary analysis never reads a swap ensemble.

Surrogate value (doc S8, fixed anchors): e^_i = mean_j (e_j + y^_ij), j over the axis anchors of i; barrier = sum of
the three channels. Additive (doc S9): e^add_i = e_XH + e_HY - e_HH. AE = |prediction - DFT label|, per reaction,
averaged over repeats. Every comparison is paired by reaction; intervals and p values come from a core-cluster
bootstrap (resample cores with replacement, statistic = mean over the rows of the drawn cores; p = 2 min(P*(d <= 0),
P*(d >= 0)) by inverting the percentile interval). Channels are Holm-adjusted (three tests). Trend over lam: Page's L
test with reactions as blocks (scipy.stats.page_trend_test). Improvement (doc S11): bootstrap upper bound < 0 and
|dMAE| >= 2 sigma_seed, sigma_seed = the larger of --sigma-seed and the
repeat-based estimate. Split-conformal half-width: AE_(ceil((n + 1)(1 - alpha))).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import page_trend_test

CHANNELS = ("strain", "inter", "solv")
TARGETS = CHANNELS + ("barrier",)
CHANNEL_TERMS = {"strain": ("d1", "d2"), "inter": ("elst", "pauli", "oi", "disp", "ghost"), "solv": ("cpcm", "cds")}
AXIS_ANCHORS = ("XH", "HY")


# ------------------------------------------------------------------ inputs
def read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, comment="#")


def read_anchors(path: Path) -> pd.DataFrame:
    a = pd.read_csv(path, comment="#")
    for v in ("XH", "HY", "HH"):
        a[f"rxn_{v}"] = a[f"rxn_{v}"].astype("Int64")
    return a.set_index("job_id")


def axis_channels(path: Path) -> pd.DataFrame:
    """rxn_id -> strain, inter, solv, barrier of the D1 axis reactions (pairgnn-share reactions.csv)."""
    t = pd.read_csv(path).set_index("rxn_id")
    for c, terms in CHANNEL_TERMS.items():
        t[c] = t[list(terms)].sum(axis=1)
    return t[list(TARGETS)]


def lam_key(v) -> float:
    return math.inf if str(v) == "max" else float(v)


# ------------------------------------------------------------------ statistics
def cluster_boot(d: np.ndarray, cores: np.ndarray, B: int, rng: np.random.Generator) -> np.ndarray:
    """Means of d over B core-cluster bootstrap draws."""
    codes, inv = np.unique(cores, return_inverse=True)
    s, n = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
    idx = rng.integers(0, len(codes), size=(B, len(codes)))
    return s[idx].sum(axis=1) / n[idx].sum(axis=1)


def paired(d: np.ndarray, cores: np.ndarray, B: int, seed: int, alpha: float) -> dict:
    boot = cluster_boot(d, cores, B, np.random.default_rng(seed))
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return dict(n=int(len(d)), n_cores=int(len(np.unique(cores))), dMAE=float(d.mean()), ci_lo=float(lo),
                ci_hi=float(hi), p=float(max(p, 1.0 / B)))


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for k, key in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - k) * ps[key]))
        out[key] = run
    return out


def conformal(ae: np.ndarray, alpha: float) -> float:
    k = math.ceil((len(ae) + 1) * (1 - alpha))
    return float(np.sort(ae)[k - 1]) if k <= len(ae) else math.inf


# ------------------------------------------------------------------ pairs
def cmd_pairs(a) -> int:
    lab, anc = read_table(a.labels), read_anchors(a.anchors)
    rows = []
    for job, mid in zip(lab.job_id, lab.meta_rxn_id):
        if job not in anc.index:
            raise SystemExit(f"{job} is not in the anchor map")
        for v in AXIS_ANCHORS:
            j = anc.at[job, f"rxn_{v}"]
            if pd.notna(j):
                rows.append(dict(i_rxn=int(mid), j_rxn=int(j), anchor=v, job_id=job))
    p = pd.DataFrame(rows)
    p.insert(0, "pair_id", np.arange(1, len(p) + 1))
    p.to_csv(a.out, index=False)
    print(f"{len(p)} pairs for {p.job_id.nunique()} of {len(lab)} labelled interior reactions -> {a.out}")
    return 0


# ------------------------------------------------------------------ evaluate
def surrogate_errors(lab: pd.DataFrame, anc: pd.DataFrame, axis: pd.DataFrame, pred: pd.DataFrame,
                     min_anchors: int) -> pd.DataFrame:
    """Per test reaction: AE of the fixed-anchor surrogate for each target (NaN if fewer anchors than min_anchors)."""
    yhat = {}
    for i, j, *vals in pred[["i_rxn", "j_rxn", *CHANNELS]].itertuples(index=False):
        yhat[(int(i), int(j))] = np.array(vals, float)
        yhat.setdefault((int(j), int(i)), -np.array(vals, float))
    out = []
    for r in lab.itertuples():
        est = []
        for v in AXIS_ANCHORS:
            j = anc.at[r.job_id, f"rxn_{v}"]
            if pd.notna(j) and (int(r.meta_rxn_id), int(j)) in yhat:
                est.append(axis.loc[int(j), list(CHANNELS)].to_numpy(float) + yhat[(int(r.meta_rxn_id), int(j))])
        rec = dict(job_id=r.job_id, n_anchors=len(est))
        e = np.mean(est, axis=0) if len(est) >= min_anchors and est else None
        for k, c in enumerate(CHANNELS):
            rec[c] = abs(e[k] - getattr(r, c)) if e is not None else np.nan
        rec["barrier"] = abs(e.sum() - r.barrier) if e is not None else np.nan
        out.append(rec)
    return pd.DataFrame(out).set_index("job_id")


def additive_errors(lab: pd.DataFrame, anc: pd.DataFrame, axis: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in lab.itertuples():
        js = [anc.at[r.job_id, f"rxn_{v}"] for v in ("XH", "HY", "HH")]
        rec = dict(job_id=r.job_id)
        if all(pd.notna(j) for j in js):
            e = axis.loc[int(js[0])] + axis.loc[int(js[1])] - axis.loc[int(js[2])]
            for c in CHANNELS:
                rec[c] = abs(e[c] - getattr(r, c))
            rec["barrier"] = abs(sum(e[c] for c in CHANNELS) - r.barrier)
        out.append(rec)
    return pd.DataFrame(out).set_index("job_id").reindex(columns=list(TARGETS))


def analyse(name: str, ae: dict, add: pd.DataFrame, cores: pd.Series, a) -> dict:
    """ae: {lam: {rep: DataFrame[job_id x targets]}} for one set of test rows."""
    lams = sorted(ae, key=lam_key)
    if not lams or str(lams[0]) != "0":
        raise SystemExit(f"{name}: lam 0 is missing")
    mean_ae = {lam: sum(ae[lam].values()) / len(ae[lam]) for lam in lams}
    rows = mean_ae[lams[0]].dropna().index
    for lam in lams[1:]:
        rows = rows.intersection(mean_ae[lam].dropna().index)
    core = cores.loc[rows].to_numpy()
    res = dict(analysis=name, n_rows=int(len(rows)), n_cores=int(len(np.unique(core))), lams=[str(x) for x in lams],
               MAE={str(lam): {t: float(mean_ae[lam].loc[rows, t].mean()) for t in TARGETS} for lam in lams})
    # sigma_seed from the repeats at the largest lam (identical training data, so only seeds differ)
    top = lams[-1]
    reps = [ae[top][r].loc[rows, "barrier"].mean() for r in sorted(ae[top])]
    res["sigma_seed"] = dict(given=a.sigma_seed, from_repeats=float(np.std(reps, ddof=1) * math.sqrt(2)) if len(reps) >= 2 else None,
                             n_repeats=len(reps))
    est = res["sigma_seed"]["from_repeats"]
    sig = max(a.sigma_seed, est) if est is not None else a.sigma_seed   # the larger one: the size rule stays conservative
    # (1) lam 0 surrogate vs additive, rows where the additive model exists
    radd = rows.intersection(add.dropna().index)
    t1 = {t: paired((mean_ae[lams[0]].loc[radd, t] - add.loc[radd, t]).to_numpy(), cores.loc[radd].to_numpy(),
                    a.B, a.seed, a.alpha) for t in TARGETS}
    for t in TARGETS:
        t1[t]["MAE_surrogate"] = float(mean_ae[lams[0]].loc[radd, t].mean())
        t1[t]["MAE_additive"] = float(add.loc[radd, t].mean())
    adj = holm({c: t1[c]["p"] for c in CHANNELS})
    for c in CHANNELS:
        t1[c]["p_holm"] = adj[c]
    res["lam0_vs_additive"] = t1
    # (2) every lam > 0 vs lam 0; the decision uses the largest lam
    res["vs_lam0"] = {}
    for lam in lams[1:]:
        cmp_ = {t: paired((mean_ae[lam].loc[rows, t] - mean_ae[lams[0]].loc[rows, t]).to_numpy(), core, a.B, a.seed, a.alpha)
                for t in TARGETS}
        adj = holm({c: cmp_[c]["p"] for c in CHANNELS})
        for c in CHANNELS:
            cmp_[c]["p_holm"] = adj[c]
        res["vs_lam0"][str(lam)] = cmp_
    if len(lams) > 1:
        b = res["vs_lam0"][str(top)]["barrier"]
        res["decision"] = dict(lam=str(top), sigma_seed_used=sig, ci_upper_below_0=b["ci_hi"] < 0,
                               size_at_least_2_sigma_seed=abs(b["dMAE"]) >= 2 * sig,
                               improved=bool(b["ci_hi"] < 0 and abs(b["dMAE"]) >= 2 * sig))
    # (3) Page trend: columns in the order of increasing expected AE (largest lam first)
    if len(lams) >= 3:
        data = np.column_stack([mean_ae[lam].loc[rows, "barrier"].to_numpy() for lam in reversed(lams)])
        pt = page_trend_test(data)
        res["page_trend_barrier"] = dict(L=float(pt.statistic), p=float(pt.pvalue), method=pt.method,
                                         columns=[str(x) for x in reversed(lams)])
    # (4) split-conformal half-width of the barrier
    res["conformal_halfwidth_barrier"] = {str(lam): conformal(mean_ae[lam].loc[rows, "barrier"].to_numpy(), a.conf_alpha)
                                          for lam in (lams[0], top)}
    return res


def cmd_evaluate(a) -> int:
    lab, anc, axis = read_table(a.labels), read_anchors(a.anchors), axis_channels(a.axis)
    runs = pd.read_csv(a.runs)
    runs["lam"] = runs["lam"].astype(str)
    cores = lab.set_index("job_id")["core"]
    add = additive_errors(lab, anc, axis)
    halves = {"primary": lab[lab.split == "eval"], "swap": lab[lab.split == "train"]}
    per = {h: {} for h in halves}
    for r in runs.itertuples():
        pred = pd.read_csv(r.pred)
        for h, sub in halves.items():
            if r.analysis in (h, "both"):
                per[h].setdefault(r.lam, {})[int(r.rep)] = surrogate_errors(sub, anc, axis, pred, a.min_anchors)
    out = {"settings": dict(B=a.B, seed=a.seed, alpha=a.alpha, conformal_alpha=a.conf_alpha, min_anchors=a.min_anchors,
                            sigma_seed_given=a.sigma_seed),
           "n_labels": int(len(lab)), "n_eval": int(len(halves["primary"])), "n_train": int(len(halves["swap"]))}
    out["primary"] = analyse("primary", per["primary"], add, cores, a)
    if any(lam != "0" for lam in per["swap"]):
        out["swap"] = analyse("swap", per["swap"], add, cores, a)
        both = {}
        for lam in set(per["primary"]) & set(per["swap"]):          # the same lam labels in both directions
            reps = sorted(set(per["primary"][lam]) & set(per["swap"][lam]))
            both[lam] = {k: pd.concat([per["primary"][lam][k], per["swap"][lam][k]]) for k in reps}
        out["crossfit"] = analyse("crossfit", both, add, cores, a)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    rowtab = []
    for h in per:
        for lam, reps in per[h].items():
            m = sum(reps.values()) / len(reps)
            m = m.assign(half=h, lam=lam).reset_index()
            rowtab.append(m)
    pd.concat(rowtab).merge(add.add_prefix("additive_"), left_on="job_id", right_index=True, how="left") \
        .to_csv(a.out / "per_reaction_AE.csv", index=False)
    print(json.dumps({k: out[k] for k in ("n_labels", "n_eval", "n_train")}))
    for name in ("primary", "swap", "crossfit"):
        if name in out:
            r = out[name]
            line = f"{name}: rows {r['n_rows']}, cores {r['n_cores']}, barrier MAE " + \
                   ", ".join(f"lam {k} {v['barrier']:.3f}" for k, v in r["MAE"].items())
            print(line)
            t = r["lam0_vs_additive"]["barrier"]
            print(f"  lam0 - additive (n {t['n']}): {t['dMAE']:+.3f} [{t['ci_lo']:+.3f}, {t['ci_hi']:+.3f}] p {t['p']:.4f}")
            if "decision" in r:
                d = r["vs_lam0"][r["decision"]["lam"]]["barrier"]
                print(f"  lam {r['decision']['lam']} - lam 0: {d['dMAE']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] "
                      f"improved={r['decision']['improved']} (sigma_seed {r['decision']['sigma_seed_used']:.3f})")
            if "page_trend_barrier" in r:
                print(f"  Page L {r['page_trend_barrier']['L']:.0f} p {r['page_trend_barrier']['p']:.4g}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--anchors", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--labels", type=Path, required=True, help="labels_d1x_3ch.parquet (job_id, meta_rxn_id, core, channels, split)")
    e.add_argument("--anchors", type=Path, required=True, help="anchors_d1x.csv from anchor_map.py")
    e.add_argument("--axis", type=Path, required=True, help="pairgnn-share pipeline/model/data/reactions.csv")
    e.add_argument("--runs", type=Path, required=True, help="csv: analysis, lam, rep, pred")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--B", type=int, default=10000)
    e.add_argument("--seed", type=int, default=20261216)
    e.add_argument("--alpha", type=float, default=0.05)
    e.add_argument("--conf-alpha", type=float, default=0.10)
    e.add_argument("--min-anchors", type=int, default=2, help="2 = both axis anchors (primary); 1 = sensitivity run")
    e.add_argument("--sigma-seed", type=float, default=0.022, help="used when fewer than 2 repeats exist at the largest lam")
    a = ap.parse_args()
    return cmd_pairs(a) if a.cmd == "pairs" else cmd_evaluate(a)


if __name__ == "__main__":
    sys.exit(main())
