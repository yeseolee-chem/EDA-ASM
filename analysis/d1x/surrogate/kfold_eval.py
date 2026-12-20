#!/usr/bin/env python3
"""kfold_eval.py — D1XK Phase E (docs/specs/D1XK.md, DECISIONS D-35): K4 vs K2 on pairgnn-share rel2.

  python kfold_eval.py --labels results/labels_d1x_3ch_f.parquet --anchors results/anchors_d1x_p4.csv \
      --axis $PGS/pipeline/model/data/reactions.csv --folds results/kfold/folds.csv --ref results/kfold/K0_report.json \
      --pred $SK/pred --out results/kfold [--d1xs results/crossfit/summary.json]

Rows: the evaluated rows of folds.csv (two P-4 axis anchors; 190). Arms, each row scored by networks that never saw it:
  lam0 = rel2 final networks (seeds m = 0..4), K2 = K2_<half of the row> (m = 0..9), K4 = K4_<fold of the row> (m = 0..9).
  K2_5 / K4_5 = the same arms with m = 0..4 only (same seed numbers as lam0).
Estimate of one network m (evaluate_d1x.py, fixed anchors): e_rm = mean_j (e_j + y^_rj,m) over the two axis anchors j,
  barrier = sum of the three channels. Arm estimate = mean over its networks; AE = |estimate - DFT label|.
Checks (STOP on failure, exit 3): KV-1 the mean of the per-network prediction files equals ens.csv (<= 1e-9);
  KV-2 evaluate_d1x.surrogate_errors on ens.csv gives the same AE (<= 1e-9); KV-3 n2/n4 and the reference values of
  K0_report.json are reproduced from folds.csv.
Intervals: two-level bootstrap, B draws (seed --seed): cores resampled with replacement (rows of a core move
  together) and, in the same draw, the networks resampled with replacement, one draw of network indices shared by
  arms that use the same seed numbers (K2 and K4; lam0, K2_5 and K4_5). Statistic = difference of MAEs over the drawn
  rows. 90 % interval = 5th and 95th percentiles; 95 % = 2.5th and 97.5th.
Verdict (D-35 (3), barrier, D = MAE(K4) - MAE(K2), [L90, U90]; h_flat, h_lin, midpoint from K0_report.json):
  A "still falling"  <=>  D <= midpoint and U90 < 0
  B "flat"           <=>  D >  midpoint and L90 > h_lin
  C "unclear"        otherwise
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_d1x as EV  # noqa: E402

CH = EV.CHANNELS
TG = EV.TARGETS
TOL = 1e-9
ARMS = {"lam0": 5, "K2": 10, "K4": 10}


def ens_of(arm: str, half: str, fold: str) -> str:
    return "lam0" if arm == "lam0" else (f"K2_{half}" if arm == "K2" else f"K4_{fold}")


def read_pred(path: Path) -> dict:
    p = pd.read_csv(path)
    return {(int(i), int(j)): np.array(v, float) for i, j, *v in p[["i_rxn", "j_rxn", *CH]].itertuples(index=False)}


def estimates(rows: pd.DataFrame, anc: pd.DataFrame, axis: pd.DataFrame, pred: dict) -> np.ndarray:
    """[rows, 4]: strain, inter, solv, barrier estimate of one prediction file (both axis anchors required)."""
    out = np.empty((len(rows), 4))
    for k, r in enumerate(rows.itertuples()):
        est = []
        for v in EV.AXIS_ANCHORS:
            j = anc.at[r.job_id, f"rxn_{v}"]
            key = (int(r.meta_rxn_id), int(j)) if pd.notna(j) else None
            if key is None or key not in pred:
                raise SystemExit(f"STOP: no prediction for {r.job_id} anchor {v}")
            est.append(axis.loc[int(j), list(CH)].to_numpy(float) + pred[key])
        e = np.mean(est, axis=0)
        out[k, :3], out[k, 3] = e, e.sum()
    return out


def mae_draws(P: np.ndarray, y: np.ndarray, V: np.ndarray, Wr: np.ndarray) -> np.ndarray:
    """P [networks, rows] estimates, V [B, networks] network weights (sum 1), Wr [B, rows] row weights -> MAE [B]."""
    ae = np.abs(V @ P - y)
    return (Wr * ae).sum(1) / Wr.sum(1)


def interval(d: np.ndarray) -> dict:
    q = np.quantile(d, [0.025, 0.05, 0.95, 0.975])
    return dict(lo95=float(q[0]), lo90=float(q[1]), hi90=float(q[2]), hi95=float(q[3]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("labels", "anchors", "axis", "folds", "ref", "pred", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--d1xs", type=Path, default=None, help="D1XS results/crossfit/summary.json (reported beside)")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--conf-alpha", type=float, default=0.10)
    a = ap.parse_args()
    lab = EV.read_table(a.labels).set_index("job_id")
    anc, axis = EV.read_anchors(a.anchors), EV.axis_channels(a.axis)
    F = pd.read_csv(a.folds, dtype={"job_id": str})
    ev = F[F.evaluated].merge(lab[["meta_rxn_id", "core", *TG]], left_on="job_id", right_index=True, how="left")
    if ev.meta_rxn_id.isna().any():
        raise SystemExit("STOP: evaluated rows missing from the labels file")
    ev = ev.sort_values(["fold", "job_id"]).reset_index(drop=True)
    stop = []
    # KV-3: n2 / n4 and the reference values
    ref = json.loads(a.ref.read_text())
    T = pd.read_csv(a.folds.parent / "k_sets.csv", dtype={"job_id": str})
    nadd = T.groupby("ens").size().to_dict()
    ev["n2"] = ev.half.map(lambda h: nadd[f"K2_{h}"])
    ev["n4"] = ev.fold.map(lambda f: nadd[f"K4_{f}"])
    R = ref["reference"]
    h_flat = R["B_REF"] * float(np.log(ev.n4 / ev.n2).mean())
    h_lin = R["S_LAST"] * float((ev.n4 - ev.n2).mean())
    if max(abs(h_flat - R["h_flat"]), abs(h_lin - R["h_lin"]), abs((h_flat + h_lin) / 2 - R["midpoint"])) > 1e-12:
        stop.append("KV-3: reference values differ from K0_report.json")
    mid = R["midpoint"]
    # per-network estimates; KV-1, KV-2
    y = ev[list(TG)].to_numpy(float)                                  # [rows, 4]
    P = {arm: np.full((n, len(ev), 4), np.nan) for arm, n in ARMS.items()}
    kv = {}
    for arm, n in ARMS.items():
        for ens in sorted({ens_of(arm, h, f) for h, f in zip(ev.half, ev.fold)}):
            idx = np.array([k for k, (h, f) in enumerate(zip(ev.half, ev.fold)) if ens_of(arm, h, f) == ens])
            rows = ev.iloc[idx]
            files = [a.pred / ens / f"seed{m}.csv" for m in range(n)]
            per = [pd.read_csv(p) for p in files]
            ensf = pd.read_csv(a.pred / ens / "ens.csv")
            same_pairs = all(q[["pair_id", "i_rxn", "j_rxn"]].equals(ensf[["pair_id", "i_rxn", "j_rxn"]]) for q in per)
            d1 = float(np.abs(np.mean([q[list(TG)].to_numpy(float) for q in per], axis=0)
                              - ensf[list(TG)].to_numpy(float)).max())
            for m in range(n):
                P[arm][m, idx, :] = estimates(rows, anc, axis, read_pred(files[m]))
            ae_mine = np.abs(P[arm][:, idx, :].mean(0) - y[idx])
            sub = lab.loc[rows.job_id].reset_index()
            ae_ev = EV.surrogate_errors(sub, anc, axis, ensf, 2).loc[rows.job_id, list(TG)].to_numpy(float)
            d2 = float(np.abs(ae_mine - ae_ev).max())
            kv[ens] = dict(n_networks=n, rows=int(len(idx)), same_pairs=bool(same_pairs), kv1_max_diff=d1,
                           kv2_max_diff=d2)
            if not same_pairs or d1 > TOL:
                stop.append(f"KV-1 {ens}: pairs {same_pairs}, max diff {d1:.3g}")
            if d2 > TOL:
                stop.append(f"KV-2 {ens}: max AE diff {d2:.3g}")
    if np.isnan(P["K2"]).any() or np.isnan(P["K4"]).any() or np.isnan(P["lam0"]).any():
        stop.append("missing estimates")
    if stop:
        print("\n".join(stop))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "summary.json").write_text(json.dumps(dict(stop=stop, checks=kv), indent=1))
        return 3
    P["K2_5"], P["K4_5"] = P["K2"][:5], P["K4"][:5]
    # bootstrap draws: cores, then the 10-network index draw (K2, K4), then the 5-network draw (lam0, K2_5, K4_5)
    rng = np.random.default_rng(a.seed)
    codes, cidx = np.unique(ev.core.to_numpy(str), return_inverse=True)
    nc = len(codes)
    Wc = rng.multinomial(nc, np.full(nc, 1 / nc), size=a.B).astype(float)
    Wr = Wc[:, cidx]
    V = {10: rng.multinomial(10, np.full(10, 0.1), size=a.B) / 10, 5: rng.multinomial(5, np.full(5, 0.2), size=a.B) / 5}
    nets = {"lam0": 5, "K2": 10, "K4": 10, "K2_5": 5, "K4_5": 5}
    point = {arm: {t: float(np.abs(P[arm][:, :, k].mean(0) - y[:, k]).mean()) for k, t in enumerate(TG)} for arm in nets}
    draws = {arm: {t: mae_draws(P[arm][:, :, k], y[:, k], V[nets[arm]], Wr) for k, t in enumerate(TG)} for arm in nets}

    def compare(x: str, z: str) -> dict:
        return {t: dict(dMAE=point[x][t] - point[z][t], **interval(draws[x][t] - draws[z][t])) for t in TG}

    out = dict(spec="docs/specs/D1XK.md (D-35)", settings=dict(B=a.B, seed=a.seed, conformal_alpha=a.conf_alpha),
               n_rows=int(len(ev)), n_cores=int(nc), rows_by_fold=ev.fold.value_counts().sort_index().to_dict(),
               n2_mean=float(ev.n2.mean()), n4_mean=float(ev.n4.mean()), checks=kv, MAE=point)
    out["K4_vs_K2"] = compare("K4", "K2")
    out["K2_5_vs_lam0"] = compare("K2_5", "lam0")
    out["K4_5_vs_lam0"] = compare("K4_5", "lam0")
    b = out["K4_vs_K2"]["barrier"]
    A = b["dMAE"] <= mid and b["hi90"] < 0
    Bv = b["dMAE"] > mid and b["lo90"] > h_lin
    out["verdict"] = dict(D=b["dMAE"], L90=b["lo90"], U90=b["hi90"], h_flat=h_flat, h_lin=h_lin, midpoint=mid,
                          verdict="A" if A else ("B" if Bv else "C"),
                          meaning={"A": "still falling", "B": "flat", "C": "unclear"}["A" if A else ("B" if Bv else "C")])
    # per dipole (descriptive): cores resampled inside the dipole
    per_dip = {}
    for dp in sorted(ev.dipole.unique()):
        m = (ev.dipole == dp).to_numpy()
        cd, ci = np.unique(ev.core.to_numpy(str)[m], return_inverse=True)
        Wd = rng.multinomial(len(cd), np.full(len(cd), 1 / len(cd)), size=a.B).astype(float)[:, ci]
        d = (mae_draws(P["K4"][:, m, 3], y[m, 3], V[10], Wd) - mae_draws(P["K2"][:, m, 3], y[m, 3], V[10], Wd))
        pt = float(np.abs(P["K4"][:, m, 3].mean(0) - y[m, 3]).mean() - np.abs(P["K2"][:, m, 3].mean(0) - y[m, 3]).mean())
        per_dip[dp] = dict(n=int(m.sum()), n_cores=int(len(cd)), dMAE=pt, **interval(d))
    out["K4_vs_K2_barrier_by_dipole"] = per_dip
    # seed spread: MAE of each single network (pooled over the folds of the arm)
    out["single_network_MAE_barrier"] = {arm: dict(values=[float(np.abs(P[arm][m, :, 3] - y[:, 3]).mean())
                                                           for m in range(ARMS[arm])]) for arm in ARMS}
    for arm, v in out["single_network_MAE_barrier"].items():
        v["sd"] = float(np.std(v["values"], ddof=1))
    out["conformal_halfwidth_barrier"] = {arm: EV.conformal(np.abs(P[arm][:, :, 3].mean(0) - y[:, 3]), a.conf_alpha)
                                          for arm in ARMS}
    # rel2 log-linear slope from K2 -> K4 (descriptive; extrapolation beyond 229 labels is not a measurement)
    c = float(np.log(ev.n4 / ev.n2).mean())
    dd = draws["K4"]["barrier"] - draws["K2"]["barrier"]
    slope = dict(b_rel2=b["dMAE"] / c, lo90=float(np.quantile(dd / c, 0.05)), hi90=float(np.quantile(dd / c, 0.95)))
    slope["gain_229_to"] = {str(n): -slope["b_rel2"] * math.log(n / 229) for n in (500, 1000)}
    out["loglinear_rel2"] = slope
    if a.d1xs is not None and a.d1xs.is_file():
        s = json.loads(a.d1xs.read_text())["crossfit"]
        out["d1xs_crossfit_old_model"] = dict(MAE_barrier=s["MAE"], max_vs_lam0=s["vs_lam0"]["max"]["barrier"])
    # per-reaction table
    tab = ev[["job_id", "dipole", "core", "half", "fold", "n2", "n4"]].copy()
    tab["y_barrier"] = y[:, 3]
    for arm in ARMS:
        e = P[arm].mean(0)
        tab[f"{arm}_est_barrier"] = e[:, 3]
        for k, t in enumerate(TG):
            tab[f"{arm}_ae_{t}"] = np.abs(e[:, k] - y[:, k])
    a.out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(a.out / "per_reaction.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    v = out["verdict"]
    print(f"rows {out['n_rows']} cores {nc}; n2 {out['n2_mean']:.2f} n4 {out['n4_mean']:.2f}")
    print("barrier MAE " + ", ".join(f"{arm} {point[arm]['barrier']:.3f}" for arm in nets))
    print(f"K4 - K2 barrier {v['D']:+.4f} 90% [{v['L90']:+.4f}, {v['U90']:+.4f}]; h_flat {h_flat:+.4f} h_lin "
          f"{h_lin:+.4f} midpoint {mid:+.4f} -> verdict {v['verdict']} ({v['meaning']})")
    for k in ("K2_5_vs_lam0", "K4_5_vs_lam0"):
        t = out[k]["barrier"]
        print(f"{k} barrier {t['dMAE']:+.4f} 95% [{t['lo95']:+.4f}, {t['hi95']:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
