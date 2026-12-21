#!/usr/bin/env python3
"""transfer_eval.py — D1XT Phase E (docs/specs/D1XT.md): transfer learning (F) against joint training (K4_5) and rel2
(lam0) on the 190 evaluated interior rows, and the pre-registered target for step 5 of the research plan.

  python transfer_eval.py --labels results/labels_d1x_3ch_f.parquet --anchors results/anchors_d1x_p4.csv \
      --axis $PGS/pipeline/model/data/reactions.csv --folds results/kfold/folds.csv --pred-sk $SK/pred \
      --pred $ST/pred --d1xk results/kfold/per_reaction.csv --choice results/transfer/T_choice.json \
      --out results/transfer

Rows: the evaluated rows of folds.csv. A row of fold f is scored only by networks that never saw it: K4_f and F_f
  (trained without fold f), lam0 (rel2, never saw an interior row).
Networks: lam0 m = 0..4 ($SK/pred/lam0/seed<m>.csv), K4 m = 0..9 ($SK/pred/K4_<f>/seed<m>.csv; K4_5 = m 0..4),
  F m = 0..4 ($ST/pred/F/F_<f>/seed<m>.csv). Each file holds the axis pairs of every row.
Estimate of one network m for row r (A2, as D1XS / D1XK): e^_r = 1/2 sum over j in {XH, HY} of (e_j + y^_rj) for
  strain, inter and solv (e_j = DFT channel value of the D1 anchor j, y^_rj = predicted difference r - j); barrier =
  sum of the three. Ensemble estimate = mean over its networks; AE = |estimate - DFT label|; MAE over the rows.
Primary (barrier): D = MAE(F) - MAE(K4_5). Two-level bootstrap, B draws (seed --seed): cores with replacement (a
  core's rows move together) and, in the same draw, network indices with replacement, one index draw shared by the
  arms with the same seed numbers (5: lam0, K4_5, F; 10: K4). p = 2 min(P*(d <= 0), P*(d >= 0)) (at least 1/B).
  better if p < 0.05 and D < 0; worse if p < 0.05 and D > 0; else unclear.
Target (step 5): T_t = TARGET_FRAC x MAE(K4, 10 networks) for t = barrier, strain, inter, solv (now 0.720, 0.930,
  0.785, 0.442 kcal/mol). Per t: reached if the 95 % upper bound of MAE(F) <= T_t; not reached if the 95 % lower bound
  > T_t; else unclear. Overall (the verdict): reached only if all four are reached; not reached if any is not reached;
  else unclear (all must pass: intersection-union rule, no multiplicity correction; Berger 1982).
Checks (exit 3): KV-1 the lam0 and K4 ensemble barrier estimates equal D1XK per_reaction.csv (<= 1e-6; same files);
  KV-2 every pair needed is in its file.
Reported only: F - lam0; channels; dipoles (cores resampled inside the dipole); position class of the two
  substituents (both m/p, one, neither; from ts_id); single-network MAE and SD; 90 % split-conformal half-width.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_d1x as EV  # noqa: E402

CH = EV.CHANNELS
TG = EV.TARGETS
FOLDS = ("E1", "E2", "T1", "T2")
NETS = {"lam0": 5, "K4": 10, "F": 5}
GROUP = {"lam0": 5, "K4": 10, "K4_5": 5, "F": 5}                    # which network-index draw an arm uses
TARGET_FRAC = 0.4
TOL_KV1 = 1e-6


# ------------------------------------------------------------------ estimators
def read_pred(path: Path) -> dict:
    p = pd.read_csv(path)
    return {(int(i), int(j)): np.array(v, float) for i, j, *v in p[["i_rxn", "j_rxn", *CH]].itertuples(index=False)}


def estimate_rows(rows: pd.DataFrame, anc: pd.DataFrame, axis: pd.DataFrame, pred: dict) -> np.ndarray:
    """rows: job_id, meta_rxn_id -> [n, 4] A2 estimates (strain, inter, solv, barrier)."""
    out = np.empty((len(rows), 4))
    for k, r in enumerate(rows.itertuples()):
        est = []
        for v in EV.AXIS_ANCHORS:
            j = anc.at[r.job_id, f"rxn_{v}"]
            if pd.isna(j):
                raise KeyError(f"{r.job_id} has no {v} anchor")
            key = (int(r.meta_rxn_id), int(j))
            if key not in pred:
                raise KeyError(f"no prediction for {r.job_id} anchor {v} {int(j)}")
            est.append(axis.loc[int(j), list(CH)].to_numpy(float) + pred[key])
        a2 = np.mean(est, axis=0)
        out[k, :3], out[k, 3] = a2, a2.sum()
    return out


def load_ctx(labels: Path, anchors: Path, axis: Path) -> dict:
    return dict(lab=EV.read_table(labels).set_index("job_id"), anc=EV.read_anchors(anchors), axis=EV.axis_channels(axis))


def inner_abs_errors(val_jobs: list, files: list, ctx: dict) -> np.ndarray:
    """Barrier AE of the A2 estimate of the mean of the networks in ``files`` (pred csv) for rows ``val_jobs``
    (transfer_x.py select)."""
    miss = [str(p) for p in files if not Path(p).is_file()]
    if miss:
        raise SystemExit(f"STOP: missing predictions {miss[:3]}")
    preds = [read_pred(p) for p in files]
    keys = set(preds[0])
    for q in preds[1:]:
        keys &= set(q)
    mean = {k: np.mean([q[k] for q in preds], axis=0) for k in keys}
    lab, anc, axis = ctx["lab"], ctx["anc"], ctx["axis"]
    out = []
    for job in val_jobs:
        est = []
        for v in EV.AXIS_ANCHORS:
            j = anc.at[job, f"rxn_{v}"]
            key = (int(lab.at[job, "meta_rxn_id"]), int(j)) if not pd.isna(j) else None
            if key is None or key not in mean:
                raise SystemExit(f"STOP: no prediction for {job} anchor {v}")
            est.append(axis.loc[int(j), list(CH)].to_numpy(float) + mean[key])
        out.append(abs(float(np.mean(est, axis=0).sum()) - float(lab.at[job, "barrier"])))
    return np.array(out)


def position_class(ts_id: str) -> str:
    """'both m/p', 'one m/p' or 'neither m/p' from the two substituent tokens of a ts_id (CORE_sub1_sub2_...)."""
    parts = str(ts_id).split("_")
    pos = [p.split("-")[0] if "-" in p and p.split("-")[0] in ("o", "m", "p") else "direct" for p in parts[1:3]]
    k = sum(p in ("m", "p") for p in pos)
    return {2: "both m/p", 1: "one m/p", 0: "neither m/p"}[k]


# ------------------------------------------------------------------ statistics
def mae_draws(P: np.ndarray, y: np.ndarray, V: np.ndarray, Wr: np.ndarray) -> np.ndarray:
    ae = np.abs(V @ P - y)
    return (Wr * ae).sum(1) / Wr.sum(1)


def interval(d: np.ndarray) -> dict:
    q = np.quantile(d, [0.025, 0.05, 0.95, 0.975])
    return dict(lo95=float(q[0]), lo90=float(q[1]), hi90=float(q[2]), hi95=float(q[3]))


def p_two_sided(d: np.ndarray) -> float:
    return float(max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1.0 / len(d)))


def verdict(D: float, p: float, alpha: float = 0.05) -> str:
    if p < alpha:
        return "better" if D < 0 else "worse"
    return "unclear"


def target_verdict(lo95: float, hi95: float, target: float) -> str:
    if hi95 <= target:
        return "reached"
    if lo95 > target:
        return "not reached"
    return "unclear"


def target_overall(verdicts: list) -> str:
    """All four must be reached (intersection-union); one 'not reached' decides 'not reached'."""
    if all(v == "reached" for v in verdicts):
        return "reached"
    if any(v == "not reached" for v in verdicts):
        return "not reached"
    return "unclear"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("labels", "anchors", "axis", "folds", "pred-sk", "pred", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--d1xk", type=Path, default=None, help="D1XK results/kfold/per_reaction.csv (KV-1)")
    ap.add_argument("--choice", type=Path, default=None, help="results/transfer/T_choice.json (reported)")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--conf-alpha", type=float, default=0.10)
    a = ap.parse_args()
    ctx = load_ctx(a.labels, a.anchors, a.axis)
    lab, anc, axis = ctx["lab"], ctx["anc"], ctx["axis"]
    F = pd.read_csv(a.folds, dtype={"job_id": str})
    ev = F[F.evaluated].merge(lab[["meta_rxn_id", "core", *TG]], left_on="job_id", right_index=True, how="left")
    if ev.meta_rxn_id.isna().any():
        raise SystemExit("STOP: evaluated rows missing from the labels file")
    ev = ev.sort_values(["fold", "job_id"]).reset_index(drop=True)
    ev["pos_class"] = [position_class(anc.at[j, "ts_id"]) if "ts_id" in anc.columns else "unknown" for j in ev.job_id]
    y = ev[list(TG)].to_numpy(float)
    stop = []
    P = {arm: np.full((n, len(ev), 4), np.nan) for arm, n in NETS.items()}
    for arm, n in NETS.items():
        for f in FOLDS:
            idx = np.flatnonzero((ev.fold == f).to_numpy())
            for m in range(n):
                path = {"lam0": a.pred_sk / "lam0" / f"seed{m}.csv", "K4": a.pred_sk / f"K4_{f}" / f"seed{m}.csv",
                        "F": a.pred / "F" / f"F_{f}" / f"seed{m}.csv"}[arm]
                try:
                    P[arm][m, idx, :] = estimate_rows(ev.iloc[idx], anc, axis, read_pred(path))
                except (KeyError, FileNotFoundError) as err:
                    stop.append(f"KV-2 {arm}_{f} seed{m}: {err}")
    kv1 = None
    if not stop and a.d1xk is not None and a.d1xk.is_file():
        old = pd.read_csv(a.d1xk, dtype={"job_id": str}).set_index("job_id").loc[ev.job_id]
        kv1 = {arm: float(np.abs(P[arm][:, :, 3].mean(0) - old[f"{arm}_est_barrier"].to_numpy()).max())
               for arm in ("lam0", "K4")}
        if max(kv1.values()) > TOL_KV1:
            stop.append(f"KV-1: estimates differ from D1XK per_reaction.csv: {kv1}")
    if stop:
        print("\n".join(stop))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "summary.json").write_text(json.dumps(dict(stop=stop), indent=1))
        return 3
    P["K4_5"] = P["K4"][:5]
    rng = np.random.default_rng(a.seed)
    codes, cidx = np.unique(ev.core.to_numpy(str), return_inverse=True)
    nc = len(codes)
    Wr = rng.multinomial(nc, np.full(nc, 1 / nc), size=a.B).astype(float)[:, cidx]
    V = {10: rng.multinomial(10, np.full(10, 0.1), size=a.B) / 10, 5: rng.multinomial(5, np.full(5, 0.2), size=a.B) / 5}
    point = {arm: {t: float(np.abs(P[arm][:, :, k].mean(0) - y[:, k]).mean()) for k, t in enumerate(TG)} for arm in GROUP}
    draws = {arm: {t: mae_draws(P[arm][:, :, k], y[:, k], V[GROUP[arm]], Wr) for k, t in enumerate(TG)} for arm in GROUP}

    def compare(x, z):
        return {t: dict(D=point[x][t] - point[z][t], p=p_two_sided(draws[x][t] - draws[z][t]),
                        **interval(draws[x][t] - draws[z][t])) for t in TG}

    out = dict(spec="docs/specs/D1XT.md", settings=dict(B=a.B, seed=a.seed, conformal_alpha=a.conf_alpha,
                                                       target_frac=TARGET_FRAC),
               n_rows=int(len(ev)), n_cores=int(nc), checks=dict(KV1_max_diff=kv1), MAE=point,
               MAE_interval={arm: {t: interval(draws[arm][t]) for t in TG} for arm in GROUP})
    prim = compare("F", "K4_5")
    b = prim["barrier"]
    out["primary"] = dict(new="F", reference="K4_5", **b, verdict=verdict(b["D"], b["p"]),
                          channels={t: prim[t] for t in CH})
    out["F_vs_lam0"] = compare("F", "lam0")
    out["K4_5_vs_lam0"] = compare("K4_5", "lam0")
    targets = {t: TARGET_FRAC * point["K4"][t] for t in TG}
    out["target"] = {t: dict(T=targets[t], MAE_F=point["F"][t], lo95=out["MAE_interval"]["F"][t]["lo95"],
                             hi95=out["MAE_interval"]["F"][t]["hi95"],
                             verdict=target_verdict(out["MAE_interval"]["F"][t]["lo95"],
                                                    out["MAE_interval"]["F"][t]["hi95"], targets[t]),
                             ) for t in TG}
    out["target_overall"] = dict(rule="all of barrier, strain, inter, solv reached",
                                 verdict=target_overall([out["target"][t]["verdict"] for t in TG]))
    out["by_dipole"] = {}
    for dp in sorted(ev.dipole.unique()):
        msk = (ev.dipole == dp).to_numpy()
        cd, ci = np.unique(ev.core.to_numpy(str)[msk], return_inverse=True)
        Wd = rng.multinomial(len(cd), np.full(len(cd), 1 / len(cd)), size=a.B).astype(float)[:, ci]
        dx = mae_draws(P["F"][:, msk, 3], y[msk, 3], V[5], Wd)
        dz = mae_draws(P["K4_5"][:, msk, 3], y[msk, 3], V[5], Wd)
        mae = {arm: float(np.abs(P[arm][:, msk, 3].mean(0) - y[msk, 3]).mean()) for arm in GROUP}
        out["by_dipole"][dp] = dict(n=int(msk.sum()), n_cores=int(len(cd)), MAE=mae, D=mae["F"] - mae["K4_5"],
                                    **interval(dx - dz))
    out["by_position_class"] = {}
    for pc in sorted(ev.pos_class.unique()):
        msk = (ev.pos_class == pc).to_numpy()
        out["by_position_class"][pc] = dict(n=int(msk.sum()), MAE={arm: float(np.abs(P[arm][:, msk, 3].mean(0)
                                                                                      - y[msk, 3]).mean()) for arm in GROUP})
    out["single_network_MAE_barrier"] = {}
    for arm, n in NETS.items():
        v = [float(np.abs(P[arm][m, :, 3] - y[:, 3]).mean()) for m in range(n)]
        out["single_network_MAE_barrier"][arm] = dict(values=v, sd=float(np.std(v, ddof=1)))
    out["conformal_halfwidth_barrier"] = {arm: EV.conformal(np.abs(P[arm][:, :, 3].mean(0) - y[:, 3]), a.conf_alpha)
                                          for arm in GROUP}
    if a.choice is not None and a.choice.is_file():
        out["choice"] = json.loads(a.choice.read_text())
    tab = ev[["job_id", "dipole", "core", "fold", "pos_class"]].copy()
    for k, t in enumerate(TG):
        tab[f"y_{t}"] = y[:, k]
    for arm in GROUP:
        est = P[arm].mean(0)
        tab[f"{arm}_est_barrier"] = est[:, 3]
        for k, t in enumerate(TG):
            tab[f"{arm}_ae_{t}"] = np.abs(est[:, k] - y[:, k])
    a.out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(a.out / "per_reaction.csv", index=False)
    (a.out / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(f"rows {out['n_rows']} cores {nc}")
    print("barrier MAE " + ", ".join(f"{k} {v['barrier']:.3f}" for k, v in point.items()))
    print(f"P F - K4_5 barrier {b['D']:+.4f} 95% [{b['lo95']:+.4f}, {b['hi95']:+.4f}] p {b['p']:.4f} -> {out['primary']['verdict']}")
    fl = out["F_vs_lam0"]["barrier"]
    print(f"F - lam0 barrier {fl['D']:+.4f} 95% [{fl['lo95']:+.4f}, {fl['hi95']:+.4f}]")
    print("target (" + str(TARGET_FRAC) + " x K4): " + "; ".join(
        f"{t} T {out['target'][t]['T']:.3f} MAE(F) {out['target'][t]['MAE_F']:.3f} "
        f"[{out['target'][t]['lo95']:.3f}, {out['target'][t]['hi95']:.3f}] {out['target'][t]['verdict']}" for t in TG))
    print(f"target overall (all four) -> {out['target_overall']['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
