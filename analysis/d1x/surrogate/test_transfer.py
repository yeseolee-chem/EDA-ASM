#!/usr/bin/env python3
"""test_transfer.py - checks the parts of D1XT that need no GPU on made-up data whose answer is known (D1XT 1-3).

    python test_transfer.py WORKDIR        # reactot (pandas, pyarrow, scipy); prints ALL PASS at the end

T1 mixed_batches: the planned interior share is drawn exactly, D1 pairs without repeats, batches of <= 64.
T2 inner_set, choose_cell, choose_global: an inner fine-tune never holds the outer fold or the validation quarter;
   ties go to the lower (milder) cell.
T3 transfer_eval.py on made-up rows (2 dipoles x 4 cores, 4 folds): every network predicts the axis pair
   y^_rj = (label of r) - e_j + row error + network noise + small anchor error.
   case "better":  F row errors = 0.25 x K4 -> primary better, target (0.4 x MAE K4) reached for all four values.
   case "same":    F networks = K4 networks 0..4 exactly -> D = 0, unclear; target not reached.
   case "worse":   F row errors = 1.6 x K4 -> worse, target not reached.
   case "broken":  one pair missing from one F file -> KV-2 STOP (exit 3).
T4 inner_abs_errors = the A2 barrier error computed by hand.
T5 target_overall: reached only if all four are reached; one 'not reached' decides; else unclear.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import transfer_eval as TE  # noqa: E402
from transfer_x import FOLDS, choose_cell, choose_global, inner_set, mixed_batches  # noqa: E402

TERMS = ("d1", "d2", "elst", "pauli", "oi", "disp", "ghost", "cpcm", "cds")


def t1() -> bool:
    rng = np.random.default_rng(1)
    n_d, n_x, n_pick = 277182, 312, 8763
    ok = True
    for rho in (0.01, 0.05, 0.2):
        d_idx, x_idx = np.arange(n_d), np.arange(n_d, n_d + n_x)
        batches = list(mixed_batches(rng, d_idx, x_idx, n_pick, rho, 64))
        got = np.concatenate(batches)
        n_got_x = int((got >= n_d).sum())
        ok = ok and (len(got) == n_pick and n_got_x == round(rho * n_pick)
                     and len(np.unique(got[got < n_d])) == n_pick - n_got_x and got.max() < n_d + n_x
                     and all(len(b) <= 64 for b in batches))
        print(f"T1 rho {rho}: interior draws {n_got_x} (want {round(rho * n_pick)}), total {len(got)}")
    print(f"T1 -> {'PASS' if ok else 'FAIL'}")
    return ok


def t2() -> bool:
    ok = all(f not in inner_set(f, g) and g not in inner_set(f, g) and len(inner_set(f, g)) == 2
             for f in FOLDS for g in FOLDS if g != f)
    t = pd.DataFrame(dict(fold=["E1"] * 3 + ["E2"] * 3, c=[0, 1, 2, 0, 1, 2], mae=[2.0, 1.5, 1.5, 1.0, 1.2, 1.3]))
    pick = choose_cell(t).set_index("fold").c.to_dict()
    g = choose_global(pd.DataFrame(dict(c=[0, 3, 5, 7], mae=[1.9, 1.7, 1.7, 1.8])))
    ok = ok and pick == {"E1": 1, "E2": 0} and g == 3
    print(f"T2 inner sets exclude f and g; choice {pick} (want E1 1, E2 0); global {g} (want 3) -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def build(work: Path, case: str, rng: np.random.Generator) -> None:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    n = 96
    dip = np.where(np.arange(n) < 48, "azide", "nitrone")
    core = np.array([f"{d}/{'ABCD'[k % 4]}" for k, d in enumerate(dip)])
    fold = np.array(FOLDS)[np.arange(n) % 4]
    jobs = [f"TX{k:06d}" for k in range(n)]
    mids = 3000000 + np.arange(n)
    y = rng.normal([5.0, -20.0, 3.0], [3.0, 4.0, 1.5], size=(n, 3))
    pd.DataFrame(dict(job_id=jobs, meta_rxn_id=mids, core=core, strain=y[:, 0], inter=y[:, 1], solv=y[:, 2],
                      barrier=y.sum(1))).to_parquet(work / "labels.parquet", index=False)
    pd.DataFrame(dict(job_id=jobs, dipole=dip, fold=fold, eligible=True, evaluated=True)).to_csv(work / "folds.csv", index=False)
    xh, hy = 1000000 + np.arange(n), 2000000 + np.arange(n)
    pos = ["p-Me_m-Cl", "o-F_Br", "Br_I", "m-CN_p-OH"]
    pd.DataFrame(dict(job_id=jobs, ts_id=[f"AZ5-A_{pos[k % 4]}_r1_s1" for k in range(n)], rxn_XH=xh, rxn_HY=hy,
                      rxn_HH=1999999)).to_csv(work / "anchors.csv", index=False)
    ids = np.concatenate([xh, hy, [1999999]])
    ax = pd.DataFrame(rng.normal(0, 3, size=(len(ids), 9)), columns=TERMS)
    ax.insert(0, "rxn_id", ids)
    ax["barrier"] = ax[list(TERMS)].sum(axis=1)
    ax.to_csv(work / "axis.csv", index=False)
    e_ax = {int(r.rxn_id): np.array([r.d1 + r.d2, r.elst + r.pauli + r.oi + r.disp + r.ghost, r.cpcm + r.cds])
            for r in ax.itertuples()}
    pairs = pd.DataFrame(dict(i_rxn=np.repeat(mids, 2), j_rxn=np.column_stack([xh, hy]).ravel()))
    pairs.insert(0, "pair_id", np.arange(1, len(pairs) + 1))
    base = rng.normal(0, 1.0, size=(n, 3))
    f_scale = {"better": 0.25, "worse": 1.6, "same": 1.0, "broken": 0.5}[case]
    err = {"lam0": 1.3 * base, "K4": base, "F": f_scale * base}
    anchor_err = {int(j): rng.normal(0, 0.1, size=3) for j in ids}
    k4_noise = rng.normal(0, 0.05, size=(10, n, 3))
    est = {"lam0": np.zeros((5, n)), "K4": np.zeros((10, n))}

    def values(row_err, noise):
        return np.array([y[k] - e_ax[int(j)] + row_err[k] + noise[k] + anchor_err[int(j)]
                         for k, j in zip(np.repeat(np.arange(n), 2), pairs.j_rxn)])
    for arm, nets in (("lam0", 5), ("K4", 10), ("F", 5)):
        for m in range(nets):
            noise = k4_noise[m] if (arm == "K4" or (arm == "F" and case == "same")) else rng.normal(0, 0.05, size=(n, 3))
            vals = values(err["K4"] if (arm == "F" and case == "same") else err[arm], noise)
            p = pairs.copy()
            p["strain"], p["inter"], p["solv"] = vals[:, 0], vals[:, 1], vals[:, 2]
            p["barrier"] = vals.sum(1)
            if arm == "lam0":
                d = work / "pred_sk" / "lam0"
                d.mkdir(parents=True, exist_ok=True)
                p.to_csv(d / f"seed{m}.csv", index=False)
            for f in FOLDS:
                if arm == "lam0":
                    continue
                d = work / "pred_sk" / f"K4_{f}" if arm == "K4" else work / "pred" / "F" / f"F_{f}"
                d.mkdir(parents=True, exist_ok=True)
                q = p.drop(index=6) if (case == "broken" and arm == "F" and f == "T2" and m == 3) else p   # row 3 (T2), XH
                q.to_csv(d / f"seed{m}.csv", index=False)
            if arm in est:
                a2 = [np.mean([e_ax[int(xh[k])] + vals[2 * k], e_ax[int(hy[k])] + vals[2 * k + 1]], axis=0).sum()
                      for k in range(n)]
                est[arm][m] = a2
    pd.DataFrame(dict(job_id=jobs, K4_est_barrier=est["K4"].mean(0), lam0_est_barrier=est["lam0"].mean(0))) \
        .to_csv(work / "d1xk_per_reaction.csv", index=False)


def run(work: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "transfer_eval.py"), "--labels", str(work / "labels.parquet"),
                           "--anchors", str(work / "anchors.csv"), "--axis", str(work / "axis.csv"),
                           "--folds", str(work / "folds.csv"), "--pred-sk", str(work / "pred_sk"),
                           "--pred", str(work / "pred"), "--d1xk", str(work / "d1xk_per_reaction.csv"),
                           "--out", str(work / "out"), "--B", "4000"], capture_output=True, text=True)


def t3(root: Path) -> list:
    rng = np.random.default_rng(20261221)
    ok = []
    for case, want, want_t in (("better", "better", "reached"), ("same", "unclear", "not reached"),
                               ("worse", "worse", "not reached")):
        w = root / case
        build(w, case, rng)
        r = run(w)
        print(r.stdout, r.stderr[-2000:], sep="")
        if r.returncode != 0:
            print(f"T3 case {case}: exit {r.returncode} -> FAIL")
            ok.append(False)
            continue
        s = json.loads((w / "out" / "summary.json").read_text())
        got, got_t = s["primary"]["verdict"], s["target_overall"]["verdict"]
        t = pd.read_csv(w / "out" / "per_reaction.csv")
        same = all(abs(float(t[f"{a}_ae_barrier"].mean()) - s["MAE"][a]["barrier"]) < 1e-12
                   for a in ("lam0", "K4", "K4_5", "F"))
        T_ok = all(abs(s["target"][t]["T"] - 0.4 * s["MAE"]["K4"][t]) < 1e-12
                   for t in ("barrier", "strain", "inter", "solv"))
        inside = s["primary"]["lo95"] <= s["primary"]["D"] <= s["primary"]["hi95"]
        zero = case != "same" or (abs(s["primary"]["D"]) < 1e-12 and s["primary"]["p"] == 1.0)
        kv1 = s["checks"]["KV1_max_diff"]
        good = (got == want and got_t == want_t and same and T_ok and inside and zero
                and max(kv1.values()) <= 1e-9)
        print(f"T3 case {case}: verdict {got} (want {want}), target {got_t} (want {want_t}), MAE = direct {same}, "
              f"T = 0.4 x K4 {T_ok}, point inside 95% {inside}, D = 0 when same {zero}, KV-1 {kv1} -> "
              f"{'PASS' if good else 'FAIL'}")
        ok.append(good)
    w = root / "broken"
    build(w, "broken", rng)
    r = run(w)
    good = r.returncode == 3 and "KV-2 F_T2 seed3" in r.stdout
    print(f"T3 case broken: exit {r.returncode} (want 3), KV-2 F_T2 seed3 reported {'KV-2 F_T2 seed3' in r.stdout} -> "
          f"{'PASS' if good else 'FAIL'}")
    ok.append(good)
    return ok


def t4(root: Path) -> bool:
    w = root / "better"
    ctx = TE.load_ctx(w / "labels.parquet", w / "anchors.csv", w / "axis.csv")
    jobs = [f"TX{k:06d}" for k in range(0, 96, 4)]
    files = [w / "pred_sk" / "K4_E1" / f"seed{m}.csv" for m in (0, 1)]
    got = TE.inner_abs_errors(jobs, files, ctx)
    preds = [pd.read_csv(p).set_index(["i_rxn", "j_rxn"]) for p in files]
    want = []
    for job in jobs:
        mid = int(ctx["lab"].at[job, "meta_rxn_id"])
        e = []
        for v in ("XH", "HY"):
            j = int(ctx["anc"].at[job, f"rxn_{v}"])
            yh = np.mean([q.loc[(mid, j), ["strain", "inter", "solv"]].to_numpy(float) for q in preds], axis=0)
            e.append(ctx["axis"].loc[j, ["strain", "inter", "solv"]].to_numpy(float) + yh)
        want.append(abs(np.mean(e, axis=0).sum() - float(ctx["lab"].at[job, "barrier"])))
    pcs = {TE.position_class(s) for s in ("AZ5-A_p-Me_m-Cl_r1", "AZ5-A_o-F_Br_r1", "AZ5-A_Br_I_r1", "AZ5-A_m-CN_Br_r1")}
    ok = np.allclose(got, want, atol=1e-12, rtol=0) and pcs == {"both m/p", "neither m/p", "one m/p"}
    print(f"T4 inner_abs_errors = by hand ({len(got)} rows, max diff {np.abs(got - np.array(want)).max():.2g}); "
          f"position classes {sorted(pcs)} -> {'PASS' if ok else 'FAIL'}")
    return ok


def t5() -> bool:
    cases = [(["reached"] * 4, "reached"),
             (["reached", "reached", "reached", "unclear"], "unclear"),
             (["reached", "reached", "reached", "not reached"], "not reached"),
             (["unclear", "not reached", "reached", "reached"], "not reached"),
             (["unclear"] * 4, "unclear")]
    got = [TE.target_overall(v) for v, _ in cases]
    ok = got == [w for _, w in cases]
    print(f"T5 target_overall {got} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "_test_transfer"
    ok = [t1(), t2()]
    ok += t3(root)
    ok.append(t4(root))
    ok.append(t5())
    print("ALL PASS" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
