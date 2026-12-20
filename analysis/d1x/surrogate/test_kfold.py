#!/usr/bin/env python3
"""test_kfold.py - checks kfold_eval.py on made-up data whose answer is known (D1XK A-3).

    python test_kfold.py WORKDIR        # reactot (pandas, pyarrow, scipy); prints ALL PASS at the end

Made-up rows: 2 dipoles x 4 cores, 4 folds. Every network predicts y^_ij = (label of i) - e_j + err, so the
fixed-anchor estimate is label + err. Case "falling": K4 errors = 0.9 x K2 errors (verdict A). Case "flat": K4 errors
= K2 errors + small network noise (verdict B). Case "broken": ens.csv of one ensemble changed by 1e-6 (KV-1 STOP).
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
from kfold_x import B_REF, S_LAST  # noqa: E402

TERMS = ("d1", "d2", "elst", "pauli", "oi", "disp", "ghost", "cpcm", "cds")


def build(work: Path, case: str, rng: np.random.Generator) -> None:
    if work.exists():
        shutil.rmtree(work)
    (work / "kfold").mkdir(parents=True)
    n = 96
    dip = np.where(np.arange(n) < 48, "azide", "nitrone")
    core = np.array([f"{d}/{'ABCD'[k % 4]}" for k, d in enumerate(dip)])
    fold = np.array(["E1", "T1", "E2", "T2"])[np.arange(n) % 4]
    half = np.array([f[0] for f in fold])
    jobs = [f"TX{k:06d}" for k in range(n)]
    mids = 3000000 + np.arange(n)
    y = rng.normal([5.0, -20.0, 3.0], [3.0, 4.0, 1.5], size=(n, 3))
    lab = pd.DataFrame(dict(job_id=jobs, meta_rxn_id=mids, dipole=dip, core=core, strain=y[:, 0], inter=y[:, 1],
                            solv=y[:, 2], barrier=y.sum(1), split=np.where(half == "E", "eval", "train")))
    lab.to_parquet(work / "labels.parquet", index=False)
    xh, hy = 1000000 + 2 * np.arange(n), 1000001 + 2 * np.arange(n)
    pd.DataFrame(dict(job_id=jobs, rxn_XH=xh, rxn_HY=hy, rxn_HH=1999999)).to_csv(work / "anchors.csv", index=False)
    ax_ids = np.concatenate([xh, hy, [1999999]])
    ax = pd.DataFrame(rng.normal(0, 3, size=(len(ax_ids), 9)), columns=TERMS)
    ax.insert(0, "rxn_id", ax_ids)
    ax["barrier"] = ax[list(TERMS)].sum(axis=1)
    ax.to_csv(work / "axis.csv", index=False)
    e_ax = {int(r.rxn_id): np.array([r.d1 + r.d2, r.elst + r.pauli + r.oi + r.disp + r.ghost, r.cpcm + r.cds])
            for r in ax.itertuples()}
    F = pd.DataFrame(dict(job_id=jobs, dipole=dip, half=half, fold=fold, evaluated=True, eligible=True))
    F.to_csv(work / "kfold" / "folds.csv", index=False)
    sizes = {"K2_E": 60, "K2_T": 62, "K4_E1": 90, "K4_E2": 91, "K4_T1": 92, "K4_T2": 90, "K1_all": 120}
    pd.DataFrame([dict(ens=e, job_id=f"Z{e}{k}") for e, s in sizes.items() for k in range(s)]) \
        .to_csv(work / "kfold" / "k_sets.csv", index=False)
    n2 = np.array([sizes[f"K2_{h}"] for h in half])
    n4 = np.array([sizes[f"K4_{f}"] for f in fold])
    hf, hl = B_REF * float(np.log(n4 / n2).mean()), S_LAST * float((n4 - n2).mean())
    (work / "kfold" / "K0_report.json").write_text(json.dumps(dict(reference=dict(
        B_REF=B_REF, S_LAST=S_LAST, h_flat=hf, h_lin=hl, midpoint=(hf + hl) / 2))))
    base = rng.normal(0, 1.4, size=(n, 3))                         # row error of K2
    err = {"lam0": base * 1.3, "K2": base}
    err["K4"] = base * 0.9 if case == "falling" else base
    pairs = pd.DataFrame(dict(pair_id=np.arange(1, 2 * n + 1), i_rxn=np.repeat(mids, 2),
                              j_rxn=np.ravel(np.column_stack([xh, hy]))))
    for arm, nets in (("lam0", 5), ("K2", 10), ("K4", 10)):
        ens_names = {"lam0": ["lam0"], "K2": ["K2_E", "K2_T"], "K4": ["K4_E1", "K4_E2", "K4_T1", "K4_T2"]}[arm]
        for ens in ens_names:
            d = work / "pred" / ens
            d.mkdir(parents=True)
            per = []
            for m in range(nets):
                noise = rng.normal(0, 0.05, size=(n, 3))
                vals = np.empty((2 * n, 3))
                for k in range(n):
                    for q, j in enumerate((xh[k], hy[k])):
                        vals[2 * k + q] = y[k] - e_ax[int(j)] + err[arm][k] + noise[k]
                p = pairs.copy()
                p["strain"], p["inter"], p["solv"] = vals[:, 0], vals[:, 1], vals[:, 2]
                p["barrier"] = vals.sum(1)
                p.to_csv(d / f"seed{m}.csv", index=False)
                per.append(p)
            e = pairs.copy()
            for t in ("strain", "inter", "solv", "barrier"):
                e[t] = np.mean([q[t].to_numpy() for q in per], axis=0)
            if case == "broken" and ens == "K4_T2":
                e["inter"] += 1e-6
            e.to_csv(d / "ens.csv", index=False)


def run(work: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "kfold_eval.py"), "--labels", str(work / "labels.parquet"),
                           "--anchors", str(work / "anchors.csv"), "--axis", str(work / "axis.csv"),
                           "--folds", str(work / "kfold" / "folds.csv"), "--ref", str(work / "kfold" / "K0_report.json"),
                           "--pred", str(work / "pred"), "--out", str(work / "out"), "--B", "4000"],
                          capture_output=True, text=True)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "_test_kfold"
    rng = np.random.default_rng(20261220)
    ok = []
    for case, want in (("falling", "A"), ("flat", "B")):
        w = root / case
        build(w, case, rng)
        r = run(w)
        print(r.stdout, r.stderr[-2000:], sep="")
        s = json.loads((w / "out" / "summary.json").read_text())
        v = s.get("verdict", {})
        t = pd.read_csv(w / "out" / "per_reaction.csv")
        direct = {arm: float(t[f"{arm}_ae_barrier"].mean()) for arm in ("lam0", "K2", "K4")}
        same = all(abs(direct[arm] - s["MAE"][arm]["barrier"]) < 1e-12 for arm in direct)
        inside = v["L90"] <= v["D"] <= v["U90"]
        kv = all(c["kv1_max_diff"] <= 1e-9 and c["kv2_max_diff"] <= 1e-9 for c in s["checks"].values())
        good = r.returncode == 0 and v.get("verdict") == want and same and inside and kv
        print(f"case {case}: exit {r.returncode}, verdict {v.get('verdict')} (want {want}), MAE table = direct "
              f"{same}, point inside 90% {inside}, KV-1/KV-2 {kv} -> {'PASS' if good else 'FAIL'}")
        ok.append(good)
    w = root / "broken"
    build(w, "broken", rng)
    r = run(w)
    good = r.returncode == 3 and "KV-1 K4_T2" in r.stdout
    print(f"case broken: exit {r.returncode} (want 3), KV-1 K4_T2 reported {'KV-1 K4_T2' in r.stdout} -> "
          f"{'PASS' if good else 'FAIL'}")
    ok.append(good)
    print("ALL PASS" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
