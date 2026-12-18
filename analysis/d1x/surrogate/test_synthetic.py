#!/usr/bin/env python3
"""test_synthetic.py - checks evaluate_d1x.py on made-up data whose answer is known.

    python test_synthetic.py WORKDIR

Truth: e_XY = e_X0 + e_0Y - e_00 + NA (NA ~ N(0, 0.8) per channel). Pair predictions y^_ij = (e_i - e_j) + noise with
noise SD 0.9 (lam 0), 0.8 (50), 0.7 (100), 0.6 (max), so the surrogate must beat the additive model, every lam must
beat lam 0, and Page's test must find the trend. Exits 1 if any of these fails.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/d1x_synth")
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
n_jobs, n_cores = 240, 20
labels9 = ["d1", "d2", "elst", "pauli", "oi", "disp", "ghost", "cpcm", "cds"]

axis, anc, lab = [], [], []
rid = 1000000
for k in range(n_jobs):
    core = f"dip/{k % n_cores}"
    e = {}
    for v in ("XH", "HY", "HH"):
        rid += 1
        ch = rng.normal([12, -8, 3], [3, 3, 1])
        e[v] = ch
        row = dict(rxn_id=rid, **{c: 0.0 for c in labels9})
        row.update(d1=ch[0], elst=ch[1], cpcm=ch[2], barrier=ch.sum())
        axis.append(row)
        e[v + "_id"] = rid
    truth = e["XH"] + e["HY"] - e["HH"] + rng.normal(0, 0.8, 3)
    job = f"TX{k:06d}"
    anc.append(dict(job_id=job, meta_rxn_id=3000000 + k, dipole="dip", core=core, order_rank=k + 1, first_submit=True,
                    ts_id="x", status_XH="unique", rxn_XH=e["XH_id"], status_HY="unique", rxn_HY=e["HY_id"],
                    status_HH="unique", rxn_HH=e["HH_id"], n_axis_anchors=2, additive_ok=True))
    lab.append(dict(job_id=job, meta_rxn_id=3000000 + k, core=core, strain=truth[0], inter=truth[1], solv=truth[2],
                    barrier=truth.sum(), split="eval" if k % 2 == 0 else "train",
                    _XH=e["XH"], _HY=e["HY"]))
pd.DataFrame(axis).to_csv(work / "reactions.csv", index=False)
pd.DataFrame(anc).to_csv(work / "anchors.csv", index=False)
L = pd.DataFrame(lab)
L.drop(columns=["_XH", "_HY"]).to_parquet(work / "labels.parquet", index=False)

subprocess.run([sys.executable, str(here / "evaluate_d1x.py"), "pairs", "--labels", str(work / "labels.parquet"),
                "--anchors", str(work / "anchors.csv"), "--out", str(work / "pairs.csv")], check=True)
pairs = pd.read_csv(work / "pairs.csv")
assert len(pairs) == 2 * n_jobs, len(pairs)

truth = L.set_index("meta_rxn_id")
axis_ch = pd.DataFrame(axis).set_index("rxn_id")
noise = {"0": 0.9, "50": 0.8, "100": 0.7, "max": 0.6}
runs = []
for lam, sd in noise.items():
    for analysis in (["both"] if lam == "0" else ["primary", "swap"]):
        for rep in (1, 2, 3):
            p = pairs.copy()
            ei = truth.loc[p.i_rxn, ["strain", "inter", "solv"]].to_numpy()
            ej = axis_ch.loc[p.j_rxn, ["d1", "elst", "cpcm"]].to_numpy()
            y = ei - ej + rng.normal(0, sd, ei.shape)
            p["strain"], p["inter"], p["solv"] = y.T
            p["barrier"] = y.sum(1)
            f = work / f"pred_{analysis}_{lam}_{rep}.csv"
            p.to_csv(f, index=False)
            runs.append(dict(analysis=analysis, lam=lam, rep=rep, pred=str(f)))
pd.DataFrame(runs).to_csv(work / "runs.csv", index=False)
subprocess.run([sys.executable, str(here / "evaluate_d1x.py"), "evaluate", "--labels", str(work / "labels.parquet"),
                "--anchors", str(work / "anchors.csv"), "--axis", str(work / "reactions.csv"), "--runs", str(work / "runs.csv"),
                "--out", str(work / "out"), "--B", "4000"], check=True)
s = json.loads((work / "out" / "summary.json").read_text())
ok = True
for name in ("primary", "crossfit"):
    r = s[name]
    checks = {
        "rows": r["n_rows"] == (120 if name == "primary" else 240),
        "lam0 beats additive": r["lam0_vs_additive"]["barrier"]["ci_hi"] < 0,
        "max beats lam0": r["decision"]["improved"],
        "Page trend": r["page_trend_barrier"]["p"] < 0.05,
        "MAE falls with lam": r["MAE"]["0"]["barrier"] > r["MAE"]["50"]["barrier"] > r["MAE"]["100"]["barrier"] > r["MAE"]["max"]["barrier"],
    }
    print(name, checks)
    ok &= all(checks.values())
print("ALL PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
