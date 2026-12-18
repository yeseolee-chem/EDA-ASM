#!/usr/bin/env python3
"""p_sets.py — D1XS Phase P (docs/specs/D1XS.md 9, D-31 (1), (2)): eligible rows, orders sigma_o, Add sets, counts.

    python p_sets.py       # reactot (analysis/d1x/jobs/py.slurm ENVN=reactot SCRIPT=surrogate/p_sets.py)

9-1 eligible(primary) = split train, row of results/labels_d1x_3ch_f.parquet (Q-3..Q-7 passed, token), >= 1 axis anchor
    left after P-4 (results/Q_rows.csv n_axis_anchors_p4). eligible(swap) = the same with split eval.
9-2 sigma_o (o = 1, 2, 3): the 752 job_ids of results/anchors_d1x.csv sorted, numpy default_rng(20261216 + o).permutation
    -> results/sigma_order.csv (o, rank, job_id).
9-3 per direction, n = eligible rows: Add_50,o = the first 50 eligible rows in sigma_o order; n > 100 -> Add_100,o = the
    first 100; Add_max = every eligible row (same set for every o). n <= 100: no lambda 100; n < 50: lambda max only;
    n < 20: STOP (exit 3).
9-4 evaluation rows: primary = split eval, in labels_d1x_3ch_f, two P-4 axis anchors (sensitivity: >= 1); additive =
    those with rxn_HH as well. swap = eval and train exchanged.
Outputs: results/add_sets.csv (direction, lam, o, job_id), results/P_counts.csv (per dipole), results/P_report.json.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
sys.path.insert(0, str(HERE.parent))
import x_common as XC  # noqa: E402

SEED0 = 20261216
ORDERS = (1, 2, 3)
N_MIN = 20
DIRS = {"primary": ("train", "eval"), "swap": ("eval", "train")}       # direction -> (Add split, evaluation split)


def main() -> int:
    Q = pd.read_csv(RES / "Q_rows.csv")
    F = pd.read_parquet(RES / "labels_d1x_3ch_f.parquet")
    A = pd.read_csv(RES / "anchors_d1x.csv", comment="#", dtype={"job_id": str})
    Ap = pd.read_csv(RES / "anchors_d1x_p4.csv", comment="#", dtype={"job_id": str}).set_index("job_id")
    inF = set(F.job_id)
    Q = Q.set_index("job_id")
    if not inF <= set(Q.index[Q.passes_q3_q7]):
        raise SystemExit("STOP: labels_d1x_3ch_f rows are not the Q-3..Q-7 rows of Q_rows.csv")
    ids = sorted(A.job_id)
    if len(ids) != 752 or len(set(ids)) != 752:
        raise SystemExit(f"STOP: anchors_d1x.csv has {len(ids)} job_ids (want 752 distinct)")
    sig = []
    for o in ORDERS:
        perm = np.random.default_rng(SEED0 + o).permutation(np.array(ids))
        sig += [dict(o=o, rank=k + 1, job_id=str(j)) for k, j in enumerate(perm)]
    S = pd.DataFrame(sig)
    XC.write_atomic(RES / "sigma_order.csv", S.to_csv(index=False))
    elig, adds, info, stop = {}, [], {}, []
    for d, (add_split, eval_split) in DIRS.items():
        e = sorted(j for j in inF if Q.at[j, "split"] == add_split and int(Q.at[j, "n_axis_anchors_p4"]) >= 1)
        elig[d] = set(e)
        n = len(e)
        lams = (["max"] if n < 50 else ["50", "max"] if n <= 100 else ["50", "100", "max"])
        if n < N_MIN:
            stop.append(f"{d}: eligible rows {n} < {N_MIN}")
        for o in ORDERS:
            order = S[S.o == o].sort_values("rank").job_id.tolist()
            seq = [j for j in order if j in elig[d]]
            if sorted(seq) != e:
                raise SystemExit(f"STOP: sigma_{o} does not hold every eligible {d} row")
            for lam in lams:
                take = seq if lam == "max" else seq[:int(lam)]
                adds += [dict(direction=d, lam=lam, o=o, job_id=j) for j in take]
        info[d] = dict(add_split=add_split, eval_split=eval_split, n_eligible=n, lams=lams)
    Ad = pd.DataFrame(adds)
    for d in DIRS:                                                   # Add_50 subset of Add_100; max = all eligible
        for o in ORDERS:
            s = {lam: set(Ad[(Ad.direction == d) & (Ad.o == o) & (Ad.lam == lam)].job_id) for lam in info[d]["lams"]}
            if "50" in s and "100" in s and not s["50"] <= s["100"]:
                raise SystemExit(f"STOP: Add_50 not in Add_100 ({d}, o {o})")
            if s["max"] != elig[d]:
                raise SystemExit(f"STOP: Add_max != eligible ({d}, o {o})")
    XC.write_atomic(RES / "add_sets.csv", Ad.to_csv(index=False))
    rows = []
    for dp in sorted(XC.DIPOLE_INDEX, key=XC.DIPOLE_INDEX.get):
        r = dict(dipole=dp)
        for d, (add_split, eval_split) in DIRS.items():
            ev = [j for j in inF if Q.at[j, "dipole"] == dp and Q.at[j, "split"] == eval_split]
            na = {j: int(Q.at[j, "n_axis_anchors_p4"]) for j in ev}
            r[f"{d}_eligible"] = sum(1 for j in elig[d] if Q.at[j, "dipole"] == dp)
            r[f"{d}_eval_2anchors"] = sum(v == 2 for v in na.values())
            r[f"{d}_eval_ge1"] = sum(v >= 1 for v in na.values())
            r[f"{d}_eval_additive"] = sum(1 for j, v in na.items() if v == 2 and not pd.isna(Ap.at[j, "rxn_HH"]))
        rows.append(r)
    C = pd.DataFrame(rows)
    tot = {k: int(C[k].sum()) for k in C.columns if k != "dipole"}
    C = pd.concat([C, pd.DataFrame([dict(dipole="all", **tot)])], ignore_index=True)
    XC.write_atomic(RES / "P_counts.csv", C.to_csv(index=False))
    rep = dict(spec="docs/specs/D1XS.md 9", written=time.strftime("%F %T"), directions=info, totals=tot,
               n_add_rows=len(Ad), stop=stop,
               sha256={n: XC.sha256(RES / n) for n in ("sigma_order.csv", "add_sets.csv", "P_counts.csv")})
    XC.write_json(RES / "P_report.json", rep)
    print(C.to_string(index=False))
    print(json.dumps(rep, indent=1, default=str))
    return 3 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
