#!/usr/bin/env python3
"""sample.py — D1X Phase S and T (docs/specs/D1X.md 5): random order, per-dipole allocation, first submission, top-up.

    python sample.py plan      # pi_d, n_d, t_d, caps -> $XWORK/S/ (d1x_manifest.csv, d1x_tasks.csv, n_heavy.tsv, plan.json)
    python sample.py install   # prereg check (exit 3) -> copies the planned files into $XRUN and $Q, max_inflight
    python sample.py topup     # prereg check; after the open batch is finished: k_d rows per short dipole (5-3)
    python sample.py table     # results/S_sample.csv from the queue and the D1 classification (also run by collect.py)

Rules (pre-registered in Phase G):
- per dipole d the interior rows in job_id order, order pi_d = numpy.random.default_rng([20261203, d_index]).permutation;
- n_d = 350 N_d / N and t_d = 300 N_d / N, integers by largest remainder (sums 350 and 300);
- cap_d = ceil(2.5 t_d); $XRUN/d1x_manifest.csv = the first cap_d rows of every pi_d (DECISIONS D-9);
- top-up when every submitted row is finished: k_d = ceil((t_d - ok_d) / max(ok_d / finished_d, 0.3)), the next rows of
  pi_d, never beyond cap_d; repeat until ok_d >= t_d or cap_d is reached.
The tasks file has D1's 8 columns; priority = order rank in pi_d; file order = (rank, dipole index); pred_h = D1
make_tasks_all.pred_h (KNL 8-core hours) from the product atom count, used by the pool's time filter with SPEED=4.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

TASK_COLS = ["task_id", "exp", "priority", "type", "job_id", "stages", "arg", "pred_h"]
STAGES = "ts;stereo;ref;inputs;sp;label"
SW = C.XWORK / "S"
Q = C.XS / "queue"
MAX_INFLIGHT = 10
FINAL = ("ok", "no_ts", "gate_ts", "stereo_mismatch", "ref_fail", "gate_label", "engine_abnormal", "infra_fail", "pipeline")


def largest_remainder(total: int, weights: dict) -> dict:
    W = sum(weights.values())
    raw = {k: total * w / W for k, w in weights.items()}
    base = {k: math.floor(v) for k, v in raw.items()}
    left = total - sum(base.values())
    order = sorted(raw, key=lambda k: (-(raw[k] - base[k]), C.DIPOLE_INDEX[k]))   # ties: dipole index order
    for k in order[:left]:
        base[k] += 1
    return base


def pred_h(n_atoms: int) -> float:        # D1 make_tasks_all.pred_h, verbatim
    c = 0.18 * n_atoms ** 1.8
    s = 6.8 * (n_atoms / 14) ** 2.07
    return (c - s) / 8 + s / 8 * (1 / 6.3 + 0.1)


def interior():
    p = C.RES / "interior_manifest.csv.gz"
    return pd.read_csv(p, keep_default_na=False, dtype=str)


def orders(M):
    """{dipole: [job_id in pi_d order]}"""
    out = {}
    for d, di in C.DIPOLE_INDEX.items():
        ids = sorted(M.loc[M.dipole == d, "job_id"])
        perm = np.random.default_rng([C.SEED, di]).permutation(len(ids))
        out[d] = [ids[i] for i in perm]
    return out


def plan_numbers(M):
    N_d = {d: int((M.dipole == d).sum()) for d in C.DIPOLE_INDEX}
    n_d = largest_remainder(C.FIRST_SUBMIT, N_d)
    t_d = largest_remainder(C.TARGET_OK, N_d)
    cap = {d: math.ceil(C.CAP_FACTOR * t_d[d]) for d in t_d}
    return N_d, n_d, t_d, cap


def tasks_rows(M, ids, rank):
    from rdkit import Chem
    by = M.set_index("job_id")
    rows = []
    for j in ids:
        n = Chem.AddHs(Chem.MolFromSmiles(by.at[j, "product_smiles"])).GetNumAtoms()
        rows.append(dict(task_id=j, exp="D1X", priority=rank[j], type="chain", job_id=j, stages=STAGES, arg="",
                         pred_h=f"{pred_h(n):.2f}"))
    di = {j: C.DIPOLE_INDEX[by.at[j, "dipole"]] for j in ids}
    rows.sort(key=lambda r: (r["priority"], di[r["job_id"]]))
    return rows


def write_csv(path, cols, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    C.write_atomic(path, buf.getvalue())


def cmd_plan():
    M = interior()
    pi = orders(M)
    N_d, n_d, t_d, cap = plan_numbers(M)
    rank = {j: i + 1 for d in pi for i, j in enumerate(pi[d])}
    keep = [j for d in pi for j in pi[d][:cap[d]]]
    first = [j for d in pi for j in pi[d][:n_d[d]]]
    man = M[M.job_id.isin(set(keep))].sort_values("job_id")
    SW.mkdir(parents=True, exist_ok=True)
    C.write_atomic(SW / "d1x_manifest.csv", lambda p: man.to_csv(p, index=False))
    write_csv(SW / "d1x_tasks.csv", TASK_COLS, tasks_rows(M, first, rank))
    C.write_atomic(SW / "n_heavy.tsv", "".join(f"{j}\t{h}\n" for j, h in zip(man.job_id, man.n_heavy)))
    order = pd.DataFrame([dict(job_id=j, dipole=d, order_rank=i + 1) for d in pi for i, j in enumerate(pi[d])])
    C.write_atomic(SW / "pi_order.csv.gz", lambda p: order.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0}))
    plan = dict(seed=C.SEED, N=len(M), N_d=N_d, n_d=n_d, t_d=t_d, cap_d=cap, first_submit=len(first),
                manifest_rows=len(man), k2_row=pi["nitrile oxide"][0],
                sha256={f: C.sha256(SW / f) for f in ("d1x_manifest.csv", "d1x_tasks.csv", "n_heavy.tsv", "pi_order.csv.gz")},
                interior_sha256=C.sha256(C.RES / "interior_manifest.csv.gz"))
    C.write_json(SW / "plan.json", plan)
    print(json.dumps(plan, indent=1))
    return 0


def prereg_ok() -> bool:
    """spec 4: prereg files at HEAD and registered sha256 equal, else exit 3 (STOP G)."""
    import subprocess
    reg = C.RES / "prereg_d1x.json"
    if not reg.is_file():
        print("STOP G: results/prereg_d1x.json 없음 — 사전 등록 전에는 제출하지 않는다")
        return False
    for f in ("analysis/d1x/results/prereg_d1x.json", "analysis/d1x/results/PREREG_D1X.md"):
        r = subprocess.run(["git", "-C", str(C.REPO), "cat-file", "-e", f"HEAD:{f}"])
        if r.returncode:
            print(f"STOP G: {f} 가 HEAD 에 없다")
            return False
        d = subprocess.run(["git", "-C", str(C.REPO), "diff", "--quiet", "HEAD", "--", f])
        if d.returncode:
            print(f"STOP G: {f} 가 HEAD 와 다르다")
            return False
    R = C.read_json(reg)
    bad = []
    for rel, sha in R["sha256"]["code"].items():
        if C.sha256(C.REPO / rel) != sha:
            bad.append(rel)
    for path, sha in R["sha256"]["files"].items():
        p = Path(path)
        if p.name in ("d1x_tasks.csv",) and p.parent == C.XRUN:
            continue                                    # the tasks file grows with Phase T (registered: first-submit version)
        if not p.exists() or C.sha256(p) != sha:
            bad.append(path)
    if bad:
        print("STOP G: 등록된 sha256 과 다르다: " + ", ".join(bad))
        return False
    return True


def cmd_install():
    if not prereg_ok():
        return 3
    plan = C.read_json(SW / "plan.json")
    for f in ("d1x_manifest.csv", "d1x_tasks.csv"):
        if C.sha256(SW / f) != plan["sha256"][f]:
            raise SystemExit(f"STOP: {f} changed after plan")
        dst = C.XRUN / f
        if dst.exists() and C.sha256(dst) != plan["sha256"][f] and f == "d1x_tasks.csv":
            print(f"{dst} exists with top-up rows — not overwritten")
            continue
        shutil.copy2(SW / f, dst)
    Q.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SW / "n_heavy.tsv", Q / "n_heavy.tsv")
    C.write_atomic(Q / "max_inflight", f"{MAX_INFLIGHT}\n")
    print(f"installed: {C.XRUN}/d1x_manifest.csv ({plan['manifest_rows']} rows), d1x_tasks.csv ({plan['first_submit']}), "
          f"{Q}/n_heavy.tsv, max_inflight={MAX_INFLIGHT}")
    return 0


def classes_now():
    """{job_id: class} with D1's own aggregate_run.collect over the $XRUN queue (no ledger)."""
    sys.path.insert(0, str(C.XRUN))
    import aggregate_run as AR
    cfg = AR.load_cfg(C.XRUN / "config_run.yaml")
    rows = AR.collect(cfg, C.XRUN / "d1x_manifest.csv", Q, deep=False, ledger_dir=C.X / "home01" / "d1_ledger")
    return {r["job_id"]: r["class"] for r in rows}


def submitted_ids():
    with open(C.XRUN / "d1x_tasks.csv", newline="") as f:
        return [r["job_id"] for r in csv.DictReader(f)]


def cmd_topup():
    if not prereg_ok():
        return 3
    plan = C.read_json(SW / "plan.json")
    M = interior()
    pi = orders(M)
    cls = classes_now()
    sub = submitted_ids()
    open_rows = [j for j in sub if cls.get(j) not in FINAL]
    if open_rows:
        print(f"top-up: {len(open_rows)} submitted rows not finished yet — nothing to do")
        return 0
    rank = {j: i + 1 for d in pi for i, j in enumerate(pi[d])}
    log = C.read_json(C.RES / "T_topup.json") if (C.RES / "T_topup.json").is_file() else []
    batch = 1 + max((e["batch"] for e in log), default=1)
    new, entry = [], dict(batch=batch, at=time.strftime("%F %T"), dipoles={})
    subset = set(sub)
    for d in pi:
        sd = [j for j in pi[d] if j in subset]
        ok = sum(cls.get(j) == "ok" for j in sd)
        fin = sum(cls.get(j) in FINAL for j in sd)
        t, cap = plan["t_d"][d], plan["cap_d"][d]
        rate = ok / fin if fin else 0.0
        if ok >= t:
            entry["dipoles"][d] = dict(ok=ok, finished=fin, t=t, submitted=len(sd), k=0, note="target reached")
            continue
        k = math.ceil((t - ok) / max(rate, 0.3))
        k = min(k, cap - len(sd))
        nxt = pi[d][len(sd):len(sd) + k] if k > 0 else []
        assert all(j not in subset for j in nxt) and pi[d][:len(sd)] == sd, "pi order prefix broken"
        new += nxt
        entry["dipoles"][d] = dict(ok=ok, finished=fin, t=t, rate=round(rate, 4), submitted=len(sd), k=len(nxt), cap=cap,
                                   note="cap reached — shortfall reported" if len(sd) + len(nxt) >= cap and len(nxt) < math.ceil((t - ok) / max(rate, 0.3)) else "")
    if not new:
        entry["note"] = "no rows added (targets reached or caps hit)"
        log.append(entry)
        C.write_json(C.RES / "T_topup.json", log)
        print(json.dumps(entry, indent=1))
        return 0
    with open(C.XRUN / "d1x_tasks.csv", newline="") as f:
        old = list(csv.DictReader(f))
    rows = old + tasks_rows(M, new, rank)
    write_csv(C.XRUN / "d1x_tasks.csv", TASK_COLS, rows)
    entry["added"] = new
    log.append(entry)
    C.write_json(C.RES / "T_topup.json", log)
    print(json.dumps({k: v for k, v in entry.items() if k != "added"}, indent=1), f"\nadded {len(new)} rows")
    return 0


def cmd_table():
    M = interior()
    pi = orders(M)
    rank = {j: i + 1 for d in pi for i, j in enumerate(pi[d])}
    dip = dict(zip(M.job_id, M.dipole))
    sub = submitted_ids()
    plan = C.read_json(SW / "plan.json")
    first = set()
    for d in pi:
        first |= set(pi[d][:plan["n_d"][d]])
    log = C.read_json(C.RES / "T_topup.json") if (C.RES / "T_topup.json").is_file() else []
    batch_of = {j: 1 for j in first}
    for e in log:
        for j in e.get("added", []):
            batch_of[j] = e["batch"]
    cls = classes_now()
    rows = [dict(job_id=j, dipole=dip[j], order_rank=rank[j], batch=batch_of.get(j, ""), submitted=True, **{"class": cls.get(j, "")})
            for j in sub]
    rows.sort(key=lambda r: (C.DIPOLE_INDEX[r["dipole"]], r["order_rank"]))
    write_csv(C.RES / "S_sample.csv", ["job_id", "dipole", "order_rank", "batch", "submitted", "class"], rows)
    print(f"S_sample.csv {len(rows)} rows")
    return 0


def cmd_check():
    """jobs/submit.sh gate: prereg at HEAD + registered sha256 + installed manifest/tasks consistent (exit 3 otherwise)."""
    if not prereg_ok():
        return 3
    plan = C.read_json(SW / "plan.json")
    if C.sha256(C.XRUN / "d1x_manifest.csv") != plan["sha256"]["d1x_manifest.csv"]:
        print("STOP G: $XRUN/d1x_manifest.csv 가 계획(plan.json)과 다르다")
        return 3
    with open(C.XRUN / "d1x_tasks.csv", newline="") as f:
        ids = [r["job_id"] for r in csv.DictReader(f)]
    with open(SW / "d1x_tasks.csv", newline="") as f:
        first = [r["job_id"] for r in csv.DictReader(f)]
    log = C.read_json(C.RES / "T_topup.json") if (C.RES / "T_topup.json").is_file() else []
    want = first + [j for e in log for j in e.get("added", [])]
    if ids != want:
        print("STOP G: d1x_tasks.csv 가 첫 제출 + 등록된 보충(T_topup.json) 순서와 다르다")
        return 3
    print(f"prereg ok; tasks {len(ids)} (first {len(first)}, top-up {len(ids) - len(first)})")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    sys.exit({"plan": cmd_plan, "install": cmd_install, "topup": cmd_topup, "table": cmd_table, "check": cmd_check}[cmd]())
