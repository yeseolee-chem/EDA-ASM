#!/usr/bin/env python3
"""dft_tasks.py - WETLAB_SELECT Phase E: label-level DFT tasks for the D1 work pool in $WD/run, and the 3-channel table.

    python dft_tasks.py install          # D1 venv (rdkit): $WD/run/d1x_manifest.csv = the 2,520 grid rows (interior manifest
                                         #   columns, kind D1X), empty d1x_tasks.csv; results/E_install.json
    python dft_tasks.py g1 [--round 2]   # append the Set 0 rows (8A, Y0 of D_select.json round 1 or 2) -> E_tasks_g1.json
    python dft_tasks.py g2 [--top N]     # append the Set I rows (8A, YI of each G1-passing Y0; the first N in G1 order
                                         #   only with --top) and Set S rows (8B, Y0) -> E_tasks_g2.json
    python dft_tasks.py check            # manifest and tasks file unchanged since install / the last append (exit 3)
    python dft_tasks.py table            # reactot: $WD/work/R/labels_d1x_cr.json (refs_cr.py) + $WD/work/C/agg/d1_status.csv
                                         #   -> results/E_labels_3ch.csv, results/E_table.json

Task rows have D1's 8 columns (analysis/d1x/sample.py TASK_COLS): task_id = job_id, exp D1X (as D1X; worker.pbs reads it), priority = order of
appending, type chain, stages ts;stereo;ref;inputs;sp;label, pred_h = D1 make_tasks_all.pred_h from the product atom
count (the pool's time filter uses it with SPEED=4). Rows already in the tasks file are not added again.
Cost estimate printed for every append: tasks x D1X ok-row mean core-h of the same core (labels_d1x.json core_h:
nitrone/A, nitrone/B) and tasks x 50.8 (D1X total 17,779 core-h / 350 submitted rows).
3 channels: gnn3.channels.labels_to_channels on the 10 labels in gnn3 LABEL_CHANNELS order (= analysis/d1x/collect.py).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

RUN = W.WD / "run"
TASK_COLS = ["task_id", "exp", "priority", "type", "job_id", "stages", "arg", "pred_h"]
STAGES = "ts;stereo;ref;inputs;sp;label"
LABEL10 = ("d1_kcal", "d2_kcal", "elst_dft", "pauli_dft", "oi_dft", "disp_dft", "cpcm_dft", "cds_dft", "bsse_shift_kcal",
           "barrier_kcal")
PER_TASK_PLAN = 17779 / 350


def pred_h(n_atoms: int) -> float:        # D1 make_tasks_all.pred_h, verbatim (= analysis/d1x/sample.py)
    c = 0.18 * n_atoms ** 1.8
    s = 6.8 * (n_atoms / 14) ** 2.07
    return (c - s) / 8 + s / 8 * (1 / 6.3 + 0.1)


def grid():
    return pd.read_csv(W.RES / "A_grid.csv", keep_default_na=False, dtype=str)


def read_tasks():
    p = RUN / "d1x_tasks.csv"
    if not p.is_file():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write_tasks(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=TASK_COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    W.write_atomic(RUN / "d1x_tasks.csv", buf.getvalue())


def core_h_mean():
    lab = json.load(open(W.REPO / "analysis" / "d1x" / "results" / "labels_d1x.json"))
    d = pd.DataFrame([dict(sk=r["skeleton"], ch=r.get("core_h")) for r in lab if r["dipole"] == "nitrone"])
    return {f"8{k}": float(v) for k, v in d.groupby("sk").ch.mean().items()}


def append(job_ids, tag):
    from rdkit import Chem
    g = grid().set_index("job_id")
    old = read_tasks()
    have = {r["task_id"] for r in old}
    start = max((int(r["priority"]) for r in old), default=0)
    new = []
    for j in job_ids:
        if j in have:
            continue
        n = Chem.AddHs(Chem.MolFromSmiles(g.at[j, "product_smiles"])).GetNumAtoms()
        new.append(dict(task_id=j, exp="D1X", priority=start + len(new) + 1, type="chain", job_id=j, stages=STAGES, arg="",
                        pred_h=f"{pred_h(n):.2f}"))
    write_tasks(old + new)
    W.write_json(W.RES / "E_tasks_sha.json", dict(rows=len(old) + len(new), sha256=W.sha256(RUN / "d1x_tasks.csv")))
    mean = core_h_mean()
    est = sum(mean[g.at[r["job_id"], "core"]] for r in new)
    print(f"{tag}: {len(new)} new tasks ({len(job_ids) - len(new)} already there); total {len(old) + len(new)}; "
          f"estimate {est:,.0f} core-h (D1X nitrone mean {mean}) / {len(new) * PER_TASK_PLAN:,.0f} core-h (50.8 per task)")
    return new, est


def cmd_install() -> int:
    g = grid()
    man = g.drop(columns=["label"]).sort_values("job_id")
    W.write_csv(RUN / "d1x_manifest.csv", man)
    if not (RUN / "d1x_tasks.csv").is_file():
        write_tasks([])
    if not (W.RES / "E_tasks_sha.json").is_file():          # cmd_check needs it before the first append (D-23)
        W.write_json(W.RES / "E_tasks_sha.json", dict(rows=len(read_tasks()), sha256=W.sha256(RUN / "d1x_tasks.csv")))
    q = W.WD / "scratch" / "queue"                           # the worker reads these two (D1X sample.py install; D-26)
    W.write_atomic(q / "n_heavy.tsv", "".join(f"{j}\t{h}\n" for j, h in zip(man.job_id, man.n_heavy)))
    W.write_atomic(q / "max_inflight", "10\n")
    rep = dict(manifest_rows=len(man), manifest_sha256=W.sha256(RUN / "d1x_manifest.csv"),
               tasks_rows=len(read_tasks()), queue_n_heavy_rows=len(man), queue_max_inflight=10)
    W.write_json(W.RES / "E_install.json", rep)
    print(json.dumps(rep))
    return 0


def cmd_g1(round_no: int) -> int:
    sel = W.read_json(W.RES / "D_select.json")
    y0 = sel[f"round{round_no}"]
    g = grid()
    jobs = sorted(g[(g.core == "8A") & g.R2.isin(y0)].job_id)
    new, est = append(jobs, f"G1 round {round_no}")
    W.write_json(W.RES / "E_tasks_g1.json", dict(round=round_no, Y0=y0, job_ids=jobs, new=len(new), estimate_core_h=est))
    return 0


def cmd_g2(top=None) -> int:
    g1 = W.read_json(W.RES / "E_G1.json")
    sel = W.read_json(W.RES / "D_select.json")
    g = grid()
    jobs, rows = [], {}
    y0s = g1["passed"][:top] if top else g1["passed"]     # G1 order = model ranking order of D_select.json
    for y0 in y0s:
        yi = sel["per_Y0"][y0]["YI"]
        rows[y0] = dict(YI=yi)
        jobs += g[(g.core == "8A") & g.R2.isin(yi)].job_id.tolist()
        jobs += g[(g.core == "8B") & (g.R2 == y0)].job_id.tolist()
    jobs = sorted(set(jobs))
    new, est = append(jobs, "G2")
    W.write_json(W.RES / "E_tasks_g2.json", dict(Y0=y0s, rows=rows, job_ids=jobs, new=len(new), estimate_core_h=est))
    return 0


def cmd_check() -> int:
    """before every worker fill: manifest = E_install.json, tasks file = the last append (E_tasks_sha.json)."""
    a = W.read_json(W.RES / "E_install.json")
    t = W.read_json(W.RES / "E_tasks_sha.json")
    ok_m = W.sha256(RUN / "d1x_manifest.csv") == a["manifest_sha256"]
    ok_t = W.sha256(RUN / "d1x_tasks.csv") == t["sha256"]
    print(f"E check: manifest {ok_m}, tasks {ok_t} ({t['rows']} rows)")
    return 0 if ok_m and ok_t else 3


def cmd_table() -> int:
    import numpy as np
    sys.path.insert(0, str(W.REPO / "gnn3"))
    from gnn3.channels import labels_to_channels
    from gnn3.constants import LABEL_CHANNELS
    sys.path.insert(0, str(W.REPO / "analysis" / "d1_pair"))
    import d1pair_common as DP
    assert tuple(DP.D1_TCOL[t] for t in LABEL_CHANNELS) == LABEL10, "label -> column map differs from D1_TCOL"
    g = grid().set_index("job_id")
    tasks = [r["task_id"] for r in read_tasks()]
    st = pd.read_csv(W.WD / "work" / "C" / "agg" / "d1_status.csv", keep_default_na=False, dtype=str).set_index("job_id")
    rows = {r["job_id"]: r for r in json.load(open(W.WD / "work" / "R" / "labels_d1x_cr.json"))}
    out, bad_closure = [], []
    for j in tasks:
        rec = dict(job_id=j, core=g.at[j, "core"], R1=g.at[j, "R1"], R2=g.at[j, "R2"], label=g.at[j, "label"],
                   status=st.at[j, "class"] if j in st.index else "missing", core_h=st.at[j, "core_h"] if j in st.index else "")
        r = rows.get(j)
        if r is not None and rec["status"] == "ok":
            x = labels_to_channels(np.array([[float(r[c]) for c in LABEL10]]))[0]
            rec.update(strain=x[0], inter=x[1], solv=x[2], barrier=x[3], barrier_label=float(r["barrier_kcal"]))
            if abs(x[3] - float(r["barrier_kcal"])) > 1e-6:
                bad_closure.append(j)
        out.append(rec)
    T = pd.DataFrame(out)
    W.write_csv(W.RES / "E_labels_3ch.csv", T)
    rep = dict(tasks=len(tasks), classes=T.status.value_counts().to_dict(), barrier_mismatch=bad_closure,
               core_h_sum=float(pd.to_numeric(T.core_h, errors="coerce").sum()))
    W.write_json(W.RES / "E_table.json", rep)
    print(json.dumps(rep))
    return 3 if bad_closure else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["install"]:
        sys.exit(cmd_install())
    if a[:1] == ["g1"]:
        sys.exit(cmd_g1(int(a[2]) if len(a) > 2 and a[1] == "--round" else 1))
    if a[:1] == ["g2"]:
        sys.exit(cmd_g2(int(a[2]) if len(a) > 2 and a[1] == "--top" else None))
    if a[:1] == ["check"]:
        sys.exit(cmd_check())
    if a[:1] == ["table"]:
        sys.exit(cmd_table())
    raise SystemExit(__doc__)
