#!/usr/bin/env python3
"""l_x.py — D1XG2 Phase L (docs/specs/D1XG2.md 4, with the label-free route of D1XG2 run decision X-1): targets and inputs.

    python l_x.py run        # D1 venv (analysis/d1x/jobs/py.slurm ENVN=d1): L-1 status, L-2 targets, G2 inputs

L-1  row status exactly as monitor.py: $XRUN aggregate_run.collect(cfg, d1x_manifest.csv, $XQ, deep=False, ledger) on the
     d1x_tasks.csv rows; finished = class in aggregate_run.FINAL. Only the class is used (no label value is read).
L-2  results/targets_g2.csv: class == ok rows, per dipole in pi_d order ($XWORK/S/pi_order.csv.gz), with regio / face /
     stereo_index / skeleton / core from analysis/d1x/results/interior_manifest.csv.gz.
G2 inputs (route X-1 = analysis/deploy/g2_deploy.py, the deployment path for new reactions):
     $XG/inputs/d1x_g2_manifest.csv  = the target rows of $XRUN/d1x_manifest.csv, every column verbatim except
                                       kind D1X -> D1 (g2_deploy.check_manifest accepts kind D1 only; the D1 pilot code
                                       branches on kind only for D0 rows)
     $XG/inputs/{smoke_ids,g_ids,all_ids}.csv   job_id lists (smoke = first target of each dipole in pi_d order)
     $XG/g2ref/ts_templates -> $G2R/ts_templates, $XG/g2ref/X182_d1_g2.parquet -> $G2R/lf/X182_lf.parquet (DEP_G2:
                                       template source and the F-1 column reference of feat_lf / tokens_lf; read only)
     $XG/prof_empty                    empty folder (feat_lf / tokens_lf: no DFT structure is read)
Writes only under $XG and analysis/d1x/g2/results. PYTHONDONTWRITEBYTECODE must be set (no __pycache__ in $XRUN).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent                      # analysis/d1x/g2
sys.path.insert(0, str(HERE.parent))
import x_common as C  # noqa: E402

XG = Path(os.environ.get("D1XG2_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/g2"))
RES = HERE / "results"
XQ = C.XS / "queue"
XL = C.X / "home01" / "d1_ledger"
G2R = Path("/gpfs/tmp_cpu2/yeseo1ee/g2r")
INP = XG / "inputs"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def guard(p):
    q = Path(os.path.abspath(p))
    for r in (XG, RES):
        if q == r or r in q.parents:
            return q
    raise SystemExit(f"STOP: write outside {XG} / {RES}: {q}")


def write_csv(path, rows, cols):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})
    os.replace(tmp, path)
    return path


def write_json(path, obj):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def link(dst, src):
    dst = guard(dst)
    if dst.is_symlink():
        if os.readlink(dst) != str(src):
            raise SystemExit(f"STOP: {dst} -> {os.readlink(dst)} != {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(str(src), str(dst))


def cmd_run():
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise SystemExit("STOP: set PYTHONDONTWRITEBYTECODE=1 (aggregate_run imports must not write __pycache__ in $XRUN)")
    import pandas as pd
    sys.path.insert(0, str(C.XRUN))
    import aggregate_run as AR
    cfg = AR.load_cfg(C.XRUN / "config_run.yaml")
    with open(C.XRUN / "d1x_tasks.csv", newline="") as f:
        tasks = [r["job_id"] for r in csv.DictReader(f)]
    rows = AR.collect(cfg, C.XRUN / "d1x_manifest.csv", XQ, deep=False, ledger_dir=XL)
    by = {r["job_id"]: r for r in rows}
    sub = [by[j] for j in tasks if j in by]
    cls = Counter(r["class"] for r in sub)
    fin = [r for r in sub if r["class"] in AR.FINAL]
    ok = {r["job_id"] for r in fin if r["class"] == "ok"}

    IM = pd.read_csv(C.RES / "interior_manifest.csv.gz", keep_default_na=False, dtype=str).set_index("job_id")
    order = pd.read_csv(C.XWORK / "S" / "pi_order.csv.gz", dtype={"order_rank": int}).set_index("job_id")
    T = []
    for j in ok:
        m = IM.loc[j]
        T.append(dict(job_id=j, meta_rxn_id=int(m["meta_rxn_id"]), dipole=by[j]["dipole"], skeleton=m["skeleton"],
                      core=m["core"], order_rank=int(order.at[j, "order_rank"]), regio=m["regio"], face=m["face"],
                      stereo_index=int(m["stereo_index"])))
    T.sort(key=lambda r: (C.DIPOLE_INDEX[r["dipole"]], r["order_rank"]))
    bad = [r["job_id"] for r in T if r["meta_rxn_id"] != C.META0 + int(r["job_id"][2:])]
    if bad:
        raise SystemExit(f"STOP: meta_rxn_id != META0 + row number for {bad[:10]}")
    cols = ["job_id", "meta_rxn_id", "dipole", "skeleton", "core", "order_rank", "regio", "face", "stereo_index"]
    write_csv(RES / "targets_g2.csv", T, cols)

    # ---- G2 inputs
    man = pd.read_csv(C.XRUN / "d1x_manifest.csv", keep_default_na=False, dtype=str)
    want = [r["job_id"] for r in T]
    M = man[man.job_id.isin(set(want))].set_index("job_id").loc[want].reset_index()
    if len(M) != len(T) or (M.kind != "D1X").any():
        raise SystemExit(f"STOP: manifest rows {len(M)} != targets {len(T)} or kind != D1X")
    M2 = M.copy()
    M2["kind"] = "D1"
    if (M2.drop(columns=["kind"]) != M.drop(columns=["kind"])).any().any():
        raise SystemExit("STOP: manifest copy differs outside kind")
    mp = guard(INP / "d1x_g2_manifest.csv")
    mp.parent.mkdir(parents=True, exist_ok=True)
    tmp = mp.with_name(f".{mp.name}.{os.getpid()}.tmp")
    M2.to_csv(tmp, index=False)
    os.replace(tmp, mp)
    smoke, seen = [], set()
    if (INP / "smoke_ids.csv").is_file():                  # rerun (more finished rows): the smoke set stays as run
        keep = [r["job_id"] for r in csv.DictReader(open(INP / "smoke_ids.csv"))]
        smoke = [r for r in T if r["job_id"] in set(keep)]
        if len(smoke) != len(keep):
            raise SystemExit(f"STOP: smoke rows {keep} no longer all targets")
    else:
        for r in T:
            if r["dipole"] not in seen:
                seen.add(r["dipole"])
                smoke.append(r)
    rest = [r for r in T if r not in smoke]
    write_csv(INP / "smoke_ids.csv", smoke, ["job_id"])
    write_csv(INP / "g_ids.csv", rest, ["job_id"])
    write_csv(INP / "all_ids.csv", T, ["job_id"])
    link(XG / "g2ref" / "ts_templates", G2R / "ts_templates")
    link(XG / "g2ref" / "X182_d1_g2.parquet", G2R / "lf" / "X182_lf.parquet")
    pe = guard(XG / "prof_empty")
    pe.mkdir(parents=True, exist_ok=True)
    if any(pe.iterdir()):
        raise SystemExit(f"STOP: {pe} is not empty")
    tpl = sorted(str(p.relative_to(G2R / "ts_templates")) for p in (G2R / "ts_templates").rglob("*") if p.is_file())

    per_d = {}
    for d in C.DIPOLE_INDEX:
        s = [r for r in sub if r["dipole"] == d]
        per_d[d] = dict(submitted=len(s), finished=sum(r["class"] in AR.FINAL for r in s),
                        ok=sum(r["class"] == "ok" for r in s), targets=sum(r["dipole"] == d for r in T))
    rep = dict(spec="docs/specs/D1XG2.md 4 (L-1, L-2) + route X-1", written=time.strftime("%F %T"),
               host=os.uname().nodename, n_tasks=len(sub), n_finished=len(fin), classes=dict(cls.most_common()),
               open=sorted(r["job_id"] for r in sub if r["class"] not in AR.FINAL), n_targets=len(T), by_dipole=per_d,
               smoke=[dict(job_id=r["job_id"], dipole=r["dipole"]) for r in smoke], n_g=len(rest),
               inputs={str(p): sha(p) for p in (INP / "d1x_g2_manifest.csv", INP / "smoke_ids.csv", INP / "g_ids.csv",
                                                INP / "all_ids.csv", RES / "targets_g2.csv")},
               source_manifest={str(C.XRUN / "d1x_manifest.csv"): sha(C.XRUN / "d1x_manifest.csv")},
               manifest_change="kind D1X -> D1 only (g2_deploy.check_manifest); all other columns verbatim (checked)",
               g2ref={"ts_templates": str(G2R / "ts_templates"), "n_template_files": len(tpl),
                      "template_list_sha256": hashlib.sha256("\n".join(tpl).encode()).hexdigest(),
                      "X182_d1_g2.parquet": str(G2R / "lf" / "X182_lf.parquet"),
                      "X182_lf_sha256": sha(G2R / "lf" / "X182_lf.parquet")},
               label_values_read=False,
               note="L-3..L-5 (DFT label structures, masked label records, label A_idx) are not needed on route X-1: "
                    "g2_deploy + finalize_lf + meta_lf take atom order, formed pairs and fragments from the G2 run itself")
    write_json(RES / "L_report.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("open",)}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        sys.exit(cmd_run())
    raise SystemExit(__doc__)
