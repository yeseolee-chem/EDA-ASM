#!/usr/bin/env python3
"""refs_cr.py — D1X Phase R (docs/specs/D1X.md 8): reference structures of the D1X ok rows unified with D1 cr2.

    python refs_cr.py selftest   # keys of 60 random D1 rows (labels_d1.json + D1 job xyz) == their cr2 keys
    python refs_cr.py run        # $XWORK/C/agg/labels_d1.json (D1X ok rows) -> $XWORK/R/labels_d1x_cr.json + R report

Runs in reactot (rdkit 2026.03.2, the RDKit of the cr2 keys; DECISIONS D-10). Imports D1LADDER refs_q.py (key function
molecule_keys = D4 key + D5 graph data, assembly function assemble = stage3_parse.parse_one_rxn of the D1 code copy).
R-1 keys of both fragments of every ok row (refs_q.molecule_keys; the job xyz folder is $XS/jobs instead of D1's).
R-2 key in D1 cr2 -> e_frag{k}_rel_eh = E_min of that key over the cr2 rows (post-V); d1, d2, barrier and the residuals
    re-assembled by refs_q.assemble; reference xyz = the structure cr2 used (Q / own -> geometries/<job>/ref_*.xyz of
    the D1 dataset, V -> cr2_V_refs/<file>).
R-3 key not in D1 -> own reference (src = own).
R-4 'cr' field like cr2 (changed, key1/key2, src1/src2 = D1cr2:<job_id> | D1cr2:V:<file stem> | own, orig values).
R-5 own reference energy - D1 E_min (kcal/mol); rows whose own reference is > 0.5 kcal/mol lower are listed only.
Gates: R-G1 |identity residual| <= 1e-6 and G3 residual unchanged (<= 1e-9); R-G2 spread of the cr2 values of every
used key <= 0.05 kcal/mol (DECISIONS D-10: cr2 replaced only rows > 0.05 above E_min, so 1e-9 cannot hold).
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

sys.path.insert(0, str(C.REPO / "analysis" / "d1_ladder"))
import refs_q as RQ  # noqa: E402

KCAL = RQ.KCAL
R_DIR = C.XWORK / "R"
AGG = C.XWORK / "C" / "agg"
SPREAD_MAX = 0.05            # R-G2 (D-10)
TOL_ID, TOL_G3 = 1e-6, 1e-9  # R-G1
LOW_FLAG = 0.5               # R-5
VERSION = "d1x-r1"
GEO_NAME = {1: "ref_dipole.xyz", 2: "ref_dipolarophile.xyz"}
CR2_SHA = "7e5882bce4d47dcd8164b61320a390530463bfa14731029c122d7f09920b6755"     # spec 1-2


def dataset_dir():
    """$XS/d1 (spec 2-1); before the run tree exists (self-test) the S0 / probe extraction of the same branch."""
    for d in (C.D1DATA, C.XWORK / "s0_dataset" / "D1_build" / "dataset", C.X / "probe" / "ds" / "D1_build" / "dataset"):
        if (d / "labels_d1_cr2.json").is_file():
            if C.sha256(d / "labels_d1_cr2.json") != CR2_SHA:
                raise SystemExit(f"STOP: {d}/labels_d1_cr2.json sha256 differs from spec 1-2")
            return d
    raise SystemExit("D1 dataset not extracted")


def d1_table():
    """{key: dict(e_eh, n, spread_kcal, src, src_job, ref_xyz)} over the D1 cr2 rows."""
    ds = dataset_dir()
    cr2 = json.load(open(ds / "labels_d1_cr2.json"))
    vidx = pd.read_csv(ds / "cr2_V_refs" / "index.csv")
    vfile = dict(zip(vidx.key, vidx.file))
    vals = defaultdict(list)
    for r in cr2:
        cr = r["cr"]
        for k in (1, 2):
            vals[cr[f"key{k}"]].append((float(r[RQ.REF_E[k]]), r["job_id"], k, r))
    tab = {}
    for key, v in vals.items():
        v.sort(key=lambda t: (t[0], t[1]))
        e, job, k, r = v[0]
        cr = r["cr"]
        if f"frag{k}" in (cr.get("changed") or []):
            s = str(cr.get(f"src{k}"))
            if s.startswith("V"):
                f = vfile.get(key)
                src, sjob, xyz = f"D1cr2:V:{Path(f).stem}", None, f"cr2_V_refs/{f}"
            else:
                sjob = cr.get(f"src{k}_job")
                src, xyz = f"D1cr2:{sjob}", f"geometries/{sjob}/{GEO_NAME[k]}"
        else:
            sjob = job
            src, xyz = f"D1cr2:{job}", f"geometries/{job}/{GEO_NAME[k]}"
        es = [t[0] for t in v]
        tab[key] = dict(e_eh=e, n=len(v), spread_kcal=(max(es) - min(es)) * KCAL, src=src, src_job=sjob, ref_xyz=xyz,
                        min_row=job)
    return tab, cr2


def keys_for(rows, jobs_dir, mapped):
    RQ.DP.D1_JOBS = Path(jobs_dir)
    K, graphs, geoms, errs = RQ.molecule_keys(rows, None, mapped, stereo3d=False)
    return K, graphs, errs


def cmd_selftest():
    """keys of D1 rows recomputed here == the cr2 keys (same function, same RDKit) — proves the call is right."""
    tab, cr2 = d1_table()
    ds = dataset_dir()
    lab = {r["job_id"]: r for r in json.load(open(ds / "labels_d1.json"))}
    man = pd.read_csv(ds / "d1_manifest.csv", keep_default_na=False, dtype=str).set_index("job_id")
    rng = random.Random(C.SEED)
    pick = rng.sample(sorted(r["job_id"] for r in cr2), 60)
    by = {r["job_id"]: r for r in cr2}
    rows = [lab[j] for j in pick]
    d1_jobs = Path("/gpfs/tmp_cpu2/yeseo1ee/d1_pair/d1_jobs")
    K, _, errs = keys_for(rows, d1_jobs, {j: man.at[j, "mapped_smiles"] for j in pick})
    kk = {(j, int(f)): k for j, f, k in zip(K.job_id, K.frag, K.key)}
    bad = [(j, k, kk.get((j, k)), by[j]["cr"][f"key{k}"]) for j in pick for k in (1, 2) if kk.get((j, k)) != by[j]["cr"][f"key{k}"]]
    spread = max(v["spread_kcal"] for v in tab.values())
    out = dict(n_rows=len(pick), n_key_mismatch=len(bad), mismatch=bad[:20], errors=errs[:20], n_keys_d1=len(tab),
               max_spread_kcal_all_d1_keys=spread, n_keys_spread_gt_005=sum(v["spread_kcal"] > SPREAD_MAX for v in tab.values()),
               env=RQ.env_info(), ok=not bad and not errs)
    C.write_json(C.RES / "R_selftest.json", out)
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["ok"] else 1


def cmd_run():
    t0 = time.time()
    R_DIR.mkdir(parents=True, exist_ok=True)
    tab, _ = d1_table()
    rows = json.load(open(AGG / "labels_d1.json"))                    # D1X ok rows (D1 aggregate_run --final)
    man = pd.read_csv(C.XRUN / "d1x_manifest.csv", keep_default_na=False, dtype=str).set_index("job_id")
    K, _, errs = keys_for(rows, C.XS / "jobs", {r["job_id"]: man.at[r["job_id"], "mapped_smiles"] for r in rows})
    if errs:
        C.write_json(C.RES / "R_report.json", dict(stop=True, why="R-1 key errors", errors=errs[:50]))
        print("STOP R-1:", errs[:5])
        return 3
    kk = {(j, int(f)): k for j, f, k in zip(K.job_id, K.frag, K.key)}
    new_rows, table, low = [], [], []
    for row in rows:
        j = row["job_id"]
        rel, cr = {}, dict(tag="d1x", version=VERSION, changed=[], key1=kk[(j, 1)], key2=kk[(j, 2)])
        for k in (1, 2):
            key = kk[(j, k)]
            own = float(row[RQ.REF_E[k]])
            d = tab.get(key)
            rec = dict(job_id=j, frag=k, key=key, e_own_eh=own, in_d1=d is not None)
            if d is None:
                cr.update({f"src{k}": "own", f"ref{k}_xyz": str(C.XS / "jobs" / j / GEO_NAME[k])})
                rec.update(src="own", e_new_eh=own, dref_kcal=0.0, own_minus_emin_kcal=None)
            else:
                rel[k] = d["e_eh"]
                cr["changed"].append(f"frag{k}")
                cr.update({f"src{k}": d["src"], f"src{k}_job": d["src_job"], f"ref{k}_xyz": d["ref_xyz"],
                           f"e_frag{k}_rel_orig_eh": own, f"dref{k}_kcal": (own - d["e_eh"]) * KCAL,
                           f"d1_n{k}": d["n"], f"d1_spread{k}_kcal": d["spread_kcal"]})
                rec.update(src=d["src"], e_new_eh=d["e_eh"], dref_kcal=(own - d["e_eh"]) * KCAL,
                           own_minus_emin_kcal=(own - d["e_eh"]) * KCAL, d1_n=d["n"], d1_spread_kcal=d["spread_kcal"],
                           ref_xyz=d["ref_xyz"])
                if (own - d["e_eh"]) * KCAL < -LOW_FLAG:
                    low.append(dict(job_id=j, frag=k, key=key, own_minus_emin_kcal=(own - d["e_eh"]) * KCAL))
            table.append(rec)
        new = dict(row)
        if rel:
            r2 = RQ.assemble(row, rel)
            cr["orig"] = {x: row[x] for x in RQ.CHANGED_KEYS}
            for x in RQ.CHANGED_KEYS:
                new[x] = r2[x]
        new["cr"] = cr
        new_rows.append(new)
    text, rt = RQ.json_roundtrip(new_rows)
    # gates
    g1 = max(abs(float(n["identity_residual_kcal"])) for n in rt)
    g3 = max(abs(float(n["channel_closure_residual_kcal"]) - float(o["channel_closure_residual_kcal"])) for n, o in zip(rt, rows))
    ch = max(abs(float(n[x]) - float(o[x])) for n, o in zip(rt, rows) for x in RQ.EDA7)
    used = sorted({kk[(r["job_id"], k)] for r in rows for k in (1, 2)} & set(tab))
    spread_bad = [dict(key=u, spread_kcal=tab[u]["spread_kcal"], n=tab[u]["n"]) for u in used if tab[u]["spread_kcal"] > SPREAD_MAX]
    T = pd.DataFrame(table)
    G = {"R-G1": dict(ok=g1 <= TOL_ID and g3 <= TOL_G3 and ch == 0.0, max_identity_residual_kcal=g1,
                      max_g3_change_kcal=g3, max_channel_change=ch, tol_identity=TOL_ID, tol_g3=TOL_G3),
         "R-G2": dict(ok=not spread_bad, n_keys_used=len(used), n_bad=len(spread_bad), bad=spread_bad[:30], tol_kcal=SPREAD_MAX,
                      note="DECISIONS D-10")}
    d = T[T.in_d1]
    rep = dict(gates=G, all_pass=all(g["ok"] for g in G.values()), n_rows=len(rows), n_fragments=len(T),
               n_fragments_in_d1=int(T.in_d1.sum()), frac_in_d1=float(T.in_d1.mean()) if len(T) else None,
               by_frag={k: dict(in_d1=int(T[T.frag == k].in_d1.sum()), own=int((~T[T.frag == k].in_d1).sum())) for k in (1, 2)},
               rows_both_in_d1=int(sum(all(kk[(r["job_id"], k)] in tab for k in (1, 2)) for r in rows)),
               own_minus_emin_kcal=RQ._q(d.own_minus_emin_kcal.astype(float)) if len(d) else {},
               own_lower_than_emin_by_gt_0_5=low, n_low=len(low),
               dref_abs_gt_0_05=int((d.dref_kcal.abs() > 0.05).sum()) if len(d) else 0,
               env=RQ.env_info(), version=VERSION, wall_s=round(time.time() - t0, 1))
    C.write_atomic(R_DIR / "labels_d1x_cr.json", text)
    C.write_atomic(C.RES / "R_refs.csv", lambda p: T.to_csv(p, index=False))
    rep["sha256"] = {"labels_d1x_cr.json": C.sha256(R_DIR / "labels_d1x_cr.json"), "R_refs.csv": C.sha256(C.RES / "R_refs.csv"),
                     "input_agg_labels": C.sha256(AGG / "labels_d1.json")}
    C.write_json(C.RES / "R_report.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("own_lower_than_emin_by_gt_0_5",)}, indent=1, default=str))
    return 0 if rep["all_pass"] else 3


if __name__ == "__main__":
    sys.exit({"selftest": cmd_selftest, "run": cmd_run}[sys.argv[1] if len(sys.argv) > 1 else "run"]())
