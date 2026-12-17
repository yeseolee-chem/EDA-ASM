#!/usr/bin/env python3
"""f1_x.py — D1XG2 F-1 (docs/specs/D1XG2.md 8, route X-1): can this F/T path reproduce the model's tokens?

    python f1_x.py prep       # reactot: 5 D1 reactions -> $XG/tokcheck/{g2lf_final,labels_lf.json,input_meta_lf.csv,prof_empty}
    python f1_x.py compare    # reactot: tokens of the tokcheck run vs pairgnn-share T_manifest sha256 and vs the D1-G2R
                              #          tokens (array by array) -> results/F1_check.json; exit 3 = STOP

Choice (spec 8 F-1): per dipole the smallest D1 rxn_id that has a D1-G2R .done label-free folder and a row in
$PGS/upstream_data/dataset/T_manifest.csv (the model's tokens = D1-G2R fu2-tokens-3-lf; checked row by row against
analysis/g2r/results/lf/fu2_lf/T_manifest.csv). Inputs are copied from $G2R/lf (read only): the 5 g2lf_final folders,
their 5 labels_lf.json records (14 DFT keys already NaN in that file) and input_meta_lf.csv rows; prof_empty is empty.
Outputs of the run: $XG/tokcheck (DEP_SCRATCH) and analysis/d1x/g2/results/tokcheck (DEP_RESULTS).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l_x as L  # noqa: E402

XG, RES, C, G2R = L.XG, L.RES, L.C, L.G2R
TC = XG / "tokcheck"
PGS = XG / "pairgnn-share"
PGS_COMMIT = "84e9ce4"
PGS_T = PGS / "upstream_data" / "dataset" / "T_manifest.csv"
G2R_T = Path("/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-g2r/analysis/g2r/results/lf/fu2_lf/T_manifest.csv")
KEYS = ("Z", "bin", "num", "pos", "edges", "etype", "glob")
TOL_FLOAT = 1e-6


def tman(p):
    with open(p, newline="") as f:
        return {int(r["rxn_id"]): r for r in csv.DictReader(f)}


def cmd_prep():
    import pandas as pd
    pg, gr = tman(PGS_T), tman(G2R_T)
    same = [r for r in pg if r in gr and pg[r]["sha256"] == gr[r]["sha256"]]
    man = pd.read_csv(C.D1_MANIFEST, usecols=["job_id", "meta_rxn_id", "dipole"], dtype=str)
    dip = dict(zip(man.meta_rxn_id.astype(int), man.dipole))
    pick = {}
    for r in sorted(pg):
        d = dip.get(r)
        if d and d not in pick and (G2R / "lf" / "g2lf_final" / str(r) / ".done").is_file():
            pick[d] = r
    if len(pick) != 5:
        raise SystemExit(f"STOP: picked {pick}")
    rids = sorted(pick.values())
    lab = [d for d in json.loads((G2R / "lf" / "labels_lf.json").read_text()) if int(d["rxn_id"]) in set(rids)]
    meta = pd.read_csv(G2R / "lf" / "input_meta_lf.csv", dtype={"A_idx": str})
    meta = meta[meta.rxn_id.astype(int).isin(rids)]
    if len(lab) != 5 or len(meta) != 5:
        raise SystemExit(f"STOP: labels {len(lab)} / meta {len(meta)} rows for {rids}")
    for d in lab:                                              # the lf records carry NaN DFT keys already
        for k, v in d.items():
            if isinstance(v, float) and not math.isnan(v) and k.endswith(("_eh", "_kcal", "_dft")):
                raise SystemExit(f"STOP: {k} of {d['rxn_id']} is not NaN in labels_lf.json")
    for r in rids:
        dst = L.guard(TC / "g2lf_final" / str(r))
        if not dst.exists():
            shutil.copytree(G2R / "lf" / "g2lf_final" / str(r), dst, symlinks=True)
    L.guard(TC / "labels_lf.json").write_text(json.dumps(lab))
    meta.to_csv(L.guard(TC / "input_meta_lf.csv"), index=False)
    pe = L.guard(TC / "prof_empty")
    pe.mkdir(parents=True, exist_ok=True)
    rep = dict(written=time.strftime("%F %T"), pick=pick, rids=rids, pgs_commit=PGS_COMMIT,
               pgs_T_manifest_sha256=L.sha(PGS_T), g2r_T_manifest=str(G2R_T), g2r_T_manifest_sha256=L.sha(G2R_T),
               n_pgs=len(pg), n_g2r=len(gr), n_pgs_rows_equal_g2r=len(same),
               lineage="pairgnn-share T_manifest rows = D1-G2R fu2-tokens-3-lf rows" if len(same) == len(pg) else "MIXED",
               inputs={str(TC / f): L.sha(TC / f) for f in ("labels_lf.json", "input_meta_lf.csv")})
    L.write_json(RES / "F1_prep.json", rep)
    print(json.dumps(rep, indent=1))
    return 0


def cmd_compare():
    import numpy as np
    prep = json.loads((RES / "F1_prep.json").read_text())
    pg = tman(PGS_T)
    rows, ok_sha, ok_arr = [], True, True
    for r in prep["rids"]:
        mine = TC / "fu2_lf" / "tokens" / f"{r}.npz"
        ref = G2R / "lf" / "fu2_lf" / "tokens" / f"{r}.npz"
        rec = dict(rxn_id=r, exists=mine.is_file())
        if mine.is_file():
            rec["sha256"] = L.sha(mine)
            rec["sha_equal_pairgnn"] = rec["sha256"] == pg[r]["sha256"]
            a, b = np.load(mine, allow_pickle=False), np.load(ref, allow_pickle=False)
            diff = {}
            for k in KEYS:
                x, y = a[k], b[k]
                if x.shape != y.shape:
                    diff[k] = f"shape {x.shape} vs {y.shape}"
                elif x.dtype.kind in "iub":
                    diff[k] = int(np.abs(x.astype(np.int64) - y.astype(np.int64)).max()) if x.size else 0
                else:
                    diff[k] = float(np.nanmax(np.abs(x - y))) if x.size else 0.0
            rec["max_abs_diff"] = diff
            rec["arrays_equal"] = all(v == 0 for v in diff.values())
        ok_sha &= bool(rec.get("sha_equal_pairgnn"))
        ok_arr &= bool(rec.get("arrays_equal"))
        rows.append(rec)
    ok_tol = all(r.get("exists") and all((isinstance(v, int) and v == 0) or (isinstance(v, float) and v <= TOL_FLOAT)
                                         for v in r["max_abs_diff"].values()) for r in rows)
    rep = dict(spec="docs/specs/D1XG2.md 8 F-1 (route X-1)", written=time.strftime("%F %T"), rows=rows,
               all_sha256_equal=ok_sha, all_arrays_equal=ok_arr, arrays_within_tol=ok_tol, tol_float=TOL_FLOAT,
               rule="pass = sha256 equal, or every array equal (integers exactly, floats <= 1e-6 = the D1-G2R T-R "
                    "tolerance) (decision X-4: a recomputed X182 value can differ in the last bits, which changes the "
                    "file sha256 without changing the token beyond 1e-6)",
               stop=not (ok_sha or ok_tol))
    L.write_json(RES / "F1_check.json", rep)
    print(json.dumps(rep, indent=1))
    return 3 if rep["stop"] else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["prep"]:
        sys.exit(cmd_prep())
    if a == ["compare"]:
        sys.exit(cmd_compare())
    raise SystemExit(__doc__)
