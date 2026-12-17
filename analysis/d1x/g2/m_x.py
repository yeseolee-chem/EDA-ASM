#!/usr/bin/env python3
"""m_x.py — D1XG2 label-free metadata for the F / T code (route X-1; = analysis/deploy/meta_lf.py Phase M).

    python m_x.py run     # D1 run env (jobs/g2x.slurm: DEP_SCRATCH=$XG, DEP_RESULTS=analysis/d1x/g2/results)
                          # -> $XG/labels_lf.json, $XG/input_meta_lf.csv, results/M_report.json; exit 3 = STOP

One record per .done folder of $XG/g2lf_final, made by meta_lf.make_record (rxn_id = folder = meta_rxn_id, charges 0,
n_f1 = len(A_idx), formed_pairs_ts / A_idx of the G2 run, flag_*, alt_used, the 14 DFT keys = NaN). The only change to
meta_lf.build: ts_result.json / ref_result.json are read from $XG/jobs/<job_id>/ (g2_deploy keep_small copy of the
node-local work folder named in result.json source_dir, which no longer exists) and must still match the sha256 that
finalize_lf recorded. meta_lf.cmd_run itself is not used: its L_report precondition and finalize_lf.load_targets /
load_manifest are locked to the 9,266 D1 targets and the D1 manifest. Manifest = $XG/inputs/d1x_g2_manifest.csv.
No D1X DFT label file is opened.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
XG = Path(os.environ["DEP_SCRATCH"])
os.environ.setdefault("D1G2_SCRATCH", str(XG))            # g2_common (imported by finalize_lf) reads it at import
sys.path.insert(0, str(REPO / "analysis" / "deploy"))
import dep_common as D  # noqa: E402
import meta_lf as ML  # noqa: E402


def cmd_run():
    import pandas as pd
    man = pd.read_csv(XG / "inputs" / "d1x_g2_manifest.csv", keep_default_na=False, dtype=str)
    man = {r["job_id"]: r for r in man.to_dict("records")}
    rids = sorted(int(p.parent.name) for p in D.LF_FINAL.glob("*/.done") if p.parent.name.isdigit())
    recs, meta, charges, prob, cross = [], [], [], [], []
    for rid in rids:
        d = D.LF_FINAL / str(rid)
        try:
            res = json.loads((d / "result.json").read_text())
            job = str(res["job_id"])
            src = XG / "jobs" / job
            sha = res["inputs_sha256"]
            for f in ("ts_result.json", "ref_result.json"):
                if D.sha256(src / f) != sha.get(f):
                    raise ValueError(f"{src / f} != the sha256 finalize_lf recorded")
            tsr = json.loads((src / "ts_result.json").read_text())
            refr = json.loads((src / "ref_result.json").read_text())
            n = int((d / "ts.xyz").read_text().split()[0])
            m = man.get(job)
            if m is None or int(m["meta_rxn_id"]) != int(rid):
                raise ValueError(f"manifest row for {job} missing or meta_rxn_id != {rid}")
            if res.get("status") != "ok" or int(res["rxn_id"]) != int(rid):
                raise ValueError(f"result.json status {res.get('status')} / rxn_id {res.get('rxn_id')}")
            if sorted(int(i) for i in tsr["A_idx"]) != [int(i) for i in res["A_idx"]] or \
                    ML.fp_string(tsr["formed_pairs_ts"]) != ML.fp_string(res["formed_pairs_ts"]):
                raise ValueError("result.json A_idx / formed_pairs_ts != ts_result.json")
            rec = ML.make_record(rid, res, tsr, refr, n, job)
            if not (0 < rec["n_f1"] < n) or any(not (0 <= int(i) < n) for p in res["formed_pairs_ts"] for i in p):
                raise ValueError(f"n_f1 {rec['n_f1']} / pair indices out of range (n_atoms {n})")
        except Exception as e:                                        # noqa: BLE001
            prob.append(dict(rxn_id=int(rid), problem=f"{type(e).__name__}: {e}"))
            continue
        q = dict(rxn_id=int(rid), job_id=job, manifest_charge=int(m["charge"]),
                 dipole_smiles_charge=ML.formal_charge(m["dipole_smiles"]),
                 dipolarophile_smiles_charge=ML.formal_charge(m["dipolarophile_smiles"]),
                 ts_result_charge_dipole=tsr.get("charge_dipole"), ts_result_charge_dipolarophile=tsr.get("charge_dipolarophile"))
        q["nonzero"] = any(v is None or int(v) != 0 for k, v in q.items() if k not in ("rxn_id", "job_id"))
        charges.append(q)
        A = set(int(i) for i in res["A_idx"])
        cross.append(all((int(i) in A) != (int(j) in A) for i, j in res["formed_pairs_ts"]))
        recs.append(rec)
        meta.append(dict(rxn_id=int(rid), A_idx=" ".join(str(int(i)) for i in res["A_idx"])))
    nz = [q for q in charges if q["nonzero"]]
    key_missing = sorted({k for r in recs for k in ML.READ_KEYS if k not in r})
    fmt_bad = [r["rxn_id"] for r in recs if not ML.FP_RE.match(r["formed_pairs_ts"])]
    stop = []
    if nz:
        stop.append(f"{len(nz)} reactions with a reactant charge != 0")
    if prob:
        stop.append(f"{len(prob)} .done folders whose record cannot be built consistently")
    if key_missing or fmt_bad:
        stop.append(f"record keys missing {key_missing} / formed_pairs_ts format bad {len(fmt_bad)}")
    rep = dict(spec="docs/specs/D1XG2.md 8 (route X-1, = DEPLOY_MODEL 4 meta_lf)", lf_root=str(D.LF_FINAL),
               n_done_folders=len(rids), n_records=len(recs), n_problems=len(prob), problems=prob[:50],
               n_charge_nonzero=len(nz), charge_nonzero=nz[:50], read_keys_missing=key_missing,
               n_formed_pairs_ts_format_bad=len(fmt_bad), n_pairs_not_across_partition=sum(not x for x in cross),
               dft_keys_nan=list(ML.DFT_KEYS), manifest=str(XG / "inputs" / "d1x_g2_manifest.csv"),
               manifest_sha256=D.sha256(XG / "inputs" / "d1x_g2_manifest.csv"), written=time.strftime("%F %T"))
    if not stop:
        recs.sort(key=lambda r: r["rxn_id"])
        D.write_json(D.LABELS_LF, recs)
        D.write_csv(D.META_LF, pd.DataFrame(meta, columns=["rxn_id", "A_idx"]).sort_values("rxn_id"))
        back = json.loads(D.LABELS_LF.read_text())
        rep["nan_roundtrip_ok"] = all(isinstance(b[k], float) and math.isnan(b[k]) for b in back for k in ML.DFT_KEYS)
        rep["outputs"] = {str(D.LABELS_LF): D.sha256(D.LABELS_LF), str(D.META_LF): D.sha256(D.META_LF)}
        if not rep["nan_roundtrip_ok"]:
            stop.append("DFT keys do not read back as NaN")
    rep["stop"] = stop
    rep["all_pass"] = not stop
    D.write_json(D.RES / "M_report.json", rep)
    print(json.dumps({k: rep[k] for k in ("n_done_folders", "n_records", "n_problems", "n_charge_nonzero",
                                          "read_keys_missing", "n_pairs_not_across_partition", "all_pass", "stop")}))
    return 3 if stop else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        sys.exit(cmd_run())
    raise SystemExit(__doc__)
