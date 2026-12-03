#!/usr/bin/env python3
"""replay_check.py — D1X Phase K (docs/specs/D1X.md 6), D1 venv.

    python replay_check.py k1-prep    # pick 2 Nurion-harvested D1 ok rows (R1 + R2 series), seed $XWORK/K1/scratch/jobs/<T>
    (jobs/k1.slurm runs $XRUN/run_task.sh <T> $XRUN/d1_manifest.csv "inputs;sp;label" for both)
    python replay_check.py k1-judge   # 10 labels vs labels_d1.json (<= 0.1 kcal/mol, pilot P2), all gates true
    python replay_check.py k2-judge   # the first interior row ran ts -> label through $XRUN; not 'pipeline';
                                      # autodE OptTS input starts with the SPEC_D1_RUN §5 lines (whitespace ignored)
Results go to results/K_report.json (one entry per check).

K-1 seeds (DECISIONS D-15): ts.xyz / ref_*.xyz / product.xyz from the D1 dataset geometries/<T>/ (spec), the json files
and the .done_ts/.done_stereo/.done_ref markers from the ledger summary tar of the harvest bundle (harvest.py layout).
"""
from __future__ import annotations

import csv
import json
import re
import sys
import tarfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

K1 = C.XWORK / "K1"
LABEL10 = ("d1_kcal", "d2_kcal", "elst_dft", "pauli_dft", "oi_dft", "disp_dft", "cpcm_dft", "cds_dft", "bsse_shift_kcal",
           "barrier_kcal")
TOL = 0.1
PILOT_V1 = ("T00019", "T00879", "T01914", "T01916", "T01165", "T01206", "T02894", "T02935", "T00836", "T10385")
SEED_FILES = ("ts_result.json", "stereo_result.json", "ref_result.json", "r_dipole_autode.xyz", "r_dipolarophile_autode.xyz",
              ".done_ts", ".done_stereo", ".done_ref")
GEO = ("ts.xyz", "ref_dipole.xyz", "ref_dipolarophile.xyz", "product.xyz")
OPTTS_HEAD = ["! OptTS Freq B3LYP RIJCOSX D3BJ def2-SVP def2/J  CPCM(Water)", "%geom", "Calc_Hess true", "Recalc_Hess 30",
              "Trust -0.1", "MaxIter 100", "end", "%cpcm", "smd true", 'SMDsolvent "water"', "end"]     # SPEC_D1_RUN.md:323-335


def report(key, entry):
    p = C.RES / "K_report.json"
    d = C.read_json(p) if p.is_file() else {}
    d[key] = entry
    C.write_json(p, d)


def dataset():
    sys.path.insert(0, str(HERE))
    for d in (C.D1DATA, C.XWORK / "s0_dataset" / "D1_build" / "dataset"):
        if (d / "geometries.tar.gz").is_file():
            return d
    raise SystemExit("D1 dataset not extracted ($XS/d1)")


def k1_pick():
    man = {r["job_id"]: r for r in csv.DictReader(open(C.D1_MANIFEST))}
    lab = {r["job_id"] for r in json.load(open(dataset() / "labels_d1.json"))}
    hv = {}
    with open(C.D1_LEDGER / "harvested.tsv", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["class"] == "ok":
                hv[r["job_id"]] = r["bundle"]
    pick = {}
    for series in ("R1", "R2"):
        c = [j for j in hv if j in lab and j not in PILOT_V1 and man[j]["series"] == series and man[j]["kind"] == "D1"]
        pick[series] = min(c, key=lambda j: (int(man[j]["n_heavy"]), j))
    return pick, hv


def cmd_k1_prep():
    pick, hv = k1_pick()
    ds = dataset()
    tg = tarfile.open(ds / "geometries.tar.gz")
    out = {}
    for series, j in pick.items():
        # D1 pilot code finds the job folder under config 'scratch' (= $XS), so the two D1 rows live in $XS/jobs/<T>
        # (not in d1x_manifest.csv: the D1X queue and aggregate never see them)
        jd = C.XS / "jobs" / j
        jd.mkdir(parents=True, exist_ok=True)
        if (jd / ".done_label").exists():
            out[series] = dict(job_id=j, bundle=hv[j], note="already replayed")
            continue
        for f in jd.glob(".fail_*"):
            f.unlink()
        tar = C.D1_LEDGER / "summary" / f"{hv[j]}.small.tar"
        same = {}
        with tarfile.open(tar) as t:
            names = {m.name: m for m in t.getmembers()}
            for f in SEED_FILES:
                m = names.get(f"jobs/{j}/{f}")
                if m is None:
                    raise SystemExit(f"STOP K-1: {tar} has no jobs/{j}/{f}")
                C.write_atomic(jd / f, t.extractfile(m).read())
            for f in GEO:
                g = tg.extractfile(f"geometries/{j}/{f}").read()
                C.write_atomic(jd / f, g)
                m = names.get(f"jobs/{j}/{f}")
                same[f] = (m is not None and t.extractfile(m).read() == g)
        out[series] = dict(job_id=j, bundle=hv[j], tar=str(tar), tar_sha256=C.sha256(tar), dataset_xyz_equal_ledger=same)
    C.write_json(K1 / "k1_pick.json", out)
    print(json.dumps(out, indent=1))
    print("JOBS", " ".join(v["job_id"] for v in out.values()))
    return 0


def cmd_k1_judge():
    pick = C.read_json(K1 / "k1_pick.json")
    lab = {r["job_id"]: r for r in json.load(open(dataset() / "labels_d1.json"))}
    res, ok = {}, True
    for series, v in pick.items():
        j = v["job_id"]
        p = C.XS / "jobs" / j / "label.json"
        if not p.is_file():
            res[series] = dict(job_id=j, ok=False, why="no label.json (chain did not finish)")
            ok = False
            continue
        L = json.loads(p.read_text())
        d = {c: float(L[c]) - float(lab[j][c]) for c in LABEL10}
        gates = L.get("gates") or {}
        g_ok = bool(gates) and all(bool(x.get("pass")) if isinstance(x, dict) else bool(x) for x in gates.values())
        r_ok = max(abs(x) for x in d.values()) <= TOL and g_ok
        ok &= r_ok
        res[series] = dict(job_id=j, ok=r_ok, max_abs_kcal=max(abs(x) for x in d.values()), diff_kcal=d, gates=gates,
                           status=L.get("status"), tol=TOL)
    entry = dict(ok=ok, rows=res, note="inputs -> sp -> label through $XRUN; TS and references = D1 geometries/<job>/")
    report("K-1", entry)
    print(json.dumps(entry, indent=1, default=str))
    return 0 if ok else 3


def _norm(s):
    return re.sub(r"\s+", " ", s.strip())


def cmd_k2_judge():
    plan = C.read_json(C.XWORK / "S" / "plan.json")
    j = plan["k2_row"]
    jd = C.XS / "jobs" / j
    Q = C.XS / "queue"
    sys.path.insert(0, str(C.XRUN))
    import aggregate_run as AR
    import ledger as LG
    qs = AR.queue_states(Q)
    cls, reason = AR.classify(LG.RowView(jd=jd), qs.get(j))
    head, inp = None, None
    tsp = jd / "ts.tar"
    if tsp.is_file():
        with tarfile.open(tsp) as t:
            cands = sorted(m.name for m in t.getmembers() if m.name.endswith("_optts_orca.inp"))
            if cands:
                inp = cands[0]
                txt = t.extractfile(inp).read().decode(errors="replace")
                lines = [_norm(x) for x in txt.splitlines() if x.strip()]
                head = lines[:len(OPTTS_HEAD)]
    want = [_norm(x) for x in OPTTS_HEAD]
    head_ok = head == want
    ok = cls in AR.FINAL and cls != "pipeline" and head_ok
    entry = dict(ok=ok, job_id=j, qstate=qs.get(j), cls=cls, reason=reason, optts_input=inp, optts_head=head,
                 optts_head_expected=want, optts_head_ok=head_ok)
    report("K-2", entry)
    print(json.dumps(entry, indent=1, default=str))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit({"k1-prep": cmd_k1_prep, "k1-judge": cmd_k1_judge, "k2-judge": cmd_k2_judge}[sys.argv[1]]())
