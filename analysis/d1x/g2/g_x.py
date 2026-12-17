#!/usr/bin/env python3
"""g_x.py — D1XG2 Phases S and G report (docs/specs/D1XG2.md 6-7, route X-1). reactot env (analysis/d1x/jobs/py.slurm).

    python g_x.py smoke      # S checks on the smoke reactions -> results/S_report.json (exit 3 = STOP)
    python g_x.py report     # results/G_status.csv, results/G_report.json over all targets

Status per target = marker of $XG/g2lf_final/<meta_rxn_id>/ ('.done' -> ok, '.fail_<reason>' -> fail, none -> not_run).
S checks: (1) result.json keys = the keys of a D1-G2R label-free result.json ($G2R/lf/g2lf_final/1000001/result.json);
(2) every ORCA input of the reaction ($XG/jobs/<job_id>/inputs.tar.gz and g2lf_final/<rid>/work/ts.inp) starts with a
'!' line containing XTB2 and ALPB(water) and none of the DFT words below; (3) report only: element order of the G2
ts.xyz vs the D1X DFT ts.xyz ($XS/jobs/<job_id>/ts.xyz; a geometry file, no energy is read).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import tarfile  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l_x as L  # noqa: E402

XG, RES, C = L.XG, L.RES, L.C
FIN, JOBS = XG / "g2lf_final", XG / "jobs"
REF_RESULT = L.G2R / "lf" / "g2lf_final" / "1000001" / "result.json"
DFT_WORDS = re.compile(r"B3LYP|PBE|M06|wB97|TPSS|BP86|def2|6-31|cc-pV|RIJCOSX|RI-|D3BJ|D4|CPCM|SMD|COSX|HF\b", re.I)
D1G2_BY_DIPOLE = {"azide": 0.970, "azomethine ylide": 0.871, "carbonyl ylide": 0.897, "nitrile oxide": 0.912,
                  "nitrone": 0.974}                             # analysis/d1_g2/results/G_report.json by_dipole (spec 7)


def targets():
    with open(RES / "targets_g2.csv", newline="") as f:
        return list(csv.DictReader(f))


def marker(d):
    if (d / ".done").is_file():
        return ".done"
    f = sorted(p.name for p in d.glob(".fail_*")) if d.is_dir() else []
    return f[0] if f else None


def read_elems(p):
    lines = Path(p).read_text().splitlines()
    n = int(lines[0].split()[0])
    return [ln.split()[0] for ln in lines[2:2 + n]]


def orca_inputs(t, xtb=None):
    """[(name, first '!' line, full text)] of every ORCA input kept for the reaction. A .inp without any '!' keyword
    line is an xtb detailed input ($constrain / $scan of the reference scans, e.g. ref/scan_0/scan.inp), not an ORCA
    input: it goes to xtb (list) instead, with its DFT-word check."""
    out = []
    tgz = JOBS / t["job_id"] / "inputs.tar.gz"
    if tgz.is_file():
        with tarfile.open(tgz) as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".inp"):
                    txt = tf.extractfile(m).read().decode(errors="replace")
                    first = next((ln for ln in txt.splitlines() if ln.strip().startswith("!")), "")
                    if not first and xtb is not None:
                        xtb.append(dict(job_id=t["job_id"], file=m.name, xtb_blocks="$" in txt,
                                        dft_words=bool(DFT_WORDS.search(txt))))
                        continue
                    out.append((m.name, first, txt))
    w = FIN / t["meta_rxn_id"] / "work" / "ts.inp"
    if w.is_file():
        txt = w.read_text()
        out.append(("g2lf_final/work/ts.inp", next((ln for ln in txt.splitlines() if ln.strip().startswith("!")), ""), txt))
    return out


def method_ok(first, txt):
    kw = " ".join(ln for ln in txt.splitlines() if ln.strip().startswith("!"))
    blocks = [ln.strip().lower() for ln in txt.splitlines() if ln.strip().startswith("%")]
    return ("XTB2" in first and "ALPB(water)" in first and not DFT_WORDS.search(kw)
            and not any(b.startswith(("%cpcm", "%solvator")) for b in blocks))


def row_status(t):
    d = FIN / t["meta_rxn_id"]
    mk = marker(d)
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").is_file() else {}
    dt = JOBS / t["job_id"] / "deploy_times.json"
    times = json.loads(dt.read_text()) if dt.is_file() else {}
    core = sum((times.get("core_h") or {}).values()) if times else None
    st = "ok" if mk == ".done" else ("fail" if mk else "not_run")
    reason = "" if st != "fail" else ";".join(res.get("fail_reasons") or [mk[len(".fail_"):]])
    return dict(meta_rxn_id=t["meta_rxn_id"], job_id=t["job_id"], dipole=t["dipole"], skeleton=t["skeleton"],
                g2_status=st, reason=reason, remapped=res.get("remapped", ""), core_h_total=core,
                n_imag=res.get("n_imag", ""), imag_mode_forming_share=res.get("imag_mode_forming_share", ""))


def cmd_smoke():
    ids = [r["job_id"] for r in csv.DictReader(open(L.INP / "smoke_ids.csv"))]
    T = [t for t in targets() if t["job_id"] in set(ids)]
    ref_keys = sorted(json.loads(REF_RESULT.read_text()))
    rows, inp_bad, keys_bad, elem, xtb_inp = [], [], [], [], []
    for t in T:
        s = row_status(t)
        rows.append(s)
        d = FIN / t["meta_rxn_id"]
        if s["g2_status"] != "ok":                         # a failed final folder has the shorter failure result.json
            pass
        elif (d / "result.json").is_file():
            k = sorted(json.loads((d / "result.json").read_text()))
            if k != ref_keys:
                keys_bad.append(dict(job_id=t["job_id"], missing=sorted(set(ref_keys) - set(k)), extra=sorted(set(k) - set(ref_keys))))
        else:
            keys_bad.append(dict(job_id=t["job_id"], missing="no result.json"))
        ins = orca_inputs(t, xtb_inp)
        for name, first, txt in ins:
            if not method_ok(first, txt):
                inp_bad.append(dict(job_id=t["job_id"], file=name, first=first))
        if s["g2_status"] == "ok":
            dft = C.XS / "jobs" / t["job_id"] / "ts.xyz"
            g2e = read_elems(d / "ts.xyz")
            de = read_elems(dft) if dft.is_file() else None
            elem.append(dict(job_id=t["job_id"], n_inputs=len(ins), same_element_order=(de == g2e) if de else None))
    reasons = Counter(r["reason"].split(";")[0] for r in rows if r["g2_status"] == "fail")
    stop = []
    if any(v >= 3 for v in reasons.values()):
        stop.append(f"same-reason failures >= 3: {dict(reasons)}")
    if inp_bad:
        stop.append(f"ORCA inputs with a method other than XTB2 ALPB(water): {len(inp_bad)}")
    xtb_bad = [x for x in xtb_inp if x["dft_words"] or not x["xtb_blocks"]]
    if xtb_bad:
        stop.append(f"non-ORCA .inp files that are not plain xtb detailed inputs: {len(xtb_bad)}")
    rep = dict(spec="docs/specs/D1XG2.md 6 (route X-1)", written=time.strftime("%F %T"), rows=rows,
               result_keys_ref=str(REF_RESULT), result_keys_bad=keys_bad, result_keys_rule="ok rows only",
               orca_inputs_bad=inp_bad, n_orca_inputs=sum(len(orca_inputs(t)) for t in T),
               xtb_detailed_inputs=xtb_inp, xtb_inputs_bad=xtb_bad, element_order_vs_dft=elem,
               fail_reasons=dict(reasons), stop=stop, all_pass=not stop and not keys_bad)
    L.write_json(RES / "S_report.json", rep)
    print(json.dumps(rep, indent=1, default=str))
    return 3 if stop else 0


def cmd_report():
    T = targets()
    rows = [row_status(t) for t in T]
    cols = ["meta_rxn_id", "job_id", "dipole", "skeleton", "g2_status", "reason", "remapped", "core_h_total", "n_imag",
            "imag_mode_forming_share"]
    L.write_csv(RES / "G_status.csv", rows, cols)
    by_d, by_ds = {}, {}
    for d in C.DIPOLE_INDEX:
        s = [r for r in rows if r["dipole"] == d]
        n_ok = sum(r["g2_status"] == "ok" for r in s)
        fin = sum(r["g2_status"] != "not_run" for r in s)
        by_d[d] = dict(n=len(s), ok=n_ok, fail=fin - n_ok, not_run=len(s) - fin, ok_frac=round(n_ok / fin, 3) if fin else None,
                       d1g2_ok_frac=D1G2_BY_DIPOLE[d])
        for sk in sorted({r["skeleton"] for r in s}):
            ss = [r for r in s if r["skeleton"] == sk]
            by_ds[f"{d}/{sk}"] = dict(n=len(ss), ok=sum(r["g2_status"] == "ok" for r in ss),
                                      fail=sum(r["g2_status"] == "fail" for r in ss))
    core = [float(r["core_h_total"]) for r in rows if r["core_h_total"] not in (None, "")]
    tpl = XG / "ts_templates"
    rep = dict(spec="docs/specs/D1XG2.md 7 (route X-1)", written=time.strftime("%F %T"), n_targets=len(rows),
               status=dict(Counter(r["g2_status"] for r in rows)), by_dipole=by_d, by_dipole_skeleton=by_ds,
               fail_reasons=dict(Counter(r["reason"].split(";")[0] for r in rows if r["g2_status"] == "fail").most_common()),
               remapped=dict(Counter(str(r["remapped"]) for r in rows if r["g2_status"] == "ok")),
               core_h=dict(n=len(core), total=round(sum(core), 2), mean=round(sum(core) / len(core), 3) if core else None,
                           median=round(sorted(core)[len(core) // 2], 3) if core else None),
               ts_templates=dict(path=str(tpl), n_files=sum(1 for p in tpl.rglob("*") if p.is_file()) if tpl.is_dir() else 0),
               d1g2_reference="analysis/d1_g2/results/G_report.json by_dipole (D1G2 finalize incl. label remap; route X-1 "
                              "uses finalize_lf, which has no remap / order failure)",
               complete=all(r["g2_status"] != "not_run" for r in rows))
    L.write_json(RES / "G_report.json", rep)
    print(json.dumps(rep, indent=1, default=str))
    return 0 if rep["complete"] else 2


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["smoke"]:
        sys.exit(cmd_smoke())
    if a == ["report"]:
        sys.exit(cmd_report())
    raise SystemExit(__doc__)
