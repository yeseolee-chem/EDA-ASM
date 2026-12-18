#!/usr/bin/env python3
"""g_add.py — D1XS Phase G (docs/specs/D1XS.md 6) for the ok rows finished after 12-17 11:21, run decision G-a.

    python g_add.py prep     # reactot: new G2 .done rows -> $XGA (= $XG/add1) root, G-1 check -> results/G_add.json
    python g_add.py check    # reactot: after m_x / F / T on $XGA: tokens of the new rows, G-1 again,
                             #          results/T_manifest_all.csv (old D1XG2 rows + new rows) -> results/G_add.json

Why a separate root (G-a): the D1XG2 F/T commands cannot be re-issued on $XG as they are. feat_lf.py stops when the slice
record of $XG/F was made for another selection (234 -> 236 .done), and a fresh $XG/F would recompute X182 for the 234 old
reactions, whose last bits can differ (D1XG2 F-1 / X-4: glob 6.3e-10) and change token sha256s that G-1 must keep. The
tokcheck run of D1XG2 F-1 already built tokens on a separate root (copied g2lf_final folders) with byte-identical results.
So the new reactions get their own root with the same code, environment and gates:
  $XGA/g2lf_final/<rid>   copy of $XG/g2lf_final/<rid> (G2 of the unchanged g2_deploy pool run on $XG)
  $XGA/jobs/<job_id>      copy of $XG/jobs/<job_id> (m_x reads ts_result.json / ref_result.json there)
  $XGA/inputs/d1x_g2_manifest.csv   copy of $XG/inputs/d1x_g2_manifest.csv (l_x output, 269 targets)
  $XGA/prof_empty         empty folder
  m_x.py run (DEP_SCRATCH=$XGA) -> labels_lf.json, input_meta_lf.csv; feat_lf / tokens_lf (gx.slurm, DEP_SCRATCH=$XGA,
  DEP_X182_LF=$XGA/X182_d1x_g2_add.parquet, DEP_FU2_LF=$XGA/fu2) -> $XGA/fu2/tokens/<rid>.npz
Nothing under $XG/{F,fu2,X182_d1x_g2.parquet,labels_lf.json,input_meta_lf.csv} is written.
G-1: $XG/fu2/tokens listing sha256 ('<name> <sha256>\\n' lines, names sorted) = analysis/d1x/g2/results/artifacts.json
and every file sha256 = analysis/d1x/g2/results/fu2_lf/T_manifest.csv. Exit 3 = STOP. No D1X label value is read.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent                      # analysis/d1x/surrogate
G2D = HERE.parent / "g2"
RES = HERE / "results"
XG = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/g2")
XGA = XG / "add1"
TOK_OLD = XG / "fu2" / "tokens"
ART = G2D / "results" / "artifacts.json"
TMAN_OLD = G2D / "results" / "fu2_lf" / "T_manifest.csv"
TARGETS = G2D / "results" / "targets_g2.csv"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def guard(p):
    q = Path(p).resolve() if Path(p).exists() else Path(p).absolute()
    for r in (XGA, RES):
        if q == r or r in q.parents:
            return Path(p)
    raise SystemExit(f"STOP: write outside {XGA} / {RES}: {q}")


def g1():
    art = json.loads(ART.read_text())["tokens"]
    tm = {r["rxn_id"]: r for r in rows(TMAN_OLD)}
    names = sorted(p.name for p in TOK_OLD.glob("*.npz"))
    lines = [f"{n} {sha(TOK_OLD / n)}" for n in names]
    listing = hashlib.sha256("".join(l + "\n" for l in lines).encode()).hexdigest()
    per = {n.split()[0][:-4]: n.split()[1] for n in lines}
    bad = sorted(r for r in tm if per.get(r) != tm[r]["sha256"])
    extra = sorted(set(per) - set(tm))
    ok = listing == art["listing_sha256"] and len(names) == art["n_npz"] and not bad and not extra
    return dict(n_npz=len(names), listing_sha256=listing, listing_sha256_ref=art["listing_sha256"],
                n_T_manifest=len(tm), sha_mismatch=bad[:20], n_sha_mismatch=len(bad), extra=extra[:20], pass_=ok)


def write_json(p, obj):
    p = guard(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(p)


def cmd_prep():
    T = rows(TARGETS)
    old = {r["rxn_id"] for r in rows(TMAN_OLD)}
    new_t = [r for r in T if r["meta_rxn_id"] not in old]
    st = []
    for r in new_t:
        d = XG / "g2lf_final" / r["meta_rxn_id"]
        fails = sorted(p.name for p in d.glob(".fail_*")) if d.is_dir() else []
        st.append(dict(job_id=r["job_id"], meta_rxn_id=r["meta_rxn_id"], dipole=r["dipole"],
                       g2=("done" if (d / ".done").is_file() else (fails[0] if fails else "not_run"))))
    not_run = [s for s in st if s["g2"] == "not_run"]
    new = [s for s in st if s["g2"] == "done"]
    for s in new:
        for src, dst in ((XG / "g2lf_final" / s["meta_rxn_id"], XGA / "g2lf_final" / s["meta_rxn_id"]),
                         (XG / "jobs" / s["job_id"], XGA / "jobs" / s["job_id"])):
            guard(dst)
            if not dst.exists():
                shutil.copytree(src, dst, symlinks=True)
    if new:
        guard(XGA / "inputs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(XG / "inputs" / "d1x_g2_manifest.csv", guard(XGA / "inputs" / "d1x_g2_manifest.csv"))
        guard(XGA / "prof_empty").mkdir(parents=True, exist_ok=True)
        if any((XGA / "prof_empty").iterdir()):
            raise SystemExit(f"STOP: {XGA / 'prof_empty'} is not empty")
    chk = g1()
    rep = dict(spec="docs/specs/D1XS.md 6 (run decision G-a)", written=time.strftime("%F %T"),
               n_targets=len(T), n_old_tokens=len(old), new_targets=st, n_new_done=len(new), n_not_run=len(not_run),
               root=str(XGA), G1=chk, label_values_read=False)
    write_json(RES / "G_add.json", rep)
    print(json.dumps(rep, indent=1, default=str))
    if not chk["pass_"]:
        print("STOP: G-1 (old token sha256 changed)")
        return 3
    if not_run:
        print(f"STOP: G2 not run for {[s['job_id'] for s in not_run]}")
        return 3
    return 0


def cmd_check():
    rep = json.loads((RES / "G_add.json").read_text())
    new = [s for s in rep["new_targets"] if s["g2"] == "done"]
    add_res = RES / "g_add" / "fu2_lf" / "T_manifest.csv"           # tokens_lf FU2_RES = DEP_RESULTS/fu2_lf
    tm_new = {r["rxn_id"]: r for r in rows(add_res)} if add_res.is_file() else {}
    tok = {}
    for s in new:
        p = XGA / "fu2" / "tokens" / f"{s['meta_rxn_id']}.npz"
        tok[s["meta_rxn_id"]] = dict(exists=p.is_file(), sha256=sha(p) if p.is_file() else None,
                                     manifest_sha256=(tm_new.get(s["meta_rxn_id"]) or {}).get("sha256"))
    missing = sorted(r for r, v in tok.items() if not v["exists"])
    bad = sorted(r for r, v in tok.items() if v["exists"] and v["sha256"] != v["manifest_sha256"])
    chk = g1()
    old_rows = rows(TMAN_OLD)
    cols = list(old_rows[0].keys())
    allr = [dict(r, source="d1xg2") for r in old_rows] + \
           [dict({c: tm_new[r].get(c, "") for c in cols}, source="d1xs_add1") for r in sorted(tm_new) if r in tok]
    out = guard(RES / "T_manifest_all.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols + ["source"], lineterminator="\n")
        w.writeheader()
        w.writerows(allr)
    rep.update(check_written=time.strftime("%F %T"), new_tokens=tok, new_missing=missing, new_sha_mismatch=bad,
               G1_after=chk, T_manifest_all=dict(path=str(out), n=len(allr), sha256=sha(out)))
    write_json(RES / "G_add.json", rep)
    print(json.dumps({k: rep[k] for k in ("n_new_done", "new_tokens", "new_missing", "new_sha_mismatch", "G1_after",
                                          "T_manifest_all")}, indent=1, default=str))
    return 3 if (not chk["pass_"] or bad) else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["prep"]:
        sys.exit(cmd_prep())
    if a == ["check"]:
        sys.exit(cmd_check())
    raise SystemExit(__doc__)
