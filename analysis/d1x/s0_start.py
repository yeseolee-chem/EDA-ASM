#!/usr/bin/env python3
"""s0_start.py — D1X start conditions 1-1 .. 1-8 (docs/specs/D1X.md 1) -> results/S0_start.json.

Runs on a compute node in the D1 venv (python 3.9.5; autodE and its extensions must import there).
Deviations recorded in results/DECISIONS.md: D-1 (FIX1 substitute), D-4 (per-file Si), D-5 (S0_REPORT versions),
D-6 (allocation), D-7 (60 GB free instead of 300 GB).
"""
from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

ABL3 = "796a92004932d96ab60cd5f0bb134c3f5bd51f8c"
AUTODE = "e7e71b33d8659fe921c16f877f9c1adddc4f9cff"
DS_SHA = {"labels_d1_cr2.json": "7e5882bce4d47dcd8164b61320a390530463bfa14731029c122d7f09920b6755",
          "labels_d1.json": "1eaa417102e20813beea9ba190ef8140233a4a9b0b1d9a69afac16aeaeb210a7",
          "d1_manifest.csv": "d6abae6446d3fd294db706cebcbc290771f712803033e12695cb5a75bcee06f5",
          "d1_status.csv": "a9df873b5021fb11e0d2bd2b2ba1b012abad9e7981f32b676172ec269cabfcf7",
          "geometries.tar.gz": "a1d07f1f2367c929ddb70593b529a5e1ab0d0af5644e8922c93a1a60650c964f"}
D1RUN_FILES = ["SPEC_D1_RUN.md", "SPEC_D1_FIX1.md", "config_run.yaml", "run_task.sh", "worker.sh", "stereo_check.py",
               "aggregate_run.py", "ENV_REPORT.md"]
SI_FILES = {"analysis/espley_xtb_repro/fragmenter.py": ['"Si": 1.11', '"Si": 14'],
            "analysis/b3lyp_full/build_strategy/graph/fragmenter.py": ['"Si": 1.11', '"Si": 14'],
            "label_true/scripts/_common.py": ['"Si": 1.11']}
IMPORT_FILES = ["analysis/espley_xtb_repro/fragmenter.py", "analysis/b3lyp_full/build_strategy/graph/fragmenter.py",
                "label_true/scripts/_common.py", "label_true/scripts/stage3_parse.py"]
QUOTA_GB, FREE_MIN_GB = 300, 60


def sh(cmd, cwd=None, check=False):
    p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if check and p.returncode:
        raise RuntimeError(f"{cmd}: {p.stderr}")
    return p.stdout.strip()


def git(*a):
    return sh("git -C " + str(C.REPO) + " " + " ".join(a))


def c11():
    # origin/* refs come from a `git fetch origin abl3 d1-dataset d1-ladder` on the login node right before submission
    head = git("rev-parse", "origin/abl3")
    anc = subprocess.run(f"git -C {C.REPO} merge-base --is-ancestor {ABL3} origin/abl3", shell=True).returncode == 0
    base = subprocess.run(f"git -C {C.REPO} merge-base --is-ancestor {ABL3} HEAD", shell=True).returncode == 0
    return dict(ok=bool(anc and base), origin_abl3=head, required=ABL3, worktree_head=git("rev-parse", "HEAD"),
                branch=git("rev-parse", "--abbrev-ref", "HEAD"))


def c12(tmp):
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    sh(f"git -C {C.REPO} archive origin/d1-dataset D1_build/dataset | tar -x -C {tmp}", check=True)
    ds = tmp / "D1_build" / "dataset"
    p = subprocess.run("sha256sum -c SHA256SUMS", shell=True, cwd=ds, capture_output=True, text=True)
    got = {k: C.sha256(ds / k) for k in DS_SHA}
    ok = p.returncode == 0 and all(got[k] == v for k, v in DS_SHA.items())
    return dict(ok=bool(ok), sha256sum_c_rc=p.returncode, n_files_ok=p.stdout.count(": OK"),
                files={k: dict(sha256=got[k], expected=v, ok=got[k] == v) for k, v in DS_SHA.items()},
                dataset_commit=git("rev-parse", "origin/d1-dataset"), d1_manifest_run_tree=C.sha256(C.D1_MANIFEST))


def c13():
    found = {f: (C.D1RUN / f).exists() for f in D1RUN_FILES}
    sub = Path("/gpfs/tmp_cpu2/yeseo1ee/d1/notes/claude_memory/d1-fix1-spec.md")
    found_sub = sub.exists() and (C.D1RUN / "fix1_checks.py").exists()
    status = sh(f"git -C {C.D1RUN} status --short")
    ok = all(v for k, v in found.items() if k != "SPEC_D1_FIX1.md") and (found["SPEC_D1_FIX1.md"] or found_sub)
    return dict(ok=bool(ok), files=found, fix1_substitute=dict(used=not found["SPEC_D1_FIX1.md"], memory_note=str(sub),
                                                               fix1_checks="fix1_checks.py", present=found_sub, decision="D-1"),
                git_head=sh(f"git -C {C.D1RUN} rev-parse HEAD"), dirty_files=[l for l in status.splitlines() if l],
                n_dirty=len(status.splitlines()))


def c14():
    out = dict(python=sys.version.split()[0])
    want = {}
    for line in (C.D1RUN / "S0_REPORT.md").read_text().splitlines()[:20]:
        m = re.match(r"\s+(rdkit|networkx|numpy|pandas|yaml|scipy|autodE)\s+(\S+)", line)
        if m:
            want[m.group(1)] = m.group(2)
    have = {}
    for mod, key in (("rdkit", "rdkit"), ("networkx", "networkx"), ("numpy", "numpy"), ("pandas", "pandas"),
                     ("yaml", "yaml"), ("scipy", "scipy"), ("autode", "autodE")):
        have[key] = importlib.import_module(mod).__version__
    ext = {}
    for m in ("cconf_gen", "ade_dihedrals", "ade_rb_opt"):
        try:
            importlib.import_module(m)
            ext[m] = True
        except Exception as e:  # noqa: BLE001
            ext[m] = f"{type(e).__name__}: {e}"
    env_py = re.search(r"[Pp]ython[^0-9]*(3\.\d+\.\d+)", (C.D1RUN / "ENV_REPORT.md").read_text())
    orca_v = sh("strings /home1/yeseo1ee/orca_6_1_1_avx2/orca | grep -m1 'Program Version'")
    xtb_v = sh(f"{C.D1_ENV}/xtb-6.7.1/bin/xtb --version 2>&1 | grep -m1 -i 'xtb version'")
    ade_head = sh(f"git -C {C.D1_ENV}/autodE rev-parse HEAD")
    ok = (have == {k: want.get(k) for k in have} and all(v is True for v in ext.values()) and "6.1.1" in orca_v
          and "6.7.1" in xtb_v and ade_head == AUTODE and have["autodE"] == "1.4.5"
          and (env_py is None or env_py.group(1) == out["python"]))
    return dict(ok=bool(ok), versions=have, s0_report=want, env_report_python=env_py.group(1) if env_py else None,
                python=out["python"], extensions=ext, orca=orca_v, xtb=xtb_v, autode_head=ade_head, autode_required=AUTODE,
                reference="S0_REPORT.md (UBAI; D-5)")


def c15():
    res, ok = {}, True
    for f, need in SI_FILES.items():
        txt = (C.D1_EDA / f).read_text()
        have = {n: n in txt for n in need}
        ok &= all(have.values())
        res[f] = dict(required=need, present=have)
    shas = {f: C.sha256(C.D1_EDA / f) for f in IMPORT_FILES}
    pilot = {p.name: C.sha256(p) for p in sorted(C.D1_PILOT.glob("*.py"))}
    big = C.D1_EDA / "analysis" / "b3lyp_full" / "build_strategy" / "graph" / "build_inputs_graph.py"
    if big.exists():
        shas[str(big.relative_to(C.D1_EDA))] = C.sha256(big)
    return dict(ok=bool(ok), si=res, import_root=str(C.D1_EDA), import_root_head=sh(f"git -C {C.D1_EDA} rev-parse HEAD"),
                import_root_dirty=sh(f"git -C {C.D1_EDA} status --short").splitlines(), sha256=shas, pilot_sha256=pilot,
                note="D1X imports these files from the D1 import root itself (D-4), so the sha256 equality holds by construction")


def c16():
    blob = sh(f"git -C {C.REPO} cat-file -t origin/d1-ladder:analysis/d1_ladder/refs_q.py")
    wt = C.REPO / "analysis" / "d1_ladder" / "refs_q.py"
    # the code of the copy must equal the branch (git checkout origin/d1-ladder -- analysis/d1_ladder); result files that
    # the abl3 base already had and the branch does not (GEO *_geo.*) stay and are listed
    same = sh(f"git -C {C.REPO} diff --stat origin/d1-ladder -- 'analysis/d1_ladder/*.py'") == ""
    extra = sh(f"git -C {C.REPO} diff --name-only origin/d1-ladder -- analysis/d1_ladder").splitlines()
    qk = C.LAD / "Q_keys.parquet"
    return dict(ok=bool(blob == "blob" and wt.exists() and same and qk.exists()), refs_q_on_branch=blob == "blob",
                worktree_code_equal=same, worktree_extra_files_not_on_branch=extra,
                refs_q_sha256=C.sha256(wt), Q_keys=str(qk), Q_keys_exists=qk.exists(),
                refs_cr2=str(C.LAD / "refs_cr2.parquet"), refs_cr2_exists=(C.LAD / "refs_cr2.parquet").exists())


def c17():
    assoc = sh('sacctmgr -n -P show assoc user="$USER" format=Cluster,Account,User,QOS,GrpTRESMins,MaxTRESMins,MaxJobs,MaxSubmit')
    share = sh("sshare -U -l -P")
    used = sh(f"sacct -X -n -P -u $USER -S 2026-11-01 -o CPUTimeRAW")
    used_h = sum(int(x) for x in used.split() if x.isdigit()) / 3600
    rows = [r.split("|") for r in assoc.splitlines() if r]
    grp = [r[4] for r in rows if len(r) > 5]
    mx = [r[5] for r in rows if len(r) > 5]
    unlimited = all(g == "" for g in grp) and all(m == "" for m in mx)
    return dict(ok=bool(unlimited), assoc=rows, sshare=share.splitlines()[:5], core_h_since_2026_11_01=round(used_h),
                spec_upper_core_h=90000, ubai_estimate_core_h_per_row=[11, 20], decision="D-6 (no GrpTRESMins/MaxTRESMins)")


def du_gb(path):
    out = sh(f"du -s -B1 {path} 2>/dev/null | cut -f1")
    return int(out) / 1e9 if out.isdigit() else float("nan")


def c18():
    def empty(p):
        return (not p.exists()) or (p.is_dir() and not any(p.iterdir()))
    home = du_gb(Path("/home1/yeseo1ee").resolve())
    tmp = du_gb(Path("/gpfs/tmp_cpu2/yeseo1ee"))
    free = QUOTA_GB - home - tmp
    return dict(ok=bool(empty(C.XRUN) and empty(C.XS) and free >= FREE_MIN_GB), xrun_empty=empty(C.XRUN),
                xs_empty=empty(C.XS), used_gb=dict(home1=round(home, 1), tmp_cpu2=round(tmp, 1)), quota_gb=QUOTA_GB,
                free_gb=round(free, 1), required_free_gb=FREE_MIN_GB, spec_required_free_gb=300, decision="D-7")


def main():
    t0 = time.time()
    tmp = C.XWORK / "s0_dataset"
    res = {}
    for name, fn in (("1-1", c11), ("1-2", lambda: c12(tmp)), ("1-3", c13), ("1-4", c14), ("1-5", c15), ("1-6", c16),
                     ("1-7", c17), ("1-8", c18)):
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            res[name] = dict(ok=False, error=f"{type(e).__name__}: {e}")
    out = dict(spec="docs/specs/D1X.md 1", all_ok=all(v["ok"] for v in res.values()), checks=res,
               host=os.uname().nodename, slurm_job=os.environ.get("SLURM_JOB_ID"),
               at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), wall_s=round(time.time() - t0, 1))
    C.write_json(C.RES / "S0_start.json", out)
    print(json.dumps({k: v["ok"] for k, v in res.items()}, indent=1))
    print("ALL OK" if out["all_ok"] else "STOP: start condition failed")
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
