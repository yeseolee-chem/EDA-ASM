#!/usr/bin/env python3
"""rc_run.py - D1XRC (docs/specs/D1XRC.md): task files, registration and submission gate of the 6 transition states.

    export D1X_BASE=/gpfs/tmp_cpu2/yeseo1ee/d1x_rc D1X_RESULTS=$WT/analysis/d1x/rc/results     (every command)
    python rc_run.py plan      # rows_rc.csv -> $XWORK/S (d1x_manifest.csv, d1x_tasks.csv, n_heavy.tsv, pi_order.csv.gz, plan.json)
    python rc_run.py prereg    # results/PREREG_D1XRC.md, results/prereg_d1xrc.json (commit and push before `install`)
    python rc_run.py install   # check, then copy the planned files into $XRUN and $Q
    python rc_run.py check     # registration at HEAD + sha256 (exit 3 otherwise)
    python rc_run.py left      # job ids without a finished or failed mark, one per line (no label value)
    python rc_run.py solvent   # ORCA inputs of the finished rows in the solvent of the experiment -> $XWORK/SOLV (report only)

Same files in $XWORK/S as analysis/d1x/sample.py and v2/v2_run.py, so collect.py and refs_cr.py run unchanged. Exit 3 = STOP.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/rc
D1X = HERE.parent
sys.path.insert(0, str(D1X))
import x_common as C  # noqa: E402

V1_BASE = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x")
V1_RES = D1X / "results"
if C.X.name != "d1x_rc" or C.RES != HERE / "results":
    sys.exit("STOP: export D1X_BASE and D1X_RESULTS of D1XRC first (they point elsewhere)")
import prereg as PG  # noqa: E402
import sample as SM  # noqa: E402

ROWS = HERE / "rows_rc.csv"
ROWS_SHA = "5472533916df17b8dd234cd216497c79bb0764bdf7e262a3e0586c980ac4c8a8"
INTERIOR_SHA = "5e4c95d972feb71f4806734d2c109be569ad2551d95f6b3244d4c8b405e83c7d"
SW, Q, SOLV = C.XWORK / "S", C.XS / "queue", C.XWORK / "SOLV"
REG, REG_MD = C.RES / "prereg_d1xrc.json", C.RES / "PREREG_D1XRC.md"
PATH_EDITED = {"config_run.yaml", "nurion/env.sh", "nurion/worker.pbs", "ubai/bin/lfs", "ubai/quota_base.txt",
               "d1x_manifest.csv", "d1x_tasks.csv"}         # differ from v1 by path, quota baseline or row list only
CODE = ["analysis/d1x/rc/rows_rc.csv", "analysis/d1x/rc/rc_run.py", "analysis/d1x/rc/rc_judge.py",
        "analysis/d1x/rc/jobs/prep.slurm", "analysis/d1x/rc/jobs/submit.slurm", "analysis/d1x/rc/jobs/post.slurm",
        "analysis/d1x/x_common.py", "analysis/d1x/sample.py", "analysis/d1x/collect.py", "analysis/d1x/refs_cr.py",
        "analysis/d1x/runtree_edit.py", "analysis/d1x/runtree/d1x_verify_only.sh",
        "analysis/d1_ladder/refs_q.py", "analysis/d1_ladder/lad_common.py", "gnn3/gnn3/channels.py",
        "gnn3/gnn3/constants.py", "analysis/espb/results/P_reactions.csv"]
SP_HEAD = '! B3LYP D3BJ def2-TZVP NoSym TightSCF\n%maxcore 3500\n\n%cpcm\n  smd true\n  smdsolvent "{solvent}"\nend\n\n* xyz 0 1\n'


def stop(msg):
    print(f"STOP: {msg}")
    raise SystemExit(3)


def rows():
    if C.sha256(ROWS) != ROWS_SHA:
        stop(f"rows_rc.csv sha256 {C.sha256(ROWS)} != {ROWS_SHA}")
    return pd.read_csv(ROWS)


def cmd_plan():
    R = rows()
    src = V1_RES / "interior_manifest.csv.gz"
    if C.sha256(src) != INTERIOR_SHA:
        stop("interior_manifest.csv.gz differs from D1X v1")
    C.RES.mkdir(parents=True, exist_ok=True)
    link = C.RES / src.name                                 # collect.py final reads it from $D1X_RESULTS
    if not link.exists():
        link.symlink_to(os.path.relpath(src, C.RES))
    M = pd.read_csv(src, keep_default_na=False, dtype=str)
    a = M[M.job_id.isin(R.job_id)].set_index("job_id").loc[R.job_id]
    used = set()
    for d in ("results", "v2/results"):
        used |= set(pd.read_csv(D1X / d / "d1x_status.csv", dtype=str).job_id)
    checks = {
        "6 distinct rows, 3 reactions": len(R) == 6 and R.job_id.is_unique and R.reaction.nunique() == 3,
        "one near and one far row per reaction": all(sorted(g.side) == ["far", "near"] for _, g in R.groupby("reaction")),
        "same cell, dipole and skeleton as the manifest": list(a.cell_id) == list(R.cell_id)
        and list(a.dipole) == list(R.dipole) and list(a.skeleton) == list(R.skeleton),
        "same reactants in both directions": all(a.loc[g.job_id, "rxn_smiles"].str.split(">>").str[0].nunique() == 1
                                                 for _, g in R.groupby("reaction")),
        "never computed before": not used & set(R.job_id),
    }
    checks = {k: bool(v) for k, v in checks.items()}
    if not all(checks.values()):
        stop("plan checks " + json.dumps(checks))
    SW.mkdir(parents=True, exist_ok=True)
    rank = dict(zip(R.job_id, (int(x) for x in R.order_rank)))
    man = M[M.job_id.isin(rank)].sort_values("job_id")
    C.write_atomic(SW / "d1x_manifest.csv", lambda p: man.to_csv(p, index=False))
    SM.write_csv(SW / "d1x_tasks.csv", SM.TASK_COLS, SM.tasks_rows(M, list(R.job_id), rank))
    C.write_atomic(SW / "n_heavy.tsv", "".join(f"{j}\t{h}\n" for j, h in zip(man.job_id, man.n_heavy)))
    order = R[["job_id", "dipole", "order_rank"]].sort_values("order_rank")
    C.write_atomic(SW / "pi_order.csv.gz", lambda p: order.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0}))
    plan = dict(spec="docs/specs/D1XRC.md", checks=checks, first_submit=len(R), manifest_rows=len(man),
                n_d={d: int((R.dipole == d).sum()) for d in C.DIPOLE_INDEX}, rows_sha256=ROWS_SHA, interior_sha256=INTERIOR_SHA)
    C.write_json(SW / "plan.json", plan)
    print(json.dumps(plan, indent=1))
    return 0


def cmd_prereg():
    import rc_judge as J
    self = J.selftest()
    v1 = C.read_json(V1_RES / "prereg_d1x.json")["sha256"]["files"]
    files, differ = {}, []
    for f in ("d1x_manifest.csv", "d1x_tasks.csv", "n_heavy.tsv", "pi_order.csv.gz", "plan.json"):
        files[str(SW / f)] = C.sha256(SW / f)
    for rel in PG.XRUN_FILES:                               # the run chain: byte-equal to v1 except PATH_EDITED
        p = C.XRUN / rel
        if rel in ("d1x_manifest.csv", "d1x_tasks.csv") or not p.exists():
            continue
        files[str(p)] = C.sha256(p)
        if rel not in PATH_EDITED and files[str(p)] != v1.get(str(V1_BASE / "run" / rel)):
            differ.append(rel)
    for path, sha in v1.items():                            # the D1 code that the chain imports: unchanged since v1
        if str(C.D1_EDA) in path:
            files[path] = C.sha256(path)
            if files[path] != sha:
                differ.append(path)
    if differ:
        stop("run files differ from D1X v1: " + ", ".join(differ))
    if not C.read_json(C.RES / "runtree_check.json")["ok"]:
        stop("runtree_check.json is not ok")
    head = subprocess.run(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    reg = dict(spec="docs/specs/D1XRC.md", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), head_before=head, rows_sha256=ROWS_SHA,
               rule=J.RULE, half=J.HALF, bound=J.BOUND, shift=J.SHIFT, before_the_run=self,
               sha256=dict(code={r: C.sha256(C.REPO / r) for r in CODE}, files=files))
    C.write_json(REG, reg)
    L = ["# PREREG_D1XRC - 실험 비율이 있는 반응 3개, 제출 전 등록", "",
         f"작성 {reg['at']}, 등록 직전 HEAD `{head}`, 지시서 `docs/specs/D1XRC.md`", "",
         f"- 목록: `analysis/d1x/rc/rows_rc.csv` sha256 `{ROWS_SHA}`"] + [f"- {k}: {v}" for k, v in J.RULE.items()] + ["",
         "계산 전에 아는 값 (가까운 쪽 - 먼 쪽, kcal/mol):", "",
         "| 반응 | 실험 | D1 합 | D1 합 + 라벨에서 본 차이 |", "|---|---|---|---|"] + [
         f"| {r['name']} | {r['exp_text']} | {r['gap_sum']:+.2f} | {r['gap_sum_shift']:+.2f} |" for r in self["reactions"]]
    C.write_atomic(REG_MD, "\n".join(L) + "\n")
    print("\n".join(L))
    print("PREREG OK")
    return 0


def prereg_ok():
    for p in (REG, REG_MD):
        rel = str(p.relative_to(C.REPO))
        if not p.is_file():
            print(f"STOP: {rel} 없음 (등록 전에는 제출하지 않는다)")
            return False
        for cmd in (["cat-file", "-e", f"HEAD:{rel}"], ["diff", "--quiet", "HEAD", "--", rel]):
            if subprocess.run(["git", "-C", str(C.REPO), *cmd]).returncode:
                print(f"STOP: {rel} 가 HEAD 와 다르거나 commit되지 않았다")
                return False
    S = C.read_json(REG)["sha256"]
    bad = [r for r, s in S["code"].items() if C.sha256(C.REPO / r) != s]
    bad += [p for p, s in S["files"].items() if not Path(p).exists() or C.sha256(p) != s]
    if bad:
        print("STOP: 등록된 sha256과 다르다: " + ", ".join(bad))
    return not bad


def cmd_check():
    if not prereg_ok():
        return 3
    for f in ("d1x_manifest.csv", "d1x_tasks.csv"):
        if not (C.XRUN / f).is_file() or C.sha256(C.XRUN / f) != C.sha256(SW / f):
            print(f"STOP: $XRUN/{f} 가 등록한 목록과 다르다")
            return 3
    print(f"registration ok; tasks {len(SM.submitted_ids())}")
    return 0


def cmd_install():
    if not prereg_ok():
        return 3
    for f in ("d1x_manifest.csv", "d1x_tasks.csv"):
        shutil.copy2(SW / f, C.XRUN / f)
    Q.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SW / "n_heavy.tsv", Q / "n_heavy.tsv")
    C.write_atomic(Q / "max_inflight", f"{SM.MAX_INFLIGHT}\n")
    return cmd_check()


def cmd_left():
    for j in rows().job_id:
        if not (Q / "done" / j).exists() and not (Q / "failed" / j).exists():
            print(j)
    return 0


def cmd_solvent():
    R = rows().set_index("job_id")
    SOLV.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in C.read_json(C.RES / "labels_d1x.json"):
        j = r["job_id"]
        xyz = (C.XS / "geometries" / j / "ts.xyz").read_text().splitlines()
        atoms = [ln.split()[:4] for ln in xyz[2:2 + int(xyz[0])]]
        body = "".join(f"  {s:<4}{float(x):16.8f}{float(y):14.8f}{float(z):14.8f}\n" for s, x, y, z in atoms)
        C.write_atomic(SOLV / f"{j}.inp", SP_HEAD.format(solvent=R.at[j, "solvent"]) + body + "*\n")
        n += 1
    print(f"{n} inputs in {SOLV}")
    return 0


if __name__ == "__main__":
    CMD = {"plan": cmd_plan, "prereg": cmd_prereg, "install": cmd_install, "check": cmd_check, "left": cmd_left,
           "solvent": cmd_solvent}
    sys.exit(CMD[sys.argv[1]]())
