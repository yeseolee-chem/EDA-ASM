#!/usr/bin/env python3
"""v2_run.py - D1XV2 (docs/specs/D1XV2.md): task files, registration and submission gate of the 105 opposite-direction rows.

    export D1X_BASE=/gpfs/tmp_cpu2/yeseo1ee/d1x_v2 D1X_RESULTS=$WT/analysis/d1x/v2/results     (every command)
    python v2_run.py plan      # rows_v2.csv -> $XWORK/S (d1x_manifest.csv, d1x_tasks.csv, n_heavy.tsv, pi_order.csv.gz, plan.json)
    python v2_run.py prereg    # results/PREREG_D1XV2.md, results/prereg_d1xv2.json (commit and push before `install`)
    python v2_run.py install   # check, then copy the planned files into $XRUN and $Q
    python v2_run.py check     # registration at HEAD + sha256 (exit 3 otherwise); called by every cycle job
    python v2_run.py status    # finished rows by side and class (no label value)

The files in $XWORK/S have the names and columns of analysis/d1x/sample.py, so collect.py and refs_cr.py run unchanged.
Runs in the D1 venv or in reactot. Exit 3 = STOP.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/v2
D1X = HERE.parent
sys.path.insert(0, str(D1X))
import x_common as C  # noqa: E402

V1_BASE = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x")
V1_RES = D1X / "results"
if C.X == V1_BASE or C.RES == V1_RES:
    sys.exit("STOP: D1X_BASE / D1X_RESULTS point to D1X v1; export the v2 values first")
import prereg as PG  # noqa: E402
import sample as SM  # noqa: E402

ROWS = HERE / "rows_v2.csv"
ROWS_SHA = "4a83623fbbebeb2ec6c432cd05087182bd38221ae7a22ca3211d2574bc430d3d"
INTERIOR_SHA = "5e4c95d972feb71f4806734d2c109be569ad2551d95f6b3244d4c8b405e83c7d"
N_ROWS, N_NEAR, N_FAR = 105, 44, 61
SW, Q = C.XWORK / "S", C.XS / "queue"
REG, REG_MD = C.RES / "prereg_d1xv2.json", C.RES / "PREREG_D1XV2.md"
PATH_EDITED = {"config_run.yaml", "nurion/env.sh", "nurion/worker.pbs", "ubai/bin/lfs", "ubai/quota_base.txt",
               "d1x_manifest.csv", "d1x_tasks.csv"}         # differ from v1 by path, quota baseline or row list only
CODE = ["analysis/d1x/v2/rows_v2.csv", "analysis/d1x/v2/v2_run.py", "analysis/d1x/v2/v2_judge.py",
        "analysis/d1x/v2/jobs/setup.slurm", "analysis/d1x/v2/jobs/cycle.slurm", "analysis/d1x/v2/jobs/post.slurm",
        "analysis/d1x/x_common.py", "analysis/d1x/sample.py", "analysis/d1x/collect.py", "analysis/d1x/refs_cr.py",
        "analysis/d1x/runtree_edit.py", "analysis/d1x/runtree/d1x_verify_only.sh", "analysis/d1x/jobs/py.slurm",
        "analysis/d1_ladder/refs_q.py", "analysis/d1_ladder/lad_common.py", "gnn3/gnn3/channels.py",
        "gnn3/gnn3/constants.py", "analysis/espb/results/P_reactions.csv", "analysis/d1x/results/labels_d1x_3ch.parquet"]


def stop(msg):
    print(f"STOP: {msg}")
    raise SystemExit(3)


def rows():
    if C.sha256(ROWS) != ROWS_SHA:
        stop(f"rows_v2.csv sha256 {C.sha256(ROWS)} != {ROWS_SHA}")
    return pd.read_csv(ROWS)


def cmd_plan():
    R = rows()
    src = V1_RES / "interior_manifest.csv.gz"
    if C.sha256(src) != INTERIOR_SHA:
        stop("interior_manifest.csv.gz differs from D1X v1")
    link = C.RES / src.name                                 # collect.py final reads it from $D1X_RESULTS
    C.RES.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(os.path.relpath(src, C.RES))
    M = pd.read_csv(src, keep_default_na=False, dtype=str)
    by = M[M.job_id.isin(set(R.job_id) | set(R.v1_job_id))].set_index("job_id")
    v1 = pd.read_csv(V1_RES / "d1x_status.csv", dtype=str, keep_default_na=False).set_index("job_id")
    a, b = by.loc[R.job_id], by.loc[R.v1_job_id]
    aryl = {"o", "m", "p"}
    checks = {
        "105 distinct rows": len(R) == N_ROWS and R.job_id.is_unique and R.v1_job_id.is_unique,
        "44 near, 61 far": (R.side == "near").sum() == N_NEAR and (R.side == "far").sum() == N_FAR,
        "same cell as the v1 row": list(a.cell_id) == list(b.cell_id),
        "other direction than the v1 row": all(x != y for x, y in zip(a.regio, b.regio)),
        "none submitted in v1": not set(R.job_id) & set(v1.index),
        "every v1 row is ok": set(v1.loc[R.v1_job_id, "class"]) == {"ok"},
        "both substituents are o/m/p aryl": set(a.attach_R1) | set(a.attach_R2) <= aryl,
        "dipole and skeleton": list(a.dipole) == list(R.dipole) and list(a.skeleton) == list(R.skeleton),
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
    names = ("d1x_manifest.csv", "d1x_tasks.csv", "n_heavy.tsv", "pi_order.csv.gz")
    plan = dict(spec="docs/specs/D1XV2.md", checks=checks, first_submit=len(R), manifest_rows=len(man),
                n_d={d: int((R.dipole == d).sum()) for d in C.DIPOLE_INDEX}, rows_sha256=ROWS_SHA,
                sha256={f: C.sha256(SW / f) for f in names}, interior_sha256=INTERIOR_SHA)
    C.write_json(SW / "plan.json", plan)
    print(json.dumps(plan, indent=1))
    return 0


def frozen_models():
    S = D1X / "surrogate" / "results"
    lam0 = C.read_json(S / "kfold" / "K_prep.json")["lam0_sha256"]
    K = pd.read_csv(S / "kfold" / "K_runs.csv")
    T = pd.read_csv(S / "transfer" / "T_runs.csv")
    k1 = K[K.ens == "K1_all"].sort_values("m")
    tl = T[T.arm == "TL"].sort_values("m")
    if not (len(lam0) == len(k1) == len(tl) == 5):
        stop("frozen model list is not 5 + 5 + 5 networks")
    return {"rel2 (D1 only)": lam0, "K1_all (D1 + D1X v1, joint)": {f"m{m}": s for m, s in zip(k1.m, k1.pt_sha256)},
            "TL (D1 then D1X v1)": {f"m{m}": s for m, s in zip(tl.m, tl.pt_sha256)}}


def cmd_prereg():
    import v2_judge as J
    plan = C.read_json(SW / "plan.json")
    v1 = C.read_json(V1_RES / "prereg_d1x.json")["sha256"]["files"]
    files, differ = {}, []
    for f in ("d1x_manifest.csv", "d1x_tasks.csv", "n_heavy.tsv", "pi_order.csv.gz", "plan.json"):
        files[str(SW / f)] = C.sha256(SW / f)
    for rel in PG.XRUN_FILES:                               # the run chain: byte-equal to v1 except PATH_EDITED
        p = C.XRUN / rel
        if rel in ("d1x_manifest.csv", "d1x_tasks.csv") or not p.exists():
            continue
        files[str(p)] = C.sha256(p)
        want = v1.get(str(V1_BASE / "run" / rel))
        if rel not in PATH_EDITED and files[str(p)] != want:
            differ.append(rel)
    for path, sha in v1.items():                            # the D1 code that the chain imports: unchanged since v1
        if str(C.D1_EDA) in path:
            files[path] = C.sha256(path)
            if files[path] != sha:
                differ.append(path)
    if differ:
        stop("run files differ from D1X v1: " + ", ".join(differ))
    chk = C.read_json(C.RES / "runtree_check.json")
    if not chk["ok"]:
        stop("runtree_check.json is not ok")
    self = J.selftest()
    head = subprocess.run(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    reg = dict(spec="docs/specs/D1XV2.md", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), head_before=head,
               rows=dict(n=N_ROWS, near=N_NEAR, far=N_FAR, sha256=ROWS_SHA, n_by_dipole=plan["n_d"]),
               rule=J.RULE, v1_reference=self, frozen_models=frozen_models(),
               sha256=dict(code={r: C.sha256(C.REPO / r) for r in CODE}, files=files))
    C.write_json(REG, reg)
    L = ["# PREREG_D1XV2 - 반대 방향 105개, 제출 전 등록", "",
         f"작성 {reg['at']}, 등록 직전 HEAD `{head}`, 지시서 `docs/specs/D1XV2.md`", "",
         f"- 목록: `analysis/d1x/v2/rows_v2.csv` sha256 `{ROWS_SHA}` (가까운 쪽 {N_NEAR}, 먼 쪽 {N_FAR}). 보충 없음."] + [
         f"- {k}: {v}" for k, v in J.RULE.items()] + [
         f"- v1에서 같은 계산을 한 값(이 규칙을 찾은 자료): {json.dumps(self, ensure_ascii=False)}", "",
         "고정한 모델 가중치와 코드, 실행 파일의 sha256은 `prereg_d1xv2.json`에 있다. `v2_run.py install/check`와 cycle job은 이 값과 HEAD를 확인하고, 다르면 exit 3으로 멈춘다."]
    C.write_atomic(REG_MD, "\n".join(L) + "\n")
    print("\n".join(L))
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


def cmd_install():
    if not prereg_ok():
        return 3
    for f in ("d1x_manifest.csv", "d1x_tasks.csv"):
        shutil.copy2(SW / f, C.XRUN / f)
    Q.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SW / "n_heavy.tsv", Q / "n_heavy.tsv")
    C.write_atomic(Q / "max_inflight", f"{SM.MAX_INFLIGHT}\n")
    return cmd_check()


def cmd_check():
    if not prereg_ok():
        return 3
    for f in ("d1x_manifest.csv", "d1x_tasks.csv"):
        if not (C.XRUN / f).is_file() or C.sha256(C.XRUN / f) != C.sha256(SW / f):
            print(f"STOP: $XRUN/{f} 가 등록한 목록과 다르다")
            return 3
    print(f"registration ok; tasks {len(SM.submitted_ids())}")
    return 0


def cmd_status():
    cls, side = SM.classes_now(), dict(zip(rows().job_id, rows().side))
    n = Counter((side[j], cls.get(j, "")) for j in side)
    out = dict(at=time.strftime("%F %T"), finished=sum(v for (_, c), v in n.items() if c in SM.FINAL), of=N_ROWS,
               by_side={s: {c: v for (t, c), v in sorted(n.items()) if t == s} for s in ("near", "far")})
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    CMD = {"plan": cmd_plan, "prereg": cmd_prereg, "install": cmd_install, "check": cmd_check, "status": cmd_status}
    sys.exit(CMD[sys.argv[1]]())
