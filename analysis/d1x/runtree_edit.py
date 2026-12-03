#!/usr/bin/env python3
"""runtree_edit.py — D1X spec 2-2: path-only edits of the $XRUN copy of the D1 run tree (DECISIONS D-2, D-3, D-12).

    python runtree_edit.py apply    # after `rsync -a --exclude results/ --exclude .git/ $D1RUN/ $XRUN/`
    python runtree_edit.py check    # every edit present, frozen config blocks byte-equal, diff written

Every edit is an exact string replacement with an expected count; anything else in the tree stays byte-equal.
The diff against $D1RUN goes to results/RUN_TREE_DIFF.patch.
"""
from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

D1 = "/gpfs/tmp_cpu2/yeseo1ee/d1"
XB = str(C.X)                                          # /gpfs/tmp_cpu2/yeseo1ee/d1x
EDITS = {   # file: [(old, new, expected count)]
    "config_run.yaml": [
        (f"scratch: {D1}/d1_scratch ", f"scratch: {XB}/scratch ", 1),
        ("  tasks_file: tasks_all.csv ", "  tasks_file: d1x_tasks.csv ", 1),
        (f"  ledger_dir: {D1}/home01/d1_ledger ", f"  ledger_dir: {XB}/home01/d1_ledger ", 1),
        (f"  outbox_dir: {D1}/d1_scratch/outbox ", f"  outbox_dir: {XB}/scratch/outbox ", 1),
    ],
    "nurion/env.sh": [(f"{D1}/d1_run", f"{XB}/run", 6)],
    "nurion/worker.pbs": [
        (f"#SBATCH --output={D1}/d1_scratch/queue/pbslog/%j.OU", f"#SBATCH --output={XB}/scratch/queue/pbslog/%j.OU", 1),
        (f"RUN_DIR={D1}/d1_run\n", f"RUN_DIR={XB}/run\n", 1),
        (f"Q={D1}/d1_scratch/queue\n", f"Q={XB}/scratch/queue\n", 1),
    ],
    "ubai/bin/lfs": [
        (f"B={D1}\n", f"B={XB}\n", 1),
        ("BASE=$B/d1_run/ubai/quota_base.txt\n", "BASE=$B/run/ubai/quota_base.txt\n", 1),
        ("DU=$B/d1_scratch/queue/.ubai_du\n", "DU=$B/scratch/queue/.ubai_du\n", 1),
    ],
    "aggregate_run.py": [('with open(HERE / "d1_manifest.csv", newline="") as f:\n            for m in csv.DictReader(f):\n                for pre, dsm, _ in STOP_EXEMPT:',
                          'with open(HERE / "d1x_manifest.csv", newline="") as f:\n            for m in csv.DictReader(f):\n                for pre, dsm, _ in STOP_EXEMPT:', 1)],
}
NEW_RETRIES = ("# RETRIES — D1X 실행 트리 ($XRUN). D1 의 기록(372줄)은 $D1RUN/RETRIES.md 에 그대로 있다.\n"
               "# run_task.sh 가 §9.3 1회 재실행마다 여기에 덧붙인다 (DECISIONS D-2).\n")
COPY_IN = {"d1x_verify_only.sh": HERE / "runtree" / "d1x_verify_only.sh"}
FROZEN = ("ts_stage", "sp_stage", "gates", "report", "seed")


def apply():
    for rel, edits in EDITS.items():
        p = C.XRUN / rel
        s = p.read_text()
        for old, new, n in edits:
            k = s.count(old)
            if k != n and s.count(new) == n:
                continue                                   # already applied (idempotent)
            if k != n:
                raise SystemExit(f"STOP: {rel}: '{old[:60]}' found {k} times, expected {n}")
            s = s.replace(old, new)
        C.write_atomic(p, s)
        os.chmod(p, (C.D1RUN / rel).stat().st_mode & 0o777)
    C.write_atomic(C.XRUN / "RETRIES.md", NEW_RETRIES)
    for name, src in COPY_IN.items():
        shutil.copy2(src, C.XRUN / name)
        os.chmod(C.XRUN / name, 0o755)
    link = C.X / "d1_autode_pilot"
    if not link.is_symlink():
        link.symlink_to(C.D1_PILOT)
    return check()


def check():
    import yaml
    a = yaml.safe_load(open(C.D1RUN / "config_run.yaml"))
    b = yaml.safe_load(open(C.XRUN / "config_run.yaml"))
    frozen_ok = all(a.get(k) == b.get(k) for k in FROZEN)
    raw_a = (C.D1RUN / "config_run.yaml").read_text().split("# ---------------------------------------------------------------- method (FROZEN)")[1].split("# ---------------------------------------------------------------- run")[0]
    raw_b = (C.XRUN / "config_run.yaml").read_text().split("# ---------------------------------------------------------------- method (FROZEN)")[1].split("# ---------------------------------------------------------------- run")[0]
    applied = {}
    for rel, edits in EDITS.items():
        s = (C.XRUN / rel).read_text()
        applied[rel] = all(s.count(new) == n for _, new, n in edits)
    # every other file byte-equal to $D1RUN (rsync copy), except the allowed set
    allowed = set(EDITS) | {"RETRIES.md", "ubai/quota_base.txt"} | set(COPY_IN) | {"d1x_manifest.csv", "d1x_tasks.csv"}
    out = subprocess.run(["diff", "-rq", "--exclude=results", "--exclude=.git", str(C.D1RUN), str(C.XRUN)],
                         capture_output=True, text=True).stdout.splitlines()
    unexpected = []
    for line in out:
        if line.startswith("Files "):
            rel = line.split(" and ")[0][len("Files "):].replace(str(C.D1RUN) + "/", "")
        elif line.startswith("Only in "):
            d, f = line[len("Only in "):].split(": ", 1)
            rel = (d.rstrip("/") + "/" + f).replace(str(C.D1RUN), "").replace(str(C.XRUN), "").lstrip("/")
        else:
            rel = line
        if rel not in allowed:
            unexpected.append(line)
    patch = []
    for rel in sorted(set(EDITS) | {"RETRIES.md", "ubai/quota_base.txt"}):
        x, y = C.D1RUN / rel, C.XRUN / rel
        if y.exists():
            patch += difflib.unified_diff(x.read_text().splitlines(True), y.read_text().splitlines(True),
                                          f"d1_run/{rel}", f"d1x/run/{rel}")
    for rel in sorted(COPY_IN):
        patch += difflib.unified_diff([], (C.XRUN / rel).read_text().splitlines(True), "/dev/null", f"d1x/run/{rel}")
    C.write_atomic(C.RES / "RUN_TREE_DIFF.patch", "".join(patch))
    link = C.X / "d1_autode_pilot"
    res = dict(ok=bool(frozen_ok and raw_a == raw_b and all(applied.values()) and not unexpected and link.is_symlink()),
               frozen_blocks_equal=frozen_ok, frozen_text_equal=raw_a == raw_b, edits_applied=applied,
               unexpected_diffs=unexpected, pilot_link=str(link), pilot_link_target=os.readlink(link) if link.is_symlink() else None,
               sha256={rel: C.sha256(C.XRUN / rel) for rel in sorted(allowed) if (C.XRUN / rel).exists()},
               patch=str(C.RES / "RUN_TREE_DIFF.patch"))
    C.write_json(C.RES / "runtree_check.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "sha256"}, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(apply() if sys.argv[1:] == ["apply"] else check())
