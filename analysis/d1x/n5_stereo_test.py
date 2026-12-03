#!/usr/bin/env python3
"""n5_stereo_test.py — D1X gate N-5: D1's tests/test_stereo_check.py on >= 400 random interior sibling reactions.

The test keeps only kind == "D1" rows and samples (cell, regio) groups (DECISIONS D-11), so it runs on a temporary copy of
the chosen interior rows with kind set to "D1", --n = number of chosen groups, plus one interior row without stereocentres
(the test's last check). The test file and stereo_check.py are D1's, unchanged (run from $XRUN, byte-equal to $D1RUN).
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x_common as C  # noqa: E402

N_MIN = 400


def main():
    t0 = time.time()
    man = Path(sys.argv[1]) if len(sys.argv) > 1 else C.XWORK / "N_build" / "interior_manifest.csv"
    M = pd.read_csv(man, keep_default_na=False, dtype=str)
    M["grp"] = M.cell_id + "|" + M.regio
    size = M.groupby("grp").ts_id.transform("size")
    sib = M[size > 1]
    groups = sorted(sib.grp.unique())
    rng = random.Random(C.SEED)
    rng.shuffle(groups)
    chosen, n = [], 0
    for g in groups:
        chosen.append(g)
        n += int((sib.grp == g).sum()) if n < N_MIN else 0
        if n >= N_MIN:
            break
    rows = sib[sib.grp.isin(chosen)].copy()
    sys.path.insert(0, str(C.XRUN))
    import stereo_check as sc
    flat = M[(size == 1) & (M.product_smiles.map(sc.n_centres) == 0)]
    extra = flat.sample(1, random_state=C.SEED)
    tmp = pd.concat([rows, extra]).drop(columns=["grp"])
    tmp["kind"] = "D1"
    tp = C.XWORK / "N5" / "n5_manifest.csv"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tmp.to_csv(tp, index=False)
    cmd = [sys.executable, str(C.XRUN / "tests" / "test_stereo_check.py"), "--manifest", str(tp), "--repo", str(C.D1_EDA),
           "--n", str(len(chosen)), "--seed", "1"]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(C.XRUN))
    out = dict(gate="N-5", ok=p.returncode == 0 and len(rows) >= N_MIN, rc=p.returncode, n_rows=len(rows),
               n_groups=len(chosen), extra_flat_row=extra.ts_id.iloc[0], stdout=p.stdout[-4000:], stderr=p.stderr[-4000:],
               cmd=" ".join(cmd), manifest_sha256=C.sha256(man), test_sha256=C.sha256(C.XRUN / "tests" / "test_stereo_check.py"),
               stereo_check_sha256=C.sha256(C.XRUN / "stereo_check.py"), seed=C.SEED, wall_s=round(time.time() - t0, 1))
    C.write_json(C.RES / "N5_report.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("stdout", "stderr")}, indent=1))
    print(p.stdout[-2000:], p.stderr[-2000:])
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
