#!/usr/bin/env python3
"""IMP3 1: start conditions 1-1 .. 1-10 (docs/specs/IMP3.md 1) -> results/S0_start.json.

    python analysis/imp3/s0_start.py <free_gb> <method>      reactot; job: analysis/imp3/jobs/s0.slurm (repository root)

The job fetches origin/espb and measures the free disk (compute nodes cannot always run mmlsquota) and passes it.
Exit 0 all pass, 3 = STOP (spec 11: 전체 중단).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import im_common as C  # noqa: E402

BASE = "f83fb495"
RES_FILES = {"F_pairs_r.csv": "9d75fae8b7ba39ab7d83112342a7ddd299017ad7eb3b05f97a4409deec4f3455",
             "S_folds_r.csv": "0f0895611d42c276bcf28e0346027aac33c7c0c8454b4e64a4366e7cd7ce278a",
             "S_splits_r.json": "8b660f9fb8f3e3d794b166d18c0e93bce50a1c3ae93f0f4de3fe57fbfc260ef5",
             "B_label_report.json": "a3e30bf438d21aa817f317903135e06cc7ef9ff81ae464d4c8c361e2405d5007",
             "eval/metrics.csv": "9d176e94eac49bc12912ffa2c3f1d27f2d61352bce7a159e3727dacabbe30cc1"}
SPLIT_SHA = {0: "b4353087b159dd1e8ef92d570c6907288729c42f4701c4e0df85979b8aada835",
             1: "3de69f5ad84174beb3ee444f2d119fec41ccea4c3cec50f8f1dbc2e08dbd0d0e",
             2: "92d9ddac1c40883a9ee8ceacf70c25378e3ebe3d416f1690040b506d61d6a84d",
             3: "887fb7a50e127f7a14d336a818b05b54f3cdf327067f9b32113bdc424f4ad17d",
             4: "deeb6cb4fcce2afb4005a98eac2cd2690d5e4df04fcf31fc101c1cbf0c6f6452"}
CV_SHA = {"cv/gnn3_fold0.parquet": "5fcbdad85b7b96ce202e2412ecb2ba45069e82c85504c434671ad4a73333db29",
          "cv/gnn3_fold1.parquet": "7c40ec36a26a9887887f86ca0e547ea2aedc53a81953858199cc7d6620d830a3",
          "cv/gnn3_fold2.parquet": "843a44eace18ead6d4556d1866b62899af2f56226389a67d08e1606c4b765543",
          "cv/gnn3_fold3.parquet": "c852ccdd4b288938a94db59d7529f99ce7fcddf0486a72edee7137b4669c482d",
          "cv/gnn3_fold4.parquet": "3f9949c9b391e1c09a01799455c100d9cabc33556d254aba076b97441cb1aabe",
          "cv/gnn3_fold4.json": "43c1d58d46f147d214b7117c2e1b274f00c93825c16d754229afc71ca0475ce3"}
X182_SHA = "66c40316319870214e4773b5a838af380d90220f1318536d5b6ac7524955754d"
CODE_SHA = {"gnn3/gnn3/training.py": "bbd6e6c050eb6039ac00350af258051db204368a6c428dcca1e2c6029bb61a76",
            "gnn3/gnn3/model.py": "5a3fe1ffdeeec9e72e9b11a745e27fcf3d82a9fc7b025adc926c5140d11bc8c6",
            "gnn3/gnn3/data.py": "d21d4e3a7b17a051e955262266adcfab5bb01227d8a080b85eb325f8bf5477b6",
            "gnn3/gnn3/constants.py": "e0695828054e8566c860701687d4697ef7f4619b74329a90927ef30cb0a4c175",
            "gnn3/gnn3/metrics.py": "86bb77c685255f1da07bc99dee33cfd79902c499f647ade31d041d04644a6d88",
            "gnn3/jobs/run.slurm": "6daa72bebfc0b739f15a88f8cf693400f1a5beb2b2016b604af9329b711b11b1",
            "analysis/gnn3r2/gr_common.py": "d11d5e2a1b8072b12cfa4fc25da5c2cea3e6588e8a205da29d547072b943c1ce",
            "analysis/espb/compare.py": "71ba9a0048d92e170a94268ef6935b0bc2083f84cacb4c865a2981da792285e5",
            "analysis/espb/figures.py": "5bbc68124a3e4b6ed15badfc8f21cb09b7fd49b98c4518afb8b4d09e733be6f1"}
P_REACTIONS_SHA = "085306551a5621fec2e7c017c589c7c0639dc066bd5cc96d236e219feb6bff1e"
FU2_ENV = Path("/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2")
ESPLEY_ENV = Path("/gpfs/tmp_cpu2/yeseo1ee/espley_rev6/env_espley")
NEED_GB = 30


def git(*a):
    r = subprocess.run(["git", "-C", str(C.REPO), *a], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def sh(cmd, timeout=900):
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout, errors="replace")
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:                                                    # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


def main(free_gb: float, method: str) -> int:
    res = {}
    rc_o, o = git("rev-parse", "origin/espb")
    in_origin = git("merge-base", "--is-ancestor", BASE, "origin/espb")[0] == 0
    in_head = git("merge-base", "--is-ancestor", BASE, "HEAD")[0] == 0
    res["1-1"] = dict(origin_espb=o, base=BASE, base_is_ancestor_of_origin=in_origin, base_is_ancestor_of_HEAD=in_head,
                      head=git("rev-parse", "HEAD")[1], branch=git("rev-parse", "--abbrev-ref", "HEAD")[1],
                      ok=rc_o == 0 and in_origin and in_head)
    files = {n: (C.GR2_RES / n, w) for n, w in RES_FILES.items()}
    files.update({f"splits/T1__f{k}.json": (C.SPLIT_DIR / f"T1__f{k}.json", w) for k, w in SPLIT_SHA.items()})
    files.update({n: (C.GR2_RES / n, w) for n, w in CV_SHA.items()})
    got = {n: dict(sha256=C.sha256(p) if p.is_file() else None, want=w) for n, (p, w) in files.items()}
    for key, names in (("1-2", list(RES_FILES)), ("1-3", [f"splits/T1__f{k}.json" for k in SPLIT_SHA]), ("1-4", list(CV_SHA))):
        res[key] = dict(files={n: got[n] for n in names}, ok=all(got[n]["sha256"] == got[n]["want"] for n in names))
    s_x = C.sha256(C.X182) if C.X182.is_file() else None
    x_rec = C.read_json(C.GNN3_CV / "gnn3_fold0.json")["settings"]["inputs_sha256"]["x182"]
    res["1-5"] = dict(path=str(C.X182), sha256=s_x, want=X182_SHA, gnn3r2_fold0_x182=x_rec, ok=s_x == X182_SHA == x_rec)
    code = {p: dict(sha256=C.sha256(C.REPO / p) if (C.REPO / p).is_file() else None, want=w) for p, w in CODE_SHA.items()}
    res["1-6"] = dict(code=code, ok=all(v["sha256"] == v["want"] for v in code.values()))
    s_p = C.sha256(C.P_REACTIONS) if C.P_REACTIONS.is_file() else None
    res["1-7"] = dict(path=str(C.P_REACTIONS), sha256=s_p, want=P_REACTIONS_SHA, ok=s_p == P_REACTIONS_SHA)
    import pandas as pd
    prim = pd.read_csv(C.E_PRIMARY_ESPB).set_index("target").mae_gnn3
    mae = {t: round(float(prim[t]), 6) for t in C.CHANNELS}
    res["1-8"] = dict(mae_gnn3=mae, want=C.GNN3R2_MAE, ok=mae == C.GNN3R2_MAE)
    rc_f, out_f = sh(f"cd {C.GNN3_PACKAGE} && PYTHONNOUSERSITE=1 {FU2_ENV}/bin/python -c \"import sys, torch, numpy, pandas, gnn3, "
                     "gnn3.training, gnn3.metrics; print('py', sys.version.split()[0], 'torch', torch.__version__, 'numpy', "
                     "numpy.__version__, 'pandas', pandas.__version__, 'gnn3', gnn3.__file__)\"")
    rc_e, out_e = sh(f"PYTHONNOUSERSITE=1 {ESPLEY_ENV}/bin/python -c \"import sys, sklearn, numpy, pandas, pyarrow; "
                     "print('py', sys.version.split()[0], 'sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'pandas', "
                     "pandas.__version__, 'pyarrow', pyarrow.__version__)\"")
    res["1-9"] = dict(env_d1fu2=dict(path=str(FU2_ENV), env_ok_marker=(FU2_ENV / ".d1fu2_env_ok").is_file(), rc=rc_f,
                                     out=out_f.splitlines()[-1:]),
                      env_espley=dict(path=str(ESPLEY_ENV), rc=rc_e, out=out_e.splitlines()[-1:]),
                      reactot=dict(python=sys.executable, py=sys.version.split()[0], pandas=pd.__version__),
                      ok=rc_f == 0 and "torch 2.2.1+cu118" in out_f and (FU2_ENV / ".d1fu2_env_ok").is_file()
                      and rc_e == 0 and "sklearn 1.3.1" in out_e)
    empty = not C.IM.exists() or (C.IM.is_dir() and not any(C.IM.iterdir()))
    res["1-10"] = dict(im=str(C.IM), absent_or_empty=empty, free_gb=free_gb, method=method, need_gb=NEED_GB,
                       ok=empty and free_gb >= NEED_GB)
    bad = [k for k, v in res.items() if not v["ok"]]
    out = dict(spec="docs/specs/IMP3.md 1", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               all_pass=not bad, failed=bad, checks=res)
    C.write_json(C.S0_JSON, out)
    print(json.dumps(dict(all_pass=not bad, failed=bad, **{k: v["ok"] for k, v in res.items()}), indent=1))
    return 0 if not bad else 3


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(float(sys.argv[1]), sys.argv[2]))
