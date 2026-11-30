#!/usr/bin/env python3
"""ABL3 1: start conditions 1-1 .. 1-8 (docs/specs/ABL3.md 1) -> results/S0_start.json.

    python analysis/abl3/s0_start.py <free_gb> <method>      reactot; job: analysis/abl3/jobs/s0.slurm (repository root)

Copy of analysis/imp3/s0_start.py with the conditions of ABL3. The job fetches origin/imp3 and measures the free disk.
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
import ab_common as C  # noqa: E402

BASE = "3303653f"
RES_FILES = {"F_pairs_r.csv": "9d75fae8b7ba39ab7d83112342a7ddd299017ad7eb3b05f97a4409deec4f3455",
             "S_folds_r.csv": "0f0895611d42c276bcf28e0346027aac33c7c0c8454b4e64a4366e7cd7ce278a",
             "S_splits_r.json": "8b660f9fb8f3e3d794b166d18c0e93bce50a1c3ae93f0f4de3fe57fbfc260ef5",
             "eval/metrics.csv": "9d176e94eac49bc12912ffa2c3f1d27f2d61352bce7a159e3727dacabbe30cc1"}
SPLIT_SHA = {0: "b4353087b159dd1e8ef92d570c6907288729c42f4701c4e0df85979b8aada835",          # = docs/specs/IMP3.md 1-3
             1: "3de69f5ad84174beb3ee444f2d119fec41ccea4c3cec50f8f1dbc2e08dbd0d0e",
             2: "92d9ddac1c40883a9ee8ceacf70c25378e3ebe3d416f1690040b506d61d6a84d",
             3: "887fb7a50e127f7a14d336a818b05b54f3cdf327067f9b32113bdc424f4ad17d",
             4: "deeb6cb4fcce2afb4005a98eac2cd2690d5e4df04fcf31fc101c1cbf0c6f6452"}
CV_SHA = {"cv/gnn3_fold0.parquet": "5fcbdad85b7b96ce202e2412ecb2ba45069e82c85504c434671ad4a73333db29",   # = docs/specs/IMP3.md 1-4
          "cv/gnn3_fold1.parquet": "7c40ec36a26a9887887f86ca0e547ea2aedc53a81953858199cc7d6620d830a3",
          "cv/gnn3_fold2.parquet": "843a44eace18ead6d4556d1866b62899af2f56226389a67d08e1606c4b765543",
          "cv/gnn3_fold3.parquet": "c852ccdd4b288938a94db59d7529f99ce7fcddf0486a72edee7137b4669c482d",
          "cv/gnn3_fold4.parquet": "3f9949c9b391e1c09a01799455c100d9cabc33556d254aba076b97441cb1aabe",
          "cv/gnn3_fold4.json": "43c1d58d46f147d214b7117c2e1b274f00c93825c16d754229afc71ca0475ce3"}
X182_SHA = "66c40316319870214e4773b5a838af380d90220f1318536d5b6ac7524955754d"
CODE_SHA = {"gnn3/gnn3/model.py": "5a3fe1ffdeeec9e72e9b11a745e27fcf3d82a9fc7b025adc926c5140d11bc8c6",
            "gnn3/gnn3/training.py": "bbd6e6c050eb6039ac00350af258051db204368a6c428dcca1e2c6029bb61a76",
            "gnn3/gnn3/data.py": "d21d4e3a7b17a051e955262266adcfab5bb01227d8a080b85eb325f8bf5477b6",
            "gnn3/gnn3/constants.py": "e0695828054e8566c860701687d4697ef7f4619b74329a90927ef30cb0a4c175",
            "gnn3/gnn3/metrics.py": "86bb77c685255f1da07bc99dee33cfd79902c499f647ade31d041d04644a6d88"}
P_REACTIONS_SHA = "085306551a5621fec2e7c017c589c7c0639dc066bd5cc96d236e219feb6bff1e"
FU2_ENV = Path("/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2")
ESPLEY_ENV = Path("/gpfs/tmp_cpu2/yeseo1ee/espley_rev6/env_espley")
NEED_GB = 60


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
    import pandas as pd
    res = {}
    rc_o, o = git("rev-parse", "origin/imp3")
    in_origin = git("merge-base", "--is-ancestor", BASE, "origin/imp3")[0] == 0
    in_head = git("merge-base", "--is-ancestor", BASE, "HEAD")[0] == 0
    r0 = C.read_json(C.IMP3_R0) if C.IMP3_R0.is_file() else {}
    r0_ok = bool(r0.get("R0-1", {}).get("ok")) and bool(r0.get("R0-2", {}).get("ok"))
    res["1-1"] = dict(origin_imp3=o, base=BASE, base_is_ancestor_of_origin=in_origin, base_is_ancestor_of_HEAD=in_head,
                      head=git("rev-parse", "HEAD")[1], branch=git("rev-parse", "--abbrev-ref", "HEAD")[1],
                      imp3_r0=dict(path=str(C.IMP3_R0), r01=r0.get("R0-1", {}).get("ok"), r02=r0.get("R0-2", {}).get("ok"),
                                   max_abs_yhat=r0.get("R0-2", {}).get("max_abs_yhat"), verdict=r0.get("verdict")),
                      ok=rc_o == 0 and in_origin and in_head and r0_ok)
    got = {n: dict(sha256=C.sha256(C.GR2_RES / n) if (C.GR2_RES / n).is_file() else None, want=w) for n, w in RES_FILES.items()}
    res["1-2"] = dict(files=got, ok=all(v["sha256"] == v["want"] for v in got.values()))
    files = {f"splits/T1__f{k}.json": (C.SPLIT_DIR / f"T1__f{k}.json", w) for k, w in SPLIT_SHA.items()}
    files.update({n: (C.GR2_RES / n, w) for n, w in CV_SHA.items()})
    got = {n: dict(sha256=C.sha256(p) if p.is_file() else None, want=w) for n, (p, w) in files.items()}
    res["1-3"] = dict(files=got, ok=all(v["sha256"] == v["want"] for v in got.values()))
    s_x = C.sha256(C.X182) if C.X182.is_file() else None
    res["1-4"] = dict(path=str(C.X182), sha256=s_x, want=X182_SHA, ok=s_x == X182_SHA)
    code = {p: dict(sha256=C.sha256(C.REPO / p) if (C.REPO / p).is_file() else None, want=w) for p, w in CODE_SHA.items()}
    res["1-5"] = dict(code=code, ok=all(v["sha256"] == v["want"] for v in code.values()))
    s_p = C.sha256(C.P_REACTIONS) if C.P_REACTIONS.is_file() else None
    R = pd.read_csv(C.P_REACTIONS)
    P = pd.read_csv(C.PAIRS, usecols=["a_rxn", "b_rxn"])
    rxn_pairs = set(P.a_rxn.astype(int)) | set(P.b_rxn.astype(int))
    identity = (R.strain + R.inter + R.solv - R.barrier).abs()
    res["1-6"] = dict(path=str(C.P_REACTIONS), sha256=s_p, want=P_REACTIONS_SHA, n_rows=int(len(R)), n_rxn_pairs=len(rxn_pairs),
                      rxn_sets_equal=set(R.rxn_id.astype(int)) == rxn_pairs, identity_max_abs=float(identity.max()), tol=C.LABEL_IDENTITY_TOL,
                      ok=s_p == P_REACTIONS_SHA and set(R.rxn_id.astype(int)) == rxn_pairs and len(rxn_pairs) == C.N_REACTIONS
                      and float(identity.max()) <= C.LABEL_IDENTITY_TOL)
    rc_f, out_f = sh(f"cd {C.GNN3_PACKAGE} && PYTHONNOUSERSITE=1 {FU2_ENV}/bin/python -c \"import sys, torch, numpy, pandas, gnn3, "
                     "gnn3.training, gnn3.metrics; print('py', sys.version.split()[0], 'torch', torch.__version__, 'numpy', "
                     "numpy.__version__, 'pandas', pandas.__version__, 'gnn3', gnn3.__file__)\"")
    rc_e, out_e = sh(f"PYTHONNOUSERSITE=1 {ESPLEY_ENV}/bin/python -c \"import sys, sklearn, numpy, pandas, pyarrow; "
                     "print('py', sys.version.split()[0], 'sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'pandas', "
                     "pandas.__version__, 'pyarrow', pyarrow.__version__)\"")
    res["1-7"] = dict(env_d1fu2=dict(path=str(FU2_ENV), env_ok_marker=(FU2_ENV / ".d1fu2_env_ok").is_file(), rc=rc_f, out=out_f.splitlines()[-1:]),
                      env_espley=dict(path=str(ESPLEY_ENV), rc=rc_e, out=out_e.splitlines()[-1:]),
                      reactot=dict(python=sys.executable, py=sys.version.split()[0], pandas=pd.__version__),
                      ok=rc_f == 0 and "torch 2.2.1+cu118" in out_f and (FU2_ENV / ".d1fu2_env_ok").is_file() and rc_e == 0 and "sklearn 1.3.1" in out_e)
    empty = not C.AB.exists() or (C.AB.is_dir() and not any(C.AB.iterdir()))
    res["1-8"] = dict(ab=str(C.AB), absent_or_empty=empty, free_gb=free_gb, method=method, need_gb=NEED_GB, ok=empty and free_gb >= NEED_GB)
    bad = [k for k, v in res.items() if not v["ok"]]
    out = dict(spec="docs/specs/ABL3.md 1", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               all_pass=not bad, failed=bad, checks=res)
    C.write_json(C.S0_JSON, out)
    print(json.dumps(dict(all_pass=not bad, failed=bad, **{k: v["ok"] for k, v in res.items()}), indent=1))
    return 0 if not bad else 3


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(float(sys.argv[1]), sys.argv[2]))
