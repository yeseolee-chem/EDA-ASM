#!/usr/bin/env python3
"""ESPF 1: start conditions 1-1 .. 1-9 (docs/specs/ESPF.md 1) -> results/S0_start.json. Copy of analysis/espb/s0_start.py.

    python analysis/espf/s0_start.py <free_gb> <method>      env_espley python; job: analysis/espf/jobs/s0.slurm (repository root)

Also checks that the constants written again in ef_common.py equal eb_common.py (spec 2-2). Exit 0 all pass, 3 = STOP.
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
import ef_common as C  # noqa: E402

BASE = "796a92004932d96ab60cd5f0bb134c3f5bd51f8c"
ABL3_SHA = {"C_ref.parquet": "4ff9e7d0a88eeb91fc11bbb3046b4a4984a2521310d49d1478b4266585dab668",
            "P_pools.json": "c14d2edb058365fded41cd8b07fc1e744b739e1ad1b7943fec09b9b0c002b338",
            "E_primary.csv": "aaeca50f268e936aebfb784a37b5c8d654388dea5da04aa59f0bb710e0f40bae"}
POOL_SHA = {"families.parquet": "57f4316cb3f048789e7d616d31ec5d5ae805adb414db03f5ca7ecabb56051939",
            "fam_train_f0.parquet": "f8eaa5e645ecf01f3268a4a248f2a7d39c95f5d601f49ace4917fe53c6c0d103",
            "fam_test_f0.parquet": "4f1cddfc6e3739a4da5f581bf840a1b4e43a7ec8c096ee7bd0babb8f19a0d419",
            "fam_train_f1.parquet": "0b89273c970edd1ce88ac7b5571c608bc90c5dd6547689c6d0ba1704fa2bafae",
            "fam_test_f1.parquet": "dcc726b504cbdc2c5ca452b0aba8378fa1ba9f263e59f025996f214ccaa23e22",
            "fam_train_f2.parquet": "1a767dbd31e5f5b28fdf29a7bcc01d8861b614246ce0d378f171bd2f1a7fc398",
            "fam_test_f2.parquet": "151d6ab1b773775b425b7bba448eae1814379234f8969faca893e386ccef12c9",
            "fam_train_f3.parquet": "006c8a29f5cbe6c882f55a85608e5214cfa0bc020966a778c511439204be8bc8",
            "fam_test_f3.parquet": "43361e18eb8382c767b18be2c2c0f28135feba8c443c6110c300f8bf18f0128f",
            "fam_train_f4.parquet": "75a5bc9311ba478060711e0df0e9e90a90344afe4b6fb0dc9efa4068a7fdb79f",
            "fam_test_f4.parquet": "dbdfdede385730bfffa4c01d1acea59b432795ebac9de3fdd314dbdba9b8c91b"}
C_FAM_SHA = "96ca11f8cdb73aefa7b1f7b725bb68b3aed6887c402e11a82f93515bc96a82cb"
ESPB_SHA = {"C_reactions.parquet": "a7c2f1f4be48c9747c837c4561cfe223b75ab3d1dc32de8382d20265434ec070",
            "C_predictions.parquet": "830dd8fc22d07e89511e5b62e54ca6eefe0196241776ac8015858990712bbdf7",
            "C_espb.parquet": "65d07645f4a83cc4f754c71b4c15f395e431a567d1470d250c7215892a209f9b",
            "C_selection.csv": "9648ec120e2213a5f5cb0b896b6747463c37710bfbc4cbbf759163e3e751c886",
            "P_reactions.csv": "085306551a5621fec2e7c017c589c7c0639dc066bd5cc96d236e219feb6bff1e",
            "P_inner_folds.csv": "cf94c9c02b34615312bff7fb4928f994cd4f97e3416b45db8ccac718733255ee"}
X46_SHA = "e9163ce9586e17be3ad937c7b4932fc2c9ea144e7419f5f5c7feec24b26c89b4"
FU2_ENV = Path("/gpfs/tmp_cpu2/yeseo1ee/d1_pair/fu2/env_d1fu2")
NEED_GB = 40


def git(*a):
    r = subprocess.run(["git", "-C", str(C.REPO), *a], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def sh(cmd, timeout=600):
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout, errors="replace")
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:                                                    # noqa: BLE001
        return -1, f"{type(e).__name__}: {e}"


def unit_fingerprints():
    """1-7: every ESPB unit json carries the fingerprint ESPB's code computes today (ea_train / eb_train imported read only)."""
    C.path_setup()
    import ea_train as EA
    import eb_train as EB
    ea_bad, eb_bad, n_ea, n_eb = [], [], 0, 0
    for m in C.MODELS:
        for t in C.TARGETS_EA:
            for k in range(C.N_FOLDS):
                f = C.UNITS_EA / f"{m}__{t}__f{k}"
                if not (f.with_suffix(".json").is_file() and f.with_suffix(".parquet").is_file()):
                    ea_bad.append(f"{f.name}: missing")
                    continue
                n_ea += 1
                u = dict(model=m, target=t, fold=k)
                if C.read_json(f.with_suffix(".json")).get("fingerprint") != EA.fingerprint(u):
                    ea_bad.append(f"{f.name}: fingerprint")
        for t in C.CHANNELS:
            for k in range(C.N_FOLDS):
                f = C.UNITS_EB / f"{m}__{t}__f{k}"
                if not (f.with_suffix(".json").is_file() and f.with_suffix(".parquet").is_file()):
                    eb_bad.append(f"{f.name}: missing")
                    continue
                n_eb += 1
                u = dict(arm="EB", model=m, target=t, fold=k)
                tr, te = EB.masks(u)
                if C.read_json(f.with_suffix(".json")).get("fingerprint") != EB.fingerprint(u, tr, te):
                    eb_bad.append(f"{f.name}: fingerprint")
    code = {p: C.sha256(C.ESPB_DIR / p) for p in ("eb_common.py", "ea_train.py", "eb_train.py")}
    return dict(n_ea=n_ea, n_eb=n_eb, ea_problems=ea_bad[:20], eb_problems=eb_bad[:20], espb_code_sha256=code,
                ok=n_ea == 125 and n_eb == 100 and not ea_bad and not eb_bad)


def main(free_gb: float, method: str) -> int:
    res = {}
    rc_o, o = git("rev-parse", "origin/abl3")
    in_origin = git("merge-base", "--is-ancestor", BASE, "origin/abl3")[0] == 0
    in_head = git("merge-base", "--is-ancestor", BASE, "HEAD")[0] == 0
    report = C.ABL3_REPORT.read_text()
    rows = [l for l in report.split("## 2.")[0].splitlines() if l.startswith("| ") and not l.startswith("| 단계") and not l.startswith("|---")]
    stages = len(rows) >= 20 and all(("| 통과" in l or "| pass" in l) and "STOP" not in l for l in rows)
    res["1-1"] = dict(origin_abl3=o, base=BASE, base_is_ancestor_of_origin=in_origin, base_is_ancestor_of_HEAD=in_head,
                      head=git("rev-parse", "HEAD")[1], branch=git("rev-parse", "--abbrev-ref", "HEAD")[1],
                      run_report_stage_rows=len(rows), run_report_all_pass=stages, ok=rc_o == 0 and in_origin and in_head and stages)
    got = {n: dict(sha256=C.sha256(C.ABL3_RES / n) if (C.ABL3_RES / n).is_file() else None, want=w) for n, w in ABL3_SHA.items()}
    res["1-2"] = dict(files=got, ok=all(v["sha256"] == v["want"] for v in got.values()))
    pools = C.read_json(C.ABL3_P_POOLS)
    recorded = {Path(p).name: v["sha256"] for p, v in pools["tables"].items()} if "tables" in pools else {}
    recorded_fam = pools.get("families", {}).get("sha256")
    got = {}
    for n, w in POOL_SHA.items():
        p = C.AB_P / n
        s = C.sha256(p) if p.is_file() else None
        rec = recorded_fam if n == "families.parquet" else recorded.get(n)
        got[n] = dict(sha256=s, want=w, p_pools=rec, ok=s == w == rec)
    res["1-3"] = dict(files=got, ok=all(v["ok"] for v in got.values()))
    s_c = C.sha256(C.AB_C_FAM) if C.AB_C_FAM.is_file() else None
    idx = C.read_json(C.ABL3_C_FAM_INDEX)
    res["1-4"] = dict(path=str(C.AB_C_FAM), sha256=s_c, want=C_FAM_SHA, c_fam_index=idx.get("sha256"), n_rows=idx.get("n_rows"),
                      ok=s_c == C_FAM_SHA == idx.get("sha256"))
    got = {n: dict(sha256=C.sha256(C.ESPB_RES / n) if (C.ESPB_RES / n).is_file() else None, want=w) for n, w in ESPB_SHA.items()}
    res["1-5"] = dict(files=got, ok=all(v["sha256"] == v["want"] for v in got.values()))
    s_x = C.sha256(C.X46) if C.X46.is_file() else None
    p_rep = C.read_json(C.ESPB_P_REPORT)
    x_rec = (p_rep.get("outputs") or {}).get(str(C.X46))
    res["1-6"] = dict(path=str(C.X46), sha256=s_x, want=X46_SHA, espb_p_report=x_rec, ok=s_x == X46_SHA == x_rec)
    res["1-7"] = unit_fingerprints()
    from importlib.metadata import PackageNotFoundError, version

    def ver(k):
        try:
            return version(k)
        except PackageNotFoundError:
            return None
    vers = {k: ver(k) for k in ("scikit-learn", "tensorflow", "keras", "keras_tuner", "numpy", "pandas", "scipy", "pyarrow", "joblib")}
    rc_f, out_f = sh(f"cd {C.GNN3_PACKAGE} && PYTHONNOUSERSITE=1 {FU2_ENV}/bin/python -c \"import sys, numpy, pandas, gnn3.metrics as M; "
                     "print('py', sys.version.split()[0], 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'metrics', M.__file__)\"")
    res["1-8"] = dict(env_espley=dict(python=sys.executable, py=sys.version.split()[0], versions=vers),
                      env_d1fu2=dict(path=str(FU2_ENV), env_ok_marker=(FU2_ENV / ".d1fu2_env_ok").is_file(), rc=rc_f, out=out_f.splitlines()[-1:]),
                      ok=vers["scikit-learn"] == "1.3.1" and vers["tensorflow"] == "2.16.1" and vers["keras"] == "3.3.3" and bool(vers["keras_tuner"])
                      and rc_f == 0 and (FU2_ENV / ".d1fu2_env_ok").is_file())
    # 2-2: the constants written again in ef_common = eb_common (import, read only)
    C.path_setup()
    import eb_common as EBC
    pairs = {k: (getattr(C, k), getattr(EBC, k)) for k in ("SEED", "CV_SEED", "TUNE_SEED", "N_INNER", "SCALE_EPS", "ANTISYM_TOL", "ANTISYM_N",
                                                          "GAMMAS", "SVR_C", "SVR_EPS", "NN_SIZE", "EB_RIDGE_ALPHA", "EB_KRR_ALPHA", "MODELS",
                                                          "CHANNELS", "TARGETS_EA", "N_FOLDS")}
    pairs["NN_FINAL_SEEDS"] = (list(C.NN_FINAL_SEEDS), list(EBC.NN_FINAL_SEEDS))
    pairs["BOOT_SEED=SEED"] = (C.BOOT_SEED, EBC.SEED)                       # eb_common bootstraps with SEED (= gnn3 BOOTSTRAP_SEED)
    pairs["EA_PARTS=TARGETS_EB"] = (sorted(C.EA_PARTS), sorted(EBC.TARGETS_EB))
    import r6_nn as NN
    pairs["NN_EPOCHS"] = (C.NN_EPOCHS, NN.FIT["epochs"])
    pairs["NN_BATCH"] = (C.NN_BATCH, NN.FIT["batch_size"])
    res["2-2"] = dict(constants={k: dict(ef_common=a, eb_common=b, equal=a == b) for k, (a, b) in pairs.items()}, ok=all(a == b for a, b in pairs.values()))
    empty = not C.EF.exists() or (C.EF.is_dir() and not any(C.EF.iterdir()))
    res["1-9"] = dict(ef=str(C.EF), absent_or_empty=empty, free_gb=free_gb, method=method, need_gb=NEED_GB, ok=empty and free_gb >= NEED_GB)
    bad = [k for k, v in res.items() if not v["ok"]]
    out = dict(spec="docs/specs/ESPF.md 1", written=time.strftime("%Y-%m-%d %H:%M:%S"), slurm_job=os.environ.get("SLURM_JOB_ID"),
               all_pass=not bad, failed=bad, checks=res)
    C.write_json(C.S0_JSON, out)
    print(json.dumps(dict(all_pass=not bad, failed=bad, **{k: v["ok"] for k, v in res.items()}), indent=1))
    return 0 if not bad else 3


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(float(sys.argv[1]), sys.argv[2]))
