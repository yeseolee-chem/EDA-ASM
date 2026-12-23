#!/usr/bin/env python3
r"""ez_build.py - D1XEZ: xTB transition states in the wanted E/Z form, or on the wanted side for a bare bent dipole (D1 run environment, as analysis/deploy/g2_deploy.py).

    python ez_build.py one  <job_id> <cores> --todo todo.csv --donors donors.csv --manifest m.csv --out <root>
    python ez_build.py pool <n_parallel> <cores> --todo ... --donors ... --manifest ... --out <root>     # exit 2 = submit again

Same flow, same folders and same later stages as g2_deploy.py (stereo check, reference step, finalize_lf, keep_small). Only the
transition-state search is new, because autodE takes the form and the side from the product conformer and neither can be asked for:
  0 wanted (todo.csv): c or t = the E/Z form of the dipole; over or away = the side of its middle atom (ez_side.py), for a dipole
    without substituent, which has no form;
  1 donors: xTB transition states of the same dipole and skeleton that have it (donors.csv), most common atoms first; if none
    fits, the same dipole and skeleton letter with another substitution pattern (A, Ap, AppE, AppZ);
  2 ez_graft.graft puts the row's own substituents on the donor; starts with the wrong form, side or product stereochemistry are left out;
  3 GFN2-xTB / ALPB(water) relaxes each start with the two forming bonds held at the row's own earlier lengths;
  4 ORCA OptTS + Freq at XTB2 ALPB(water), with the keywords and the %geom blocks of D1G2 (forming bonds as modify_internal), for the two lowest (up to six
    while none has passed; then once more from starts held at the donor's lengths);
  5 run_ts.analyse (the gates of D1 and D1G2) + form or side = wanted + product stereochemistry; the lowest one that passes is kept.
No label value is read: form and side say which reaction it is (todo.csv). Atom order = the row's earlier xTB transition state.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent                    # analysis/d1x/ez
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(REPO / "analysis" / "deploy")]
import g2_deploy as GD  # noqa: E402                         setup, check_manifest, stage_stereo, copy_templates
import ez_graft as G  # noqa: E402
import ez_side  # noqa: E402

C = GD.C
N_DONORS, N_TRY = 3, 40                                   # donors used, donors tried
N_TS, MAX_TS = 2, 6                                       # ORCA searches per row: always, and while none has passed
HEADER = "! OptTS Freq XTB2 ALPB(water){block}\n{modify}%pal nprocs {n} end\n%maxcore {m}\n"   # modify = one modify_internal block per forming bond, as autodE wrote for D1G2 (D-40)


def read_ts(fr, pc, folder):
    """an xTB transition state of a D1G2 / g2_deploy job folder as ez_graft.TS (covalent bonds inside the two fragments)"""
    r = json.loads((Path(folder) / "ts_result.json").read_text())
    syms, X = pc.read_xyz(Path(folder) / "ts.xyz")
    A = set(int(i) for i in r["A_idx"])
    adj, _ = fr.bond_matrix(syms, X)
    n = len(syms)
    bonds = [(i, j) for i in range(n) for j in range(i + 1, n) if adj[i, j] and (i in A) == (j in A)]
    return G.TS(syms, X, bonds, r["formed_pairs_ts"]), sorted(A), r


def starts(t, A, old, want, donors, fr, pc, su, sc, mapped, product, side):
    """[(donor job, X)] start geometries with the wanted form or side with the product's stereochemistry, from the best donors;
    donors = [[(job, folder)], ...], a later list is used only if the lists before it gave no start"""
    _, bb, dip = su.dipole_backbone(mapped)               # not from ts_result.json, where a row that RDKit could not read lacks it
    q = int(old.get("charge_dipole") or 0)
    bonds = t.bonds | set(t.forms)

    def keep(X):
        try:
            tag = side(t.syms, X) if want in ez_side.SIDES.values() else su.config_tags(su.xyz_block_from_atoms([t.syms[i] for i in A], X[A]), dip, bb, q)[0]
        except Exception:                                 # noqa: BLE001  (a start that cannot be read is no start)
            return False
        return tag == want and sc.perceive(t.syms, X, bonds, product)["status"] == "match"

    used, out = [], []
    for tier in donors:                                   # same skeleton first; the other substitution patterns only if needed
        pool = []
        for job, folder in tier:
            try:
                d = read_ts(fr, pc, folder)[0]
            except (OSError, ValueError, KeyError):
                continue
            pool.append((-G.n_common(t, d), job, d))
        for nc, job, d in sorted(pool, key=lambda p: p[:2])[:N_TRY]:
            S = G.graft(t, d, keep=keep) if nc <= -5 else []
            if S:
                used.append(dict(job_id=job, common_atoms=-nc, starts=len(S)))
                out += [(job, X) for _, X in S]
            if len(used) >= N_DONORS:
                break
        if used:
            break
    return used, out, keep


def search(GA, cfg, job, jd, cores, want, src, donors, res, core):
    """fills res and writes ts.xyz; RT.StageFail when no candidate passes; core = (dipole, skeleton)"""
    pc, RT, OD = GA.pc, GA.RT, GA.OD
    fr, _ = pc.import_repo_modules(cfg)
    sys.path.insert(0, str(GA.G.D1_RUN))
    import stereo_check as sc
    su = RT.su
    t, A, old = read_ts(fr, pc, src)

    def side(syms, X):
        return ez_side.side(syms, X, t.forms, *core)
    used, pool, keep = starts(t, A, old, want, donors, fr, pc, su, sc, job["mapped_smiles"], job["product_smiles"], side)
    log = dict(want=want, source=str(src), before=[old.get("ts_dipole_config"), side(t.syms, t.xyz)], donors=used, n_starts=len(pool), relaxed=[], candidates=[])
    res["ez"] = log
    if not pool:
        raise RT.StageFail("no start geometry with the wanted form or side")
    wd, reacs = jd / "ts", [pc.read_xyz(Path(src) / f"r_{x}_autode.xyz") for x in ("dipole", "dipolarophile")]
    own = [float(np.linalg.norm(t.xyz[i] - t.xyz[j])) for i, j in t.forms]
    best = None                                           # (energy, folder, ts_result fields)
    for name, lengths in (("own", own), ("donor", None)):  # held at the row's own earlier forming lengths; if nothing passes,
        with ThreadPoolExecutor(cores) as ex:              # at the donor's
            H = list(ex.map(lambda k: G.hold(t.syms, pool[k][1], t.forms, int(job["charge"]), wd / f"{name}{k}", lengths),
                            range(len(pool))))
        U = [(e, X) for e, X in G.distinct([h for h in H if h]) if keep(X)]
        log["relaxed"].append(dict(held=name, n=sum(h is not None for h in H), n_distinct=len(U)))
        for k, (e, X) in enumerate(U[:MAX_TS]):
            if k >= N_TS and best is not None:
                break
            d = wd / f"opt_{name}{k}"
            d.mkdir(parents=True, exist_ok=True)
            OD.write_inp(d / "ts.inp", HEADER.format(block=cfg["ts_stage"]["orca_optts_block"], modify=OD.modify_blocks(t.forms), n=cores, m=cfg["maxcore_mb"]), t.syms,
                         X, charge=int(job["charge"]), mult=int(job["mult"]))
            text = OD.run(cfg, d / "ts.inp").read_text(errors="replace")
            rec = dict(name=d.name, start_eh=e, e_ts_eh=OD.last_fspe(text), fail=None)
            log["candidates"].append(rec)
            if not (OD.terminated(text) and OD.opt_converged(text) and (d / "ts.hess").is_file()):
                rec["fail"] = "ORCA OptTS did not finish"
                continue
            ts = pc.read_xyz(d / "ts.xyz")
            imag, mode = OD.imag_and_mode(d / "ts.hess")
            r = dict(res)
            try:
                RT.analyse(cfg, job, d, r, dict(ts=ts, reacs=reacs, prod=None, imag=imag, mode=mode), fr)
                got = side(*ts) if want in ez_side.SIDES.values() else r.get("ts_dipole_config")
                if got != want:
                    raise RT.StageFail(f"form or side after the search is {got}")
                if not keep(ts[1]):
                    raise RT.StageFail("product stereochemistry after the search")
            except RT.StageFail as err:
                rec["fail"] = str(err)
                continue
            if best is None or rec["e_ts_eh"] < best[0]:
                best = (rec["e_ts_eh"], d, r)
        if best is not None:
            break
    if best is None:
        raise RT.StageFail("no candidate passed: " + "; ".join(str(c["fail"]) for c in log["candidates"]))
    log["kept"] = best[1].name
    res.update(best[2])
    pc.write_xyz(jd / "ts.xyz", *pc.read_xyz(best[1] / "ts.xyz"), f"{job['job_id']} TS")
    for x in ("dipole", "dipolarophile"):
        shutil.copy(best[1] / f"r_{x}_autode.xyz", jd / f"r_{x}_autode.xyz")


def stage_ts(GA, cfg, job, jd, cores, want, src, donors, core):
    pc, RT = GA.pc, GA.RT
    res = dict(job_id=job["job_id"], kind=job["kind"], ts_id=job["ts_id"], rxn_smiles=job["rxn_smiles"], engine="graft + ORCA OptTS",
               dry_xtb=False, level="XTB2 ALPB(water)", n_cores=cores, code="analysis/d1x/ez/ez_build.py")
    t0, fail = time.time(), None
    try:
        search(GA, cfg, job, jd, cores, want, src, donors, res, core)
    except RT.StageFail as e:
        fail = str(e)
    except Exception as e:                                # noqa: BLE001
        res["traceback"], fail = traceback.format_exc(), f"{type(e).__name__}: {e}"
    res.update(wall_s=time.time() - t0, attempts=[dict(attempt=1, wall_s=time.time() - t0, fail=fail)])
    pc.write_json(jd / "ts_result.json", res)
    pc.mark_fail(jd, "ts", fail) if fail else pc.mark_done(jd, "ts")
    return fail is None


def tables(a):
    import pandas as pd
    todo = pd.read_csv(a.todo, dtype=str).set_index("job_id")
    don = pd.read_csv(a.donors, dtype=str)
    return todo, don


def cmd_one(a):
    import yaml
    M = GD.setup(a.out)
    GA, FL, root = M["GA"], M["FL"], M["root"]
    GD.copy_templates(root)
    manifest, T, cores = GD._abs(a.manifest), a.job_id, int(a.cores)
    todo, don = tables(a)
    w = todo.loc[T]
    job = GA.pc.load_job(T, manifest)
    fin, rk = root / "g2lf_final", FL.rxn_key(job)
    if FL.marker(fin / str(rk)) is not None:
        print(f"{T}: final exists, skip", flush=True)
        return 0
    os.environ["SLURM_CPUS_PER_TASK"] = os.environ["OMP_NUM_THREADS"] = str(cores)
    local = GD._abs(os.environ.get("TMPDIR", "/tmp")) / f"d1ez_{os.getpid()}"
    cfg = yaml.safe_load(Path(GA.CONFIG).read_text())
    cfg["scratch"] = str(local)
    os.environ.setdefault("XTB_BIN", str(cfg["xtb_bin"]))
    local.mkdir(parents=True, exist_ok=True)
    cfg_path = local / "config_ez.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    jd = GA.pc.job_dir(cfg, T)
    by_side = w.want in ez_side.SIDES.values()
    d = don[(don.dipole == w.dipole) & (don.side if by_side else don.form).eq(w.want) & (don.job_id != T) & (don.skeleton.str[0] == w.skeleton[0])]
    near, bare = d.skeleton == w.skeleton, d.bare == "True"              # a bare dipole first takes a bare donor
    tiers = [list(x[["job_id", "folder"]].itertuples(index=False, name=None)) for x in ((d[near & bare], d[near & ~bare], d[~near]) if by_side else (d[near], d[~near]))]
    times = {}
    try:
        t = time.time()
        ok = stage_ts(GA, cfg, job, jd, cores, w.want, w.src, tiers, (w.dipole, w.skeleton))
        times["ts"] = time.time() - t
        if ok:
            t = time.time(); ok = GD.stage_stereo(GA, cfg_path, job, jd, manifest); times["stereo"] = time.time() - t  # noqa: E702
        if ok:
            t = time.time(); ok = GA.stage_ref(cfg, job, jd); times["ref"] = time.time() - t  # noqa: E702
        os.chdir(local)
        t = time.time()
        st = FL.finalize_lf(job, jd, fin, cores)
        times["finalize"] = time.time() - t
        (jd / "deploy_times.json").write_text(json.dumps(dict(job_id=T, rxn_key=str(rk), status=st, cores=cores, wall_s=times,
                                              core_h={k: v * cores / 3600 for k, v in times.items()}, code="analysis/d1x/ez/ez_build.py"), indent=1))
        GA.keep_small(jd, root / "jobs" / T)
    finally:
        os.chdir("/")
        shutil.rmtree(local, ignore_errors=True)
    print(f"{T}: {st}  {json.dumps({k: round(v) for k, v in times.items()})}", flush=True)
    return 0


def cmd_pool(a):
    M = GD.setup(a.out)
    FL, root = M["FL"], M["root"]
    GD.copy_templates(root)
    man = GD.check_manifest(GD._abs(a.manifest)).set_index("job_id")
    todo, _ = tables(a)
    miss = [T for T in todo.index if T not in man.index]
    if miss:
        C.stop(f"job ids not in {a.manifest}: {miss[:10]}")
    fin = root / "g2lf_final"
    print(f"[ez_build pool] {len(todo)} reactions, {a.n_parallel} at a time x {a.cores} cores, root {root}", flush=True)

    def one(T):
        rk = FL.rxn_key(dict(man.loc[T], job_id=T))
        if FL.marker(fin / str(rk)) is not None:
            return T, "skip"
        if time.time() - GD.T0 > GD.STOP_AFTER_H * 3600:
            return T, "not_started"
        log = root / "logs" / "rxn" / f"{T}.log"
        C.assert_write_ok(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "w") as f:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "one", T, str(a.cores), "--todo", str(a.todo), "--donors",
                                str(a.donors), "--manifest", str(a.manifest), "--out", str(root)], stdout=f, stderr=subprocess.STDOUT)
        return T, FL.marker(fin / str(rk)) or f"error rc={r.returncode}"

    res = {}
    with ThreadPoolExecutor(max_workers=int(a.n_parallel)) as ex:
        for fu in as_completed([ex.submit(one, T) for T in todo.index]):
            T, s = fu.result()
            res[s] = res.get(s, 0) + 1
            print(f"  {T}: {s}  ({sum(res.values())}/{len(todo)}, {time.time() - GD.T0:.0f} s)", flush=True)
    print(f"[ez_build pool] {res}", flush=True)
    return 2 if res.get("not_started") or any(k.startswith("error") for k in res) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1, p2 = sub.add_parser("one"), sub.add_parser("pool")
    p1.add_argument("job_id")
    p2.add_argument("n_parallel", type=int)
    for p in (p1, p2):
        p.add_argument("cores", type=int)
        for k in ("todo", "donors", "manifest", "out"):
            p.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    return cmd_one(a) if a.cmd == "one" else cmd_pool(a)


if __name__ == "__main__":
    sys.exit(main())
