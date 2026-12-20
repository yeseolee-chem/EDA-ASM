#!/usr/bin/env python3
"""test_precise.py - WETLAB_SELECT Phase A test of precise.py on synthetic ORCA / CREST outputs (no quantum chemistry).

    python test_precise.py      # reactot env; needs results/A_grid.csv and analysis/d1x/results (geometries, labels)

1. A temporary $WL / results tree; plan 'probe' for a synthetic bundle; stand-in label-level TS geometries = real D1X
   nitrone TS (C-aryl rows of the same skeleton), relabelled to the probe job ids.
2. crest -> fake crest_conformers.xyz (2 conformers + the seed); opt -> fake OptTS / Opt outputs (one imaginary mode
   along both forming bonds for TS, none for reactants; chosen energies); sp -> fake gas DFT / DLPNO outputs.
3. assemble: every reaction barrier = an independent recomputation from the fake numbers (Boltzmann sums written out
   here), channel closure exact, nitrone reference isomer = the one with the lower ensemble G.
4. gate g3a on a synthetic set0 table: the only solvent pair that can pass is (toluene, dmso).
Exit 0 = PASS.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import tarfile  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="wl_test_"))
RES0 = Path(os.environ.get("WL_RESULTS", HERE / "results"))
os.environ.update(WL_BASE=str(TMP / "wl"), WL_RESULTS=str(TMP / "results"))
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402
import precise as P  # noqa: E402

D1X = W.REPO / "analysis" / "d1x" / "results"
FAKE_HEAD = "               * O   R   C   A *\n"
FAKE_TAIL = "                             ****ORCA TERMINATED NORMALLY****\n"


def fake_out(E, freqs=None, mode=None, smd=False, opt=False):
    s = FAKE_HEAD
    if smd:
        s += f"Total Energy after SMD CDS correction =   {E:.10f} Eh\n"
    s += f"FINAL SINGLE POINT ENERGY      {E:.10f}\n"
    if opt:
        s += "                    *** THE OPTIMIZATION HAS CONVERGED ***\n"
    if freqs is not None:
        s += "-----------------------\nVIBRATIONAL FREQUENCIES\n-----------------------\n\n"
        s += "Scaling factor for frequencies =  1.000000000  (already applied!)\n\n"
        s += "".join(f"   {i:4d}:   {f:12.2f} cm**-1\n" for i, f in enumerate(freqs))
        s += "\n------------\nNORMAL MODES\n------------\n\n"
        n3 = len(freqs)
        M = np.zeros((n3, n3))
        if mode is not None:
            M[:, 6] = mode
        for c0 in range(0, n3, 6):
            cols = list(range(c0, min(n3, c0 + 6)))
            s += "      " + "".join(f"{c:11d}" for c in cols) + "\n"
            for i in range(n3):
                s += f"  {i:5d}  " + "".join(f"{M[i, c]:11.6f}" for c in cols) + "\n"
        s += "\n-----------\nIR SPECTRUM\n-----------\n"
    return s + FAKE_TAIL


def done(d, out, xyz=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "out.txt").write_text(out)
    if xyz is not None:
        (d / "in.xyz").write_text(xyz)
    (d / ".done").write_text("")
    (d / ".cost").write_text("16 3600\n")


def main() -> int:
    fails = []
    (TMP / "results").mkdir(parents=True)
    shutil.copy(RES0 / "A_grid.csv", TMP / "results" / "A_grid.csv")
    g = pd.read_csv(TMP / "results" / "A_grid.csv", keep_default_na=False, dtype=str)
    y0, yi = "p-Cl", "p-OMe"
    W.write_json(W.RES / "E_G1.json", dict(Y0={y0: dict(s_star=0.145)}, passed=[y0]))
    W.write_json(W.RES / "E_G2.json", dict(passed=[f"{y0}|{yi}"]))
    # label-level table: every TS of the two probe reactions ok; barriers so that one label is > 4 kcal/mol above
    rows = []
    for core in ("8A", "8B"):
        gg = g[(g.core == core) & (g.R1 == "Ph") & (g.R2 == y0)].sort_values("job_id")
        for i, r in enumerate(gg.itertuples()):
            rows.append(dict(job_id=r.job_id, core=core, R1="Ph", R2=y0, label=r.label, status="ok",
                             barrier=10.0 + (5.0 if i == len(gg) - 1 else 0.5 * i), strain=0, inter=0, solv=0))
    pd.DataFrame(rows).to_csv(W.RES / "E_labels_3ch.csv", index=False)
    # stand-in TS geometries + records from D1X nitrone C-aryl rows of the same skeleton
    lab = json.load(open(D1X / "labels_d1x.json"))
    src = {sk: [r for r in lab if r["dipole"] == "nitrone" and r["skeleton"] == sk and r["R1"].startswith("p-")
                and r["ts_dipole_config"] == "t"] for sk in ("A", "B")}
    recs = []
    with tarfile.open(D1X / "geometries_d1x.tar.gz") as t:
        for i, r in enumerate(rows):
            s = src[r["core"][1]][0]
            d = P.AGG / "geometries" / r["job_id"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "ts.xyz").write_bytes(t.extractfile(f"geometries/{s['job_id']}/ts.xyz").read())
            recs.append(dict(job_id=r["job_id"], ts_id=s["ts_id"], formed_pairs_ts=s["formed_pairs_ts"],
                             formed_d1=s["formed_d1"], formed_d2=s["formed_d2"]))
    P.R_LABELS.parent.mkdir(parents=True, exist_ok=True)
    P.R_LABELS.write_text(json.dumps(recs))

    assert P.cmd_plan("probe", 0, None) == 0
    plan = P.load_plan("probe")
    n_seeds = sum(len(r["seeds"]) for r in plan["reactions"])
    if n_seeds != len(rows) - 2:
        fails.append(f"plan window: {n_seeds} seeds of {len(rows)} (expected the 2 far labels dropped)")
    assert P.cmd_crest("probe") == 0
    rng = np.random.default_rng(1)
    for d in (TMP / "wl" / "precise").rglob("crest"):
        el, X = P.read_xyz(d / "start.xyz")
        txt = ""
        for k in range(2):
            Y = X + rng.normal(0, 0.01, X.shape) * (k > 0)
            txt += P.xyz_text(el, Y, f"{-50.0 - 0.001 * k:.6f}")
        (d / "crest_conformers.xyz").write_text(txt)
        (d / ".done").write_text("")
    assert P.cmd_opt("probe") == 0
    # fake opt outputs: TS conformer k of seed j: E_smd = -1000 + 0.6 k + 0.3 j kcal (as Eh), mode along forming bonds
    truth_ts = {}
    for r in plan["reactions"]:
        for j, job in enumerate(r["seeds"]):
            base = P.ts_dirs(job, r["solvent"])
            sd = W.read_json(base / "seed.json")
            for c in P.conf_dirs(base):
                k = int(c.name[1:])
                el, X = P.read_xyz(c / "opt" / "start.xyz")
                n3 = 3 * len(el)
                mode = np.zeros(n3)
                for a, b in sd["pairs"]:
                    e = (X[a] - X[b]) / np.linalg.norm(X[a] - X[b])
                    mode[3 * a:3 * a + 3] += 0.3 * e
                    mode[3 * b:3 * b + 3] -= 0.3 * e
                fr = [0.0] * 6 + [-420.0] + list(np.round(np.linspace(30, 3200, n3 - 7), 2))
                E = (-1000.0 + (1.0 * k + 0.13 * j) / W.HARTREE_KCAL)
                done(c / "opt", fake_out(E, fr, mode, smd=True, opt=True), P.xyz_text(el, X))
                truth_ts[str(c)] = dict(E=E, fr=fr, el=el, X=X)
    truth_mol = {}
    for nm in sorted({s for r in plan["reactions"] for s in P.species_of(r)}):
        base = P.mol_dirs(nm, "toluene")
        for c in P.conf_dirs(base):
            k = int(c.name[1:])
            el, X = P.read_xyz(c / "opt" / "start.xyz")
            n3 = 3 * len(el)
            fr = [0.0] * 6 + list(np.round(np.linspace(40, 3200, n3 - 6), 2))
            off = {"Z": 0.0, "E": 2.0}.get(nm[-1], 0.0) if nm.startswith("nitrone") else 0.0
            E = -500.0 + (off + 0.8 * k) / W.HARTREE_KCAL
            done(c / "opt", fake_out(E, fr, smd=True, opt=True), P.xyz_text(el, X))
            truth_mol[str(c)] = dict(E=E, fr=fr, el=el, X=X, nm=nm)
    rc = P.cmd_sp("probe")
    if rc != 0:
        fails.append(f"sp rc {rc}")
    # fake SP outputs: gas = E_smd + 5 kcal (TS) / + 4 kcal (reactants); DLPNO = E_smd - 30 (TS: + 0.1 k), fragments
    # = fixed offsets so that strain / inter are known
    for p in (TMP / "wl" / "precise" / "tasks").glob("probe_sp.txt"):
        for d in p.read_text().split():
            d = Path(d)
            c = str(d.parent)
            if c in truth_ts:
                E = truth_ts[c]["E"]
                v = {"gas": E + 5 / W.HARTREE_KCAL, "dl": E - 30 / W.HARTREE_KCAL,
                     "f1": -600.0 + 0.2 / W.HARTREE_KCAL, "f2": -430.0 + 0.1 / W.HARTREE_KCAL}[d.name]
            else:
                E = truth_mol[c]["E"]
                v = {"gas": E + 4 / W.HARTREE_KCAL, "dl": E - 30 / W.HARTREE_KCAL}[d.name]
            done(d, fake_out(v))
    rc = P.cmd_assemble("probe")
    rx = pd.read_csv(W.RES / "F_probe_rxn.csv")
    ts = pd.read_csv(W.RES / "F_probe_ts.csv")
    # independent recomputation
    RT = W.rt()

    def gc(t):
        return P.qrrho(t["el"], t["X"], t["fr"]) + P.SS

    for r in plan["reactions"]:
        sp = P.species_of(r)
        ens = {}
        for nm in sp:
            Gs = []
            for c, t in truth_mol.items():
                if t["nm"] != nm:
                    continue
                Ed = (t["E"] - 30 / W.HARTREE_KCAL) * W.HARTREE_KCAL
                Gs.append(Ed + (-4.0) + gc(t))
            Gs = np.array(Gs)
            ens[nm] = Gs.min() - RT * math.log(np.exp(-(Gs - Gs.min()) / RT).sum())
        iso = sp[0] if ens[sp[0]] <= ens[sp[1]] else sp[1]
        Gts = []
        for job in r["seeds"]:
            for c, t in truth_ts.items():
                if f"/ts/{job}/" in c:
                    Ed = (t["E"] - 30 / W.HARTREE_KCAL) * W.HARTREE_KCAL
                    Gts.append(Ed + (-5.0) + gc(t))
        Gts = np.array(Gts)
        # duplicates: conformer 1 is a 0.01 A perturbation of conformer 0 but 0.6 kcal/mol apart -> kept; the seed (c0)
        # and conformer c1 = CREST conformer 0 = the seed geometry, 0.6 kcal/mol apart -> kept. All TS within DL_WIN?
        dG = Gts - ens[iso] - ens[sp[2]]
        m = dG.min()
        eff = m - RT * math.log(np.exp(-(dG - m) / RT).sum())
        got = rx[(rx.core == r["core"])].barrier.iloc[0]
        print(f"{r['core']}: barrier {got:.6f} independent {eff:.6f} (n TS {len(Gts)}, rows {int((ts.core == r['core']).sum())})")
        if abs(got - eff) > 1e-6:
            fails.append(f"barrier {r['core']} {got} vs {eff}")
    if (rx.closure.abs() > 1e-9).any():
        fails.append("closure")
    if not (rx.nitrone_ref == "Z").all():
        fails.append("nitrone reference isomer")
    # gate g3a on synthetic rows
    sig = W.sigma_table()
    rows = []
    for sv in W.SOLVENTS:
        for x in W.X_LABELS:
            s = sig[x]
            h = max(0.0, s - 0.145)
            if sv == "toluene":
                st, it, so = 1.0 * s + 4.0 * h, -1.0 * s - 4.0 * h, 0.5 * s
            else:
                st, it, so = 0.2 * s, 0.1 * s, (1.4 if sv == "dmso" else 0.2) * s
            rows.append(dict(core="8A", X=x, Y=y0, solvent=sv, strain=st, inter=it, solv=so, rest=0.0,
                             barrier=st + it + so + 15, major_regio="r1", major_regio_share=0.9, t_half_h_1M=1.0))
    pd.DataFrame(rows).to_csv(W.RES / "F_set0_rxn.csv", index=False)
    W.write_json(W.WP / "plans" / "set0.json", dict(Y0=y0, YI=yi, s_star=0.145, reactions=[]))
    for f in W.RES.glob("F_probe_rxn.csv"):
        f.unlink()
    P.cmd_gate("g3a")
    a = W.read_json(W.RES / "F_G3a.json")
    ch = a["chosen"]
    print(f"g3a chosen {ch and (ch['s1'], ch['s2'], round(ch['weakest'], 3))}")
    if not ch or (ch["s1"], ch["s2"]) != ("toluene", "dmso"):
        fails.append(f"g3a chose {ch}")
    print("test_precise", "PASS" if not fails else f"FAIL {fails}", f"(tree {TMP})")
    if not fails:
        shutil.rmtree(TMP)
    return 0 if not fails else 3


if __name__ == "__main__":
    sys.exit(main())
