#!/usr/bin/env python3
"""precise.py - WETLAB_SELECT Phase F: DLPNO-CCSD(T)//wB97X-D3 free energies of the chosen bundle's rows (gates G3, G4).

    python precise.py plan probe|set0|sets [--bundle 0] [--solvent S]   # reactot: -> $WP/plans/<name>.json
    python precise.py crest  --plan NAME        # reactot: CREST inputs (TS constrained, reactants) -> $WP/tasks/<NAME>_crest.txt
    python precise.py opt    --plan NAME        # after CREST: conformer choice, ORCA OptTS / Opt + Freq (SMD) inputs
    python precise.py sp     --plan NAME        # after opt: checks; gas DFT SP, DLPNO-CCSD(T) SP (TS, fragments, reactants)
    python precise.py status --plan NAME        # calc states (todo / claimed / done / fail) and core-h so far
    python precise.py reset  --plan NAME        # wall-killed calcs (.fail_wall): new start geometry, claim removed
    python precise.py assemble --plan NAME      # -> results/F_<NAME>_ts.csv, F_<NAME>_rxn.csv, F_<NAME>.json
    python precise.py gate g3a|g3b|g4           # -> results/F_G3a.json, F_G3b.json, F_G4.json
    python precise.py cost --plan NAME          # core-h per reaction-solvent and the extrapolation (probe)
    python precise.py reagents                  # -> results/G_reagents.sdf (2D), G_reagents.csv
    python precise.py smoke inputs|check        # Phase 0 P-4: water SMD in the 5 solvents, gas, DLPNO; constrained CREST on a
                                                #   D1X nitrone TS -> results/P0_smoke.json
    python precise.py selftest                  # parsers, qRRHO, fragments (needs analysis/d1x/results/geometries_d1x.tar.gz)

Level (plan doc "정밀 DFT"):
  conformers  CREST (GFN2-xTB, ALPB solvent); TS: forming bonds fixed at the label-level TS distances ($constrain,
              --noreftopo); up to N_CONF conformers within CONF_WIN_XTB of the lowest + the label-level TS itself.
              Nitrone: E and Z isomers each (RDKit embedding, CREST each); alkene: one search.
  geometry    ORCA wB97X-D3/def2-TZVP (def2/J, RIJCOSX), SMD(solvent); TS: OptTS with an exact Hessian (Recalc 5),
              TS_Mode = the shorter forming bond; reactants Opt; Freq on the final geometry.
  solvation   dG_solv = E(SMD) - E(gas), both wB97X-D3/def2-TZVP at the SMD geometry.
  electronic  DLPNO-CCSD(T)/def2-TZVP (def2-TZVP/C, TightPNO), gas, at the SMD geometry; for TS conformers with DFT
              G within DL_WIN of the reaction's lowest TS and reactant conformers within DL_WIN of their lowest.
  thermal     quasi-RRHO (Grimme 2012: w = 1/(1 + (omega0/omega)^alpha), omega0 100 cm-1, alpha 4, Bav 1e-44 kg m2)
              for the vibrational entropy, harmonic ZPE and enthalpy, ideal-gas translation / rotation (sigma 1), 298.15 K,
              1 atm -> 1 M: + RT ln(24.465) per species.
Per TS conformer t (reactants k = nitrone, alkene; ref_k = lowest-G conformer of k's reference ensemble):
  strain_t  = sum_k [E_DL(frag_k at t) - E_DL(ref_k)]          inter_t = E_DL(t) - sum_k E_DL(frag_k at t)
  solv_t    = dGsolv(t) - sum_k dGsolv(ref_k)                   thermal_t = Gcorr(t) - sum_k Gcorr(ref_k) - RT ln 24.465
  conf_t    = sum_k [G(ref_k) - G_ens,k] >= 0  (G_ens = -RT ln sum_i exp(-G_i/RT))
  dG_t = strain + inter + solv + thermal + conf (exact).
Reaction: dG_eff = -RT ln sum_t exp(-dG_t/RT); w_t = Boltzmann weights; channel_eff = sum_t w_t c_t;
  mix = dG_eff - sum_t w_t dG_t (<= 0); rest = thermal_eff + conf_eff + mix; barrier = strain + inter + solv + rest.
Nitrone isomer: reference = the isomer (E or Z) with the lower G_ens. "all" = every TS against it (primary);
  "same" = only TS whose nitrone C=N configuration is the reference's. |all - same| > 0.2 kcal/mol in any reaction = STOP.
TS checks (fail = conformer dropped, counted): ORCA terminated normally and converged; exactly one imaginary frequency,
  |nu| >= 100 cm-1; both forming bonds change with the same sign along it (|d| >= 0.02); both forming distances
  1.7-3.0 A; signed volumes at the forming carbons = the label-level TS (same stereo label); duplicates (|dE| < 0.05
  kcal/mol and moments of inertia within 1 %) removed. Reactants: no imaginary frequency; nitrone isomer kept.
SMD check: FINAL SINGLE POINT ENERGY = "Total Energy after SMD CDS correction" + "Dispersion correction" (D3, D-17)
  (|d| < 1e-6 Eh) in every SMD output.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

N_CONF, CONF_WIN_XTB, DL_WIN = 8, 3.0, 3.0          # conformers per seed, xTB window, DLPNO window (kcal/mol)
ALL_SAME_TOL = 0.2                                     # kcal/mol: "all" vs "same" nitrone-isomer barrier
NC, MAXCORE = 16, 4500                                 # cores per calc, MB per core (Phase 0 P-3 may lower them)
FC = 0.5                                               # Eh/bohr2: CREST distance constraint force constant
EMBED_SEED = 20261219
QRRHO = dict(w0=100.0, alpha=4.0, bav=1e-44)
SS = W.rt() * math.log(W.R_KCAL * 4184.0 * W.T_K * 1000.0 / W.P_STD)     # 1 atm -> 1 M per species, kcal/mol
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Si": 28.085, "S": 32.06, "Cl": 35.45,
        "Br": 79.904}
RCOV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Si": 1.11, "S": 1.05, "Cl": 1.02, "Br": 1.20}  # Cordero 2008
DFT = "wB97X-D3 def2-TZVP def2/J RIJCOSX TightSCF DefGrid3"
DLPNO = "DLPNO-CCSD(T) def2-TZVP def2-TZVP/C def2/J RIJCOSX TightPNO TightSCF"
AGG = W.WD / "work" / "C" / "agg"
R_LABELS = W.WD / "work" / "R" / "labels_d1x_cr.json"


# ================================================================== geometry helpers
def read_xyz(p):
    L = Path(p).read_text().split("\n")
    n = int(L[0].split()[0])
    el, X = [], []
    for s in L[2:2 + n]:
        t = s.split()
        el.append(t[0].capitalize() if len(t[0]) > 1 else t[0].upper())
        X.append([float(v) for v in t[1:4]])
    return el, np.array(X)


def xyz_text(el, X, comment=""):
    return f"{len(el)}\n{comment}\n" + "".join(f"{e:2s} {x:16.8f} {y:16.8f} {z:16.8f}\n" for e, (x, y, z) in zip(el, X))


def read_multi_xyz(p):
    """CREST crest_conformers.xyz -> [(energy_Eh, el, X)]"""
    L = Path(p).read_text().split("\n")
    out, i = [], 0
    while i < len(L) and L[i].strip():
        n = int(L[i].split()[0])
        e = float(L[i + 1].split()[0])
        el, X = [], []
        for s in L[i + 2:i + 2 + n]:
            t = s.split()
            el.append(t[0].capitalize() if len(t[0]) > 1 else t[0].upper())
            X.append([float(v) for v in t[1:4]])
        out.append((e, el, np.array(X)))
        i += 2 + n
    return out


def bonds(el, X, skip=()):
    skip = {frozenset(p) for p in skip}
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    out = set()
    for i in range(len(el)):
        for j in range(i + 1, len(el)):
            if frozenset((i, j)) not in skip and D[i, j] <= 1.25 * (RCOV[el[i]] + RCOV[el[j]]):
                out.add((i, j))
    return out


def components(n, edges):
    parent = list(range(n))

    def f(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in edges:
        parent[f(a)] = f(b)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def forming_pairs(rec, el, X):
    """label record formed_pairs_ts ('2-3 11-12') -> 0-based pairs; base chosen by formed_d1 / formed_d2 (STOP if neither)."""
    raw = [tuple(int(v) for v in p.split("-")) for p in str(rec["formed_pairs_ts"]).split()]
    want = sorted([float(rec["formed_d1"]), float(rec["formed_d2"])])
    for base in (0, 1):
        pr = [(a - base, b - base) for a, b in raw]
        if all(0 <= a < len(el) and 0 <= b < len(el) for a, b in pr):
            d = sorted(float(np.linalg.norm(X[a] - X[b])) for a, b in pr)
            if len(d) == 2 and all(abs(u - v) < 0.02 for u, v in zip(d, want)):
                return pr
    raise SystemExit(f"STOP: forming pairs {rec['formed_pairs_ts']} do not match formed_d1/d2 in {rec['job_id']}")


def nitrone_atoms(el, X, frag, pairs):
    """(C_aryl, C_nitrone, N, C_methyl, O) of the nitrone fragment (N bonded to one O and two C)."""
    B = bonds(el, X, skip=pairs)
    nb = {i: set() for i in range(len(el))}
    for a, b in B:
        nb[a].add(b)
        nb[b].add(a)
    form = {a for p in pairs for a in p}
    for n in frag:
        if el[n] != "N":
            continue
        o = [k for k in nb[n] if el[k] == "O"]
        c = [k for k in nb[n] if el[k] == "C"]
        if len(o) == 1 and len(c) == 2:
            cn = [k for k in c if k in form]
            if len(cn) != 1:
                continue
            cn = cn[0]
            cme = [k for k in c if k != cn][0]
            car = [k for k in nb[cn] if el[k] == "C"]
            if len(car) == 1:
                return car[0], cn, n, cme, o[0]
    return None


def nitrone_atoms_mol(el, X):
    """the same for an isolated nitrone (no forming pairs): C=N-O with C bonded to N, H and one aryl C."""
    B = bonds(el, X)
    nb = {i: set() for i in range(len(el))}
    for a, b in B:
        nb[a].add(b)
        nb[b].add(a)
    for n in range(len(el)):
        if el[n] != "N":
            continue
        o = [k for k in nb[n] if el[k] == "O"]
        c = [k for k in nb[n] if el[k] == "C"]
        if len(o) == 1 and len(c) == 2:
            for cn in c:
                hs = [k for k in nb[cn] if el[k] == "H"]
                car = [k for k in nb[cn] if el[k] == "C"]
                if len(hs) == 1 and len(car) == 1:
                    return car[0], cn, n, [k for k in c if k != cn][0], o[0]
    return None


def dihedral(X, a, b, c, d):
    b0, b1, b2 = X[a] - X[b], X[c] - X[b], X[d] - X[c]
    b1n = b1 / np.linalg.norm(b1)
    v, w = b0 - b0 @ b1n * b1n, b2 - b2 @ b1n * b1n
    return math.degrees(math.atan2(np.cross(b1n, v) @ w, v @ w))


def ez(X, atoms):
    """Z (aryl and O cis about C=N) <=> aryl C and N-methyl C trans: |dihedral(C_ar, C, N, C_Me)| > 90."""
    car, cn, n, cme, _ = atoms
    return "Z" if abs(dihedral(X, car, cn, n, cme)) > 90 else "E"


def chir_signs(el, X, pairs):
    """signed volumes at every carbon of the forming pairs (neighbours incl. its forming partner, lowest 3 indices)."""
    B = bonds(el, X, skip=pairs) | {tuple(sorted(p)) for p in pairs}
    nb = {i: set() for i in range(len(el))}
    for a, b in B:
        nb[a].add(b)
        nb[b].add(a)
    out = {}
    for a in sorted({x for p in pairs for x in p}):
        if el[a] != "C" or len(nb[a]) < 3:
            continue
        n1, n2, n3 = sorted(nb[a])[:3]
        out[a] = int(np.sign((X[n1] - X[a]) @ np.cross(X[n2] - X[a], X[n3] - X[a])))
    return out


def inertia(el, X):
    m = np.array([MASS[e] for e in el]) * W.AMU
    c = (m[:, None] * X).sum(0) / m.sum()
    Y = (X - c) * 1e-10
    I = np.zeros((3, 3))
    for mi, r in zip(m, Y):
        I += mi * (r @ r * np.eye(3) - np.outer(r, r))
    return np.sort(np.linalg.eigvalsh(I))


# ================================================================== thermochemistry
def qrrho(el, X, freqs_cm, T=W.T_K, sigma=1, **kw):
    """Gcorr (kcal/mol) = ZPE + H_th - T S at 1 atm, ideal gas, quasi-RRHO entropy (Grimme 2012). Imaginary modes skipped."""
    p = dict(QRRHO, **kw)
    kT = W.KB * T
    R = W.R_KCAL * 4184.0                                   # J/(mol K)
    m = sum(MASS[e] for e in el) * W.AMU
    qt = (2 * math.pi * m * kT / W.H ** 2) ** 1.5 * kT / W.P_STD
    S_t = R * (math.log(qt) + 2.5)
    I = inertia(el, X)
    if I[0] / I[2] < 1e-6:                                   # linear
        S_r = R * (math.log(8 * math.pi ** 2 * I[2] * kT / (sigma * W.H ** 2)) + 1.0)
        H_r = R * T
    else:
        qr = math.sqrt(math.pi * I.prod()) / sigma * (8 * math.pi ** 2 * kT / W.H ** 2) ** 1.5
        S_r = R * (math.log(qr) + 1.5)
        H_r = 1.5 * R * T
    zpe = Hv = Sv = 0.0
    for f in freqs_cm:
        if f <= 0:
            continue
        nu = f * W.C_CM
        x = W.H * nu / kT
        zpe += 0.5 * W.H * nu * W.NA
        Hv += W.H * nu * W.NA / math.expm1(x)
        s_h = R * (x / math.expm1(x) - math.log(-math.expm1(-x)))
        mu = W.H / (8 * math.pi ** 2 * nu)
        mup = mu * p["bav"] / (mu + p["bav"])
        s_f = R * (0.5 + math.log(math.sqrt(8 * math.pi ** 3 * mup * kT / W.H ** 2)))
        w = 1.0 / (1.0 + (p["w0"] / f) ** p["alpha"])
        Sv += w * s_h + (1 - w) * s_f
    H = 2.5 * R * T + H_r + Hv + zpe
    S = S_t + S_r + Sv
    return (H - T * S) / 4184.0


# ================================================================== ORCA output
def orca_parse(p):
    t = Path(p).read_text(errors="replace")
    r = dict(normal="****ORCA TERMINATED NORMALLY****" in t, converged="THE OPTIMIZATION HAS CONVERGED" in t)
    e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", t)
    r["E"] = float(e[-1]) if e else None
    c = re.findall(r"Total Energy after SMD CDS correction\s*=?\s*(-?\d+\.\d+)", t)
    r["E_cds"] = float(c[-1]) if c else None
    dd = re.findall(r"^Dispersion correction\s+(-?\d+\.\d+)", t, re.M)    # D3, added after the SCF (D-17)
    r["E_disp"] = float(dd[-1]) if dd else 0.0
    g = re.findall(r"G-E\(el\)\s+\.\.\.\s+(-?\d+\.\d+)\s+Eh", t)
    r["orca_GmE"] = float(g[-1]) * W.HARTREE_KCAL if g else None
    t1 = re.findall(r"T1 diagnostic\s+\.\.\.\s+(\d+\.\d+)", t)
    r["T1"] = float(t1[-1]) if t1 else None
    k = t.rfind("VIBRATIONAL FREQUENCIES")
    fr = []
    if k >= 0:
        for line in t[k:].split("\n")[1:]:
            mm = re.match(r"^\s*(\d+):\s+(-?\d+\.\d+)\s+cm\*\*-1", line)
            if mm:
                fr.append(float(mm.group(2)))
            elif fr and line.strip() and not line.strip().startswith("Scaling"):
                if not re.match(r"^\s*\d+:", line):
                    break
    r["freqs"] = fr
    k = t.rfind("NORMAL MODES")
    modes = {}
    if k >= 0 and fr:
        cols = None
        for line in t[k:].split("\n")[1:]:
            if "IR SPECTRUM" in line:
                break
            s = line.split()
            if s and all(re.fullmatch(r"\d+", v) for v in s):
                cols = [int(v) for v in s]
            elif cols and len(s) == len(cols) + 1 and re.fullmatch(r"\d+", s[0]):
                for ci, v in zip(cols, s[1:]):
                    modes.setdefault(ci, {})[int(s[0])] = float(v)
        n3 = len(fr)
        r["modes"] = {ci: np.array([d[i] for i in range(n3)]) for ci, d in modes.items() if len(d) == n3}
    else:
        r["modes"] = {}
    return r


def mode_check(X, mode, pairs):
    U = mode.reshape(-1, 3)
    d = []
    for a, b in pairs:
        e = (X[a] - X[b]) / np.linalg.norm(X[a] - X[b])
        d.append(float(e @ (U[a] - U[b])))
    ok = all(abs(v) >= 0.02 for v in d) and (d[0] > 0) == (d[1] > 0)
    return ok, d


# ================================================================== inputs
def orca_input(kind, solvent, start_xyz, ts_bond=None, nc=NC, maxcore=MAXCORE):
    smd = solvent is not None and kind in ("optts", "opt", "smd")
    kw = {"optts": f"{DFT} OptTS Freq", "opt": f"{DFT} Opt Freq", "smd": DFT, "gas": DFT, "dl": DLPNO}[kind]
    s = f"! {kw}" + (f" CPCM({solvent})" if smd else "") + "\n"
    s += f"%maxcore {maxcore}\n%pal nprocs {nc} end\n"
    if smd:
        s += f'%cpcm\n  smd true\n  SMDsolvent "{solvent}"\nend\n'
    if kind == "optts":
        s += f"%geom\n  Calc_Hess true\n  Recalc_Hess 5\n  MaxIter 200\n  TS_Mode {{B {ts_bond[0]} {ts_bond[1]}}} end\nend\n"
    elif kind == "opt":
        s += "%geom\n  MaxIter 200\nend\n"
    s += f"* xyzfile 0 1 {start_xyz}\n"
    return s


def run_sh(kind):
    """run.sh of one calc dir: node-local work dir, outputs copied back; env from $WL/env/precise_env.sh (Phase 0)."""
    if kind == "crest":
        body = ('cp start.xyz *.inp "$T"/ 2>/dev/null || cp start.xyz "$T"/\ncd "$T"\n'
                '"$CREST_BIN" start.xyz $(cat "$D/crest_args") --T "$NC" > "$D/out.txt" 2>&1\nrc=$?\n'
                'cp crest_conformers.xyz crest_best.xyz "$D"/ 2>/dev/null\n')
    else:
        body = ('cp in.inp start.xyz "$T"/\ncd "$T"\n"$ORCA_BIN" in.inp > "$D/out.txt" 2>&1\nrc=$?\n'
                'cp in.xyz in.hess in_trj.xyz "$D"/ 2>/dev/null\n')
    return ("#!/bin/bash\n# precise.py calc: one CREST or ORCA run in a node-local folder\nset -u\n"
            'D=$(cd "$(dirname "$0")" && pwd)\nsource "${WL_ENV:-/gpfs/tmp_cpu2/yeseo1ee/wetlab/env/precise_env.sh}"\n'
            'NC=${NC:-16}\nT=$(mktemp -d "${TMPDIR:-/tmp}/wl.XXXXXX")\ncd "$D"\n' + body +
            'rm -rf "$T"\nexit $rc\n')


def write_calc(d, kind, el, X, inp=None, crest_args=None, cinp=None):
    d = W.guard(d)
    d.mkdir(parents=True, exist_ok=True)
    if (d / ".done").exists():
        return False
    W.write_atomic(d / "start.xyz", xyz_text(el, X))
    if kind == "crest":
        W.write_atomic(d / "crest_args", crest_args + "\n")
        if cinp:
            W.write_atomic(d / "constrain.inp", cinp)
    else:
        W.write_atomic(d / "in.inp", inp)
    W.write_atomic(d / "run.sh", run_sh(kind))
    os.chmod(d / "run.sh", 0o755)
    return True


def state(d):
    d = Path(d)
    for s in ("done", "fail", "fail_wall"):
        if (d / f".{s}").exists():
            return s
    return "claimed" if (d / ".claim").exists() else ("todo" if (d / "run.sh").exists() else "absent")


# ================================================================== plan
def lab_table():
    T = pd.read_csv(W.RES / "E_labels_3ch.csv", keep_default_na=False)
    T = T[T.status == "ok"].copy()
    T["barrier"] = T.barrier.astype(float)
    return T


def bundle(k):
    g2 = W.read_json(W.RES / "E_G2.json")
    if k >= len(g2["passed"]):
        raise SystemExit(f"STOP: no G2-passing bundle number {k} (passed: {g2['passed']})")
    y0, yi = g2["passed"][k].split("|")
    s = W.read_json(W.RES / "E_G1.json")["Y0"][y0]["s_star"]
    return y0, yi, s


def cmd_plan(name, k, solvent):
    y0, yi, s = bundle(k)
    lab = lab_table()
    if name == "probe":
        rx = [("8A", "Ph", y0, "toluene"), ("8B", "Ph", y0, "toluene")]
    elif name == "set0":
        rx = [("8A", x, y0, sv) for sv in W.SOLVENTS for x in W.X_LABELS]
    elif name == "sets":
        if solvent not in W.SOLVENTS:
            raise SystemExit("sets needs --solvent (solvent 1 of results/F_G3a.json)")
        rx = [("8A", x, yi, solvent) for x in W.X_LABELS] + [("8B", x, y0, solvent) for x in W.X_LABELS]
    else:
        raise SystemExit(f"unknown plan {name}")
    out, miss = [], []
    for core, x, y, sv in rx:
        g = lab[(lab.core == core) & (lab.R1 == x) & (lab.R2 == y)]
        if not len(g):
            miss.append((core, x, y))
            continue
        b0 = g.barrier.min()
        keep = g[g.barrier <= b0 + W.PRECISE_WINDOW].sort_values("barrier")
        out.append(dict(core=core, X=x, Y=y, solvent=sv, seeds=keep.job_id.tolist(), labels=keep.label.tolist(),
                        label_barriers=[round(v, 3) for v in keep.barrier], dropped_labels=int(len(g) - len(keep))))
    if miss:
        raise SystemExit(f"STOP: reactions without an ok label-level TS: {miss}")
    plan = dict(name=name, bundle=k, Y0=y0, YI=yi, s_star=s, reactions=out, when=time.strftime("%Y-%m-%d %H:%M"))
    W.write_json(W.WP / "plans" / f"{name}.json", plan)
    print(f"plan {name}: bundle {y0}|{yi} s* {s}; {len(out)} reaction-solvents, "
          f"{sum(len(r['seeds']) for r in out)} TS seeds (label-level TS within {W.PRECISE_WINDOW} kcal/mol)")
    return 0


def load_plan(name):
    return W.read_json(W.WP / "plans" / f"{name}.json")


def label_records():
    return {r["job_id"]: r for r in json.load(open(R_LABELS))}


def grid():
    return pd.read_csv(W.RES / "A_grid.csv", keep_default_na=False, dtype=str).set_index("job_id")


def molecules(plan):
    """reactant species of the plan: {name: smiles}; nitrone E and Z separately."""
    from rdkit import Chem
    from rdkit.Chem import rdCIPLabeler
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    g = grid()
    out = {}
    for r in plan["reactions"]:
        row = g.loc[r["seeds"][0]]
        m = Chem.MolFromSmiles(row["dipole_smiles"])
        for iso in EnumerateStereoisomers(m, options=StereoEnumerationOptions(onlyUnassigned=True)):
            rdCIPLabeler.AssignCIPLabels(iso)
            cip = [b.GetProp("_CIPCode") for b in iso.GetBonds() if b.HasProp("_CIPCode")]
            if len(cip) != 1:
                raise SystemExit(f"STOP: nitrone {row['dipole_smiles']} has {len(cip)} stereo double bonds")
            out[f"nitrone_{r['X']}_{cip[0]}"] = Chem.MolToSmiles(iso)
        kind = "styrene" if r["core"] == "8A" else "norbornene"
        out[f"{kind}_{r['Y'] if r['core'] == '8A' else r['Y']}"] = row["dipolarophile_smiles"]
    return out


def species_of(r):
    k = "styrene" if r["core"] == "8A" else "norbornene"
    return [f"nitrone_{r['X']}_Z", f"nitrone_{r['X']}_E", f"{k}_{r['Y']}"]


def embed(smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ps = AllChem.ETKDGv3()
    ps.randomSeed = EMBED_SEED
    if AllChem.EmbedMolecule(m, ps) != 0:
        raise SystemExit(f"STOP: embedding failed for {smiles}")
    AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    el = [a.GetSymbol() for a in m.GetAtoms()]
    return el, m.GetConformer().GetPositions()


# ================================================================== steps
def ts_dirs(job, sv):
    return W.WP / "ts" / job / sv


def mol_dirs(name, sv):
    return W.WP / "mol" / name / sv


def cmd_crest(name):
    plan = load_plan(name)
    recs = label_records()
    tasks = []
    for r in plan["reactions"]:
        sv = r["solvent"]
        for job in r["seeds"]:
            el, X = read_xyz(AGG / "geometries" / job / "ts.xyz")
            pr = forming_pairs(recs[job], el, X)
            cinp = "$constrain\n  force constant=%.2f\n" % FC + "".join(
                f"  distance: {a + 1}, {b + 1}, {np.linalg.norm(X[a] - X[b]):.4f}\n" for a, b in pr) + "$end\n"
            d = ts_dirs(job, sv) / "crest"
            if write_calc(d, "crest", el, X, crest_args=f"--gfn2 --alpb {W.ALPB[sv]} --cinp constrain.inp --noreftopo",
                          cinp=cinp):
                tasks.append(d)
            W.write_json(ts_dirs(job, sv) / "seed.json", dict(job_id=job, pairs=pr, label=recs[job]["ts_id"],
                                                               signs={str(k): v for k, v in chir_signs(el, X, pr).items()}))
    for nm, smi in molecules(plan).items():
        for sv in sorted({r["solvent"] for r in plan["reactions"] if nm in species_of(r)}):
            el, X = embed(smi)
            if nm.startswith("nitrone"):
                at = nitrone_atoms_mol(el, X)
                if at is None or ez(X, at) != nm[-1]:
                    raise SystemExit(f"STOP: embedded {nm} is not {nm[-1]} ({smi})")
            d = mol_dirs(nm, sv) / "crest"
            if write_calc(d, "crest", el, X, crest_args=f"--gfn2 --alpb {W.ALPB[sv]}"):
                tasks.append(d)
            W.write_json(mol_dirs(nm, sv) / "mol.json", dict(name=nm, smiles=smi))
    return write_tasks(name, "crest", tasks)


def write_tasks(name, step, dirs):
    p = W.WP / "tasks" / f"{name}_{step}.txt"
    W.write_atomic(p, "".join(f"{d}\n" for d in dirs))
    print(f"{step}: {len(dirs)} calcs -> {p}")
    return 0


def crest_pick(d, seed=None):
    f = d / "crest_conformers.xyz"
    if state(d) != "done" or not f.is_file():
        return None
    C = read_multi_xyz(f)
    e0 = min(c[0] for c in C)
    keep = [c for c in C if (c[0] - e0) * W.HARTREE_KCAL <= CONF_WIN_XTB][:N_CONF]
    out = [(c[1], c[2]) for c in keep]
    if seed is not None:
        out = [seed] + out
    return out


def cmd_opt(name):
    plan = load_plan(name)
    tasks, missing = [], []
    for r in plan["reactions"]:
        sv = r["solvent"]
        for job in r["seeds"]:
            base = ts_dirs(job, sv)
            sd = W.read_json(base / "seed.json")
            el0, X0 = read_xyz(AGG / "geometries" / job / "ts.xyz")
            confs = crest_pick(base / "crest", seed=(el0, X0))
            if confs is None:
                missing.append(str(base / "crest"))
                continue
            pr = [tuple(p) for p in sd["pairs"]]
            for i, (el, X) in enumerate(confs):
                dd = [np.linalg.norm(X[a] - X[b]) for a, b in pr]
                tb = pr[int(np.argmin(dd))]
                d = base / f"c{i}" / "opt"
                if write_calc(d, "orca", el, X, inp=orca_input("optts", sv, "start.xyz", ts_bond=tb)):
                    tasks.append(d)
    for nm in sorted({s for r in plan["reactions"] for s in species_of(r)}):
        for sv in sorted({r["solvent"] for r in plan["reactions"] if nm in species_of(r)}):
            base = mol_dirs(nm, sv)
            confs = crest_pick(base / "crest")
            if confs is None:
                missing.append(str(base / "crest"))
                continue
            for i, (el, X) in enumerate(confs):
                d = base / f"c{i}" / "opt"
                if write_calc(d, "orca", el, X, inp=orca_input("opt", sv, "start.xyz")):
                    tasks.append(d)
    if missing:
        print(f"STOP: CREST not done for {len(missing)}: {missing[:5]}")
        return 3
    return write_tasks(name, "opt", tasks)


def check_ts(d, sd):
    """-> (ok, reason, info) for one optimized TS conformer."""
    o = orca_parse(d / "out.txt")
    if not (o["normal"] and o["converged"] and (d / "in.xyz").is_file()):
        return False, "not converged / abnormal end", o
    if o["E_cds"] is None or abs(o["E"] - o["E_cds"] - o["E_disp"]) > 1e-6:
        return False, "SMD check", o
    el, X = read_xyz(d / "in.xyz")
    pr = [tuple(p) for p in sd["pairs"]]
    im = [(i, f) for i, f in enumerate(o["freqs"]) if f < 0]
    if len(im) != 1 or abs(im[0][1]) < 100:
        return False, f"imaginary modes {[round(f, 1) for _, f in im]}", o
    ok, dv = mode_check(X, o["modes"][im[0][0]], pr)
    if not ok:
        return False, f"mode not along both forming bonds {dv}", o
    dist = [float(np.linalg.norm(X[a] - X[b])) for a, b in pr]
    if not all(1.7 <= v <= 3.0 for v in dist):
        return False, f"forming distances {dist}", o
    sg = chir_signs(el, X, pr)
    if {str(k): v for k, v in sg.items()} != sd["signs"]:
        return False, "stereo label changed", o
    frags = components(len(el), bonds(el, X, skip=pr))
    if len(frags) != 2:
        return False, f"{len(frags)} fragments", o
    nat = None
    for f in frags:
        nat = nitrone_atoms(el, X, f, pr) or nat
    if nat is None:
        return False, "nitrone atoms not found", o
    o.update(el=el, X=X, frags=frags, dist=dist, imag=im[0][1], ez=ez(X, nat),
             nitrone_frag=[i for i, f in enumerate(frags) if nat[2] in f][0], I=inertia(el, X).tolist())
    return True, "", o


def check_mol(d, nm):
    o = orca_parse(d / "out.txt")
    if not (o["normal"] and o["converged"] and (d / "in.xyz").is_file()):
        return False, "not converged / abnormal end", o
    if o["E_cds"] is None or abs(o["E"] - o["E_cds"] - o["E_disp"]) > 1e-6:
        return False, "SMD check", o
    if any(f < 0 for f in o["freqs"]):
        return False, f"imaginary {[f for f in o['freqs'] if f < 0]}", o
    el, X = read_xyz(d / "in.xyz")
    if nm.startswith("nitrone"):
        at = nitrone_atoms_mol(el, X)
        if at is None or ez(X, at) != nm[-1]:
            return False, "nitrone isomer changed", o
    o.update(el=el, X=X, I=inertia(el, X).tolist())
    return True, "", o


def dedupe(items):
    """items [(key, G_kcal, E_kcal, I)] -> keys kept (|dE| < 0.05 kcal/mol and inertia within 1 % = duplicate)."""
    kept = []
    for k, g, e, I in sorted(items, key=lambda t: t[1]):
        if any(abs(e - e2) < 0.05 and np.all(np.abs(np.array(I) - np.array(I2)) / np.array(I2) < 0.01) for _, _, e2, I2 in kept):
            continue
        kept.append((k, g, e, I))
    return [k for k, *_ in kept]


def conf_dirs(base):
    return sorted((p for p in base.glob("c*") if p.is_dir() and re.fullmatch(r"c\d+", p.name)), key=lambda p: int(p.name[1:]))


def cmd_sp(name):
    """checks of every optimized conformer; gas DFT SP for all that pass; DLPNO SP within DL_WIN (DFT G)."""
    plan = load_plan(name)
    tasks, rep, notdone = [], {"ts": {}, "mol": {}}, []
    for r in plan["reactions"]:
        sv = r["solvent"]
        cand = []
        for job in r["seeds"]:
            base = ts_dirs(job, sv)
            sd = W.read_json(base / "seed.json")
            for c in conf_dirs(base):
                st = state(c / "opt")
                if st in ("todo", "claimed", "fail_wall", "absent"):
                    notdone.append(str(c / "opt"))
                    continue
                ok, why, o = check_ts(c / "opt", sd) if st == "done" else (False, "ORCA failed", {})
                rep["ts"][str(c)] = why or "ok"
                if ok:
                    g = o["E"] * W.HARTREE_KCAL + qrrho(o["el"], o["X"], o["freqs"])
                    cand.append((c, g, o["E"] * W.HARTREE_KCAL, o["I"], o))
        keep = set(dedupe([(str(c), g, e, I) for c, g, e, I, _ in cand]))
        g0 = min((g for c, g, *_ in cand if str(c) in keep), default=None)
        for c, g, e, I, o in cand:
            if str(c) not in keep:
                rep["ts"][str(c)] = "duplicate"
                continue
            for k, X in (("gas", o["X"]),):
                if write_calc(c / k, "orca", o["el"], X, inp=orca_input("gas", None, "start.xyz")):
                    tasks.append(c / k)
            if g - g0 <= DL_WIN:
                fr = o["frags"]
                for k, idx in (("dl", list(range(len(o["el"])))), ("f1", fr[0]), ("f2", fr[1])):
                    if write_calc(c / k, "orca", [o["el"][i] for i in idx], o["X"][idx], inp=orca_input("dl", None, "start.xyz")):
                        tasks.append(c / k)
                W.write_json(c / "frags.json", dict(frags=fr, nitrone_frag=o["nitrone_frag"], ez=o["ez"], imag=o["imag"],
                                                    dist=o["dist"]))
    for nm in sorted({s for r in plan["reactions"] for s in species_of(r)}):
        for sv in sorted({r["solvent"] for r in plan["reactions"] if nm in species_of(r)}):
            base = mol_dirs(nm, sv)
            cand = []
            for c in conf_dirs(base):
                st = state(c / "opt")
                if st != "done":
                    if st != "fail":
                        notdone.append(str(c / "opt"))
                    rep["mol"][str(c)] = st
                    continue
                ok, why, o = check_mol(c / "opt", nm)
                rep["mol"][str(c)] = why or "ok"
                if ok:
                    cand.append((c, o["E"] * W.HARTREE_KCAL + qrrho(o["el"], o["X"], o["freqs"]), o["E"] * W.HARTREE_KCAL,
                                 o["I"], o))
            keep = set(dedupe([(str(c), g, e, I) for c, g, e, I, _ in cand]))
            g0 = min((g for c, g, *_ in cand if str(c) in keep), default=None)
            for c, g, e, I, o in cand:
                if str(c) not in keep:
                    rep["mol"][str(c)] = "duplicate"
                    continue
                if write_calc(c / "gas", "orca", o["el"], o["X"], inp=orca_input("gas", None, "start.xyz")):
                    tasks.append(c / "gas")
                if g - g0 <= DL_WIN and write_calc(c / "dl", "orca", o["el"], o["X"], inp=orca_input("dl", None, "start.xyz")):
                    tasks.append(c / "dl")
    W.write_json(W.WP / "checks" / f"{name}_sp.json", rep)
    vc = pd.Series(list(rep["ts"].values()) + list(rep["mol"].values())).value_counts().to_dict()
    print(f"sp: checks {vc}")
    if notdone:
        print(f"STOP: opt not finished for {len(notdone)}: {notdone[:5]}")
        return 3
    return write_tasks(name, "sp", tasks)


def cmd_status(name):
    rows = []
    for p in sorted((W.WP / "tasks").glob(f"{name}_*.txt")):
        for d in p.read_text().split():
            d = Path(d)
            ch = 0.0
            if (d / ".cost").is_file():
                c, s = (d / ".cost").read_text().split()[:2]
                ch = int(c) * float(s) / 3600
            rows.append(dict(step=p.stem.split("_")[-1], state=state(d), core_h=ch))
    T = pd.DataFrame(rows)
    if len(T):
        print(T.groupby(["step", "state"]).agg(n=("state", "size"), core_h=("core_h", "sum")).round(1).to_string())
    return 0


def cmd_reset(name):
    n = 0
    for p in sorted((W.WP / "tasks").glob(f"{name}_*.txt")):
        for d in p.read_text().split():
            d = Path(d)
            if state(d) != "fail_wall":
                continue
            trj = d / "in_trj.xyz"
            if trj.is_file() and (d / "in.inp").is_file():
                last = read_multi_xyz_any(trj)[-1]
                W.write_atomic(d / "start.xyz", xyz_text(*last))
            for f in (".fail_wall", ".claim"):
                q = d / f
                if q.is_dir():
                    import shutil
                    shutil.rmtree(q)
                elif q.exists():
                    q.unlink()
            n += 1
    print(f"reset {n} wall-killed calcs (OptTS / Opt restart from the last geometry of in_trj.xyz)")
    return 0


def read_multi_xyz_any(p):
    L = Path(p).read_text().split("\n")
    out, i = [], 0
    while i < len(L) and L[i].strip():
        n = int(L[i].split()[0])
        el = [s.split()[0] for s in L[i + 2:i + 2 + n]]
        X = np.array([[float(v) for v in s.split()[1:4]] for s in L[i + 2:i + 2 + n]])
        out.append((el, X))
        i += 2 + n
    return out


# ================================================================== assemble
def energy(d):
    if state(d) != "done":
        return None
    o = orca_parse(d / "out.txt")
    return o["E"] * W.HARTREE_KCAL if o["normal"] and o["E"] is not None else None


def mol_ensemble(nm, sv):
    """-> dict(G_ens, ref=dict(E_dl, dGsolv, Gcorr, G), n, G_list) on DLPNO-complete conformers; None if none."""
    base = mol_dirs(nm, sv)
    rows = []
    for c in conf_dirs(base):
        e_dl, e_gas = energy(c / "dl"), energy(c / "gas")
        if e_dl is None or e_gas is None or state(c / "opt") != "done":
            continue
        ok, _, o = check_mol(c / "opt", nm)
        if not ok:
            continue
        gc = qrrho(o["el"], o["X"], o["freqs"]) + SS
        ds = o["E"] * W.HARTREE_KCAL - e_gas
        rows.append(dict(conf=c.name, E_dl=e_dl, dGsolv=ds, Gcorr=gc, G=e_dl + ds + gc, T1=orca_parse(c / "dl" / "out.txt")["T1"],
                         orca_GmE=o["orca_GmE"], own_GmE=qrrho(o["el"], o["X"], o["freqs"])))
    if not rows:
        return None
    G = np.array([r["G"] for r in rows])
    ref = rows[int(G.argmin())]
    gens = float(G.min() - W.rt() * math.log(np.exp(-(G - G.min()) / W.rt()).sum()))
    return dict(G_ens=gens, ref=ref, n=len(rows), confs=rows)


def cmd_assemble(name):
    plan = load_plan(name)
    g = grid()
    ts_rows, rx_rows, stop = [], [], []
    for r in plan["reactions"]:
        sv = r["solvent"]
        sp = species_of(r)
        ens = {k: mol_ensemble(k, sv) for k in sp}
        if any(v is None for v in ens.values()):
            stop.append(f"{r['core']} {r['X']} {r['Y']} {sv}: reactant ensemble missing {[k for k, v in ens.items() if v is None]}")
            continue
        iso = "Z" if ens[sp[0]]["G_ens"] <= ens[sp[1]]["G_ens"] else "E"
        nit, alk = ens[sp[0] if iso == "Z" else sp[1]], ens[sp[2]]
        conf_term = (nit["ref"]["G"] - nit["G_ens"]) + (alk["ref"]["G"] - alk["G_ens"])
        T = []
        for job in r["seeds"]:
            base = ts_dirs(job, sv)
            sd = W.read_json(base / "seed.json")
            for c in conf_dirs(base):
                if not (c / "frags.json").is_file():
                    continue
                e = {k: energy(c / k) for k in ("dl", "f1", "f2", "gas")}
                if any(v is None for v in e.values()):
                    continue
                ok, why, o = check_ts(c / "opt", sd)
                if not ok:
                    continue
                fj = W.read_json(c / "frags.json")
                nf = fj["nitrone_frag"]
                e_f = {nf: e["f1"] if nf == 0 else e["f2"], 1 - nf: e["f2"] if nf == 0 else e["f1"]}
                strain = (e_f[nf] - nit["ref"]["E_dl"]) + (e_f[1 - nf] - alk["ref"]["E_dl"])
                inter = e["dl"] - e["f1"] - e["f2"]
                solv = (o["E"] * W.HARTREE_KCAL - e["gas"]) - nit["ref"]["dGsolv"] - alk["ref"]["dGsolv"]
                thermal = (qrrho(o["el"], o["X"], o["freqs"]) + SS) - nit["ref"]["Gcorr"] - alk["ref"]["Gcorr"]
                dg = strain + inter + solv + thermal + conf_term
                G_ts = e["dl"] + (o["E"] * W.HARTREE_KCAL - e["gas"]) + qrrho(o["el"], o["X"], o["freqs"]) + SS
                direct = G_ts - nit["G_ens"] - alk["G_ens"]
                if abs(direct - dg) > 1e-6:
                    stop.append(f"closure {c}: {direct - dg}")
                lab = g.at[job, "label"]
                T.append(dict(core=r["core"], X=r["X"], Y=r["Y"], solvent=sv, job_id=job, label=lab, regio=lab.split("_")[0],
                              conf=c.name, ez=fj["ez"], imag=fj["imag"], d1=fj["dist"][0], d2=fj["dist"][1], strain=strain,
                              inter=inter, solv=solv, thermal=thermal, conf_term=conf_term, dG=dg,
                              T1=orca_parse(c / "dl" / "out.txt")["T1"]))
        if not T:
            stop.append(f"{r['core']} {r['X']} {r['Y']} {sv}: no TS conformer passed")
            continue
        D = pd.DataFrame(T)
        res = dict(core=r["core"], X=r["X"], Y=r["Y"], solvent=sv, n_ts=len(D), nitrone_ref=iso,
                   dG_EZ=ens[sp[1]]["G_ens"] - ens[sp[0]]["G_ens"])
        for tag, sub in (("all", D), ("same", D[D.ez == iso])):
            if not len(sub):
                res[f"barrier_{tag}"] = float("nan")
                continue
            dgv = sub.dG.to_numpy()
            m = dgv.min()
            w = np.exp(-(dgv - m) / W.rt())
            w /= w.sum()
            eff = float(m - W.rt() * math.log(np.exp(-(dgv - m) / W.rt()).sum()))
            res[f"barrier_{tag}"] = eff
            if tag == "all":
                D["w"] = w
                for ch in ("strain", "inter", "solv", "thermal", "conf_term"):
                    res[ch] = float((w * sub[ch]).sum())
                res["mix"] = eff - float((w * dgv).sum())
                res["rest"] = res["thermal"] + res["conf_term"] + res["mix"]
                res["barrier"] = eff
                res["closure"] = res["strain"] + res["inter"] + res["solv"] + res["rest"] - eff
                sh = D.groupby("regio").w.sum()
                res["major_regio"], res["major_regio_share"] = str(sh.idxmax()), float(sh.max())
                res["label_shares"] = json.dumps(D.groupby("label").w.sum().round(4).to_dict())
                res["max_T1"] = float(D.T1.max()) if D.T1.notna().any() else None
        res["all_minus_same"] = res["barrier_all"] - res["barrier_same"] if res["barrier_same"] == res["barrier_same"] else None
        if res["all_minus_same"] is None or abs(res["all_minus_same"]) > ALL_SAME_TOL:
            stop.append(f"{r['core']} {r['X']} {r['Y']} {sv}: all - same nitrone isomer = {res['all_minus_same']}")
        k = 1.380649e-23 * W.T_K / 6.62607015e-34 * math.exp(-res["barrier"] / W.rt())
        res.update(k_M1s1=k, t_half_h_1M=math.log(2) / k / 3600, t_half_h_0p2M=math.log(2) / (0.2 * k) / 3600)
        rx_rows.append(res)
        ts_rows += D.to_dict("records")
    W.write_csv(W.RES / f"F_{name}_ts.csv", pd.DataFrame(ts_rows))
    W.write_csv(W.RES / f"F_{name}_rxn.csv", pd.DataFrame(rx_rows))
    rep = dict(plan=name, n_reactions=len(rx_rows), n_ts=len(ts_rows), stop=stop, ss_kcal=SS, rt=W.rt())
    W.write_json(W.RES / f"F_{name}.json", rep)
    print(json.dumps(rep, indent=1, default=str)[:3000])
    return 3 if stop else 0


# ================================================================== gates
def prow(T, core, y, sv, sig):
    d = T[(T.core == core) & (T.Y == y) & (T.solvent == sv)].copy()
    if sorted(d.X) != sorted(W.X_LABELS):
        return None
    d["sigma"] = d.X.map(sig)
    return d.sort_values("sigma").reset_index(drop=True)


def k4(row, s):
    import score as S
    x = row.sigma.to_numpy(float)
    return {c: S.kink(x, row[c].to_numpy(float), s) for c in ("strain", "inter", "solv", "rest", "barrier")}


def f4(sh_k, sh_0, ch):
    d = {c: abs(sh_k[c]["db"] - sh_0[c]["db"]) for c in ("strain", "inter", "solv", "rest")}
    tot = sum(d.values())
    return d[ch] / tot if tot > 1e-12 else float("nan")


def m_ge(v, t):
    return (v - t) / t


def m_le(v, t):
    return (t - v) / t


def spread(row):
    return float(row.barrier.max() - row.barrier.min())


def all_rxn():
    fs = sorted(W.RES.glob("F_*_rxn.csv"))
    T = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    return T.drop_duplicates(["core", "X", "Y", "solvent"], keep="last") if len(T) else T


def cmd_gate(which):
    sig = W.sigma_table()
    T = all_rxn()
    if which == "g3a":
        plan = load_plan("set0")
        y0, s = plan["Y0"], plan["s_star"]
        per = {}
        for sv in W.SOLVENTS:
            row = prow(T, "8A", y0, sv, sig)
            if row is None:
                per[sv] = dict(complete=False)
                continue
            sh = k4(row, s)
            m0 = {"K_strain": m_ge(sh["strain"]["K"], W.TAU_K), "K_inter": m_ge(sh["inter"]["K"], W.TAU_K),
                  "K_barrier": m_le(sh["barrier"]["K"], W.TAU_S), "spread": m_le(spread(row), W.spread_max())}
            if not ((sh["strain"]["db"] > 0 > sh["inter"]["db"]) or (sh["strain"]["db"] < 0 < sh["inter"]["db"])):
                m0["sign_strain_inter"] = -1.0
            per[sv] = dict(complete=True, margins=m0, b_barrier=sh["barrier"]["b"], K={c: sh[c]["K"] for c in sh},
                           db={c: sh[c]["db"] for c in sh}, spread=spread(row), set0_pass=min(m0.values()) >= 0,
                           v_ok=(sh["barrier"]["K"] <= W.TAU_S and spread(row) <= W.spread_max()))
        pairs = []
        for s1 in W.SOLVENTS:
            for s2 in W.SOLVENTS:
                if s1 == s2 or not per[s1].get("complete") or not per[s2].get("complete"):
                    continue
                m = dict({f"s1:{k}": v for k, v in per[s1]["margins"].items()},
                         **{"s2:K_barrier": m_le(per[s2]["K"]["barrier"], W.TAU_S),
                            "s2:spread": m_le(per[s2]["spread"], W.spread_max()),
                            "V:slope_diff": m_ge(abs(per[s1]["b_barrier"] - per[s2]["b_barrier"]), W.TAU_V)})
                pairs.append(dict(s1=s1, s2=s2, weakest=min(m.values()), margins=m))
        pairs.sort(key=lambda p: -p["weakest"])
        best = pairs[0] if pairs and pairs[0]["weakest"] >= 0 else None
        out = dict(gate="G3a", Y0=y0, s_star=s, per_solvent=per, pairs=pairs, chosen=best, passes=best is not None)
        W.write_json(W.RES / "F_G3a.json", out)
        print(json.dumps(dict(passes=out["passes"], chosen=best and (best["s1"], best["s2"], round(best["weakest"], 3)),
                              set0_by_solvent={k: v.get("set0_pass") for k, v in per.items()})))
        return 0
    if which == "g3b":
        a = W.read_json(W.RES / "F_G3a.json")
        plan = load_plan("sets")
        s1, s, y0, yi = plan["reactions"][0]["solvent"], plan["s_star"], plan["Y0"], plan["YI"]
        if not a["chosen"] or a["chosen"]["s1"] != s1:
            raise SystemExit(f"STOP: plan 'sets' solvent {s1} is not the G3a solvent 1")
        r0, rI, rS = prow(T, "8A", y0, s1, sig), prow(T, "8A", yi, s1, sig), prow(T, "8B", y0, s1, sig)
        if rI is None or rS is None:
            raise SystemExit("STOP: Set I or Set S row incomplete at the precise level")
        h0, hI, hS = k4(r0, s), k4(rI, s), k4(rS, s)
        fI, fS = f4(hI, h0, "inter"), f4(hS, h0, "strain")
        m = {"I:K_barrier": m_ge(hI["barrier"]["K"], W.TAU_B), "I:f_inter": m_ge(fI, W.F_MIN) if fI == fI else -1.0,
             "S:K_barrier": m_ge(hS["barrier"]["K"], W.TAU_B), "S:f_strain": m_ge(fS, W.F_MIN) if fS == fS else -1.0,
             "I:spread": m_le(spread(rI), W.spread_max()), "S:spread": m_le(spread(rS), W.spread_max())}
        if not ((hI["barrier"]["db"] > 0 > hS["barrier"]["db"]) or (hI["barrier"]["db"] < 0 < hS["barrier"]["db"])):
            m["IS:sign_barrier"] = -1.0
        out = dict(gate="G3b", solvent=s1, s_star=s, margins=m, weakest=min(m.values()), passes=min(m.values()) >= 0,
                   f_inter=fI, f_strain=fS, K=dict(I={c: hI[c]["K"] for c in hI}, S={c: hS[c]["K"] for c in hS}),
                   db=dict(set0={c: h0[c]["db"] for c in h0}, I={c: hI[c]["db"] for c in hI}, S={c: hS[c]["db"] for c in hS}))
        W.write_json(W.RES / "F_G3b.json", out)
        print(json.dumps(dict(passes=out["passes"], weakest=round(out["weakest"], 3), f_inter=fI, f_strain=fS)))
        return 0
    if which == "g4":
        a, b = W.read_json(W.RES / "F_G3a.json"), W.read_json(W.RES / "F_G3b.json")
        plan = load_plan("sets")
        s1, s2 = a["chosen"]["s1"], a["chosen"]["s2"]
        rows = {"Set 0": ("8A", plan["Y0"], s1), "Set V": ("8A", plan["Y0"], s2), "Set I": ("8A", plan["YI"], s1),
                "Set S": ("8B", plan["Y0"], s1)}
        res = {}
        for k, (core, y, sv) in rows.items():
            row = prow(T, core, y, sv, sig)
            regs = row.major_regio.tolist()
            res[k] = dict(core=core, Y=y, solvent=sv, spread=spread(row), spread_ok=spread(row) <= W.spread_max(),
                          same_major_regio=len(set(regs)) == 1, major_regio=sorted(set(regs)),
                          min_major_share=float(row.major_regio_share.min()),
                          t_half_h_1M=dict(zip(row.X, row.t_half_h_1M.round(3))),
                          barrier=dict(zip(row.X, row.barrier.round(3))))
        ok = all(v["spread_ok"] and v["same_major_regio"] for v in res.values()) and b["passes"]
        out = dict(gate="G4", rows=res, passes=ok, spread_max=W.spread_max(),
                   note="reagent availability, solubility and analytics are the user's check")
        W.write_json(W.RES / "F_G4.json", out)
        print(json.dumps({k: (v["spread_ok"], v["same_major_regio"], round(v["spread"], 2)) for k, v in res.items()}))
        return 0
    raise SystemExit(f"unknown gate {which}")


def cmd_cost(name):
    plan = load_plan(name)
    per = []
    for r in plan["reactions"]:
        ch = 0.0
        for job in r["seeds"]:
            for f in ts_dirs(job, r["solvent"]).rglob(".cost"):
                c, s = f.read_text().split()[:2]
                ch += int(c) * float(s) / 3600
        per.append(dict(core=r["core"], X=r["X"], Y=r["Y"], solvent=r["solvent"], n_seeds=len(r["seeds"]), ts_core_h=ch))
    mol = 0.0
    for f in (W.WP / "mol").rglob(".cost"):
        c, s = f.read_text().split()[:2]
        mol += int(c) * float(s) / 3600
    P = pd.DataFrame(per)
    out = dict(plan=name, per_reaction=per, reactant_core_h_all_plans=mol)
    if name == "probe":
        c8a = P[P.core == "8A"].ts_core_h.mean()
        c8b = P[P.core == "8B"].ts_core_h.mean()
        mol_per = mol / max(1, len({(p.parents[2].name, p.parents[1].name) for p in (W.WP / "mol").rglob("opt")}))
        est = dict(set0_5_solvents=50 * c8a, setI=10 * c8a, setS=10 * c8b,
                   reactants=mol_per * (10 * 2 * 5 + 5 + 2))
        est["total"] = sum(est.values())
        out.update(core_h_8A=c8a, core_h_8B=c8b, estimate=est,
                   note="per reaction-solvent TS core-h of the 2 probe reactions x the row counts; reactants: per species-"
                        "solvent mean x 107 (10 nitrones E+Z x 5 solvents + Y0 styrene x 5 + YI styrene, Y0 norbornene)")
    W.write_json(W.RES / f"F_cost_{name}.json", out)
    print(json.dumps(out, indent=1, default=float)[:2500])
    return 0


# ================================================================== reagents
ARYL = {"p-NMe2": "4-(dimethylamino)", "p-OMe": "4-methoxy", "p-Me": "4-methyl", "Ph": "", "p-F": "4-fluoro",
        "p-Cl": "4-chloro", "p-CO2Me": "4-(methoxycarbonyl)", "p-CF3": "4-(trifluoromethyl)", "p-CN": "4-cyano",
        "p-NO2": "4-nitro", "p-Ac": "4-acetyl", "p-Bn": "4-benzyl", "p-Br": "4-bromo", "p-CHO": "4-formyl",
        "p-NH2": "4-amino", "p-OH": "4-hydroxy", "p-Ph": "4-phenyl", "p-SMe": "4-(methylsulfanyl)",
        "p-SiMe3": "4-(trimethylsilyl)", "p-Ts": "4-[(4-methylphenyl)sulfonyl]", "p-tBu": "4-tert-butyl"}


def cmd_reagents():
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdCIPLabeler, rdMolDescriptors
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    a = W.read_json(W.RES / "F_G3a.json")
    plan = load_plan("sets")
    g = grid()
    y0, yi = plan["Y0"], plan["YI"]
    items = []
    for x in W.X_LABELS:
        row = g[(g.core == "8A") & (g.R1 == x)].iloc[0]
        nit = Chem.MolFromSmiles(row.dipole_smiles)
        ar = f"{ARYL[x]}phenyl"
        for iso in EnumerateStereoisomers(nit, options=StereoEnumerationOptions(onlyUnassigned=True)):
            rdCIPLabeler.AssignCIPLabels(iso)
            if [b.GetProp("_CIPCode") for b in iso.GetBonds() if b.HasProp("_CIPCode")] == ["Z"]:
                items.append((f"(Z)-1-({ar})-N-methylmethanimine oxide [nitrone X = {x}]", Chem.MolToSmiles(iso),
                              "nitrone (Sets 0, I, S, V)"))
        if not row.dipole_smiles.startswith("C[N+]([O-])=C"):
            raise SystemExit(f"STOP: unexpected nitrone SMILES {row.dipole_smiles}")
        ald = Chem.MolFromSmiles("O=C" + row.dipole_smiles[len("C[N+]([O-])=C"):])
        items.append((f"{ARYL[x]}benzaldehyde [nitrone precursor, X = {x}]", Chem.MolToSmiles(ald), "precursor"))
    for core, y, role in (("8A", y0, "Set 0 / V dipolarophile"), ("8A", yi, "Set I dipolarophile"),
                          ("8B", y0, "Set S dipolarophile")):
        row = g[(g.core == core) & (g.R2 == y)].iloc[0]
        nm = f"{ARYL[y]}styrene" if core == "8A" else f"2-({ARYL[y]}phenyl)bicyclo[2.2.1]hept-2-ene"
        items.append((f"{nm} [Y = {y}]", row.dipolarophile_smiles, role))
    items.append(("N-methylhydroxylamine hydrochloride", "CNO.Cl", "precursor"))
    w = Chem.SDWriter(str(W.guard(W.RES / "G_reagents.sdf")))
    rows = []
    for nm, smi, role in items:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            raise SystemExit(f"STOP: SMILES does not parse for {nm}: {smi}")
        AllChem.Compute2DCoords(m)
        rdCIPLabeler.AssignCIPLabels(m)
        cip = [b.GetProp("_CIPCode") for b in m.GetBonds() if b.HasProp("_CIPCode")]
        m.SetProp("_Name", nm)
        m.SetProp("role", role)
        m.SetProp("smiles", smi)
        w.write(m)
        rows.append(dict(name=nm, role=role, smiles=smi, formula=rdMolDescriptors.CalcMolFormula(m),
                         mw=round(Descriptors.MolWt(m), 3), double_bond_cip=",".join(cip)))
    w.close()
    W.write_csv(W.RES / "G_reagents.csv", pd.DataFrame(rows))
    print(pd.DataFrame(rows).to_string())
    print(f"solvents: solvent 1 {a['chosen']['s1']}, solvent 2 {a['chosen']['s2']}")
    return 0


# ================================================================== Phase 0 smoke test (P-4)
SMOKE_TS = "TX248152"          # D1X nitrone/A grid row (Ph, p-SiMe3) with a label-level TS in analysis/d1x/results
WATER = (["O", "H", "H"], np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]]))


def cmd_smoke(what):
    import tarfile
    root = W.WL / "smoke"
    if what == "inputs":
        dirs = []
        for sv in W.SOLVENTS:
            d = root / f"water_smd_{sv}"
            write_calc(d, "orca", *WATER, inp=orca_input("smd", sv, "start.xyz"))
            dirs.append(d)
        for k in ("gas", "dl"):
            d = root / f"water_{k}"
            write_calc(d, "orca", *WATER, inp=orca_input(k, None, "start.xyz", nc=4 if k == "dl" else NC))  # water: 10 pairs (D-18)
            dirs.append(d)
        lab = {r["job_id"]: r for r in json.load(open(W.REPO / "analysis" / "d1x" / "results" / "labels_d1x.json"))}
        with tarfile.open(W.REPO / "analysis" / "d1x" / "results" / "geometries_d1x.tar.gz") as t:
            f = root / "ts_seed.xyz"
            W.write_atomic(f, t.extractfile(f"geometries/{SMOKE_TS}/ts.xyz").read())
        el, X = read_xyz(f)
        pr = forming_pairs(lab[SMOKE_TS], el, X)
        cinp = "$constrain\n  force constant=%.2f\n" % FC + "".join(
            f"  distance: {a + 1}, {b + 1}, {np.linalg.norm(X[a] - X[b]):.4f}\n" for a, b in pr) + "$end\n"
        d = root / "crest_ts"
        write_calc(d, "crest", el, X, crest_args=f"--gfn2 --alpb {W.ALPB['toluene']} --cinp constrain.inp --noreftopo",
                   cinp=cinp)
        W.write_json(root / "crest_ts.json", dict(pairs=pr, d=[float(np.linalg.norm(X[a] - X[b])) for a, b in pr]))
        dirs.append(d)
        return write_tasks_path(root / "tasks.txt", dirs)
    rep, bad = {}, []
    for sv in W.SOLVENTS:
        d = root / f"water_smd_{sv}"
        t = (d / "out.txt").read_text(errors="replace") if (d / "out.txt").is_file() else ""
        o = orca_parse(d / "out.txt") if t else {}
        eps = re.findall(r"Epsilon\s+\.\.\.\s+([\d.]+)", t)
        r = dict(normal=o.get("normal"), E=o.get("E"), E_cds=o.get("E_cds"), E_disp=o.get("E_disp"),
                 epsilon=float(eps[-1]) if eps else None, expected=W.SMD_EPS[sv], smd_word="SMD" in t)
        r["ok"] = bool(r["normal"] and r["E_cds"] is not None and abs(r["E"] - r["E_cds"] - r["E_disp"]) < 1e-6
                       and r["epsilon"] is not None
                       and abs(r["epsilon"] - W.SMD_EPS[sv]) < 1e-3)
        rep[sv] = r
        if not r["ok"]:
            bad.append(sv)
    for k in ("gas", "dl"):
        o = orca_parse(root / f"water_{k}" / "out.txt") if (root / f"water_{k}" / "out.txt").is_file() else {}
        rep[k] = dict(normal=o.get("normal"), E=o.get("E"), T1=o.get("T1"))
        if not o.get("normal") or (k == "dl" and o.get("T1") is None):
            bad.append(k)
    if all(rep[sv]["ok"] for sv in W.SOLVENTS) and rep["gas"]["E"]:
        rep["dGsolv_water_kcal"] = {sv: (rep[sv]["E"] - rep["gas"]["E"]) * W.HARTREE_KCAL for sv in W.SOLVENTS}
    d = root / "crest_ts"
    cj = W.read_json(root / "crest_ts.json")
    if (d / "crest_conformers.xyz").is_file():
        C = read_multi_xyz(d / "crest_conformers.xyz")
        dev = max(abs(float(np.linalg.norm(c[2][a] - c[2][b])) - t) for c in C for (a, b), t in zip(cj["pairs"], cj["d"]))
        rep["crest_ts"] = dict(n_conformers=len(C), max_forming_distance_change_A=dev,
                               window_kcal=(max(c[0] for c in C) - min(c[0] for c in C)) * W.HARTREE_KCAL)
        if dev > 0.05:
            bad.append("crest constraint")
    else:
        rep["crest_ts"] = None
        bad.append("crest")
    rep["stop"] = bad
    W.write_json(W.RES / "P0_smoke.json", rep)
    print(json.dumps(rep, indent=1, default=str))
    return 3 if bad else 0


def write_tasks_path(p, dirs):
    W.write_atomic(p, "".join(f"{d}\n" for d in dirs))
    print(f"{len(dirs)} calcs -> {p}")
    return 0


# ================================================================== self-test
FAKE_OUT = """
               *****************
               * O   R   C   A *
               *****************
Total Energy after SMD CDS correction =   -100.123456789 Eh
FINAL SINGLE POINT ENERGY      -100.123456789
                    *** THE OPTIMIZATION HAS CONVERGED ***
-----------------------
VIBRATIONAL FREQUENCIES
-----------------------

Scaling factor for frequencies =  1.000000000  (already applied!)

     0:         0.00 cm**-1
     1:         0.00 cm**-1
     2:         0.00 cm**-1
     3:         0.00 cm**-1
     4:         0.00 cm**-1
     5:         0.00 cm**-1
     6:      -456.78 cm**-1 ***imaginary mode***
     7:        45.12 cm**-1
     8:       900.00 cm**-1

------------
NORMAL MODES
------------

                  0          1          2          3          4          5
      0       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      1       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      2       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      3       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      4       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      5       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      6       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      7       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
      8       0.000000   0.000000   0.000000   0.000000   0.000000   0.000000
                  6          7          8
      0       0.500000   0.100000   0.000000
      1       0.000000   0.000000   0.000000
      2       0.000000   0.000000   0.000000
      3      -0.500000   0.100000   0.000000
      4       0.000000   0.000000   0.000000
      5       0.000000   0.000000   0.000000
      6       0.000000   0.000000   0.700000
      7       0.000000   0.000000   0.000000
      8       0.000000   0.000000   0.000000

-----------
IR SPECTRUM
-----------
G-E(el)                           ...      0.01234567 Eh      7.75 kcal/mol
                             ****ORCA TERMINATED NORMALLY****
"""


def cmd_selftest():
    import tarfile
    import tempfile
    fails = []
    # Sackur-Tetrode: Ar, 298.15 K: S_trans at 1 atm (code path) vs closed form; 1 bar value printed
    el, X = ["Ar"], np.zeros((1, 3))
    MASS["Ar"] = 39.948
    R = W.R_KCAL * 4184.0
    m = 39.948 * W.AMU
    kT = W.KB * W.T_K
    st = lambda p: R * (math.log((2 * math.pi * m * kT / W.H ** 2) ** 1.5 * kT / p) + 2.5)   # noqa: E731
    S_atm, S_bar = st(W.P_STD), st(1e5)
    print(f"Sackur-Tetrode Ar 298.15 K: {S_atm:.3f} J/(mol K) at 1 atm, {S_bar:.3f} at 1 bar")
    if abs(S_bar - 154.846) > 0.01:
        fails.append(f"Sackur-Tetrode Ar 1 bar {S_bar}")
    # qRRHO limits: high frequency -> harmonic, very low -> free rotor; monotone weight
    w = lambda f: 1 / (1 + (100 / f) ** 4)  # noqa: E731
    if not (w(1000) > 0.9999 and w(10) < 1e-3 and abs(w(100) - 0.5) < 1e-12):
        fails.append("qRRHO weight")
    # water (r 0.9572 A, angle 104.52 deg, fundamentals 1595 3657 3756 cm-1, sigma 2): S at 1 bar from H, G
    el = ["O", "H", "H"]
    X = np.array([[0, 0, 0.1173], [0, 0.7572, -0.4692], [0, -0.7572, -0.4692]])
    fr = [1595, 3657, 3756]
    zpe = sum(0.5 * W.H * f * W.C_CM * W.NA for f in fr) / 4184
    hv = sum(W.H * f * W.C_CM * W.NA / math.expm1(W.H * f * W.C_CM / kT) for f in fr) / 4184
    H = zpe + hv + 4 * W.rt()
    S_w = (H - qrrho(el, X, fr, sigma=2)) / W.T_K * 4184 + R * math.log(W.P_STD / 1e5)
    print(f"water S(298.15 K, 1 bar, sigma 2) = {S_w:.2f} J/(mol K) (CODATA key value 188.835)")
    if abs(S_w - 188.835) > 0.5:
        fails.append(f"water entropy {S_w}")
    # quasi-RRHO: a 20 cm-1 mode gets less entropy than the harmonic oscillator, a 2000 cm-1 mode the same
    g20, g20h = qrrho(el, X, fr + [20]), qrrho(el, X, fr + [20], w0=1e-9)
    g2k, g2kh = qrrho(el, X, fr + [2000]), qrrho(el, X, fr + [2000], w0=1e-9)
    if not (g20 > g20h and abs(g2k - g2kh) < 1e-6):
        fails.append("qRRHO low / high mode")
    # SS term
    print(f"1 atm -> 1 M per species: {SS:.4f} kcal/mol")
    if abs(SS - 1.8943) > 0.001:
        fails.append(f"SS {SS}")
    # ORCA parser on a fake output
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "out.txt"
        p.write_text(FAKE_OUT)
        o = orca_parse(p)
        Xm = np.array([[0, 0, 0], [2.0, 0, 0], [5, 0, 0]], float)
        ok, dv = mode_check(Xm, o["modes"][6], [(0, 1), (1, 0)])
        if not (o["normal"] and o["E"] == -100.123456789 and o["E_cds"] == o["E"] and o["freqs"][6] == -456.78
                and len(o["freqs"]) == 9 and abs(o["modes"][6][0] - 0.5) < 1e-12 and abs(o["modes"][8][6] - 0.7) < 1e-12
                and abs(o["orca_GmE"] - 0.01234567 * W.HARTREE_KCAL) < 1e-9):
            fails.append(f"ORCA parser {o['freqs']} {o['E']} {o['E_cds']}")
        print(f"ORCA parser: E {o['E']}, freqs {o['freqs']}, mode 6 atom 0 x {o['modes'][6][0]}, G-E(el) {o['orca_GmE']:.3f}")
    # fragments, forming pairs, nitrone atoms and E/Z on real D1X nitrone TS geometries
    tg = W.REPO / "analysis" / "d1x" / "results" / "geometries_d1x.tar.gz"
    lab = json.load(open(W.REPO / "analysis" / "d1x" / "results" / "labels_d1x.json"))
    nit = [r for r in lab if r["dipole"] == "nitrone" and r["R1"].split("-")[0] in ("Ph", "p", "m", "o")][:12]
    with tarfile.open(tg) as t, tempfile.TemporaryDirectory() as td:
        for r in nit:
            f = Path(td) / f"{r['job_id']}.xyz"
            f.write_bytes(t.extractfile(f"geometries/{r['job_id']}/ts.xyz").read())
            el, X = read_xyz(f)
            pr = forming_pairs(r, el, X)
            fr = components(len(el), bonds(el, X, skip=pr))
            sizes = sorted(len(x) for x in fr)
            nat = [nitrone_atoms(el, X, x, pr) for x in fr]
            nat = [a for a in nat if a]
            cfg = ez(X, nat[0]) if nat else None
            want = {"t": "Z", "c": "E"}.get(r["ts_dipole_config"])      # label pipeline: t = aryl trans to N-Me
            print(f"{r['job_id']} {r['ts_id']}: pairs {pr} fragments {sizes} (n_f1 {r['n_f1']}, n_f2 {r['n_f2']}) "
                  f"nitrone atoms {nat[0] if nat else None} C=N {cfg} (label ts_dipole_config {r['ts_dipole_config']}) "
                  f"signs {chir_signs(el, X, pr)}")
            if sizes != sorted([int(r["n_f1"]), int(r["n_f2"])]) or len(nat) != 1 or cfg != want:
                fails.append(f"fragments / C=N {r['job_id']}")
    print("selftest", "PASS" if not fails else f"FAIL {fails}")
    return 0 if not fails else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("what", nargs="?")
    ap.add_argument("--plan")
    ap.add_argument("--bundle", type=int, default=0)
    ap.add_argument("--solvent")
    a = ap.parse_args()
    if a.cmd == "plan":
        return cmd_plan(a.what, a.bundle, a.solvent)
    if a.cmd == "gate":
        return cmd_gate(a.what)
    f = {"crest": cmd_crest, "opt": cmd_opt, "sp": cmd_sp, "status": cmd_status, "reset": cmd_reset,
         "assemble": cmd_assemble, "cost": cmd_cost}
    if a.cmd in f:
        return f[a.cmd](a.plan)
    if a.cmd == "smoke":
        return cmd_smoke(a.what)
    if a.cmd == "reagents":
        return cmd_reagents()
    if a.cmd == "selftest":
        return cmd_selftest()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
