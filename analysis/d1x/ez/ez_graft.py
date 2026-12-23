"""ez_graft.py - D1XEZ: start geometries of a transition state in the wanted E/Z form.

graft(t, d): t = the xTB TS of the target in the wrong form (used for its atom order, its graph and the inner geometry of
its substituents), d = the xTB TS of a donor in the wanted form (same dipole and skeleton). Common atoms take the donor's
coordinates; the rest of the target is attached along the donor's bond directions and turned about the new bond.
hold(): GFN2-xTB / ALPB(water) relaxation of a start geometry with the two forming bonds held at given lengths.
No label is used. numpy, RDKit and the xtb program (python 3.9 of the D1 run environment, and later).
"""
from __future__ import annotations

import itertools
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS

STEP_DEG = 60                    # rotation about the new bond (constrained xTB relaxes the rest)
MAX_START = 12                   # start geometries kept per donor, fewest close contacts first
FORCE_K = 1.0                    # Eh/bohr^2, holds the two forming bonds while xTB relaxes everything else
PT = Chem.GetPeriodicTable()


class TS:
    """syms, xyz [n, 3], bonds = covalent pairs inside the fragments, forms = the two forming pairs (0-based)"""

    def __init__(self, syms, xyz, bonds, forms):
        self.syms, self.xyz = list(syms), np.asarray(xyz, dtype=float)
        self.forms = sorted(tuple(sorted(int(i) for i in p)) for p in forms)
        self.bonds = {tuple(sorted((int(i), int(j)))) for i, j in bonds} - set(self.forms)
        self.nbr = {i: set() for i in range(len(self.syms))}
        for i, j in [*self.bonds, *self.forms]:
            self.nbr[i].add(j)
            self.nbr[j].add(i)

    def heavy_mol(self):
        """heavy atoms with isotope = 100 (number of neighbours, H included) + Z; forming bonds are triple (a tag only)"""
        m, idx = Chem.RWMol(), {}
        for i, s in enumerate(self.syms):
            if s != "H":
                a = Chem.Atom(s)
                a.SetNoImplicit(True)
                a.SetIsotope(100 * len(self.nbr[i]) + a.GetAtomicNum())
                idx[i] = m.AddAtom(a)
        for i, j in self.bonds:
            if i in idx and j in idx:
                m.AddBond(idx[i], idx[j], Chem.BondType.SINGLE)
        for i, j in self.forms:
            m.AddBond(idx[i], idx[j], Chem.BondType.TRIPLE)
        m = m.GetMol()
        Chem.FastFindRings(m)
        return m, {v: k for k, v in idx.items()}


def common_atoms(t, d, max_maps=64):
    """[{target atom: donor atom}] heavy atoms of the largest common subgraph that holds both forming bonds"""
    mt, it = t.heavy_mol()
    md, jd = d.heavy_mol()
    r = rdFMCS.FindMCS([mt, md], atomCompare=rdFMCS.AtomCompare.CompareIsotopes, bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                       ringMatchesRingOnly=True, completeRingsOnly=True, timeout=20)
    if r.numAtoms < 5:
        return []
    q = Chem.MolFromSmarts(r.smartsString)
    hits_d = md.GetSubstructMatches(q, uniquify=False, maxMatches=1000)
    hits_t = mt.GetSubstructMatches(q, uniquify=False, maxMatches=1000)
    if not hits_d or not hits_t:
        return []
    out, seen = [], set()
    for ht in hits_t:                                   # one donor match, every target match = every relative match
        m = {it[a]: jd[b] for a, b in zip(ht, hits_d[0])}
        if any(i not in m or j not in m or m[j] not in d.nbr[m[i]] or tuple(sorted((m[i], m[j]))) not in d.forms for i, j in t.forms):
            continue
        k = tuple(sorted(m.items()))
        if k not in seen:
            seen.add(k)
            out.append(m)
        if len(out) >= max_maps:
            break
    return out


def _rot(axis, ang):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * (k @ k)


def _onto(a, b):
    """proper rotation that turns the unit vector a onto the unit vector b"""
    v, c = np.cross(a, b), float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
        return _rot(p / np.linalg.norm(p), np.pi)
    return _rot(v / s, np.arctan2(s, c))


def _piece(t, root, stop):
    """atoms of the target reached from root without passing the atom stop"""
    seen, todo = {root}, [root]
    while todo:
        for j in t.nbr[todo.pop()]:
            if j != stop and j not in seen:
                seen.add(j)
                todo.append(j)
    return seen


def close_contacts(t, X):
    """sum over non-bonded pairs (more than two bonds apart, no forming fragment pair) of the overlap below 0.75 x the sum
    of the van der Waals radii"""
    n = len(t.syms)
    r = np.array([PT.GetRvdw(s) for s in t.syms])
    near = np.eye(n, dtype=bool)
    for i in range(n):
        for j in t.nbr[i]:
            near[i, j] = True
            for k in t.nbr[j]:
                near[i, k] = True
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    over = np.clip(0.75 * (r[:, None] + r[None]) - D, 0, None)
    over[near] = 0
    return float(over.sum() / 2)


def place(t, d, m):
    """all start geometries for one map m {target heavy atom: donor heavy atom}"""
    X = np.full((len(t.syms), 3), np.nan)
    for i, j in m.items():
        X[i] = d.xyz[j]
    choices = []                                        # per mapped atom: ways to give its free neighbours the donor's directions
    for i, j in m.items():
        free_t = sorted(k for k in t.nbr[i] if k not in m)
        used = {m[k] for k in t.nbr[i] if k in m}
        free_d = sorted(k for k in d.nbr[j] if k not in used)
        if len(free_t) != len(free_d):
            return []
        if not free_t:
            continue
        heavy, hyd = [k for k in free_t if t.syms[k] != "H"], [k for k in free_t if t.syms[k] == "H"]
        ways = []
        for dirs in itertools.permutations(free_d, len(heavy)):
            rest = [k for k in free_d if k not in dirs]
            ways.append([(i, k, j, e) for k, e in zip(heavy, dirs)] + [(i, k, j, e) for k, e in zip(hyd, rest)])
        choices.append(ways)
    out = []
    for combo in itertools.islice(itertools.product(*choices), 64):
        base, turns = X.copy(), []
        ok = True
        for i, k, j, e in (x for ways in combo for x in ways):
            part = _piece(t, k, i)
            if i in part or part & set(m):
                ok = False                              # the rest is tied to the common part at two places
                break
            idx = sorted(part)
            u = d.xyz[e] - d.xyz[j]
            u /= np.linalg.norm(u)
            b = t.xyz[k] - t.xyz[i]
            R = _onto(b / np.linalg.norm(b), u)
            base[idx] = (t.xyz[idx] - t.xyz[i]) @ R.T + d.xyz[j]
            if any(t.syms[a] != "H" for a in idx if a != k):
                turns.append((idx, d.xyz[j], u))
        if not ok or np.isnan(base).any():
            continue
        steps = [range(0, 360, STEP_DEG)] * len(turns)
        for angs in itertools.islice(itertools.product(*steps), 216):
            Y = base.copy()
            for (idx, o, u), a in zip(turns, angs):
                if a:
                    Y[idx] = (Y[idx] - o) @ _rot(u, np.deg2rad(a)).T + o
            out.append(Y)
    return out


def graft(t, d, keep=lambda X: True):
    """start geometries of t in the form of d that pass keep(X) (form and product stereochemistry), best contacts first,
    duplicates (same place for the same element) removed"""
    pool, seen = [], set()
    for m in common_atoms(t, d):
        for X in place(t, d, m):
            o = np.argsort(t.syms, kind="stable")
            key = tuple(sorted((t.syms[i], *np.round(X[i], 1)) for i in o if t.syms[i] != "H"))
            if key in seen:
                continue
            seen.add(key)
            pool.append((close_contacts(t, X), len(pool), X))
    pool.sort(key=lambda p: p[:2])
    out = []
    for c, _, X in pool:
        if keep(X):
            out.append((c, X))
        if len(out) >= MAX_START:
            break
    return out


def n_common(t, d):
    m = common_atoms(t, d, max_maps=1)
    return len(m[0]) if m else 0


def hold(syms, X, forms, charge, wd, lengths=None):
    """(energy in Eh, coordinates) after xtb --opt loose with the forming bonds held at lengths (default: as in X); None if
    xtb failed"""
    if lengths is None:
        lengths = [float(np.linalg.norm(X[i] - X[j])) for i, j in forms]
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{s:<2} {x:15.8f} {y:15.8f} {z:15.8f}\n" for s, (x, y, z) in zip(syms, X))
    (wd / "in.xyz").write_text(f"{len(syms)}\n\n{body}")
    held = "".join(f" distance: {i + 1}, {j + 1}, {v:.4f}\n" for (i, j), v in zip(forms, lengths))
    (wd / "hold.inp").write_text(f"$constrain\n force constant={FORCE_K}\n{held}$end\n")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_STACKSIZE="2G")
    cmd = [os.environ.get("XTB_BIN", "xtb"), "in.xyz", "--opt", "loose", "--alpb", "water", "--gfn", "2", "--chrg", str(int(charge)),
           "--uhf", "0", "--input", "hold.inp"]
    try:
        r = subprocess.run(cmd, cwd=wd, capture_output=True, text=True, env=env, timeout=1800)
    except subprocess.TimeoutExpired:
        return None
    e = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", r.stdout)
    if not e or not (wd / "xtbopt.xyz").is_file():
        return None
    lines = (wd / "xtbopt.xyz").read_text().splitlines()[2:2 + len(syms)]
    return float(e[-1]), np.array([[float(v) for v in ln.split()[1:4]] for ln in lines])


def distinct(items, tol_kcal=0.05):
    """[(energy, X)] sorted by energy, one of each energy (within tol_kcal)"""
    out = []
    for e, X in sorted(items, key=lambda p: p[0]):
        if all(abs(e - f) * 627.5095 > tol_kcal for f, _ in out):
            out.append((e, X))
    return out
