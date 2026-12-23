"""ez_side.py - D1XEZ: on which side of the new ring the middle atom of a bent dipole stands (the endo/exo question).

Nitrones, azomethine ylides and carbonyl ylides are bent. In the transition state their middle atom folds out of the plane of
the four atoms that form the two new bonds, either to the side of the alkene's substituent (skeletons A and AppZ) or ring
(B and Bp), or to the other side. If the dipole carries a substituent, the E/Z form and the product fix the side. If it carries
none, both sides give the same product, so neither the stereo check nor the form sees a mix-up. Alkynes (C, Cp, D, Dp) and
alkenes with a substituent on both faces (Ap, AppE) have no such side. numpy only, no label value is used.
"""
from __future__ import annotations

import numpy as np

BENT = ("nitrone", "azomethine ylide", "carbonyl ylide")
KIND = dict(A="substituent", AppZ="substituent", B="ring", Bp="ring")
SIDES = {1: "over", -1: "away"}                          # over = the side of the substituent or ring, away = the other side
R_COV = {"H": .31, "C": .76, "N": .71, "O": .66, "F": .57, "Si": 1.11, "S": 1.05, "Cl": 1.02, "Br": 1.20}    # Cordero 2008


def pairs(forms):
    """'8-13 9-10' or [[8, 13], [9, 10]] -> [(8, 13), (9, 10)], 0-based"""
    if isinstance(forms, str):
        forms = [p.split("-") for p in forms.split()]
    return [tuple(int(i) for i in p) for p in forms]


def side(syms, xyz, forms, dipole, skeleton):
    """'over', 'away' or '' (the reaction has no such side)"""
    if dipole not in BENT or skeleton not in KIND:
        return ""
    X, r = np.asarray(xyz, dtype=float), np.array([R_COV[s] for s in syms])
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    bond = (D < 1.25 * (r[:, None] + r[None])) & ~np.eye(len(syms), dtype=bool)
    p, q = pairs(forms)
    for i, j in (p, q):
        bond[i, j] = bond[j, i] = False
    ends = [(p[1 - k], q[1 - m], p[k], q[m]) for k in (0, 1) for m in (0, 1) if bond[p[k], q[m]]]
    if len(ends) != 1:
        raise ValueError(f"reaction centre not recognised: {len(ends)} alkene bonds")
    a, c, d, e = ends[0]                                  # a-d and c-e are the forming bonds, d-e the alkene
    mid = [i for i in np.flatnonzero(bond[a] & bond[c]) if syms[i] != "H"]
    if len(mid) != 1:
        raise ValueError(f"reaction centre not recognised: {len(mid)} middle atoms")
    P = X[[a, c, d, e]]
    n = np.linalg.svd(P - P.mean(0))[2][2]                # normal of the plane of the four atoms
    fold, h = float((X[mid[0]] - P.mean(0)) @ n), 0.0
    for z, other in ((d, e), (e, d)):
        for y in np.flatnonzero(bond[z]):
            if y == other or syms[y] == "H":
                continue
            seen, todo = {z, y}, [y]                      # does y lead back to the other alkene carbon?
            while todo:
                for k in np.flatnonzero(bond[todo.pop()]):
                    if k not in seen:
                        seen.add(k)
                        todo.append(k)
            if (other in seen) == (KIND[skeleton] == "ring"):
                h += float((X[y] - X[z]) @ n)
    return SIDES[int(np.sign(h * fold))] if abs(h * fold) > 1e-3 else ""


def read_xyz(text):
    """(symbols, coordinates) of an xyz file"""
    rows = [ln.split() for ln in text.splitlines()[2:] if ln.strip()]
    n = int(text.split(None, 1)[0])
    return [w[0] for w in rows[:n]], np.array([[float(v) for v in w[1:4]] for w in rows[:n]])
