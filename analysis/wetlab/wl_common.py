"""wl_common.py - WETLAB_SELECT: paths, the design (X, Y, sigma_p, sigma* grid), thresholds and small helpers.

Standard library + numpy/pandas only. Every path can be overridden by an environment variable of the same name
(WL_BASE, WL_RESULTS, WL_PGS, ...); the defaults are the cluster paths of the instruction file.
The thresholds below are the user-approved defaults of the plan (2026-12-19) and are fixed before any model
prediction or DFT value of the grid is read (Phase A commit).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent                      # analysis/wetlab
REPO = HERE.parents[1]
RES = Path(os.environ.get("WL_RESULTS", HERE / "results"))

# ------------------------------------------------------------------ roots (scratch; never inside the repository)
WL = Path(os.environ.get("WL_BASE", "/gpfs/tmp_cpu2/yeseo1ee/wetlab"))
WG = Path(os.environ.get("WL_G2", WL / "g2"))                # xTB G2 + tokens (route X-1), = DEP_SCRATCH there
WD = Path(os.environ.get("WL_DFT", WL / "dft"))              # label-level DFT, = D1X_BASE for analysis/d1x tools
WM = Path(os.environ.get("WL_MODEL", WL / "model"))          # token links, pairs, predictions
WP = Path(os.environ.get("WL_PRECISE", WL / "precise"))      # precise DFT
PGS = Path(os.environ.get("WL_PGS", WL / "pairgnn-share"))   # pairgnn-share checkout (files checked in Phase 0)
PGTOK = Path(os.environ.get("WL_PGTOK", "/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens"))   # the model's D1 tokens
XG = Path(os.environ.get("WL_XG", "/gpfs/tmp_cpu2/yeseo1ee/d1x/g2"))                     # D1XG2 scratch (read only)
SIGMA_CSV = REPO / "analysis" / "d1_pair" / "sigma_hansch1991.csv"                      # Hansch, Leo, Taft 1991

# ------------------------------------------------------------------ design
CORES = {"8A": "nitrone/A", "8B": "nitrone/B"}             # 8A nitrone + p-Y-styrene, 8B nitrone + 2-(p-Y-phenyl)norbornene
X_LABELS = ["p-NMe2", "p-OMe", "p-Me", "Ph", "p-F", "p-Cl", "p-CO2Me", "p-CF3", "p-CN", "p-NO2"]   # R1 (nitrone C-aryl)
Y_PARA = ["p-Ac", "p-Bn", "p-Br", "p-CF3", "p-CHO", "p-CN", "p-CO2Me", "p-Cl", "p-F", "p-Me", "p-NH2", "p-NMe2",
          "p-NO2", "p-OH", "p-OMe", "p-Ph", "p-SMe", "p-SiMe3", "p-Ts", "p-tBu"]
Y_LABELS = Y_PARA + ["Ph"]                                   # R2 (alkene aryl); Ph = unsubstituted phenyl (Y = H)
REF_ORDER = ["Ph", "p-Me", "p-F", "p-OMe", "p-Cl", "p-CO2Me", "p-CF3", "p-CN", "p-NMe2", "p-NO2"]  # row reference
EXPECTED = {"8A": 840, "8B": 1680, "cells": 420}
TS_ID = re.compile(r"^(?P<cell>.+)_(?P<r>r\d)(?:_(?P<face>exo|endo))?_(?P<s>s\d+)$")

# ------------------------------------------------------------------ thresholds (plan defaults, approved 2026-12-19)
TAU_K = 0.5          # kcal/mol: Set 0, kink size K of strain and of inter
TAU_S = 0.25         # kcal/mol: "straight" barrier (Set 0, Set V)
TAU_B = 0.5          # kcal/mol: barrier kink of Set I and Set S (0.37 log k at 25 C)
TAU_V = 1.0          # kcal/mol per sigma: barrier slope difference solvent 1 vs solvent 2
F_MIN = 0.7          # share of the slope-change difference carried by the knob channel (Set I inter, Set S strain)
DOM_WINDOW = 3.6     # kcal/mol: 2 x interior barrier MAE 1.818 (D1XS primary, lam max): labels that may dominate
SEEDS = 5
SEED_PASS = 4        # a bundle passes the model screen if >= 4 of the 5 seed networks pass
N_Y0, N_YI = 5, 2
PRECISE_WINDOW = 4.0  # kcal/mol: label-level TS within this of the lowest label of the reaction go to the precise level
T_K = 298.15
SOLVENTS = ["toluene", "chloroform", "acetonitrile", "dmso", "methanol"]   # ORCA SMD names (Phase 0 P-0 checks them)
ALPB = {"toluene": "toluene", "chloroform": "chcl3", "acetonitrile": "acetonitrile", "dmso": "dmso",
        "methanol": "methanol"}                                              # xtb / CREST ALPB names
SMD_EPS = {"toluene": 2.3741, "chloroform": 4.7113, "acetonitrile": 35.688, "dmso": 46.826, "methanol": 32.613}

# ------------------------------------------------------------------ physical constants (CODATA 2018)
KB = 1.380649e-23
H = 6.62607015e-34
NA = 6.02214076e23
C_CM = 2.99792458e10
R_KCAL = 8.314462618 / 4184.0                                # kcal/(mol K)
HARTREE_KCAL = 627.5094740631
AMU = 1.66053906660e-27
P_STD = 101325.0


def rt(T=T_K):
    return R_KCAL * T


def spread_max(T=T_K):
    """Largest row spread of dG++ that keeps every half-life inside 10 min .. 48 h at one temperature: RT ln(288)."""
    return rt(T) * math.log(48 * 60 / 10)


def sigma_table():
    """{X label: sigma_p} for the 10 nitrones (Ph -> H). Reads analysis/d1_pair/sigma_hansch1991.csv."""
    import pandas as pd
    s = pd.read_csv(SIGMA_CSV).set_index("X").sigma_p
    return {x: float(s["H" if x == "Ph" else x.split("-", 1)[1]]) for x in X_LABELS}


def sigma_star_grid(sig=None):
    """Midpoints between neighbouring sigma_p values with >= 3 nitrones on each side (5 values)."""
    sig = sig or sigma_table()
    xs = sorted(set(sig.values()))
    out = []
    for a, b in zip(xs, xs[1:]):
        p = round((a + b) / 2, 6)
        if sum(v < p for v in sig.values()) >= 3 and sum(v > p for v in sig.values()) >= 3:
            out.append(p)
    return out


def label_of(ts_id: str) -> str:
    """'NI8-B_Ph_p-Cl_r1_exo_s1' -> 'r1_exo_s1' (regio, face, stereo index: the TS label shared along a row)."""
    m = TS_ID.match(ts_id)
    return "_".join(v for v in (m["r"], m["face"], m["s"]) if v)


def sha256(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def guard(path) -> Path:
    """Writes are allowed only under $WL and analysis/wetlab/results."""
    q = Path(os.path.abspath(path))
    for r in (WL, RES):
        if q == r or r in q.parents:
            return q
    raise SystemExit(f"STOP: write outside {WL} / {RES}: {q}")


def write_atomic(path, data) -> Path:
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    if callable(data):
        os.close(fd)
        data(tmp)
    else:
        with os.fdopen(fd, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)
    return path


def write_json(path, obj) -> Path:
    return write_atomic(path, json.dumps(obj, indent=1, default=str, allow_nan=True) + "\n")


def write_csv(path, df) -> Path:
    return write_atomic(path, lambda p: df.to_csv(p, index=False))


def read_json(path):
    return json.loads(Path(path).read_text())
