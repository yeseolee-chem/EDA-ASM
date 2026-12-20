#!/usr/bin/env python3
"""score.py - WETLAB_SELECT row shapes, set conditions, bundle ranking (Phase D) and the DFT gates G1 / G2 (Phase E).

    python score.py model           # reactot env: results/C_pred/*.csv -> results/D_rows.csv, D_bundles.csv, D_select.json,
                                    #   D_top_rows.png
    python score.py gate g1         # results/E_labels_3ch.csv -> results/E_G1.json (Set 0 on label-level DFT, sigma* fixed)
    python score.py gate g2         # -> results/E_G2.json (Set I, Set S with the G1 sigma*)
    python score.py selftest        # synthetic rows with known kinks (no input files)

Row shape (plan "행 점수"). A row = one core, one Y (R2), one TS label (regio, face, stereo), the 10 nitrones X.
e_c(sigma_X) = value of channel c (strain, inter, solv, barrier; kcal/mol) relative to one reaction of the row (any
constant offset cancels below). Fits by least squares over the row's points:
    line   e = a + b sigma
    hinge  e = a + b sigma + db max(0, sigma - s*)
K_c(s*) = max over the row's points |hinge fit - line fit| (kcal/mol); db_c(s*) = slope change at s*.
s* is one of the 5 midpoints of wl_common.sigma_star_grid() that leave >= 3 points on each side.
Row s* (Set 0 row) = argmin over the grid of RSS_hinge(strain) + RSS_hinge(inter); it is kept for the bundle.

Conditions (margins m = (value - tau) / tau for ">= tau", (tau - value) / tau for "<= tau"; a sign condition that
fails gives m = -1, one that holds adds no margin; pass = every m >= 0):
  Set 0 (8A, Y0)    K_strain >= TAU_K, K_inter >= TAU_K, sign(db_strain) = -sign(db_inter), K_barrier <= TAU_S
  Set I (8A, YI)    K_barrier >= TAU_B, f_inter >= F_MIN,
                    f_inter = |db_inter^I - db_inter^0| / sum_c |db_c^I - db_c^0|  (c = strain, inter, solv)
  Set S (8B, Y0)    K_barrier >= TAU_B, f_strain >= F_MIN (same form with S and strain),
                    sign(db_barrier^S) = -sign(db_barrier^I)
Model screen (Phase D): values from the deployed model, pair (X Y, ref Y) of the same row, one prediction per seed
network. Dominance from the ensemble: absolute barrier of a grid TS = mean over its axis anchors j of
(DFT barrier_j + y^_barrier(i, j)). Plausible labels of a row = labels within DOM_WINDOW of the lowest label at some
X (labels with no anchor estimate count as plausible). Pathway switch (D-24) = the dominant label L* (lowest at the most
X, ties: lower mean) lies more than DOM_WINDOW above the lowest label at some X (flag; such a bundle is left out of the
ranking); any change of the lowest label is reported as switch_any. Every plausible label combination must pass. Bundle
(Y0, YI) margin per seed = min over all conditions and combinations; a bundle passes if >= SEED_PASS of the 5 seeds
pass; ranking key = (passes, second-smallest seed margin, then (D-27) m2_nosign = the same over the non-sign margins).
G1 list = the first N_Y0 distinct Y0 in ranking order (round 1) and the next N_Y0 (round 2); for each Y0 the first N_YI
YI of its bundles. A label row with fewer than 9 of the 10 X makes the bundle "incomplete" (left out of the ranking).
DFT gates (Phase E, D-28): the row value at each X is the Boltzmann sum over the ok labels (as G3 / G4 and the measured
total k), channels Boltzmann-weighted; an X counts if L* is ok there and the estimated share of missing labels is
<= MISS_MAX; the row fails ("regio switch") if the major regio changes along X and ("incomplete") if fewer than 9 X
count. G1 fixes s* from the DFT Set 0 row.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

CH = ("strain", "inter", "solv", "barrier")
CH3 = ("strain", "inter", "solv")
MIN_POINTS = 9
MISS_MAX = 0.10   # D-28: estimated share of missing labels; barrier bias -RT ln(1 - 0.1) = 0.062 = TAU_S / 4


# ------------------------------------------------------------------ fits
def _fit(x, y, s=None):
    A = np.c_[np.ones(len(x)), x] if s is None else np.c_[np.ones(len(x)), x, np.maximum(0.0, x - s)]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    yh = A @ coef
    return coef, yh, float(((y - yh) ** 2).sum())


def valid_s(x, grid):
    return [s for s in grid if (x < s).sum() >= 3 and (x > s).sum() >= 3]


def kink(x, y, s):
    """K (max |hinge - line| over the points), db (slope change), b (line slope), rss (hinge)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cl, yl, _ = _fit(x, y)
    ch, yh, rss = _fit(x, y, s)
    return dict(K=float(np.abs(yh - yl).max()), db=float(ch[2]), b=float(cl[1]), rss=rss)


def row_sstar(x, ys, grid):
    """argmin over the valid grid of the summed hinge RSS of the given channels (first in grid order on ties)."""
    best, arg = math.inf, None
    for s in valid_s(np.asarray(x, float), grid):
        tot = sum(kink(x, y, s)["rss"] for y in ys)
        if tot < best - 1e-15:
            best, arg = tot, s
    return arg


def shape(row: pd.DataFrame, s):
    """row: columns sigma + CH. -> {c: kink dict} at s."""
    x = row.sigma.to_numpy(float)
    return {c: kink(x, row[c].to_numpy(float), s) for c in CH}


def _m_ge(v, tau):
    return (v - tau) / tau


def _m_le(v, tau):
    return (tau - v) / tau


def sign_m(a, b):
    """condition sign(a) = -sign(b): margin None if it holds, -1 if not."""
    return None if (a > 0 > b) or (a < 0 < b) else -1.0


def set0(row, s=None, grid=None):
    grid = grid or W.sigma_star_grid()
    x = row.sigma.to_numpy(float)
    if s is None:
        s = row_sstar(x, [row.strain.to_numpy(float), row.inter.to_numpy(float)], grid)
    if s is None or s not in valid_s(x, grid):
        return dict(s=s, shape=None, margins={"sigma_star_invalid": -1.0})
    sh = shape(row, s)
    m = {"K_strain": _m_ge(sh["strain"]["K"], W.TAU_K), "K_inter": _m_ge(sh["inter"]["K"], W.TAU_K),
         "K_barrier": _m_le(sh["barrier"]["K"], W.TAU_S)}
    sg = sign_m(sh["strain"]["db"], sh["inter"]["db"])
    if sg is not None:
        m["sign_strain_inter"] = sg
    return dict(s=s, shape=sh, margins=m)


def fshare(sh_knob, sh_0, channel):
    d = {c: abs(sh_knob[c]["db"] - sh_0[c]["db"]) for c in CH3}
    tot = sum(d.values())
    return d[channel] / tot if tot > 1e-12 else float("nan")


def set_knob(row_knob, sh_0, s, channel):
    if s not in valid_s(row_knob.sigma.to_numpy(float), W.sigma_star_grid()):
        return dict(shape=None, f=float("nan"), margins={"sigma_star_invalid": -1.0})
    sh = shape(row_knob, s)
    f = fshare(sh, sh_0, channel)
    m = {"K_barrier": _m_ge(sh["barrier"]["K"], W.TAU_B), f"f_{channel}": _m_ge(f, W.F_MIN) if f == f else -1.0}
    return dict(shape=sh, f=f, margins=m)


def bundle_margin(r0, rI, rS, s=None):
    """Set 0 + Set I + Set S for one label combination -> (weakest margin, details)."""
    a = set0(r0, s)
    if a["shape"] is None:
        return -1.0, dict(s=a["s"], margins={"0:sigma_star_invalid": -1.0}, set0=a, setI=None, setS=None)
    b = set_knob(rI, a["shape"], a["s"], "inter")
    c = set_knob(rS, a["shape"], a["s"], "strain")
    m = {**{f"0:{k}": v for k, v in a["margins"].items()}, **{f"I:{k}": v for k, v in b["margins"].items()},
         **{f"S:{k}": v for k, v in c["margins"].items()}}
    if b["shape"] is not None and c["shape"] is not None:
        sg = sign_m(b["shape"]["barrier"]["db"], c["shape"]["barrier"]["db"])
        if sg is not None:
            m["IS:sign_barrier"] = sg
    return min(m.values()), dict(s=a["s"], margins=m, set0=a, setI=b, setS=c)


# ------------------------------------------------------------------ model screen (Phase D)
def model_rows(pred: pd.DataFrame, pairs: pd.DataFrame, sig: dict) -> pd.DataFrame:
    """Row points from the 'row' pairs: e_c(X) = y^_c(X, ref); the reference point itself is 0."""
    r = pairs[pairs.kind == "row"].merge(pred[["pair_id", *CH]], on="pair_id")
    pts = r[["core", "Y", "label", "X", *CH]].copy()
    refs = r.drop_duplicates(["core", "Y", "label"])[["core", "Y", "label", "ref_X"]].rename(columns={"ref_X": "X"})
    for c in CH:
        refs[c] = 0.0
    out = pd.concat([pts, refs], ignore_index=True)
    out["sigma"] = out.X.map(sig)
    return out.sort_values(["core", "Y", "label", "sigma"]).reset_index(drop=True)


def dominance(pred_ens: pd.DataFrame, pairs: pd.DataFrame, axis_barrier: dict):
    """-> {(core, Y): (plausible labels, switch flag, table)} from the ensemble anchor fill."""
    a = pairs[pairs.kind.isin(["XH", "HY"])].merge(pred_ens[["pair_id", "barrier"]], on="pair_id")
    a["E"] = [axis_barrier[int(j)] + y for j, y in zip(a.j_rxn, a.barrier)]
    est = a.groupby(["core", "Y", "label", "X"]).E.mean().reset_index()
    labels_all = pairs.groupby(["core", "Y"]).label.unique().to_dict()
    out = {}
    for key, labs in labels_all.items():
        e = est[(est.core == key[0]) & (est.Y == key[1])].copy()
        plaus = set(labs) - set(e.label)                    # no estimate at all -> plausible
        lows = []
        for x, ex in e.groupby("X"):
            mn = ex.E.min()
            plaus |= set(ex.loc[ex.E <= mn + W.DOM_WINDOW, "label"])
            lows.append(ex.loc[ex.E.idxmin(), "label"])
        # D-24: switch = the dominant label L* (lowest at the most X, ties: lower mean) is more than DOM_WINDOW above the
        # lowest label at some X; any change of the lowest label is kept as switch_any (reported only)
        gap = 0.0
        if lows:
            cnt = pd.Series(lows).value_counts()
            top = [l for l in cnt.index if cnt[l] == cnt.max()]
            lstar = min(top, key=lambda l: e[e.label == l].E.mean())
            for x, ex in e.groupby("X"):
                el = ex[ex.label == lstar]
                if len(el):
                    gap = max(gap, float(el.E.iloc[0] - ex.E.min()))
        e.attrs.update(switch_any=len(set(lows)) > 1, switch_gap=gap)
        out[key] = (sorted(plaus), gap > W.DOM_WINDOW, e)
    return out


def axis_barriers(reactions_csv) -> dict:
    """DFT barrier (kcal/mol) of every model data set reaction (anchor values) = column barrier of reactions.csv."""
    r = pd.read_csv(reactions_csv)
    return dict(zip(r.rxn_id.astype(int), r.barrier.astype(float)))


def cmd_model() -> int:
    t0 = time.time()
    sig = W.sigma_table()
    grid = W.sigma_star_grid(sig)
    pairs = pd.read_csv(W.RES / "C_pairs.csv", keep_default_na=False)
    preds = {k: pd.read_csv(W.RES / "C_pred" / f"seed{k}.csv") for k in range(W.SEEDS)}
    ens = pd.read_csv(W.RES / "C_pred" / "ensemble.csv")
    axis = axis_barriers(W.PGS / "pipeline" / "model" / "data" / "reactions.csv")
    dom = dominance(ens, pairs, axis)
    rows = {k: model_rows(p, pairs, sig) for k, p in preds.items()}
    rows["ens"] = model_rows(ens, pairs, sig)
    R = {k: {key: g for key, g in v.groupby(["core", "Y", "label"])} for k, v in rows.items()}

    def get(k, core, y, lab):
        g = R[k].get((core, y, lab))
        return g if g is not None and len(g) >= MIN_POINTS else None

    # per-row table (diagnostic): each label row, each seed, at its own Set 0 sigma* (8A) for reference
    rec_rows = []
    for k in list(range(W.SEEDS)) + ["ens"]:
        for (core, y, lab), g in R[k].items():
            if len(g) < MIN_POINTS:
                rec_rows.append(dict(seed=k, core=core, Y=y, label=lab, n=len(g), status="incomplete"))
                continue
            a = set0(g, grid=grid)
            rec = dict(seed=k, core=core, Y=y, label=lab, n=len(g), status="ok" if a["shape"] else "no sigma*", s=a["s"])
            for c in (CH if a["shape"] else ()):
                rec[f"K_{c}"], rec[f"db_{c}"], rec[f"b_{c}"] = (a["shape"][c][q] for q in ("K", "db", "b"))
            pl, sw, _ = dom[(core, y)]
            rec["plausible"], rec["switch"] = lab in pl, sw
            rec_rows.append(rec)
    W.write_csv(W.RES / "D_rows.csv", pd.DataFrame(rec_rows))

    # bundles
    out = []
    for y0, yi in itertools.permutations(W.Y_LABELS, 2):
        P0, sw0, e0 = dom[("8A", y0)]
        PI, swI, eI = dom[("8A", yi)]
        PS, swS, eS = dom[("8B", y0)]
        rec = dict(Y0=y0, YI=yi, P0=" ".join(P0), PI=" ".join(PI), PS=" ".join(PS),
                   switch=bool(sw0 or swI or swS), incomplete=False,
                   switch_any=bool(e0.attrs["switch_any"] or eI.attrs["switch_any"] or eS.attrs["switch_any"]),
                   switch_gap=max(e0.attrs["switch_gap"], eI.attrs["switch_gap"], eS.attrs["switch_gap"]))
        ms, worst, ms_ns = [], [], []
        for k in range(W.SEEDS):
            best = math.inf
            best_ns = math.inf                              # D-27: tie-break margin without the sign conditions
            wname = ""
            for l0, li, ls in itertools.product(P0, PI, PS):
                r0, rI, rS = get(k, "8A", y0, l0), get(k, "8A", yi, li), get(k, "8B", y0, ls)
                if r0 is None or rI is None or rS is None:
                    rec["incomplete"] = True
                    best = best_ns = -math.inf
                    wname = f"incomplete {l0}/{li}/{ls}"
                    break
                m, d = bundle_margin(r0, rI, rS)
                best_ns = min(best_ns, min((v for q, v in d["margins"].items() if "sign" not in q), default=0.0))
                if m < best:
                    best, wname = m, f"{l0}/{li}/{ls} " + min(d["margins"], key=d["margins"].get)
            ms.append(best)
            ms_ns.append(best_ns)
            worst.append(wname)
        for k in range(W.SEEDS):
            rec[f"m_seed{k}"], rec[f"weakest_seed{k}"] = ms[k], worst[k]
        rec["n_pass"] = int(sum(m >= 0 for m in ms))
        rec["passes"] = rec["n_pass"] >= W.SEED_PASS
        rec["m2"] = sorted(ms)[1]
        rec["m2_nosign"] = sorted(ms_ns)[1]
        out.append(rec)
    B = pd.DataFrame(out)
    B["ranked"] = ~(B.switch | B.incomplete)
    B = B.sort_values(["ranked", "passes", "m2", "m2_nosign", "Y0", "YI"],
                  ascending=[False, False, False, False, True, True]).reset_index(drop=True)
    B["rank"] = np.where(B.ranked, np.arange(1, len(B) + 1), 0)
    W.write_csv(W.RES / "D_bundles.csv", B)

    order = []
    for y in B.loc[B.ranked, "Y0"]:
        if y not in order:
            order.append(y)
    sel = {}
    for y in order[: 2 * W.N_Y0]:
        b = B[B.ranked & (B.Y0 == y)]
        sel[y] = dict(YI=b.YI.head(W.N_YI).tolist(), bundle_passes=bool(b.passes.iloc[0]), m2=float(b.m2.iloc[0]),
                      m2_nosign=float(b.m2_nosign.iloc[0]), n_pass=int(b.n_pass.iloc[0]))
    res = dict(round1=order[: W.N_Y0], round2=order[W.N_Y0: 2 * W.N_Y0], per_Y0=sel,
               n_bundles=len(B), n_ranked=int(B.ranked.sum()), n_passing_bundles=int((B.ranked & B.passes).sum()),
               n_Y0_with_passing_bundle=int(B[B.ranked & B.passes].Y0.nunique()),
               n_switch=int(B.switch.sum()), n_switch_any=int(B.switch_any.sum()), n_incomplete=int(B.incomplete.sum()),
               thresholds=dict(TAU_K=W.TAU_K, TAU_S=W.TAU_S, TAU_B=W.TAU_B, F_MIN=W.F_MIN, DOM_WINDOW=W.DOM_WINDOW,
                               SEED_PASS=W.SEED_PASS, sigma_star_grid=grid),
               seconds=round(time.time() - t0, 1))
    W.write_json(W.RES / "D_select.json", res)
    try:
        figure_top(R["ens"], res["round1"], sig)
    except Exception as e:                                                # noqa: BLE001
        print("figure not drawn:", type(e).__name__, e)
    print(json.dumps({k: res[k] for k in ("round1", "round2", "n_ranked", "n_passing_bundles", "n_Y0_with_passing_bundle",
                                          "n_switch", "n_incomplete")}))
    return 0


def figure_top(R_ens, y0s, sig):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"strain": "#D55E00", "inter": "#0072B2", "solv": "#009E73", "barrier": "#1A1A1A"}
    fig, axs = plt.subplots(1, len(y0s), figsize=(3.0 * len(y0s), 2.8), sharey=False, squeeze=False)
    for ax, y in zip(axs[0], y0s):
        labs = sorted(l for (c, yy, l) in R_ens if c == "8A" and yy == y)
        g = R_ens[("8A", y, labs[0])]
        for c in CH:
            ax.plot(g.sigma, g[c] - g[c].iloc[0], "o-", ms=3, lw=1, color=col[c], label=c)
        ax.set_title(f"8A {y} {labs[0]} (ensemble)", fontsize=8)
        ax.set_xlabel("sigma_p of X")
    axs[0][0].set_ylabel("e_c relative to first X (kcal/mol)")
    axs[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(W.guard(W.RES / "D_top_rows.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ DFT gates (Phase E)
def dft_rows(lab: pd.DataFrame, sig: dict):
    """label-level 3-channel table -> {(core, Y): (row DataFrame or None, reason, details)}  (D-28).

    Row value at each X = Boltzmann sum over the ok labels of that X, the same reaction value as precise.py (G3, G4) and
    experiment.py (total k): w_l = exp(-B_l/RT) / sum_l exp(-B_l/RT), barrier = -RT ln sum_l exp(-B_l/RT),
    c = sum_l w_l c_l (c = strain, inter, solv), T = W.T_K.
    Dominant label L* = the label that is lowest at the most X (ties: lower mean barrier); an X counts only if L* is ok
    there and the estimated share of the missing labels is <= MISS_MAX. Missing label m at X = ok at another X of the row,
    not ok here; its barrier is estimated as B_L*(X) + median over the X where both are ok of (B_m - B_L*); a missing
    label that is never ok together with L* makes the X not count. Fail "regio switch" if the major regio (largest sum of
    w over the labels of one regio) differs between the counted X (= the G4 rule); fail "incomplete" if fewer than
    MIN_POINTS X count."""
    rt = W.rt()
    out = {}
    ok = lab[lab.status == "ok"].copy()
    for (core, y), gall in lab.groupby(["core", "R2"]):
        gk = ok[(ok.core == core) & (ok.R2 == y)]
        info = dict(labels_never_ok=sorted(set(gall.label) - set(gk.label)))
        if not len(gk):
            out[(core, y)] = (None, "incomplete: no ok label", info)
            continue
        low = gk.loc[gk.groupby("R1").barrier.idxmin()]
        cnt = low.label.value_counts()
        top = [l for l in cnt.index if cnt[l] == cnt.max()]
        lstar = min(top, key=lambda l: gk[gk.label == l].barrier.mean())
        piv = gk.pivot_table(index="R1", columns="label", values="barrier", aggfunc="first")
        off = {m: float((piv[m] - piv[lstar]).dropna().median()) if (piv[m] - piv[lstar]).notna().any() else None
               for m in piv.columns if m != lstar}
        recs, shares, miss_share, dropped = [], {}, {}, {}
        for x, gx in gk.groupby("R1"):
            if lstar not in set(gx.label):
                continue
            b = gx.barrier.to_numpy(float)
            m0 = b.min()
            z = np.exp(-(b - m0) / rt)
            missing = sorted(set(gk.label) - set(gx.label))
            if any(off[m] is None for m in missing):
                dropped[x] = f"missing {missing}, no estimate"
                continue
            bl = float(gx.loc[gx.label == lstar, "barrier"].iloc[0])
            zm = sum(math.exp(-(bl + off[m] - m0) / rt) for m in missing)
            f = zm / (z.sum() + zm)
            miss_share[x] = round(f, 4)
            if f > MISS_MAX:
                dropped[x] = f"missing {missing}, estimated share {f:.3f}"
                continue
            w = z / z.sum()
            rec = dict(X=x, barrier=float(m0 - rt * math.log(z.sum())))
            for c in CH3:
                rec[c] = float((w * gx[c].to_numpy(float)).sum())
            reg = pd.Series(w, index=[l.split("_")[0] for l in gx.label]).groupby(level=0).sum()
            rec["major_regio"], rec["major_regio_share"] = str(reg.idxmax()), float(reg.max())
            recs.append(rec)
            shares[x] = {l: round(float(v), 4) for l, v in zip(gx.label, w)}
        regs = sorted({r["major_regio"] for r in recs})
        info.update(label=lstar, label_shares=shares, missing_share=miss_share, x_dropped=dropped,
                    x_without_dominant=sorted(set(gk.R1) - set(gk[gk.label == lstar].R1)),
                    x_without_any=sorted(set(W.X_LABELS) - set(gk.R1)), major_regio=regs,
                    min_major_regio_share=min((r["major_regio_share"] for r in recs), default=None))
        if len(regs) > 1:
            out[(core, y)] = (None, f"regio switch: major regio {regs}", info)
            continue
        if len(recs) < MIN_POINTS:
            out[(core, y)] = (None, f"incomplete: {len(recs)} of 10 X count (L* {lstar})", info)
            continue
        row = pd.DataFrame(recs)[["X", *CH]]
        row["sigma"] = row.X.map(sig)
        out[(core, y)] = (row.sort_values("sigma").reset_index(drop=True), "", info)
    return out


def _shape_json(sh):
    return {c: {q: round(v, 4) for q, v in sh[c].items()} for c in CH}


def cmd_gate(which: str) -> int:
    sig = W.sigma_table()
    grid = W.sigma_star_grid(sig)
    lab = pd.read_csv(W.RES / "E_labels_3ch.csv", keep_default_na=False)
    for c in CH:
        lab[c] = pd.to_numeric(lab[c], errors="coerce")
    rows = dft_rows(lab, sig)
    sel = W.read_json(W.RES / "D_select.json")
    if which == "g1":
        todo = W.read_json(W.RES / "E_tasks_g1.json")["Y0"]
        res = {}
        for y in todo:
            row, why, info = rows.get(("8A", y), (None, "not computed", {}))
            if row is None:
                res[y] = dict(passes=False, reason=why, **info)
                continue
            a = set0(row, grid=grid)
            res[y] = dict(passes=min(a["margins"].values()) >= 0, reason="", s_star=a["s"], margins=a["margins"],
                          shape=_shape_json(a["shape"]) if a["shape"] else None, **info)
        out = dict(gate="G1", Y0=res, passed=[y for y, r in res.items() if r["passes"]])
        W.write_json(W.RES / "E_G1.json", out)
        print(json.dumps({y: (r["passes"], r.get("s_star"), r["reason"][:60]) for y, r in res.items()}))
        return 0
    if which == "g2":
        g1 = W.read_json(W.RES / "E_G1.json")
        res = {}
        for y0 in W.read_json(W.RES / "E_tasks_g2.json")["Y0"]:     # the G1-passing Y0 sent to G2 (dft_tasks.py g2)
            s = g1["Y0"][y0]["s_star"]
            row0, _, _ = rows[("8A", y0)]
            a = set0(row0, s=s, grid=grid)
            rowS, whyS, infoS = rows.get(("8B", y0), (None, "not computed", {}))
            for yi in sel["per_Y0"][y0]["YI"]:
                rowI, whyI, infoI = rows.get(("8A", yi), (None, "not computed", {}))
                key = f"{y0}|{yi}"
                if rowI is None or rowS is None:
                    res[key] = dict(passes=False, reason=f"I: {whyI} S: {whyS}")
                    continue
                m, d = bundle_margin(row0, rowI, rowS, s=s)
                ok = d["setI"] is not None and d["setI"]["shape"] is not None and d["setS"]["shape"] is not None
                res[key] = dict(passes=m >= 0, weakest=m, reason="" if ok else "sigma* not valid for a row", s_star=s,
                                margins=d["margins"], labels=dict(I=infoI.get("label"), S=infoS.get("label")),
                                f_inter=d["setI"]["f"] if ok else None, f_strain=d["setS"]["f"] if ok else None,
                                shape_I=_shape_json(d["setI"]["shape"]) if ok else None,
                                shape_S=_shape_json(d["setS"]["shape"]) if ok else None)
        out = dict(gate="G2", bundles=res, passed=sorted((k for k, r in res.items() if r["passes"]),
                                                          key=lambda k: -res[k]["weakest"]))
        W.write_json(W.RES / "E_G2.json", out)
        print(json.dumps({k: (r["passes"], r.get("weakest"), r["reason"][:60]) for k, r in res.items()}))
        return 0
    raise SystemExit(f"unknown gate {which}")


# ------------------------------------------------------------------ self-test
def synthetic_row(sig, s, coefs, noise=0.0, rng=None):
    """coefs {c: (b, db)} for strain, inter, solv; barrier = their sum. Values at the 10 sigma_p."""
    x = np.array([sig[k] for k in W.X_LABELS])
    rng = rng or np.random.default_rng(0)
    d = {"X": W.X_LABELS, "sigma": x}
    for c in CH3:
        b, db = coefs[c]
        d[c] = b * x + db * np.maximum(0, x - s) + noise * rng.standard_normal(len(x))
    d["barrier"] = d["strain"] + d["inter"] + d["solv"]
    return pd.DataFrame(d).sort_values("sigma").reset_index(drop=True)


def cmd_selftest() -> int:
    sig = W.sigma_table()
    grid = W.sigma_star_grid(sig)
    assert grid == [-0.085, 0.03, 0.145, 0.34, 0.495], grid
    fails = []
    s = 0.145
    # Set 0: strain and inter kink opposite (db +4 / -4), solv straight -> barrier straight
    r0 = synthetic_row(sig, s, {"strain": (1.0, 4.0), "inter": (-2.0, -4.0), "solv": (0.5, 0.0)})
    a = set0(r0, grid=grid)
    if a["s"] != s:
        fails.append(f"row sigma* {a['s']} != {s}")
    if not (min(a["margins"].values()) >= 0 and a["shape"]["barrier"]["K"] < 1e-9):
        fails.append(f"Set 0 should pass: {a['margins']}")
    # analytic K of a pure hinge: max |hinge - line| for db 4 at s 0.145 (independent least-squares check)
    x = r0.sigma.to_numpy()
    y = 4.0 * np.maximum(0, x - s)
    cl = np.polyfit(x, y, 1)
    if abs(a["shape"]["strain"]["K"] - np.abs(y - np.polyval(cl, x)).max()) > 1e-9:
        fails.append("K differs from the direct computation")
    # Set I: inter kink removed (db_inter 0) -> barrier kinks with +4, f_inter = 1
    rI = synthetic_row(sig, s, {"strain": (1.0, 4.0), "inter": (-2.0, 0.0), "solv": (0.5, 0.0)})
    # Set S: strain kink removed -> barrier kinks with -4, f_strain = 1, sign opposite to I
    rS = synthetic_row(sig, s, {"strain": (1.0, 0.0), "inter": (-2.0, -4.0), "solv": (0.5, 0.0)})
    m, d = bundle_margin(r0, rI, rS)
    if not (m >= 0 and abs(d["setI"]["f"] - 1) < 1e-9 and abs(d["setS"]["f"] - 1) < 1e-9):
        fails.append(f"bundle should pass with f = 1: {m} {d['margins']}")
    # Set S with the same sign as I must fail
    rS2 = synthetic_row(sig, s, {"strain": (1.0, 8.0), "inter": (-2.0, -4.0), "solv": (0.5, 0.0)})
    m2, d2 = bundle_margin(r0, rI, rS2)
    if m2 >= 0 or "IS:sign_barrier" not in d2["margins"]:
        fails.append(f"same-sign I/S should fail: {d2['margins']}")
    # Set I where the change sits in solv -> f_inter 0 -> fail
    rI2 = synthetic_row(sig, s, {"strain": (1.0, 4.0), "inter": (-2.0, -4.0), "solv": (0.5, 3.0)})
    m3, d3 = bundle_margin(r0, rI2, rS)
    if m3 >= 0 or d3["setI"]["f"] > 1e-9:
        fails.append(f"solv knob should fail Set I: {d3['setI']['f']}")
    # offset invariance: adding a constant to a row changes nothing
    r0b = r0.copy()
    for c in CH:
        r0b[c] = r0b[c] + 7.3
    if abs(set0(r0b, grid=grid)["shape"]["inter"]["K"] - a["shape"]["inter"]["K"]) > 1e-9:
        fails.append("offset changes K")
    # D-28 DFT rows: Boltzmann sum over labels
    rt = W.rt()
    xs = [sig[k] for k in W.X_LABELS]

    def lab_table(spec, core="8A", y="Ph"):
        """spec {label: (barrier(sigma) function, strain offset, missing X set)} -> label-level table."""
        recs = []
        for lab_, (fb, so, miss) in spec.items():
            for k, xv in zip(W.X_LABELS, xs):
                b = fb(xv)
                recs.append(dict(core=core, R1=k, R2=y, label=lab_, status="fail" if k in miss else "ok",
                                 strain=so + 2.0 * xv, inter=b - so - 2.0 * xv - 1.0, solv=1.0, barrier=b))
        return pd.DataFrame(recs)

    # (a) two stereo labels of one regio cross at sigma 0.2 (+-0.5 kcal/mol): no fail, barrier = -RT ln sum exp
    fa = (lambda v: 10.0 + 1.0 * (v - 0.2), 0.0, set())
    fb = (lambda v: 10.0 - 1.0 * (v - 0.2), 3.0, set())
    rows = dft_rows(lab_table({"r2_s1": fa, "r2_s2": fb, "r1_s1": (lambda v: 16.0, 0.0, set())}), sig)
    row, why, info = rows[("8A", "Ph")]
    if row is None:
        fails.append(f"D-28 crossing stereo labels should not fail: {why}")
    else:
        v = xs[0]
        ba, bb, bc = 10.0 + (v - 0.2), 10.0 - (v - 0.2), 16.0
        ref = -rt * math.log(math.exp(-ba / rt) + math.exp(-bb / rt) + math.exp(-bc / rt))
        wa, wb, wc = (math.exp(-q / rt) for q in (ba, bb, bc))
        sref = (wa * (2.0 * v) + wb * (3.0 + 2.0 * v) + wc * (2.0 * v)) / (wa + wb + wc)
        r_ = row[row.X == W.X_LABELS[0]].iloc[0]
        if abs(r_.barrier - ref) > 1e-9 or abs(r_.strain - sref) > 1e-9 or len(row) != 10:
            fails.append(f"D-28 Boltzmann row: {r_.barrier} vs {ref}, {r_.strain} vs {sref}, n {len(row)}")
    # (b) regio switch: r1 lowest at low sigma, r2 at high sigma (+-3 kcal/mol) -> fail
    rows = dft_rows(lab_table({"r1_s1": (lambda v: 10.0 + 6.0 * (v - 0.2), 0.0, set()),
                               "r2_s1": (lambda v: 10.0 - 6.0 * (v - 0.2), 0.0, set())}), sig)
    if rows[("8A", "Ph")][0] is not None or not rows[("8A", "Ph")][1].startswith("regio switch"):
        fails.append(f"D-28 regio switch should fail: {rows[('8A', 'Ph')][1]}")
    # (c) missing labels: a near-degenerate one missing at 2 X -> those X dropped -> incomplete;
    #     one 5 kcal/mol above missing at 2 X -> share ~2e-4, X kept
    xm = {W.X_LABELS[2], W.X_LABELS[6]}
    rows = dft_rows(lab_table({"r2_s1": (lambda v: 10.0, 0.0, set()), "r2_s2": (lambda v: 10.2, 0.0, xm)}), sig)
    r_, why, info = rows[("8A", "Ph")]
    if r_ is not None or not why.startswith("incomplete") or set(info["x_dropped"]) != xm:
        fails.append(f"D-28 near missing label should drop its X: {why} {info.get('x_dropped')}")
    rows = dft_rows(lab_table({"r2_s1": (lambda v: 10.0, 0.0, set()), "r2_s2": (lambda v: 15.0, 0.0, xm)}), sig)
    r_, why, info = rows[("8A", "Ph")]
    f_exp = math.exp(-5.0 / rt) / (1.0 + math.exp(-5.0 / rt))
    if r_ is None or len(r_) != 10 or abs(info["missing_share"][W.X_LABELS[2]] - round(f_exp, 4)) > 1e-12:
        fails.append(f"D-28 far missing label should keep its X: {why} {info.get('missing_share')}")
    print("selftest", "PASS" if not fails else "FAIL", fails)
    return 0 if not fails else 3


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "model":
        sys.exit(cmd_model())
    if cmd == "gate":
        sys.exit(cmd_gate(sys.argv[2]))
    if cmd == "selftest":
        sys.exit(cmd_selftest())
    raise SystemExit(__doc__)
