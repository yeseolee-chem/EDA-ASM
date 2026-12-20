#!/usr/bin/env python3
"""experiment.py - WETLAB_SELECT Phase H: the measured rate constants against the four set conditions (fixed sigma*).

    python experiment.py fit [--data results/H_kinetics.csv]   # reactot: -> results/H_experiment.json, H_sets.png
    python experiment.py selftest                              # synthetic rows with known shapes (no input files)

Input (one row per measured run; replicate runs = several rows):
    set     0 | I | S | V        (V = the Set 0 nitrones + alkene in solvent 2)
    X       nitrone label of wl_common.X_LABELS
    T_K     temperature of the run (K)
    k       second-order rate constant (M-1 s-1; pseudo-first-order k_obs divided by the alkene concentration)
    k_se    standard error of k (optional; weights 1/var(log10 k), var = (k_se / (k ln 10))^2; none = equal weights)
sigma* = the G1 value (results/E_G1.json, the bundle's Y0); it is NOT re-fitted for the decision.
Model per set (weighted least squares, scale from the residuals, t with n - 3 degrees of freedom, 95 %):
    log10 k = alpha + beta sigma + dbeta max(0, sigma - sigma*)
Decision (pre-registered in the plan doc, thresholds of wl_common):
    Set 0   CI(dbeta) contains 0 and max_points |hinge - line| <= TAU_S / (RT ln 10)   (straight row)
    Set I   CI(dbeta) excludes 0 and sign(dbeta_I) = -sign(db_barrier of Set I at the precise level, F_G3b.json)
    Set S   CI(dbeta) excludes 0 and sign(dbeta_S) = -sign(dbeta_I)
    Set V   CI(dbeta_V) contains 0, and the line slopes of Set 0 and Set V differ (joint line fit with one residual
            variance: CI(beta_V - beta_0) excludes 0)
Sensitivity (reported, not a decision): sigma* estimated freely per set by Muggeo's iterative segmented regression
(Muggeo 2003, Stat Med 22:3055), start = sigma*, break kept inside the 3rd .. (n-2)th distinct sigma.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402


def tq(df, p=0.975):
    from scipy.stats import t
    return float(t.ppf(p, df))


def wls(A, y, w):
    """-> coef, cov (scale from residuals), resid, df"""
    sw = np.sqrt(w)
    Q, R = np.linalg.qr(A * sw[:, None])
    coef = np.linalg.solve(R, Q.T @ (y * sw))
    r = y - A @ coef
    df = len(y) - A.shape[1]
    s2 = float((w * r ** 2).sum() / df) if df > 0 else float("nan")
    Rinv = np.linalg.inv(R)
    return coef, s2 * Rinv @ Rinv.T, r, df


def design(sig, s, hinge=True):
    return np.c_[np.ones(len(sig)), sig, np.maximum(0.0, sig - s)] if hinge else np.c_[np.ones(len(sig)), sig]


def weights(d):
    if "k_se" in d and d.k_se.notna().all() and (d.k_se > 0).all():
        return 1.0 / (d.k_se / (d.k * math.log(10))) ** 2
    return np.ones(len(d))


def fit_set(d, s):
    sig, y, w = d.sigma.to_numpy(float), np.log10(d.k.to_numpy(float)), np.asarray(weights(d), float)
    c, V, r, df = wls(design(sig, s), y, w)
    cl, Vl, _, dfl = wls(design(sig, s, False), y, w)
    xs = np.unique(sig)
    dev = np.abs(design(xs, s) @ c - design(xs, s, False) @ cl)
    h = tq(df) * math.sqrt(V[2, 2])
    return dict(n=len(y), n_sigma=len(xs), df=df, alpha=c[0], beta=c[1], dbeta=c[2], dbeta_ci=[c[2] - h, c[2] + h],
                line_beta=cl[1], line_beta_se=math.sqrt(Vl[1, 1]), max_dev_log=float(dev.max()),
                weighted=bool(not np.allclose(w, 1.0)), coef=c.tolist(), line_coef=cl.tolist())


def muggeo(d, s0, it=50):
    sig, y, w = d.sigma.to_numpy(float), np.log10(d.k.to_numpy(float)), np.asarray(weights(d), float)
    xs = np.unique(sig)
    lo, hi = xs[2], xs[-3]
    psi = s0
    for _ in range(it):
        A = np.c_[np.ones(len(sig)), sig, np.maximum(0.0, sig - psi), -(sig > psi).astype(float)]
        c, V, _, df = wls(A, y, w)
        if abs(c[2]) < 1e-12:
            return dict(converged=False, why="dbeta 0")
        step = c[3] / c[2]
        psi_new = min(max(psi + step, lo), hi)
        if abs(psi_new - psi) < 1e-7:
            return dict(converged=True, psi=psi_new, psi_se=float(math.sqrt(V[3, 3]) / abs(c[2])), dbeta=c[2])
        psi = psi_new
    return dict(converged=False, psi=psi, why="no convergence in 50 steps")


def evaluate(D, s, db_I_precise):
    sig = W.sigma_table()
    D = D.copy()
    D["sigma"] = D.X.map(sig)
    out, fits = {}, {}
    for st in ("0", "I", "S", "V"):
        d = D[D["set"].astype(str) == st]
        if d.X.nunique() < 9:
            out[st] = dict(passes=False, why=f"{d.X.nunique()} nitrones measured (< 9)")
            continue
        f = fit_set(d, s)
        f["muggeo"] = muggeo(d, s)
        T = float(d.T_K.mean())
        f["T_K"] = T
        fits[st] = f
    if "0" in fits:
        f = fits["0"]
        lim = W.TAU_S / (W.rt(f["T_K"]) * math.log(10))
        f["max_dev_limit_log"] = lim
        ok = f["dbeta_ci"][0] <= 0 <= f["dbeta_ci"][1] and f["max_dev_log"] <= lim
        out["0"] = dict(passes=bool(ok), **f)
    if "I" in fits:
        f = fits["I"]
        excl = not (f["dbeta_ci"][0] <= 0 <= f["dbeta_ci"][1])
        ok = excl and np.sign(f["dbeta"]) == -np.sign(db_I_precise)
        out["I"] = dict(passes=bool(ok), expected_sign=int(-np.sign(db_I_precise)), **f)
    if "S" in fits:
        f = fits["S"]
        excl = not (f["dbeta_ci"][0] <= 0 <= f["dbeta_ci"][1])
        sI = np.sign(fits["I"]["dbeta"]) if "I" in fits else 0
        ok = excl and sI != 0 and np.sign(f["dbeta"]) == -sI
        out["S"] = dict(passes=bool(ok), **f)
    if "V" in fits and "0" in fits:
        f = fits["V"]
        d0, dv = D[D["set"].astype(str) == "0"], D[D["set"].astype(str) == "V"]
        sig_ = np.r_[d0.sigma, dv.sigma].astype(float)
        y = np.log10(np.r_[d0.k, dv.k].astype(float))
        w = np.r_[weights(d0), weights(dv)].astype(float)
        g = np.r_[np.zeros(len(d0)), np.ones(len(dv))]
        A = np.c_[1 - g, g, sig_ * (1 - g), sig_ * g]
        c, V, _, df = wls(A, y, w)
        diff = c[3] - c[2]
        se = math.sqrt(V[3, 3] + V[2, 2] - 2 * V[2, 3])
        h = tq(df) * se
        f["slope_diff"], f["slope_diff_ci"], f["joint_df"] = float(diff), [diff - h, diff + h], df
        ok = (f["dbeta_ci"][0] <= 0 <= f["dbeta_ci"][1]) and not (diff - h <= 0 <= diff + h)
        out["V"] = dict(passes=bool(ok), **f)
    return out


def figure(D, s, res, path):
    """one panel per set: measured log10 k, hinge fit (sigma* fixed) and straight line; title = decision and dbeta."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sig = W.sigma_table()
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax, st in zip(axs, ("0", "I", "S", "V")):
        d = D[D["set"].astype(str) == st]
        r = res.get(st, {})
        ttl = f"Set {st}"
        if "dbeta" in r:
            ttl += f": {'pass' if r.get('passes') else 'fail'}, \u0394\u03b2 {r['dbeta']:+.2f}"
        ax.set_title(ttl, loc="left", fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7, direction="out")
        ax.axvline(s, color="0.8", lw=0.8)
        if not len(d):
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", fontsize=7)
            continue
        x = d.X.map(sig).to_numpy(float)
        ax.plot(x, np.log10(d.k), "o", ms=3, color="0.2", label="measured")
        if "coef" in r:
            xx = np.linspace(min(x), max(x), 200)
            ax.plot(xx, design(xx, s) @ np.array(r["coef"]), "-", lw=1.2, color="#1f5fa8", label="hinge (\u03c3* fixed)")
            ax.plot(xx, design(xx, s, False) @ np.array(r["line_coef"]), "--", lw=1, color="0.45", label="straight line")
        ax.margins(0.06)
    axs[0].set_ylabel("log$_{10}$ k (M$^{-1}$ s$^{-1}$)", fontsize=8)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.text(0.5, 0.095, "Hammett \u03c3$_p$ of the nitrone substituent X (grey line: \u03c3*)", ha="center", fontsize=8)
    hl = next((a.get_legend_handles_labels() for a in axs if a.get_legend_handles_labels()[0]), ([], []))
    if hl[0]:
        fig.legend(*hl, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=7)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def cmd_fit(data):
    D = pd.read_csv(data)
    need = {"set", "X", "T_K", "k"}
    if not need <= set(D.columns):
        raise SystemExit(f"STOP: {data} needs columns {sorted(need)}")
    bad = sorted(set(D.X) - set(W.X_LABELS))
    if bad or (D.k <= 0).any():
        raise SystemExit(f"STOP: unknown X {bad} or k <= 0")
    plan = W.read_json(W.WP / "plans" / "sets.json")
    s = plan["s_star"]
    dbI = W.read_json(W.RES / "F_G3b.json")["db"]["I"]["barrier"]
    res = evaluate(D, s, dbI)
    out = dict(sigma_star=s, db_barrier_I_precise=dbI, sets=res, all_pass=all(res.get(k, {}).get("passes") for k in "0ISV"),
               data=str(data), data_sha256=W.sha256(data))
    W.write_json(W.RES / "H_experiment.json", out)
    W.guard(W.RES / "H_sets.png")
    figure(D, s, res, W.RES / "H_sets.png")
    print(json.dumps({k: (v.get("passes"), v.get("dbeta"), v.get("dbeta_ci"), v.get("why")) for k, v in res.items()},
                     default=float))
    return 0


def cmd_selftest():
    """rows from barriers: log10 k = log10(kB T / h) - dG / (RT ln 10), dG hinge / straight; noise 0.03 log units."""
    rng = np.random.default_rng(20261219)
    sig = W.sigma_table()
    s = 0.145
    T = W.T_K
    pre = math.log10(W.KB * T / W.H)
    rows = []

    def add(st, b, db, b0=18.0, sd=0.03):
        for x in W.X_LABELS:
            for _ in range(2):
                dg = b0 + b * sig[x] + db * max(0.0, sig[x] - s)
                lk = pre - dg / (W.rt(T) * math.log(10)) + rng.normal(0, sd)
                rows.append({"set": st, "X": x, "T_K": T, "k": 10 ** lk, "k_se": 10 ** lk * math.log(10) * sd})
    add("0", -1.0, 0.0)
    add("I", -1.0, 3.0)            # barrier kink +3 -> dbeta (log k) negative
    add("S", -1.0, -3.0)           # opposite
    add("V", 1.0, 0.0)             # straight, slope changed by 2 kcal/mol per sigma
    D = pd.DataFrame(rows)
    res = evaluate(D, s, db_I_precise=+3.0)
    ok = all(res[k]["passes"] for k in "0ISV")
    # negative controls: Set I with no kink fails; Set 0 with a kink fails
    rows.clear()
    add("I", -1.0, 0.0)
    D2 = pd.concat([D[D["set"] != "I"], pd.DataFrame(rows)])
    r2 = evaluate(D2, s, db_I_precise=+3.0)
    rows.clear()
    add("0", -1.0, 3.0)
    D3 = pd.concat([D[D["set"] != "0"], pd.DataFrame(rows)])
    r3 = evaluate(D3, s, db_I_precise=+3.0)
    neg = (not r2["I"]["passes"]) and (not r3["0"]["passes"])
    mg = res["I"]["muggeo"]
    print(json.dumps({k: (v["passes"], round(v["dbeta"], 3), [round(c, 3) for c in v["dbeta_ci"]]) for k, v in res.items()}))
    print(f"Set V slope difference {res['V']['slope_diff']:.3f} CI {[round(float(c), 3) for c in res['V']['slope_diff_ci']]}; "
          f"Muggeo Set I psi {mg.get('psi')} (true {s}); negative controls fail as they should: {neg}")
    good = ok and neg and mg.get("converged") and abs(mg["psi"] - s) < 0.1
    print("selftest", "PASS" if good else "FAIL")
    return 0 if good else 3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--data", default=str(W.RES / "H_kinetics.csv"))
    a = ap.parse_args()
    sys.exit(cmd_fit(a.data) if a.cmd == "fit" else cmd_selftest() if a.cmd == "selftest" else 2)
