#!/usr/bin/env python3
"""IMP3 Phase F (docs/specs/IMP3.md 10-1): three figures -> results/figures/ (PDF + PNG 300 dpi + the plotted values as CSV).
Copied from analysis/espb/figures.py (style, save, long_frame, subset, mae_ci); the figures are IMP3's.

    python figures.py           PYENV=reactot (jobs/py.slurm, submitted from analysis/imp3), after compare.py

fig1_arms             P_main MAE of GNN3, AP, EQ per target with the core-bootstrap 95 % interval and value labels
fig2_learning_curve   4 small multiples: P_main MAE (log) against the training cores (log); repetition points, mean line,
                      the log-log fit, the 100 % point (GNN3R2), the zero-predictor MAE as a dotted line
fig3_parity           P_main barrier ΔΔ, DFT vs predicted; panels GNN3 / AP / EQ on shared axes, y = x, ±1 kcal/mol band
Style: Arial (else DejaVu Sans) 7 pt, 89 / 183 mm widths, GNN3 #eb6834, AP #2a78d6, EQ #009E73, LC #6b6b6b, text black /
grey, one y axis, a legend for >= 2 series. Arms that were stopped are left out.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import im_common as C  # noqa: E402

C.import_gnn3()
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from gnn3 import metrics as M  # noqa: E402

OUT = C.RES / "figures"
GREY, INK = "#6b6b6b", "#1a1a1a"
MM = 1 / 25.4
LABEL = {"GNN3": "GNN3", "AP": "AP (all pairs)", "EQ": "EQ (directional layers)"}


def style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Arial" if "Arial" in names else "DejaVu Sans"
    plt.rcParams.update({"font.family": family, "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": GREY,
                         "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.0,
                         "axes.linewidth": 0.6})
    return family


def save(fig, name, table):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        tmp = OUT / f".{name}.{ext}.tmp"
        fig.savefig(tmp, format=ext, bbox_inches="tight", **kw)
        tmp.replace(OUT / f"{name}.{ext}")
    C.write_atomic(OUT / f"{name}.csv", table.to_csv(index=False))
    plt.close(fig)


def long_frame():
    spec = importlib.util.spec_from_file_location("gnn3_evaluate", C.GNN3_PACKAGE / "scripts" / "evaluate.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    truth, attrs = M.channel_truth(C.PAIRS)
    sets = M.pair_sets(C.S_FOLDS)
    cols = ["pair_id", "fold", "target", "yhat", "yhat_seed_sd"]
    cp = pd.read_parquet(C.RES / "C_predictions.parquet")
    models = {"GNN3": E.read_predictions(C.GNN3_CV, False)}
    for m in C.read_json(C.RES / "C_report.json")["models"]:
        d = cp[cp.model == m][cols]
        models[m] = d.assign(pair_id=d.pair_id.astype(str))
    return M.assemble(models, truth, attrs, sets)


def subset(long, model, target, pos=None):
    f = long[(long.model == model) & (long.target == target)]
    f = f[M.set_mask(f, "P_main")]
    if pos is not None:
        f = f[f.pos == pos]
    return f.sort_values("pair_id", kind="mergesort")


def mae_ci(f):
    e = (f.yhat - f.y).to_numpy(float)
    mae, lo, hi, _ = M.bootstrap_mae_difference(e, np.zeros(len(e)), f.core.to_numpy(), C.BOOT_N, C.BOOT_SEED)
    return mae, lo, hi


def fig1(long, arms, prim):
    rows = []
    models = ["GNN3"] + arms
    fig, ax = plt.subplots(figsize=(183 * MM, 62 * MM))
    x = np.arange(len(C.CHANNELS))
    width = 0.8 / len(models)
    for i, name in enumerate(models):
        off = (i - (len(models) - 1) / 2) * width
        vals, los, his = [], [], []
        for t in C.CHANNELS:
            mae, lo, hi = mae_ci(subset(long, name, t))
            vals.append(mae); los.append(lo); his.append(hi)
            rows.append(dict(model=name, target=t, mae=mae, ci_lo=lo, ci_hi=hi))
        err = np.vstack([np.array(vals) - np.array(los), np.array(his) - np.array(vals)])
        ax.bar(x + off, vals, width=width * 0.92, color=C.COLORS[name], edgecolor="white", linewidth=2 * 72 / 300, label=LABEL[name])
        ax.errorbar(x + off, vals, yerr=err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
        for xi, v, h in zip(x + off, vals, his):
            ax.text(xi, h + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6, color=INK)
    top = max(r["ci_hi"] for r in rows)
    for i, t in enumerate(C.CHANNELS):
        notes = []
        for arm in arms:
            r = prim[(prim.arm == arm) & (prim.target == t)]
            if len(r):
                r = r.iloc[0]
                notes.append(f"{arm}: d {r['d']:+.2f}, Holm p {r['p_holm']:.2g}")
        if notes:
            ax.text(i, top * 1.14, "\n".join(notes), ha="center", va="bottom", fontsize=5.5, color=GREY)
    ax.set_xticks(x)
    ax.set_xticklabels(C.CHANNELS)
    ax.set_ylim(0, top * 1.45)
    ax.set_ylabel("P_main MAE of ΔΔ (kcal/mol)")
    ax.set_title("P_main, all positions (n = 6,978 reference pairs, 44 cores; bars: core-bootstrap 95 % CI)", loc="left", color=INK)
    fig.legend(frameon=False, loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig1_arms", pd.DataFrame(rows))


def fig2(lc_rows, lc_fit, zero_mae):
    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(183 * MM, 58 * MM))
    for ax, t in zip(axes, C.CHANNELS):
        d = lc_rows[lc_rows.target == t]
        reps = d[d.rep != "mean"]
        means = d[(d.rep == "mean") & (d.frac_pct < 100)].sort_values("frac_pct")
        hundred = d[d.frac_pct == 100].iloc[0]
        ax.scatter(reps.n_cores, reps.mae, s=9, color=C.COLORS["LC"], alpha=0.6, linewidths=0, zorder=3, label="repetition")
        ax.plot(list(means.n_cores) + [hundred.n_cores], list(means.mae) + [hundred.mae], color=C.COLORS["LC"], linewidth=0.9,
                marker="o", markersize=3, zorder=4, label="mean of repetitions")
        ax.scatter([hundred.n_cores], [hundred.mae], s=22, color=C.COLORS["GNN3"], zorder=5, label="100 % = GNN3R2")
        f = lc_fit["targets"][t]
        x0 = min(means.n_cores.min(), hundred.n_cores) * 0.9
        xs = np.linspace(x0, hundred.n_cores, 40)                            # the fitted range
        ax.plot(xs, np.exp(f["alpha"] - f["beta"] * np.log(xs)), color=GREY, linewidth=0.8, linestyle=(0, (4, 2)), zorder=2,
                label="log–log fit")
        xe = np.linspace(hundred.n_cores, 2 * hundred.n_cores, 20)           # beyond the data: extrapolation, not measured
        ax.plot(xe, np.exp(f["alpha"] - f["beta"] * np.log(xe)), color="#b0b0b0", linewidth=0.8, linestyle=(0, (1, 2)), zorder=2)
        ax.scatter([2 * hundred.n_cores], [f["extrapolation_2x"]["mae"]], s=22, facecolors="white", edgecolors="#b0b0b0",
                   linewidths=0.8, zorder=5)
        ax.axhline(zero_mae[t], color=GREY, linewidth=0.7, linestyle=(0, (1, 2)), zorder=1, label="predict 0")
        ax.set_xscale("log"); ax.set_yscale("log")
        lo_y = min(reps.mae.min(), hundred.mae, f["extrapolation_2x"]["mae"]) * 0.85
        hi_y = max(reps.mae.max(), zero_mae[t]) * 1.15
        yticks = [v for v in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0) if lo_y <= v <= hi_y]
        ax.set_ylim(lo_y, hi_y)
        ax.set_yticks(yticks); ax.set_yticklabels([f"{v:g}" for v in yticks]); ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ticks = sorted(set(list(means.n_cores) + [hundred.n_cores, 2 * hundred.n_cores]))
        ax.set_xticks(ticks); ax.set_xticklabels([f"{v:.0f}" for v in ticks]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.tick_params(axis="both", which="minor", length=0)
        ax.set_xlim(ticks[0] * 0.85, hundred.n_cores * 2.4)
        ax.set_title(f"{t}   β = {f['beta']:.2f}, R² = {f['r2']:.2f}", loc="left")
        ax.set_xlabel("training cores (mean over folds)")
        for r in d.itertuples():
            rows.append(dict(target=t, frac_pct=r.frac_pct, rep=r.rep, model=r.model, n_cores=r.n_cores, mae=r.mae))
        rows.append(dict(target=t, frac_pct="fit", rep="", model="alpha,beta,r2", n_cores=np.nan, mae=np.nan,
                         alpha=f["alpha"], beta=f["beta"], r2=f["r2"], zero_mae=zero_mae[t]))
    axes[0].set_ylabel("P_main MAE of ΔΔ (kcal/mol, log scale)")
    handles = [Line2D([], [], marker="o", color=C.COLORS["LC"], linestyle="", markersize=3, label="repetition"),
               Line2D([], [], marker="o", color=C.COLORS["LC"], markersize=3, label="mean of repetitions"),
               Line2D([], [], marker="o", color=C.COLORS["GNN3"], linestyle="", markersize=5, label="100 % = GNN3R2"),
               Line2D([], [], color=GREY, linestyle=(0, (4, 2)), label="log–log fit"),
               Line2D([], [], color="#b0b0b0", linestyle=(0, (1, 2)), marker="o", markerfacecolor="white", markersize=4,
                      label="extrapolation (not measured)"),
               Line2D([], [], color=GREY, linestyle=(0, (1, 2)), label="predict 0")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig2_learning_curve", pd.DataFrame(rows))


def fig3(long, arms):
    rows, frames = [], {}
    models = ["GNN3"] + arms
    for name in models:
        f = subset(long, name, "barrier")
        frames[name] = f
        rows += [dict(model=name, pair_id=p, y=a, yhat=b) for p, a, b in zip(f.pair_id, f.y, f.yhat)]
    lo = min(min(f.y.min(), f.yhat.min()) for f in frames.values())
    hi = max(max(f.y.max(), f.yhat.max()) for f in frames.values())
    pad = 0.04 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    fig, axes = plt.subplots(1, len(models), figsize=(183 * MM, 183 / len(models) * MM + 8 * MM), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, models):
        f = frames[name]
        ax.fill_between([lo, hi], [lo - 1, hi - 1], [lo + 1, hi + 1], color="#d9d9d9", linewidth=0, zorder=0)
        ax.plot([lo, hi], [lo, hi], color=GREY, linewidth=0.8, zorder=1)
        ax.scatter(f.y, f.yhat, s=3, color=C.COLORS[name], alpha=0.45, linewidths=0, zorder=2)
        mae, r = float(np.abs(f.yhat - f.y).mean()), M.pearson(f.y, f.yhat)
        ax.text(0.04, 0.96, f"{LABEL[name]}\nMAE {mae:.2f} kcal/mol\nr {r:.3f}\nn {len(f):,}", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.5, color=INK)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel("DFT ΔΔ barrier (kcal/mol)")
    axes[0].set_ylabel("predicted ΔΔ barrier (kcal/mol)")
    fig.tight_layout()
    save(fig, "fig3_parity", pd.DataFrame(rows))


def main() -> int:
    family = style()
    long = long_frame()
    erep = C.read_json(C.RES / "E_report.json")
    arms = erep["arms"]
    prim = pd.read_csv(C.RES / "E_primary.csv")
    sec = pd.read_csv(C.RES / "E_secondary.csv")
    zero = sec[(sec.comparison == "zero predictor") & (sec.model == "GNN3") & (sec.subset == "all")].set_index("target").mae_versus
    made = []
    fig1(long, arms, prim); made.append("fig1_arms")
    if erep["lc_models"]:
        fig2(pd.read_csv(C.RES / "E_lc.csv"), C.read_json(C.RES / "E_lc_fit.json"), zero.to_dict()); made.append("fig2_learning_curve")
    fig3(long, arms); made.append("fig3_parity")
    rep = dict(font=family, arms=arms, lc=bool(erep["lc_models"]), made=made, figures=sorted(p.name for p in OUT.glob("fig*")),
               sha256={p.name: C.sha256(p) for p in sorted(OUT.glob("fig*"))})
    C.write_json(OUT / "F_report.json", rep)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
