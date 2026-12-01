#!/usr/bin/env python3
"""ABL3 Phase F (docs/specs/ABL3.md 10-1): three figures -> results/figures/ (PDF + PNG 300 dpi + the plotted values as CSV).
Copied from analysis/imp3/figures.py (style, save, long_frame, subset, mae_ci); the figures are ABL3's.

    python figures.py           PYENV=reactot (jobs/py.slurm, submitted from analysis/abl3), after compare.py

fig1_ablation     4 small multiples (targets): per arm the relative difference r = (MAE(arm) - MAE(B0)) / MAE(B0) with its 95 %
                  interval as a horizontal bar; 0 % solid, +5 % dotted; B0S and GNN3R2 rows included; colours by group
fig2_structure    S group: x = parameters of the chosen cell (log, mean over folds), y = P_main MAE with CI; G, A0G, A, B0; 4 targets
fig3_consistency  per arm the X-1 antisymmetry violation and the X-2 transitivity violation (mean, log axis)
Style: Arial (else DejaVu Sans) 7 pt, 89 / 183 mm widths, group colours of ab_common.GROUP_COLORS, one y axis, legend for >= 2 series.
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
import ab_common as C  # noqa: E402

C.import_gnn3()
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from gnn3 import metrics as M  # noqa: E402

OUT = C.RES / "figures"
GREY, INK = "#6b6b6b", "#1a1a1a"
MM = 1 / 25.4
FLOOR = 1e-9


def style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Arial" if "Arial" in names else "DejaVu Sans"
    plt.rcParams.update({"font.family": family, "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.0,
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


def long_frame(models):
    spec = importlib.util.spec_from_file_location("gnn3_evaluate", C.GNN3_PACKAGE / "scripts" / "evaluate.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    truth, attrs = M.channel_truth(C.PAIRS)
    sets = M.pair_sets(C.S_FOLDS)
    cols = ["pair_id", "fold", "target", "yhat", "yhat_seed_sd"]
    ref = pd.read_parquet(C.RES / "C_ref.parquet")
    frames = {C.REFERENCE_MODEL: E.read_predictions(C.GNN3_CV, False)}
    for m in models:
        if m == C.REFERENCE_MODEL:
            continue
        d = ref[ref.model == m][cols]
        frames[m] = d.assign(pair_id=d.pair_id.astype(str))
    return M.assemble(frames, truth, attrs, sets)


def subset(long, model, target):
    f = long[(long.model == model) & (long.target == target)]
    f = f[M.set_mask(f, "P_main")]
    return f.sort_values("pair_id", kind="mergesort")


def mae_ci(f):
    e = (f.yhat - f.y).to_numpy(float)
    mae, lo, hi, _ = M.bootstrap_mae_difference(e, np.zeros(len(e)), f.core.to_numpy(), C.BOOT_N, C.BOOT_SEED)
    return mae, lo, hi


def colour(arm):
    return C.GROUP_COLORS["GNN3R2"] if arm == C.REFERENCE_MODEL else C.GROUP_COLORS[C.ARM_CONFIG[arm]["group"]]


def fig1(prim, sec, ablations):
    rows = []
    order = [a for a in C.ARMS if a in ablations] + [C.REFERENCE_MODEL]
    ref_rows = sec[(sec.comparison == "GNN3R2 vs B0") & (sec.eval_set == "P_main") & (sec.subset == "all")]
    fig, axes = plt.subplots(1, 4, figsize=(183 * MM, 10 * MM + 5.5 * MM * len(order)), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, t in zip(axes, C.CHANNELS):
        for yi, arm in zip(y, order):
            r = (ref_rows[ref_rows.target == t] if arm == C.REFERENCE_MODEL else prim[(prim.arm == arm) & (prim.target == t)])
            if not len(r):
                continue
            r = r.iloc[0]
            ax.plot([100 * r.r_lo, 100 * r.r_hi], [yi, yi], color=colour(arm), linewidth=1.6, solid_capstyle="butt", zorder=3)
            ax.scatter([100 * r.r], [yi], s=12, color=colour(arm), zorder=4, linewidths=0)
            verdict = "" if arm == C.REFERENCE_MODEL else str(r.verdict)
            rows.append(dict(target=t, arm=arm, r_pct=100 * r.r, r_lo_pct=100 * r.r_lo, r_hi_pct=100 * r.r_hi, d=r.d, p_holm=r.get("p_holm", np.nan), verdict=verdict))
        ax.axvline(0, color=INK, linewidth=0.7, zorder=2)
        ax.axvline(100 * C.EQUIVALENT_MARGIN, color=GREY, linewidth=0.7, linestyle=(0, (1, 2)), zorder=2)
        ax.set_title(t, loc="left")
        ax.set_xlabel("MAE change vs B0 (%)")
        ax.set_yticks(y)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.5, zorder=0)
    axes[0].set_yticklabels([f"{a}" for a in order])
    lim = max(abs(v) for v in pd.DataFrame(rows)[["r_lo_pct", "r_hi_pct"]].to_numpy().ravel()) * 1.1
    for ax in axes:
        ax.set_xlim(-max(lim, 8), max(lim, 8))
    handles = [Patch(color=c, label=g) for g, c in C.GROUP_COLORS.items() if g != "기준"] + [Patch(color=C.GROUP_COLORS["기준"], label="B0S (seed)")]
    handles += [Line2D([], [], color=GREY, linestyle=(0, (1, 2)), label=f"+{100 * C.EQUIVALENT_MARGIN:.0f} % (equivalence bound)")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("P_main (n = 6,978 H-reference pairs, 44 cores): relative MAE difference to B0, core-bootstrap 95 % CI", x=0.01, ha="left", fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    save(fig, "fig1_ablation", pd.DataFrame(rows))


def fig2(long, cost, arms):
    rows = []
    structure = [a for a in ("G", "A0G", "A", "B0") if a in arms]
    params = cost.set_index("arm").n_parameters_chosen_mean
    fig, axes = plt.subplots(1, 4, figsize=(183 * MM, 58 * MM))
    sizes = sorted({float(params[a]) for a in structure})
    xs = []                                                                       # one tick per distinct size (A and B0 nearly coincide)
    for v in sizes:
        if not xs or v / xs[-1] > 1.5:
            xs.append(v)
    offsets = {"G": (4, 3), "A0G": (4, 3), "A": (4, 4), "B0": (4, -9)}          # A and B0 share almost the same size
    for ax, t in zip(axes, C.CHANNELS):
        for arm in structure:
            mae, lo, hi = mae_ci(subset(long, arm, t))
            x = float(params[arm])
            ax.errorbar([x], [mae], yerr=[[mae - lo], [hi - mae]], fmt="o", color=colour(arm), markersize=4, elinewidth=0.7, capsize=1.5, zorder=3)
            ax.annotate(arm, (x, mae), textcoords="offset points", xytext=offsets.get(arm, (4, 3)), fontsize=6.5, color=INK)
            rows.append(dict(target=t, arm=arm, n_parameters=x, mae=mae, ci_lo=lo, ci_hi=hi))
        ax.set_xscale("log")
        ax.set_xlim(sizes[0] / 2.5, sizes[-1] * 3.5)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v / 1000:.0f}k" for v in xs], rotation=45, ha="right")   # the few real sizes, not log minor ticks
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.tick_params(axis="x", which="minor", length=0)
        ax.set_title(t, loc="left")
        ax.set_xlabel("parameters (log)")
    axes[0].set_ylabel("P_main MAE of ΔΔ (kcal/mol)")
    fig.suptitle("S group: structure against size — parameters of the chosen cell (mean over folds); G = 182 global features only, "
                 "A0G = no message passing, A = no global features", x=0.01, ha="left", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig2_structure", pd.DataFrame(rows))


def fig3(cons, arms):
    rows = []
    order = [a for a in C.ARMS if a in arms]
    table = cons[cons.target == "all"].set_index("arm")
    fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 60 * MM))
    x = np.arange(len(order))
    for ax, (key, label) in zip(axes, (("anti_mean", "X-1 antisymmetry violation (kcal/mol)"), ("trans_mean", "X-2 transitivity violation (kcal/mol)"))):
        values = np.array([float(table.loc[a, key]) if a in table.index else np.nan for a in order])
        shown = np.maximum(np.nan_to_num(values, nan=FLOOR), FLOOR)
        ax.bar(x, shown, color=[colour(a) for a in order], width=0.7, zorder=3)
        for xi, v, s in zip(x, values, shown):
            ax.text(xi, s * 1.3, "≤1e-9" if v <= FLOOR else f"{v:.2g}", ha="center", va="bottom", fontsize=5.5, color=INK, rotation=90)
        ax.set_yscale("log")
        ax.set_ylim(FLOOR * 0.5, max(shown.max() * 30, 1e-6))
        ax.axhline(C.X_ZERO_TOL, color=GREY, linewidth=0.7, linestyle=(0, (1, 2)), zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=60, ha="right")
        ax.set_ylabel(label)
        ax.set_title(("mean |f(a,b) + f(b,a)| over the test pool" if key == "anti_mean" else "mean |f(x,z) − f(x,y) − f(y,z)| over test triplets")
                     + "; floor 1e-9; dotted = 1e-4", loc="left", fontsize=6.5)
        for a in order:
            rows.append(dict(measure=key, arm=a, value=float(table.loc[a, key]) if a in table.index else np.nan))
    fig.tight_layout()
    save(fig, "fig3_consistency", pd.DataFrame(rows))


def main() -> int:
    family = style()
    erep = C.read_json(C.RES / "E_report.json")
    arms = erep["arms"]
    prim = pd.read_csv(C.RES / "E_primary.csv")
    sec = pd.read_csv(C.RES / "E_secondary.csv")
    cost = pd.read_csv(C.RES / "E_cost.csv")
    cons = pd.read_csv(C.RES / "E_consistency.csv")
    long = long_frame(erep["models"])
    made = []
    fig1(prim, sec, erep["ablations"]); made.append("fig1_ablation")
    fig2(long, cost, arms); made.append("fig2_structure")
    if len(cons):
        fig3(cons, arms); made.append("fig3_consistency")
    rep = dict(font=family, arms=arms, made=made, figures=sorted(p.name for p in OUT.glob("fig*")), sha256={p.name: C.sha256(p) for p in sorted(OUT.glob("fig*"))})
    C.write_json(OUT / "F_report.json", rep)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
