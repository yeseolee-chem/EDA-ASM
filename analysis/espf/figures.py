#!/usr/bin/env python3
"""ESPF Phase F (docs/specs/ESPF.md 9): five figures + two slide copies -> results/figures/ (PDF + PNG 300 dpi + the plotted values
as CSV). Copied from analysis/abl3/figures.py (style, save) and analysis/espb/figures.py (bars, parity); the figures are ESPF's.

    python figures.py           PYENV=reactot (jobs/py.slurm, submitted from analysis/espf), after compare.py

fig1_main          P_H and T_fam panels: per target the MAE of B0 and ESPF with core-bootstrap 95 % CI, value labels, r (%) and Holm p,
                   the zero-predictor MAE as a short grey line, the chosen candidate under the ESPF bar
fig2_pairs_2x2     2 rows (P_H, T_fam) x 4 targets: x = training pairs (reference, all within-family); GNN line REF -> B0, Espley line
                   ESPB-REF -> ESPF, 95 % CI; Delta_GNN / Delta_ESP under the title
fig3_parity        barrier: rows B0 / ESPF, columns P_H scatter / T_fam hexbin; y = x, +-1 kcal/mol band, MAE and r
fig4_candidates    4 targets: the 10 ESPF candidates' T_fam MAE (E-A circles, E-B squares), B0 line, zero predictor dotted, V_fam rank
fig5_sensitivity   S-1 / S-2: MAE by training sample (m = N, 2N, whole pool) per model, 4 targets x (P_H, T_fam)
slide_fig1/2.png   fig1 / fig2 values, 7.0 x 2.8 in, 9 pt DejaVu Sans, transparent background
Style: Arial (else DejaVu Sans) 7 pt, 89 / 183 mm; GNN (B0, REF) #eb6834, Espley-type (ESPF, ESPB-REF) #2a78d6; all-pairs training =
filled, reference-pairs training = open markers / bars; text black / grey; one y axis; legend for >= 2 series; English only.
Reads only results/ CSVs and the two C_fam tables (fig3). GNN3R2 appears nowhere.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ef_common as C  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, patheffects  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = C.RES / "figures"
GNN, ESP, GREY, INK = C.MODEL_GNN, C.MODEL_ESP, "#6b6b6b", "#1a1a1a"
MM = 1 / 25.4
P_H, T_FAM = "P_H", "T_fam"
SET_LABEL = {P_H: "P_H (vs H)", T_FAM: "T_fam (all within-family pairs)"}
EDGE = 2 * 72 / 300                                                           # 2 px at 300 dpi, in points


def style(size=7, family=None):
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = family or ("Arial" if "Arial" in names else "DejaVu Sans")
    plt.rcParams.update({"font.family": family, "font.size": size, "axes.titlesize": size, "axes.labelsize": size, "xtick.labelsize": size,
                         "ytick.labelsize": size, "legend.fontsize": size, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY,
                         "ytick.color": GREY, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "lines.linewidth": 1.0, "axes.linewidth": 0.6})
    return family


def save(fig, name, table, transparent=False, png_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((("png", {"dpi": 300}),) if png_only else (("pdf", {}), ("png", {"dpi": 300}))):
        tmp = OUT / f".{name}.{ext}.tmp"
        fig.savefig(tmp, format=ext, bbox_inches="tight", transparent=transparent, **kw)
        tmp.replace(OUT / f"{name}.{ext}")
    C.write_atomic(OUT / f"{name}.csv", table.to_csv(index=False))
    plt.close(fig)


def two_by_two(sec, st, model, t):
    r = sec[(sec.comparison == "2x2 MAE") & (sec.eval_set == st) & (sec.model == model) & (sec.target == t)].iloc[0]
    return float(r.mae_model), float(r.ci_lo), float(r.ci_hi), float(r.mae_zero), int(r.n)


def effect(sec, st, name, t):
    r = sec[(sec.comparison == "all-pairs effect") & (sec.eval_set == st) & (sec.model == name) & (sec.target == t)].iloc[0]
    return float(r.d), float(r.ci_lo), float(r.ci_hi)


# ================================================================ fig1
def fig1(prim, sec, name="fig1_main", figsize=(183 * MM, 64 * MM), size=7, transparent=False, png_only=False, compact=False):
    rows = []
    ann = size - 2.5 if compact else size - 1.5                          # slide copy: smaller notes so neighbours do not touch (DEC-24)
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    x = np.arange(len(C.CHANNELS))
    for ax, st in zip(axes, (P_H, T_FAM)):
        top = 0.0
        for model, col, off in ((C.BASE, GNN, -0.19), (C.ESPF, ESP, 0.19)):
            vals, los, his = [], [], []
            for t in C.CHANNELS:
                mae, lo, hi, zero, n = two_by_two(sec, st, model, t)
                vals.append(mae); los.append(lo); his.append(hi)
                rows.append(dict(panel=st, model=model, target=t, n=n, mae=mae, ci_lo=lo, ci_hi=hi, mae_zero=zero))
            ax.bar(x + off, vals, width=0.36, color=col, edgecolor="white", linewidth=EDGE, zorder=3)
            ax.errorbar(x + off, vals, yerr=[np.array(vals) - np.array(los), np.array(his) - np.array(vals)], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
            for xi, v, h in zip(x + off, vals, his):
                ax.text(xi, h + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=size - 1, color=INK, zorder=5)
            top = max(top, max(his))
        zeros = [two_by_two(sec, st, C.BASE, t)[3] for t in C.CHANNELS]
        for xi, z in zip(x, zeros):
            ax.plot([xi - 0.42, xi + 0.42], [z, z], color=GREY, linewidth=1.0, zorder=2)
        top = max(top, max(zeros))
        for i, t in enumerate(C.CHANNELS):
            r = prim[(prim.eval_set == st) & (prim.target == t)].iloc[0]
            ax.text(i, top * 1.06, f"r {100 * r.r:+.1f} %\nHolm p {r.p_holm:.2g}", ha="center", va="bottom", fontsize=ann, color=GREY)
            ax.text(i + 0.19, -0.035 * top, str(r.candidate).replace("ESPF-", ""), ha="center", va="top", fontsize=ann, color=GREY)
            rows.append(dict(panel=st, model="annotation", target=t, n=int(r.n), r_pct=100 * r.r, r_lo_pct=100 * r.r_lo, r_hi_pct=100 * r.r_hi,
                             p_holm=r.p_holm, candidate=r.candidate, reading=r.reading))
        n = int(prim[prim.eval_set == st].n.iloc[0])
        ax.set_xticks(x)
        ax.set_xticklabels(C.CHANNELS)
        ax.tick_params(axis="x", pad=10)
        ax.set_ylim(0, top * 1.32)
        ax.set_ylabel("MAE of ΔΔ (kcal/mol)")
        ax.set_title(f"{SET_LABEL[st]}: n = {n:,}", loc="left", color=INK)
    handles = [Patch(color=GNN, label="B0 (GNN, all within-family pairs)"), Patch(color=ESP, label="ESPF (Espley-type, all within-family pairs)"),
               Line2D([], [], color=GREY, linewidth=1.0, label="predict 0")]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, name, pd.DataFrame(rows), transparent=transparent, png_only=png_only)


# ================================================================ fig2
def fig2(sec, name="fig2_pairs_2x2", figsize=(183 * MM, 100 * MM), size=7, transparent=False, png_only=False, compact=False):
    """compact (slide copy, 7.0 x 2.8 in): short tick labels, Delta notes without CI, short y labels (DEC-24)."""
    rows = []
    ann = size - 2.5 if compact else size - 1.5
    fig, axes = plt.subplots(2, 4, figsize=figsize, sharex=True)
    for i, st in enumerate((P_H, T_FAM)):
        for j, t in enumerate(C.CHANNELS):
            ax = axes[i, j]
            top, bottom = 0.0, np.inf
            for label, (ref_model, all_model), col, dx in (("GNN", (C.REF, C.BASE), GNN, -0.05), ("Espley-type", (C.ESPB_REF, C.ESPF), ESP, 0.05)):
                pts = [two_by_two(sec, st, m, t) for m in (ref_model, all_model)]
                ys = [p[0] for p in pts]
                xs = np.array([0, 1]) + dx
                ax.plot(xs, ys, color=col, linewidth=1.0, zorder=2)
                for xi, (mae, lo, hi, zero, n), filled, m in zip(xs, pts, (False, True), (ref_model, all_model)):
                    ax.errorbar([xi], [mae], yerr=[[mae - lo], [hi - mae]], fmt="none", ecolor=col, elinewidth=0.6, capsize=1.5, zorder=3)
                    ax.scatter([xi], [mae], s=18, facecolor=col if filled else "white", edgecolor=col, linewidths=0.9, zorder=4)
                    rows.append(dict(panel=st, target=t, line=label, model=m, training_pairs="all" if filled else "reference", mae=mae, ci_lo=lo, ci_hi=hi, n=n))
                    top, bottom = max(top, hi), min(bottom, lo)
            g, e = effect(sec, st, "GNN", t), effect(sec, st, "Espley", t)
            rows.append(dict(panel=st, target=t, line="effect", model="Delta_GNN", d=g[0], ci_lo=g[1], ci_hi=g[2]))
            rows.append(dict(panel=st, target=t, line="effect", model="Delta_ESP", d=e[0], ci_lo=e[1], ci_hi=e[2]))
            ax.set_title(t, loc="left", color=INK)
            note = (f"ΔGNN {g[0]:+.2f}\nΔESP {e[0]:+.2f}" if compact
                    else f"ΔGNN {g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}]\nΔESP {e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}]")
            ax.text(0.02, 0.98, note, transform=ax.transAxes, ha="left", va="top", fontsize=ann, color=GREY)
            span = top - bottom
            ax.set_ylim(bottom - 0.12 * span, top + 0.55 * span)
            ax.set_xlim(-0.4, 1.4)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Ref.\npairs", "All\npairs"] if compact else ["Reference\npairs", "All within-\nfamily pairs"])
            if compact:
                ax.tick_params(axis="y", labelsize=size - 2, pad=1)
            if j == 0:
                if compact:
                    ax.set_ylabel(f"{st} MAE\n(kcal/mol)", fontsize=size - 1)     # two short lines: the rows are only ~1 in high
                else:
                    ax.set_ylabel(f"{SET_LABEL[st].split(' (')[0]} MAE of ΔΔ (kcal/mol)")
    labels = (["GNN: REF → B0", "Espley: ESPB-REF → ESPF", "open = reference pairs", "filled = all within-family pairs"] if compact
              else ["GNN: REF → B0", "Espley-type: ESPB-REF → ESPF", "open = trained on reference pairs", "filled = trained on all within-family pairs"])
    handles = [Line2D([], [], color=GNN, marker="o", markerfacecolor=GNN, label=labels[0]), Line2D([], [], color=ESP, marker="o", markerfacecolor=ESP, label=labels[1]),
               Line2D([], [], color=GREY, marker="o", markerfacecolor="white", linestyle="", label=labels[2]),
               Line2D([], [], color=GREY, marker="o", markerfacecolor=GREY, linestyle="", label=labels[3])]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=size - 1 if compact else size)
    fig.tight_layout(rect=(0, 0.11 if compact else 0.07, 1, 1), w_pad=0.6 if compact else 1.08)
    save(fig, name, pd.DataFrame(rows), transparent=transparent, png_only=png_only)


# ================================================================ fig3
def barrier_rows(model):
    cols = ["a_rxn", "b_rxn", "fold", "y", "yhat", "ref_sign", "in_P_main"]
    if model == C.BASE:
        return pd.read_parquet(C.AB_C_FAM, columns=cols, filters=[("model", "==", C.BASE), ("target", "==", "barrier")])
    idx = C.read_json(C.RES / "C_fam_index.json")
    return pd.read_parquet(idx["path"], columns=cols, filters=[("model", "==", model), ("target", "==", "barrier")])


def fig3(size=7):
    rows = []
    data = {}
    for m in (C.BASE, C.ESPF):
        f = barrier_rows(m)
        ph = f[f.in_P_main.astype(bool)]
        data[(m, P_H)] = (ph.y.to_numpy(float) * ph.ref_sign.to_numpy(float), ph.yhat.to_numpy(float) * ph.ref_sign.to_numpy(float))
        data[(m, T_FAM)] = (f.y.to_numpy(float), f.yhat.to_numpy(float))
    lims = {}
    for st in (P_H, T_FAM):
        lo = min(min(v[0].min(), v[1].min()) for (m, s), v in data.items() if s == st)
        hi = max(max(v[0].max(), v[1].max()) for (m, s), v in data.items() if s == st)
        pad = 0.04 * (hi - lo)
        lims[st] = (lo - pad, hi + pad)
    fig, axes = plt.subplots(2, 2, figsize=(183 * MM, 170 * MM))
    for i, (m, col) in enumerate(((C.BASE, GNN), (C.ESPF, ESP))):
        for j, st in enumerate((P_H, T_FAM)):
            ax = axes[i, j]
            y, yhat = data[(m, st)]
            lo, hi = lims[st]
            ax.fill_between([lo, hi], [lo - 1, hi - 1], [lo + 1, hi + 1], color="#e4e4e4", linewidth=0, zorder=0)
            ax.plot([lo, hi], [lo, hi], color=GREY, linewidth=0.8, zorder=1)
            if st == P_H:
                ax.scatter(y, yhat, s=3, color=col, alpha=0.45, linewidths=0, zorder=2)
            else:
                cmap = LinearSegmentedColormap.from_list(f"c_{m}", ["#ffffff", col])
                hb = ax.hexbin(y, yhat, gridsize=70, bins="log", cmap=cmap, mincnt=1, linewidths=0, extent=(lo, hi, lo, hi), zorder=2)
                cb = fig.colorbar(hb, ax=ax, fraction=0.04, pad=0.02)
                cb.set_label("pairs per cell (log)", fontsize=size - 1)
                cb.ax.tick_params(labelsize=size - 1)
            mae = float(np.abs(yhat - y).mean())
            r = float(np.corrcoef(y, yhat)[0, 1])
            ax.text(0.03, 0.97, f"{m} — {SET_LABEL[st].split(' (')[0]}\nMAE {mae:.2f} kcal/mol\nr {r:.3f}\nn {len(y):,}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=size, color=INK, zorder=5)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
            if i == 1:
                ax.set_xlabel("DFT ΔΔ barrier (kcal/mol)")
            if j == 0:
                ax.set_ylabel(f"{m}: predicted ΔΔ barrier (kcal/mol)")
            rows.append(dict(model=m, eval_set=st, n=len(y), mae=mae, pearson_r=r, x_lo=lo, x_hi=hi, band_kcal=1.0))
    fig.tight_layout()
    save(fig, "fig3_parity", pd.DataFrame(rows))


# ================================================================ fig4
def fig4(cand, sec, size=7):
    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(183 * MM, 62 * MM))
    for ax, t in zip(axes, C.CHANNELS):
        b0, _, _, zero, _ = two_by_two(sec, T_FAM, C.BASE, t)
        top = zero
        for arm, mk, dx in (("EA", "o", -0.17), ("EB", "s", 0.17)):
            for j, m in enumerate(C.MODELS):
                r = cand[(cand.family == "ESPF") & (cand.target == t) & (cand.arm == arm) & (cand.model == m)].iloc[0]
                xi = j + dx
                ax.errorbar([xi], [r.mae_T_fam], yerr=[[r.mae_T_fam - r.ci_lo_T_fam], [r.ci_hi_T_fam - r.mae_T_fam]], fmt="none", ecolor=ESP, elinewidth=0.5, capsize=1.2, zorder=2)
                ax.scatter([xi], [r.mae_T_fam], marker=mk, s=18, color=ESP, edgecolors="white", linewidths=0.5, zorder=3)
                ax.text(xi + (-0.06 if arm == "EA" else 0.06), r.mae_T_fam, f"{int(r.rank_vfam)}", fontsize=size - 1.5, color=GREY, va="center",
                        ha="right" if arm == "EA" else "left", zorder=4, path_effects=[patheffects.withStroke(linewidth=1.5, foreground="white")])
                top = max(top, r.ci_hi_T_fam)
                rows.append(dict(target=t, candidate=r.candidate, arm=arm, model=m, mae_T_fam=r.mae_T_fam, ci_lo=r.ci_lo_T_fam, ci_hi=r.ci_hi_T_fam,
                                 score_vfam=r.score_vfam, rank_vfam=int(r.rank_vfam), chosen=bool(r.chosen), mae_b0=b0, mae_zero=zero))
        ax.axhline(b0, color=GNN, linewidth=1.0, zorder=1)
        ax.axhline(zero, color=GREY, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        ax.set_xticks(range(len(C.MODELS)))
        ax.set_xticklabels(C.MODELS, rotation=45, ha="right")
        ax.set_xlim(-0.8, len(C.MODELS) - 0.4)
        ax.set_title(t, loc="left")
        ax.set_ylim(0, top * 1.12)
    axes[0].set_ylabel("T_fam MAE of ΔΔ (kcal/mol)")
    handles = [Line2D([], [], marker="o", color=ESP, linestyle="", label="ESPF E-A (predict a, b; subtract)"), Line2D([], [], marker="s", color=ESP, linestyle="", label="ESPF E-B (pair model)"),
               Line2D([], [], color=GNN, label="B0"), Line2D([], [], color=GREY, linestyle=(0, (3, 2)), label="predict 0")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Numbers = V_fam rank (selection score; 1 = chosen)", x=0.01, ha="left", fontsize=size - 0.5, color=GREY)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    save(fig, "fig4_candidates", pd.DataFrame(rows))


# ================================================================ fig5
def fig5(sens, size=7):
    rows = []
    xpos = {"m = N": 0, "m = 2N": 1, "whole pool": 2}
    marks = {"Ridge": ("o", "-", -0.06), "KRR": ("s", "--", 0.0), "SVR": ("^", ":", 0.06)}
    fig, axes = plt.subplots(2, 4, figsize=(183 * MM, 95 * MM), sharex=True)
    for i, st in enumerate((P_H, T_FAM)):
        for j, t in enumerate(C.CHANNELS):
            ax = axes[i, j]
            for model, (mk, ls, dx) in marks.items():
                g = sens[(sens.model == model) & (sens.eval_set == st) & (sens.target == t)].copy()
                g["x"] = g.m_rule.map(xpos) + dx
                g = g.sort_values("x")
                ax.plot(g.x, g.mae, color=ESP, linestyle=ls, linewidth=0.9, zorder=2)
                ax.errorbar(g.x, g.mae, yerr=[g.mae - g.ci_lo, g.ci_hi - g.mae], fmt="none", ecolor=ESP, elinewidth=0.5, capsize=1.2, zorder=3)
                ax.scatter(g.x, g.mae, marker=mk, s=16, color=ESP, edgecolors="white", linewidths=0.5, zorder=4)
                for r in g.itertuples():
                    rows.append(dict(panel=st, target=t, model=model, variant=r.variant, m_rule=r.m_rule, mae=r.mae, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                                     d_vs_base=getattr(r, "d", np.nan), d_lo=getattr(r, "d_lo", np.nan), d_hi=getattr(r, "d_hi", np.nan)))
            ax.set_xticks(list(xpos.values()))
            ax.set_xticklabels(["m = N", "m = 2N", "whole\npool"])
            ax.set_xlim(-0.5, 2.5)
            if i == 0:
                ax.set_title(t, loc="left")
            if j == 0:
                ax.set_ylabel(f"{st} MAE of ΔΔ (kcal/mol)")
    handles = [Line2D([], [], color=ESP, marker=mk, linestyle=ls, label=f"EB-{m}") for m, (mk, ls, _) in marks.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Training sample of the final fit: Ridge m = N (S-1) vs whole pool; KRR / SVR m = 2N (S-2) vs m = N; N = training reactions of the fold",
                 x=0.01, ha="left", fontsize=size - 0.5, color=GREY)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(fig, "fig5_sensitivity", pd.DataFrame(rows))


def main() -> int:
    family = style()
    prim = pd.read_csv(C.RES / "E_primary.csv")
    sec = pd.read_csv(C.RES / "E_secondary.csv")
    cand = pd.read_csv(C.RES / "E_candidates.csv")
    sens = pd.read_csv(C.RES / "E_sensitivity.csv")
    made = []
    fig1(prim, sec); made.append("fig1_main")
    fig2(sec); made.append("fig2_pairs_2x2")
    fig3(); made.append("fig3_parity")
    fig4(cand, sec); made.append("fig4_candidates")
    fig5(sens); made.append("fig5_sensitivity")
    style(9, "DejaVu Sans")                                                  # slide copies (spec 9)
    fig1(prim, sec, name="slide_fig1", figsize=(7.0, 2.8), size=9, transparent=True, png_only=True, compact=True)
    fig2(sec, name="slide_fig2", figsize=(7.0, 2.8), size=9, transparent=True, png_only=True, compact=True)
    slides = ["slide_fig1", "slide_fig2"]
    files = sorted(p.name for p in OUT.iterdir() if p.suffix in (".pdf", ".png", ".csv") and (p.stem in made or p.stem in slides))
    rep = dict(font=family, made=made, slides=slides, figures=files, sha256={n: C.sha256(OUT / n) for n in files})
    C.write_json(OUT / "F_report.json", rep)
    print(json.dumps(dict(font=family, made=made, slides=slides, n_files=len(files)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
