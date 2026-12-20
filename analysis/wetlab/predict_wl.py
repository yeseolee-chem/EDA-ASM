#!/usr/bin/env python3
"""predict_wl.py - WETLAB_SELECT Phase C: pairs, token folder and the deployed model's predictions.

    python predict_wl.py pairs   # reactot env: $WM/pairs.csv, $WM/tokens/ (links), results/C_pairs.json
    python predict_wl.py tokcheck NEW_DIR REF_DIR   # Phase B-1: tokens rebuilt here vs D1XG2 tokens -> results/B_tokcheck.json
    python predict_wl.py run     # pairgnn env (pairgnn-share predict.py, unchanged): $WM/pred/seed0..4.csv, ensemble.csv,
                                 #   copies in results/C_pred/, results/C_report.json

Pairs (i, j) for pipeline/model/scripts/predict.py (y_ij = y_i - y_j; strain, inter, solv, barrier in kcal/mol):
  kind row : i = grid TS (X, Y, label), j = the reference TS of the same row (core, Y, label): X = Ph if its token
             exists, else the first X of wl_common.REF_ORDER with a token. These give the row shapes e_c(sigma).
  kind XH / HY : i = grid TS, j = its axis anchor (A_anchors.csv) if the anchor's token is in the model's token folder.
             These give absolute barriers (anchor DFT label + y_ij) for the dominance rule of score.py.
Token folder $WM/tokens = links to $WG/fu2/tokens/<meta_rxn_id>.npz (grid, made in Phase B) and to the model's
own tokens $PGTOK/<rxn_id>.npz (anchors). Predictions: one predict.py call per seed file (final_seed<k>.pt) and one
with all five (ensemble). Nothing of pairgnn-share is changed or copied.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wl_common as W  # noqa: E402

TOK_GRID = Path(os.environ.get("WL_TOK_GRID", W.WG / "fu2" / "tokens"))
PREDICT = W.PGS / "pipeline" / "model" / "scripts" / "predict.py"
MODELS = W.PGS / "pipeline" / "results" / "model_final"


def cmd_pairs() -> int:
    g = pd.read_csv(W.RES / "A_grid.csv", keep_default_na=False, dtype=str)
    anc = pd.read_csv(W.RES / "A_anchors.csv", dtype={"rxn_XH": "Int64", "rxn_HY": "Int64", "rxn_HH": "Int64"})
    have = {int(p.stem) for p in TOK_GRID.glob("*.npz")}
    g["meta_rxn_id"] = g.meta_rxn_id.astype(int)
    g["tok"] = g.meta_rxn_id.isin(have)
    rows, refs = [], {}
    for (core, y, lab), r in g.groupby(["core", "R2", "label"]):
        tok = dict(zip(r.R1, zip(r.meta_rxn_id, r.tok)))
        ref = next((x for x in W.REF_ORDER if tok.get(x, (0, False))[1]), None)
        refs[(core, y, lab)] = ref
        if ref is None:
            continue
        for x in W.X_LABELS:
            if x != ref and tok.get(x, (0, False))[1]:
                rows.append(dict(i_rxn=tok[x][0], j_rxn=tok[ref][0], kind="row", core=core, Y=y, label=lab, X=x, ref_X=ref))
    pg = {int(p.stem) for p in W.PGTOK.glob("*.npz")}
    m = anc.merge(g[["job_id", "tok"]], on="job_id")
    for v in ("XH", "HY"):
        sub = m[m.tok & m[f"rxn_{v}"].notna()]
        for r in sub.itertuples():
            j = int(getattr(r, f"rxn_{v}"))
            if j in pg:
                rows.append(dict(i_rxn=int(r.meta_rxn_id), j_rxn=j, kind=v, core=r.core, Y=r.R2, label=r.label, X=r.R1,
                                 ref_X=""))
    P = pd.DataFrame(rows)
    P.insert(0, "pair_id", range(1, len(P) + 1))
    W.write_csv(W.WM / "pairs.csv", P)
    W.write_csv(W.RES / "C_pairs.csv", P)                       # the same table, kept with the results
    # token folder (links)
    tdir = W.guard(W.WM / "tokens")
    tdir.mkdir(parents=True, exist_ok=True)
    need_g = sorted(set(P.i_rxn) | set(P.loc[P.kind == "row", "j_rxn"]))
    need_a = sorted(set(P.loc[P.kind != "row", "j_rxn"]))
    clash = set(need_g) & set(need_a)
    for rid, src in [(r, TOK_GRID) for r in need_g] + [(r, W.PGTOK) for r in need_a]:
        link = tdir / f"{rid}.npz"
        if not link.is_symlink():
            link.symlink_to(src / f"{rid}.npz")
    stop = []
    if clash:
        stop.append(f"C-1 grid and anchor ids overlap: {sorted(clash)[:5]}")
    no_ref = [k for k, v in refs.items() if v is None]
    rep = dict(grid_tokens=int(g.tok.sum()), grid_rows=len(g), rows_without_reference=len(no_ref),
               rows_reference_not_Ph=sum(1 for v in refs.values() if v not in (None, "Ph")),
               pairs=P.kind.value_counts().to_dict(), token_links=len(need_g) + len(need_a),
               pairs_sha256=W.sha256(W.WM / "pairs.csv"), stop=stop)
    W.write_json(W.RES / "C_pairs.json", rep)
    print(json.dumps(rep))
    return 3 if stop else 0


def cmd_run() -> int:
    t0 = time.time()
    out = W.guard(W.WM / "pred")
    out.mkdir(parents=True, exist_ok=True)
    runs = {f"seed{k}": str(MODELS / f"final_seed{k}.pt") for k in range(W.SEEDS)}
    runs["ensemble"] = str(MODELS / "final_seed*.pt")
    rec = {}
    for name, models in runs.items():
        dst = out / f"{name}.csv"
        if not dst.is_file():
            cmd = [sys.executable, str(PREDICT), "--models", models, "--tokens", str(W.WM / "tokens"),
                   "--pairs", str(W.WM / "pairs.csv"), "--out", str(dst)]
            print("===", " ".join(cmd), flush=True)
            r = subprocess.run(cmd, cwd=str(W.PGS))
            if r.returncode != 0:
                print(f"STOP: predict.py {name} rc {r.returncode}")
                return 3
        rec[name] = W.sha256(dst)
        W.guard(W.RES / "C_pred").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dst, W.RES / "C_pred" / f"{name}.csv")
    # C-2: the ensemble prediction equals the mean of the five seed predictions (predict.py averages the networks)
    seeds = [pd.read_csv(out / f"seed{k}.csv") for k in range(W.SEEDS)]
    ens = pd.read_csv(out / "ensemble.csv")
    dev = max(float((sum(s[t] for s in seeds) / W.SEEDS - ens[t]).abs().max()) for t in ("strain", "inter", "solv", "barrier"))
    pairs = pd.read_csv(W.WM / "pairs.csv")
    stop = [] if dev <= 1e-4 and len(ens) == len(pairs) else [f"C-2 ensemble vs seed mean {dev:.2e}, rows {len(ens)} / {len(pairs)}"]
    rep = dict(pred_sha256=rec, ensemble_vs_seed_mean_max=dev, n_pairs=len(ens), stop=stop, seconds=round(time.time() - t0, 1))
    W.write_json(W.RES / "C_report.json", rep)
    print(json.dumps(rep))
    return 3 if stop else 0


def cmd_tokcheck(new_dir, ref_dir) -> int:
    """Phase B-1: every token npz of new_dir against the file of the same name in ref_dir (D1XG2 X-4 rule):
    integer / bool arrays equal, float arrays |difference| <= 1e-6, same keys and shapes. -> results/B_tokcheck.json"""
    import numpy as np
    new_dir, ref_dir = Path(new_dir), Path(ref_dir)
    rows, stop = [], []
    files = sorted(new_dir.glob("*.npz"))
    for f in files:
        r = dict(file=f.name, sha256_equal=W.sha256(f) == W.sha256(ref_dir / f.name) if (ref_dir / f.name).is_file() else None)
        if r["sha256_equal"] is None:
            stop.append(f"{f.name}: no reference file")
            rows.append(r)
            continue
        a, b = np.load(f, allow_pickle=False), np.load(ref_dir / f.name, allow_pickle=False)
        if set(a.files) != set(b.files):
            stop.append(f"{f.name}: keys {sorted(a.files)} vs {sorted(b.files)}")
        dev = {}
        for k in sorted(set(a.files) & set(b.files)):
            x, y = a[k], b[k]
            if x.shape != y.shape:
                stop.append(f"{f.name}:{k} shape {x.shape} vs {y.shape}")
                continue
            if np.issubdtype(x.dtype, np.floating) or np.issubdtype(y.dtype, np.floating):
                d = float(np.nanmax(np.abs(x.astype(float) - y.astype(float)))) if x.size else 0.0
                same_nan = bool(np.array_equal(np.isnan(x.astype(float)), np.isnan(y.astype(float))))
                dev[k] = d
                if d > 1e-6 or not same_nan:
                    stop.append(f"{f.name}:{k} max |diff| {d:.2e}, NaN pattern equal {same_nan}")
            elif not np.array_equal(x, y):
                dev[k] = "differs"
                stop.append(f"{f.name}:{k} integer array differs")
            else:
                dev[k] = 0
        r["max_abs_diff"] = dev
        rows.append(r)
    if not files:
        stop.append(f"no npz in {new_dir}")
    rep = dict(new=str(new_dir), ref=str(ref_dir), files=rows, stop=stop, passes=not stop)
    W.write_json(W.RES / "B_tokcheck.json", rep)
    print(json.dumps(dict(files=len(files), sha256_equal=sum(bool(r.get("sha256_equal")) for r in rows), stop=stop)))
    return 3 if stop else 0


if __name__ == "__main__":
    if sys.argv[1] == "tokcheck":
        sys.exit(cmd_tokcheck(sys.argv[2], sys.argv[3]))
    sys.exit({"pairs": cmd_pairs, "run": cmd_run}[sys.argv[1]]())
