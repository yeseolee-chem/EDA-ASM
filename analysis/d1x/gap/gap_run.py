#!/usr/bin/env python3
"""gap_run.py - D1XGAP (docs/specs/D1XGAP.md): is near minus far predicted better after training on near-far pairs?

    python gap_run.py check    # any env: code and rules committed at HEAD and unchanged, inputs in place (exit 3 otherwise)
    python gap_run.py train    # pairgnn environment, GPU: 4 folds x 5 seeds, the verdict, and the final networks only if adopted

Until now every training pair was a reaction and its D1 reference in the same direction; no pair held both directions of a cell.
Here the last fine-tuning of D1XEZ is repeated with one change, the pairs it draws from (rules_gap.json, share_interior):
    interior pairs    (X,Y) with its references (X,H) and (H,Y), as before, and the two directions of one interior cell
    D1 pairs          the two directions of one D1 cell (same E/Z form and approach side)
Start networks, folds, seeds, epochs, step size and loss are those of ez_model.py.
near - far of a held-out cell:
    old   = e(near) - e(far), e = 1/2 sum over the two references (label + predicted difference): the stored predictions of D1XEZ
    new   = 1/2 [e(near) - e(far)] + 1/2 [predicted difference near - far], both from the new networks
Verdict on the cells of rules_gap.json (two aryls, ten combinations): new is adopted only if the 95 % interval of
MAE(new) - MAE(old) lies below 0. Otherwise the networks TL_final of D1XEZ stay.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/gap
sys.path.insert(0, str(HERE.parent / "ez"))
import ez_run as R  # noqa: E402

RES, RULES = HERE / "results", HERE / "rules_gap.json"
LAST, LAST_ROWS = R.SE / "pred" / "last_1.0", R.RES / "L_final_rows.csv"      # held-out predictions of D1XEZ, interior share 1.0
PRED, NAME = R.SE / "pred" / "gap", "TL_gap"
TS_ID = r"^(?P<cell>.+)_(?P<r>r\d)(?:_(?:exo|endo))?_s\d+$"
ARYL = ["o", "m", "p"]


def rules():
    return json.loads(RULES.read_text())


def cmd_check():
    if not R.committed(HERE / "SHA256SUMS"):
        R.stop("SHA256SUMS is not committed at HEAD")
    for s in (HERE / "SHA256SUMS").read_text().splitlines():
        h, f = s.split(maxsplit=1)
        if not (R.REPO / f).is_file() or R.J.C.sha256(R.REPO / f) != h:
            R.stop(f"{f} differs from SHA256SUMS")
    need = [LAST / f"{f}_seed{m}.csv" for f in rules()["folds"] for m in range(5)]
    need += [R.SE / "models" / "D1_plain" / f"seed{m}" / "final_seed0.pt" for m in range(5)]
    need += [R.SE / "data" / d / "reactions.csv" for d in ("V1", *(f"V4_{f}" for f in rules()["folds"]))]
    lost = [str(p) for p in need if not p.is_file()]
    if lost:
        R.stop("missing: " + ", ".join(lost))
    print("check ok, HEAD", R.git("rev-parse", "HEAD").stdout.strip())


# ------------------------------------------------------------------ the pairs
def both_directions(T):
    """(i, j) of all rows of T with the same key and different regiochemistry r1 / r2"""
    P = T[T.r == "r1"].merge(T[T.r == "r2"], on="key", suffixes=("_i", "_j"))
    return P.sort_values(["key", "id_i", "id_j"]).reset_index(drop=True)


def d1_directions():
    """D1 rows: same cell, E/Z form and approach side"""
    T = pd.read_csv(R.D1X.parent / "d1_g2" / "results" / "X_targets.csv", dtype=str, usecols=["rxn_id", "ts_id"])
    T["id"] = T.rxn_id.astype(int)
    t, form, side = T.ts_id.str.extract(TS_ID), R.family_forms(), R.d1_fix().side.to_dict()
    T["r"], T["key"] = t.r, t.cell + "|" + T.id.map(form).fillna("?") + "|" + T.id.map(side).fillna("")
    return both_directions(T[["id", "r", "key"]])[["id_i", "id_j"]]


def interior_directions(V):
    """interior rows: same cell and E/Z form (then both labels have the same zero); two = an o, m or p aryl on both reactants"""
    M = pd.read_csv(R.D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str).set_index("job_id").loc[V.index]
    F = pd.read_csv(R.RES / "forms.csv", keep_default_na=False).set_index("job_id").want.loc[V.index]
    T = pd.DataFrame(dict(id=V.meta_rxn_id.astype(int), job=V.index, core=V.core, fold=V.fold, evaluated=V.evaluated, r=M.ts_id.str.extract(TS_ID).r,
                          key=V.core + "|" + M.cell_id + "|" + F, two=M.attach_R1.isin(ARYL) & M.attach_R2.isin(ARYL)))
    return both_directions(T)


def cells(I):
    """the cells of the verdict: both rows held out in the same fold and with two references"""
    ok = I.evaluated_i & I.evaluated_j & I.two_i & I.core_i.isin(rules()["cores"]) & (I.fold_i == I.fold_j)
    E = I[ok].reset_index(drop=True)
    h = hashlib.sha256("\n".join(sorted(E.job_i + "," + E.job_j)).encode()).hexdigest()
    if (len(E), h) != (rules()["n_cells"], rules()["cells_sha256"]):
        R.stop(f"{len(E)} cells, sha256 {h}: not the registered cells")
    return E


def add_directions(ds, pairs):
    """the training pairs of ds: its interior-reference pairs plus the given pairs with both rows in ds"""
    from pairgnn.data import PairSet, pair_targets
    if hasattr(ds, "own_pairs"):
        return ds
    ds.own_pairs = ds.pairs
    old = ds.own_pairs(ds.rxn_ids).ids
    have = set(ds.rxn_ids.tolist())
    new = [p for p in pairs if p[0] in have and p[1] in have]
    ids = np.array(sorted({tuple(p) for p in old[(old >= R.ID3).any(1)].tolist()} | {tuple(sorted(p)) for p in new}), dtype=int)
    every = PairSet(ids, ds.rows(ids[:, 0]), ds.rows(ids[:, 1]), pair_targets(ds.table, ids), ds.table["core"].loc[ids[:, 0]].to_numpy(str))
    ds.pairs = lambda _ids: every
    x = (ids >= R.ID3)
    ds.count = dict(interior_reference=int((x.sum(1) == 1).sum()), interior_directions=int((x.sum(1) == 2).sum()), d1_directions=int((~x.any(1)).sum()))
    return ds


# ------------------------------------------------------------------ training and verdict
def summary(err_new, err_old, core):
    g = (err_new - err_old).groupby(core)
    return dict(new=float(err_new.mean()), old=float(err_old.mean()), new_minus_old=R.J.interval(g.sum(), g.size()))


def cmd_train():
    cmd_check()
    import ez_model as Z
    c = rules()
    if (Z.CELL["epochs"], Z.CELL["eta"], len(Z.SEEDS)) != (c["epochs"], c["eta"], c["seeds"]):
        R.stop(f"ez_model settings {Z.CELL} differ from rules_gap.json")
    Z.TX.check_gpu()
    Z.use("plain")
    V = Z.interior(True)
    I = interior_directions(V)
    E, y = cells(I), Z.truth(V, True)
    pairs = [*d1_directions().itertuples(index=False, name=None), *I[["id_i", "id_j"]].itertuples(index=False, name=None)]
    dft = {ch: y.loc[E.job_i, ch].to_numpy() - y.loc[E.job_j, ch].to_numpy() for ch in Z.CH}
    old_rows, counts, got, singles = pd.read_csv(LAST_ROWS).set_index("job_id"), {}, [], []
    for f in c["folds"]:
        ev = V[V.evaluated & (V.fold == f)]
        P, e = Z.pairs_of(ev), E[E.fold_i == f]
        D = pd.DataFrame(dict(job_id=e.job_i + "," + e.job_j, i_rxn=e.id_i, j_rxn=e.id_j))
        for m in Z.SEEDS:
            csv = PRED / f"{f}_seed{m}.csv"
            if not csv.is_file():
                ds = add_directions(Z.dataset(f"V4_{f}"), pairs)
                fitted, rec = Z.tune("plain", m, f"V4_{f}", c["share_interior"])
                q = Z.run_net(fitted.model, fitted.scaler, pd.concat([P.assign(kind="reference"), D.assign(kind="direct")]), Z.TOKENS)
                R.write_csv(csv, q)
                R.J.C.write_json(csv.with_suffix(".json"), dict(ds.count, x_share=rec["x_share_mean"], seconds=fitted.seconds))
                print(f"[gap] {csv} done {fitted.seconds:.0f} s {ds.count}", flush=True)
            q, o = pd.read_csv(csv), pd.read_csv(LAST / f"{f}_seed{m}.csv")
            counts[f] = json.loads(csv.with_suffix(".json").read_text())
            r, d = Z.estimate(q[q.kind == "reference"]), q[q.kind == "direct"].set_index("job_id").loc[e.job_i + "," + e.job_j]
            w = Z.estimate(o)
            singles.append(pd.DataFrame(dict(m=m, job_id=ev.index, new=r.barrier.loc[ev.index].to_numpy(), old=w.barrier.loc[ev.index].to_numpy())))
            for ch in Z.CH:
                got.append(pd.DataFrame(dict(cell=e.index, m=m, value=ch, route=r[ch].loc[e.job_i].to_numpy() - r[ch].loc[e.job_j].to_numpy(),
                                             direct=d[ch].to_numpy(), old=w[ch].loc[e.job_i].to_numpy() - w[ch].loc[e.job_j].to_numpy())))
    S = pd.concat(singles).groupby("job_id")[["new", "old"]].mean()
    err = S.sub(y.barrier.loc[S.index], axis=0).abs()
    worst = float((err.old - old_rows["1.0"].loc[err.index]).abs().max())
    if not worst < 1e-6:                                            # NaN also stops
        R.stop(f"the stored predictions do not give L_final_rows.csv (largest difference {worst})")
    G = pd.concat(got).groupby(["value", "cell"])[["route", "direct", "old"]].mean()
    G["new"] = c["weight_direct"] * G.direct + (1 - c["weight_direct"]) * G.route
    out = dict(spec="docs/specs/D1XGAP.md", at=time.strftime("%F %T"), head=R.git("rev-parse", "HEAD").stdout.strip(), n_cells=len(E),
               cells_per_core=E.core_i.value_counts().to_dict(), pairs=counts, values={}, note="kcal/mol; new_minus_old: D, 95 % interval lo and hi, combinations resampled")
    W = E[["job_i", "job_j", "core_i", "fold_i"]].rename(columns=dict(core_i="core", fold_i="fold"))
    for ch in Z.CH:
        g, t = G.loc[ch].loc[E.index], pd.Series(dft[ch], E.index)
        a = {k: (g[k] - t).abs() for k in ("new", "old", "route", "direct")}
        out["values"][ch] = dict(summary(a["new"], a["old"], E.core_i), route=float(a["route"].mean()), direct=float(a["direct"].mean()))
        W = W.join(g.add_prefix(f"{ch}_")).assign(**{f"{ch}_dft": t})
    b, t = G.loc["barrier"].loc[E.index], pd.Series(dft["barrier"], E.index)
    out["same_side"] = {k: int((np.sign(b[k]) == np.sign(t)).sum()) for k in ("new", "old")}
    out["single_barrier_all_rows"] = dict(n=len(err), **summary(err.new, err.old, V.core.loc[err.index]))
    out["adopted"] = bool(out["values"]["barrier"]["new_minus_old"]["hi"] < 0)
    out["networks_to_use"] = NAME if out["adopted"] else "TL_final"
    if out["adopted"]:
        ds = add_directions(Z.dataset("V1"), pairs)
        files = [Z.tl_net("plain", m, "V1", c["share_interior"], NAME) for m in Z.SEEDS]
        out["final"] = dict(ds.count, networks={str(p.relative_to(R.SE)): R.J.C.sha256(p) for p in files})
    R.write_csv(RES / "G_cells.csv", W.round(6))
    R.J.C.write_json(RES / "G_verdict.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    CMD = dict(check=cmd_check, train=cmd_train)
    if len(sys.argv) != 2 or sys.argv[1] not in CMD:
        raise SystemExit(__doc__)
    CMD[sys.argv[1]]()
