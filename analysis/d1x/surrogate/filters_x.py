#!/usr/bin/env python3
"""filters_x.py — D1XS Phase Q (docs/specs/D1XS.md 3, 8): the D1 label filters on the D1X ok rows (D-32).

    python filters_x.py run      # reactot (analysis/d1x/jobs/py.slurm ENVN=reactot SCRIPT=surrogate/filters_x.py)
                                 # QV-1..QV-3 on D1 first (exit 3 = STOP), then Q-3..Q-9 on D1X -> results/Q_*

Judgement code and constants come from the D1 modules (no number is written here):
  Q-3  flag_short_forming / flag_regio_ambiguous of the label record `flags`       analysis/g2r/x_targets.py 2
  Q-4  hygiene d1, d2 >= x_targets.D_MIN_TOL, d2 <= x_targets.D2_MAX (tolerant) and reference excess
       (e_frag{k}_rel - min over the same key) x x_targets.KCAL <= x_targets.EX_MAX       x_targets.py 5, X-6
       D1 (QV-1): cr2 parquet values (key{k}, e_frag{k}_rel_new_eh, d1_new, d2_new), minimum over the 9,266 cr2 rows.
       D1X: labels_d1x.json (Phase R values: cr.key{k}, refs_q.REF_E[k], d1_kcal, d2_kcal), minimum over the D1 cr2
       rows and the D1X rows together.
  Q-5  usable = G2 label-free .done, X182 row, token (row of the token manifest and the npz)   analysis/g2r/u_usable.py
       D1X roots: $XG (D1XG2) and $XG/add1 (D1XS run decision G-a); manifest results/T_manifest_all.csv.
  Q-6  |barrier - (strain + inter + solv)| <= pairgnn constants.CLOSURE_TOL with the channels of
       pairgnn.channels.to_channels on make_tables.LABEL_SOURCE (= pairgnn.data.read_reactions)
  Q-7  make_tables.forming_bond_qc (QC_LABEL_MIN, QC_INPUT_MAX), one reaction at a time: a label TS whose elements /
       order differ from the token (make_tables exit 3) is excluded and reported; more than 5 -> STOP.
       Label TS = $XS/geometries/<job_id>/ts.xyz (collect.py), tokens = symlink folder $SS/tokens_x.
  Q-8  P-4 = d1_phase_p.ring_info / compare (analysis/gnn3r2/pairs_r.py p4): a = D1X row i (ring_info with
       d1pair_common.D1_JOBS = $XS/jobs inside this process, label record of labels_d1x.json), b = its axis anchor
       (D1 ring description from $GR/B/p4_cache.pkl, else ring_info on d1pair_common.D1_JOBS). v2 == mismatch drops
       the anchor; ring_fail and the rest keep it.
  Q-9  no axis anchor left after P-4 -> out of training and evaluation (n_axis_anchors_p4 = 0).
QV-1 Q-3 + Q-4 on D1 cr2 (9,266) == analysis/g2r/results/X_targets.csv job_ids (9,252). QV-2 Q-7 on the D1 8,594
     ($PGS/upstream_data/dataset/reactions.csv, label TS of pairgnn-share stage labels, $PGTOK) excludes exactly
     T02735, T06458, T06611 (skipped with the reason when the label TS folder is missing). QV-3 50 pairs of
     analysis/gnn3r2/results/F_pairs_r.csv (numpy default_rng(20261217).choice without replacement) give the file p4_v2.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent                      # analysis/d1x/surrogate
D1X = HERE.parent
REPO = HERE.parents[2]
RES = HERE / "results"
sys.path.insert(0, str(D1X))
import x_common as XC  # noqa: E402

for _p in (REPO / "analysis" / "g2r", REPO / "analysis" / "d1_pair", REPO / "analysis" / "gnn3r2",
           REPO / "analysis" / "d1_ladder"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
XG = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/g2")
XGA = XG / "add1"
SS = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate")
PGS = XG / "pairgnn-share"
PGTOK = Path("/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens")
PGS_LABEL_GEO = Path("/gpfs/tmp_cpu2/yeseo1ee/pgshare_verify/work/labels/geometries")
sys.path.insert(0, str(PGS / "pipeline" / "model"))
sys.path.insert(0, str(PGS / "pipeline" / "tables"))
QV2_WANT = {"T02735", "T06458", "T06611"}
QV3_SEED, QV3_N = 20261217, 50
Q7_MAX_ORDER = 5
STAGES = ("Q-3", "Q-4", "Q-5", "Q-6", "Q-7")


def imports():
    import x_targets as XT                     # D_MIN_TOL, D2_MAX, EX_MAX, KCAL (and g2r_common paths)
    import g2r_common as GC
    import d1pair_common as DP
    import d1_phase_p as PP
    import gr_common as GR
    import make_tables as MT                   # forming_bond_qc, QC_LABEL_MIN, QC_INPUT_MAX, LABEL_SOURCE
    from pairgnn import constants as K
    from pairgnn.channels import to_channels
    import refs_q as RQ
    return XT, GC, DP, PP, GR, MT, K, to_channels, RQ


# ------------------------------------------------------------------ Q-3 / Q-4 (one function for D1 and D1X)
def q34(df: pd.DataFrame, kmin: pd.Series, XT) -> pd.DataFrame:
    """df: job_id, flag_short_forming, flag_regio_ambiguous, d1, d2, key1, key2, e1, e2 -> q3, q4 (+ reasons)."""
    out = df[["job_id"]].copy()
    out["q3"] = ~(df.flag_short_forming.astype(bool) | df.flag_regio_ambiguous.astype(bool))
    ex = pd.concat([(df[f"e{k}"] - df[f"key{k}"].map(kmin)) * XT.KCAL for k in (1, 2)], axis=1).max(axis=1)
    hyg = (df.d1 >= XT.D_MIN_TOL) & (df.d2 >= XT.D_MIN_TOL) & (df.d2 <= XT.D2_MAX)
    out["excess_kcal"] = ex
    out["q4"] = hyg & (ex <= XT.EX_MAX)
    out["q4_reason"] = np.where(~hyg, "hygiene", np.where(ex > XT.EX_MAX, "excess", ""))
    return out


def key_stack(frames) -> pd.Series:
    st = pd.concat([pd.DataFrame(dict(key=f[f"key{k}"], e=f[f"e{k}"])) for f in frames for k in (1, 2)])
    return st.groupby("key").e.min()


def d1_frame(XT, GC, DP) -> pd.DataFrame:
    lab = [d for d in DP.load_d1_labels() if d["skeleton"] not in DP.DPP]
    fl = pd.DataFrame([dict(job_id=d["job_id"], **{k: bool((d.get("flags") or {}).get(k))
                                                   for k in ("flag_short_forming", "flag_regio_ambiguous")}) for d in lab])
    cr = pd.read_parquet(GC.CR2_LABELS)
    cr = cr.rename(columns={"d1_new": "d1", "d2_new": "d2", "e_frag1_rel_new_eh": "e1", "e_frag2_rel_new_eh": "e2"})
    df = fl.merge(cr[["job_id", "d1", "d2", "key1", "key2", "e1", "e2"]], on="job_id", how="left", validate="1:1")
    return df


# ------------------------------------------------------------------ Q-7 one reaction at a time
def q7_rows(MT, table: pd.DataFrame, manifest: pd.DataFrame, geometries: Path, tokens: Path):
    rows, order_bad = [], []
    for r in table.itertuples():
        one = pd.DataFrame(dict(rxn_id=[r.rxn_id], job_id=[r.job_id], core=[r.core]))
        try:
            q = MT.forming_bond_qc(one, manifest, geometries, tokens)
            rows.append(q.iloc[0].to_dict())
        except SystemExit as e:                                   # make_tables.stop: 3 = label TS vs token, 1/2 = input
            if e.code == 3:
                order_bad.append(dict(rxn_id=int(r.rxn_id), job_id=r.job_id))
                rows.append(dict(rxn_id=int(r.rxn_id), job_id=r.job_id, core=r.core, excluded=True, order_mismatch=True))
            else:
                raise
    return pd.DataFrame(rows), order_bad


# ------------------------------------------------------------------ P-4
def p4_pairs(PP, DP, GR, pairs, lab_x: dict, d1_job_of: dict):
    """pairs: list of (job_id i, anchor 'XH'/'HY', rxn_anchor) -> DataFrame with p4_status, p4_v2."""
    cache = pickle.loads(GR.P4_CACHE.read_bytes()) if GR.P4_CACHE.is_file() else None
    if cache is None and not DP.D1_JOBS.is_dir():
        raise SystemExit(f"STOP: neither {GR.P4_CACHE} nor {DP.D1_JOBS}")
    cache = cache or {}
    d1_lab = None
    info_b = {}
    for _, _, ra in pairs:
        jb = d1_job_of[int(ra)]
        if jb in info_b:
            continue
        if jb in cache:
            info_b[jb] = cache[jb]
            continue
        if d1_lab is None:
            d1_lab = {d["job_id"]: d for d in DP.load_d1_labels()}
        try:
            info_b[jb] = PP.ring_info(jb, d1_lab[jb])
        except Exception as e:                                    # noqa: BLE001 (= pairs_r.p4)
            info_b[jb] = f"{type(e).__name__}:{e}"
    orig = PP.C.D1_JOBS
    PP.C.D1_JOBS = XC.XS / "jobs"                                 # D1X job folders: ts.xyz, sp/eda.inp (this process only)
    info_a = {}
    try:
        for j, _, _ in pairs:
            if j not in info_a:
                try:
                    info_a[j] = PP.ring_info(j, lab_x[j])
                except Exception as e:                            # noqa: BLE001
                    info_a[j] = f"{type(e).__name__}:{e}"
    finally:
        PP.C.D1_JOBS = orig
    rows = []
    for j, an, ra in pairs:
        ia, ib = info_a[j], info_b[d1_job_of[int(ra)]]
        if isinstance(ia, str) or isinstance(ib, str):
            rows.append(dict(job_id=j, anchor=an, rxn_anchor=int(ra), job_anchor=d1_job_of[int(ra)], p4_status="ring_fail",
                             p4_v2="ring_fail", p4_detail=ia if isinstance(ia, str) else ib))
            continue
        c = PP.compare(ia, ib)
        rows.append(dict(job_id=j, anchor=an, rxn_anchor=int(ra), job_anchor=d1_job_of[int(ra)], p4_status=c["status"],
                         p4_v2=c["v2"], p4_detail=""))
    return pd.DataFrame(rows), dict(n_d1_from_cache=sum(1 for k in info_b if k in cache),
                                    n_d1_computed=sum(1 for k in info_b if k not in cache),
                                    n_x_ring_fail=sum(isinstance(v, str) for v in info_a.values()))


# ------------------------------------------------------------------ QV
def qv(XT, GC, DP, PP, GR, MT) -> dict:
    out = {}
    # QV-1
    df = d1_frame(XT, GC, DP)
    q = q34(df, key_stack([df]), XT)
    keep = set(q.job_id[q.q3 & q.q4])
    want = set(pd.read_csv(GC.RES / "X_targets.csv", dtype={"job_id": str}).job_id)
    out["QV-1"] = dict(n_d1=len(df), n_keep=len(keep), n_want=len(want), only_here=sorted(keep - want)[:20],
                       only_X=sorted(want - keep)[:20], n_q3_fail=int((~q.q3).sum()), n_q4_fail=int((~q.q4).sum()),
                       max_excess_kcal=float(q.excess_kcal.max()), ok=keep == want and len(df) == 9266)
    # QV-2
    if PGS_LABEL_GEO.is_dir():
        T = pd.read_csv(PGS / "upstream_data" / "dataset" / "reactions.csv")
        man = pd.read_csv(PGS / "upstream_data" / "dataset" / "T_manifest.csv").set_index("rxn_id")
        qc, bad = q7_rows(MT, T[["rxn_id", "job_id", "core"]], man, PGS_LABEL_GEO, PGTOK)
        exc = set(qc.job_id[qc.excluded.astype(bool)])
        out["QV-2"] = dict(n=len(T), excluded=sorted(exc), want=sorted(QV2_WANT), order_mismatch=bad[:10],
                           ok=exc == QV2_WANT and not bad, skipped=False)
    else:
        out["QV-2"] = dict(skipped=True, ok=True, reason=f"label TS folder {PGS_LABEL_GEO} not found (spec 8: QV-2 only)")
    # QV-3
    F = pd.read_csv(GR.PAIRS_R, usecols=["a_job", "b_job", "p4_v2"], dtype=str)
    idx = np.sort(np.random.default_rng(QV3_SEED).choice(len(F), size=QV3_N, replace=False))
    if not GR.P4_CACHE.is_file() and not DP.D1_JOBS.is_dir():
        raise SystemExit(f"STOP: QV-3 needs {GR.P4_CACHE} or {DP.D1_JOBS}")
    cache = pickle.loads(GR.P4_CACHE.read_bytes()) if GR.P4_CACHE.is_file() else {}
    d1_lab = None
    diff = []
    for i in idx:
        a, b, want_v2 = F.a_job.iat[i], F.b_job.iat[i], F.p4_v2.iat[i]
        infos = []
        for j in (a, b):
            if j not in cache:
                d1_lab = d1_lab or {d["job_id"]: d for d in DP.load_d1_labels()}
                try:
                    cache[j] = PP.ring_info(j, d1_lab[j])
                except Exception as e:                            # noqa: BLE001
                    cache[j] = f"{type(e).__name__}:{e}"
            infos.append(cache[j])
        v2 = "ring_fail" if any(isinstance(x, str) for x in infos) else PP.compare(*infos)["v2"]
        if v2 != want_v2:
            diff.append(dict(row=int(i), a=a, b=b, file=want_v2, now=v2))
    out["QV-3"] = dict(n=QV3_N, seed=QV3_SEED, rows=idx.tolist(), v2_counts=dict(Counter(F.p4_v2.iloc[idx])),
                       n_diff=len(diff), diff=diff, cache=str(GR.P4_CACHE), ok=not diff)
    return out


# ------------------------------------------------------------------ D1X
def tokens_folder(tm: pd.DataFrame) -> Path:
    d = SS / "tokens_x"
    d.mkdir(parents=True, exist_ok=True)
    for rid in tm.index:
        dst = d / f"{rid}.npz"
        src = next((p for p in (XG / "fu2" / "tokens" / f"{rid}.npz", XGA / "fu2" / "tokens" / f"{rid}.npz")
                    if p.is_file()), None)
        if src is None:
            continue
        if dst.is_symlink():
            if os.readlink(dst) != str(src):
                raise SystemExit(f"STOP: {dst} -> {os.readlink(dst)} != {src}")
            continue
        os.symlink(str(src), str(dst))
    return d


def apply_x(XT, GC, DP, PP, GR, MT, K, to_channels, RQ) -> dict:
    lab = json.load(open(XC.RES / "labels_d1x.json"))
    lab_x = {r["job_id"]: r for r in lab}
    t3 = pd.read_parquet(XC.RES / "labels_d1x_3ch.parquet")
    if set(t3.job_id) != set(lab_x):
        raise SystemExit("STOP: labels_d1x_3ch.parquet rows != labels_d1x.json rows")
    # Q-3 / Q-4
    X = pd.DataFrame([dict(job_id=r["job_id"],
                           flag_short_forming=bool((r.get("flags") or {}).get("flag_short_forming")),
                           flag_regio_ambiguous=bool((r.get("flags") or {}).get("flag_regio_ambiguous")),
                           d1=float(r["d1_kcal"]), d2=float(r["d2_kcal"]),
                           key1=r["cr"]["key1"], key2=r["cr"]["key2"],
                           e1=float(r[RQ.REF_E[1]]), e2=float(r[RQ.REF_E[2]])) for r in lab])
    d1 = d1_frame(XT, GC, DP)
    q = q34(X, key_stack([d1, X]), XT).set_index("job_id")
    # Q-5
    tm = pd.read_csv(RES / "T_manifest_all.csv").set_index("rxn_id")
    x182 = set(pd.read_parquet(XG / "X182_d1x_g2.parquet", columns=["rxn_id"]).rxn_id.astype(int))
    add_x = XGA / "X182_d1x_g2_add.parquet"
    if add_x.is_file():
        x182 |= set(pd.read_parquet(add_x, columns=["rxn_id"]).rxn_id.astype(int))
    tokd = tokens_folder(tm)
    rows = []
    for r in t3.itertuples():
        rid = int(r.meta_rxn_id)
        d = XG / "g2lf_final" / str(rid)
        lf = ".done" if (d / ".done").is_file() else (sorted(p.name for p in d.glob(".fail_*"))[:1] or ["not_run"])[0]
        tok = rid in tm.index and (tokd / f"{rid}.npz").is_file()
        stage = "L" if lf != ".done" else "F" if rid not in x182 else "T" if not tok else ""
        rec = lab_x[r.job_id]
        vals = np.array([[float(rec[MT.LABEL_SOURCE[k]]) for k in K.LABELS]])
        e = to_channels(vals)
        closure = float(abs(float(rec[MT.LABEL_SOURCE["barrier"]]) - e.sum()))
        rows.append(dict(job_id=r.job_id, meta_rxn_id=rid, dipole=r.dipole, core=r.core, split=r.split,
                         q3=bool(q.at[r.job_id, "q3"]), q4=bool(q.at[r.job_id, "q4"]), q4_reason=q.at[r.job_id, "q4_reason"],
                         excess_kcal=float(q.at[r.job_id, "excess_kcal"]), q5=stage == "", q5_missing=stage, g2_marker=lf,
                         closure_kcal=closure, q6=closure <= K.CLOSURE_TOL))
    R = pd.DataFrame(rows)
    # Q-7 on the rows with a token
    has_tok = R[R.q5]
    qc, order_bad = q7_rows(MT, has_tok.rename(columns={"meta_rxn_id": "rxn_id"})[["rxn_id", "job_id", "core"]],
                            tm, XC.XS / "geometries", tokd)
    qc = qc.set_index("job_id")
    R["q7"] = [(not bool(qc.at[j, "excluded"])) if j in qc.index else None for j in R.job_id]
    for c in ("d_label_short", "d_input_short"):
        R[c] = [qc.at[j, c] if (j in qc.index and c in qc.columns) else None for j in R.job_id]
    R["q7_order_mismatch"] = [j in {b["job_id"] for b in order_bad} for j in R.job_id]
    passed = lambda v: v is not None and bool(v)                  # noqa: E731  (numpy bool or None for q7)
    R["first_fail"] = [next((s for s, v in zip(STAGES, (a, b, c, d, e)) if not passed(v)), "")
                       for a, b, c, d, e in zip(R.q3, R.q4, R.q5, R.q6, R.q7)]
    # Q-8 / Q-9
    A = pd.read_csv(RES / "anchors_d1x.csv", comment="#", dtype={"rxn_XH": "Int64", "rxn_HY": "Int64", "rxn_HH": "Int64"})
    A = A.set_index("job_id")
    d1_job_of = {int(k): v for k, v in pd.read_csv(PGS / "pipeline" / "model" / "data" / "reactions.csv",
                                                   usecols=["rxn_id", "job_id"]).itertuples(index=False)}
    pairs = [(j, an, int(A.at[j, f"rxn_{an}"])) for j in R.job_id for an in ("XH", "HY")
             if j in A.index and not pd.isna(A.at[j, f"rxn_{an}"])]
    P, p4info = p4_pairs(PP, DP, GR, pairs, lab_x, d1_job_of)
    mism = set(zip(P.job_id[P.p4_v2 == "mismatch"], P.anchor[P.p4_v2 == "mismatch"]))
    R["n_axis_anchors"] = [int(sum(not pd.isna(A.at[j, f"rxn_{an}"]) for an in ("XH", "HY"))) if j in A.index else 0
                           for j in R.job_id]
    R["n_axis_anchors_p4"] = [int(sum((not pd.isna(A.at[j, f"rxn_{an}"])) and (j, an) not in mism for an in ("XH", "HY")))
                              if j in A.index else 0 for j in R.job_id]
    R["passes_q3_q7"] = R.first_fail == ""
    # outputs
    XC.write_atomic(RES / "Q_rows.csv", R.to_csv(index=False))
    XC.write_atomic(RES / "Q_p4.csv", P.to_csv(index=False))
    head = (RES / "anchors_d1x.csv").read_text().splitlines()[0]
    A2 = pd.read_csv(RES / "anchors_d1x.csv", comment="#", dtype=str, keep_default_na=False)
    for j, an in sorted(mism):
        m = A2.job_id == j
        A2.loc[m, f"rxn_{an}"] = ""
        A2.loc[m, f"status_{an}"] = "p4_mismatch"
    XC.write_atomic(RES / "anchors_d1x_p4.csv", head + " | P-4 (D1XS Q-8): v2 mismatch anchors removed\n"
                    + A2.to_csv(index=False))
    keep = set(R.job_id[R.passes_q3_q7])
    t3f = t3[t3.job_id.isin(keep)].reset_index(drop=True)
    XC.write_atomic(RES / "labels_d1x_3ch_f.parquet", lambda p: t3f.to_parquet(p, index=False))
    # funnel: dipole x split x stage (remaining after each filter, first failure counted)
    fun = []
    for (dp, sp), g in R.groupby(["dipole", "split"], sort=True):
        left = len(g)
        fun.append(dict(dipole=dp, split=sp, stage="ok", removed=0, remaining=left))
        for s in STAGES:
            k = int((g.first_fail == s).sum())
            left -= k
            fun.append(dict(dipole=dp, split=sp, stage=s, removed=k, remaining=left))
        g9 = g[g.passes_q3_q7]
        k = int((g9.n_axis_anchors_p4 == 0).sum())
        fun.append(dict(dipole=dp, split=sp, stage="Q-8/Q-9 (P-4, no axis anchor left)", removed=k, remaining=left - k))
        fun.append(dict(dipole=dp, split=sp, stage="(two P-4 axis anchors)", removed=None,
                        remaining=int((g9.n_axis_anchors_p4 == 2).sum())))
    Fn = pd.DataFrame(fun)
    XC.write_atomic(RES / "Q_funnel.csv", Fn.to_csv(index=False))
    stop = []
    if len(order_bad) > Q7_MAX_ORDER:
        stop.append(f"Q-7 label TS / token element order differs for {len(order_bad)} > {Q7_MAX_ORDER} rows")
    return dict(n_ok=len(R), n_pass_q3_q7=int(R.passes_q3_q7.sum()),
                first_fail=dict(Counter(R.first_fail.replace("", "pass"))),
                q4_reasons=dict(Counter(R.q4_reason[R.q4_reason != ""])), q5_missing=dict(Counter(R.q5_missing[R.q5_missing != ""])),
                q7_order_mismatch=order_bad, max_closure_kcal=float(R.closure_kcal.max()),
                max_excess_kcal=float(R.excess_kcal.max()),
                p4=dict(n_pairs=len(P), v2=dict(Counter(P.p4_v2)), status=dict(Counter(P.p4_status)), **p4info,
                        mismatch=sorted(f"{j}:{an}" for j, an in mism)),
                n_axis_p4=dict(Counter(R.n_axis_anchors_p4[R.passes_q3_q7])),
                by_split={sp: dict(ok=int((R.split == sp).sum()), pass_q3_q7=int((R.passes_q3_q7 & (R.split == sp)).sum()),
                                   anchors_p4_ge1=int((R.passes_q3_q7 & (R.split == sp) & (R.n_axis_anchors_p4 >= 1)).sum()),
                                   anchors_p4_eq2=int((R.passes_q3_q7 & (R.split == sp) & (R.n_axis_anchors_p4 == 2)).sum()))
                          for sp in sorted(R.split.unique())},
                constants=dict(D_MIN_TOL=XT.D_MIN_TOL, D2_MAX=XT.D2_MAX, EX_MAX=XT.EX_MAX, KCAL=XT.KCAL,
                               QC_LABEL_MIN=MT.QC_LABEL_MIN, QC_INPUT_MAX=MT.QC_INPUT_MAX, CLOSURE_TOL=K.CLOSURE_TOL),
                outputs={n: XC.sha256(RES / n) for n in ("Q_rows.csv", "Q_p4.csv", "anchors_d1x_p4.csv",
                                                         "labels_d1x_3ch_f.parquet", "Q_funnel.csv")},
                stop=stop)


def cmd_run() -> int:
    t0 = time.time()
    XT, GC, DP, PP, GR, MT, K, to_channels, RQ = imports()
    rep = dict(spec="docs/specs/D1XS.md 3, 8 (D-32)", written=time.strftime("%F %T"), host=os.uname().nodename,
               slurm_job=os.environ.get("SLURM_JOB_ID"))
    rep["QV"] = qv(XT, GC, DP, PP, GR, MT)
    bad = [k for k in ("QV-1", "QV-3") if not rep["QV"][k]["ok"]] + (["QV-2"] if not rep["QV"]["QV-2"]["ok"] else [])
    if bad:
        rep.update(stop=[f"{k} failed" for k in bad], wall_s=round(time.time() - t0, 1))
        XC.write_json(RES / "Q_report.json", rep)
        print(json.dumps(rep, indent=1, default=str))
        return 3
    rep["X"] = apply_x(XT, GC, DP, PP, GR, MT, K, to_channels, RQ)
    rep["stop"] = rep["X"]["stop"]
    rep["wall_s"] = round(time.time() - t0, 1)
    XC.write_json(RES / "Q_report.json", rep)
    print(json.dumps(rep, indent=1, default=str))
    return 3 if rep["stop"] else 0


def cmd_qv() -> int:
    """QV-1..QV-3 only (D1 inputs; may run before Phase G finishes) -> results/QV_report.json."""
    t0 = time.time()
    XT, GC, DP, PP, GR, MT, K, to_channels, RQ = imports()
    rep = dict(spec="docs/specs/D1XS.md 8 (QV)", written=time.strftime("%F %T"), QV=qv(XT, GC, DP, PP, GR, MT),
               slurm_job=os.environ.get("SLURM_JOB_ID"))
    rep["ok"] = all(v["ok"] for v in rep["QV"].values())
    rep["wall_s"] = round(time.time() - t0, 1)
    XC.write_json(RES / "QV_report.json", rep)
    print(json.dumps(rep, indent=1, default=str))
    return 0 if rep["ok"] else 3


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        sys.exit(cmd_run())
    if sys.argv[1:] == ["qv"]:
        sys.exit(cmd_qv())
    raise SystemExit(__doc__)
