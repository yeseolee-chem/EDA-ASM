#!/usr/bin/env python3
"""ez_run.py - D1XEZ (docs/specs/D1XEZ.md): E/Z form of every row, the tables around the rebuild, and the score.

    python ez_run.py check      # any env: registration committed at HEAD, sha256 of code and inputs (exit 3 otherwise)
    python ez_run.py selftest   # reactot: same-form rows of v1, the simple rule and the reference score, as registered
    python ez_run.py prep       # reactot: manifest, template and column references, sha256 of the earlier networks
    python ez_run.py scan       # reactot: form of the xTB structure of every row -> todo.csv, donors.csv
    python ez_run.py status     # reactot: result of the rebuild -> results/forms.csv
    python ez_run.py gate       # reactot: gates of the token stage
    python ez_run.py h1         # reactot, only after D1XV2 step 5: the amended primary test H1, no prediction used
                                # -> results/H1_same_form.json, H1_rows.csv
    python ez_run.py score      # reactot, only after D1XV2 step 5: h1, then results/S_score.json, S_score_rows.csv

form = c or t = stereo_utils.config_tags on the dipole of a transition state (run_ts.analyse writes it as ts_dipole_config, for
DFT labels and xTB structures alike); empty for dipoles without a substituent that can be E or Z. form of a D1 row = field 3 of
its family key = form of its DFT label. Same-form rule: NA = E(X,Y) - E(X,H) - E(H,Y) + E(H,H) is computed only when (X,Y) and
(X,H) have the same form; (H,Y) and (H,H) have none. No label of the D1X v2 rows is read before `h1` and `score`.
Exit 3 = STOP.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/ez
D1X, REPO = HERE.parent, HERE.parents[2]
V2, SUR = D1X / "v2", D1X / "surrogate"
sys.path[:0] = [str(V2), str(SUR)]
import kfold_x as KX  # noqa: E402                          places of the networks, tokens and tables of D1XK
import v2_judge as J  # noqa: E402                          D1 table, NA, core bootstrap: the registered D1XV2 code

BASE, SK = KX.BASE, KX.SK                                 # rel2 tables and D1XK scratch
RES, V2RES, SRES = HERE / "results", V2 / "results", SUR / "results"
SE = Path(os.environ.get("D1XEZ_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/ez"))
ROOT = SE / "run"                                         # DEP_SCRATCH of the rebuild
WRONG = ROOT / "wrong_form"                               # autodE structures of new rows in the wrong form
G2R = Path(os.environ.get("D1XEZ_G2R", "/gpfs/tmp_cpu2/yeseo1ee/g2r"))        # xTB structures of D1
XG = Path(os.environ.get("D1XEZ_XG", "/gpfs/tmp_cpu2/yeseo1ee/d1x/g2"))       # xTB structures of D1X v1
ST = Path(os.environ.get("D1XT_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/transfer"))
REG, REG_MD = HERE / "prereg_d1xez.json", HERE / "PREREG_D1XEZ.md"
CH3 = ("strain", "inter", "solv")
CH = J.CH                                                 # strain, inter, solv, barrier
GROUPS = ("near", "far", "one", "none")                   # both aryl near / far, one aryl, no aryl next to the ring
FORMS = ("c", "t")
FROZEN = {"TL_old": "TL (D1 then D1X v1)", "rel2": "rel2 (D1 only)", "K1_all": "K1_all (D1 + D1X v1, joint)"}   # D-38
SETS = ("TL", "D1", *FROZEN)                              # TL is judged; D1 = its start networks; the others: D-38
ID3 = 3000000                                             # interior rows have rxn_id above this


def stop(msg):
    print(f"STOP: {msg}", flush=True)
    raise SystemExit(3)


def reg():
    return J.C.read_json(REG)


def write_csv(path, df):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    J.C.write_atomic(path, lambda p: df.to_csv(p, index=False))


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)


def committed(path):
    rel = str(Path(path).relative_to(REPO))
    return Path(path).is_file() and git("cat-file", "-e", f"HEAD:{rel}").returncode == 0 and git("diff", "--quiet", "HEAD", "--", rel).returncode == 0


def labels_exist():
    return (V2RES / "labels_d1x_3ch.parquet").exists()


def cmd_check():
    for p in (REG, REG_MD):
        if not committed(p):
            stop(f"{p.name} is not committed at HEAD")
    bad = [r for r, s in reg()["sha256"].items() if not (REPO / r).is_file() or J.C.sha256(REPO / r) != s]
    if bad:
        stop("sha256 differs from the registration: " + ", ".join(bad))
    print("registration ok, HEAD", git("rev-parse", "HEAD").stdout.strip(), "| v2 labels exist:", labels_exist())


# ------------------------------------------------------------------ forms
def family_forms():
    """rxn_id -> c, t or '' (no form, or the H/H reference of both series)"""
    F = pd.read_csv(BASE / "families.csv")
    f = F.family.str.split("/").str[3]
    return {int(r): next(iter(s)) if len(s) == 1 else "" for r, s in f.groupby(F.rxn_id).agg(set).items()}


def label_forms(folder):
    return {r["job_id"]: r.get("ts_dipole_config") or "" for r in J.C.read_json(Path(folder) / "labels_d1x.json")}


def anchors_v1():
    """rxn ids of the three references of the 269 v1 rows ('' = none)"""
    A = pd.read_csv(SRES / "anchors_d1x_p4.csv", comment="#", dtype=str, keep_default_na=False).set_index("job_id")
    return A.loc[pd.read_csv(SRES / "Q_rows.csv").job_id]


def same_form(form_xy, rxn_xh, fam):
    """the rule: True unless (X,Y) and (X,H) have different forms; rows without an (X,H) reference are not affected"""
    return rxn_xh in ("", None) or form_xy == fam[int(rxn_xh)]


def v1_forms():
    """job_id -> (form of the DFT label, same form as its (X,H) reference)"""
    lab, fam = label_forms(D1X / "results"), family_forms()
    return {j: (lab[j], same_form(lab[j], x, fam)) for j, x in anchors_v1().rxn_XH.items()}


# ------------------------------------------------------------------ simple rule, calls, errors
def rule_x(T):
    """design matrix per value c: [near, far, one, none, dX_c, dY_c]"""
    G = np.column_stack([(T.group == g).to_numpy(float) for g in GROUPS])
    return {c: np.column_stack([G, T[f"dX_{c}"], T[f"dY_{c}"]]) for c in CH}


def anchors_table(D1, anc):
    """per row: additive value and the two single-substitution steps dX = E(XH) - E(HH), dY = E(HY) - E(HH)"""
    xh, hy, hh = (D1.loc[[a[k] for a in anc]].reset_index(drop=True) for k in range(3))
    out = {}
    for c in CH:
        out[f"add_{c}"], out[f"dX_{c}"], out[f"dY_{c}"] = xh[c] + hy[c] - hh[c], xh[c] - hh[c], hy[c] - hh[c]
    return pd.DataFrame(out)


def call(x):
    a = reg()["A0"]
    return np.where(x <= a["broken_if_at_most"], "broken", np.where(x > a["intact_if_above"], "intact", "hold"))


def score_calls(na_dft, pred, core):
    k = call(np.asarray(pred))
    truth = np.where(np.asarray(na_dft) <= reg()["A0"]["dft_broken_if_at_most"], "broken", "intact")
    T = pd.DataFrame(dict(core=np.asarray(core), use=k != "hold", right=(k == truth) & (k != "hold"), k=k, truth=truth))
    g = T.groupby("core")
    r = J.interval(g.right.sum(), g.use.sum())
    n = {f"{a}_dft_{b}": int(((T.k == a) & (T.truth == b)).sum()) for a in ("broken", "intact", "hold") for b in ("broken", "intact")}
    return dict(n=len(T), n_calls=int(T.use.sum()), n_right=int(T.right.sum()), agreement=r["D"], lo=r["lo"], hi=r["hi"],
                hold_share=float(1 - T.use.mean()), counts=n)


def score_error(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return dict(n=len(y), mae=float(np.abs(p - y).mean()), bias=float((p - y).mean()), r=float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 else None)


def mae_diff(y, a, b, core):
    """mean(|a - y| - |b - y|) with the registered core bootstrap; below 0 = a is better"""
    y = np.asarray(y, float)
    g = pd.Series(np.abs(np.asarray(a) - y) - np.abs(np.asarray(b) - y)).groupby(np.asarray(core))
    return J.interval(g.sum(), g.size())


def v1_table():
    """the v1 rows with all three references: NA of DFT and of the D1XT networks that had not seen the row"""
    R = pd.read_csv(HERE / "v1_rows.csv").set_index("job_id")
    A = anchors_v1().loc[R.index]
    L = pd.read_parquet(D1X / "results" / "labels_d1x_3ch.parquet").set_index("job_id").loc[R.index]
    F = pd.read_csv(SRES / "transfer" / "per_reaction.csv").set_index("job_id").loc[R.index]
    T = anchors_table(J.d1_table(), [tuple(map(int, t)) for t in A[["rxn_XH", "rxn_HY", "rxn_HH"]].itertuples(index=False)])
    T["job_id"], T["group"], T["core"], T["fold"] = R.index, R.group.to_numpy(), A.core.to_numpy(), F.fold.to_numpy()
    for c in CH:
        T[f"NA_{c}"] = L[c].to_numpy() - T[f"add_{c}"]
    T["NA_TL"] = F.F_est_barrier.to_numpy() - T.add_barrier
    forms = v1_forms()
    T["same_form"] = [forms[j][1] for j in T.job_id]
    return T


def reference(T):
    """simple rule fitted on the same-form rows, and the score of the networks and of the rule on them"""
    n_all, T = len(T), T[T.same_form].reset_index(drop=True)
    X = rule_x(T)
    coef = {c: [round(float(v), 6) for v in np.linalg.lstsq(X[c], T[f"NA_{c}"], rcond=None)[0]] for c in CH}
    rule = np.empty(len(T))
    for f in T.fold.unique():                                       # rule fitted without the row's fold
        te = (T.fold == f).to_numpy()
        rule[te] = X["barrier"][te] @ np.linalg.lstsq(X["barrier"][~te], T.NA_barrier[~te], rcond=None)[0]
    tl, ru = score_calls(T.NA_barrier, T.NA_TL, T.core), score_calls(T.NA_barrier, rule, T.core)
    m = mae_diff(T.NA_barrier, T.NA_TL, rule, T.core)
    r3 = lambda v: round(float(v), 3)  # noqa: E731
    H = T[T.group.isin(["near", "far"])]
    return coef, dict(n_all=n_all, n_same_form=len(T), tl_calls=[tl["n_right"], tl["n_calls"]], tl_interval=[r3(tl["lo"]), r3(tl["hi"])],
                      rule_calls=[ru["n_right"], ru["n_calls"]], tl_mae=r3(np.abs(T.NA_barrier - T.NA_TL).mean()),
                      rule_mae=r3(np.abs(T.NA_barrier - rule).mean()), tl_minus_rule=[r3(m["D"]), r3(m["lo"]), r3(m["hi"])],
                      near=[int((H.group == "near").sum()), r3(H.NA_barrier[H.group == "near"].mean())],
                      far=[int((H.group == "far").sum()), r3(H.NA_barrier[H.group == "far"].mean())])


def cmd_selftest():
    coef, ref = reference(v1_table())
    w = reg()
    flat = lambda d: np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in d.values()])  # noqa: E731
    n_cross = sum(not ok for _, ok in v1_forms().values())
    h1, h1_reg = v1_h1(), w["H1_amendment"]["v1_same_form"]
    if ref.keys() != w["v1_reference"].keys() or np.abs(flat(ref) - flat(w["v1_reference"])).max() > 0.011 \
            or np.abs(flat(coef) - flat(w["rule"]["coef"])).max() > 1e-4 or n_cross != w["v1_cross_form_rows"]:
        stop(f"selftest {ref}, cross-form rows {n_cross} != registered {w['v1_reference']}, {w['v1_cross_form_rows']}")
    if any(h1[k] != h1_reg[k] for k in ("verdict", "cores", "n")) or max(abs(h1[k] - h1_reg[k]) for k in ("D", "lo", "hi")) > 0.011:
        stop(f"selftest H1 on v1 {h1} != registered {h1_reg}")
    print("selftest ok", json.dumps(ref), "cross-form rows of v1", n_cross, "| H1 on the same-form v1 rows", json.dumps(h1, ensure_ascii=False))


# ------------------------------------------------------------------ inputs of the rebuild
def link(dst, src):
    if not Path(src).exists():
        stop(f"{src} missing")
    if dst.is_symlink():
        if os.readlink(dst) != str(src):
            stop(f"{dst} -> {os.readlink(dst)} != {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(str(src), str(dst))


def old_paths():
    return {"rel2": [KX.FINAL_DIR / f"final_seed{m}.pt" for m in range(5)],
            "TL_old": [ST / "models" / "TL" / f"seed{m}" / "final_seed0.pt" for m in range(5)],
            "K1_all": [SK / "models" / "K1_all" / f"seed{m}" / "final_seed0.pt" for m in range(5)]}


def old_networks():
    pt = old_paths()
    want = J.C.read_json(V2RES / "prereg_d1xv2.json")["frozen_models"]
    for s in FROZEN:
        if [J.C.sha256(p) if p.is_file() else None for p in pt[s]] != list(want[FROZEN[s]].values()):
            stop(f"networks {s} differ from prereg_d1xv2.json or are missing")
    return pt


def interior_manifest():
    M = pd.read_csv(D1X / "results" / "interior_manifest.csv.gz", keep_default_na=False, dtype=str)
    return M.set_index("job_id", drop=False)


def d1_rows():
    return pd.read_csv(BASE / "reactions.csv", usecols=["rxn_id", "job_id"])


def cmd_prep():
    new, I = pd.read_csv(V2 / "rows_v2.csv"), interior_manifest()
    old = anchors_v1().index
    D = pd.read_csv(J.C.D1_MANIFEST, keep_default_na=False, dtype=str)
    D = D[D.job_id.isin(set(d1_rows().job_id))]
    M = pd.concat([D, I.loc[old], I.loc[new.job_id]], ignore_index=True).fillna("")
    rid = dict(zip(M.job_id, M.meta_rxn_id.astype(int)))
    if len(D) != len(d1_rows()) or any(rid[j] != r for r, j in d1_rows().itertuples(index=False)):
        stop("D1 manifest and reactions.csv differ")
    N = M[M.job_id.isin(set(new.job_id))]
    if len(N) != 105 or set(N.charge) != {"0"} or [int(x) for x in N.meta_rxn_id] != [J.C.META0 + int(j[2:]) for j in N.job_id]:
        stop("manifest rows of the 105 new reactions")
    M["kind"] = "D1"                                                # g2_deploy accepts kind D1 only (D1XG2 X-2)
    write_csv(ROOT / "inputs" / "d1x_g2_manifest.csv", M)
    moved = {p.name for p in (WRONG / "jobs").glob("*")}             # set aside by an earlier scan: not searched again
    write_csv(ROOT / "inputs" / "ids_v2.csv", new.loc[~new.job_id.isin(moved), ["job_id"]])
    link(ROOT / "g2ref" / "ts_templates", G2R / "ts_templates")
    link(ROOT / "g2ref" / "X182_d1_g2.parquet", G2R / "lf" / "X182_lf.parquet")
    (ROOT / "prof_empty").mkdir(parents=True, exist_ok=True)
    if any((ROOT / "prof_empty").iterdir()):
        stop(f"{ROOT}/prof_empty is not empty")
    old_networks()
    J.C.write_json(RES / "E_prep.json", dict(at=time.strftime("%F %T"), head=git("rev-parse", "HEAD").stdout.strip(), n_manifest=len(M),
                   v2_labels_exist=labels_exist(), v2_label_values_read=False, networks="15 sha256 = prereg_d1xv2.json"))
    print("prep ok", len(M), "manifest rows | v2 labels exist:", labels_exist())


def tag_of(folder):
    """form of an xTB transition state: c, t, '' (none) or None (no file, or RDKit could not read it)"""
    try:
        return json.loads((Path(folder) / "ts_result.json").read_text()).get("ts_dipole_config")
    except (OSError, ValueError):
        return None


def cmd_scan():
    fam = family_forms()
    I = pd.read_csv(ROOT / "inputs" / "d1x_g2_manifest.csv", keep_default_na=False, dtype=str).set_index("job_id")
    rows = [dict(set="D1", job_id=j, rxn_id=int(r), want=fam[int(r)], src=str(G2R / "jobs" / j)) for r, j in d1_rows().itertuples(index=False)]
    has = set(pd.read_csv(SRES / "T_manifest_all.csv").rxn_id)
    F = pd.read_csv(SRES / "kfold" / "folds.csv").set_index("job_id")
    for j, (form, ok) in v1_forms().items():
        if ok and F.at[j, "eligible"] and int(I.at[j, "meta_rxn_id"]) in has:
            src = next((p for p in (XG / "jobs" / j, XG / "add1" / "jobs" / j) if (p / "ts_result.json").is_file()), None)
            if src is None:
                stop(f"no xTB folder of the v1 row {j} under {XG}")
            rows.append(dict(set="v1", job_id=j, rxn_id=int(I.at[j, "meta_rxn_id"]), want=form, src=str(src)))
    for r in pd.read_csv(V2 / "rows_v2.csv").itertuples():
        d, rid = ROOT / "jobs" / r.job_id, int(I.at[r.job_id, "meta_rxn_id"])
        if (WRONG / "jobs" / r.job_id).is_dir():
            d = WRONG / "jobs" / r.job_id
        elif not (ROOT / "g2lf_final" / str(rid) / ".done").is_file():
            continue                                                # no autodE structure: no prediction for this row
        rows.append(dict(set="v2", job_id=r.job_id, rxn_id=rid, want=fam[int(r.rxn_XH)], src=str(d)))
    T = pd.DataFrame(rows)
    T["dipole"], T["skeleton"] = I.dipole.loc[T.job_id].to_numpy(), I.skeleton.loc[T.job_id].to_numpy()
    with ThreadPoolExecutor(16) as ex:
        T["form_xtb"] = list(ex.map(tag_of, T.src))
    formed = T.want.isin(FORMS)
    T["state"] = np.where(~formed, "no form", np.where(~T.form_xtb.isin(FORMS), "not read", np.where(T.form_xtb == T.want, "same", "other")))
    miss = T[(T.set == "D1") & T.form_xtb.isna() & ~T.src.map(lambda p: (Path(p) / "ts_result.json").is_file())]
    if len(miss):
        stop(f"{len(miss)} D1 rows without ts_result.json: {miss.job_id.tolist()[:5]}")
    want = set(int(x) for x in (HERE / "expected_d1.txt").read_text().split())
    got = set(T[(T.set == "D1") & (T.state == "other")].rxn_id)
    n = T.groupby(["set", "state"]).size().unstack(fill_value=0)
    print(n.to_string(), "\nD1: expected", len(want), "found", len(got), "only expected", sorted(want - got)[:10], "only found", sorted(got - want)[:10])
    if len(want ^ got) > 5 or ((T.set == "D1") & (T.state == "not read")).sum() > 20:
        stop("the D1 rows in the other form are not the registered ones")
    todo = T[T.state.isin(["other", "not read"])]
    for r in todo[(todo.set == "v2") & ~todo.src.str.startswith(str(WRONG))].itertuples():
        for a, b in ((ROOT / "g2lf_final" / str(r.rxn_id), WRONG / "g2lf_final" / str(r.rxn_id)), (Path(r.src), WRONG / "jobs" / r.job_id)):
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(a), str(b))                             # out of the folders that the later stages read
    todo = todo.assign(src=[str(WRONG / "jobs" / j) if s == "v2" else p for j, s, p in zip(todo.job_id, todo.set, todo.src)])
    write_csv(SE / "todo.csv", todo[["job_id", "dipole", "skeleton", "want", "src", "set"]])
    don = T[(T.set == "D1") & (T.form_xtb.isin(FORMS))]
    write_csv(SE / "donors.csv", don[["job_id", "dipole", "skeleton", "form_xtb", "src"]].rename(columns=dict(form_xtb="form", src="folder")))
    write_csv(RES / "forms.csv", T[["set", "job_id", "rxn_id", "dipole", "skeleton", "want", "form_xtb", "state"]])
    print("to rebuild:", todo.set.value_counts().to_dict(), "| donors", len(don))


def cmd_status():
    T, todo = pd.read_csv(RES / "forms.csv", keep_default_na=False), set(pd.read_csv(SE / "todo.csv").job_id)

    def one(r):
        if r.job_id not in todo:
            return "kept"
        d = ROOT / "g2lf_final" / str(r.rxn_id)
        if (d / ".done").is_file():
            return "rebuilt" if tag_of(ROOT / "jobs" / r.job_id) == r.want else "wrong"
        return "failed" if any(d.glob(".fail_*")) else "no_result"
    T["result"] = [one(r) for r in T.itertuples()]
    write_csv(RES / "forms.csv", T)
    n = T.groupby(["set", "result"]).size().unstack(fill_value=0)
    print(n.to_string())
    r = T[T.job_id.isin(todo)].result.value_counts()
    if r.get("no_result", 0) or r.get("wrong", 0):
        stop("rows without a result (submit build.slurm again: finished rows are skipped) or in the wrong form")
    if r.get("rebuilt", 0) < 0.9 * len(todo):
        stop(f"only {r.get('rebuilt', 0)} of {len(todo)} rows rebuilt")


def cmd_gate():
    """The token stage stops when the run does not hold all 9 elements; that alone is no error (D1XG2 X-6)."""
    t = J.C.read_json(RES / "T_lf_check.json")
    a, b = t.get("gate", {}), t.get("tokens", {})
    ok = a.get("stop") is False and a.get("gate_rc") == 0 and bool(b) and b.get("tokens_rc") == 0 \
        and set(b.get("stop_reasons") or []) <= {"elements", "d_in"} and set(b.get("elements") or [0]) <= {1, 6, 7, 8, 9, 14, 16, 17, 35}
    n = len(pd.read_csv(RES / "fu2_lf" / "T_manifest.csv")) if ok else 0
    J.C.write_json(RES / "E_gate.json", dict(ok=ok, n_tokens=n, stop_reasons=b.get("stop_reasons"), elements=b.get("elements")))
    print("gate", ok, "tokens", n, "elements", b.get("elements"))
    if not ok:
        stop("token gates, see results/T_lf_check.json")


# ------------------------------------------------------------------ score of the 105 rows
def score_table(T, w):
    """T: job_id, core, side, NA_<c> (DFT), NA_<set>_<c>, NA_rule_<c>, NA_const_barrier"""
    y, core = T.NA_barrier, T.core
    A = {s: score_calls(y, T[f"NA_{s}_barrier"], core) for s in (*SETS, "rule")}
    a = A["TL"]["agreement"]
    h = mae_diff(y, T.NA_TL_barrier, T.NA_rule_barrier, core)
    rep = {s: score_error(y, T[f"NA_{s}_barrier"]) for s in (*SETS, "rule", "const")}
    rep["additive (NA = 0)"] = score_error(y, np.zeros(len(T)))
    return dict(
        A0=dict(verdict="판정 불가" if a is None else "통과" if a >= w["A0"]["pass_if_at_least"] else "불통과", **A["TL"]),
        H3=dict(verdict=J.verdict(h), mae_TL=rep["TL"]["mae"], mae_rule=rep["rule"]["mae"], **h),
        report_only=dict(calls={s: A[s] for s in (*SETS[1:], "rule")}, errors=rep,
                         by_side={k: {s: score_error(g.NA_barrier, g[f"NA_{s}_barrier"]) for s in (*SETS, "rule")} for k, g in T.groupby("side")},
                         TL_minus={s: mae_diff(y, T.NA_TL_barrier, T[f"NA_{s}_barrier"], core) for s in SETS[1:]},
                         channels={c: dict(mae_TL=score_error(T[f"NA_{c}"], T[f"NA_TL_{c}"])["mae"], mae_rule=score_error(T[f"NA_{c}"], T[f"NA_rule_{c}"])["mae"],
                                           target_not_confirmed=w["channel_targets_not_confirmed"][c]) for c in CH}))


def scored_rows():
    """D1X v2 rows that D1XV2 uses, with the forms of the (X,Y) and (X,H) labels; same_form as in v1"""
    D, lab, fam = pd.read_csv(V2RES / "V_na.csv"), label_forms(V2RES), family_forms()
    xh = pd.read_csv(V2 / "rows_v2.csv").set_index("job_id").rxn_XH
    D["form_XY"], D["form_XH"] = [lab[j] for j in D.job_id], [fam[int(xh[j])] for j in D.job_id]
    D["same_form"] = [same_form(lab[j], xh[j], fam) for j in D.job_id]
    return D


# ------------------------------------------------------------------ H1: the primary test of D1XV2, amended before any new label
def near_far(T):
    """statistic and verdict of D1XV2 (v2_judge.py, unchanged) on the rows of T"""
    r, g = J.near_minus_far(T), T.groupby("side").NA_barrier
    return dict(verdict=J.verdict(r), **r, n={k: int(v) for k, v in g.size().items()}, mean_NA={k: float(v) for k, v in g.mean().items()})


def v1_h1():
    T, F = J.v1_rows(), v1_forms()
    return near_far(T[[F[j][1] for j in T.job_id]])


def cmd_h1():
    cmd_check()
    cmd_selftest()
    for f in ("V_verdict.json", "V_na.csv", "C_report.json"):
        if not (V2RES / f).is_file():
            stop(f"{f} missing: D1XV2 step 5 first")
    if not J.C.read_json(V2RES / "C_report.json")["all_pass"]:
        stop("D1XV2 gates (C_report.json) not passed")
    D, V = scored_rows(), J.C.read_json(V2RES / "V_verdict.json")
    S, every = D[D.same_form], near_far(D)
    if every["verdict"] != V["verdict"] or every["cores"] != V["main"]["cores"] \
            or (every["D"] is not None and max(abs(every[k] - V["main"][k]) for k in ("D", "lo", "hi")) > 1e-6):
        stop("V_na.csv does not give the verdict in V_verdict.json")
    rows = [dict(dipole=d, side=s, used=len(g), same_form=int(g.same_form.sum()), dropped=int((~g.same_form).sum()))
            for (d, s), g in D.groupby([D.core.str.split("/").str[0], "side"])]
    out = dict(spec="docs/specs/D1XEZ.md 6", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), primary_same_form=near_far(S), secondary_all_rows=every,
               rows_by_dipole_side=rows, dropped_rows=D.loc[~D.same_form, ["job_id", "core", "side", "form_XY", "form_XH", "NA_barrier"]].to_dict("records"),
               report_only=dict(channels_same_form={c: J.near_minus_far(S, f"NA_{c}") for c in CH3}), v1_same_form=v1_h1())
    J.C.write_json(RES / "H1_same_form.json", out)
    write_csv(RES / "H1_rows.csv", D)
    show_h1(out)


def text(r):
    return "없음" if r["D"] is None else f"{r['D']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"


def show_h1(o):
    line = lambda r: f"가까운 쪽 - 먼 쪽 = {text(r)}, core {r['cores']}개 -> {r['verdict']} | 가까운 쪽 {r['n'].get('near', 0)}행, 먼 쪽 {r['n'].get('far', 0)}행"  # noqa: E731
    print("H1 주 판정 (같은 형 행만):", line(o["primary_same_form"]))
    print("H1 나란히 적는 값 (모든 행):", line(o["secondary_all_rows"]))
    print("형이 달라 뺀 행 / D1XV2가 쓴 행:", {f"{r['dipole']} {r['side']}": f"{r['dropped']}/{r['used']}" for r in o["rows_by_dipole_side"]})
    print("보고만, 같은 형 행의 채널별 차이:", {c: text(v) for c, v in o["report_only"]["channels_same_form"].items()})
    print("v1의 같은 형 행:", line(o["v1_same_form"]))


def cmd_score():
    cmd_h1()
    P = J.C.read_json(RES / "P_report.json")
    if J.C.sha256(RES / "pred_rows.csv") != P["sha256"]["pred_rows.csv"] or not committed(RES / "pred_rows.csv"):
        stop("pred_rows.csv is not the committed prediction")
    A, D = pd.read_csv(RES / "pred_rows.csv"), scored_rows()
    A = A[A.token]
    T = D[["job_id", "core", "side", "same_form", *[f"{k}_{c}" for k in ("NA", "add") for c in CH]]].merge(
        A.drop(columns=["side", "dipole", "skeleton"]), on="job_id", suffixes=("", "_pred"))
    if max(float((T[f"add_{c}"] - T[f"add_{c}_pred"]).abs().max()) for c in CH) > 1e-6:
        stop("additive values of the two tables differ")
    S = T[T.same_form].reset_index(drop=True)
    n = dict(rows=105, dft_used=len(D), dft_used_other_form=int((~D.same_form).sum()), predicted=len(A), scored=len(S),
             scored_by_side=S.side.value_counts().to_dict())
    K = pd.read_csv(SRES / "kfold" / "folds.csv").set_index("job_id")
    seen = [bool(K.at[j, "eligible"]) and v1_forms()[j][1] for j in S.v1_job_id]
    out = dict(spec="docs/specs/D1XEZ.md 6", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), n=n, v1_partner_in_TL_training=int(sum(seen)),
               predicted_before_labels=not P["v2_labels_exist"], **score_table(S, reg()),
               other_form_rows=T.loc[~T.same_form, ["job_id", "side", "NA_barrier", "NA_TL_barrier"]].to_dict("records"))
    J.C.write_json(RES / "S_score.json", out)
    write_csv(RES / "S_score_rows.csv", T)
    show(out)


def show(o):
    a, h, r = o["A0"], o["H3"], o["report_only"]
    print("행:", o["n"])
    if a["agreement"] is not None:
        print(f"A0 {a['verdict']}: {a['n_right']}/{a['n_calls']} = {a['agreement']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}], 보류 {a['hold_share']:.2f}")
    print(f"H3 {h['verdict']}: MAE TL {h['mae_TL']:.2f}, 단순 규칙 {h['mae_rule']:.2f}, 차이 {text(h)}, core {h['cores']}개")
    print("보고만, 판정 일치:", {s: f"{c['n_right']}/{c['n_calls']}" for s, c in r["calls"].items()})
    print("보고만, 장벽 NA MAE:", {s: round(e["mae"], 2) for s, e in r["errors"].items()})
    print("보고만, TL과의 MAE 차이:", {s: text(v) for s, v in r["TL_minus"].items()})
    print("보고만, 채널 NA MAE (TL, 단순 규칙, 확인 전 목표):", {c: (round(v["mae_TL"], 2), round(v["mae_rule"], 2), v["target_not_confirmed"]) for c, v in r["channels"].items()})


if __name__ == "__main__":
    CMD = dict(check=cmd_check, selftest=cmd_selftest, prep=cmd_prep, scan=cmd_scan, status=cmd_status, gate=cmd_gate, h1=cmd_h1, score=cmd_score)
    if len(sys.argv) != 2 or sys.argv[1] not in CMD:
        raise SystemExit(__doc__)
    CMD[sys.argv[1]]()
