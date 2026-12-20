#!/usr/bin/env python3
"""kfold_x.py — D1XK (docs/specs/D1XK.md, DECISIONS D-35): 2-fold and 4-fold cross-fitted ensembles on pairgnn-share rel2.

    python kfold_x.py folds                           # any env with pandas + pyarrow; reads no label value
    python kfold_x.py prep                            # pairgnn env, CPU: $SK/tokens_all, data folders, K-1 checks
    python kfold_x.py train --task i --ntasks n       # pairgnn env, GPU: share i of the test runs (K2_*, K4_*)
    python kfold_x.py train --final                   # pairgnn env, GPU: K1_all (Phase F, only on the user's word)
    python kfold_x.py predict                         # pairgnn env, GPU: per-network and ensemble predictions
    python kfold_x.py runs                            # results/kfold/K_runs.csv over every finished network

folds (D-35 (1)): within each dipole the rows of analysis/d1x/results/split_d1x.csv are put in pi_d order (order_rank);
  position k = 1, 2, ... Split 9-3 gave odd k to eval, even k to train (checked). The quarters continue the same
  alternation inside each half: k mod 4 = 1 -> E1, 3 -> E2, 2 -> T1, 0 -> T2.
  eligible = row of results/labels_d1x_3ch_f.parquet (job_id column only) with n_axis_anchors_p4 >= 1 (Q_rows.csv);
  evaluated = the same with n_axis_anchors_p4 == 2.
  Ensembles: K2_E (evaluates half E, Add = eligible rows of half T; = D1XS primary lam max), K2_T (evaluates T, Add =
  eligible of E; = swap lam max), K4_<f> (evaluates fold f, Add = eligible rows outside f), K1_all (Add = all eligible;
  Phase F only). Outputs results/kfold/folds.csv, k_sets.csv, K0_report.json (counts, n2/n4, the D-35 reference values).
prep: data folder $SK/data/<ens>/ = rel2 pipeline/model/data (bytes) + Add rows, the same construction as D1XS
  train_x.build_folder (spec D1XS 10). Tokens $SK/tokens_all/<rxn_id>.npz: symlinks to $PGTOK (D1; sha256 checked
  against rel2 upstream_data/dataset/token_manifest.csv) and to the D1X token files (sha256 checked against
  results/T_manifest_all.csv). K-1 (STOP on a, b, c): (a) to_channels of the Add rows vs labels_d1x_3ch.parquet
  <= 1e-9; (b) Dataset opens; (c) pairs = 277,182 + P-4 axis anchors of the Add rows; (d) the Add-row bytes appended to
  reactions/families/tokens.csv of K2_E / K2_T equal those of $SS/data/primary_lammax_o1 / swap_lammax_o1 (skipped
  when that folder is gone); (e) report only: whether the rel2 base files equal the base part of those D1XS folders.
train: pairgnn.training.train_final(Dataset, setting of rel2 final.json, out_dir, seeds=[s]) once per network,
  s = K.SEED + m (20261019 + m); m = 0..9 for K2_* and K4_*, m = 0..4 (= K.FINAL_SEEDS) for K1_all.
  out_dir $SK/models/<ens>/seed<m>/ (final_seed0.pt / .json; skipped when both exist).
predict: rel2 pipeline/model/scripts/predict.py, unchanged, with --tokens $SK/tokens_all --pairs $SK/pairs_d1x.csv:
  one network at a time -> $SK/pred/<ens>/seed<m>.csv, and all networks of the ensemble -> $SK/pred/<ens>/ens.csv;
  lam 0 = rel2 pipeline/results/model_final/final_seed<m>.pt (m = 0..4) -> $SK/pred/lam0/. A file that exists is kept.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
KRES = RES / "kfold"
D1XRES = HERE.parent / "results"
SK = Path(os.environ.get("D1XK_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/kfold"))
SS = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate")
XG = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/g2")
PGS = SK / "pairgnn-share"
REL2 = "116f38a9194ae17b50a8884f30d311742bd3f1b8"
PGTOK = Path(os.environ.get("PAIRGNN_TOKENS", "/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens"))
BASE = PGS / "pipeline" / "model" / "data"
FINAL_DIR = PGS / "pipeline" / "results" / "model_final"
PREDICT = PGS / "pipeline" / "model" / "scripts" / "predict.py"
TOK_ALL = SK / "tokens_all"
PAIRS = SK / "pairs_d1x.csv"
BASE_PAIRS = 277182
TOL_3CH = 1e-9
N_SEEDS_TEST, N_SEEDS_FINAL = 10, 5
FOLD_OF_POS = {1: "E1", 3: "E2", 2: "T1", 0: "T2"}               # position k mod 4 -> fold
FOLDS = ("E1", "E2", "T1", "T2")
TEST_ENS = ("K2_E", "K2_T", "K4_E1", "K4_E2", "K4_T1", "K4_T2")
# D-35 (2): reference slopes from the committed D1XS crossfit results (results/crossfit/per_reaction_AE.csv,
# 190 rows with two anchors): B_REF = slope of the least-squares line of the barrier MAE at lam 50, 100, max against
# ln(number of Add rows) (x = 50, 100, mean n_max 114.484); S_LAST = mean over rows of (AE_max - AE_100) / (n_max - 100).
B_REF = -0.03123
S_LAST = -0.001162
EXPECT = dict(n_rows=269, eligible={"E1": 57, "E2": 59, "T1": 56, "T2": 57},
              evaluated={"E1": 50, "E2": 46, "T1": 44, "T2": 50})


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_atomic(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def write_json(path: Path, obj):
    write_atomic(path, json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


# ------------------------------------------------------------------ folds (no label value is read)
def fold_table() -> pd.DataFrame:
    S = pd.read_csv(D1XRES / "split_d1x.csv", comment="#", dtype={"job_id": str})
    S = S.sort_values(["dipole", "order_rank"], kind="mergesort").reset_index(drop=True)
    S["pos"] = S.groupby("dipole").cumcount() + 1
    bad = S[(S.pos % 2 == 1) != (S.split == "eval")]
    if len(bad):
        raise SystemExit(f"STOP: split_d1x.csv is not the odd/even alternation of 9-3: {bad.job_id.tolist()[:10]}")
    S["half"] = np.where(S.split == "eval", "E", "T")
    S["fold"] = (S.pos % 4).map(FOLD_OF_POS)
    Q = pd.read_csv(RES / "Q_rows.csv", dtype={"job_id": str}).set_index("job_id")
    inF = set(pd.read_parquet(RES / "labels_d1x_3ch_f.parquet", columns=["job_id"]).job_id)
    if not inF <= set(S.job_id):
        raise SystemExit("STOP: labels_d1x_3ch_f has rows outside split_d1x.csv")
    na = S.job_id.map(Q["n_axis_anchors_p4"]).fillna(0).astype(int)
    S["in_f"] = S.job_id.isin(inF)
    S["n_axis_anchors_p4"] = na
    S["eligible"] = S.in_f & (na >= 1)
    S["evaluated"] = S.in_f & (na == 2)
    return S[["job_id", "dipole", "order_rank", "pos", "split", "half", "fold", "in_f", "n_axis_anchors_p4",
              "eligible", "evaluated"]]


def k_sets(S: pd.DataFrame) -> dict:
    el = S[S.eligible]
    sets = {"K2_E": sorted(el[el.half == "T"].job_id), "K2_T": sorted(el[el.half == "E"].job_id)}
    for f in FOLDS:
        sets[f"K4_{f}"] = sorted(el[el.fold != f].job_id)
    sets["K1_all"] = sorted(el.job_id)
    return sets


def cmd_folds() -> int:
    S = fold_table()
    sets = k_sets(S)
    stop = []
    A = pd.read_csv(RES / "add_sets.csv", dtype={"lam": str, "job_id": str})
    for ens, d in (("K2_E", "primary"), ("K2_T", "swap")):
        ref = set(A[(A.direction == d) & (A.lam == "max") & (A.o == 1)].job_id)
        if set(sets[ens]) != ref:
            stop.append(f"K-0: {ens} Add != D1XS {d} lam max ({len(sets[ens])} vs {len(ref)})")
    ne = S.groupby("fold").eligible.sum().astype(int).to_dict()
    nv = S.groupby("fold").evaluated.sum().astype(int).to_dict()
    if len(S) != EXPECT["n_rows"] or ne != EXPECT["eligible"] or nv != EXPECT["evaluated"]:
        stop.append(f"K-0: counts rows {len(S)} eligible {ne} evaluated {nv} != {EXPECT}")
    ev = S[S.evaluated].copy()
    for r in ev.itertuples():                                       # nesting: K2 set of r inside its K4 set, r in neither
        s2, s4 = set(sets[f"K2_{r.half}"]), set(sets[f"K4_{r.fold}"])
        if not s2 < s4 or r.job_id in s4:
            stop.append(f"K-0: nesting fails for {r.job_id}")
            break
    ev["n2"] = ev.half.map(lambda h: len(sets[f"K2_{h}"]))
    ev["n4"] = ev.fold.map(lambda f: len(sets[f"K4_{f}"]))
    cf = pd.read_csv(RES / "crossfit" / "per_reaction_AE.csv", dtype={"lam": str, "job_id": str})
    cf = cf[(cf.n_anchors == 2) & cf.barrier.notna()]               # the committed D1XS result (old model)
    W = cf.pivot_table(index=["job_id", "half"], columns="lam", values="barrier").reset_index()
    W["nmax"] = W.half.map({"primary": len(sets["K2_E"]), "swap": len(sets["K2_T"])})
    x = np.log([50.0, 100.0, float(W.nmax.mean())])
    b_chk = float(np.polyfit(x, [W["50"].mean(), W["100"].mean(), W["max"].mean()], 1)[0])
    s_chk = float(((W["max"] - W["100"]) / (W.nmax - 100)).mean())
    if len(W) != 190 or abs(b_chk - B_REF) > 5e-6 or abs(s_chk - S_LAST) > 5e-7:
        stop.append(f"K-0: reference slopes {b_chk}, {s_chk} (rows {len(W)}) != {B_REF}, {S_LAST}")
    h_flat = B_REF * float(np.log(ev.n4 / ev.n2).mean())
    h_lin = S_LAST * float((ev.n4 - ev.n2).mean())
    rows = [dict(ens=e, job_id=j) for e, js in sets.items() for j in js]
    KRES.mkdir(parents=True, exist_ok=True)
    write_atomic(KRES / "folds.csv", S.to_csv(index=False))
    write_atomic(KRES / "k_sets.csv", pd.DataFrame(rows).to_csv(index=False))
    rep = dict(spec="docs/specs/D1XK.md (D-35)", written=time.strftime("%F %T"), n_rows=int(len(S)),
               eligible=ne, evaluated=nv, n_eligible=int(S.eligible.sum()), n_evaluated=int(len(ev)),
               n_add={e: len(js) for e, js in sets.items()},
               n2_mean=float(ev.n2.mean()), n4_mean=float(ev.n4.mean()),
               reference=dict(B_REF=B_REF, S_LAST=S_LAST, B_REF_recomputed=b_chk, S_LAST_recomputed=s_chk, h_flat=h_flat, h_lin=h_lin, midpoint=(h_flat + h_lin) / 2),
               evaluated_by_fold_dipole=ev.groupby(["fold", "dipole"]).size().unstack(fill_value=0).to_dict(),
               stop=stop, sha256={n: sha(KRES / n) for n in ("folds.csv", "k_sets.csv")})
    write_json(KRES / "K0_report.json", rep)
    print(json.dumps({k: rep[k] for k in ("n_eligible", "n_evaluated", "eligible", "evaluated", "n_add", "n2_mean",
                                          "n4_mean", "reference", "stop")}, indent=1))
    return 3 if stop else 0


# ------------------------------------------------------------------ rel2 import guard
def rel2_imports():
    if not (PGS / ".git").exists():
        raise SystemExit(f"STOP: no rel2 clone at {PGS}")
    head = subprocess.run(["git", "-C", str(PGS), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(PGS), "status", "--porcelain"], capture_output=True, text=True).stdout
    if head != REL2 or dirty.strip():
        raise SystemExit(f"STOP: {PGS} HEAD {head} (want {REL2}) or tracked changes:\n{dirty}")
    for p in (PGS / "pipeline" / "tables", PGS / "pipeline" / "model"):
        sys.path.insert(0, str(p))
    import pairgnn
    if not str(Path(pairgnn.__file__).resolve()).startswith(str(PGS.resolve()) + os.sep):
        raise SystemExit(f"STOP: pairgnn imported from {pairgnn.__file__}, not from {PGS}")
    return pairgnn


def ensembles(final: bool = False) -> dict:
    T = pd.read_csv(KRES / "k_sets.csv", dtype={"job_id": str})
    names = ("K1_all",) if final else TEST_ENS
    return {e: sorted(T[T.ens == e].job_id) for e in names}


# ------------------------------------------------------------------ prep
def link_tokens(tm_x: pd.DataFrame) -> dict:
    TOK_ALL.mkdir(parents=True, exist_ok=True)
    d1 = pd.read_csv(PGS / "upstream_data" / "dataset" / "token_manifest.csv")
    bad = [int(r.rxn_id) for r in d1.itertuples() if sha(PGTOK / f"{int(r.rxn_id)}.npz") != r.sha256]
    if bad:
        raise SystemExit(f"STOP: {len(bad)} D1 token files differ from rel2 token_manifest.csv: {bad[:10]}")
    srcs = {int(r): PGTOK / f"{int(r)}.npz" for r in d1.rxn_id}
    bad = []
    for r in tm_x.itertuples():
        p = next((q for q in (XG / "fu2" / "tokens" / f"{int(r.rxn_id)}.npz",
                              XG / "add1" / "fu2" / "tokens" / f"{int(r.rxn_id)}.npz") if q.is_file()), None)
        if p is None:
            raise SystemExit(f"STOP: no token file for D1X {r.rxn_id}")
        if sha(p) != r.sha256:
            bad.append(int(r.rxn_id))
        srcs[int(r.rxn_id)] = p
    if bad:
        raise SystemExit(f"STOP: {len(bad)} D1X token files differ from results/T_manifest_all.csv: {bad[:10]}")
    for r, p in srcs.items():
        dst = TOK_ALL / f"{r}.npz"
        if dst.is_symlink():
            if os.readlink(dst) != str(p):
                raise SystemExit(f"STOP: {dst} -> {os.readlink(dst)} != {p}")
            continue
        os.symlink(str(p), str(dst))
    return dict(n_d1=len(d1), n_d1x=len(tm_x), sha256_checked=True, folder=str(TOK_ALL))


def build_folder(ens: str, jobs: list, lab: dict, Q: pd.DataFrame, Ap: pd.DataFrame, tm_x: pd.DataFrame, MT) -> dict:
    d = SK / "data" / ens
    d.mkdir(parents=True, exist_ok=True)
    cores = pd.read_csv(BASE / "cores.csv").set_index("core")
    rx = (BASE / "reactions.csv").read_bytes()
    for f in ("reactions.csv", "families.csv", "tokens.csv"):
        if not (BASE / f).read_bytes().endswith(b"\n"):
            raise SystemExit(f"STOP: {BASE / f} does not end with a newline (rows would be glued on append)")
    cols = rx.decode().splitlines()[0].split(",")
    if cols[:4] != ["rxn_id", "job_id", "core", "fold"] or cols[4:] != list(MT.LABEL_SOURCE):
        raise SystemExit(f"STOP: reactions.csv columns {cols}")
    add_rows, fam_rows, tok_rows, n_anchor = [], [], [], 0
    for j in jobs:
        rec, q = lab[j], Q.loc[j]
        rid, core = int(q.meta_rxn_id), str(q.core)
        if core not in cores.index:
            raise SystemExit(f"STOP: core {core} of {j} not in cores.csv")
        add_rows.append([rid, j, core, int(cores.at[core, "fold"])] + [float(rec[MT.LABEL_SOURCE[k]]) for k in MT.LABEL_SOURCE])
        for an in ("XH", "HY"):
            v = Ap.at[j, f"rxn_{an}"]
            if pd.isna(v) or str(v) == "":
                continue
            fam = f"x:{rid}:{an}"
            fam_rows += [[fam, rid], [fam, int(v)]]
            n_anchor += 1
        t = tm_x.loc[rid]
        tok_rows.append([rid, int(t.n_atoms), str(t.sha256)])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    for r in add_rows:
        w.writerow([r[0], r[1], r[2], r[3]] + [repr(x) for x in r[4:]])
    write_atomic(d / "reactions.csv", rx + buf.getvalue().encode())
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(fam_rows)
    write_atomic(d / "families.csv", (BASE / "families.csv").read_bytes() + buf.getvalue().encode())
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(tok_rows)
    write_atomic(d / "tokens.csv", (BASE / "tokens.csv").read_bytes() + buf.getvalue().encode())
    for f in ("cores.csv", "global_features.csv"):
        shutil.copyfile(BASE / f, d / f)
    return dict(folder=str(d), n_add=len(add_rows), n_anchor_pairs=n_anchor,
                sha256={f: sha(d / f) for f in ("reactions.csv", "families.csv", "tokens.csv", "cores.csv",
                                                "global_features.csv")})


def k1_checks(ens: str, info: dict, three: pd.DataFrame) -> dict:
    from pairgnn import constants as K
    from pairgnn.channels import to_channels
    from pairgnn.data import Dataset
    d = Path(info["folder"])
    t = pd.read_csv(d / "reactions.csv").set_index("rxn_id")
    add = t.loc[three.index.intersection(t.index)]
    e = to_channels(add[list(K.LABELS)].to_numpy())
    ref = three.loc[add.index]
    diff_a = float(max(np.abs(e - ref[["strain", "inter", "solv"]].to_numpy()).max(),
                       np.abs(add["barrier"].to_numpy() - ref["barrier"].to_numpy()).max())) if len(add) else 0.0
    ds = Dataset(d, TOK_ALL)
    n_pairs = int(len(ds.pairs(ds.rxn_ids).ids))
    want = BASE_PAIRS + info["n_anchor_pairs"]
    out = dict(ens=ens, a_max_diff=diff_a, a_ok=diff_a <= TOL_3CH and len(add) == info["n_add"], b_ok=True,
               n_reactions=int(len(ds.rxn_ids)), n_pairs=n_pairs, n_pairs_want=want, c_ok=n_pairs == want)
    old = {"K2_E": SS / "data" / "primary_lammax_o1", "K2_T": SS / "data" / "swap_lammax_o1"}.get(ens)
    if old is not None:
        if old.is_dir():
            same_add, same_base = {}, {}
            for f in ("reactions.csv", "families.csv", "tokens.csv"):
                nb, ob = (BASE / f).read_bytes(), (old / f).read_bytes()
                new, prev = (d / f).read_bytes(), ob
                n_old_base = len(prev) - (len(new) - len(nb))      # same appended length if the Add rows are the same
                same_add[f] = n_old_base >= 0 and new[len(nb):] == prev[n_old_base:]
                same_base[f] = same_add[f] and nb == prev[:n_old_base]
            out.update(d_ok=all(same_add.values()), d_detail=same_add, e_base_equal_d1xs=same_base)
        else:
            out.update(d_ok=None, d_detail=f"skipped: {old} not found")
    return out


def cmd_prep() -> int:
    rel2_imports()
    import make_tables as MT
    lab = {r["job_id"]: r for r in json.load(open(D1XRES / "labels_d1x.json"))}
    Q = pd.read_csv(RES / "Q_rows.csv", dtype={"job_id": str}).set_index("job_id")
    Ap = pd.read_csv(RES / "anchors_d1x_p4.csv", comment="#", dtype=str, keep_default_na=False).set_index("job_id")
    tm_x = pd.read_csv(RES / "T_manifest_all.csv")
    tm_x = tm_x[tm_x.rxn_id >= 3000000].set_index("rxn_id", drop=False)
    three = pd.read_parquet(D1XRES / "labels_d1x_3ch.parquet").set_index("meta_rxn_id")
    tok = link_tokens(tm_x)
    final = json.loads((FINAL_DIR / "final.json").read_text())
    rep = dict(spec="docs/specs/D1XK.md (K-1)", written=time.strftime("%F %T"), rel2=REL2, tokens=tok,
               setting=final["setting"], lam0_sha256={p.name: sha(p) for p in sorted(FINAL_DIR.glob("final_seed*.pt"))},
               ensembles={}, stop=[])
    for ens, jobs in {**ensembles(), **ensembles(final=True)}.items():
        info = build_folder(ens, jobs, lab, Q, Ap, tm_x, MT)
        chk = k1_checks(ens, info, three)
        rep["ensembles"][ens] = dict(info, K1=chk)
        for k in ("a_ok", "b_ok", "c_ok", "d_ok"):
            if chk.get(k) is False:
                rep["stop"].append(f"{ens}: K-1 {k[0]} failed")
        print(json.dumps(rep["ensembles"][ens], default=str), flush=True)
    write_json(KRES / "K_prep.json", rep)
    return 3 if rep["stop"] else 0


# ------------------------------------------------------------------ train
def run_list(final: bool = False) -> list:
    n = N_SEEDS_FINAL if final else N_SEEDS_TEST
    seed0 = 20261019                                                # = pairgnn constants SEED (checked in cmd_train)
    return [dict(ens=e, m=m, seed=seed0 + m, out=SK / "models" / e / f"seed{m}")
            for e in ensembles(final) for m in range(n)]


def cmd_train(task: int, ntasks: int, final: bool) -> int:
    rel2_imports()
    import torch
    from pairgnn import constants as K
    from pairgnn.data import Dataset
    from pairgnn.training import train_final
    if K.SEED != 20261019 or list(K.FINAL_SEEDS) != [20261019 + m for m in range(5)]:
        raise SystemExit(f"STOP: rel2 seeds {K.SEED} {K.FINAL_SEEDS}")
    prep = json.loads((KRES / "K_prep.json").read_text())
    if prep["stop"]:
        raise SystemExit(f"STOP: K-1 failed: {prep['stop']}")
    if not torch.cuda.is_available():
        raise SystemExit("STOP: no GPU visible to this task")
    setting = json.loads((FINAL_DIR / "final.json").read_text())["setting"]
    runs = run_list(final)
    mine = [r for k, r in enumerate(runs) if k % ntasks == task]
    print(f"[kfold_x] task {task}/{ntasks}: {len(mine)} runs on {torch.cuda.get_device_name(0)}", flush=True)
    cache = {}
    for r in mine:
        if (r["out"] / "final_seed0.pt").is_file() and (r["out"] / "final_seed0.json").is_file():
            print(f"[kfold_x] skip {r['ens']} m {r['m']}", flush=True)
            continue
        if r["ens"] not in cache:
            cache.clear()
            cache[r["ens"]] = Dataset(SK / "data" / r["ens"], TOK_ALL)
        t0 = time.time()
        rep = train_final(cache[r["ens"]], setting, r["out"], seeds=[r["seed"]])
        print(f"[kfold_x] done {r['ens']} m {r['m']} seed {r['seed']} n_reactions {rep['n_reactions']} "
              f"n_pairs {rep['n_pairs']} {time.time() - t0:.0f} s", flush=True)
    return 0


# ------------------------------------------------------------------ predict
def predict(models: str, out: Path) -> None:
    if out.is_file():
        print(f"exists {out}", flush=True)
        return
    cmd = [sys.executable, str(PREDICT), "--models", models, "--tokens", str(TOK_ALL), "--pairs", str(PAIRS),
           "--out", str(out)]
    print("===", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"predict.py exit {r.returncode} for {models}")


def cmd_predict() -> int:
    rel2_imports()
    if not PAIRS.is_file():
        raise SystemExit(f"STOP: {PAIRS} missing (D1XK E-1)")
    for m in range(N_SEEDS_FINAL):
        predict(str(FINAL_DIR / f"final_seed{m}.pt"), SK / "pred" / "lam0" / f"seed{m}.csv")
    predict(str(FINAL_DIR / "final_seed*.pt"), SK / "pred" / "lam0" / "ens.csv")
    for ens in TEST_ENS:
        n = len(list((SK / "models" / ens).glob("seed*/final_seed0.pt")))
        if n != N_SEEDS_TEST:
            raise SystemExit(f"STOP: {ens} has {n} of {N_SEEDS_TEST} networks")
        for m in range(N_SEEDS_TEST):
            predict(str(SK / "models" / ens / f"seed{m}" / "final_seed0.pt"), SK / "pred" / ens / f"seed{m}.csv")
        predict(str(SK / "models" / ens / "seed*" / "final_seed0.pt"), SK / "pred" / ens / "ens.csv")
    rows = [dict(ens=p.parent.name, file=p.name, sha256=sha(p)) for p in sorted((SK / "pred").glob("*/*.csv"))]
    write_atomic(KRES / "K_pred.csv", pd.DataFrame(rows).to_csv(index=False))
    print(f"{len(rows)} prediction files")
    return 0


# ------------------------------------------------------------------ runs
def cmd_runs() -> int:
    prep = json.loads((KRES / "K_prep.json").read_text())
    rows = []
    for final in (False, True):
        if not (KRES / "k_sets.csv").is_file():
            break
        for r in run_list(final):
            fj, pt = r["out"] / "final.json", r["out"] / "final_seed0.pt"
            if not (fj.is_file() and pt.is_file()):
                continue
            f = json.loads(fj.read_text())
            s = f["seeds"][0]
            if int(s["seed"]) != r["seed"]:
                raise SystemExit(f"STOP: {fj} seed {s['seed']} != {r['seed']}")
            dsha = prep["ensembles"][r["ens"]]["sha256"]
            rows.append(dict(ens=r["ens"], m=r["m"], seed=r["seed"], n_reactions=f["n_reactions"], n_pairs=f["n_pairs"],
                             seconds=round(float(s["seconds"]), 1), antisymmetry_ok=bool(s["antisymmetry"]["ok"]),
                             gpu=f.get("environment", {}).get("gpu"), pt_sha256=sha(pt),
                             reactions_sha256=dsha["reactions.csv"], families_sha256=dsha["families.csv"],
                             tokens_sha256=dsha["tokens.csv"]))
    L = pd.DataFrame(rows)
    write_atomic(KRES / "K_runs.csv", L.to_csv(index=False))
    print(L.groupby("ens").size().to_string() if len(L) else "no runs")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "prep", "train", "predict", "runs"])
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    ap.add_argument("--final", action="store_true", help="train K1_all (Phase F)")
    a = ap.parse_args()
    if a.cmd == "folds":
        sys.exit(cmd_folds())
    if a.cmd == "prep":
        sys.exit(cmd_prep())
    if a.cmd == "train":
        sys.exit(cmd_train(int(os.environ.get("SLURM_ARRAY_TASK_ID", a.task)), a.ntasks, a.final))
    if a.cmd == "predict":
        sys.exit(cmd_predict())
    sys.exit(cmd_runs())
