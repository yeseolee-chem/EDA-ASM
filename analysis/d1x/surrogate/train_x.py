#!/usr/bin/env python3
"""train_x.py — D1XS Phase L / S (docs/specs/D1XS.md 10, 12): data folders, L-1 checks, ensemble training, run table.

    python train_x.py prep  --direction primary|swap                 # pairgnn env, CPU: tokens_all + data folders + L-1
    python train_x.py train --direction D --task i --ntasks n        # pairgnn env, GPU: share i of the (lam, o, m) runs
    python train_x.py runs                                           # results/L_runs.csv over every finished run

Data folder $SS/data/<direction>_lam<lam>_o<o>/ (spec 10):
  reactions.csv        $PGS/pipeline/model/data/reactions.csv (bytes) + one row per Add row: rxn_id = meta_rxn_id,
                       job_id, core = <dipole>/<skeleton>, fold = cores.csv fold of that core, the ten labels of
                       labels_d1x.json by make_tables.LABEL_SOURCE (no other column)
  families.csv         the 182 families (bytes) + x:<meta_rxn_id>:XH = {i, rxn_XH(i)} and x:<meta_rxn_id>:HY = {i, rxn_HY(i)}
                       for the axis anchors left after P-4 (results/anchors_d1x_p4.csv); no interior-interior family
  cores.csv, global_features.csv   copied; tokens.csv = the rows (bytes) + Add rows (rxn_id, n_atoms, sha256 of
                       results/T_manifest_all.csv)
Tokens $SS/tokens_all/<rxn_id>.npz: symlinks to $PGTOK (D1, sha256 checked once against
$PGS/upstream_data/dataset/T_manifest.csv) and to the D1X token files ($XG/fu2/tokens, $XG/add1/fu2/tokens).
L-1 (STOP on any): (a) pairgnn.channels.to_channels of the Add rows vs labels_d1x_3ch.parquet, max |diff| <= 1e-9;
(b) pairgnn.data.Dataset(data_dir, tokens_all) opens; (c) pairs = 277,182 + number of P-4 axis anchors of the Add rows.
Training: pairgnn.training.train_final(Dataset, setting of $PGS/pipeline/results/model_final/final.json, out_dir,
seeds=[s]) once per seed, s = 20261216 + 100 o + m (m = 0..4), out_dir $SS/models/<ens>/seed<m>/ (final_seed0.pt / .json;
skipped when both exist). Loss, pair sampling, standardisation, learning rate: unchanged (train_final).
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
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
D1XRES = HERE.parent / "results"
SS = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate")
XG = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/g2")
PGS = XG / "pairgnn-share"
PGTOK = Path(os.environ.get("PAIRGNN_TOKENS", "/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens"))
BASE = PGS / "pipeline" / "model" / "data"
FINAL_JSON = PGS / "pipeline" / "results" / "model_final" / "final.json"
sys.path.insert(0, str(PGS / "pipeline" / "model"))
sys.path.insert(0, str(PGS / "pipeline" / "tables"))
TOK_ALL = SS / "tokens_all"
SEED0, N_SEEDS = 20261216, 5
BASE_PAIRS = 277182
TOL_3CH = 1e-9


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


def ensembles(direction: str):
    A = pd.read_csv(RES / "add_sets.csv", dtype={"lam": str, "job_id": str})
    A = A[A.direction == direction]
    out = {}
    for (lam, o), g in A.groupby(["lam", "o"], sort=True):
        out[f"{direction}_lam{lam}_o{o}"] = dict(direction=direction, lam=lam, o=int(o), jobs=sorted(g.job_id))
    return out


def link_tokens(tm_x: pd.DataFrame) -> dict:
    TOK_ALL.mkdir(parents=True, exist_ok=True)
    d1 = pd.read_csv(PGS / "upstream_data" / "dataset" / "T_manifest.csv")
    bad = [int(r.rxn_id) for r in d1.itertuples() if sha(PGTOK / f"{int(r.rxn_id)}.npz") != r.sha256]
    if bad:
        raise SystemExit(f"STOP: {len(bad)} D1 token files differ from the pairgnn-share T_manifest: {bad[:10]}")
    srcs = {int(r): PGTOK / f"{int(r)}.npz" for r in d1.rxn_id}
    for r in tm_x.rxn_id:
        p = next((q for q in (XG / "fu2" / "tokens" / f"{int(r)}.npz", XG / "add1" / "fu2" / "tokens" / f"{int(r)}.npz")
                  if q.is_file()), None)
        if p is None:
            raise SystemExit(f"STOP: no token file for D1X {r}")
        srcs[int(r)] = p
    for r, p in srcs.items():
        dst = TOK_ALL / f"{r}.npz"
        if dst.is_symlink():
            if os.readlink(dst) != str(p):
                raise SystemExit(f"STOP: {dst} -> {os.readlink(dst)} != {p}")
            continue
        os.symlink(str(p), str(dst))
    return dict(n_d1=len(d1), n_d1x=len(tm_x), d1_sha256_checked=True, folder=str(TOK_ALL))


def build_folder(ens: str, spec: dict, lab: dict, Q: pd.DataFrame, Ap: pd.DataFrame, tm_x: pd.DataFrame, MT) -> dict:
    d = SS / "data" / ens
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
    for j in spec["jobs"]:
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


def l1(ens: str, info: dict, three: pd.DataFrame) -> dict:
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
    return dict(ens=ens, a_max_diff=diff_a, a_ok=diff_a <= TOL_3CH and len(add) == info["n_add"], b_ok=True,
                n_reactions=int(len(ds.rxn_ids)), n_pairs=n_pairs, n_pairs_want=want, c_ok=n_pairs == want)


def cmd_prep(direction: str) -> int:
    import make_tables as MT
    lab = {r["job_id"]: r for r in json.load(open(D1XRES / "labels_d1x.json"))}
    Q = pd.read_csv(RES / "Q_rows.csv").set_index("job_id")
    Ap = pd.read_csv(RES / "anchors_d1x_p4.csv", comment="#", dtype=str, keep_default_na=False).set_index("job_id")
    tm_x = pd.read_csv(RES / "T_manifest_all.csv")
    tm_x = tm_x[tm_x.rxn_id >= 3000000].set_index("rxn_id", drop=False)
    three = pd.read_parquet(D1XRES / "labels_d1x_3ch.parquet").set_index("meta_rxn_id")
    tok = link_tokens(tm_x)
    rep = dict(spec="docs/specs/D1XS.md 10 (L-1)", written=time.strftime("%F %T"), direction=direction, tokens=tok,
               ensembles={}, stop=[])
    for ens, spec in ensembles(direction).items():
        info = build_folder(ens, spec, lab, Q, Ap, tm_x, MT)
        chk = l1(ens, info, three)
        rep["ensembles"][ens] = dict(info, L1=chk)
        for k in ("a_ok", "b_ok", "c_ok"):
            if not chk[k]:
                rep["stop"].append(f"{ens}: L-1 {k[0]} failed")
        print(json.dumps(rep["ensembles"][ens], default=str), flush=True)
    out = RES / f"L_prep_{direction}.json"
    write_atomic(out, json.dumps(rep, indent=1, default=str) + "\n")
    return 3 if rep["stop"] else 0


def run_list(direction: str):
    runs = []
    for ens, spec in ensembles(direction).items():
        for m in range(N_SEEDS):
            runs.append(dict(ens=ens, direction=direction, lam=spec["lam"], o=spec["o"], m=m,
                             seed=SEED0 + 100 * spec["o"] + m, out=SS / "models" / ens / f"seed{m}"))
    return runs


def cmd_train(direction: str, task: int, ntasks: int) -> int:
    import torch
    from pairgnn.data import Dataset
    from pairgnn.training import train_final
    prep = json.loads((RES / f"L_prep_{direction}.json").read_text())
    if prep["stop"]:
        raise SystemExit(f"STOP: L-1 failed: {prep['stop']}")
    setting = json.loads(FINAL_JSON.read_text())["setting"]
    runs = run_list(direction)
    order = sorted({r["ens"] for r in runs})
    mine = [r for r in runs if order.index(r["ens"]) % ntasks == task]       # whole ensembles per task
    print(f"[train_x] {direction} task {task}/{ntasks}: {len(mine)} runs, cuda {torch.cuda.is_available()} "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}", flush=True)
    cache = {}
    for r in mine:
        if (r["out"] / "final_seed0.pt").is_file() and (r["out"] / "final_seed0.json").is_file():
            print(f"[train_x] skip {r['ens']} m {r['m']}", flush=True)
            continue
        if r["ens"] not in cache:
            cache.clear()
            cache[r["ens"]] = Dataset(SS / "data" / r["ens"], TOK_ALL)
        t0 = time.time()
        rep = train_final(cache[r["ens"]], setting, r["out"], seeds=[r["seed"]])
        print(f"[train_x] done {r['ens']} m {r['m']} seed {r['seed']} n_reactions {rep['n_reactions']} "
              f"n_pairs {rep['n_pairs']} {time.time() - t0:.0f} s", flush=True)
    return 0


def cmd_runs() -> int:
    rows = []
    for direction in ("primary", "swap"):
        if not (RES / f"L_prep_{direction}.json").is_file():
            continue
        prep = json.loads((RES / f"L_prep_{direction}.json").read_text())
        for r in run_list(direction):
            fj, pt = r["out"] / "final.json", r["out"] / "final_seed0.pt"
            if not (fj.is_file() and pt.is_file()):
                continue
            f = json.loads(fj.read_text())
            s = f["seeds"][0]
            if int(s["seed"]) != r["seed"]:
                raise SystemExit(f"STOP: {fj} seed {s['seed']} != {r['seed']}")
            dsha = prep["ensembles"][r["ens"]]["sha256"]
            rows.append(dict(direction=direction, lam=r["lam"], o=r["o"], m=r["m"], seed=r["seed"],
                             n_reactions=f["n_reactions"], n_pairs=f["n_pairs"], seconds=round(float(s["seconds"]), 1),
                             antisymmetry_ok=bool(s["antisymmetry"]["ok"]), pt_sha256=sha(pt),
                             reactions_sha256=dsha["reactions.csv"], families_sha256=dsha["families.csv"],
                             tokens_sha256=dsha["tokens.csv"]))
    L = pd.DataFrame(rows)
    write_atomic(RES / "L_runs.csv", L.to_csv(index=False))
    print(L.groupby(["direction", "lam", "o"]).size().to_string() if len(L) else "no runs")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "runs"])
    ap.add_argument("--direction", default="primary", choices=["primary", "swap"])
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--ntasks", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "prep":
        sys.exit(cmd_prep(a.direction))
    if a.cmd == "train":
        sys.exit(cmd_train(a.direction, int(os.environ.get("SLURM_ARRAY_TASK_ID", a.task)), a.ntasks))
    sys.exit(cmd_runs())
