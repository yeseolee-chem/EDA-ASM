#!/usr/bin/env python3
"""e_pred.py — D1XS Phase E 11-2/11-3 and E2 13-1/13-2: predictions of every ensemble and the runs table.

    python e_pred.py primary     # pairgnn env (GPU job): lam 0 + the primary ensembles -> $SS/pred/, $SS/runs_primary.csv
    python e_pred.py swap        # the swap ensembles -> $SS/pred/, $SS/runs_all.csv (= runs_primary + swap rows)

Each prediction is pairgnn-share pipeline/model/scripts/predict.py, unchanged:
    --models '<ensemble folder>/seed*/final_seed0.pt' (lam 0: '$PGS/pipeline/results/model_final/final_seed*.pt')
    --tokens $SS/tokens_all --pairs $SS/pairs_d1x.csv --out $SS/pred/<name>.csv
runs table (analysis, lam, rep, pred): lam 0 -> analysis both, lam 0, rep 1; an ensemble <direction>_lam<lam>_o<o> ->
analysis <direction>, lam <lam>, rep o. A prediction file that exists is not recomputed.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SS = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/surrogate")
PGS = Path("/gpfs/tmp_cpu2/yeseo1ee/d1x/g2/pairgnn-share")
PREDICT = PGS / "pipeline" / "model" / "scripts" / "predict.py"
LAM0 = PGS / "pipeline" / "results" / "model_final" / "final_seed*.pt"
PAIRS = SS / "pairs_d1x.csv"


def predict(models: str, out: Path) -> None:
    if out.is_file():
        print(f"exists {out}", flush=True)
        return
    cmd = [sys.executable, str(PREDICT), "--models", models, "--tokens", str(SS / "tokens_all"), "--pairs", str(PAIRS),
           "--out", str(out)]
    print("===", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"predict.py exit {r.returncode} for {models}")


def main(direction: str) -> int:
    A = pd.read_csv(RES / "add_sets.csv", dtype={"lam": str})
    rows = []
    if direction == "primary":
        predict(str(LAM0), SS / "pred" / "lam0.csv")
        rows.append(dict(analysis="both", lam="0", rep=1, pred=str(SS / "pred" / "lam0.csv")))
    for (lam, o), _ in A[A.direction == direction].groupby(["lam", "o"], sort=True):
        ens = f"{direction}_lam{lam}_o{o}"
        n = len(list((SS / "models" / ens).glob("seed*/final_seed0.pt")))
        if n != 5:
            raise SystemExit(f"STOP: {ens} has {n} of 5 networks")
        predict(str(SS / "models" / ens / "seed*" / "final_seed0.pt"), SS / "pred" / f"{ens}.csv")
        rows.append(dict(analysis=direction, lam=lam, rep=int(o), pred=str(SS / "pred" / f"{ens}.csv")))
    R = pd.DataFrame(rows)
    if direction == "primary":
        out = SS / "runs_primary.csv"
    else:
        R = pd.concat([pd.read_csv(SS / "runs_primary.csv", dtype={"lam": str}), R], ignore_index=True)
        out = SS / "runs_all.csv"
    R.to_csv(out, index=False)
    print(R.to_string(index=False))
    return 0


if __name__ == "__main__":
    if sys.argv[1:] not in (["primary"], ["swap"]):
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
