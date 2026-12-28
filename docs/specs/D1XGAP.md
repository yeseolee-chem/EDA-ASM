# D1XGAP — 두 방향의 차이를 직접 학습하는 마지막 모델 시험 — Claude Code 실행 지시서

**저장소:** worktree `$WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x`, 브랜치 **`d1x`**(D1XRC의 마지막 commit `b8a5f9a` 뒤). 새 브랜치를 만들지 않는다.
**이 파일:** `docs/specs/D1XGAP.md`로 commit한다.
**새 코드와 결과:** `analysis/d1x/gap/`, `analysis/d1x/gap/results/`
**scratch:** D1XEZ의 `$SE=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez` 안에 새 폴더 두 개만 더한다: `pred/gap/`, 그리고 새 모델을 쓰기로 판정될 때만 `models/TL_gap/`.
**읽기만 하는 것 (수정·삭제 금지):** 위 두 폴더를 뺀 `$SE` 전체, `analysis/d1x/`의 기존 코드와 결과(`DECISIONS.md`에 한 행을 더하는 것만 예외).
**순서:** 단계 0 점검 → 1 결정·코드 commit → 2 GPU 잡 하나 제출(세션 종료) → 3 확인·보고 commit → **멈춤**

> **배경:** 사용자 질문(2026-12-26 21:37 KST) "지금 모델에서 더 향상시킬 방법은 없나?"에 대한 마지막 시험이다. 사용자가 이 파일을 실행하라고 하면 그것이 승인이다.
> **xTB 구조 계산(D1XTF)과는 따로 돈다.** 어느 것도 상대를 기다리지 않는다. D1XTF의 잡과 파일은 건드리지 않는다.

- 7절 STOP 조건에서만 멈추고 묻는다. 버그를 찾으면 고치기 전에 보고한다.
- 저장소 `CLAUDE.md`의 HPC 규칙을 따른다. 로그인 노드에서는 제출, 조회, git, 짧은 텍스트 명령만 쓰고 python은 돌리지 않는다. 상주 프로세스는 두지 않는다. **사용자의 다른 잡은 건드리지 않는다.**
- 모든 commit은 `git push origin d1x`로 올린다. force push는 하지 않는다. 거절되면 `git pull --ff-only` 뒤 다시 push하고, fast-forward가 안 되면 STOP.

---

## 1. 무엇을, 왜

- **지금 모델이 배운 것.** 학습 쌍은 모두 "같은 방향의 반응 두 개"였다. 한 칸의 가까운 쪽과 먼 쪽을 짝지은 쌍은 하나도 없다. 그런데 주장에 쓰는 값은 바로 그 차이(가까운 쪽 장벽 − 먼 쪽 장벽)다.
- **바꾸는 것 하나.** 마지막 미세 조정에서 뽑는 쌍에 "같은 칸의 두 방향" 쌍을 더한다. 출발 네트워크, 접기, seed, epoch 20, 학습률 1e-4, 손실은 D1XEZ와 같다. 쌍의 차이를 배우는 방법은 화학 예측에서 쓰인 적이 있다(Tynes 2021).

| 뽑는 쌍 | 지금 (D1XEZ) | 이 시험 |
|---|---|---|
| 안쪽 반응과 D1 기준 반응 | 뽑는 쌍의 100 % | 80 % (안쪽 쌍 두 종류를 합쳐 고르게 뽑음) |
| 같은 안쪽 칸의 두 방향 (최대 59쌍) | 없음 | 위 80 % 안에 들어감 |
| 같은 D1 칸의 두 방향 (1,811쌍) | 없음 | 20 % |

- **한 칸의 값.** 새 방법의 차이 = ½ × (지금 방식으로 구한 차이) + ½ × (두 방향을 직접 비교해 예측한 차이). ½은 미리 정한 값이고 고르지 않는다.
- **비용.** GPU 잡 하나. 네트워크 20개, 새 모델로 정해지면 5개 더. D1XEZ에서 65개가 4시간 걸렸으므로 1.5~2시간으로 본다. DFT와 xTB는 없다.

## 2. 판정 (학습 전에 고정)

- **칸.** 두 반응물에 모두 아릴이 있고, 두 방향의 E/Z 형이 같고, 기준 반응이 모두 있는 칸 44개(골격 조합 10개). 목록의 sha256이 `rules_gap.json`에 있다.
- **값.** 답을 보지 않은 네트워크(4겹)가 낸 차이의 절대 오차 평균. 지금 방식의 값은 D1XEZ가 저장한 예측 `$SE/pred/last_1.0`에서 다시 계산한다.
- **규칙.** (새 방법의 오차 − 지금 방식의 오차)의 95 % 구간이 **모두 0보다 작을 때만** 새 네트워크 `TL_gap`을 쓴다. 구간은 골격 조합을 다시 뽑아 구한다(Field & Welsh 2007). 아니면 D1XEZ의 `TL_final`로 확정하고 모델 개선을 끝낸다.
- **한계.** 44칸으로는 오차가 10 % 줄어도 구간이 0을 지날 수 있다. 그때는 "나아졌는지 알 수 없음"이고 지금 모델을 그대로 쓴다. 이 44칸은 전에 여러 번 들여다본 칸이다.
- 채널별 값, 247행의 장벽 오차, 두 방법을 따로 쓴 값은 **보고만** 한다. 판정에 쓰지 않는다.

## 3. 단계 0–1 — 점검과 commit

**단계 0 (점검)**

```bash
export WT=/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x SE=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez
cd $WT
```

1. `git fetch origin d1x && git status --short && git rev-parse HEAD origin/d1x`. HEAD = origin/d1x, 추적 파일 변경 없음, `git merge-base --is-ancestor b8a5f9a HEAD`가 참이어야 한다. 아니면 STOP.
2. `analysis/d1x/results/DECISIONS.md`의 마지막 결정 번호 N을 읽는다(N ≥ 45). **이 지시서의 결정 번호는 D-(N+1)이다.** 표에 "D1XGAP"이 이미 있으면 STOP.
3. `analysis/d1x/gap`이나 `$SE/pred/gap`이 이미 있으면 STOP.
4. `ls $SE/pred/last_1.0/*.csv | wc -l`이 20이 아니거나 `ls $SE/models/D1_plain/seed*/final_seed0.pt | wc -l`이 5가 아니면 STOP.

**단계 1 (commit)**

1. 이 파일을 `docs/specs/D1XGAP.md`로 둔다. 10절의 파일은 손으로 옮기지 말고 아래 명령으로 꺼낸다. `sha256sum -c`가 3줄 모두 OK가 아니면 STOP.

```bash
mkdir -p analysis/d1x/gap/jobs
awk -v q='````' '/^### `analysis\/d1x\/gap\//{f=$2; gsub(/`/,"",f); on=0; next}
  index($0,q)==1{if(on){close(f); f=""; on=0} else if(f!=""){on=1; printf "" > f}; next}
  on{print > f}' docs/specs/D1XGAP.md
sha256sum -c analysis/d1x/gap/SHA256SUMS
```

2. 8절의 행을 번호만 바꿔 `DECISIONS.md` 표의 마지막 행 바로 뒤에 덧붙인다. 파일이 줄바꿈으로 끝나는지 먼저 확인한다.
3. commit `D1XGAP 1: D-<n>, rule and code (before any training)` → push.

## 4. 단계 2 — 제출

```bash
sbatch -p gpu3,gpu4,gpu5 --gres=gpu:1 analysis/d1x/gap/jobs/gap.slurm
```

- 잡 번호를 사용자에게 알리고 **세션을 끝낸다.** 기다리거나 되풀이해 조회하지 않는다.
- 끝난 네트워크의 예측은 남으므로, 시간 제한으로 끊기면 같은 명령을 다시 낸다.
- 자리가 없으면(`squeue -u $USER -r -h | wc -l`이 20) 제출하지 말고 사용자에게 알린다.

## 5. 단계 3 — 확인과 보고

1. `ls -t $SE/logs/d1gap_*.out | head -1 | xargs tail -80`. 마지막 줄이 `GAP OK`여야 한다.
2. 보고서 `results/REPORT_D1XGAP.md`(한국어, 한 쪽)를 쓴다. `G_verdict.json`의 값을 그대로 옮긴다: 새 방법과 지금 방식의 오차, 차이와 95 % 구간, `adopted`, `networks_to_use`, 같은 쪽을 고른 칸 수, 채널별 값, 247행의 장벽 오차.
3. commit `D1XGAP 2: verdict` → push. **여기서 멈춘다.** 표의 예측은 다른 지시서로 한다.

## 6. 시험한 것과 처음 돌리는 것

| 시험한 것 (클러스터 밖) | 클러스터에서 처음 도는 것 |
|---|---|
| 가짜 토큰으로 전체를 끝까지 돌림: 쌍 고르기, 4겹 학습, 두 방향을 직접 예측한 값의 부호, 저장된 예측과의 대조, 두 가지 판정(쓴다 / 안 쓴다), 최종 네트워크 | 실제 토큰과 GPU에서의 학습 |
| 접기 폴더의 반응 수와 쌍 수가 `L_final.json`의 값과 같음. 44칸의 목록은 저장소의 파일만으로 다시 만듦 | |

## 7. STOP 조건

| 시점 | 조건 |
|---|---|
| 0 | HEAD ≠ origin/d1x, 추적 파일 변경, `b8a5f9a`의 후손이 아님, 마지막 결정 번호 < 45, "D1XGAP"이 이미 있음, 폴더가 이미 있음, D1XEZ의 예측이나 네트워크가 없음 |
| 1 | 10절 파일의 sha256 불일치 |
| 2–3 | `GAP OK`로 끝나지 않음(등록한 44칸과 다름, 저장된 예측이 `L_final_rows.csv`와 맞지 않음, 손실이 유한하지 않음 등) |
| 언제든 | 판정 규칙, 섞는 비율, epoch를 바꾸고 싶어짐. 다른 설정을 하나 더 돌리고 싶어짐. 기존 파일을 고쳐야 함. 사용자의 다른 잡을 건드려야 함 |

STOP하면 무엇이 어긋났는지, 파일과 줄, 선택지를 적어 보고하고 기다린다.

## 8. DECISIONS.md에 덧붙일 줄

`D-<n>`은 단계 0에서 정한 번호로 바꾼다.

| # | 상황 | 결정 |
|---|---|---|
| D-<n> | 사용자 질문(2026-12-26 21:37 KST): "지금 모델에서 더 향상시킬 방법은 없나?" 학습 쌍에 한 칸의 두 방향을 짝지은 것이 없었다. 실행 지시서 `docs/specs/D1XGAP.md`. | (1) **바꾸는 것 하나.** D1XEZ의 마지막 미세 조정에 같은 칸의 두 방향 쌍을 더한다(안쪽 쌍 80 %, D1의 두 방향 쌍 20 %). 다른 설정은 그대로다. (2) **판정(학습 전 고정).** 두 아릴 칸 44개에서 가까운 쪽 − 먼 쪽 장벽 차이의 오차. 새 방법 − 지금 방식의 95 % 구간이 모두 0보다 작을 때만 `TL_gap`을 쓰고, 아니면 `TL_final`로 확정한다. (3) **마지막 시험.** 다른 설정을 더 돌리지 않는다. 표의 모든 예측은 확정된 모델 하나에서 낸다. |

## 9. 참고문헌 (DOI는 OpenAlex에서 확인)

- Tynes, M. et al. Pairwise difference regression: a machine learning meta-algorithm for improved prediction and uncertainty quantification in chemical search. *J. Chem. Inf. Model.* **61**, 3846–3857 (2021). https://doi.org/10.1021/acs.jcim.1c00670
- Field, C. A. & Welsh, A. H. Bootstrapping clustered data. *J. R. Stat. Soc. B* **69**, 369–390 (2007). https://doi.org/10.1111/j.1467-9868.2007.00593.x

## 10. 파일 (3절의 명령으로 꺼낸다)

### `analysis/d1x/gap/SHA256SUMS`

````text
35a1cb4f64e424d7680358f9efc8d06eef62fd57bf181692a58252f916495eb2  analysis/d1x/gap/rules_gap.json
930d684e28c9d8d5a71ea9c74939c9866abdf74a3099a608aa5275ce357da658  analysis/d1x/gap/gap_run.py
e827af62fccf4e3d60a829e7ef40639621248181afcf48549123164c550e7a2b  analysis/d1x/gap/jobs/gap.slurm
````

### `analysis/d1x/gap/rules_gap.json`

````json
{
 "spec": "docs/specs/D1XGAP.md",
 "cores": [
  "azide/A",
  "azide/B",
  "carbonyl ylide/B",
  "nitrile oxide/A",
  "nitrile oxide/B",
  "nitrile oxide/C",
  "nitrile oxide/D",
  "nitrone/A",
  "nitrone/C",
  "nitrone/D"
 ],
 "n_cells": 44,
 "cells_sha256": "2bf2c6a90aa70d5df65ae6b7a7630b85dafbac6b6cfbd51138e5cf6047d5c4fb",
 "folds": [
  "E1",
  "E2",
  "T1",
  "T2"
 ],
 "seeds": 5,
 "epochs": 20,
 "eta": 0.0001,
 "share_interior": 0.8,
 "weight_direct": 0.5,
 "adopt": "upper end of the 95 % interval of MAE(new) - MAE(old) of the barrier difference near - far below 0; combinations resampled (v2_judge.interval)"
}
````

### `analysis/d1x/gap/gap_run.py`

````python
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
````

### `analysis/d1x/gap/jobs/gap.slurm`

````bash
#!/bin/bash
#SBATCH --job-name=d1gap
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez/logs/%x_%j.out
# analysis/d1x/gap/jobs/gap.slurm - docs/specs/D1XGAP.md: gap_run.py train in the pairgnn environment (block of ez/jobs/train.slurm)
# Finished networks are kept: submit again after a wall.
#   sbatch -p gpu3,gpu4,gpu5 --gres=gpu:1 analysis/d1x/gap/jobs/gap.slurm
set -uo pipefail
WT=${WT:-/gpfs/home1/yeseo1ee/projects/eda-asm-prediction-d1x}
PY=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/pairgnn/bin/python
export D1XEZ_SCRATCH=/gpfs/tmp_cpu2/yeseo1ee/d1x/ez PAIRGNN_TOKENS=/gpfs/tmp_cpu2/yeseo1ee/pgshare_env/tokens
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host $(hostname) job ${SLURM_JOB_ID:-?} HEAD $(git -C "$WT" rev-parse HEAD) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date)"
cd "$WT" || exit 2
"$PY" analysis/d1x/gap/gap_run.py train; rc=$?
[ $rc -eq 0 ] || { echo "STOP: rc $rc"; exit $rc; }
echo "GAP OK $(date)"
````
