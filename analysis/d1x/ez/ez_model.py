#!/usr/bin/env python3
"""ez_model.py - D1XEZ (docs/specs/D1XEZ.md 5, 7): training with the corrected structures, with and without contact edges.

    python ez_model.py folders   # pairgnn env, CPU: $SE/tokens, data folders, checks
    python ez_model.py first     # pairgnn env, GPU: base and fold networks of both arms, choice, final TL, the 105 predictions
    python ez_model.py last      # pairgnn env, GPU, after the score is committed: one retraining with the new rows

Arms: plain = the PairGNN of pairgnn-share rel2, unchanged; contact = the same network whose layers also pass messages
between atoms of the two reactants that are not bonded and lie within 4 A, the range of the model's own distance basis
(constants.RBF_MAX_ANGSTROM), with weights of their own.
Training = rel2 and D1XT: base network m on D1 (6 layers x 64, 97 epochs, seed 20261019 + m), then 20 epochs on D1 + interior
rows (learning rate 1e-4, 20 % interior pairs: the cell that D1XT chose in all four folds). Finished networks are kept, so the
same job can be submitted again.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ez_run as R  # noqa: E402
import kfold_x as KX  # noqa: E402
import transfer_x as TX  # noqa: E402

KX.rel2_imports()                                                   # stops unless the clone is the registered commit
import make_tables as MT  # noqa: E402
import torch  # noqa: E402
from pairgnn import constants as K  # noqa: E402
from pairgnn import model as PM  # noqa: E402
from pairgnn import training as T  # noqa: E402
from pairgnn.data import Dataset, Reactions  # noqa: E402
from torch import nn  # noqa: E402

RES, SE, J, CH, CH3 = R.RES, R.SE, R.J, R.CH, R.CH3
OLD_TOKENS, TOKENS, DATA, NETS = KX.TOK_ALL, SE / "tokens", SE / "data", SE / "models"
ARMS, SEEDS = ("plain", "contact"), range(5)
CELL = dict(c=6, eta=1e-4, epochs=20, rho=0.2)                      # D1XT T_choice.json, outer (checked in cmd_first)
RHOS = (0.2, 0.5, 1.0)                                              # interior share of the pairs, for the last retraining
FRAG_B = len(K.ELEMENTS) + K.FLAG_COLUMNS.index("frag_B")
TOL_REPRO = 1e-3                                                    # kcal/mol


# ------------------------------------------------------------------ the two networks
class ContactLayer(PM.MessagePassing):
    """MessagePassing with a second sum over the contact pairs: h' = LN(h + MLP_u([h || m_bond + m_contact]))"""

    def __init__(self, width, dropout=K.DROPOUT):
        super().__init__(width, dropout)
        self.contact = PM.MessagePassing(width, dropout)
        del self.contact.update, self.contact.norm                  # only its message is used

    @staticmethod
    def message(layer, h, xi_basis, pairs):
        pre = layer.w_h(h).unsqueeze(1) + layer.w_e(layer.bond_distance(xi_basis))
        return (layer.w_o(pre) * pairs.unsqueeze(-1).to(h.dtype)).sum(2)

    def forward(self, h, d, bonded, contact):
        xi = PM.radial_basis(d)
        m = self.message(self, h, xi, bonded) + self.message(self.contact, h, xi, contact)
        return self.norm(h + self.update(torch.cat([h, m], -1)))


class ContactPairGNN(PM.PairGNN):
    def __init__(self, n_layers, width, **kw):
        super().__init__(n_layers, width, **kw)
        self.layers = nn.ModuleList([ContactLayer(width) for _ in range(n_layers)])

    def encode(self, batch):
        """PairGNN.encode with the contact pairs handed to every layer"""
        mask = batch["mask"]
        real = mask.unsqueeze(2) & mask.unsqueeze(1)
        bonded = batch["bonds"] & real
        d = PM.distances(batch["positions"])
        side = batch["atom_features"][..., FRAG_B] > 0.5
        contact = real & ~bonded & (side.unsqueeze(2) != side.unsqueeze(1)) & (d <= K.RBF_MAX_ANGSTROM)
        h = self.init(batch["atom_features"])
        for layer in self.layers:
            h = layer(h, d, bonded, contact)
        w = mask.unsqueeze(-1).to(h.dtype)
        scores = self.attention(h).squeeze(-1).masked_fill(~mask, K.ATTENTION_MASK)
        alpha = torch.softmax(scores, dim=1) * mask.to(h.dtype)
        return torch.cat([(h * w).sum(1), (alpha.unsqueeze(-1) * h).sum(1), self.global_linear(batch["global_features"])], -1)


def use(arm):
    """the class that fit and load_model of pairgnn.training build"""
    T.PairGNN = ContactPairGNN if arm == "contact" else PM.PairGNN


# ------------------------------------------------------------------ rows and data folders
def interior(with_v2=False):
    """same-form interior rows with a token and at least one reference; index job_id. A reference on the other side of the ring stays:
    the token shows its side, and both labels of the pair have the same zero"""
    F = pd.read_csv(RES / "forms.csv", keep_default_na=False).set_index("job_id")
    gone = set(F[F.result == "failed"].rxn_id) | R.unknown_zero()
    V = R.anchors_v1()[["meta_rxn_id", "core", "rxn_XH", "rxn_HY"]].copy()
    V = V[V.index.isin(F.index[(F.set == "v1") & (F.result != "failed")])]
    V["fold"], V["set"] = pd.read_csv(TX.KRES / "folds.csv").set_index("job_id").fold.loc[V.index], "v1"
    if with_v2:
        S = R.scored_rows()
        ok = set(S[S.same_form & S.NA_barrier.notna()].job_id) & set(F.index[(F.set == "v2") & (F.result != "failed")])
        N = pd.read_csv(R.V2 / "rows_v2.csv", dtype=str).set_index("job_id")
        N = N[N.index.isin(ok)]
        N["fold"] = pd.read_csv(TX.KRES / "folds.csv").set_index("job_id").fold.loc[N.v1_job_id].to_numpy()    # a cell in one fold
        N["meta_rxn_id"], N["core"], N["set"] = F.rxn_id.loc[N.index].astype(str), N.dipole + "/" + N.skeleton, "v2"
        V = pd.concat([V, N[V.columns]])
    for a in ("rxn_XH", "rxn_HY"):
        V[a] = V[a].where(~V[a].isin({str(g) for g in gone}), "")   # a reference whose structure could not be rebuilt
    V["meta_rxn_id"] = V.meta_rxn_id.astype(int)
    V["evaluated"] = (V.rxn_XH != "") & (V.rxn_HY != "")
    return V[(V.rxn_XH != "") | (V.rxn_HY != "")]


def labels(with_v2=False):
    """the interior labels, azomethine ylides measured from the reactant of their own form"""
    f = [R.D1X / "results", *([R.V2RES] if with_v2 else [])]
    lab = {r["job_id"]: r for d in f for r in json.loads((d / "labels_d1x.json").read_text())}
    three, z = pd.concat([pd.read_parquet(d / "labels_d1x_3ch.parquet") for d in f]), pd.concat([R.label_facts(d).zero_shift for d in f])
    for j, v in z[z != 0].items():
        lab[j] = dict(lab[j], d1_kcal=lab[j]["d1_kcal"] - v, barrier_kcal=lab[j]["barrier_kcal"] - v)
    for c in R.SHIFTED:
        three[c] = three[c] - three.job_id.map(z)
    return lab, three.set_index("meta_rxn_id")


def token_table():
    """n_atoms and sha256 of the interior tokens: D1XG2, replaced by the rebuilt ones"""
    A, N = pd.read_csv(TX.RES / "T_manifest_all.csv"), pd.read_csv(RES / "fu2_lf" / "T_manifest.csv")
    A = pd.concat([A[(A.rxn_id >= R.ID3) & ~A.rxn_id.isin(N.rxn_id)], N])
    return A.set_index("rxn_id", drop=False)


def build(name, jobs, V, with_v2=False):
    """D1XK's own folder builder and checks, pointed at the corrected D1 tables and tokens"""
    lab, three = labels(with_v2)
    KX.SK, KX.BASE, KX.TOK_ALL = SE, DATA / "D1", TOKENS
    KX.BASE_PAIRS = json.loads((RES / "M_folders.json").read_text())["n_pairs_D1"]
    info = KX.build_folder(name, sorted(jobs), lab, V, V, token_table(), MT)
    chk = KX.k1_checks(name, info, three)
    if not (chk["a_ok"] and chk["b_ok"] and chk["c_ok"]):
        R.stop(f"data folder {name}: {chk}")
    return dict(n_add=info["n_add"], n_reactions=chk["n_reactions"], n_pairs=chk["n_pairs"])


def atoms(k):
    """element, side and place in the reaction of every atom; the two ends of a reactant are not told apart, because the token
    numbers them by the shorter forming bond"""
    b = k["bin"]
    return np.column_stack([k["Z"], b[:, 0], b[:, 2], b[:, [1, 3]].max(1), b[:, [4, 5]].max(1)])


def cmd_folders():
    F = pd.read_csv(RES / "forms.csv", keep_default_na=False)
    new = pd.read_csv(RES / "fu2_lf" / "T_manifest.csv").set_index("rxn_id")
    need = set(F[(F.result == "rebuilt") | ((F.set == "v2") & (F.result == "kept"))].rxn_id)
    lost = need - set(new.index)                                    # a structure whose token was refused counts as failed
    F.loc[F.rxn_id.isin(lost), "result"] = "failed"
    R.write_csv(RES / "forms.csv", F)
    gone, made, zero = set(F[F.result == "failed"].rxn_id) | R.unknown_zero(), set(F[F.result == "rebuilt"].rxn_id), R.d1_fix().zero_shift
    if set(new.index) - need:
        R.stop("tokens of rows that are not in forms.csv")
    TOKENS.mkdir(parents=True, exist_ok=True)
    old = sorted(int(p.stem) for p in OLD_TOKENS.glob("*.npz"))
    for r in sorted((set(old) | set(new.index)) - gone):
        src = R.ROOT / "fu2" / "tokens" / f"{r}.npz" if r in new.index else OLD_TOKENS / f"{r}.npz"
        if r in new.index:
            if J.C.sha256(src) != new.sha256[r]:
                R.stop(f"{src} differs from T_manifest.csv")
            if r in made and (OLD_TOKENS / src.name).exists():      # the same molecule in the same atom order
                if not np.array_equal(*(atoms(np.load(p / src.name)) for p in (OLD_TOKENS, src.parent))):
                    R.stop(f"atoms of the rebuilt token {r} differ from the earlier token")
        R.link(TOKENS / src.name, src)
    base = R.BASE
    for f, col in (("reactions.csv", 0), ("tokens.csv", 0), ("families.csv", -1)):
        head, *lines = (base / f).read_text().splitlines()
        rid = lambda s: int(s.split(",")[col])  # noqa: E731,B023
        lines = [s for s in lines if rid(s) not in gone]
        if f == "reactions.csv":                                    # d1 = distortion of the dipole, the strain part that holds its reactant
            at = [head.split(",").index(c) for c in ("d1", "barrier")]
            lines = [",".join(repr(float(v) - float(zero[rid(s)])) if k in at else v for k, v in enumerate(s.split(","))) if zero.get(rid(s), 0) else s for s in lines]
        if f == "tokens.csv":
            lines = [f"{rid(s)},{new.n_atoms[rid(s)]},{new.sha256[rid(s)]}" if rid(s) in made else s for s in lines]
        KX.write_atomic(DATA / "D1" / f, "\n".join([head, *lines]) + "\n")
    for f in ("cores.csv", "global_features.csv"):
        KX.write_atomic(DATA / "D1" / f, (base / f).read_bytes())
    ds = Dataset(DATA / "D1", TOKENS)
    have = pd.read_csv(DATA / "D1" / "reactions.csv").set_index("rxn_id")
    orig = pd.read_csv(base / "reactions.csv").set_index("rxn_id").loc[have.index]
    want = zero.reindex(have.index).fillna(0.0)                     # the shift that the rewrite above had to take off d1 and barrier
    if max(float((orig[c] - have[c] - want).abs().max()) for c in ("d1", "barrier")) > 1e-9:
        R.stop("the zero shift written into reactions.csv differs from d1_fix.csv")
    gap = (have.barrier - R.d1_table().barrier.loc[have.index]).abs()   # rel2 table against P_reactions.csv (v2_judge.d1_table): 13 rows
    out = dict(at=time.strftime("%F %T"), dropped=sorted(int(g) for g in gone), n_rebuilt=len(made), n_zero_repaired=int((zero > 0).sum()), n_reactions_D1=len(ds.rxn_ids),
               n_pairs_D1=len(ds.pairs(ds.rxn_ids)), table_gap_rows=int((gap > 1e-9).sum()), table_gap_max=float(gap.max()))   # differed before any repair (D-42)
    J.C.write_json(RES / "M_folders.json", out)
    V = interior()
    for f in KX.FOLDS:
        out[f"K4_{f}"] = dict(build(f"K4_{f}", V.index[V.fold != f], V), n_eval=int(((V.fold == f) & V.evaluated).sum()))
    out["K1"] = build("K1", V.index, V)
    J.C.write_json(RES / "M_folders.json", out)
    print(json.dumps(out))


# ------------------------------------------------------------------ training and prediction
def base_net(arm, m):
    """rel2's own final training on the corrected D1"""
    out = NETS / f"D1_{arm}" / f"seed{m}"
    if not (out / "final.json").is_file():
        use(arm)
        T.train_final(dataset("D1"), TX.setting(), out, seeds=[K.SEED + m], log_every=20)
        print(f"[ez] {out} done", flush=True)
    return out / "final_seed0.pt"


_ds = {}


def dataset(name):
    if name not in _ds:
        _ds.clear()
        _ds[name] = Dataset(DATA / name, TOKENS)
    return _ds[name]


def tune(arm, m, folder, rho):
    use(arm)
    return TX.fine_tune(dataset(folder), base_net(arm, m), K.SEED + m, CELL["epochs"], rho, CELL["eta"], log_every=0)


def tl_net(arm, m, folder, rho, name):
    out = NETS / name / f"seed{m}"
    if not (out / "final.json").is_file():
        fitted, rec = tune(arm, m, folder, rho)
        TX.save_net(out, fitted, K.SEED + m, dict(arm=arm, rho=rho, eta=CELL["eta"], start=f"D1_{arm}/seed{m}"), rec, dataset(folder))
        print(f"[ez] {out} done", flush=True)
    return out / "final_seed0.pt"


def pairs_of(V):
    """(row, reference) pairs of interior rows"""
    P = pd.concat([pd.DataFrame(dict(job_id=V.index, i_rxn=V.meta_rxn_id.astype(int), j_rxn=V[a])) for a in ("rxn_XH", "rxn_HY")])
    P = P[P.j_rxn.astype(str) != ""]
    return P.assign(j_rxn=P.j_rxn.astype(int)).reset_index(drop=True)


def run_net(model, scaler, P, tokens):
    rx = Reactions(set(P.i_rxn) | set(P.j_rxn), tokens)
    y = PM.predict(model, scaler.target_scale, scaler.tensors(rx, T.DEVICE), [rx.row_of[i] for i in P.i_rxn], [rx.row_of[j] for j in P.j_rxn])
    return P.assign(**{c: y[:, k] for k, c in enumerate(CH)})


def estimate(P):
    """e_c = 1/2 sum over the two references j of (E_c(j) + y_c(r - j)); barrier = sum of the three channels"""
    D1 = R.d1_table()
    Q = P.assign(**{c: P[c].to_numpy() + D1.loc[P.j_rxn, c].to_numpy() for c in CH3})
    E = Q.groupby("job_id")[list(CH3)].mean()
    return E.assign(barrier=E.sum(axis=1))


def fold_predictions(arm, rho, V, prefix, where):
    """held-out estimate of every row with two references: mean of the five networks trained without its fold"""
    ev, out = V[V.evaluated], []
    for f in KX.FOLDS:
        P = pairs_of(ev[ev.fold == f])
        for m in SEEDS:
            csv = where / f"{f}_seed{m}.csv"
            if not csv.is_file():
                fitted, _ = tune(arm, m, f"{prefix}_{f}", rho)
                R.write_csv(csv, run_net(fitted.model, fitted.scaler, P, TOKENS))
                print(f"[ez] {csv} done {fitted.seconds:.0f} s", flush=True)
            out.append(estimate(pd.read_csv(csv)).assign(m=m))
    return pd.concat(out).groupby("job_id")[list(CH)].mean().loc[ev.index]


def truth(V, with_v2=False):
    return labels(with_v2)[1].loc[V.meta_rxn_id, list(CH)].set_axis(V.index)


def cmd_first():
    c = json.loads((TX.TRES / "T_choice.json").read_text())["outer"]
    if any({k: c[f][k] for k in CELL} != CELL for f in KX.FOLDS):
        R.stop(f"D1XT choices {c} != {CELL}")
    TX.check_gpu()
    use("plain")
    reproduce(R.old_networks())
    V = interior()
    ev = V[V.evaluated]
    est = {a: fold_predictions(a, CELL["rho"], V, "K4", SE / "pred" / a) for a in ARMS}
    y = truth(ev)
    old = pd.read_csv(TX.TRES / "per_reaction.csv").set_index("job_id").loc[ev.index]
    W = pd.DataFrame(dict(core=ev.core, fold=ev.fold, y_barrier=y.barrier, before=old.F_est_barrier))
    out = dict(spec="docs/specs/D1XEZ.md 5", n=len(ev), channels={}, note="held-out rows; before = D1XT (F), the same rows")
    ae = {}
    for ch in CH:
        ae[ch] = dict(before=old[f"F_ae_{ch}"], **{a: (est[a][ch] - y[ch]).abs() for a in ARMS})
        out["channels"][ch] = {k: float(v.mean()) for k, v in ae[ch].items()}
    for a in ARMS:
        W[a] = est[a].barrier

    def diff(a, b, ch="barrier"):
        g = (ae[ch][a] - ae[ch][b]).groupby(ev.core)
        return J.interval(g.sum(), g.size())
    out["plain_minus_before"], out["contact_minus_plain"] = ({c_: diff(*p, c_) for c_ in CH} for p in (("plain", "before"), ("contact", "plain")))
    mae = out["channels"]["barrier"]
    out["chosen"] = arm = "contact" if mae["contact"] < mae["plain"] else "plain"
    J.C.write_json(RES / "M_compare.json", out)
    R.write_csv(RES / "M_compare_rows.csv", W.reset_index())
    print(json.dumps(out, indent=1), flush=True)
    nets = {"TL": [tl_net(arm, m, "K1", CELL["rho"], "TL") for m in SEEDS], "D1": [base_net(arm, m) for m in SEEDS]}
    predict_new(arm, nets)


def reproduce(old):
    """the stored v1 predictions of the earlier networks, from the earlier tokens"""
    P = pd.read_csv(KX.PAIRS)
    worst = {}
    for s, folder in (("TL_old", R.ST / "pred" / "TL"), ("rel2", R.ST / "pred" / "lam0")):
        for m, f in enumerate(old[s]):
            q = run_net(*T.load_model(f, T.DEVICE)[:2], P[["i_rxn", "j_rxn"]], OLD_TOKENS)
            ref = P[["i_rxn", "j_rxn"]].merge(pd.read_csv(folder / f"seed{m}.csv"), on=["i_rxn", "j_rxn"], how="left")
            worst[f"{s}_{m}"] = float(np.abs(q[list(CH)].to_numpy() - ref[list(CH)].to_numpy()).max())
    if not all(v <= TOL_REPRO for v in worst.values()):              # NaN (a missing pair) also stops
        R.stop(f"stored v1 predictions not reproduced within {TOL_REPRO}: {worst}")
    print("reproduction", max(worst.values()), flush=True)


def predict_new(arm, nets):
    N = pd.read_csv(R.V2 / "rows_v2.csv")
    F = pd.read_csv(RES / "forms.csv", keep_default_na=False).set_index("job_id")
    ok = F.index[(F.set == "v2") & (F.result != "failed")]
    gone = set(F[F.result == "failed"].rxn_id) | R.unknown_zero()
    N["token"] = N.job_id.isin(ok) & ~N.rxn_XH.isin(gone) & ~N.rxn_HY.isin(gone)
    U = N[N.token].reset_index(drop=True)
    U["meta_rxn_id"] = F.rxn_id.loc[U.job_id].astype(int).to_numpy()
    D1 = R.d1_table()
    X = pd.concat([U, R.anchors_table(D1, [tuple(t) for t in U[["rxn_XH", "rxn_HY", "rxn_HH"]].itertuples(index=False)])], axis=1)
    P = pairs_of(U.set_index("job_id"))
    every = []
    for s, files in {**nets, **R.old_paths()}.items():
        use(arm if s in nets else "plain")
        each = []
        for m, f in enumerate(files):
            q = run_net(*T.load_model(f, T.DEVICE)[:2], P, TOKENS)
            every.append(q.assign(net=s, m=m))
            each.append(estimate(q).assign(m=m))
        e = pd.concat(each).groupby("job_id")[list(CH)]
        mean, sd = e.mean().loc[X.job_id], e.std(ddof=0).loc[X.job_id]
        for c in CH:
            X[f"NA_{s}_{c}"] = mean[c].to_numpy() - X[f"add_{c}"]
        X[f"sd_{s}"] = sd.barrier.to_numpy()
    X["group"] = X.side
    D, w = R.rule_x(X), R.reg()["rule"]["coef"]
    for c in CH:
        X[f"NA_rule_{c}"] = D[c] @ np.array(w[c])
    X["NA_const_barrier"] = X.side.map(J.RULE_NA)
    for s in ("TL", "rule"):
        X[f"call_{s}"] = R.call(X[f"NA_{s}_barrier"].to_numpy())
    X = N[["order_rank", "job_id", "token"]].merge(X.drop(columns=["order_rank", "token", "group"]), on="job_id", how="left")
    R.write_csv(RES / "pred_pairs.csv", pd.concat(every))
    R.write_csv(RES / "pred_rows.csv", X)
    n = {s: X[f"call_{s}"].value_counts().to_dict() for s in ("TL", "rule")}
    J.C.write_json(RES / "P_report.json", dict(spec="docs/specs/D1XEZ.md", at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), arm=arm,
                   head=R.git("rev-parse", "HEAD").stdout.strip(), job=os.environ.get("SLURM_JOB_ID"), n_rows=len(N), n_predicted=len(U),
                   by_side=U.side.value_counts().to_dict(), calls=n, v2_labels_exist=R.labels_exist(), v2_label_values_read=False,
                   networks={str(f.relative_to(SE)): J.C.sha256(f) for v in nets.values() for f in v},
                   sha256={f: J.C.sha256(RES / f) for f in ("pred_rows.csv", "pred_pairs.csv")}))
    print("predicted", len(U), "of", len(N), "| calls", n, "| v2 labels exist:", R.labels_exist())


def cmd_last():
    """after the exam: v1 + the new same-form rows; the interior share is chosen on held-out folds"""
    if not R.committed(RES / "S_score.json"):
        R.stop("S_score.json is not committed: the 105 rows are an exam first")
    TX.check_gpu()
    arm = json.loads((RES / "M_compare.json").read_text())["chosen"]
    V = interior(with_v2=True)
    ev = V[V.evaluated]
    folders = {f: build(f"V4_{f}", V.index[V.fold != f], V, True) for f in KX.FOLDS}
    folders["V1"] = build("V1", V.index, V, True)
    y = truth(ev, True)
    A = pd.DataFrame({r: (fold_predictions(arm, r, V, "V4", SE / "pred" / f"last_{r}").barrier - y.barrier).abs() for r in RHOS})
    best = {f: A[ev.fold != f].mean().idxmin() for f in KX.FOLDS}    # share for fold f chosen on the other three folds
    final = float(A.mean().idxmin())
    nested = pd.concat([A.loc[ev.fold == f, best[f]] for f in KX.FOLDS])
    out = dict(spec="docs/specs/D1XEZ.md 7", arm=arm, n_train=V.set.value_counts().to_dict(), n_eval=len(ev), folders=folders,
               mae_by_share={str(r): float(A[r].mean()) for r in RHOS}, chosen_per_fold=best, chosen=final, mae_chosen_on_other_folds=float(nested.mean()),
               by_set={s: {str(r): float(A.loc[ev.set == s, r].mean()) for r in RHOS} for s in ("v1", "v2")})
    files = [tl_net(arm, m, "V1", final, "TL_final") for m in SEEDS]
    out["networks"] = {str(f.relative_to(SE)): J.C.sha256(f) for f in files}
    J.C.write_json(RES / "L_final.json", out)
    R.write_csv(RES / "L_final_rows.csv", A.rename(columns=str).assign(set=ev.set, fold=ev.fold, core=ev.core).reset_index())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    CMD = dict(folders=cmd_folders, first=cmd_first, last=cmd_last)
    if len(sys.argv) != 2 or sys.argv[1] not in CMD:
        raise SystemExit(__doc__)
    CMD[sys.argv[1]]()
