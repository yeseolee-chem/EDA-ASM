#!/usr/bin/env python3
"""all_run.py - D1XALL (docs/specs/D1XALL.md): the steps around the xTB structures of the rows of results/rows_all.csv.gz.

    python all_run.py check          # any env: code and rules committed at HEAD and unchanged (exit 3 otherwise)
    python all_run.py prep           # reactot: list = registered list, one folder, manifest and links per block
    python all_run.py claim          # reactot, in a worker: the next piece of work, "chunk <c> <block>", "tokens <block>", "final", "wait" or "end"
    python all_run.py ids <c>        # reactot: rows of chunk c that still need an autodE structure -> ids_<c>.csv
    python all_run.py scan <c>       # reactot: E/Z form of the new structures; the other form goes to todo_<c>.csv
    python all_run.py status <c>     # reactot: result of chunk c -> status_<c>.csv; the chunk is done or given back (exit 5 = leave this node)
    python all_run.py collect <b>    # reactot: usable share of block b (exit 3 below 80 % in the checked combinations)
    python all_run.py gate <b>       # reactot: gates of the token stage (the rule of ez_run.py)
    python all_run.py pack <b>       # reactot: small files of block b into one checked archive, then the unpacked ones are deleted
    python all_run.py tokened <b> <rc>   # reactot: block b done, or given back
    python all_run.py final          # reactot: all blocks -> results/forms_all.csv.gz, tokens_all.csv.gz
    python all_run.py open           # reactot, in a worker: number of pieces that a worker holds or could take now
    python all_run.py progress       # reactot: table for the user -> $TFA/progress.txt

Workers share the list through folders in $TFA/queue: claims/<piece>.g<n> is made with mkdir, so one worker wins; the owner is a job
id. A piece is free again when its last claim was given back or its owner is no longer in squeue. $TFA/ctl: W_RUN = number of
workers, NC = cores per worker, HOLD = take nothing new, STOP = the same, written by the programs with the reason.
result = kept (autodE gave the wanted form), rebuilt (ez_build.py), wrong (other approach side), failed (no structure): only kept and
rebuilt rows get a prediction. No DFT label is read. Exit 3 = STOP.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tfa
sys.path.insert(0, str(HERE.parent / "ez"))
import ez_run as R  # noqa: E402                            helpers of D1XEZ: stop, link, tag_of, write_csv, interior_manifest

RES, RULES = HERE / "results", HERE / "rules_all.json"
A = Path(os.environ.get("D1XALL_SCRATCH", "/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa"))
Q, CTL = A / "queue", A / "ctl"
ME = os.environ.get("SLURM_JOB_ID", "0")
T0 = float(os.environ.get("DEP_JOB_T0", time.time()))
CUT_H = 43.9                                              # g2_deploy starts no reaction after 44 h: what is open then was cut, not broken
MIN_OK, MAX_WRONG = 0.80, 0.01                            # a block of the checked combinations, as in D1XTF
MAX_TRY, TOO_MANY, MAX_BAD, MAX_CLAIMS = 3, 0.20, 4, 12      # TOO_MANY = share of a chunk without a result that is no accident
DISK_GIB, DISK_H = 275, 12                                # of the 300 GB that home and tmp_cpu2 share; measured every 12 h
sha = R.J.C.sha256


# ------------------------------------------------------------------ list and folders
@lru_cache(None)
def rows():
    W = pd.read_csv(RES / "rows_all.csv.gz", dtype=str, keep_default_na=False)
    for c in ("block", "chunk", "layer"):
        W[c] = W[c].astype(int)
    return W.assign(rxn_id=[str(R.J.C.META0 + int(j[2:])) for j in W.job_id])


def blk(b):
    return A / f"b{b:02d}"


def chunk(c):
    W = rows()
    W = W[W.chunk == c].reset_index(drop=True)
    return W, blk(int(W.block[0]))


def places(B):
    r = B / "run"
    return r / "jobs", r / "g2lf_final", r / "wrong_form"


def stop(msg):
    """the reason goes where every worker looks before it takes new work"""
    CTL.mkdir(parents=True, exist_ok=True)
    with open(CTL / "STOP", "a") as f:
        f.write(f"{time.strftime('%F %T')} job {ME} {socket.gethostname()}: {msg}\n")
    R.stop(msg)


def cmd_check():
    if not R.committed(HERE / "SHA256SUMS"):
        R.stop("SHA256SUMS is not committed at HEAD")
    for s in (HERE / "SHA256SUMS").read_text().splitlines():
        want, rel = s.split("  ")
        if not R.committed(R.REPO / rel) or sha(R.REPO / rel) != want:
            R.stop(f"{rel} is not committed or differs from SHA256SUMS")
    print("code and rules ok, HEAD", R.git("rev-parse", "HEAD").stdout.strip())


def cmd_prep():
    W, rule = rows(), json.loads(RULES.read_text())
    got = hashlib.sha256(gzip.open(RES / "rows_all.csv.gz").read()).hexdigest()
    if got != rule["rows_sha256"] or [len(W), W.cell_id.nunique(), W.block.nunique(), W.chunk.nunique()] != [rule[k] for k in ("n_rows", "n_cells", "n_blocks", "n_chunks")]:
        R.stop(f"rows_all.csv.gz ({len(W)} rows, {got}) is not the registered list")
    M = R.interior_manifest().loc[W.job_id].copy()
    if set(M.charge) != {"0"} or list(M.meta_rxn_id) != list(W.rxn_id):
        R.stop("manifest rows")
    M["kind"] = "D1"                                       # g2_deploy accepts kind D1 only (D1XG2 X-2)
    for d in (Q / "claims", Q / "done", CTL / "bad_nodes"):
        d.mkdir(parents=True, exist_ok=True)
    b = W.block.to_numpy()
    for k in range(rule["n_blocks"]):
        run = blk(k) / "run"
        R.write_csv(run / "inputs" / "d1x_g2_manifest.csv", M[b == k])
        R.link(run / "g2ref" / "ts_templates", R.G2R / "ts_templates")
        R.link(run / "g2ref" / "X182_d1_g2.parquet", R.G2R / "lf" / "X182_lf.parquet")
        (run / "prof_empty").mkdir(parents=True, exist_ok=True)
        (blk(k) / "results").mkdir(exist_ok=True)
    if not (R.SE / "donors.csv").is_file():
        R.stop("donors.csv of D1XEZ is missing")
    skip = 0
    if R.committed(HERE.parent / "tf" / "SHA256SUMS"):     # D1XTF is registered: its rows are left to it
        for p in [f"chunk-{c}" for c in sorted(set(W.chunk[W.layer == 0]))] + [f"tokens-{k}" for k in sorted(set(W.block[W.layer == 0]))]:
            (Q / "done" / p).write_text("D1XTF\n")
            skip += 1
    print("prep ok", len(M), "rows in", rule["n_blocks"], "blocks | pieces left to D1XTF:", skip)


# ------------------------------------------------------------------ sharing the work
def alive():
    """job ids of the user in squeue; None = squeue did not answer properly, then no claim is taken over"""
    r = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%A"], capture_output=True, text=True)
    s = set(r.stdout.split())
    return s if r.returncode == 0 and ME in s else None


def claims():
    """piece -> its claims g0, g1, ... in order"""
    out = {}
    for d in os.listdir(Q / "claims"):
        p, n = d.rsplit(".g", 1)
        out.setdefault(p, []).append(int(n))
    return {p: [Q / "claims" / f"{p}.g{n}" for n in sorted(v)] for p, v in out.items()}


def text(p):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return ""


def free(last, live):
    if (last / "back").is_file():
        return True
    own = text(last / "owner").split(" ")[0]
    if not own:                                            # made this moment, or its job died between two writes
        return time.time() - last.stat().st_mtime > 900
    return live is not None and own not in live


def take(piece, C, live):
    old = C.get(piece, [])
    if old and not free(old[-1], live):
        return False
    if len(old) >= MAX_CLAIMS or sum(not (d / "back").is_file() for d in old) > MAX_TRY:
        stop(f"{piece} was taken {len(old)} times and never finished: see {A}/logs")
    d = Q / "claims" / f"{piece}.g{len(old)}"
    try:
        d.mkdir()
    except FileExistsError:                                # another worker was faster
        return False
    (d / "owner").write_text(f"{ME} {socket.gethostname()} {time.strftime('%F %T')}\n")
    return True


def give_back(piece, why):
    """why = cut (no time left) or errors; returns how often it came back with errors"""
    C = claims()[piece]
    (C[-1] / "back").write_text(why + "\n")
    return sum(text(d / "back") == "errors" for d in C)


def finished(piece, note="ok"):
    (Q / "done" / piece).write_text(f"{note} {ME} {time.strftime('%F %T')}\n")


def pieces():
    """all pieces in order: (name, what the worker is told, pieces that must be done first)"""
    W = rows().drop_duplicates("chunk")
    of = W.groupby("block").chunk.apply(lambda s: [f"chunk-{c}" for c in s]).to_dict()
    tok = [(f"tokens-{b}", f"tokens {b}", v) for b, v in of.items()]
    return tok + [(f"chunk-{c}", f"chunk {c} {b}", []) for c, b in zip(W.chunk, W.block)] + [("final", "final", [t[0] for t in tok])]


def disk():
    """GiB used by the user on the shared quota, measured at most every DISK_H hours by one worker"""
    f = CTL / "disk.txt"
    if not f.is_file() or time.time() - f.stat().st_mtime > DISK_H * 3600:
        f.touch()
        r = subprocess.run(["find", *os.environ.get("D1XALL_QUOTA", "/gpfs/home1/yeseo1ee /gpfs/tmp_cpu2/yeseo1ee").split(), "-xdev", "-printf", "%b\n"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        gib = sum(map(int, r.stdout.split())) / 2 ** 21
        f.write_text(f"{gib:.0f} GiB\n")
        if gib > DISK_GIB:
            stop(f"disk: {gib:.0f} GiB used, limit {DISK_GIB}")


def cmd_claim():
    for n in ("STOP", "HOLD"):
        if (CTL / n).exists():
            print("end", n, text(CTL / n)[-300:])
            return
    disk()
    done, C, live, left = set(os.listdir(Q / "done")), claims(), alive(), 0
    for name, say, need in pieces():
        if name in done:
            continue
        left += 1
        if set(need) <= done and take(name, C, live):
            print(say)
            return
    print("wait" if left else "end nothing left")


def cmd_open():
    """pieces that a worker holds or could take now"""
    done, C, live = set(os.listdir(Q / "done")), claims(), alive()
    print(sum(set(need) <= done or (p in C and not free(C[p][-1], live)) for p, _, need in pieces() if p not in done))


# ------------------------------------------------------------------ one chunk
def state(r, folder):
    """same / other / side / not read, against the form and the approach side of the list"""
    form, side = R.tag_of(folder, *r.core.split("/"))
    if not r.form:
        return "same"
    if form != r.form:
        return "other" if form else "not read"
    return "same" if side == r.approach else "side"


def cmd_ids(c):
    W, B = chunk(c)
    new = ~W.job_id.map(lambda j: (places(B)[2] / "jobs" / j).is_dir())      # set aside by an earlier scan: not searched again
    R.write_csv(B / f"ids_{c}.csv", W.loc[new, ["job_id"]])
    print("chunk", c, "rows", len(W), "for autodE", int(new.sum()))


def cmd_scan(c):
    W, B = chunk(c)
    jobs, fin, wrong = places(B)
    moved = W.job_id.map(lambda j: (wrong / "jobs" / j).is_dir())
    T = W[~moved & W.rxn_id.map(lambda i: (fin / i / ".done").is_file())]
    with ThreadPoolExecutor(16) as ex:
        s = pd.Series(list(ex.map(lambda r: state(r, jobs / r.job_id), T.itertuples())), index=T.index, dtype=object)
    out = T[s.isin(["other", "not read"])]
    for r in out.itertuples():                             # out of the folders that the later stages read
        for a, b in ((fin / r.rxn_id, wrong / "g2lf_final" / r.rxn_id), (jobs / r.job_id, wrong / "jobs" / r.job_id)):
            b.parent.mkdir(parents=True, exist_ok=True)
            if a.exists():
                shutil.move(str(a), str(b))
    D = pd.concat([W[moved], out])
    D = D.assign(dipole=D.core.str.split("/").str[0], skeleton=D.core.str.split("/").str[1], want=D.form, src=[str(wrong / "jobs" / j) for j in D.job_id], set="tfa")
    R.write_csv(B / f"todo_{c}.csv", D[["job_id", "dipole", "skeleton", "want", "src", "set"]])
    print("chunk", c, "structures", len(T), s.value_counts().to_dict(), "| to rebuild", len(D))


def cmd_status(c):
    W, B = chunk(c)
    jobs, fin, _ = places(B)
    f = B / f"todo_{c}.csv"
    todo = set(pd.read_csv(f, dtype=str).job_id) if f.is_file() else set()

    def one(r):
        d = fin / r.rxn_id
        if (d / ".done").is_file():
            return ("rebuilt" if r.job_id in todo else "kept") if state(r, jobs / r.job_id) == "same" else "wrong"
        return "failed" if any(d.glob(".fail_*")) else "no_result"
    W["result"] = [one(r) for r in W.itertuples()]
    n_open, name = int((W.result == "no_result").sum()), f"chunk-{c}"
    print("chunk", c, W.result.value_counts().to_dict())
    if n_open and time.time() - T0 > CUT_H * 3600:
        give_back(name, "cut")
        return
    if n_open:
        n = give_back(name, "errors")
        if n >= MAX_TRY and n_open > TOO_MANY * len(W):
            stop(f"{name}: {n_open} of {len(W)} rows end without a result after {n} tries, see {B}/run/logs/rxn")
        if n_open > TOO_MANY * len(W):
            (CTL / "bad_nodes" / socket.gethostname().split(".")[0]).write_text(f"{name}: {n_open} of {len(W)} rows with errors\n")
            if len(os.listdir(CTL / "bad_nodes")) >= MAX_BAD:
                stop(f"{MAX_BAD} nodes gave errors in more than {TOO_MANY:.0%} of a chunk, last {name}: see {B}/run/logs/rxn")
            raise SystemExit(5)
        if n < MAX_TRY:
            return
        W.loc[W.result == "no_result", "result"] = "failed"   # the later stages read folders with .done only
    R.write_csv(B / f"status_{c}.csv", W)
    finished(name)


# ------------------------------------------------------------------ one block
def status(b):
    W = rows()
    f = [blk(b) / f"status_{c}.csv" for c in sorted(set(W.chunk[W.block == b]))]
    return pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in f if p.is_file()] or [W.iloc[:0].assign(result="")])


def cmd_collect(b):
    T = status(b)
    if len(T) != (rows().block == b).sum():
        stop(f"block {b}: {len(T)} rows have a result")
    n = T.groupby(["core", "result"]).size().unstack(fill_value=0)
    print(n.to_string())
    ok, wrong = T.result.isin(["kept", "rebuilt"]).mean(), (T.result == "wrong").mean()
    if T.layer.astype(int).max() < 2 and (ok < MIN_OK or wrong > MAX_WRONG):
        stop(f"block {b}: usable share {ok:.3f}, other approach side {wrong:.3f}")


def cmd_gate(b):
    R.RES = blk(b) / "results"                             # the same rule as D1XEZ, on the reports of this block
    R.cmd_gate()


def small(folder):
    return [p for p in sorted(folder.iterdir()) if p.is_file() and (p.suffix in (".xyz", ".json") or p.name.startswith((".done", ".fail_")))]


def cmd_pack(b):
    """archive = coordinates and json files of every reaction; tokens, X182 table and reports stay as they are"""
    B, run = blk(b), blk(b) / "run"
    dst, mark = B / "structures.tar.gz", B / "PACKED"
    if not R.J.C.read_json(B / "results" / "E_gate.json")["ok"]:
        stop(f"block {b}: the token gate has not passed")
    if not mark.is_file():
        files = [p for top in ("jobs", "g2lf_final") for d in sorted((run / top).iterdir()) if d.is_dir() for p in small(d)]
        tmp = B / f"structures.{ME}.tmp"
        with tarfile.open(tmp, "w:gz", compresslevel=6) as t:
            for p in files:
                t.add(p, arcname=str(p.relative_to(run)), recursive=False)
        with tarfile.open(tmp) as t:                       # read back before anything is deleted
            back = {m.name: hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t}
        if back != {str(p.relative_to(run)): sha(p) for p in files} or len(list((run / "fu2" / "tokens").glob("*.npz"))) != R.J.C.read_json(B / "results" / "E_gate.json")["n_tokens"]:
            stop(f"block {b}: archive or number of tokens differs")
        os.replace(tmp, dst)
        mark.write_text(f"{len(files)} files {sha(dst)}\n")
    for d in ("jobs", "g2lf_final", "wrong_form", "logs", "ts_templates", "F", "fu2/atoms"):
        p = run / d                                        # made by this run; g2ref holds links to the folders of D1 and is not touched
        if p.is_symlink() or p.resolve() != run.resolve() / d:
            stop(f"{p} is a link")
        shutil.rmtree(p, ignore_errors=True)
    print("block", b, "packed", mark.read_text().strip())


def cmd_tokened(b, rc):
    name = f"tokens-{b}"
    if rc == 0 and (blk(b) / "PACKED").is_file():
        finished(name)
    elif time.time() - T0 > CUT_H * 3600:
        give_back(name, "cut")
    elif give_back(name, "errors") >= 2:                   # the structures stay unpacked; the other blocks go on
        finished(name, "FAILED")
        if sum(text(p).startswith("FAILED") for p in (Q / "done").glob("tokens-*")) >= 2:
            stop("the token stage failed in two blocks")
    print(name, "rc", rc)


def cmd_final():
    W, F, K = rows(), [], []
    for b in sorted(set(W.block)):
        if text(Q / "done" / f"tokens-{b}").startswith("D1XTF"):
            continue
        F.append(status(b))
        m = blk(b) / "results" / "fu2_lf" / "T_manifest.csv"
        if m.is_file():
            K.append(pd.read_csv(m, dtype=str).assign(block=b)[["rxn_id", "block", "sha256"]])
    for n, D in (("forms_all.csv.gz", pd.concat(F)[["job_id", "rxn_id", "cell_id", "core", "layer", "block", "side", "form", "approach", "result"]]), ("tokens_all.csv.gz", pd.concat(K))):
        with open(RES / n, "wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as z:
            z.write(D.to_csv(index=False, lineterminator="\n").encode())
    finished("final")
    cmd_progress()


def cmd_progress():
    W, done = rows(), Q / "done"
    S = [pd.read_csv(p, dtype=str, keep_default_na=False) for b in sorted(set(W.block)) for p in blk(b).glob("status_*.csv")]
    T = pd.concat(S) if S else W.iloc[:0].assign(result="")
    ok = T[T.result.isin(["kept", "rebuilt"])].groupby("cell_id").size()
    T["both"] = T.cell_id.map(ok).fillna(0) == 2
    name = {0: "sample and candidates", 1: "rest of the ten combinations", 2: "other combinations", 3: "ring on a direct side"}
    out = [f"{time.strftime('%F %T')}  W_RUN {text(CTL / 'W_RUN') or 8}  HOLD {(CTL / 'HOLD').exists()}  STOP {text(CTL / 'STOP') or 'no'}  disk {text(CTL / 'disk.txt')}"]
    for k, g in W.groupby("layer"):
        t = T[T.layer.astype(int) == k]
        out.append(f"layer {k} {name[k]:30s} cells {g.cell_id.nunique():6d} | calculated {t.cell_id.nunique():6d} | both directions usable {t[t.both].cell_id.nunique():6d} | failed or wrong rows {int((~t.result.isin(['kept', 'rebuilt'])).sum()):5d}")
    when = sorted(p.stat().st_mtime for p in done.glob("chunk-*") if not text(p).startswith("D1XTF"))
    left = W.chunk.nunique() - len(list(done.glob("chunk-*")))
    out.append(f"chunks open {left} of {W.chunk.nunique()} | token blocks done {len(list(done.glob('tokens-*')))} of {W.block.nunique()}")
    late = [t for t in when if t > time.time() - 3 * 86400]
    if len(late) > 3 and left:
        rate = (len(late) - 1) / max((time.time() - late[0]) / 86400, 1e-6)
        out.append(f"at the speed of the last three days ({rate:.1f} chunks a day) {left / rate:.0f} more days")
    (A / "progress.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    CMD = {k[4:]: v for k, v in list(globals().items()) if re.match(r"cmd_[a-z]+$", k)}
    a = sys.argv[1:]
    if not a or a[0] not in CMD:
        raise SystemExit(__doc__)
    CMD[a[0]](*map(int, a[1:]))
