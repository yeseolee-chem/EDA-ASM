#!/usr/bin/env python3
"""rest_run.py - D1XREST (docs/specs/D1XREST.md): tfa/all_run.py (D1XALL), unchanged, on the list results/rows_rest.csv.gz.

    python rest_run.py <command of all_run.py>
    python rest_run.py turn      # reactot: "go" when D1XALL has taken its last chunk or $TFR/ctl/GO exists, else "not yet"

Only the list, the rules, the folders, the names of the layers and the check of the registered files differ. D1XALL_SCRATCH is the
scratch folder of this calculation (jobs/env_rest.sh); the queue of D1XALL is read by turn and never written.
"""
from __future__ import annotations

import gzip
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent                    # analysis/d1x/tfr
sys.path.insert(0, str(HERE.parent / "tfa"))
import all_run as X  # noqa: E402

if "D1XALL_SCRATCH" not in os.environ or X.A.name != "tfr":
    raise SystemExit("STOP: D1XALL_SCRATCH must be the tfr folder (jobs/env_rest.sh)")
X.HERE, X.RES, X.RULES = HERE, HERE / "results", HERE / "rules_rest.json"
ALL = Path(os.environ.get("D1XALL_FIRST", "/gpfs/tmp_cpu2/yeseo1ee/d1x/tfa"))
LIST = "rows_rest.csv.gz"
NAME = {4: "ten combinations, one ref.", 5: "sum cells of D1XALL", 6: "one reference, two rings", 7: "one reference, other cells"}
_read, _open, _check = pd.read_csv, gzip.open, X.cmd_check


def own(path):
    """all_run.py asks for rows_all.csv.gz in its results folder: here that is the list of this calculation"""
    return X.RES / LIST if isinstance(path, Path) and path == X.RES / "rows_all.csv.gz" else path


pd.read_csv = lambda path, *a, **k: _read(own(path), *a, **k)
gzip.open = lambda path, *a, **k: _open(own(path), *a, **k)


def cmd_check():
    _check()                                              # files of tfr
    X.HERE = HERE.parent / "tfa"                          # and the program of D1XALL that runs here
    _check()
    X.HERE = HERE


def cmd_progress():
    W, done = X.rows(), X.Q / "done"
    S = [_read(p, dtype=str, keep_default_na=False) for b in sorted(set(W.block)) for p in X.blk(b).glob("status_*.csv")]
    T = pd.concat(S) if S else W.iloc[:0].assign(result="")
    good = T.result.isin(["kept", "rebuilt"])
    T["both"] = T.cell_id.map(T[good].groupby("cell_id").size()).fillna(0) == 2
    out = [f"{time.strftime('%F %T')}  W_RUN {X.text(X.CTL / 'W_RUN') or 8}  HOLD {(X.CTL / 'HOLD').exists()}  STOP {X.text(X.CTL / 'STOP') or 'no'}  disk {X.text(X.CTL / 'disk.txt')}"]
    for k, g in W.groupby("layer"):
        t = T[T.layer.astype(int) == k]
        out.append(f"layer {k} {NAME[k]:28s} cells {g.cell_id.nunique():6d} | calculated {t.cell_id.nunique():6d} | both directions usable "
                   f"{t[t.both].cell_id.nunique():6d} | failed or wrong rows {int((~t.result.isin(['kept', 'rebuilt'])).sum())}")
    when = sorted(p.stat().st_mtime for p in done.glob("chunk-*"))
    left, late = W.chunk.nunique() - len(when), [t for t in when if t > time.time() - 3 * 86400]
    out.append(f"chunks open {left} of {W.chunk.nunique()} | token blocks done {len(list(done.glob('tokens-*')))} of {W.block.nunique()}")
    if len(late) > 3 and left:
        rate = (len(late) - 1) / max((time.time() - late[0]) / 86400, 1e-6)
        out.append(f"at the speed of the last three days ({rate:.1f} chunks a day) {left / rate:.0f} more days")
    (X.A / "progress.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def cmd_turn():
    """D1XALL comes first: go when every chunk of it is done or in the hands of a worker"""
    if (X.CTL / "GO").exists():
        print("go")
        return
    q = ALL / "queue"
    n = _read(HERE.parent / "tfa" / "results" / "rows_all.csv.gz", usecols=["chunk"]).chunk.nunique()
    taken = {p.name.rsplit(".g", 1)[0] for p in (q / "claims").glob("chunk-*") if not (p / "back").is_file()} | {p.name for p in (q / "done").glob("chunk-*")}
    print(f"D1XALL: {len(taken)} of {n} chunks taken")
    print("go" if len(taken) >= n else "not yet")


X.cmd_progress = cmd_progress                             # cmd_final calls it


if __name__ == "__main__":
    CMD = {k[4:]: v for k, v in [*vars(X).items(), *globals().items()] if re.match(r"cmd_[a-z]+$", k)}
    a = sys.argv[1:]
    if not a or a[0] not in CMD:
        raise SystemExit(__doc__)
    CMD[a[0]](*map(int, a[1:]))
