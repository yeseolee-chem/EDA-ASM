#!/usr/bin/env python3
"""e2_check.py — D1XS E2-1 (docs/specs/D1XS.md 13-3, 13-4): the `primary` block of results/crossfit/summary.json must equal
the `primary` block of results/primary/summary.json (exit 3 = STOP); then the sha256 of the crossfit outputs are appended
to results/E_sha256.txt (once).
"""
import hashlib
import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
FILES = ("crossfit/summary.json", "crossfit/per_reaction_AE.csv", "crossfit_min1/summary.json",
         "crossfit_min1/per_reaction_AE.csv")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    a = json.loads((RES / "crossfit" / "summary.json").read_text())["primary"]
    b = json.loads((RES / "primary" / "summary.json").read_text())["primary"]
    ok = a == b
    print(f"E2-1 crossfit.primary == primary.primary: {ok}")
    if not ok:
        print("STOP: E2-1 failed")
        return 3
    txt = (RES / "E_sha256.txt").read_text()
    add = "".join(f"{sha(RES / f)}  {f}\n" for f in FILES if f not in txt)
    (RES / "E_sha256.txt").write_text(txt + add)
    print((RES / "E_sha256.txt").read_text(), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
