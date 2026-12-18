#!/usr/bin/env python3
"""a_check.py — D1XS Phase A checks that read no D1X label (docs/specs/D1XS.md 5).

    python a_check.py      # reactot: A-1 (job_id, order_rank) of results/anchors_d1x.csv = $XWORK/S/pi_order.csv.gz,
                           # A-2 sha256 of the body (first comment line removed) vs the spec value -> results/A_report.json
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import x_common as C  # noqa: E402

RES = HERE / "results"
A2_SPEC = "ce7e42588b853e1997b5346bbc40e9718c792cdb3319d106400fc736c699c581"
SPEC_COUNTS = dict(two_anchors=223, one_or_more=280, three_anchors=197)


def main():
    p = RES / "anchors_d1x.csv"
    raw = p.read_bytes()
    first, body = raw.split(b"\n", 1)
    a = pd.read_csv(p, comment="#")
    o = pd.read_csv(C.XWORK / "S" / "pi_order.csv.gz")
    mine = set(zip(a.job_id, a.order_rank.astype(int)))
    ref_all = dict(zip(o.job_id, o.order_rank.astype(int)))          # pi_order holds every interior row
    ref = {(j, ref_all[j]) for j, _ in mine if j in ref_all}
    a1 = len(mine) == len(a) and mine == ref                          # every anchor row's rank = its pi_d rank
    fs = a[a.first_submit]
    counts = dict(two_anchors=int((fs.n_axis_anchors == 2).sum()), one_or_more=int((fs.n_axis_anchors >= 1).sum()),
                  three_anchors=int(fs.additive_ok.sum()))
    body_sha = hashlib.sha256(body).hexdigest()
    rep = dict(spec="docs/specs/D1XS.md 5-4", written=time.strftime("%F %T"), header=first.decode(),
               n_rows=len(a), n_first_submit=len(fs), n_pi_order=len(o), A1_ok=a1,
               A1_rule="each (job_id, order_rank) of anchors_d1x.csv equals the pi_order.csv.gz row of that job_id",
               A1_mismatch=sorted(mine - ref)[:20], A2_body_sha256=body_sha, A2_spec_sha256=A2_SPEC,
               A2_equal=body_sha == A2_SPEC, first_submit_counts=counts, spec_counts=SPEC_COUNTS,
               counts_equal=counts == SPEC_COUNTS,
               status_counts={v: a[f"status_{v}"].value_counts().to_dict() for v in ("XH", "HY", "HH")},
               file_sha256=hashlib.sha256(raw).hexdigest())
    (RES / "A_report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps(rep, indent=1, default=str))
    return 0 if a1 else 3


if __name__ == "__main__":
    sys.exit(main())
