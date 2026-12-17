"""sitecustomize.py — D1XG2 F / T jobs only (analysis/d1x/g2/jobs/gx.slurm puts this folder first on PYTHONPATH).

Copy of analysis/g2r/site_g2r/sitecustomize.py (branch g2r df3deb30; D1-G2R D-5, the tolerances the model's lf tokens were
built with) with one change: the path to analysis/d1_pair/site_si (this file is one folder deeper).
  1. analysis/d1_pair/site_si/sitecustomize.py runs unchanged (runpy): the Si entries of the rev 4-6 element tables.
  2. only when G2R_TOL_PATCH=1: rev5_common.GATE_E_EH 1e-6 -> 1e-4 Eh and ext_features.TOL_DIP_AU 1e-3 -> 1e-2 a.u.
analysis/d1x/g2/f_preflight.py asserts the values in the job process, a spawn worker and a child before any computation.
"""
import os
import runpy
import sys

_here = os.path.dirname(os.path.abspath(__file__))
runpy.run_path(os.path.join(_here, "..", "..", "..", "d1_pair", "site_si", "sitecustomize.py"), run_name="site_si")
if os.environ.get("G2R_TOL_PATCH") == "1" and os.environ.get("D1PAIR_ESP_DIR"):
    if os.environ["D1PAIR_ESP_DIR"] not in sys.path:
        sys.path.append(os.environ["D1PAIR_ESP_DIR"])
    import rev5_common as _r5
    import ext_features as _ef
    _r5.GATE_E_EH = 1e-4
    _ef.TOL_DIP_AU = 1e-2
