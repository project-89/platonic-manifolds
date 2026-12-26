"""30-second single-config check v7 on cached W=68 DEV states: `lc0 = 0.00048, gf = 110.0, gsw_p = 3.0, tb = 44.0`."""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pickle
import sys
import tempfile
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.channel_balanced_wave_sieve_dev.scout_rj9_v5_ignite_check import _run_w68
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import DEV_SEEDS

CACHE_W68 = Path(os.environ.get("RJ9_DEV_W68_CACHE", str(Path(tempfile.gettempdir()) / "rj9_dev_w68_s1.pkl")))

def main() -> None:
    s1_map = pickle.loads(CACHE_W68.read_bytes())
    for lc0, gf in ((0.00048, 110.0), (0.00052, 120.0)):
        t0 = time.time()
        tasks = [(s, s1_map[s], lc0, gf, 3.0, 44.0) for s in DEV_SEEDS]
        with ProcessPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(_run_w68, tasks))
        print(
            f"lc0={lc0:.5f} gf={gf:.0f} ({time.time()-t0:.1f}s): "
            f"auc={np.mean([r['auc'] for r in rows]):.4f} (perf={sum(1 for r in rows if r['auc']>0.9999)}/24) "
            f"fac={np.mean([r['fac'] for r in rows]):.4f} med_dr={np.median([r['dr'] for r in rows]):.5f} "
            f"slips={sum(1 for r in rows if r['dr']>0.20)}/24 tail_det={sum(1 for r in rows if r['tail_err']>1.5)}/24 "
            f"ign={sum(1 for r in rows if r['t_ig']>0)}/24 kw_mean={np.mean([r['kw_m'] for r in rows]):.3f}"
        )

if __name__ == "__main__":
    main()
