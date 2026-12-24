"""20-Second Diagnostic v18: Inspect exact per-world values on DEV_SEEDS[:8] (Gate 2) and DEV_SEEDS[16:24] (Gate 4)."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve.run import (
    _run_gate2_worker,
    _run_gate4_worker,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import DEV_SEEDS


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        g2 = [r for r, _ in ex.map(_run_gate2_worker, DEV_SEEDS[:8])]
    print(f"G2 (n=8, {time.time()-t0:.1f}s):")
    for r in g2:
        print(
            f"  sd={r['seed']}: wg_auc={r['warp_gated_wave_clr_log_prime_auroc']:.4f} (dr={r['warp_gated_wave_clr_med_dr']:.5f}, lam={r['warp_gated_wave_clr_max_add_lam']:.2e}) | "
            f"ol_auc={r['open_loop_no_backaction_clr_log_prime_auroc']:.4f} (dr={r['open_loop_no_backaction_clr_med_dr']:.4f}) | "
            f"rj7_auc={r['fixed_clock_rj7_clr_log_prime_auroc']:.4f} (lam={r['fixed_clock_rj7_clr_max_add_lam']:.2e})"
        )

    t1 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        g4 = [r for r, _ in ex.map(_run_gate4_worker, DEV_SEEDS[16:24])]
    print(f"G4 (n=8, {time.time()-t1:.1f}s):")
    for r in g4:
        print(
            f"  sd={r['seed']}: w68_cryst={r['w68_crystal_log_prime_auroc']:.4f} (dr={r['w68_crystal_med_dr']:.4f}) | "
            f"d67_pur={r['e2e_w68_d67_ap_purity']:.4f}, d67_f1={r['e2e_w68_d67_basis_f1']:.4f} | "
            f"59_67: w68d67={r['e2e_w68_d67_band_59_67_auroc']:.4f} vs w56d53={r['e2e_w56_d53_band_59_67_auroc']:.4f}, w56d67={r['e2e_w56_d67_mismatch_band_59_67_auroc']:.4f}, w68d53={r['e2e_w68_d53_mismatch_band_59_67_auroc']:.4f} | "
            f"shift_pur={r['e2e_shift_clr_ep2_ap_purity']:.4f}, shift_f1={r['e2e_shift_clr_ep2_basis_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
