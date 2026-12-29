"""DEV Scout v4 — Fast 12-world verification of Gate-2 `simple_leaky_ac` and Gate-3 `e2e_organ1_frozen_k_clr`
full-trajectory living-bond controls on DEV_SEEDS (< 1250000)."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
from typing import Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.convex_capture_wave_sieve.physics import (
    ConvexCaptureWaveCrystalParams,
    LogDirichletCavityParams,
    emit_crystal_overtone_wavetrain,
    eval_cavity_euler_on_graph,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    filter_pulses_at_locked_carrier,
    lock_carrier_wave,
    run_conformal_stage1_cycle1_batch,
    run_conformal_stage1_from_cycle1_batch,
    settle_convex_capture_wave_crystal,
)
from experiments.geometry_of_number.convex_capture_wave_sieve.run import _sub_seed
from experiments.geometry_of_number.convex_capture_wave_sieve.worlds import (
    DEV_SEEDS,
    make_e2e_unordered_cloud_world,
    make_manybody_anonymous_world,
)


def check_one(seed: int) -> Tuple[float, float, float, float, float]:
    w = make_manybody_anonymous_world(seed, W=56)
    wc = make_e2e_unordered_cloud_world(seed, d_max=53, n_defects=248)
    cp = ConvexCaptureWaveCrystalParams()
    vp = LogDirichletCavityParams()
    oseed = _sub_seed(seed, "G2", "ode_init")
    c1 = run_conformal_stage1_cycle1_batch(56, w.M_op, w.obs_edges, "clr", oseed, cp)
    s1_ra = run_conformal_stage1_from_cycle1_batch(56, w.M_op, w.obs_edges, c1, "clr", cp, use_reanneal=True)
    r_ra = settle_convex_capture_wave_crystal(56, w.M_op, w.obs_edges, "reannealed_rouse_warp_clr", oseed, cp, s1_state=s1_ra)
    r_ac = settle_convex_capture_wave_crystal(56, w.M_op, w.obs_edges, "simple_leaky_ac", oseed, cp)
    r_fr = settle_convex_capture_wave_crystal(56, w.M_op, w.obs_edges, "frozen_k", oseed, cp)
    sv_ra = eval_log_dirichlet_chi2_sieve(r_ra["r_wave"], w.perm, w.true_int, n_start=25)
    sv_ac = eval_log_dirichlet_chi2_sieve(r_ac["r_wave"], w.perm, w.true_int, n_start=25)
    om, _ = lock_carrier_wave(wc.tubes, "clr", vp, airy_polish=True)
    lam = 2.0 * np.pi / om
    pseed = _sub_seed(seed, "G3", "wavetrain")

    def e2e(rw: np.ndarray) -> float:
        p = emit_crystal_overtone_wavetrain(rw, lam, wc.lam_rival, pseed)
        pk = filter_pulses_at_locked_carrier(p, om, "clr", vp)
        kv, _ = evolve_log_dirichlet_cavity(wc.tubes, p, pk, om, "clr", True, None, vp)
        ev = eval_unordered_euler_readout(
            wc.tubes, kv, om, wc.is_prime_tube, 53,
            wc.prime_4d_pulses, wc.smooth53_4d_pulses, wc.hard53_4d_pulses, params=vp,
        )
        gp = eval_cavity_euler_on_graph(wc.tubes, kv, om, rw, w.perm, 25, vp)
        return 0.5 * (ev["selectivity"] + 0.5 * (ev["euler_4d_hard_auroc"] + gp))

    return sv_ra["log_prime_auroc"], sv_ac["log_prime_auroc"], e2e(r_ra["r_wave"]), e2e(r_ac["r_wave"]), e2e(r_fr["r_wave"])


def main() -> None:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(check_one, DEV_SEEDS[6:18]))
    arr = np.array(out)
    print(f"Elapsed: {time.time() - t0:.1f}s")
    print(f"G2 RA vs simple_leaky_ac: {np.mean(arr[:, 0]):.5f} vs {np.mean(arr[:, 1]):.5f} | wins: {int(np.sum(arr[:, 0] > arr[:, 1] + 1e-14))}/12")
    print(f"G3 RA vs e2e_organ1_simple_ac: {np.mean(arr[:, 2]):.5f} vs {np.mean(arr[:, 3]):.5f} | wins: {int(np.sum(arr[:, 2] > arr[:, 3] + 1e-14))}/12")
    print(f"G3 RA vs e2e_organ1_frozen_k:  {np.mean(arr[:, 2]):.5f} vs {np.mean(arr[:, 4]):.5f} | wins: {int(np.sum(arr[:, 2] > arr[:, 4] + 1e-14))}/12")


if __name__ == "__main__":
    main()
