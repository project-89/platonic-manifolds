"""10-Second Check v16: Verify 24/24 exact carrier lock on Gate-4 E2E Medium Shift
with fundamental m=1 crystal packet burst + multi-cycle overtone wave-train + stock lock_carrier_wave."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import math
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v7 import CACHE_PATH
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v10_quick import fast_stage2_from_s1
from experiments.geometry_of_number.wave_crystal_log_sieve.worlds import make_unordered_medium_shift_world
from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    LogDirichletCavityParams,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    lock_carrier_wave,
)


def emit_crystal_overtone_wavetrain(
    r_wave: np.ndarray,
    lam_med: float,
    lam_rival: float,
    seed: int,
    r_horizon: float = 4200.0,
    n_true_pulses: int = 2400,
    n_rival_pulses: int = 1600,
) -> np.ndarray:
    """Physical crystal wave-train: m=1 fundamental wave packets {r_v * lam} + multi-cycle {m * r_v * lam} + 40% rival comb."""
    rng = np.random.default_rng(seed + 77000)
    r_pos = r_wave[(r_wave > 0.75) & (r_wave < 250.0)]
    if len(r_pos) < 5:
        r_pos = np.clip(np.abs(r_wave) + 1.0, 0.8, 250.0)

    # m = 1 fundamental crystal packets (arriving first in physical propagation time)
    n_fund = min(540, n_true_pulses // 4)
    v_f = rng.integers(0, len(r_pos), size=n_fund)
    fund_pulses = r_pos[v_f] * lam_med

    # Multi-cycle periodic wave-train m >= 1 up to r_horizon
    n_over = n_true_pulses - n_fund
    v_o = rng.integers(0, len(r_pos), size=n_over)
    rv_o = r_pos[v_o]
    m_max = np.maximum((r_horizon / rv_o).astype(np.int64), 1)
    m_o = (rng.random(size=n_over) * m_max).astype(np.int64) + 1
    over_pulses = (m_o.astype(np.float64) * rv_o) * lam_med

    crystal_pulses = np.concatenate([fund_pulses, over_pulses])
    rival_pulses = rng.uniform(2.0, r_horizon, size=n_rival_pulses) * lam_rival
    pulses = np.concatenate([crystal_pulses, rival_pulses]) + rng.normal(
        0.0, 0.015 * lam_med, size=n_true_pulses + n_rival_pulses
    )
    rng.shuffle(pulses)
    return pulses


def _w(it):
    sd = it[0]
    cp = LogDirichletCavityParams(gamma_max_dir=1400.0, n_freq_dir=1152)
    c = fast_stage2_from_s1(it, "warp_gated")
    sw = make_unordered_medium_shift_world(sd, d_max=45)
    p1 = emit_crystal_overtone_wavetrain(c["r_wave"], sw.lam1, sw.lam1 * math.sqrt(2.0) * 0.79, sd + 10, r_horizon=3200.0)
    p2 = emit_crystal_overtone_wavetrain(c["r_wave"], sw.lam2, sw.lam2 * math.sqrt(2.0) * 0.79, sd + 20, r_horizon=3200.0)
    om1, pk1 = lock_carrier_wave(p1, "clr", cp)
    om2, pk2 = lock_carrier_wave(p2, "clr", cp)
    k1, _ = evolve_log_dirichlet_cavity(sw.tubes, p1, pk1, om1, "clr", True, None, cp, 0.12, 760)
    k2, _ = evolve_log_dirichlet_cavity(sw.tubes, p2, pk2, om2, "clr", True, k1, cp, 0.12, 250)
    rd = eval_unordered_euler_readout(sw.tubes, k2, om2, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cp)

    k1_un, _ = evolve_log_dirichlet_cavity(sw.tubes, p1, pk1, om1, "clr_unshifted", True, None, cp, 0.12, 760)
    k2_un, _ = evolve_log_dirichlet_cavity(sw.tubes, p2, pk2, om2, "clr_unshifted", True, k1_un, cp, 0.12, 250)
    rd_un = eval_unordered_euler_readout(sw.tubes, k2_un, om2, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cp)
    return (
        max(abs(om1 - sw.omega1_true) / sw.omega1_true, abs(om2 - sw.omega2_true) / sw.omega2_true),
        rd["ap_purity"], rd["basis_f1"], rd["euler_4d_smooth_auroc"], rd["euler_4d_hard_auroc"],
        rd_un["ap_purity"], rd_un["basis_f1"],
    )


def main():
    with CACHE_PATH.open("rb") as f:
        s1 = pickle.load(f)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_w, s1))
    cerr, pur, f1, sm, hs, upur, uf1 = zip(*rows)
    print(f"v16b Gate-4 Shift (n=24): max_om_err={np.max(cerr):.2e}, pur={np.mean(pur):.5f}, f1={np.mean(f1):.5f} (1.0={sum(x==1.0 for x in f1)}/24), sm={np.mean(sm):.5f}, hs={np.mean(hs):.5f} | unshifted pur={np.mean(upur):.4f}, f1={np.mean(uf1):.4f}")


if __name__ == "__main__":
    main()
