"""15-Second DEV Scout v13:
Tests whether an anonymous W=56 crystal (which NEVER saw vertices 59, 61, 67!) emitting its periodic
wave-train into an unordered 360-resonator D_max=67 cloud spontaneously isolates primes 59, 61, 67
beyond its own graph size and rescues [3481..4488] (59^2, 59*61, 61^2, 59*67, 61*67) from chance!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v7 import CACHE_PATH
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v10_quick import (
    fast_stage2_from_s1,
    filter_pulses_at_locked_carrier,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v9_e2e_check import (
    emit_physical_crystal_wavetrain,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_e2e import make_dev_e2e_cloud
from experiments.geometry_of_number.wave_crystal_log_sieve.worlds import (
    is_prime,
    largest_prime_factor,
    smallest_prime_factor,
)
from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    LogDirichletCavityParams,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    lock_carrier_wave,
)


def _chk(it):
    sd = it[0]
    cp = LogDirichletCavityParams(gamma_max_dir=1400.0, n_freq_dir=1152)
    c = fast_stage2_from_s1(it, "warp_gated")
    b59_c = np.array([n for n in range(3481, 4489) if (not is_prime(n)) and smallest_prime_factor(n) >= 59 and largest_prime_factor(n) <= 67], dtype=np.float64)
    b59_p = np.array([n for n in range(3481, 4489) if is_prime(n)][:80], dtype=np.float64)
    b71_c = np.array([n for n in range(5041, 6500) if (not is_prime(n)) and smallest_prime_factor(n) >= 71], dtype=np.float64)
    b71_p = np.array([n for n in range(5041, 6500) if is_prime(n)][:80], dtype=np.float64)

    l53, _, lr53, t53, ip53, _ = make_dev_e2e_cloud(sd, d_max=53, n_defects=248)
    om53, _ = lock_carrier_wave(t53, "clr", cp)
    p53 = emit_physical_crystal_wavetrain(c["r_wave"], (2.0 * np.pi) / om53, lr53, sd, r_horizon=5500.0)
    pk53 = filter_pulses_at_locked_carrier(p53, om53, cp)
    k53, _ = evolve_log_dirichlet_cavity(t53, p53, pk53, om53, "clr", True, None, cp)
    r53 = eval_unordered_euler_readout(t53, k53, om53, ip53, 53, b59_p * l53, b59_c * l53, b59_c * l53, b71_c * l53, b71_p * l53, cp)

    l67, _, lr67, t67, ip67, _ = make_dev_e2e_cloud(sd, d_max=67, n_defects=294)
    om67, _ = lock_carrier_wave(t67, "clr", cp)
    p67 = emit_physical_crystal_wavetrain(c["r_wave"], (2.0 * np.pi) / om67, lr67, sd, r_horizon=5500.0)
    pk67 = filter_pulses_at_locked_carrier(p67, om67, cp)
    k67, _ = evolve_log_dirichlet_cavity(t67, p67, pk67, om67, "clr", True, None, cp)
    r67 = eval_unordered_euler_readout(t67, k67, om67, ip67, 67, b59_p * l67, b59_c * l67, b59_c * l67, b71_c * l67, b71_p * l67, cp)
    return r67["ap_purity"], r67["basis_f1"], r53["euler_4d_hard_auroc"], r67["euler_4d_hard_auroc"], r67["rough_horizon_auroc"]


def main():
    with CACHE_PATH.open("rb") as f:
        s1 = pickle.load(f)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_chk, s1))
    pur67, f1_67, a53, a67, h71 = zip(*rows)
    print(f"W=56 Crystal -> Unordered D67 Cloud (n=24): pur67={np.mean(pur67):.5f}, f1_67={np.mean(f1_67):.5f} (1.0={sum(x==1.0 for x in f1_67)}/24)")
    print(f"  [3481..4488] (59/61/67 semiprimes): D53={np.mean(a53):.5f} -> D67={np.mean(a67):.5f} (wins={sum(b>a for a,b in zip(a53,a67))}/24)")
    print(f"  New >67-rough horizon [5041..6499] (spf>=71): D67={np.mean(h71):.5f}")


if __name__ == "__main__":
    main()
