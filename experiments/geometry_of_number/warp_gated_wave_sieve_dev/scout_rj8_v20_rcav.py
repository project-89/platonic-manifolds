"""15-Second Check v20: Verify r_cav = 56.0 on G3 (n=24), Shift (n=24), and W68/W70 -> D67 (1200017..1200024)."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v7 import CACHE_PATH
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v10_quick import fast_stage2_from_s1
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import (
    make_e2e_medium_shift_world,
    make_e2e_unordered_cloud_world,
    make_manybody_anonymous_world,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.physics import (
    LogDirichletCavityParams,
    WarpGatedWaveCrystalParams,
    emit_crystal_overtone_wavetrain,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    filter_pulses_at_locked_carrier,
    lock_carrier_wave,
    settle_warp_gated_wave_crystal,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.run import _sub_seed


def _chk56(it):
    sd, *_ = it
    cp = LogDirichletCavityParams(r_cav=56.0)
    c = fast_stage2_from_s1(it, "warp_gated")
    wc = make_e2e_unordered_cloud_world(sd, d_max=53, n_defects=248)
    om_c, _ = lock_carrier_wave(wc.tubes, "clr", cp)
    p_wg = emit_crystal_overtone_wavetrain(c["r_wave"], (2.0 * np.pi) / om_c, wc.lam_rival, sd)
    pk_wg = filter_pulses_at_locked_carrier(p_wg, om_c, "clr", cp)
    kv_wg, _ = evolve_log_dirichlet_cavity(wc.tubes, p_wg, pk_wg, om_c, "clr", True, None, cp)
    ev3 = eval_unordered_euler_readout(
        wc.tubes, kv_wg, om_c, wc.is_prime_tube, 53,
        wc.prime_4d_pulses, wc.smooth53_4d_pulses, wc.hard53_4d_pulses,
        params=cp,
    )
    cld67 = make_e2e_unordered_cloud_world(sd, d_max=67, n_defects=294)
    om67, _ = lock_carrier_wave(cld67.tubes, "clr", cp)
    pmis = emit_crystal_overtone_wavetrain(c["r_wave"], (2.0 * np.pi) / om67, cld67.lam_rival, sd, r_horizon=5500.0)
    pkmis = filter_pulses_at_locked_carrier(pmis, om67, "clr", cp)
    kvmis, _ = evolve_log_dirichlet_cavity(cld67.tubes, pmis, pkmis, om67, "clr", True, None, cp)
    evmis = eval_unordered_euler_readout(
        cld67.tubes, kvmis, om67, cld67.is_prime_tube, 67,
        cld67.prime_4d_pulses, cld67.smooth53_4d_pulses, cld67.hard53_4d_pulses,
        cld67.band_59_67_comp_pulses, cld67.band_59_67_prime_pulses,
        params=cp,
    )

    sw = make_e2e_medium_shift_world(sd, d_max=45)
    p1 = emit_crystal_overtone_wavetrain(c["r_wave"], sw.lam1, sw.lam_rival1, sd + 10, r_horizon=3200.0)
    p2 = emit_crystal_overtone_wavetrain(c["r_wave"], sw.lam2, sw.lam_rival2, sd + 20, r_horizon=3200.0)
    om1, pk1 = lock_carrier_wave(p1, "clr", cp)
    om2, pk2 = lock_carrier_wave(p2, "clr", cp)
    k1, _ = evolve_log_dirichlet_cavity(sw.tubes, p1, pk1, om1, "clr", True, None, cp, steps_override=cp.steps_shift_ep1)
    k2, _ = evolve_log_dirichlet_cavity(sw.tubes, p2, pk2, om2, "clr", True, k1, cp, steps_override=cp.steps_shift_ep2)
    evs = eval_unordered_euler_readout(sw.tubes, k2, om2, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cp)
    return ev3["ap_purity"], ev3["basis_f1"], evmis["band_59_67_auroc"], evs["ap_purity"], evs["basis_f1"], evs["euler_4d_smooth_auroc"]


def _chk70(sd: int):
    cp = LogDirichletCavityParams(r_cav=56.0)
    w70 = make_manybody_anonymous_world(sd + 10000, W=68)
    c70 = settle_warp_gated_wave_crystal(68, 6, w70.obs_edges, "warp_gated_wave_clr", _sub_seed(sd, "G4", "c70"), WarpGatedWaveCrystalParams())
    cld67 = make_e2e_unordered_cloud_world(sd, d_max=67, n_defects=294)
    om67, _ = lock_carrier_wave(cld67.tubes, "clr", cp)
    p67 = emit_crystal_overtone_wavetrain(c70["r_wave"], (2.0 * np.pi) / om67, cld67.lam_rival, _sub_seed(sd, "G4H", "e2e_w70_d67"), r_horizon=5500.0)
    pk67 = filter_pulses_at_locked_carrier(p67, om67, "clr", cp)
    kv67, _ = evolve_log_dirichlet_cavity(cld67.tubes, p67, pk67, om67, "clr", True, None, cp)
    ev67 = eval_unordered_euler_readout(
        cld67.tubes, kv67, om67, cld67.is_prime_tube, 67,
        cld67.prime_4d_pulses, cld67.smooth53_4d_pulses, cld67.hard53_4d_pulses,
        cld67.band_59_67_comp_pulses, cld67.band_59_67_prime_pulses,
        cld67.band_71_rough_pulses, cld67.band_71_prime_pulses,
        params=cp,
    )
    return ev67["ap_purity"], ev67["basis_f1"], ev67["band_59_67_auroc"], ev67["band_71_rough_auroc"]


def main():
    with CACHE_PATH.open("rb") as f:
        s1 = pickle.load(f)
    with ProcessPoolExecutor(max_workers=8) as ex:
        r56 = list(ex.map(_chk56, s1))
        r70 = list(ex.map(_chk70, range(1200017, 1200025)))
    p3, f3, mis59, sp, sf, ssm = zip(*r56)
    p67, f67, a59, a71 = zip(*r70)
    print(f"r_cav=56 (n=24): G3 pur={np.mean(p3):.5f}, f1={np.mean(f3):.5f} | W56->D67 mismatch 59_67={np.mean(mis59):.4f} | Shift pur={np.mean(sp):.5f}, f1={np.mean(sf):.5f}, sm={np.mean(ssm):.5f}")
    print(f"  W68->D67 (1200017..1200024, n=8): pur={np.mean(p67):.5f}, f1={np.mean(f67):.5f} (1.0={sum(x==1.0 for x in f67)}/8), [3481..4488]={np.mean(a59):.5f}, [5041..6499]={np.mean(a71):.5f}")


if __name__ == "__main__":
    main()
