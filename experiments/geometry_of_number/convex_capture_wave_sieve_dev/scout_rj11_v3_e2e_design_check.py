"""DEV Scout v3 — Full End-to-End Two-Organ Design Check for R-J11 on 24 DEV Worlds (< 1250000).

Tests the complete R-J11 two-organ architecture across 24 DEV worlds:
  1. Organ 1: Metallurgical Defect-Healing Re-Anneal (`reanneal_v2_nucleate`: Cycle-1 pre-freeze channel-balanced
     lie-cauterization -> Cycle-2 smooth bell re-warm sigma_c -> sigma_heal -> sigma_c with widened exclusion
     range beta_cold / (1 + 16 w_heal) and warm shifted-CLR nucleation k_obs + k_heal * w_heal, followed by
     zero-work autonomous cold settle [t_bell, t_bell + t_settle]) + Stage-2 Rouse/lever-scaled warp-gated capture.
  2. Organ 2: High-Finesse Fabry-Perot Airy Blind Carrier Phase-Lock Polishing (`gamma_polish = 0.92`, zero oracle!)
     in both `lock_carrier_wave` and `lock_pulse_coherent_resonator_carrier`.
  3. Direct 2x2 Mechanism Ablation on (W = 84 -> D_max = 83):
       (Organ-1 Re-Anneal OFF/ON) x (Organ-2 Airy Carrier Polish OFF/ON)
     plus the 2x2 Causal Horizon Matrix ((W = 68 vs 84) x (D_max = 67 vs 83)) and 364-tube Medium Shift!
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.convex_capture_wave_sieve_dev.scout_rj11_v1_convex_and_carrier import (
    lock_carrier_wave_airy_polished,
)
from experiments.geometry_of_number.convex_capture_wave_sieve_dev.scout_rj11_v2_forensics import (
    run_stage1_cycle1_batch,
    run_stage1_cycle2_from_batch,
)
from experiments.geometry_of_number.prefreeze_scale_wave_sieve.physics import (
    LogDirichletCavityParams,
    PrefreezeScaleWaveCrystalParams,
    emit_crystal_overtone_wavetrain,
    eval_cavity_euler_on_graph,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    filter_pulses_at_locked_carrier,
    lock_carrier_wave,
    lock_pulse_coherent_resonator_carrier,
    settle_prefreeze_rouse_wave_crystal,
)
from experiments.geometry_of_number.prefreeze_scale_wave_sieve.worlds import (
    DEV_SEEDS,
    W68_SEED_OFFSET,
    W84_SEED_OFFSET,
    is_prime,
    make_e2e_medium_shift_world,
    make_e2e_unordered_cloud_world,
    make_manybody_anonymous_world,
)


def _polish_omega_on_tubes(
    omega_init: float,
    tubes: np.ndarray,
    mode: str = "clr",
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> float:
    if mode in ("fft", "frozen"):
        return omega_init
    gamma_p = 0.92
    om_g = 1.0 - gamma_p
    om_g2 = om_g * om_g
    omega = float(omega_init)
    ks_cur = np.ones(len(tubes), dtype=np.float64)
    L2_sum = max(float(np.sum(tubes * tubes)), 1.0)
    curv_airy = (2.0 * gamma_p * (1.0 + gamma_p)) / om_g2
    mob_base = 0.30 / (curv_airy * L2_sum)
    dt = 0.08
    from experiments.geometry_of_number.prefreeze_scale_wave_sieve.physics import bessel_r0
    for _ in range(260):
        for st in range(2):
            ws = omega if st == 0 else wm
            ks = ks_cur if st == 0 else km
            th = ws * tubes
            sh = np.sin(0.5 * th)
            sh2 = sh * sh
            c = 1.0 - 2.0 * sh2
            den = om_g2 + 4.0 * gamma_p * sh2
            cj = (om_g * (c - gamma_p)) / np.maximum(den, 1e-30)
            dc_dth = -(om_g * (1.0 - gamma_p * gamma_p) * np.sin(th)) / np.maximum(den * den, 1e-30)
            dcdw = dc_dth * tubes
            k_act_frac = max(float(np.mean(ks)), 0.05)
            dw = float((mob_base / k_act_frac) * np.sum(ks * dcdw))
            if mode == "simple":
                dk = 1.2 * (0.5 * (1.0 + cj)) - 0.40 * ks
            elif mode == "rational":
                dk = 1.2 * ((ks / (2.0 + ks)) * cj - (2.0 * ks) / params.r_carrier)
            else:
                dk = 1.2 * (bessel_r0(ks) * cj - (2.0 * ks) / params.r_carrier)
            if st == 0:
                wm = omega + 0.5 * dt * dw
                km = np.maximum(ks_cur + 0.5 * dt * dk, 1e-30)
            else:
                omega = omega + dt * dw
                ks_cur = np.maximum(ks_cur + dt * dk, 1e-30)
    return float(omega)


def lock_pulse_coherent_resonator_carrier_polished(
    pulses: np.ndarray,
    tubes: np.ndarray,
    mode: str = "clr",
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> Tuple[float, np.ndarray]:
    om_coarse, _ = lock_pulse_coherent_resonator_carrier(pulses, tubes, mode=mode, params=params)
    om_pol = _polish_omega_on_tubes(om_coarse, tubes, mode=mode, params=params)
    pk = filter_pulses_at_locked_carrier(pulses, om_pol, mode=mode, params=params)
    return om_pol, pk


def _eval_dev_world(seed: int) -> Dict[str, float]:
    c_params = PrefreezeScaleWaveCrystalParams()
    cav_53 = LogDirichletCavityParams()
    cav_hor = replace(
        cav_53,
        gamma_max_dir=1600.0, n_freq_dir=1536,
        gamma_max_euler=42000.0, dgamma_euler=0.50, sigma_bw_euler=15500.0,
    )

    # 1. W = 56 -> D_max = 53 (Gate 3 test)
    w56 = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    wc53 = make_e2e_unordered_cloud_world(seed, d_max=53, n_defects=248)
    ode56 = (seed * 1009 + 56 * 37) % (2 ** 31 - 1)
    c1_56 = run_stage1_cycle1_batch(56, w56.M_op, w56.obs_edges, ode56, c_params)
    s1_56_rj10 = run_stage1_cycle2_from_batch(56, w56.M_op, w56.obs_edges, c1_56, c_params, mode="rj10_only")
    s1_56_heal = run_stage1_cycle2_from_batch(56, w56.M_op, w56.obs_edges, c1_56, c_params, mode="reanneal_v2_nucleate")

    res56_rj10 = settle_prefreeze_rouse_wave_crystal(56, w56.M_op, w56.obs_edges, "prefreeze_rouse_warp_clr", ode56, c_params, s1_state=s1_56_rj10)
    res56_heal = settle_prefreeze_rouse_wave_crystal(56, w56.M_op, w56.obs_edges, "prefreeze_rouse_warp_clr", ode56, c_params, s1_state=s1_56_heal)

    om53_old, _ = lock_carrier_wave(wc53.tubes, "clr", cav_53)
    om53_new, _ = lock_carrier_wave_airy_polished(wc53.tubes, "clr", cav_53)

    def _run_e2e53(rw: np.ndarray, om: float) -> Tuple[Dict[str, float], float]:
        lam = (2.0 * math.pi) / om
        pul = emit_crystal_overtone_wavetrain(rw, lam, wc53.lam_rival, seed + 71)
        pk = filter_pulses_at_locked_carrier(pul, om, "clr", cav_53)
        kv, _ = evolve_log_dirichlet_cavity(wc53.tubes, pul, pk, om, "clr", True, None, cav_53)
        ev = eval_unordered_euler_readout(
            wc53.tubes, kv, om, wc53.is_prime_tube, 53,
            wc53.prime_4d_pulses, wc53.smooth53_4d_pulses, wc53.hard53_4d_pulses, params=cav_53,
        )
        gp = eval_cavity_euler_on_graph(wc53.tubes, kv, om, rw, w56.perm, 25, cav_53)
        return ev, gp

    ev53_rj10, gp53_rj10 = _run_e2e53(res56_rj10["r_wave"], om53_old)
    ev53_rj11, gp53_rj11 = _run_e2e53(res56_heal["r_wave"], om53_new)

    # 2. W = 68 & W = 84 -> D_max = 67 vs 83 (Gate 4 test)
    s68 = seed + W68_SEED_OFFSET
    s84 = seed + W84_SEED_OFFSET
    w68 = make_manybody_anonymous_world(s68, W=68, frac_lie=0.25, holdout_frac=0.06)
    w84 = make_manybody_anonymous_world(s84, W=84, frac_lie=0.25, holdout_frac=0.06)

    ode68 = (s68 * 1009 + 68 * 37) % (2 ** 31 - 1)
    c1_68 = run_stage1_cycle1_batch(68, w68.M_op, w68.obs_edges, ode68, c_params)
    s1_68_heal = run_stage1_cycle2_from_batch(68, w68.M_op, w68.obs_edges, c1_68, c_params, mode="reanneal_v2_nucleate")
    res68_heal = settle_prefreeze_rouse_wave_crystal(68, w68.M_op, w68.obs_edges, "prefreeze_rouse_warp_clr", ode68, c_params, s1_state=s1_68_heal)

    ode84 = (s84 * 1009 + 84 * 37) % (2 ** 31 - 1)
    c1_84 = run_stage1_cycle1_batch(84, w84.M_op, w84.obs_edges, ode84, c_params)
    s1_84_rj10 = run_stage1_cycle2_from_batch(84, w84.M_op, w84.obs_edges, c1_84, c_params, mode="rj10_only")
    s1_84_heal = run_stage1_cycle2_from_batch(84, w84.M_op, w84.obs_edges, c1_84, c_params, mode="reanneal_v2_nucleate")
    res84_rj10 = settle_prefreeze_rouse_wave_crystal(84, w84.M_op, w84.obs_edges, "prefreeze_rouse_warp_clr", ode84, c_params, s1_state=s1_84_rj10)
    res84_heal = settle_prefreeze_rouse_wave_crystal(84, w84.M_op, w84.obs_edges, "prefreeze_rouse_warp_clr", ode84, c_params, s1_state=s1_84_heal)

    wc67 = make_e2e_unordered_cloud_world(seed, d_max=67, n_defects=294)
    wc83 = make_e2e_unordered_cloud_world(seed, d_max=83, n_defects=338)
    om67_new, _ = lock_carrier_wave_airy_polished(wc67.tubes, "clr", cav_hor)
    om83_old, _ = lock_carrier_wave(wc83.tubes, "clr", cav_hor)
    om83_new, _ = lock_carrier_wave_airy_polished(wc83.tubes, "clr", cav_hor)

    def _run_hor(rw: np.ndarray, cld: Any, om: float, r_hor: float, n_tr: int, n_rv: int, tag_off: int) -> Dict[str, float]:
        lam = (2.0 * math.pi) / om
        pul = emit_crystal_overtone_wavetrain(rw, lam, cld.lam_rival, seed + tag_off, r_horizon=r_hor, n_true_pulses=n_tr, n_rival_pulses=n_rv)
        pk = filter_pulses_at_locked_carrier(pul, om, "clr", cav_hor)
        kv, _ = evolve_log_dirichlet_cavity(cld.tubes, pul, pk, om, "clr", True, None, cav_hor)
        return eval_unordered_euler_readout(
            cld.tubes, kv, om, cld.is_prime_tube, cld.d_max,
            cld.prime_4d_pulses, cld.smooth53_4d_pulses, cld.hard53_4d_pulses,
            cld.band_71_83_comp_pulses, cld.band_71_83_prime_pulses,
            cld.band_89_rough_pulses, cld.band_89_prime_pulses,
            params=cav_hor,
        )

    ev_68_67 = _run_hor(res68_heal["r_wave"], wc67, om67_new, 5500.0, 2400, 1600, 101)
    ev_68_83 = _run_hor(res68_heal["r_wave"], wc83, om83_new, 7600.0, 3000, 2000, 102)
    ev_84_67 = _run_hor(res84_heal["r_wave"], wc67, om67_new, 5500.0, 2400, 1600, 103)
    # 2x2 Mechanism Ablation on (W = 84, D_max = 83):
    ev_84_83_rj10_both = _run_hor(res84_rj10["r_wave"], wc83, om83_old, 7600.0, 3000, 2000, 104)
    ev_84_83_airy_only = _run_hor(res84_rj10["r_wave"], wc83, om83_new, 7600.0, 3000, 2000, 104)
    ev_84_83_heal_only = _run_hor(res84_heal["r_wave"], wc83, om83_old, 7600.0, 3000, 2000, 104)
    ev_84_83_rj11_both = _run_hor(res84_heal["r_wave"], wc83, om83_new, 7600.0, 3000, 2000, 104)

    # Medium shift check with Airy-polished resonator pull-in (W = 68 -> D_max = 53, 364 tubes)
    sw = make_e2e_medium_shift_world(seed, d_max=53)
    p1 = emit_crystal_overtone_wavetrain(res68_heal["r_wave"], sw.lam1, sw.lam_rival1, seed + 201, r_horizon=4200.0)
    p2 = emit_crystal_overtone_wavetrain(res68_heal["r_wave"], sw.lam2, sw.lam_rival2, seed + 202, r_horizon=4200.0)
    om1_s, pk1_s = lock_pulse_coherent_resonator_carrier_polished(p1, sw.tubes, "clr", cav_53)
    om2_s, pk2_s = lock_pulse_coherent_resonator_carrier_polished(p2, sw.tubes, "clr", cav_53)
    k1_s, _ = evolve_log_dirichlet_cavity(sw.tubes, p1, pk1_s, om1_s, "clr", True, None, cav_53, steps_override=cav_53.steps_shift_ep1)
    k2_s, _ = evolve_log_dirichlet_cavity(sw.tubes, p2, pk2_s, om2_s, "clr", True, k1_s, cav_53, steps_override=cav_53.steps_shift_ep2)
    ev_sh = eval_unordered_euler_readout(
        sw.tubes, k2_s, om2_s, sw.is_ep2_prime, 53,
        sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cav_53,
    )

    return {
        "g3_rj10_f1": ev53_rj10["basis_f1"],
        "g3_rj10_4dh": ev53_rj10["euler_4d_hard_auroc"],
        "g3_rj10_gp": gp53_rj10,
        "g3_rj11_pur": ev53_rj11["ap_purity"],
        "g3_rj11_f1": ev53_rj11["basis_f1"],
        "g3_rj11_zerr": ev53_rj11["zeta_rel_err"],
        "g3_rj11_4dh": ev53_rj11["euler_4d_hard_auroc"],
        "g3_rj11_gp": gp53_rj11,
        "cerr53_old": abs(om53_old - wc53.omega_true) / wc53.omega_true,
        "cerr53_new": abs(om53_new - wc53.omega_true) / wc53.omega_true,
        "cerr83_old": abs(om83_old - wc83.omega_true) / wc83.omega_true,
        "cerr83_new": abs(om83_new - wc83.omega_true) / wc83.omega_true,
        "h_68_67": ev_68_67["band_71_83_auroc"],
        "h_68_83": ev_68_83["band_71_83_auroc"],
        "h_84_67": ev_84_67["band_71_83_auroc"],
        "ab_rj10_b71": ev_84_83_rj10_both["band_71_83_auroc"],
        "ab_airy_b71": ev_84_83_airy_only["band_71_83_auroc"],
        "ab_heal_b71": ev_84_83_heal_only["band_71_83_auroc"],
        "ab_rj11_b71": ev_84_83_rj11_both["band_71_83_auroc"],
        "ab_rj11_f1": ev_84_83_rj11_both["basis_f1"],
        "ab_rj11_pur": ev_84_83_rj11_both["ap_purity"],
        "ab_rj11_b89": ev_84_83_rj11_both["band_89_rough_auroc"],
        "sh_cerr": max(abs(om1_s - sw.omega1_true) / sw.omega1_true, abs(om2_s - sw.omega2_true) / sw.omega2_true),
        "sh_pur": ev_sh["ap_purity"],
        "sh_f1": ev_sh["basis_f1"],
        "sh_sm": ev_sh["euler_4d_smooth_auroc"],
        "sh_hd": ev_sh["euler_4d_hard_auroc"],
    }


def main() -> None:
    t0 = time.time()
    print("=== R-J11 FULL END-TO-END TWO-ORGAN DESIGN CHECK (24 DEV WORLDS) ===", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_eval_dev_world, DEV_SEEDS))

    def _m(k: str) -> float:
        return float(np.mean([r[k] for r in rows]))

    print(
        f"[Carrier Lock] D=53: { _m('cerr53_old'):.2e} -> { _m('cerr53_new'):.2e} | "
        f"D=83: { _m('cerr83_old'):.2e} -> { _m('cerr83_new'):.2e}",
        flush=True,
    )
    print(
        f"[Gate 3 W56->D53] R-J10: f1={_m('g3_rj10_f1'):.4f} 4dh={_m('g3_rj10_4dh'):.4f} gp={_m('g3_rj10_gp'):.4f} | "
        f"R-J11: pur={_m('g3_rj11_pur'):.4f} f1={_m('g3_rj11_f1'):.4f} zerr={_m('g3_rj11_zerr'):.5f} "
        f"4dh={_m('g3_rj11_4dh'):.4f} gp={_m('g3_rj11_gp'):.4f}",
        flush=True,
    )
    print(
        f"[Gate 4A 2x2 Horizon] W68->D67={_m('h_68_67'):.4f} W68->D83={_m('h_68_83'):.4f} "
        f"W84->D67={_m('h_84_67'):.4f} -> W84->D83 (R-J11)={_m('ab_rj11_b71'):.4f} "
        f"(pur={_m('ab_rj11_pur'):.4f} f1={_m('ab_rj11_f1'):.4f} new_b89={_m('ab_rj11_b89'):.4f})",
        flush=True,
    )
    print(
        f"[Gate 4A 2x2 Mechanism Ablation on W84->D83] "
        f"RJ10_base={_m('ab_rj10_b71'):.4f} | Airy_only={_m('ab_airy_b71'):.4f} | "
        f"Heal_only={_m('ab_heal_b71'):.4f} | BOTH(RJ11)={_m('ab_rj11_b71'):.4f}",
        flush=True,
    )
    print(
        f"[Gate 4B 364-Tube Shift] max_cerr={max(r['sh_cerr'] for r in rows):.2e} "
        f"pur={_m('sh_pur'):.4f} f1={_m('sh_f1'):.4f} sm={_m('sh_sm'):.4f} hd={_m('sh_hd'):.4f}",
        flush=True,
    )
    print(f"Elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
