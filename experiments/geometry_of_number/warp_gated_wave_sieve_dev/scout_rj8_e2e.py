"""DEV Scout v2 (End-to-End Two-Organ Bridge + Horizon Shift) for Experiment R-J8.

Strictly uses DEV seeds < 1300000 (1200001..1200024).
Tests:
1. Blind carrier locking directly onto the UNORDERED 300/360-resonator cloud (83% non-integer defects,
   ZERO external integer training pulses!).
2. End-to-end excitation of the unordered logarithmic Dirichlet cavity solely by Organ 1's settled
   anonymous 56-node / 72-node crystal wave coordinates {r_v^wave} (+ 40% rival-comb noise + jitter).
3. Multi-bounce Dirichlet spectral bandwidth check (gamma_max_dir = 1400, n_freq_dir = 1152) on
   boundary primes p = 53 and p = 67.
4. Exact horizon rescue: W = 56 -> D_max = 53 vs W = 72 -> D_max = 67 on [3481..4488] (>53-rough,
   <=67-smooth composites: 59^2, 59*61, 61^2, 59*67, 61*67) vs new >67-rough horizon [5041..6499]!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry_of_number.wave_crystal_log_sieve.worlds import (
    is_prime,
    largest_prime_factor,
    make_manybody_anonymous_world,
    smallest_prime_factor,
)
from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    LogDirichletCavityParams,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    evolve_spatial_cascade_baseline,
    lock_carrier_wave,
    settle_closed_loop_wave_crystal,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v1 import (
    settle_warp_gated_dev,
)


def make_dev_e2e_cloud(seed: int, d_max: int = 53, n_defects: int = 248):
    rng = np.random.default_rng(seed + 50000)
    lam0 = float(rng.uniform(1.35, 2.45))
    omega_true = (2.0 * math.pi) / lam0
    irr = float(rng.choice([math.sqrt(2.0) * 0.83, (math.sqrt(5.0) - 1.0) * 1.17, math.pi / 2.37]))
    lam_rival = lam0 * irr

    int_ratios = np.arange(2, d_max + 1, dtype=np.float64)
    defects = []
    while len(defects) < n_defects:
        cand = float(rng.uniform(2.08, float(d_max) - 0.08))
        if abs(cand - round(cand)) >= 0.08:
            defects.append(cand)
    raw_tubes = np.concatenate([int_ratios, np.array(defects, dtype=np.float64)]) * lam0
    raw_labels = np.concatenate([np.arange(2, d_max + 1, dtype=np.int64), np.full(n_defects, -1, dtype=np.int64)])
    raw_isp = np.array([bool(d > 0 and is_prime(int(d))) for d in raw_labels], dtype=bool)
    perm_t = rng.permutation(len(raw_tubes))
    return lam0, omega_true, lam_rival, raw_tubes[perm_t], raw_isp[perm_t], raw_labels[perm_t]


def synthesize_e2e_pulses_from_crystal(r_wave: np.ndarray, lam_est_cloud: float, lam_rival: float, seed: int):
    """Convert Organ 1's emergent crystal coordinates r_wave into physical cavity pulses + 40% rival comb."""
    rng = np.random.default_rng(seed + 77000)
    r_pos = r_wave[r_wave > 1.45]
    if len(r_pos) < 5:
        r_pos = np.abs(r_wave) + 2.0
    # Tile crystal coordinates across physical pulse bursts + 1.2% physical jitter + 40% rival-comb decoys
    reps = int(math.ceil(1800.0 / max(1, len(r_pos))))
    crystal_p = np.tile(r_pos, reps)[:1800] * lam_est_cloud
    n_lie = 1200  # exact 40% corruption (1200 / 3000)
    rival_p = rng.uniform(2.0, 75.0, size=n_lie) * lam_rival
    pulses = np.concatenate([crystal_p, rival_p]) + rng.normal(0.0, 0.012 * lam_est_cloud, size=1800 + n_lie)
    rng.shuffle(pulses)
    return pulses


def eval_euler_on_graph_vertices(
    tubes: np.ndarray,
    kv: np.ndarray,
    omega_est: float,
    r_wave: np.ndarray,
    perm: np.ndarray,
    n_start: int,
    params: LogDirichletCavityParams,
) -> float:
    """Use Organ 2's settled unordered cavity Euler-product wave to classify Organ 1's unseen graph vertices!"""
    W = len(r_wave)
    p_pulses, c_pulses = [], []
    lam_est = (2.0 * math.pi) / omega_est
    for nv in range(n_start, W + 1):
        if math.gcd(nv, 6) != 1:
            continue
        rv = max(float(r_wave[int(perm[nv - 1])]), 0.5)
        if is_prime(nv):
            p_pulses.append(rv * lam_est)
        else:
            c_pulses.append(rv * lam_est)
    ap = 1.0 - np.exp(-params.alpha_abs * np.maximum(kv, 0.0))
    u_cav = np.log(np.maximum(tubes / lam_est, 1.2))
    sig_e = params.sigma_euler
    g_e = np.arange(0.0, params.gamma_max_euler, params.dgamma_euler, dtype=np.float64)
    w_e = np.exp(-0.5 * ((g_e / params.sigma_bw_euler) ** 2))
    w_e[0] *= 0.5
    w_e /= float(np.sum(w_e))
    s_e = sig_e + 1j * g_e
    z_prod = np.ones_like(s_e, dtype=np.complex128)
    z_lin = np.zeros_like(s_e, dtype=np.complex128)
    for a in range(len(tubes)):
        if ap[a] > 1e-3:
            term = ap[a] * np.exp(-s_e * u_cav[a])
            z_prod /= (1.0 - term)
            z_lin += term
    z_comp = z_prod - 1.0 - z_lin
    wz_re, wz_im = w_e * z_comp.real, w_e * z_comp.imag

    def _echo(arr):
        ut = np.log(np.maximum(np.asarray(arr) / lam_est, 1.15))
        ph = np.outer(g_e, ut)
        return np.exp(sig_e * ut) * (wz_re @ np.cos(ph) - wz_im @ np.sin(ph))

    pe, ce = -_echo(p_pulses), -_echo(c_pulses)
    wins = sum(float(np.sum(p > ce)) + 0.5 * float(np.sum(p == ce)) for p in pe)
    return float(wins / max(1, len(pe) * len(ce)))


def _run_one_e2e_seed(sd: int):
    cav_params = LogDirichletCavityParams(gamma_max_dir=1400.0, n_freq_dir=1152)
    p4d = np.array([n for n in range(1001, 2809) if is_prime(n)][:80], dtype=np.float64)
    sm4d = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and largest_prime_factor(n) <= 53][:100], dtype=np.float64)
    hs4d = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and smallest_prime_factor(n) >= 17 and largest_prime_factor(n) <= 53], dtype=np.float64)

    band_59_67_comp = np.array([n for n in range(3481, 4489) if (not is_prime(n)) and smallest_prime_factor(n) >= 59 and largest_prime_factor(n) <= 67], dtype=np.float64)
    band_59_67_prime = np.array([n for n in range(3481, 4489) if is_prime(n)][:60], dtype=np.float64)
    band_71_rough = np.array([n for n in range(5041, 6500) if (not is_prime(n)) and smallest_prime_factor(n) >= 71], dtype=np.float64)
    band_71_prime = np.array([n for n in range(5041, 6500) if is_prime(n)][:60], dtype=np.float64)

    w56 = make_manybody_anonymous_world(sd, W=56)
    lam0, om_true, lam_riv, tubes53, isp53, _ = make_dev_e2e_cloud(sd, d_max=53, n_defects=248)
    om_cloud, _ = lock_carrier_wave(tubes53, mode="clr", params=cav_params)
    car_err = abs(om_cloud - om_true) / om_true
    lam_est_cloud = (2.0 * math.pi) / om_cloud

    c_wg = settle_warp_gated_dev(w56.W, w56.M_op, w56.obs_edges, sd, mode="warp_gated")
    pulses_wg = synthesize_e2e_pulses_from_crystal(c_wg["r_wave"], lam_est_cloud, lam_riv, sd)
    om_p, pk_wg = lock_carrier_wave(pulses_wg, mode="clr", params=cav_params)
    kv_wg, _ = evolve_log_dirichlet_cavity(tubes53, pulses_wg, pk_wg, om_p, mode="clr", params=cav_params)
    rd_wg = eval_unordered_euler_readout(
        tubes53, kv_wg, om_p, isp53, 53,
        p4d * lam0, sm4d * lam0, hs4d * lam0,
        band_59_67_comp * lam0, band_59_67_prime * lam0,
        params=cav_params,
    )
    gp_wg = eval_euler_on_graph_vertices(tubes53, kv_wg, om_p, c_wg["r_wave"], w56.perm, 25, cav_params)

    c_rj7 = settle_closed_loop_wave_crystal(w56.W, w56.M_op, w56.obs_edges, "closed_loop_wave_clr", sd)
    pulses_rj7 = synthesize_e2e_pulses_from_crystal(c_rj7["r_wave"], lam_est_cloud, lam_riv, sd)
    om_r, pk_r = lock_carrier_wave(pulses_rj7, mode="clr", params=cav_params)
    kv_r, _ = evolve_log_dirichlet_cavity(tubes53, pulses_rj7, pk_r, om_r, mode="clr", params=cav_params)
    rj7_gp = eval_euler_on_graph_vertices(tubes53, kv_r, om_r, c_rj7["r_wave"], w56.perm, 25, cav_params)

    c_ol = settle_closed_loop_wave_crystal(w56.W, w56.M_op, w56.obs_edges, "open_loop_no_backaction_clr", sd)
    pulses_ol = synthesize_e2e_pulses_from_crystal(c_ol["r_wave"], lam_est_cloud, lam_riv, sd)
    om_o, pk_o = lock_carrier_wave(pulses_ol, mode="clr", params=cav_params)
    kv_o, _ = evolve_log_dirichlet_cavity(tubes53, pulses_ol, pk_o, om_o, mode="clr", params=cav_params)
    rd_ol = eval_unordered_euler_readout(tubes53, kv_o, om_o, isp53, 53, p4d * lam0, sm4d * lam0, hs4d * lam0, params=cav_params)

    w72 = make_manybody_anonymous_world(sd, W=72)
    lam0_67, _, lam_riv_67, tubes67, isp67, _ = make_dev_e2e_cloud(sd, d_max=67, n_defects=294)
    om_c67, _ = lock_carrier_wave(tubes67, mode="clr", params=cav_params)
    c72 = settle_warp_gated_dev(w72.W, w72.M_op, w72.obs_edges, sd, mode="warp_gated")
    pulses67 = synthesize_e2e_pulses_from_crystal(c72["r_wave"], (2.0 * math.pi) / om_c67, lam_riv_67, sd)
    om_p67, pk67 = lock_carrier_wave(pulses67, mode="clr", params=cav_params)
    kv67, _ = evolve_log_dirichlet_cavity(tubes67, pulses67, pk67, om_p67, mode="clr", params=cav_params)
    rd67 = eval_unordered_euler_readout(
        tubes67, kv67, om_p67, isp67, 67,
        band_59_67_prime * lam0_67, sm4d * lam0_67, band_59_67_comp * lam0_67,
        band_71_rough * lam0_67, band_71_prime * lam0_67,
        params=cav_params,
    )
    return (
        car_err,
        rd_wg["ap_purity"],
        rd_wg["basis_f1"],
        rd_wg["zeta_rel_err"],
        rd_wg["euler_4d_hard_auroc"],
        gp_wg,
        rj7_gp,
        rd_ol["basis_f1"],
        rd_ol["euler_4d_hard_auroc"],
        rd_wg["rough_horizon_auroc"],
        rd67["euler_4d_hard_auroc"],
        rd67["rough_horizon_auroc"],
        rd67["basis_f1"],
    )


def main():
    seeds = list(range(1200001, 1200025))
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_run_one_e2e_seed, seeds))

    car_errs, wg_pur, wg_f1, wg_zeta, wg_4dh, wg_gp, rj7_gp, ol_f1, ol_4dh, h53_on_59, h67_on_59, h67_on_71, f1_67 = zip(*rows)
    print(f"Blind cloud carrier lock rel_err (83% defects, 0 pulses!, n=24): mean={np.mean(car_errs):.2e}, max={np.max(car_errs):.2e}")
    print(f"E2E W=56->D53 Warp-Gated (n=24): purity={np.mean(wg_pur):.5f}, basis_f1={np.mean(wg_f1):.5f} (1.0: {sum(x==1.0 for x in wg_f1)}/24), zeta_err={np.mean(wg_zeta):.5f}")
    print(f"  4D hard AUROC={np.mean(wg_4dh):.5f} (vs Open-Loop E2E f1={np.mean(ol_f1):.4f}, 4dh={np.mean(ol_4dh):.4f})")
    print(f"  Graph-vertex Euler AUROC: Warp-Gated={np.mean(wg_gp):.4f} vs R-J7 Fixed-Clock={np.mean(rj7_gp):.4f}")
    print("Horizon Shift [3481..4488] (59/61/67 composites, n=24):")
    print(f"  D_max=53 E2E AUROC={np.mean(h53_on_59):.4f} -> D_max=67 E2E AUROC={np.mean(h67_on_59):.4f} (D67 basis_f1={np.mean(f1_67):.5f})")
    print(f"  New >67-rough horizon [5041..6499] (spf>=71) AUROC={np.mean(h67_on_71):.4f}")


if __name__ == "__main__":
    main()
