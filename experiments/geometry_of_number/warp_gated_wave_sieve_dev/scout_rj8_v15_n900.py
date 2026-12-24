"""10-Second Check v15: Verify 24/24 carrier lock on Gate-4 E2E Medium Shift with n_short = 900."""
from __future__ import annotations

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
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v9_e2e_check import emit_physical_crystal_wavetrain
from experiments.geometry_of_number.wave_crystal_log_sieve.worlds import make_unordered_medium_shift_world
from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    LogDirichletCavityParams,
    bessel_r0,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
)


def lock_carrier_n900(pulses: np.ndarray, mode: str, params: LogDirichletCavityParams):
    m = len(pulses)
    harms = np.arange(1, params.n_harm + 1, dtype=np.float64)[:, None]
    short_p = np.sort(pulses)[: min(900, m)]
    n_grid = 16000
    omegas = np.linspace(params.w_lo, params.w_hi, n_grid)
    scores = np.empty(n_grid, dtype=np.float64)
    for start in range(0, n_grid, 2000):
        wc = omegas[start:start + 2000]
        c_mat = np.zeros((len(wc), len(short_p)), dtype=np.float64)
        for h in range(1, params.n_harm + 1):
            c_mat += np.cos(np.outer(wc * float(h), short_p))
        c_mat /= float(params.n_harm)
        coh = (c_mat > 0.65).astype(np.float64)
        ncoh = np.maximum(np.sum(coh, axis=1), 1.0)
        s2 = np.maximum(np.sum(coh * np.cos(np.outer(0.5 * wc, short_p)), axis=1) / ncoh, 0.0)
        s3 = np.maximum(np.sum(coh * np.cos(np.outer((1.0 / 3.0) * wc, short_p)), axis=1) / ncoh, 0.0)
        oct_pen = 0.28 * (s2 * s2 + s3 * s3)
        if mode in ("clr", "rational"):
            sc = np.mean(np.maximum(c_mat - 4.0 / params.r_carrier, 0.0), axis=1) - oct_pen
        else:
            sc = np.mean(c_mat, axis=1) - oct_pen
        scores[start:start + 2000] = sc
    omega = float(omegas[int(np.argmax(scores))])
    k_out = np.ones(m, dtype=np.float64)
    for sub_p, steps in ((short_p, 120), (pulses, 180)):
        ks_cur = np.ones(len(sub_p), dtype=np.float64) if len(sub_p) != m else k_out
        sx2 = float(np.mean(sub_p ** 2) * ((params.n_harm + 1) * (2 * params.n_harm + 1) / 6.0))
        mob_w = 0.045 / max(sx2 * len(sub_p), 1.0)
        dt = 0.035
        for _ in range(steps):
            for st in range(2):
                ws = omega if st == 0 else wm
                ks = ks_cur if st == 0 else km
                ph = harms * ws * sub_p[None, :]
                cj = np.mean(np.cos(ph), axis=0)
                dcdw = -np.mean(harms * sub_p[None, :] * np.sin(ph), axis=0)
                dw = float(mob_w * np.sum(ks * dcdw))
                if mode == "simple":
                    dk = 1.2 * (0.5 * (1.0 + cj)) - 0.40 * ks
                else:
                    dk = 1.2 * (bessel_r0(ks) * cj - (2.0 * ks) / params.r_carrier)
                if st == 0:
                    wm = omega + dt * dw
                    km = np.maximum(ks_cur + dt * dk, 1e-30)
                    dw1, dk1 = dw, dk
                else:
                    omega += 0.5 * dt * (dw1 + dw)
                    ks_cur = np.maximum(ks_cur + 0.5 * dt * (dk1 + dk), 1e-30)
        if len(sub_p) == m:
            k_out = ks_cur
    return float(omega), k_out


def _w(it):
    sd = it[0]
    cp = LogDirichletCavityParams(gamma_max_dir=1400.0, n_freq_dir=1152)
    c = fast_stage2_from_s1(it, "warp_gated")
    sw = make_unordered_medium_shift_world(sd, d_max=45)
    p1 = emit_physical_crystal_wavetrain(c["r_wave"], sw.lam1, sw.lam1 * math.sqrt(2.0) * 0.79, sd + 10, r_horizon=3200.0)
    p2 = emit_physical_crystal_wavetrain(c["r_wave"], sw.lam2, sw.lam2 * math.sqrt(2.0) * 0.79, sd + 20, r_horizon=3200.0)
    om1, pk1 = lock_carrier_n900(p1, "clr", cp)
    om2, pk2 = lock_carrier_n900(p2, "clr", cp)
    k1, _ = evolve_log_dirichlet_cavity(sw.tubes, p1, pk1, om1, "clr", True, None, cp, 0.12, 760)
    k2, _ = evolve_log_dirichlet_cavity(sw.tubes, p2, pk2, om2, "clr", True, k1, cp, 0.12, 250)
    rd = eval_unordered_euler_readout(sw.tubes, k2, om2, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cp)
    return abs(om2 - sw.omega2_true) / sw.omega2_true, rd["ap_purity"], rd["basis_f1"], rd["euler_4d_smooth_auroc"], rd["euler_4d_hard_auroc"]


def main():
    with CACHE_PATH.open("rb") as f:
        s1 = pickle.load(f)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_w, s1))
    cerr, pur, f1, sm, hs = zip(*rows)
    print(f"n900 Gate-4 Shift (n=24): max_om2_err={np.max(cerr):.2e}, pur={np.mean(pur):.5f}, f1={np.mean(f1):.5f} (1.0={sum(x==1.0 for x in f1)}/24), sm={np.mean(sm):.5f}, hs={np.mean(hs):.5f}")


if __name__ == "__main__":
    main()
