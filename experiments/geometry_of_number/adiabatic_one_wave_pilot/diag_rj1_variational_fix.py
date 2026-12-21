"""Fast 2-minute DEV verification of the TWO exact variational/dimensional fixes:
1. Exact variational dK_wave/dt = eta_k_wave * w_gate(t) * env_{ij}(t) * (R_0(K) c - 2K/r)
   (with w_gate = 0.05 during local lock -> gentle 0.06 symmetry breaking, never melting Kw_pool in Round 1!)
   on galois7 & mirror 50/50 clashes (live_pool vs discrete_pool vs live_single vs frozen).
2. Dimensionless cooling time T_cool(W) = 24.0 * (W / 30), T_k_ar_start(W) = T_cool(W) + 2.0, k_reaw_floor = 0.0
   (ZERO CLAMPS!) on Z_42 (25% lies) and Z_30 (35% lies)!
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.adiabatic_one_wave.physics import (
    AdiabaticOneWaveParams,
    _smooth_step,
    demodulate_and_grad,
    make_init_bundle,
    run_adiabatic_one_wave,
    skew_eigh_batch,
    universal_ell_unit,
)
from experiments.geometry_of_number.adiabatic_one_wave.run import _eval_metrics, _sub_seed
from experiments.geometry_of_number.adiabatic_one_wave.worlds import (
    DEV_SEEDS,
    make_disjoint_z30_world,
    make_disjoint_z42_world,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import bessel_r0, clr_cost_exact


def _auroc_sym(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    a = wins / max(1, len(pos) * len(neg))
    return max(a, 1.0 - a)


def _run_two_wave_vfix(x_cand, Q_cand, D, W_orig, mode, rng, R_b=8, n_rounds=2, theta0=0.45):
    M = len(x_cand)
    n_tr = M // 2
    x = np.broadcast_to(x_cand[None, :], (R_b, M)).copy()
    Q = np.broadcast_to(Q_cand[None, :, :], (R_b, M, D)).copy()
    pair_mask = np.ones((M, M), dtype=np.float64) - np.eye(M, dtype=np.float64)
    for k in range(n_tr):
        pair_mask[2 * k, 2 * k + 1] = 0.0
        pair_mask[2 * k + 1, 2 * k] = 0.0
    pair_mask3 = pair_mask[None, :, :]
    ti, tj = np.triu_indices(M, k=1)
    act = pair_mask[ti, tj] > 0.5
    triu_i, triu_j = ti[act], tj[act]

    params = AdiabaticOneWaveParams()
    w_s = params.w_scale_for(W_orig) * 0.5
    ell_unit = universal_ell_unit(W_orig, params.ell_mult)
    eta_om_glob_eff = params.eta_om_global_for(W_orig)
    eta_Om_local_unit = params.eta_om_local_unit_for(W_orig)
    diffx = x[:, :, None] - x[:, None, :]
    sx = np.maximum(np.std(x_cand[::2]), 1e-3)
    sx_vec = max(sx, 0.1)
    sx2 = max(sx_vec * sx_vec, 0.25)
    a_step = sx * ell_unit
    om_std0 = theta0 / max(a_step * math.sqrt(D), 1e-3)
    om_std1 = 0.20 / max(a_step * math.sqrt(D), 1e-3)
    dt = 0.010

    Kw_pool = np.full((M, M), 1.0, dtype=np.float64)
    rounds = 1 if mode in ("live_single", "frozen") else n_rounds
    best_Om = None
    best_Kw = None
    T_rg_end = params.T_lock_end + 0.75 * (params.T_win_open_end - params.T_lock_end)

    for rd in range(rounds):
        cur_std = om_std0 if rd == 0 else om_std1
        Om_raw = rng.normal(0.0, cur_std, size=(R_b, D, D))
        Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()
        t_start, t_end = 54.0, (102.0 if rd == 0 else 96.0)
        n_steps = int(round((t_end - t_start) / dt))

        def sched(t_phys: float):
            u_rg, _ = _smooth_step(t_phys, params.T_lock_end, T_rg_end)
            m_rg = float(W_orig) ** u_rg
            bl_frac, _ = _smooth_step(t_phys, T_rg_end, params.T_win_open_end)
            win_alpha = 1.0 - bl_frac
            if t_phys < params.T_wave_on + 1.0:
                w_gate = params.w_lock_gate * _smooth_step(t_phys, params.T_wave_on, params.T_wave_on + 1.0)[0]
            else:
                w_gate = params.w_lock_gate + (1.0 - params.w_lock_gate) * _smooth_step(t_phys, params.T_gate_open_start, params.T_gate_open_end)[0]
            # EXACT VARIATIONAL RATE: eta_k_wave * w_gate (so 0.06 during local lock, smoothly ramping to 1.20!)
            ekw_t = params.eta_k_wave * w_gate
            f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
            inv_eta = max(1e-9, w_gate * ((1.0 - f_glob) * (m_rg * m_rg) / eta_Om_local_unit + f_glob / eta_om_glob_eff))
            eta_om_t = 1.0 / inv_eta if w_gate > 0.0 else 0.0
            return w_gate, win_alpha, m_rg, eta_om_t, ekw_t

        def derivs_m(Om_, Kw_p, Kw_r, w_gate, win_alpha, m_rg, eta_om_t, ekw_t):
            dOm = np.zeros_like(Om_)
            dKp = np.zeros_like(Kw_p)
            dKr = np.zeros_like(Kw_r)
            if w_gate <= 0.0:
                return dOm, dKp, dKr
            if win_alpha > 0.0:
                ell_b = sx * ell_unit * m_rg
                env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
            else:
                env = np.ones_like(diffx)
            W_pair = (w_s * w_gate) * pair_mask3 * Kw_p * env
            _, c_wave, _, _, gOm_raw = demodulate_and_grad(x, Q, Om_, W_pair)
            if win_alpha > 0.0:
                f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
                inv_eta_b = w_gate * (
                    (1.0 - f_glob) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit
                    + f_glob * sx2 / eta_om_glob_eff
                )
                dOm = (1.0 / max(1e-9, inv_eta_b)) * gOm_raw
            else:
                dOm = eta_om_t * gOm_raw
            if ekw_t > 0.0 and mode != "frozen":
                cw_u = c_wave[:, triu_i, triu_j]
                env_u = env[:, triu_i, triu_j]
                if mode in ("live_pool", "live_single"):
                    kw_u = Kw_p[:, triu_i, triu_j]
                    dk = ekw_t * env_u * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
                    dKp[:, triu_i, triu_j] = dk
                    dKp[:, triu_j, triu_i] = dk
                elif mode == "discrete_pool":
                    kw_u = Kw_r[:, triu_i, triu_j]
                    dk = ekw_t * env_u * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
                    dKr[:, triu_i, triu_j] = dk
                    dKr[:, triu_j, triu_i] = dk
            return dOm, dKp, dKr

        for step in range(n_steps):
            t1 = t_start + step * dt
            t2 = t1 + 0.5 * dt
            dOm1, dKp1, dKr1 = derivs_m(Omega, Kw_phys, Kw_rec, *sched(t1))
            Omm = Omega + 0.5 * dt * dOm1
            Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
            Kpm = Kw_phys + 0.5 * dt * dKp1
            Krm = Kw_rec + 0.5 * dt * dKr1
            dOm2, dKp2, dKr2 = derivs_m(Omm, Kpm, Krm, *sched(t2))
            Omega = Omega + dt * dOm2
            Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
            Kw_phys = Kw_phys + dt * dKp2
            Kw_rec = Kw_rec + dt * dKr2

        Kw_eff = Kw_rec if mode == "discrete_pool" else Kw_phys
        _, c_fin, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_b, M, M)))
        F_w = 0.5 * w_s * np.sum(pair_mask3 * (Kw_eff * c_fin - clr_cost_exact(Kw_eff, params.r_wave)), axis=(1, 2))
        b_idx = int(np.argmax(F_w))
        best_Om = Omega[b_idx].copy()
        best_Kw = Kw_eff[b_idx].copy()
        alive = (F_w > 0.0) & (np.mean(Kw_eff * pair_mask3, axis=(1, 2)) > 0.05)
        if rd == 0:
            Kw_pool = best_Kw.copy()
        else:
            Kw_pool = np.mean(Kw_eff[alive], axis=0) if np.any(alive) else best_Kw.copy()

    _, c_b, _, _, _ = demodulate_and_grad(x_cand[None, :], Q_cand[None, :, :], best_Om[None, :, :], np.zeros((1, M, M)))
    cand_score = np.sum(pair_mask * c_b[0], axis=1) if mode == "frozen" else np.sum(pair_mask * best_Kw, axis=1)
    sc_sorted = np.sort(cand_score)[::-1]
    gaps = sc_sorted[:-1] - sc_sorted[1:]
    t1_cut = int(np.argmax(gaps)) + 1
    t1_gap = float(gaps[t1_cut - 1] / max(sc_sorted[0] - sc_sorted[-1], 1e-12))
    return {"Omega": best_Om, "K_wave": best_Kw, "cand_score": cand_score, "t1_cut": t1_cut, "t1_gap": t1_gap}


def _w_clash(args):
    clash, seed = args
    params = AdiabaticOneWaveParams(T_cool=24.0, T_k_ar_start=26.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    w = make_disjoint_z30_world(seed, 0.25, 0.25)
    ib = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g2", "init")), params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    inv_perm = np.argsort(w.perm)
    rival_map = np.array([int(w.perm[(((7 * (int(inv_perm[s]) + 1) + 1) % w.W or w.W) if clash == "galois7" else (w.W + 1 - (int(inv_perm[s]) + 1))) - 1]) for s in range(w.W)], dtype=np.int64)
    tr_idx = np.flatnonzero(w.wave_train_mask)
    rng_mix = np.random.default_rng(seed ^ (0x7777 if clash == "galois7" else 0x8888))
    x_cand = np.zeros(2 * len(tr_idx))
    Q_cand = np.zeros((2 * len(tr_idx), w.D_compact))
    is_p0 = np.zeros(2 * len(tr_idx), dtype=np.int64)
    slot_p0 = np.zeros(len(tr_idx), dtype=np.int64)
    for k, site in enumerate(tr_idx):
        flip = int(rng_mix.integers(0, 2))
        slot_p0[k] = flip
        rs = int(rival_map[site])
        x_cand[2 * k] = x_cand[2 * k + 1] = r_dec["x"][site]
        if flip == 0:
            Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k] = r_dec["Q"][site], r_dec["Q"][rs], 1
        else:
            Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k + 1] = r_dec["Q"][rs], r_dec["Q"][site], 1
    out = {"clash": clash, "seed": seed}
    p0_set = set(int(u) for u in range(len(is_p0)) if is_p0[u] == 1)
    p1_set = set(int(u) for u in range(len(is_p0)) if is_p0[u] == 0)
    for mode in ("live_pool", "discrete_pool", "live_single", "frozen"):
        res = _run_two_wave_vfix(x_cand, Q_cand, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321))
        sc = res["cand_score"]
        auc = _auroc_sym(sc, is_p0)
        picks = np.array([0 if sc[2 * k] >= sc[2 * k + 1] else 1 for k in range(len(tr_idx))])
        acc0, acc1 = float(np.mean(picks == slot_p0)), float(np.mean(picks != slot_p0))
        pb = 0 if acc0 >= acc1 else 1
        pa = max(acc0, acc1)
        top_set = set(int(u) for u in np.argsort(sc)[::-1][:res["t1_cut"]])
        t1x = (top_set == p0_set) or (top_set == p1_set)
        chosen_Q = np.array([Q_cand[2 * k + picks[k]] for k in range(len(tr_idx))])
        ev, V = skew_eigh_batch(res["Omega"][None, :, :])
        ev, V = ev[0], V[0]
        U_tr = ((np.exp(-1j * r_dec["x"][tr_idx, None] * ev[None, :]) * (chosen_Q @ V.conj())) @ V.T).real
        q_sum = np.sum(U_tr, axis=0)
        nrm = float(np.linalg.norm(q_sum))
        ht = 0.0
        if nrm > 1e-12:
            psi = ((np.exp(1j * r_dec["x"][:, None] * ev[None, :]) * (V.conj().T @ (q_sum / nrm))[None, :]) @ V.T).real
            x2q = sum(1 for i in w.wave_held_sites if int(np.argmax(r_dec["Q"] @ psi[int(i)])) == (int(i) if pb == 0 else int(rival_map[int(i)])))
            q2x = sum(1 for i in w.wave_held_sites if int(np.argmax(psi @ r_dec["Q"][int(i) if pb == 0 else int(rival_map[int(i)])])) == int(i))
            ht = 0.5 * (x2q + q2x) / len(w.wave_held_sites)
        out[mode] = {"auc": auc, "pa": pa, "ht": ht, "t1x": t1x, "gap": res["t1_gap"], "b": pb}
    return out


def _w_z42_scaled_cool(seed):
    # Dimensionless open-line cooling scaled by W/30 = 1.4: T_cool=34.0, T_k_ar_start=36.0, span=10.0, T_wave_on=60.0, k_reaw_floor=0.0!
    p = AdiabaticOneWaveParams(
        T_cool=34.0, T_k_ar_start=36.0, T_k_ar_span=10.0, k_reaw_floor=0.0,
        T_wave_on=60.0, T_lock_end=68.0, T_win_open_end=84.0,
        T_gate_open_start=68.0, T_gate_open_end=84.0, T_kw_start=84.0, T_kw_span=4.0, T_end=108.0,
    )
    w = make_disjoint_z42_world(seed, 0.25, 0.25)
    ib = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g4", "init")), p.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p)
    rd = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    ro = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p, mode="one_wave_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    return {
        "dec": _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, rd, w.wave_train_mask, w.wave_held_sites),
        "ow": _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, ro, w.wave_train_mask, w.wave_held_sites),
    }


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        fc = [ex.submit(_w_clash, (c, s)) for c in ("galois7", "mirror") for s in DEV_SEEDS[:6]]
        fz = [ex.submit(_w_z42_scaled_cool, s) for s in DEV_SEEDS[:6]]
        rc = [f.result() for f in fc]
        rz = [f.result() for f in fz]
    for c in ("galois7", "mirror"):
        sub = [r for r in rc if r["clash"] == c]
        print(f"\n=== EXACT VARIATIONAL w_gate*env CLR ({c}, n=6) ===")
        for m in ("live_pool", "discrete_pool", "live_single", "frozen"):
            print(f"  {m:14s}: AUROC={np.mean([r[m]['auc'] for r in sub]):.4f} | pa={np.mean([r[m]['pa'] for r in sub]):.3f} ({sum(r[m]['pa']==1.0 for r in sub)}/6 exact) | T1={sum(r[m]['t1x'] for r in sub)}/6 (gap={np.mean([r[m]['gap'] for r in sub]):.3f}) | ht={np.mean([r[m]['ht'] for r in sub]):.3f} | P0/P1={sum(r[m]['b']==0 for r in sub)}/{sum(r[m]['b']==1 for r in sub)}")
    print("\n=== Z_42 ZERO-CLAMP WITH SCALED COOLING T_cool=34 (n=6) ===")
    for t in ("dec", "ow"):
        print(f"  {t:4s}: arch={np.mean([r[t]['arch_held'] for r in rz]):.3f} | fin={np.mean([r[t]['fin_held'] for r in rz]):.3f} | cw={np.mean([r[t]['c_wave'] for r in rz]):.3f} | ht={np.mean([r[t]['held_trans'] for r in rz]):.3f} | lam_med={np.median([r[t]['lam_err'] for r in rz]):.4f} | mae_med={np.median([r[t]['med_ae'] for r in rz]):.4f}")
    print(f"  ow vs dec wins: lam={sum(r['ow']['lam_err'] < r['dec']['lam_err'] for r in rz)}/6, med_ae={sum(r['ow']['med_ae'] < r['dec']['med_ae'] for r in rz)}/6 | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
