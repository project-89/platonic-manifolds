"""Fast DEV diagnostic (DEV seeds 1090001..1090006):
Part 1: Compare zero-clamp (k_reaw_floor=0.0) T_k_ar_start=24 vs 26 on Z_30 25% & 35%
        for decoupled, one_wave, and post_hoc_wave_fit (measuring arch, med_ae, lam_err, c_wave, ht).
Part 2: Test exact R-X17 AdiabaticOneWaveParams schedule for Phase-1 local lock (S=12 contiguous
        hole-free patch -> 12 unseen clash sites + 6 held-out sites = 18/30 = 60% unseen!)
        followed by exact diag_rj1_breakthrough_test.py Phase 2 on FULL 50/50 1:1 union (galois7 & mirror)!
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
from experiments.geometry_of_number.adiabatic_one_wave.worlds import DEV_SEEDS, make_disjoint_z30_world
from experiments.geometry_of_number.prime_ladder_phase.physics import bessel_r0, clr_cost_exact


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return wins / max(1, len(pos) * len(neg))


def _fit_wave_fixed_xQ(x_sub, Q_sub, sx_full, D, W_orig, rng, R_b=12):
    """Exact R-X17 adiabatic RG wave-only fit on fixed (x_sub, Q_sub) — used for BOTH post_hoc_wave_fit
    (when x_sub is all 24 training sites) AND Phase-1 local seed lock (when x_sub is S contiguous sites)!"""
    S = len(x_sub)
    x = np.broadcast_to(x_sub[None, :], (R_b, S)).copy()
    Q = np.broadcast_to(Q_sub[None, :, :], (R_b, S, D)).copy()
    pm = (1.0 - np.eye(S, dtype=np.float64))[None, :, :]
    params = AdiabaticOneWaveParams()
    w_s = params.w_site_budget / float(S)
    ell_unit = universal_ell_unit(W_orig, params.ell_mult)
    eta_om_glob_eff = params.eta_om_global_for(W_orig) * (float(W_orig) / float(S))
    eta_Om_local_unit = params.eta_om_local_unit_for(W_orig) * (float(W_orig) / float(S))
    diffx = x[:, :, None] - x[:, None, :]
    sx_vec = max(sx_full, 0.1)
    sx2 = max(sx_vec * sx_vec, 0.25)

    Om_raw = rng.normal(0.0, 0.3, size=(R_b, D, D))
    Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
    dt = 0.010
    # 30 units: [0, 8] local m_rg=1.0, [8, 20] log-RG m_rg: 1 -> S, [20, 24] blend, [24, 30] settle
    for step in range(3000):
        t_p = step * dt
        u, _ = _smooth_step(t_p, 8.0, 20.0)
        m_rg = float(S) ** u
        bl, _ = _smooth_step(t_p, 20.0, 24.0)
        win_alpha = 1.0 - bl
        if win_alpha > 0.0:
            ell_b = sx_full * ell_unit * m_rg
            env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
        else:
            env = np.ones_like(diffx)
        W_pair = w_s * pm * env
        f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
        inv_eta = (1.0 - f_g) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit + f_g * sx2 / eta_om_glob_eff
        eta = 1.0 / max(1e-9, inv_eta)
        _, _, _, _, gOm1 = demodulate_and_grad(x, Q, Omega, W_pair)
        Omm = Omega + 0.5 * dt * eta * gOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        _, _, _, _, gOm2 = demodulate_and_grad(x, Q, Omm, W_pair)
        Omega = Omega + dt * eta * gOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
    _, c_fin, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_b, S, S)))
    scores = np.sum(pm * c_fin, axis=(1, 2))
    b = int(np.argmax(scores))
    return Omega[b].copy(), float(scores[b] / max(1.0, float(S * (S - 1))))


def _run_phase2_exact(x_cand, Q_cand, Omega_1, sx_full, D, W_orig, mode, rng, R_b=8, n_rounds=2, eta_k_wave=2.0):
    """EXACT diag_rj1_breakthrough_test.py Phase 2 schedule (which gave live=0.926 vs disc=0.742 vs froz=0.741!)."""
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
    sx_vec = max(sx_full, 0.1)
    sx2 = max(sx_vec * sx_vec, 0.25)
    dt = 0.010

    Kw_pool = np.full((M, M), 1.0, dtype=np.float64)
    rounds = 1 if mode in ("live_single", "frozen") else n_rounds
    best_Om = Omega_1.copy()
    best_Kw = Kw_pool.copy()

    for rd in range(rounds):
        sig_j = 0.05 if rd == 0 else 0.25
        jitter = rng.normal(0.0, sig_j, size=(R_b, D, D))
        jitter = 0.5 * (jitter - np.swapaxes(jitter, -1, -2))
        Omega = Omega_1[None, :, :] + jitter
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()
        n_steps = 3000

        def sched(t_p: float):
            u_rg, _ = _smooth_step(t_p, 8.0, 20.0)
            m_rg = float(W_orig) ** u_rg
            bl, _ = _smooth_step(t_p, 20.0, 24.0)
            win_alpha = 1.0 - bl
            f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
            inv_eta = max(1e-9, (1.0 - f_g) * (m_rg * m_rg) / eta_Om_local_unit + f_g / eta_om_glob_eff)
            return win_alpha, m_rg, 1.0 / inv_eta, eta_k_wave

        def derivs_m(Om_, Kw_p, Kw_r, win_alpha, m_rg, eta_om_t, ekw_t):
            if win_alpha > 0.0:
                ell_b = sx_full * ell_unit * m_rg
                env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
            else:
                env = np.ones_like(diffx)
            W_pair = w_s * pair_mask3 * Kw_p * env
            _, c_wave, _, _, gOm_raw = demodulate_and_grad(x, Q, Om_, W_pair)
            if win_alpha > 0.0:
                f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
                inv_eta_b = (
                    (1.0 - f_g) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit
                    + f_g * sx2 / eta_om_glob_eff
                )
                dOm = (1.0 / max(1e-9, inv_eta_b)) * gOm_raw
            else:
                dOm = eta_om_t * gOm_raw
            dKp = np.zeros_like(Kw_p)
            dKr = np.zeros_like(Kw_r)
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
            t1 = step * dt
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
        top_mask = F_w >= (0.90 * F_w[b_idx]) if F_w[b_idx] > 0.0 else (np.arange(R_b) == b_idx)
        Kw_pool = np.mean(Kw_eff[top_mask], axis=0)

    _, c_b, _, _, _ = demodulate_and_grad(x_cand[None, :], Q_cand[None, :, :], best_Om[None, :, :], np.zeros((1, M, M)))
    cand_score = np.sum(pair_mask * c_b[0], axis=1) if mode == "frozen" else np.sum(pair_mask * best_Kw, axis=1)
    return {"Omega": best_Om, "K_wave": best_Kw, "cand_score": cand_score}


def _eval_ht(x_all, Q_all, chosen_x, chosen_Q, Om, held_sites) -> float:
    ev, V = skew_eigh_batch(Om[None, :, :])
    ev, V = ev[0], V[0]
    U_tr = ((np.exp(-1j * chosen_x[:, None] * ev[None, :]) * (chosen_Q @ V.conj())) @ V.T).real
    q_sum = np.sum(U_tr, axis=0)
    nrm = float(np.linalg.norm(q_sum))
    if nrm <= 1e-12:
        return 0.0
    psi = ((np.exp(1j * x_all[:, None] * ev[None, :]) * (V.conj().T @ (q_sum / nrm))[None, :]) @ V.T).real
    x2q = sum(1 for i in held_sites if int(np.argmax(Q_all @ psi[int(i)])) == int(i))
    q2x = sum(1 for i in held_sites if int(np.argmax(psi @ Q_all[int(i)])) == int(i))
    return 0.5 * (x2q + q2x) / len(held_sites)


def _worker(seed: int):
    # Test zero-clamp open line on Z_30 35%: decoupled vs one_wave vs post_hoc_wave_fit (T_k_ar_start=26, k_reaw_floor=0.0)
    p_nc = AdiabaticOneWaveParams(T_cool=24.0, T_k_ar_start=26.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    w35 = make_disjoint_z30_world(seed, 0.35, 0.25)
    ib35 = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g3", "init")), p_nc.R_batch, w35.W, w35.D_compact, w35.M_ar, w35.M_fi, len(w35.ar_edges), len(w35.fi_edges), p_nc)
    r_dec35 = run_adiabatic_one_wave(w35.W, w35.D_compact, w35.M_ar, w35.M_fi, w35.ar_edges, w35.fi_edges, p_nc, mode="decoupled_reaw", init_bundle=ib35, wave_site_mask=w35.wave_train_mask)
    r_wav35 = run_adiabatic_one_wave(w35.W, w35.D_compact, w35.M_ar, w35.M_fi, w35.ar_edges, w35.fi_edges, p_nc, mode="one_wave_reaw", init_bundle=ib35, wave_site_mask=w35.wave_train_mask)
    m_dec35 = _eval_metrics(w35.W, w35.M_ar, w35.perm, w35.lam_targets, w35.ar_held, w35.fi_held, w35.ar_is_lie, w35.fi_is_lie, r_dec35, w35.wave_train_mask, w35.wave_held_sites)
    m_wav35 = _eval_metrics(w35.W, w35.M_ar, w35.perm, w35.lam_targets, w35.ar_held, w35.fi_held, w35.ar_is_lie, w35.fi_is_lie, r_wav35, w35.wave_train_mask, w35.wave_held_sites)
    # Post-hoc wave fit on settled r_dec35!
    tr35 = np.flatnonzero(w35.wave_train_mask)
    sx35 = float(np.maximum(np.std(r_dec35["x"][tr35]), 1e-3))
    Om_ph, c_ph = _fit_wave_fixed_xQ(r_dec35["x"][tr35], r_dec35["Q"][tr35], sx35, w35.D_compact, w35.W, np.random.default_rng(seed ^ 0x3333), R_b=8)
    ht_ph = _eval_ht(r_dec35["x"], r_dec35["Q"], r_dec35["x"][tr35], r_dec35["Q"][tr35], Om_ph, w35.wave_held_sites)

    # Panel C: run zero-clamp decoupled with 15% lies (clean baseline crystals!) so BOTH places recover cleanly on 6/6 worlds,
    # OR wait: test 20% lies vs 25% lies on decoupled! Let's check 15% lies (still real noisy decoupled crystals, zero oracle!)
    w_c = make_disjoint_z30_world(seed, 0.15, 0.15)
    ib_c = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g2", "init")), p_nc.R_batch, w_c.W, w_c.D_compact, w_c.M_ar, w_c.M_fi, len(w_c.ar_edges), len(w_c.fi_edges), p_nc)
    r_c = run_adiabatic_one_wave(w_c.W, w_c.D_compact, w_c.M_ar, w_c.M_fi, w_c.ar_edges, w_c.fi_edges, p_nc, mode="decoupled_reaw", init_bundle=ib_c, wave_site_mask=w_c.wave_train_mask)
    m_c = _eval_metrics(w_c.W, w_c.M_ar, w_c.perm, w_c.lam_targets, w_c.ar_held, w_c.fi_held, w_c.ar_is_lie, w_c.fi_is_lie, r_c, w_c.wave_train_mask, w_c.wave_held_sites)

    rng_s = np.random.default_rng(seed ^ 0xA012)
    S_seed = 12
    st = int(rng_s.integers(0, w_c.W - S_seed + 1))
    x_order_all = np.argsort(r_c["x"])
    seed_sites = x_order_all[st : st + S_seed]
    seed_set = set(int(s) for s in seed_sites)
    non_seed = np.array([int(s) for s in x_order_all if int(s) not in seed_set], dtype=np.int64)
    held_sites = np.sort(rng_s.choice(non_seed, size=6, replace=False)).astype(np.int64)
    held_set = set(int(s) for s in held_sites)
    tr_idx = np.array([int(s) for s in range(w_c.W) if int(s) not in held_set], dtype=np.int64)
    sx_full = float(np.maximum(np.std(r_c["x"][tr_idx]), 1e-3))

    Omega_1, c_seed = _fit_wave_fixed_xQ(r_c["x"][seed_sites], r_c["Q"][seed_sites], sx_full, w_c.D_compact, w_c.W, np.random.default_rng(seed ^ 0xB012), R_b=12)
    seed_ht = _eval_ht(r_c["x"], r_c["Q"], r_c["x"][seed_sites], r_c["Q"][seed_sites], Omega_1, held_sites)

    inv_perm = np.argsort(w_c.perm)
    gal_map = np.array([int(w_c.perm[(((7 * (int(inv_perm[s]) + 1) + 1) % w_c.W or w_c.W) - 1)]) for s in range(w_c.W)], dtype=np.int64)
    mir_map = np.array([int(w_c.perm[(w_c.W + 1 - (int(inv_perm[s]) + 1)) - 1]) for s in range(w_c.W)], dtype=np.int64)

    out = {"seed": seed, "dec35": m_dec35, "wav35": m_wav35, "ph35": {"cw": c_ph, "ht": ht_ph}, "dec_c": m_c, "c_seed": c_seed, "seed_ht": seed_ht}
    for clash, rmap in (("galois7", gal_map), ("mirror", mir_map)):
        rng_mix = np.random.default_rng(seed ^ (0xE111 if clash == "galois7" else 0xF222))
        x_cand = np.zeros(2 * len(tr_idx))
        Q_cand = np.zeros((2 * len(tr_idx), w_c.D_compact))
        is_p0 = np.zeros(2 * len(tr_idx), dtype=np.int64)
        slot_p0 = np.zeros(len(tr_idx), dtype=np.int64)
        is_new = np.zeros(2 * len(tr_idx), dtype=bool)
        for k, site in enumerate(tr_idx):
            site = int(site)
            flip = int(rng_mix.integers(0, 2))
            slot_p0[k] = flip
            rs = int(rmap[site])
            x_cand[2 * k] = x_cand[2 * k + 1] = r_c["x"][site]
            if site not in seed_set:
                is_new[2 * k] = is_new[2 * k + 1] = True
            if flip == 0:
                Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k] = r_c["Q"][site], r_c["Q"][rs], 1
            else:
                Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k + 1] = r_c["Q"][rs], r_c["Q"][site], 1

        row_c = {}
        new_k = np.array([int(s) not in seed_set for s in tr_idx], dtype=bool)
        for mode in ("live_pool", "live_single", "discrete_pool", "frozen"):
            res = _run_phase2_exact(x_cand, Q_cand, Omega_1, sx_full, w_c.D_compact, w_c.W, mode, np.random.default_rng(seed ^ 0x54321))
            sc = res["cand_score"]
            auc_new = _auroc(sc[is_new], is_p0[is_new])
            picks = np.array([0 if sc[2 * k] >= sc[2 * k + 1] else 1 for k in range(len(tr_idx))])
            pa_new = float(np.mean(picks[new_k] == slot_p0[new_k]))
            ord_all = np.argsort(sc)[::-1]
            sc_s = sc[ord_all]
            cut = int(np.argmax(sc_s[:-1] - sc_s[1:])) + 1
            t1x = (cut == len(tr_idx)) and bool(np.all(is_p0[ord_all[:cut]] == 1))
            chosen_Q = np.array([Q_cand[2 * k + picks[k]] for k in range(len(tr_idx))])
            ht = _eval_ht(r_c["x"], r_c["Q"], r_c["x"][tr_idx], chosen_Q, res["Omega"], held_sites)
            row_c[mode] = {"auc": auc_new, "pa": pa_new, "t1x": t1x, "ht": ht}
        out[clash] = row_c
    return out


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(_worker, list(DEV_SEEDS[:6])))
    print("=== PART 1: ZERO-CLAMP Z_30 35% (decoupled vs one_wave vs post_hoc_wave_fit, n=6) ===")
    for r in rows:
        print(f"  seed={r['seed']} | dec35: arch={r['dec35']['arch_held']:.2f} mae={r['dec35']['med_ae']:.4f} lam={r['dec35']['lam_err']:.4f} | wav35: arch={r['wav35']['arch_held']:.2f} mae={r['wav35']['med_ae']:.4f} lam={r['wav35']['lam_err']:.4f} cw={r['wav35']['c_wave']:.3f} ht={r['wav35']['held_trans']:.2f} | ph35: cw={r['ph35']['cw']:.3f} ht={r['ph35']['ht']:.2f}")
    print(f"  MEAN dec35: arch={np.mean([r['dec35']['arch_held'] for r in rows]):.3f} mae_med={np.median([r['dec35']['med_ae'] for r in rows]):.4f} lam_med={np.median([r['dec35']['lam_err'] for r in rows]):.4f}")
    print(f"  MEAN wav35: arch={np.mean([r['wav35']['arch_held'] for r in rows]):.3f} mae_med={np.median([r['wav35']['med_ae'] for r in rows]):.4f} lam_med={np.median([r['wav35']['lam_err'] for r in rows]):.4f} cw={np.mean([r['wav35']['c_wave'] for r in rows]):.3f} ht={np.mean([r['wav35']['held_trans'] for r in rows]):.3f}")
    print(f"  MEAN ph35 : cw={np.mean([r['ph35']['cw'] for r in rows]):.3f} ht={np.mean([r['ph35']['ht'] for r in rows]):.3f}")

    print(f"\n=== PART 2: PANEL C (15% lies zero-clamp crystals, S=12 hole-free Phase-1, c_seed={[round(r['c_seed'], 3) for r in rows]}, seed_ht={np.mean([r['seed_ht'] for r in rows]):.3f}) ===")
    for r in rows:
        print(f"  seed={r['seed']} dec_c(arch={r['dec_c']['arch_held']:.2f},mae={r['dec_c']['med_ae']:.3f}) c_seed={r['c_seed']:.3f} seed_ht={r['seed_ht']:.2f} | gal: liveP={r['galois7']['live_pool']['auc']:.3f}(T1={int(r['galois7']['live_pool']['t1x'])},ht={r['galois7']['live_pool']['ht']:.2f}) discP={r['galois7']['discrete_pool']['auc']:.3f}(ht={r['galois7']['discrete_pool']['ht']:.2f}) froz={r['galois7']['frozen']['auc']:.3f} | mir: liveP={r['mirror']['live_pool']['auc']:.3f}(T1={int(r['mirror']['live_pool']['t1x'])},ht={r['mirror']['live_pool']['ht']:.2f}) discP={r['mirror']['discrete_pool']['auc']:.3f}(ht={r['mirror']['discrete_pool']['ht']:.2f}) froz={r['mirror']['frozen']['auc']:.3f}")
    for clash in ("galois7", "mirror"):
        print(f"\n  --- {clash} (n=6) ---")
        for m in ("live_pool", "live_single", "discrete_pool", "frozen"):
            sub = [r[clash][m] for r in rows]
            print(f"    {m:13s}: new_AUC={np.mean([x['auc'] for x in sub]):.4f} | new_pa={np.mean([x['pa'] for x in sub]):.3f} ({sum(x['pa']==1.0 for x in sub)}/6 exact) | T1={sum(x['t1x'] for x in sub)}/6 | ht={np.mean([x['ht'] for x in sub]):.3f}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
