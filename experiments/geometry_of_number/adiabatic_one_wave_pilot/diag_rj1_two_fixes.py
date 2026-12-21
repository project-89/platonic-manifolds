"""Fast DEV verification of the two exact fixes diagnosed from task-4960 (DEV seeds 1090001..1090006):
  1. Zero-clamp smooth cooling: T_cool=34.0, T_k_ar_start=24.0, T_k_ar_span=10.0, k_reaw_floor=0.0
     (K_ar CLR wakes up while sigma is cooling ~0.58 -> 0.30, starving lies BEFORE cold-trapping
     and AFTER global ordering during [0, 24] — tested on Z_30 25%, Z_30 35%, and Z_42 25%!).
  2. Clean Phase-1 local seed carrier lock (S=10 contiguous sites, CFL-safe dt=0.005, R_b=16) ->
     verify c_seed > 0.95 on 6/6 seeds, then run FULL 50/50 1:1 symmetric Phase 2 on galois7 & mirror
     head-to-head: live_pool vs live_single vs discrete_pool vs frozen vs seed_only!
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


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return wins / max(1, len(pos) * len(neg))


def _fit_phase1_clean(x_seed, Q_seed, sx_full, D, W_orig, rng):
    """CFL-safe Phase-1 local carrier lock on S contiguous seed sites ONLY (K_wave === 1.0)."""
    R_b = 16
    S = len(x_seed)
    x = np.broadcast_to(x_seed[None, :], (R_b, S)).copy()
    Q = np.broadcast_to(Q_seed[None, :, :], (R_b, S, D)).copy()
    pm = (1.0 - np.eye(S, dtype=np.float64))[None, :, :]
    params = AdiabaticOneWaveParams()
    w_s = params.w_site_budget / float(S)
    ell_unit = universal_ell_unit(W_orig, params.ell_mult)
    diffx = x[:, :, None] - x[:, None, :]

    # Small random skew init (Nyquist-safe)
    a_est = sx_full * math.sqrt(12.0 / max(1.0, float(W_orig * W_orig - 1)))
    sig_om = 0.25 / max(1e-6, a_est * math.sqrt(float(D)))
    Om_raw = rng.normal(0.0, sig_om, size=(R_b, D, D))
    Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))

    # Fixed CFL-safe step based on max pairwise leverage sum(W_pair * dx^2)
    dt = 0.005
    for step in range(3000):  # 15.0 units
        t_p = step * dt
        u, _ = _smooth_step(t_p, 3.0, 11.0)
        m_rg = float(S) ** u
        bl, _ = _smooth_step(t_p, 11.0, 13.0)
        win_alpha = 1.0 - bl
        if win_alpha > 0.0:
            ell_b = sx_full * ell_unit * max(1.5, m_rg)  # >= 1.5 bridges 1-site held-out gaps cleanly!
            env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
        else:
            env = np.ones_like(diffx)
        W_pair = w_s * pm * env
        # Exact upper bound on spectral Hessian norm of S(Omega): H_max <= 0.5 * sum(W_pair * dx^2)
        h_bound = float(np.sum(W_pair[0] * (diffx[0] ** 2)))
        eta = 1.0 / max(1e-6, 0.25 * h_bound)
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


def _run_phase2(x_cand, Q_cand, Omega_1, sx_full, D, W_orig, mode, rng, R_b=4, n_rounds=2, eta_k_wave=3.0):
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
    diffx = x[:, :, None] - x[:, None, :]
    dt = 0.010

    Kw_pool = np.full((M, M), 1.0, dtype=np.float64)
    rounds = 1 if mode in ("live_single", "frozen") else n_rounds
    best_Om = Omega_1.copy()
    best_Kw = Kw_pool.copy()

    for rd in range(rounds):
        # Fresh broad-ish perturbation around Omega_1 so round >= 1 genuinely relies on consolidated Kw_pool!
        sig_j = 0.12 if rd == 0 else 0.40
        jitter = rng.normal(0.0, sig_j, size=(R_b, D, D))
        jitter = 0.5 * (jitter - np.swapaxes(jitter, -1, -2))
        Omega = Omega_1[None, :, :] + jitter
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()
        n_steps = 2600

        def sched(t_p: float):
            u_rg, _ = _smooth_step(t_p, 6.0, 18.0)
            m_rg = 1.5 * ((float(W_orig) / 1.5) ** u_rg)
            bl, _ = _smooth_step(t_p, 18.0, 21.0)
            win_alpha = 1.0 - bl
            return win_alpha, m_rg, eta_k_wave

        def derivs_m(Om_, Kw_p, Kw_r, win_alpha, m_rg, ekw_t):
            if win_alpha > 0.0:
                ell_b = sx_full * ell_unit * m_rg
                env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
            else:
                env = np.ones_like(diffx)
            W_pair = w_s * pair_mask3 * Kw_p * env
            _, c_wave, _, _, gOm_raw = demodulate_and_grad(x, Q, Om_, W_pair)
            # Clean exact uniform Hessian-matched mobility (identical formula across ALL arms, constant for t >= 21!)
            h_nom = float(np.sum(w_s * pair_mask * env[0] * (diffx[0] ** 2)))
            eta_om = 2.0 / max(1e-6, 0.25 * h_nom)
            dOm = eta_om * gOm_raw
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


def _worker_seed(seed: int):
    # Test zero-clamp smooth cooling: T_cool=34.0, T_k_ar_start=24.0, T_k_ar_span=10.0, k_reaw_floor=0.0
    p_nc = AdiabaticOneWaveParams(T_cool=34.0, T_k_ar_start=24.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    w25 = make_disjoint_z30_world(seed, 0.25, 0.25)
    ib25 = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g2", "init")), p_nc.R_batch, w25.W, w25.D_compact, w25.M_ar, w25.M_fi, len(w25.ar_edges), len(w25.fi_edges), p_nc)
    r_dec25 = run_adiabatic_one_wave(w25.W, w25.D_compact, w25.M_ar, w25.M_fi, w25.ar_edges, w25.fi_edges, p_nc, mode="decoupled_reaw", init_bundle=ib25, wave_site_mask=w25.wave_train_mask)
    m_dec25 = _eval_metrics(w25.W, w25.M_ar, w25.perm, w25.lam_targets, w25.ar_held, w25.fi_held, w25.ar_is_lie, w25.fi_is_lie, r_dec25, w25.wave_train_mask, w25.wave_held_sites)

    # Also test Z_30 35% decoupled vs one_wave zero-clamp!
    w35 = make_disjoint_z30_world(seed, 0.35, 0.25)
    ib35 = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g3", "init")), p_nc.R_batch, w35.W, w35.D_compact, w35.M_ar, w35.M_fi, len(w35.ar_edges), len(w35.fi_edges), p_nc)
    r_dec35 = run_adiabatic_one_wave(w35.W, w35.D_compact, w35.M_ar, w35.M_fi, w35.ar_edges, w35.fi_edges, p_nc, mode="decoupled_reaw", init_bundle=ib35, wave_site_mask=w35.wave_train_mask)
    r_wav35 = run_adiabatic_one_wave(w35.W, w35.D_compact, w35.M_ar, w35.M_fi, w35.ar_edges, w35.fi_edges, p_nc, mode="one_wave_reaw", init_bundle=ib35, wave_site_mask=w35.wave_train_mask)
    m_dec35 = _eval_metrics(w35.W, w35.M_ar, w35.perm, w35.lam_targets, w35.ar_held, w35.fi_held, w35.ar_is_lie, w35.fi_is_lie, r_dec35, w35.wave_train_mask, w35.wave_held_sites)
    m_wav35 = _eval_metrics(w35.W, w35.M_ar, w35.perm, w35.lam_targets, w35.ar_held, w35.fi_held, w35.ar_is_lie, w35.fi_is_lie, r_wav35, w35.wave_train_mask, w35.wave_held_sites)

    # Panel C on r_dec25 with clean CFL-safe Phase 1 (S=10)!
    inv_perm = np.argsort(w25.perm)
    gal_map = np.array([int(w25.perm[(((7 * (int(inv_perm[s]) + 1) + 1) % w25.W or w25.W) - 1)]) for s in range(w25.W)], dtype=np.int64)
    mir_map = np.array([int(w25.perm[(w25.W + 1 - (int(inv_perm[s]) + 1)) - 1]) for s in range(w25.W)], dtype=np.int64)
    tr_idx = np.flatnonzero(w25.wave_train_mask)
    sx_full = float(np.maximum(np.std(r_dec25["x"][tr_idx]), 1e-3))
    x_order = tr_idx[np.argsort(r_dec25["x"][tr_idx])]

    S_seed = 10
    rng_s = np.random.default_rng(seed ^ 0xA010)
    st = int(rng_s.integers(0, len(x_order) - S_seed + 1))
    seed_sites = x_order[st : st + S_seed]
    seed_set = set(int(s) for s in seed_sites)
    Omega_1, c_seed = _fit_phase1_clean(r_dec25["x"][seed_sites], r_dec25["Q"][seed_sites], sx_full, w25.D_compact, w25.W, np.random.default_rng(seed ^ 0xB010))
    seed_ht = _eval_ht(r_dec25["x"], r_dec25["Q"], r_dec25["x"][seed_sites], r_dec25["Q"][seed_sites], Omega_1, w25.wave_held_sites)

    out = {"seed": seed, "dec25": m_dec25, "dec35": m_dec35, "wav35": m_wav35, "c_seed": c_seed, "seed_ht": seed_ht}
    for clash, rmap in (("galois7", gal_map), ("mirror", mir_map)):
        rng_mix = np.random.default_rng(seed ^ (0xE111 if clash == "galois7" else 0xF222))
        x_cand = np.zeros(2 * len(tr_idx))
        Q_cand = np.zeros((2 * len(tr_idx), w25.D_compact))
        is_p0 = np.zeros(2 * len(tr_idx), dtype=np.int64)
        slot_p0 = np.zeros(len(tr_idx), dtype=np.int64)
        is_new = np.zeros(2 * len(tr_idx), dtype=bool)
        for k, site in enumerate(tr_idx):
            site = int(site)
            flip = int(rng_mix.integers(0, 2))
            slot_p0[k] = flip
            rs = int(rmap[site])
            x_cand[2 * k] = x_cand[2 * k + 1] = r_dec25["x"][site]
            if site not in seed_set:
                is_new[2 * k] = is_new[2 * k + 1] = True
            if flip == 0:
                Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k] = r_dec25["Q"][site], r_dec25["Q"][rs], 1
            else:
                Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k + 1] = r_dec25["Q"][rs], r_dec25["Q"][site], 1

        row_c = {}
        new_k = np.array([int(s) not in seed_set for s in tr_idx], dtype=bool)
        for mode in ("live_pool", "live_single", "discrete_pool", "frozen"):
            res = _run_phase2(x_cand, Q_cand, Omega_1, sx_full, w25.D_compact, w25.W, mode, np.random.default_rng(seed ^ 0x54321))
            sc = res["cand_score"]
            auc_new = _auroc(sc[is_new], is_p0[is_new])
            picks = np.array([0 if sc[2 * k] >= sc[2 * k + 1] else 1 for k in range(len(tr_idx))])
            pa_new = float(np.mean(picks[new_k] == slot_p0[new_k]))
            ord_all = np.argsort(sc)[::-1]
            sc_s = sc[ord_all]
            cut = int(np.argmax(sc_s[:-1] - sc_s[1:])) + 1
            t1x = (cut == len(tr_idx)) and bool(np.all(is_p0[ord_all[:cut]] == 1))
            chosen_Q = np.array([Q_cand[2 * k + picks[k]] for k in range(len(tr_idx))])
            ht = _eval_ht(r_dec25["x"], r_dec25["Q"], r_dec25["x"][tr_idx], chosen_Q, res["Omega"], w25.wave_held_sites)
            row_c[mode] = {"auc": auc_new, "pa": pa_new, "t1x": t1x, "ht": ht}
        out[clash] = row_c
    return out


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(_worker_seed, list(DEV_SEEDS[:6])))
    print("=== FIX 1: ZERO-CLAMP SMOOTH COOLING (T_cool=34, T_k_ar_start=24, k_reaw_floor=0) ===")
    for r in rows:
        print(f"  seed={r['seed']} | dec25: arch={r['dec25']['arch_held']:.3f} mae={r['dec25']['med_ae']:.4f} | dec35: arch={r['dec35']['arch_held']:.3f} mae={r['dec35']['med_ae']:.4f} lam={r['dec35']['lam_err']:.4f} | wav35: arch={r['wav35']['arch_held']:.3f} mae={r['wav35']['med_ae']:.4f} lam={r['wav35']['lam_err']:.4f} cw={r['wav35']['c_wave']:.3f} ht={r['wav35']['held_trans']:.3f} | c_seed={r['c_seed']:.3f} seed_ht={r['seed_ht']:.2f}")
    print(f"  MEAN dec25: arch={np.mean([r['dec25']['arch_held'] for r in rows]):.3f} mae_med={np.median([r['dec25']['med_ae'] for r in rows]):.4f}")
    print(f"  MEAN dec35: arch={np.mean([r['dec35']['arch_held'] for r in rows]):.3f} mae_med={np.median([r['dec35']['med_ae'] for r in rows]):.4f} lam_med={np.median([r['dec35']['lam_err'] for r in rows]):.4f}")
    print(f"  MEAN wav35: arch={np.mean([r['wav35']['arch_held'] for r in rows]):.3f} mae_med={np.median([r['wav35']['med_ae'] for r in rows]):.4f} lam_med={np.median([r['wav35']['lam_err'] for r in rows]):.4f} cw={np.mean([r['wav35']['c_wave'] for r in rows]):.3f} ht={np.mean([r['wav35']['held_trans'] for r in rows]):.3f}")

    print(f"\n=== FIX 2: PANEL C WITH CLEAN CFL-SAFE PHASE 1 (S=10, mean c_seed={np.mean([r['c_seed'] for r in rows]):.3f}, seed_ht={np.mean([r['seed_ht'] for r in rows]):.3f}) ===")
    for clash in ("galois7", "mirror"):
        print(f"  --- {clash} ---")
        for m in ("live_pool", "live_single", "discrete_pool", "frozen"):
            sub = [r[clash][m] for r in rows]
            print(f"    {m:13s}: new_AUC={np.mean([x['auc'] for x in sub]):.4f} | new_pa={np.mean([x['pa'] for x in sub]):.3f} ({sum(x['pa']==1.0 for x in sub)}/6 exact) | T1={sum(x['t1x'] for x in sub)}/6 | ht={np.mean([x['ht'] for x in sub]):.3f}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
