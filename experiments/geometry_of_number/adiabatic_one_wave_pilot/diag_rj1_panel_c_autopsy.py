"""Fast 45-second per-seed autopsy on DEV seeds 1090001..1090006:
Tests matched living-CLR vs carrier timescale separation in Panel C (galois7 & mirror):
  - Phase 1: S=10 contiguous sites -> shared Omega_1 (also prints Phase-1 local c_seed to verify Phase 1 quality!)
  - Phase 2: FULL 50/50 1:1 symmetric union on ALL 24 training sites, uniform K_wave=1.0!
    Matched schedule across ALL arms (live_pool, live_single, discrete_pool, frozen):
      eta_k_wave = 4.0 (fast enough for local rival bonds to starve in ~2 units before Omega drifts!),
      Omega mobility gently ramps in over [0, 4] (so living CLR edits local couplings BEFORE full carrier drift,
      whereas frozen & discrete_pool cannot edit K_phys during the round!).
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
from experiments.geometry_of_number.adiabatic_one_wave.run import _sub_seed
from experiments.geometry_of_number.adiabatic_one_wave.worlds import DEV_SEEDS, make_disjoint_z30_world
from experiments.geometry_of_number.prime_ladder_phase.physics import bessel_r0, clr_cost_exact


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return wins / max(1, len(pos) * len(neg))


def _fit_phase1_seed_omega(x_seed, Q_seed, sx_full, D, W_orig, rng):
    """Phase 1: clean local carrier lock on S contiguous seed sites ONLY (K_wave === 1.0)."""
    R_b = 8
    S = len(x_seed)
    x = np.broadcast_to(x_seed[None, :], (R_b, S)).copy()
    Q = np.broadcast_to(Q_seed[None, :, :], (R_b, S, D)).copy()
    pm = (1.0 - np.eye(S, dtype=np.float64))[None, :, :]
    params = AdiabaticOneWaveParams()
    w_s = params.w_scale_for(W_orig)
    ell_unit = universal_ell_unit(W_orig, params.ell_mult)
    eta_om_glob_eff = params.eta_om_global_for(W_orig)
    eta_Om_local_unit = params.eta_om_local_unit_for(W_orig)
    diffx = x[:, :, None] - x[:, None, :]
    sx_vec = max(sx_full, 0.1)
    sx2 = max(sx_vec * sx_vec, 0.25)

    Om_raw = rng.normal(0.0, 0.3, size=(R_b, D, D))
    Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
    dt = 0.010
    for step in range(2000):
        t_p = step * dt
        u, _ = _smooth_step(t_p, 4.0, 14.0)
        m_rg = float(S) ** u
        bl, _ = _smooth_step(t_p, 14.0, 16.0)
        win_alpha = 1.0 - bl
        if win_alpha > 0.0:
            ell_b = sx_full * ell_unit * m_rg
            env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
        else:
            env = np.ones_like(diffx)
        W_pair = w_s * pm * env
        _, _, _, _, gOm1 = demodulate_and_grad(x, Q, Omega, W_pair)
        f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
        eta = 1.0 / max(1e-9, (1.0 - f_g) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit + f_g * sx2 / eta_om_glob_eff)
        Omm = Omega + 0.5 * dt * eta * gOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        _, _, _, _, gOm2 = demodulate_and_grad(x, Q, Omm, W_pair)
        Omega = Omega + dt * eta * gOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
    _, c_fin, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_b, S, S)))
    scores = np.sum(pm * c_fin, axis=(1, 2))
    b = int(np.argmax(scores))
    mean_c_seed = float(scores[b] / max(1.0, float(S * (S - 1))))
    return Omega[b].copy(), mean_c_seed


def _run_phase2(x_cand, Q_cand, Omega_1, sx_full, D, W_orig, mode, rng, R_b=4, n_rounds=2, eta_k_wave=4.0, t_om_ramp=4.0):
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
        sig_j = 0.03 if rd == 0 else 0.15
        jitter = rng.normal(0.0, sig_j, size=(R_b, D, D))
        jitter = 0.5 * (jitter - np.swapaxes(jitter, -1, -2))
        Omega = Omega_1[None, :, :] + jitter
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()
        n_steps = 2800  # 28.0 units

        def sched(t_p: float):
            # [0, 6]: local env (m_rg=1.5 -> nearest+2nd neighbors) while Omega ramps gently over [0, t_om_ramp]
            # [6, 18]: smooth adiabatic RG widening m_rg: 1.5 -> W_orig
            # [18, 22]: smooth blend -> env === 1.0
            # [22, 28]: autonomous zero-work settling!
            u_rg, _ = _smooth_step(t_p, 6.0, 18.0)
            m_rg = 1.5 * ((float(W_orig) / 1.5) ** u_rg)
            bl, _ = _smooth_step(t_p, 18.0, 22.0)
            win_alpha = 1.0 - bl
            om_ramp, _ = _smooth_step(t_p, 0.0, t_om_ramp)
            f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
            inv_eta = max(1e-9, (1.0 - f_g) * (m_rg * m_rg) / eta_Om_local_unit + f_g / eta_om_glob_eff)
            return om_ramp, win_alpha, m_rg, (om_ramp / inv_eta), eta_k_wave

        def derivs_m(Om_, Kw_p, Kw_r, om_ramp, win_alpha, m_rg, eta_om_t, ekw_t):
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
                dOm = (om_ramp / max(1e-9, inv_eta_b)) * gOm_raw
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


def _worker(args):
    clash, seed = args
    params = AdiabaticOneWaveParams(T_cool=24.0, T_k_ar_start=26.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    w = make_disjoint_z30_world(seed, 0.25, 0.25)
    ib = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g2", "init")), params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    inv_perm = np.argsort(w.perm)
    rival_map = np.array([int(w.perm[(((7 * (int(inv_perm[s]) + 1) + 1) % w.W or w.W) if clash == "galois7" else (w.W + 1 - (int(inv_perm[s]) + 1))) - 1]) for s in range(w.W)], dtype=np.int64)
    tr_idx = np.flatnonzero(w.wave_train_mask)
    sx_full = float(np.maximum(np.std(r_dec["x"][tr_idx]), 1e-3))

    rng_mix = np.random.default_rng(seed ^ (0xE111 if clash == "galois7" else 0xF222))
    x_order = tr_idx[np.argsort(r_dec["x"][tr_idx])]
    S_seed = 10
    st = int(rng_mix.integers(0, len(x_order) - S_seed + 1))
    seed_sites = x_order[st : st + S_seed]
    seed_set = set(int(s) for s in seed_sites)

    Omega_1, c_seed = _fit_phase1_seed_omega(r_dec["x"][seed_sites], r_dec["Q"][seed_sites], sx_full, w.D_compact, w.W, np.random.default_rng(seed ^ 0x1111))

    x_cand = np.zeros(2 * len(tr_idx))
    Q_cand = np.zeros((2 * len(tr_idx), w.D_compact))
    is_p0 = np.zeros(2 * len(tr_idx), dtype=np.int64)
    slot_p0 = np.zeros(len(tr_idx), dtype=np.int64)
    is_new_mask = np.zeros(2 * len(tr_idx), dtype=bool)
    for k, site in enumerate(tr_idx):
        site = int(site)
        flip = int(rng_mix.integers(0, 2))
        slot_p0[k] = flip
        rs = int(rival_map[site])
        x_cand[2 * k] = x_cand[2 * k + 1] = r_dec["x"][site]
        if site not in seed_set:
            is_new_mask[2 * k] = is_new_mask[2 * k + 1] = True
        if flip == 0:
            Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k] = r_dec["Q"][site], r_dec["Q"][rs], 1
        else:
            Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k + 1] = r_dec["Q"][rs], r_dec["Q"][site], 1

    # Also measure true local alignment of Omega_1 on ALL 24 P_0 nearest neighbors!
    _, c_p0_init, _, _, _ = demodulate_and_grad(r_dec["x"][tr_idx][None, :], r_dec["Q"][tr_idx][None, :, :], Omega_1[None, :, :], np.zeros((1, len(tr_idx), len(tr_idx))))
    dx_tr = r_dec["x"][tr_idx][:, None] - r_dec["x"][tr_idx][None, :]
    ell_1 = sx_full * universal_ell_unit(w.W, 0.95) * 1.5
    w_loc = (1.0 - np.eye(len(tr_idx))) * np.exp(-0.5 * (dx_tr ** 2) / (ell_1 ** 2))
    c_loc_init = float(np.sum(w_loc * c_p0_init[0]) / np.sum(w_loc))

    out = {"clash": clash, "seed": seed, "c_seed": c_seed, "c_loc_init": c_loc_init}
    for mode in ("live_pool", "discrete_pool", "live_single", "frozen", "seed_only"):
        if mode == "seed_only":
            ht = _eval_ht(r_dec["x"], r_dec["Q"], r_dec["x"][seed_sites], r_dec["Q"][seed_sites], Omega_1, w.wave_held_sites)
            out[mode] = {"auc": 0.0, "pa": 0.0, "t1x": False, "ht": ht}
        else:
            res = _run_phase2(x_cand, Q_cand, Omega_1, sx_full, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321))
            sc = res["cand_score"]
            auc_new = _auroc(sc[is_new_mask], is_p0[is_new_mask])
            picks = np.array([0 if sc[2 * k] >= sc[2 * k + 1] else 1 for k in range(len(tr_idx))])
            new_k = np.array([int(s) not in seed_set for s in tr_idx], dtype=bool)
            pa_new = float(np.mean(picks[new_k] == slot_p0[new_k]))
            ord_all = np.argsort(sc)[::-1]
            sc_s = sc[ord_all]
            cut = int(np.argmax(sc_s[:-1] - sc_s[1:])) + 1
            t1x = (cut == len(tr_idx)) and bool(np.all(is_p0[ord_all[:cut]] == 1))
            chosen_Q = np.array([Q_cand[2 * k + picks[k]] for k in range(len(tr_idx))])
            ht = _eval_ht(r_dec["x"], r_dec["Q"], r_dec["x"][tr_idx], chosen_Q, res["Omega"], w.wave_held_sites)
            out[mode] = {"auc": auc_new, "pa": pa_new, "t1x": t1x, "ht": ht}
    return out


def main():
    t0 = time.time()
    jobs = [(c, s) for c in ("galois7", "mirror") for s in DEV_SEEDS[:6]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker, jobs))
    for c in ("galois7", "mirror"):
        sub = [r for r in rows if r["clash"] == c]
        print(f"\n=== PANEL C TIMESCALE-SEPARATED (eta_k=4, om_ramp=4, S=10, {c}, Z_30, n=6) ===")
        for r in sub:
            print(f"  seed={r['seed']} c_seed={r['c_seed']:.3f} c_loc0={r['c_loc_init']:.3f} | liveP={r['live_pool']['auc']:.3f}/{r['live_pool']['pa']:.2f}(T1={int(r['live_pool']['t1x'])},ht={r['live_pool']['ht']:.2f}) | liveS={r['live_single']['auc']:.3f}/{r['live_single']['pa']:.2f}(ht={r['live_single']['ht']:.2f}) | discP={r['discrete_pool']['auc']:.3f}/{r['discrete_pool']['pa']:.2f}(ht={r['discrete_pool']['ht']:.2f}) | froz={r['frozen']['auc']:.3f}/{r['frozen']['pa']:.2f}(ht={r['frozen']['ht']:.2f}) | seed_ht={r['seed_only']['ht']:.2f}")
        for m in ("live_pool", "live_single", "discrete_pool", "frozen", "seed_only"):
            print(f"  MEAN {m:13s}: new_AUC={np.mean([r[m]['auc'] for r in sub]):.4f} | new_pa={np.mean([r[m]['pa'] for r in sub]):.3f} ({sum(r[m]['pa']==1.0 for r in sub)}/6 exact) | T1={sum(r[m]['t1x'] for r in sub)}/6 | ht={np.mean([r[m]['ht'] for r in sub]):.3f}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
