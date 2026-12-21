"""60-second DEV test of the EXACT Euler-Riemann Panel C isomorphism (DEV seeds 1090001..1090006):
  Phase 1 (Shared Initial Carrier Omega_1, K_wave reset to uniform 1.0 afterwards!):
    Brief local lock on a 6-site contiguous seed patch (20% of Z_30, 25% of training sites)
    to produce shared initial carrier Omega_1 (strictly too local for global held_trans alone!).
  Phase 2 (Full 50/50 Symmetric Union P_0 U P_1, exact 1:1 balance, ZERO branch labels, uniform K_wave=1.0!):
    All 24 training sites appear as unlabeled 50/50 pairs {(x_i, Q_i), (x_i, Q_{rival(i)})}.
    Head-to-head:
      - live_pool     : continuous variational env_{ij}-gated K_wave CLR + multi-round fresh-probe consolidation
      - discrete_pool : headline villain (frozen K_wave inside round, passive CLR pooled between rounds)
      - live_single   : single-round continuous living CLR
      - frozen        : static K_wave === 1.0 throughout
      - seed_only     : Phase-1 Omega_1 evaluated directly without Phase-2 de-mixing!
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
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


def _fit_phase1_seed_omega(x_seed: np.ndarray, Q_seed: np.ndarray, sx_full: float, D: int, W_orig: int, rng: np.random.Generator) -> np.ndarray:
    """Brief Phase-1 local carrier lock on 6-site seed patch ONLY (K_wave === 1.0, zero CLR),
    using sx_full (the observable training-set x spread!) so ell_b matches exact neighbor spacing!"""
    R_b = 4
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
    # 12 units of local-to-patch lock on the 6-site seed patch
    for step in range(1200):
        t_p = step * dt
        u = min(1.0, t_p / 8.0)
        m_rg = 1.0 + 4.0 * u
        ell_b = sx_full * ell_unit * m_rg
        env = np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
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
    return Omega[int(np.argmax(scores))].copy()


def _run_phase2_symmetric(
    x_cand: np.ndarray,
    Q_cand: np.ndarray,
    Omega_1: np.ndarray,
    sx_full: float,
    D: int,
    W_orig: int,
    mode: str,
    rng: np.random.Generator,
    R_b: int = 8,
    n_rounds: int = 3,
) -> dict:
    """Phase 2 on FULL 50/50 SYMMETRIC union P_0 U P_1 starting from shared Omega_1 and UNIFORM K_wave = 1.0!"""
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
        # Round 0 starts from shared Phase-1 Omega_1 + tiny matched probe jitter (identical across arms!);
        # Round >= 1 probes fresh perturbations around Omega_1 guided by consolidated Kw_pool!
        jitter = rng.normal(0.0, 0.15 if rd == 0 else 0.50, size=(R_b, D, D))
        jitter = 0.5 * (jitter - np.swapaxes(jitter, -1, -2))
        Omega = Omega_1[None, :, :] + jitter
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()

        # Full adiabatic RG widening [0..24] (16 units widening + 8 units autonomous settling) — fast 2400 steps!
        n_steps = 2400
        def sched(t_p: float):
            u_rg, _ = _smooth_step(t_p, 2.0, 12.0)
            m_rg = float(W_orig) ** u_rg
            bl, _ = _smooth_step(t_p, 12.0, 16.0)
            win_alpha = 1.0 - bl
            w_gate = 0.20 + 0.80 * _smooth_step(t_p, 2.0, 16.0)[0]
            ekw_t = params.eta_k_wave * w_gate
            f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
            inv_eta = max(1e-9, w_gate * ((1.0 - f_g) * (m_rg * m_rg) / eta_Om_local_unit + f_g / eta_om_glob_eff))
            return w_gate, win_alpha, m_rg, 1.0 / inv_eta, ekw_t

        def derivs_m(Om_, Kw_p, Kw_r, w_gate, win_alpha, m_rg, eta_om_t, ekw_t):
            if win_alpha > 0.0:
                ell_b = sx_full * ell_unit * m_rg
                env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
            else:
                env = np.ones_like(diffx)
            W_pair = (w_s * w_gate) * pair_mask3 * Kw_p * env
            _, c_wave, _, _, gOm_raw = demodulate_and_grad(x, Q, Om_, W_pair)
            if win_alpha > 0.0:
                f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
                inv_eta_b = w_gate * (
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
        alive = (F_w > 0.0) & (np.mean(Kw_eff * pair_mask3, axis=(1, 2)) > 0.05)
        Kw_pool = np.mean(Kw_eff[alive], axis=0) if np.any(alive) else best_Kw.copy()

    _, c_b, _, _, _ = demodulate_and_grad(x_cand[None, :], Q_cand[None, :, :], best_Om[None, :, :], np.zeros((1, M, M)))
    cand_score = np.sum(pair_mask * c_b[0], axis=1) if mode == "frozen" else np.sum(pair_mask * best_Kw, axis=1)
    return {"Omega": best_Om, "K_wave": best_Kw, "cand_score": cand_score}


def _w_panel_c(args):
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
    st = int(rng_mix.integers(0, len(x_order) - 6 + 1))
    seed_sites = x_order[st : st + 6]
    seed_set = set(int(s) for s in seed_sites)

    # Phase 1: shared Omega_1 from 6-site local seed patch ONLY!
    Omega_1 = _fit_phase1_seed_omega(r_dec["x"][seed_sites], r_dec["Q"][seed_sites], sx_full, w.D_compact, w.W, np.random.default_rng(seed ^ 0x1111))

    # Phase 2: FULL 50/50 SYMMETRIC union on ALL 24 training sites (including the 6 seed sites — exact 1:1 symmetry!)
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

    out = {"clash": clash, "seed": seed}
    for mode in ("live_pool", "discrete_pool", "live_single", "frozen", "seed_only"):
        if mode == "seed_only":
            Om = Omega_1
            chosen_x = r_dec["x"][seed_sites]
            chosen_Q = r_dec["Q"][seed_sites]
            auc_all = auc_new = pa_new = 0.0
            t1x = False
        else:
            res = _run_phase2_symmetric(x_cand, Q_cand, Omega_1, sx_full, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321))
            Om = res["Omega"]
            sc = res["cand_score"]
            auc_all = _auroc(sc, is_p0)
            auc_new = _auroc(sc[is_new_mask], is_p0[is_new_mask])
            picks = np.array([0 if sc[2 * k] >= sc[2 * k + 1] else 1 for k in range(len(tr_idx))])
            new_k = np.array([int(s) not in seed_set for s in tr_idx], dtype=bool)
            pa_new = float(np.mean(picks[new_k] == slot_p0[new_k]))
            ord_all = np.argsort(sc)[::-1]
            sc_s = sc[ord_all]
            cut = int(np.argmax(sc_s[:-1] - sc_s[1:])) + 1
            t1x = (cut == len(tr_idx)) and bool(np.all(is_p0[ord_all[:cut]] == 1))
            chosen_x = r_dec["x"][tr_idx]
            chosen_Q = np.array([Q_cand[2 * k + picks[k]] for k in range(len(tr_idx))])

        ev, V = skew_eigh_batch(Om[None, :, :])
        ev, V = ev[0], V[0]
        U_tr = ((np.exp(-1j * chosen_x[:, None] * ev[None, :]) * (chosen_Q @ V.conj())) @ V.T).real
        q_sum = np.sum(U_tr, axis=0)
        nrm = float(np.linalg.norm(q_sum))
        ht = 0.0
        if nrm > 1e-12:
            psi = ((np.exp(1j * r_dec["x"][:, None] * ev[None, :]) * (V.conj().T @ (q_sum / nrm))[None, :]) @ V.T).real
            x2q = sum(1 for i in w.wave_held_sites if int(np.argmax(r_dec["Q"] @ psi[int(i)])) == int(i))
            q2x = sum(1 for i in w.wave_held_sites if int(np.argmax(psi @ r_dec["Q"][int(i)])) == int(i))
            ht = 0.5 * (x2q + q2x) / len(w.wave_held_sites)
        out[mode] = {"auc_all": auc_all, "auc_new": auc_new, "pa_new": pa_new, "t1x": t1x, "ht": ht}
    return out


def main():
    t0 = time.time()
    jobs = [(c, s) for c in ("galois7", "mirror") for s in DEV_SEEDS[:6]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_w_panel_c, jobs))
    for c in ("galois7", "mirror"):
        sub = [r for r in rows if r["clash"] == c]
        print(f"\n=== EULER-RIEMANN PANEL C (Phase-1 6-site Omega_1 -> Full 50/50 1:1 Union, {c}, Z_30, n=6) ===")
        for m in ("live_pool", "discrete_pool", "live_single", "frozen", "seed_only"):
            print(f"  {m:14s}: all_AUC={np.mean([r[m]['auc_all'] for r in sub]):.4f} | new_AUC={np.mean([r[m]['auc_new'] for r in sub]):.4f} | new_pa={np.mean([r[m]['pa_new'] for r in sub]):.3f} ({sum(r[m]['pa_new']==1.0 for r in sub)}/6 exact) | T1_cliff={sum(r[m]['t1x'] for r in sub)}/6 | ht={np.mean([r[m]['ht'] for r in sub]):.3f}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
