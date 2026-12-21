"""10-seed DEV power & tie-count check (DEV seeds 1090001..1090010) for Gates 3 & 4 (Panel C):
Checks S=6 and S=7 with 10 units of autonomous settling [24, 34] on BOTH galois7 and mirror,
printing exact paired wins/losses/ties of live_single (and live_pool) vs discrete_pool, frozen, and seed_only!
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


def _fit_phase1_local(x_sub, Q_sub, sx_full, D, W_orig, rng, R_b=12):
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
    for step in range(2600):
        t_p = step * dt
        u, _ = _smooth_step(t_p, 6.0, 17.0)
        m_rg = float(S) ** u
        bl, _ = _smooth_step(t_p, 17.0, 20.0)
        win_alpha = 1.0 - bl
        if win_alpha > 0.0:
            ell_b = sx_full * ell_unit * m_rg
            env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
        else:
            env = np.ones_like(diffx)
        W_pair = w_s * pm * env
        f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
        eta = 1.0 / max(1e-9, (1.0 - f_g) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit + f_g * sx2 / eta_om_glob_eff)
        _, _, _, _, gOm1 = demodulate_and_grad(x, Q, Omega, W_pair)
        Omm = Omega + 0.5 * dt * eta * gOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        _, _, _, _, gOm2 = demodulate_and_grad(x, Q, Omm, W_pair)
        Omega = Omega + dt * eta * gOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
    _, c_fin, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_b, S, S)))
    scores = np.sum(pm * c_fin, axis=(1, 2))
    return Omega[int(np.argmax(scores))].copy()


def _run_phase2(x_cand, Q_cand, Omega_1, sx_full, D, W_orig, mode, rng, R_b=8, n_rounds=2, eta_k_wave=2.0):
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
        sig_j = 0.12 if rd == 0 else 0.30
        jitter = rng.normal(0.0, sig_j, size=(R_b, D, D))
        jitter = 0.5 * (jitter - np.swapaxes(jitter, -1, -2))
        Omega = Omega_1[None, :, :] + jitter
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()
        n_steps = 3400  # [0,8] local, [8,20] RG, [20,24] blend, [24,34] 10 units autonomous!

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
    # Also compute Tier-1 cliff ratio = gap(cut) / max_within_gap!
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


def _cliff_margin(sc: np.ndarray, is_p0: np.ndarray) -> float:
    """Normalized physical separation margin: (min(P0) - max(P1)) / max(1e-12, max(sc) - min(sc)).
    Strictly positive iff exact separation holds; near +1.0 for a pure CLR physical cliff!"""
    p0 = sc[is_p0 == 1]
    p1 = sc[is_p0 == 0]
    span = float(np.max(sc) - np.min(sc))
    if span <= 1e-12:
        return 0.0
    return float((np.min(p0) - np.max(p1)) / span)


def _worker(seed: int):
    p_nc = AdiabaticOneWaveParams(T_cool=24.0, T_k_ar_start=26.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    w = make_disjoint_z30_world(seed, 0.15, 0.15)
    ib = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g2", "init")), p_nc.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p_nc)
    r_c = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p_nc, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    inv_perm = np.argsort(w.perm)
    gal_map = np.array([int(w.perm[(((7 * (int(inv_perm[s]) + 1) + 1) % w.W or w.W) - 1)]) for s in range(w.W)], dtype=np.int64)
    mir_map = np.array([int(w.perm[(w.W + 1 - (int(inv_perm[s]) + 1)) - 1]) for s in range(w.W)], dtype=np.int64)
    x_order_all = np.argsort(r_c["x"])

    S_seed = 7
    rng_s = np.random.default_rng(seed ^ 0xA007)
    st = int(rng_s.integers(0, w.W - S_seed + 1))
    seed_sites = x_order_all[st : st + S_seed]
    seed_set = set(int(s) for s in seed_sites)
    non_seed = np.array([int(s) for s in x_order_all if int(s) not in seed_set], dtype=np.int64)
    held_sites = np.sort(rng_s.choice(non_seed, size=6, replace=False)).astype(np.int64)
    held_set = set(int(s) for s in held_sites)
    tr_idx = np.array([int(s) for s in range(w.W) if int(s) not in held_set], dtype=np.int64)
    sx_full = float(np.maximum(np.std(r_c["x"][tr_idx]), 1e-3))

    Omega_1 = _fit_phase1_local(r_c["x"][seed_sites], r_c["Q"][seed_sites], sx_full, w.D_compact, w.W, np.random.default_rng(seed ^ 0xB007))
    seed_ht = _eval_ht(r_c["x"], r_c["Q"], r_c["x"][seed_sites], r_c["Q"][seed_sites], Omega_1, held_sites)

    out = {"seed": seed}
    for clash, rmap in (("galois7", gal_map), ("mirror", mir_map)):
        rng_mix = np.random.default_rng(seed ^ (0x701 if clash == "galois7" else 0x702))
        x_cand = np.zeros(2 * len(tr_idx))
        Q_cand = np.zeros((2 * len(tr_idx), w.D_compact))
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

        ev_s, V_s = skew_eigh_batch(Omega_1[None, :, :])
        ev_s, V_s = ev_s[0], V_s[0]
        U_s = ((np.exp(-1j * r_c["x"][seed_sites][:, None] * ev_s[None, :]) * (r_c["Q"][seed_sites] @ V_s.conj())) @ V_s.T).real
        q_beam_s = np.sum(U_s, axis=0)
        q_beam_s = q_beam_s / max(1e-12, float(np.linalg.norm(q_beam_s)))
        psi_cand_s = ((np.exp(1j * x_cand[:, None] * ev_s[None, :]) * (V_s.conj().T @ q_beam_s)[None, :]) @ V_s.T).real
        sc_so = np.sum(Q_cand * psi_cand_s, axis=1)
        new_k = np.array([int(s) not in seed_set for s in tr_idx], dtype=bool)
        picks_so = np.array([0 if sc_so[2 * k] >= sc_so[2 * k + 1] else 1 for k in range(len(tr_idx))])
        ord_so = np.argsort(sc_so)[::-1]
        sc_so_s = sc_so[ord_so]
        cut_so = int(np.argmax(sc_so_s[:-1] - sc_so_s[1:])) + 1
        t1_so = (cut_so == len(tr_idx)) and bool(np.all(is_p0[ord_so[:cut_so]] == 1))
        row_c = {"seed_only": {
            "auc": _auroc(sc_so[is_new], is_p0[is_new]),
            "pa": float(np.mean(picks_so[new_k] == slot_p0[new_k])),
            "t1x": t1_so,
            "margin": _cliff_margin(sc_so[is_new], is_p0[is_new]),
            "ht": seed_ht,
        }}

        for mode in ("live_single", "discrete_pool", "frozen"):
            res = _run_phase2(x_cand, Q_cand, Omega_1, sx_full, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321))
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
            row_c[mode] = {"auc": auc_new, "pa": pa_new, "t1x": t1x, "margin": _cliff_margin(sc[is_new], is_p0[is_new]), "ht": ht}
        out[clash] = row_c
    return out


def _wlt(a, b):
    d = np.array(a) - np.array(b)
    return int(np.sum(d > 1e-12)), int(np.sum(d < -1e-12)), int(np.sum(np.abs(d) <= 1e-12))


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker, list(DEV_SEEDS)))
    for clash in ("galois7", "mirror"):
        print(f"\n================ DEV-10 POWER CHECK (S=7, sig_j=0.12, [24,34] auto, {clash}, n=10) ================")
        for m in ("live_single", "discrete_pool", "frozen", "seed_only"):
            sub = [r[clash][m] for r in rows]
            print(f"  {m:13s}: new_AUC={np.mean([x['auc'] for x in sub]):.4f} | pa={np.mean([x['pa'] for x in sub]):.3f} ({sum(x['pa']==1.0 for x in sub)}/10) | T1={sum(x['t1x'] for x in sub)}/10 | margin={np.mean([x['margin'] for x in sub]):.3f} | ht={np.mean([x['ht'] for x in sub]):.3f}")
        ls = [r[clash]["live_single"] for r in rows]
        for ctrl in ("discrete_pool", "frozen", "seed_only"):
            cc = [r[clash][ctrl] for r in rows]
            print(f"  PAIRED live_single vs {ctrl:13s}: AUC={_wlt([x['auc'] for x in ls], [x['auc'] for x in cc])} | margin={_wlt([x['margin'] for x in ls], [x['margin'] for x in cc])} | ht={_wlt([x['ht'] for x in ls], [x['ht'] for x in cc])}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
