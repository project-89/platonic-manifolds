"""Fast 75-second DEV calibration (DEV seeds 1090001..1090006, caching r_dec ONCE per seed!):
Fixes Phase 1 local seed lock (w_s_seed = w_site_budget / S so Phase 1 cleanly locks the local S-site patch
on 6/6 seeds, while staying strictly local so seed_only cannot predict globally!).
Tests S=8 and S=10 across:
  1. galois7 (exact 1:1 symmetric 50/50 two-wave union P_0 U P_{7n+1})
  2. mirror  (exact 1:1 symmetric 50/50 two-wave union P_0 U P_{31-n})
  3. triad   (exact 1:1:1 three-wave coherent soup P_0 U P_{7n+1} U P_{31-n} — 67% coherent rivals!)
Head-to-head: live_pool vs live_single vs discrete_pool vs frozen vs seed_only!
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
    """Properly scaled Phase-1 local carrier lock on S contiguous seed sites ONLY (K_wave === 1.0)."""
    R_b = 8
    S = len(x_seed)
    x = np.broadcast_to(x_seed[None, :], (R_b, S)).copy()
    Q = np.broadcast_to(Q_seed[None, :, :], (R_b, S, D)).copy()
    pm = (1.0 - np.eye(S, dtype=np.float64))[None, :, :]
    params = AdiabaticOneWaveParams()
    w_s = params.w_site_budget / float(S)
    ell_unit = universal_ell_unit(W_orig, params.ell_mult)
    diffx = x[:, :, None] - x[:, None, :]
    sx_seed = float(np.maximum(np.std(x_seed), 1e-3))

    Om_raw = rng.normal(0.0, 0.3, size=(R_b, D, D))
    Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
    dt = 0.010
    # 20 units: 5 local nearest-neighbor + 10 smooth widening across the S-site patch + 5 settling
    for step in range(2000):
        t_p = step * dt
        u, _ = _smooth_step(t_p, 5.0, 15.0)
        m_rg = float(S) ** u
        bl, _ = _smooth_step(t_p, 15.0, 17.0)
        win_alpha = 1.0 - bl
        if win_alpha > 0.0:
            ell_b = sx_full * ell_unit * m_rg
            env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
        else:
            env = np.ones_like(diffx)
        W_pair = w_s * pm * env
        _, _, _, _, gOm1 = demodulate_and_grad(x, Q, Omega, W_pair)
        # Clean Hessian-matched mobility for the S-site patch!
        ell_eff = min(sx_seed, sx_full * ell_unit * m_rg) if win_alpha > 0.0 else sx_seed
        eta = 1.5 / max(1e-4, w_s * float(S) * (ell_eff * ell_eff))
        Omm = Omega + 0.5 * dt * eta * gOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        _, _, _, _, gOm2 = demodulate_and_grad(x, Q, Omm, W_pair)
        Omega = Omega + dt * eta * gOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
    _, c_fin, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_b, S, S)))
    scores = np.sum(pm * c_fin, axis=(1, 2))
    b = int(np.argmax(scores))
    return Omega[b].copy(), float(scores[b] / max(1.0, float(S * (S - 1))))


def _run_phase2(x_cand, Q_cand, same_groups, Omega_1, sx_full, D, W_orig, mode, rng, R_b=4, n_rounds=2, eta_k_wave=3.0):
    M = len(x_cand)
    n_branches = len(same_groups[0])
    x = np.broadcast_to(x_cand[None, :], (R_b, M)).copy()
    Q = np.broadcast_to(Q_cand[None, :, :], (R_b, M, D)).copy()
    pair_mask = np.ones((M, M), dtype=np.float64) - np.eye(M, dtype=np.float64)
    for grp in same_groups:
        for u in grp:
            for v in grp:
                pair_mask[u, v] = 0.0
    pair_mask3 = pair_mask[None, :, :]
    ti, tj = np.triu_indices(M, k=1)
    act = pair_mask[ti, tj] > 0.5
    triu_i, triu_j = ti[act], tj[act]

    params = AdiabaticOneWaveParams()
    w_s = params.w_scale_for(W_orig) / float(n_branches)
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
        # Round 0 starts near Phase-1 Omega_1; Round 1 probes wider around Omega_1 guided by consolidated Kw_pool!
        sig_j = 0.08 if rd == 0 else 0.35
        jitter = rng.normal(0.0, sig_j, size=(R_b, D, D))
        jitter = 0.5 * (jitter - np.swapaxes(jitter, -1, -2))
        Omega = Omega_1[None, :, :] + jitter
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()
        n_steps = 2600

        def sched(t_p: float):
            u_rg, _ = _smooth_step(t_p, 6.0, 18.0)
            m_rg = float(W_orig) ** u_rg
            bl, _ = _smooth_step(t_p, 18.0, 21.0)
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


def _worker_seed(seed: int):
    """Run r_dec ONCE per seed, then evaluate S=8 and S=10 across galois7, mirror, and triad!"""
    params = AdiabaticOneWaveParams(T_cool=24.0, T_k_ar_start=26.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    w = make_disjoint_z30_world(seed, 0.25, 0.25)
    ib = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g2", "init")), params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    inv_perm = np.argsort(w.perm)
    gal_map = np.array([int(w.perm[(((7 * (int(inv_perm[s]) + 1) + 1) % w.W or w.W) - 1)]) for s in range(w.W)], dtype=np.int64)
    mir_map = np.array([int(w.perm[(w.W + 1 - (int(inv_perm[s]) + 1)) - 1]) for s in range(w.W)], dtype=np.int64)
    tr_idx = np.flatnonzero(w.wave_train_mask)
    sx_full = float(np.maximum(np.std(r_dec["x"][tr_idx]), 1e-3))
    x_order = tr_idx[np.argsort(r_dec["x"][tr_idx])]

    res_all = {"seed": seed}
    for S_seed in (8, 10):
        rng_s = np.random.default_rng(seed ^ (0x1000 * S_seed))
        st = int(rng_s.integers(0, len(x_order) - S_seed + 1))
        seed_sites = x_order[st : st + S_seed]
        seed_set = set(int(s) for s in seed_sites)
        Omega_1, c_seed = _fit_phase1_seed_omega(r_dec["x"][seed_sites], r_dec["Q"][seed_sites], sx_full, w.D_compact, w.W, np.random.default_rng(seed ^ (0x2000 * S_seed)))
        seed_ht = _eval_ht(r_dec["x"], r_dec["Q"], r_dec["x"][seed_sites], r_dec["Q"][seed_sites], Omega_1, w.wave_held_sites)
        res_all[f"S{S_seed}_c_seed"] = c_seed
        res_all[f"S{S_seed}_seed_ht"] = seed_ht

        for clash in ("galois7", "mirror", "triad"):
            rng_mix = np.random.default_rng(seed ^ (0x100 * S_seed + {"galois7": 1, "mirror": 2, "triad": 3}[clash]))
            x_list, Q_list, is_p0_list, is_new_list = [], [], [], []
            same_groups = []
            slot_p0 = []
            for k, site in enumerate(tr_idx):
                site = int(site)
                if clash == "galois7":
                    cands = [(site, 1), (int(gal_map[site]), 0)]
                elif clash == "mirror":
                    cands = [(site, 1), (int(mir_map[site]), 0)]
                else:
                    cands = [(site, 1), (int(gal_map[site]), 0), (int(mir_map[site]), 0)]
                perm_c = rng_mix.permutation(len(cands))
                grp = []
                p0_pos = -1
                for local_pos, idx_c in enumerate(perm_c):
                    cs, lbl = cands[int(idx_c)]
                    g_idx = len(x_list)
                    grp.append(g_idx)
                    if lbl == 1:
                        p0_pos = local_pos
                    x_list.append(r_dec["x"][site])
                    Q_list.append(r_dec["Q"][cs])
                    is_p0_list.append(lbl)
                    is_new_list.append(site not in seed_set)
                same_groups.append(grp)
                slot_p0.append(p0_pos)

            x_cand = np.array(x_list, dtype=np.float64)
            Q_cand = np.array(Q_list, dtype=np.float64)
            is_p0 = np.array(is_p0_list, dtype=np.int64)
            is_new = np.array(is_new_list, dtype=bool)
            new_k = np.array([int(s) not in seed_set for s in tr_idx], dtype=bool)
            slot_p0_a = np.array(slot_p0, dtype=np.int64)

            row_c = {}
            for mode in ("live_pool", "live_single", "discrete_pool", "frozen"):
                res = _run_phase2(x_cand, Q_cand, same_groups, Omega_1, sx_full, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321))
                sc = res["cand_score"]
                auc_new = _auroc(sc[is_new], is_p0[is_new])
                picks = np.array([int(np.argmax([sc[u] for u in grp])) for grp in same_groups])
                pa_new = float(np.mean(picks[new_k] == slot_p0_a[new_k]))
                ord_all = np.argsort(sc)[::-1]
                sc_s = sc[ord_all]
                cut = int(np.argmax(sc_s[:-1] - sc_s[1:])) + 1
                t1x = (cut == len(tr_idx)) and bool(np.all(is_p0[ord_all[:cut]] == 1))
                chosen_Q = np.array([Q_cand[same_groups[k][picks[k]]] for k in range(len(tr_idx))])
                ht = _eval_ht(r_dec["x"], r_dec["Q"], r_dec["x"][tr_idx], chosen_Q, res["Omega"], w.wave_held_sites)
                row_c[mode] = {"auc": auc_new, "pa": pa_new, "t1x": t1x, "ht": ht}
            res_all[f"S{S_seed}_{clash}"] = row_c
    return res_all


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(_worker_seed, list(DEV_SEEDS[:6])))
    for S_seed in (8, 10):
        print(f"\n================ S_seed = {S_seed} (c_seed={[round(r[f'S{S_seed}_c_seed'], 3) for r in rows]}, seed_ht={np.mean([r[f'S{S_seed}_seed_ht'] for r in rows]):.3f}) ================")
        for clash in ("galois7", "mirror", "triad"):
            print(f"  --- {clash} ---")
            for m in ("live_pool", "live_single", "discrete_pool", "frozen"):
                sub = [r[f"S{S_seed}_{clash}"][m] for r in rows]
                print(f"    {m:13s}: new_AUC={np.mean([x['auc'] for x in sub]):.4f} | new_pa={np.mean([x['pa'] for x in sub]):.3f} ({sum(x['pa']==1.0 for x in sub)}/6 exact) | T1={sum(x['t1x'] for x in sub)}/6 | ht={np.mean([x['ht'] for x in sub]):.3f}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
