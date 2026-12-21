"""Fast 90-second DEV breakthrough test (DEV seeds 1090001..1090006):
Tests the two exact physical mechanisms diagnosed from diag_rj1_panel_c_exact.py:
  A. Panel C (Euler-Riemann Local-Seed -> Full 50/50 1:1 Symmetric Union):
     Phase 1 fits Omega_1 on S=10 contiguous sites (spanning R^8 with 2 DOF margin,
     leaving 14 unseen training clash sites + 6 held-out sites = 20/30 unseen!).
     Phase 2 unleashes FULL 50/50 1:1 symmetric union on ALL 24 training sites (K_wave = 1.0),
     with proper CLR starvation time (w_gate=1.0, 8 units local env-gated CLR before RG sweep!).
     Compares live_pool vs discrete_pool vs live_single vs frozen vs seed_only!
  B. Panel S (ZERO-SEED 100% Blind 50/50 Symmetric Union, S=0!):
     Tests whether R_b=24 probes (clearing SO(8)'s 2/16 Cartan chimera combinatorics!) +
     proper local env-gated CLR time constant yields spontaneous 6/6 exact de-mixing on
     galois7 and mirror, head-to-head vs discrete_pool and frozen!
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


def _auroc(scores: np.ndarray, labels: np.ndarray, sym: bool = False) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    a = wins / max(1, len(pos) * len(neg))
    return max(a, 1.0 - a) if sym else a


def _fit_phase1_seed_omega(
    x_seed: np.ndarray,
    Q_seed: np.ndarray,
    sx_full: float,
    D: int,
    W_orig: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Brief Phase-1 local carrier lock on S contiguous seed sites ONLY (K_wave === 1.0, zero CLR).
    Uses strictly local-to-patch RG widening (no global information outside the S-site patch)."""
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
    # 16 units: 4 local lock + 8 widening across the local patch + 4 settling
    for step in range(1600):
        t_p = step * dt
        u, _ = _smooth_step(t_p, 4.0, 12.0)
        m_rg = float(S) ** u
        bl, _ = _smooth_step(t_p, 12.0, 14.0)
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
    return Omega[int(np.argmax(scores))].copy()


def _run_demix_phase2(
    x_cand: np.ndarray,
    Q_cand: np.ndarray,
    Omega_init_center: np.ndarray | None,
    sx_full: float,
    D: int,
    W_orig: int,
    mode: str,
    rng: np.random.Generator,
    R_b: int = 8,
    n_rounds: int = 2,
    eta_k_wave: float = 2.0,
) -> dict:
    """Variational env_{ij}-gated Foundation CLR on FULL 50/50 1:1 symmetric union!
    Proper time-scale separation:
      [0, 8]   : local env (m_rg=1) with w_gate=1.0 -> rival local pairs starve from K=1.0 to <0.02!
      [8, 22]  : smooth adiabatic RG widening m_rg: 1 -> W_orig + blend -> env === 1.0!
      [22, 32] : autonomous zero-work settling (env === 1.0, w_gate === 1.0)!
    """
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
    best_Om = np.zeros((D, D), dtype=np.float64)
    best_Kw = Kw_pool.copy()

    for rd in range(rounds):
        if Omega_init_center is None:
            # Zero-seed spontaneous symmetry breaking: Nyquist-safe random skew init
            a_est = sx_full * math.sqrt(12.0 / max(1.0, float(W_orig * W_orig - 1)))
            sig_om = 0.65 / max(1e-6, a_est * math.sqrt(float(D)))
            Om_raw = rng.normal(0.0, sig_om, size=(R_b, D, D))
            Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
        else:
            # Panel C: start near shared Phase-1 Omega_1 (tiny matched jitter 0.05 on rd=0, 0.25 on rd>=1)
            sig_j = 0.05 if rd == 0 else 0.25
            jitter = rng.normal(0.0, sig_j, size=(R_b, D, D))
            jitter = 0.5 * (jitter - np.swapaxes(jitter, -1, -2))
            Omega = Omega_init_center[None, :, :] + jitter

        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()
        n_steps = 3200  # 32.0 units

        def sched(t_p: float):
            u_rg, _ = _smooth_step(t_p, 8.0, 20.0)
            m_rg = float(W_orig) ** u_rg
            bl, _ = _smooth_step(t_p, 20.0, 24.0)
            win_alpha = 1.0 - bl
            w_gate = 1.0
            ekw_t = eta_k_wave
            f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
            inv_eta = max(1e-9, (1.0 - f_g) * (m_rg * m_rg) / eta_Om_local_unit + f_g / eta_om_glob_eff)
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
        # Consolidate winning coherent attractor (or top non-collapsed cluster near best F_w)
        top_mask = F_w >= (0.90 * F_w[b_idx]) if F_w[b_idx] > 0.0 else (np.arange(R_b) == b_idx)
        Kw_pool = np.mean(Kw_eff[top_mask], axis=0)

    _, c_b, _, _, _ = demodulate_and_grad(x_cand[None, :], Q_cand[None, :, :], best_Om[None, :, :], np.zeros((1, M, M)))
    cand_score = np.sum(pair_mask * c_b[0], axis=1) if mode == "frozen" else np.sum(pair_mask * best_Kw, axis=1)
    return {"Omega": best_Om, "K_wave": best_Kw, "cand_score": cand_score}


def _eval_ht(x_all, Q_all, chosen_x, chosen_Q, Om, held_sites, target_map=None) -> float:
    ev, V = skew_eigh_batch(Om[None, :, :])
    ev, V = ev[0], V[0]
    U_tr = ((np.exp(-1j * chosen_x[:, None] * ev[None, :]) * (chosen_Q @ V.conj())) @ V.T).real
    q_sum = np.sum(U_tr, axis=0)
    nrm = float(np.linalg.norm(q_sum))
    if nrm <= 1e-12:
        return 0.0
    psi = ((np.exp(1j * x_all[:, None] * ev[None, :]) * (V.conj().T @ (q_sum / nrm))[None, :]) @ V.T).real
    x2q = sum(1 for i in held_sites if int(np.argmax(Q_all @ psi[int(i)])) == (int(i) if target_map is None else int(target_map[int(i)])))
    q2x = sum(1 for i in held_sites if int(np.argmax(psi @ Q_all[int(i) if target_map is None else int(target_map[int(i)])])) == int(i))
    return 0.5 * (x2q + q2x) / len(held_sites)


def _worker(args):
    panel, clash, seed = args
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

    out = {"panel": panel, "clash": clash, "seed": seed}
    if panel == "C":
        Omega_1 = _fit_phase1_seed_omega(r_dec["x"][seed_sites], r_dec["Q"][seed_sites], sx_full, w.D_compact, w.W, np.random.default_rng(seed ^ 0x1111))
        for mode in ("live_pool", "discrete_pool", "live_single", "frozen", "seed_only"):
            if mode == "seed_only":
                ht = _eval_ht(r_dec["x"], r_dec["Q"], r_dec["x"][seed_sites], r_dec["Q"][seed_sites], Omega_1, w.wave_held_sites)
                out[mode] = {"auc": 0.0, "pa": 0.0, "t1x": False, "ht": ht}
            else:
                res = _run_demix_phase2(x_cand, Q_cand, Omega_1, sx_full, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321), R_b=8, n_rounds=2)
                sc = res["cand_score"]
                auc_new = _auroc(sc[is_new_mask], is_p0[is_new_mask], sym=False)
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
    else:
        # Panel S: ZERO SEED (100% blind 50/50 union, R_b=24 probes!)
        for mode in ("live_single", "discrete_pool", "frozen"):
            res = _run_demix_phase2(x_cand, Q_cand, None, sx_full, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x99999), R_b=24, n_rounds=2)
            sc = res["cand_score"]
            auc_sym = _auroc(sc, is_p0, sym=True)
            picks = np.array([0 if sc[2 * k] >= sc[2 * k + 1] else 1 for k in range(len(tr_idx))])
            acc0 = float(np.mean(picks == slot_p0))
            acc1 = float(np.mean(picks != slot_p0))
            win_b = 0 if acc0 >= acc1 else 1
            pa = max(acc0, acc1)
            ord_all = np.argsort(sc)[::-1]
            sc_s = sc[ord_all]
            cut = int(np.argmax(sc_s[:-1] - sc_s[1:])) + 1
            t1x = (cut == len(tr_idx)) and (bool(np.all(is_p0[ord_all[:cut]] == 1)) or bool(np.all(is_p0[ord_all[:cut]] == 0)))
            chosen_Q = np.array([Q_cand[2 * k + picks[k]] for k in range(len(tr_idx))])
            ht = _eval_ht(r_dec["x"], r_dec["Q"], r_dec["x"][tr_idx], chosen_Q, res["Omega"], w.wave_held_sites, None if win_b == 0 else rival_map)
            out[mode] = {"auc": auc_sym, "pa": pa, "t1x": t1x, "ht": ht, "win_b": win_b}
    return out


def main():
    t0 = time.time()
    jobs = [(p, c, s) for p in ("C", "S") for c in ("galois7", "mirror") for s in DEV_SEEDS[:6]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker, jobs))
    for c in ("galois7", "mirror"):
        sub = [r for r in rows if r["panel"] == "C" and r["clash"] == c]
        print(f"\n=== PANEL C (S=10 local Omega_1 -> Full 50/50 1:1 Union, {c}, Z_30, n=6) ===")
        for m in ("live_pool", "discrete_pool", "live_single", "frozen", "seed_only"):
            print(f"  {m:14s}: new_AUC={np.mean([r[m]['auc'] for r in sub]):.4f} | new_pa={np.mean([r[m]['pa'] for r in sub]):.3f} ({sum(r[m]['pa']==1.0 for r in sub)}/6 exact) | T1_cliff={sum(r[m]['t1x'] for r in sub)}/6 | ht={np.mean([r[m]['ht'] for r in sub]):.3f}")
    for c in ("galois7", "mirror"):
        sub = [r for r in rows if r["panel"] == "S" and r["clash"] == c]
        print(f"\n=== PANEL S (ZERO SEED 100% Blind 50/50 1:1 Union, R_b=24, {c}, Z_30, n=6) ===")
        for m in ("live_single", "discrete_pool", "frozen"):
            b0 = sum(r[m]["win_b"] == 0 for r in sub)
            print(f"  {m:14s}: sym_AUC={np.mean([r[m]['auc'] for r in sub]):.4f} | pa={np.mean([r[m]['pa'] for r in sub]):.3f} ({sum(r[m]['pa']==1.0 for r in sub)}/6 exact) | T1_cliff={sum(r[m]['t1x'] for r in sub)}/6 | ht={np.mean([r[m]['ht'] for r in sub]):.3f} | P0/P1={b0}/{len(sub)-b0}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
