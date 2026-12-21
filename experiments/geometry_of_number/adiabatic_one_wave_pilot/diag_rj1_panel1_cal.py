"""DEV calibration for R-J1 Panel 1 (strictly DEV seeds 1090001..1090010):
Tests:
  Part 1: Zero-clamp open line (T_k_ar_start=26, k_reaw_floor=0) + variational env_{ij}-gated CLR
          across Z_30 (35% lies) and Z_42 (25% lies), compared against post-hoc wave fit & decoupled!
  Part 2: Dimensionless-scale Omega_0 ~ N(0, s0 / (sx * ell_unit)) + variational env_{ij}-gated CLR
          + Euler-style non-collapsed arithmetic live_pool vs discrete_pool vs live_single vs frozen
          on symmetric 50/50 coherent clashes (galois7 AND mirror) on Z_30!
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
from experiments.geometry_of_number.adiabatic_one_wave.run import _eval_metrics, _eval_wave_translation, _sub_seed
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


def _run_two_wave_cal(
    x_cand: np.ndarray,
    Q_cand: np.ndarray,
    D: int,
    W_orig: int,
    mode: str,
    rng: np.random.Generator,
    R_b: int = 8,
    n_rounds: int = 3,
    om_init_rad: float = 0.8,
    ekw_local: float = 0.30,
) -> dict:
    """Symmetric 50/50 two-wave de-mixing with dimensionless Omega_0 and variational env_{ij}-gated CLR."""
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
    om_std = om_init_rad / max(a_step, 1e-3)
    dt = 0.010

    Kw_pool = np.full((M, M), 1.0, dtype=np.float64)
    rounds = 1 if mode in ("live_single", "frozen") else n_rounds

    best_Om = None
    best_Kw = None
    T_rg_end = params.T_lock_end + 0.75 * (params.T_win_open_end - params.T_lock_end)

    for rd in range(rounds):
        # Round 0 uses dimensionless om_std to break mirror fixed point; subsequent rounds test fresh probes
        # drawn from modest scale once Kw_pool already broke symmetry!
        cur_std = om_std if rd == 0 else (0.35 / max(a_step, 1e-3))
        Om_raw = rng.normal(0.0, cur_std, size=(R_b, D, D))
        Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()

        # Round 0: full [54, 102]; Round >= 1: faster [54, 90] (36 units) since Kw_pool is already warm!
        t_start = 54.0
        t_end = 102.0 if rd == 0 else 92.0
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
            # Gentle active CLR from wave onset (ekw_local) ramping to full eta_k_wave as window widens!
            r_in = _smooth_step(t_phys, params.T_wave_on, params.T_wave_on + 1.0)[0]
            r_full = _smooth_step(t_phys, params.T_gate_open_start, params.T_kw_start + params.T_kw_span)[0]
            ekw_t = r_in * (ekw_local + (params.eta_k_wave - ekw_local) * r_full)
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

        # Observable consolidation:
        # Round 0 selects single winning root's K_wave (spontaneous symmetry breaking);
        # Round >= 1 pools arithmetically across all non-collapsed replicates (F_w > 0 & mean_K > 0.05)
        if rd == 0:
            Kw_pool = best_Kw.copy()
        else:
            alive = (F_w > 0.0) & (np.mean(Kw_eff * pair_mask3, axis=(1, 2)) > 0.05)
            Kw_pool = np.mean(Kw_eff[alive], axis=0) if np.any(alive) else best_Kw.copy()

    _, c_b, _, _, _ = demodulate_and_grad(x_cand[None, :], Q_cand[None, :, :], best_Om[None, :, :], np.zeros((1, M, M)))
    if mode == "frozen":
        cand_score = np.sum(pair_mask * c_b[0], axis=1)
    else:
        cand_score = np.sum(pair_mask * best_Kw, axis=1)
    # Tier-1 pure physical gap: largest gap between sorted candidate scores!
    sc_sorted = np.sort(cand_score)[::-1]
    gaps = sc_sorted[:-1] - sc_sorted[1:]
    t1_cut = int(np.argmax(gaps)) + 1
    t1_gap_ratio = float(gaps[t1_cut - 1] / max(sc_sorted[0] - sc_sorted[-1], 1e-12))
    return {
        "Omega": best_Om, "K_wave": best_Kw, "cand_score": cand_score,
        "t1_cut": t1_cut, "t1_gap_ratio": t1_gap_ratio,
    }


def _worker_p2(args):
    clash, seed = args
    params = AdiabaticOneWaveParams(T_k_ar_start=26.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    w = make_disjoint_z30_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g2", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)

    inv_perm = np.argsort(w.perm)
    rival_map = np.zeros(w.W, dtype=np.int64)
    for site in range(w.W):
        n = int(inv_perm[site]) + 1
        n_r = ((7 * n + 1) % w.W or w.W) if clash == "galois7" else (w.W + 1 - n)
        rival_map[site] = int(w.perm[n_r - 1])

    tr_idx = np.flatnonzero(w.wave_train_mask)
    rng_mix = np.random.default_rng(seed ^ (0x7777 if clash == "galois7" else 0x8888))
    x_cand = np.zeros(2 * len(tr_idx), dtype=np.float64)
    Q_cand = np.zeros((2 * len(tr_idx), w.D_compact), dtype=np.float64)
    is_p0 = np.zeros(2 * len(tr_idx), dtype=np.int64)
    slot_p0 = np.zeros(len(tr_idx), dtype=np.int64)
    for k, site in enumerate(tr_idx):
        flip = int(rng_mix.integers(0, 2))
        slot_p0[k] = flip
        r_site = int(rival_map[site])
        x_cand[2 * k] = r_dec["x"][site]
        x_cand[2 * k + 1] = r_dec["x"][site]
        if flip == 0:
            Q_cand[2 * k] = r_dec["Q"][site]
            Q_cand[2 * k + 1] = r_dec["Q"][r_site]
            is_p0[2 * k] = 1
        else:
            Q_cand[2 * k] = r_dec["Q"][r_site]
            Q_cand[2 * k + 1] = r_dec["Q"][site]
            is_p0[2 * k + 1] = 1

    out = {"clash": clash, "seed": seed}
    for mode in ("live_pool", "discrete_pool", "live_single", "frozen"):
        res = _run_two_wave_cal(x_cand, Q_cand, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321))
        sc = res["cand_score"]
        auc = _auroc_sym(sc, is_p0)
        picks = np.array([0 if sc[2 * k] >= sc[2 * k + 1] else 1 for k in range(len(tr_idx))])
        acc_p0 = float(np.mean(picks == slot_p0))
        acc_p1 = float(np.mean(picks != slot_p0))
        picked_branch = 0 if acc_p0 >= acc_p1 else 1
        pair_acc = max(acc_p0, acc_p1)
        # Tier-1 pure cliff exactness: top t1_cut candidates == exact single branch (24/24)?
        order = np.argsort(sc)[::-1]
        top_set = set(int(u) for u in order[:res["t1_cut"]])
        p0_set = set(int(u) for u in range(len(is_p0)) if is_p0[u] == 1)
        p1_set = set(int(u) for u in range(len(is_p0)) if is_p0[u] == 0)
        t1_exact = (top_set == p0_set) or (top_set == p1_set)

        chosen_Q = np.array([Q_cand[2 * k + picks[k]] for k in range(len(tr_idx))])
        ev, V = skew_eigh_batch(res["Omega"][None, :, :])
        ev, V = ev[0], V[0]
        Vh = V.conj().T
        x_tr = r_dec["x"][tr_idx]
        U_tr = ((np.exp(-1j * x_tr[:, None] * ev[None, :]) * (chosen_Q @ V.conj())) @ V.T).real
        q_sum = np.sum(U_tr, axis=0)
        nrm = float(np.linalg.norm(q_sum))
        ht = 0.0
        if nrm > 1e-12:
            q_beam = q_sum / nrm
            psi_all = ((np.exp(1j * r_dec["x"][:, None] * ev[None, :]) * (Vh @ q_beam)[None, :]) @ V.T).real
            x2q_ok = sum(1 for i in w.wave_held_sites if int(np.argmax(r_dec["Q"] @ psi_all[int(i)])) == (int(i) if picked_branch == 0 else int(rival_map[int(i)])))
            q2x_ok = sum(1 for i in w.wave_held_sites if int(np.argmax(psi_all @ r_dec["Q"][int(i) if picked_branch == 0 else int(rival_map[int(i)])])) == int(i))
            ht = 0.5 * (x2q_ok + q2x_ok) / len(w.wave_held_sites)
        out[mode] = {"auc": auc, "pair_acc": pair_acc, "held_trans": ht, "t1_exact": t1_exact, "t1_gap": res["t1_gap_ratio"], "branch": picked_branch}
    return out


def _worker_z42_nc(seed: int):
    p_orig = AdiabaticOneWaveParams()
    p_nc = AdiabaticOneWaveParams(T_k_ar_start=26.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    w = make_disjoint_z42_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g4", "init"))
    ib = make_init_bundle(rng_init, p_orig.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p_orig)
    r_dec = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p_nc, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    r_nc = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p_nc, mode="one_wave_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    m_dec = _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, r_dec, w.wave_train_mask, w.wave_held_sites)
    m_nc = _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, r_nc, w.wave_train_mask, w.wave_held_sites)
    return {"seed": seed, "dec": m_dec, "nc": m_nc}


def main():
    t0 = time.time()
    jobs_p2 = [(c, s) for c in ("galois7", "mirror") for s in DEV_SEEDS[:6]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        f_p2 = [ex.submit(_worker_p2, j) for j in jobs_p2]
        f_z42 = [ex.submit(_worker_z42_nc, s) for s in DEV_SEEDS[:6]]
        rows_p2 = [f.result() for f in f_p2]
        rows_z42 = [f.result() for f in f_z42]

    for clash in ("galois7", "mirror"):
        sub = [r for r in rows_p2 if r["clash"] == clash]
        print(f"\n=== DIM-SCALED OMEGA_0 + ENV-GATED CLR ({clash}, Z_30, n={len(sub)}) ===", flush=True)
        for mode in ("live_pool", "discrete_pool", "live_single", "frozen"):
            aucs = [r[mode]["auc"] for r in sub]
            pacc = [r[mode]["pair_acc"] for r in sub]
            hts = [r[mode]["held_trans"] for r in sub]
            exact = sum(r[mode]["pair_acc"] == 1.0 for r in sub)
            t1x = sum(r[mode]["t1_exact"] for r in sub)
            t1g = np.mean([r[mode]["t1_gap"] for r in sub])
            b0 = sum(r[mode]["branch"] == 0 for r in sub)
            print(f"  {mode:14s}: AUROC={np.mean(aucs):.4f} | pair={np.mean(pacc):.3f} ({exact}/{len(sub)} exact) | T1_cliff={t1x}/{len(sub)} (gap={t1g:.3f}) | ht={np.mean(hts):.3f} | P0/P1={b0}/{len(sub)-b0}", flush=True)

    print(f"\n=== Z_42 ZERO-CLAMP CHECK (T_k_ar_start=26, k_reaw_floor=0, n={len(rows_z42)}) ===", flush=True)
    for tag in ("dec", "nc"):
        print(f"  {tag:4s}: arch={np.mean([r[tag]['arch_held'] for r in rows_z42]):.3f} | fin={np.mean([r[tag]['fin_held'] for r in rows_z42]):.3f} | cw={np.mean([r[tag]['c_wave'] for r in rows_z42]):.3f} | ht={np.mean([r[tag]['held_trans'] for r in rows_z42]):.3f} | lam_med={np.median([r[tag]['lam_err'] for r in rows_z42]):.4f} | mae_med={np.median([r[tag]['med_ae'] for r in rows_z42]):.4f}", flush=True)
    wins_lam = sum(r["nc"]["lam_err"] < r["dec"]["lam_err"] for r in rows_z42)
    wins_mae = sum(r["nc"]["med_ae"] < r["dec"]["med_ae"] for r in rows_z42)
    print(f"  nc vs dec wins: lam={wins_lam}/{len(rows_z42)}, med_ae={wins_mae}/{len(rows_z42)}")
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
