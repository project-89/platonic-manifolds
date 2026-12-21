"""Exploratory DEV-only Probe C (seeds 1090001..1090006):
Symmetric 50/50 Coherent Two-Wave De-Mixing (Euler A U B symmetry on our R-X17 One-Wave Bridge!).

Overlay TWO 100%-coherent, mutually incompatible cross-place correspondences on the same Z_30 maps:
  - Galois automorphism clash: P_0 (n -> n, carrier A) vs P_1 (n -> 7*n mod 30, carrier 7A)!
  - Mirror clash:              P_0 (n -> n, carrier +A) vs P_1 (n -> 31 - n, carrier -A)!
Slot order (0/1) is randomly coin-flipped per training site (ZERO branch labels, ZERO clues!).
Compares living K_wave CLR (single-pass & full-adiabatic multi-round live_pool) vs
Euler's headline villain (discrete_pool) and static frozen K_wave === 0.45!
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


def _auroc_sym(scores: np.ndarray, labels: np.ndarray) -> float:
    """Symmetric AUROC = max(AUROC(labels==1), AUROC(labels==0)) since spontaneous de-mixing can pick EITHER coherent wave!"""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    a = wins / max(1, len(pos) * len(neg))
    return max(a, 1.0 - a)


def _run_two_wave(
    x_cand: np.ndarray,
    Q_cand: np.ndarray,
    D: int,
    W_orig: int,
    mode: str,
    rng: np.random.Generator,
    R_b: int = 8,
    n_rounds: int = 2,
) -> dict:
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
    dt = 0.010

    # KEY: in live_pool / discrete_pool, EVERY round runs the FULL adiabatic local->global lock [54..102]!
    # And for spontaneous branching (Euler Panel S style!), pool ONLY replicates matching the winning root branch
    # (or simply carry the winning single root's K_wave into Round 1 with fresh Omega probes)!
    Kw_pool = np.full((M, M), params.k0_wave, dtype=np.float64)
    rounds = 1 if mode in ("live_single", "frozen") else n_rounds

    best_Om = None
    best_Kw = None
    T_rg_end = params.T_lock_end + 0.75 * (params.T_win_open_end - params.T_lock_end)

    for rd in range(rounds):
        Om_raw = rng.normal(0.0, 0.3, size=(R_b, D, D))
        Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()

        t_start = 54.0
        t_end = 102.0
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
            if t_phys < params.T_kw_start:
                ekw_t = 0.0
            else:
                ramp_kw = min(1.0, (t_phys - params.T_kw_start) / max(1e-9, params.T_kw_span))
                ekw_t = params.eta_k_wave * (0.002 + 0.998 * ramp_kw)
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
                if mode in ("live_pool", "live_single"):
                    kw_u = Kw_p[:, triu_i, triu_j]
                    dk = ekw_t * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
                    dKp[:, triu_i, triu_j] = dk
                    dKp[:, triu_j, triu_i] = dk
                elif mode == "discrete_pool":
                    kw_u = Kw_r[:, triu_i, triu_j]
                    dk = ekw_t * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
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

        # Euler Panel-S spontaneous branching: seed next round from the single winning root's K_wave
        # (so two independent roots choosing A vs 7A never average each other out!)
        Kw_pool = best_Kw.copy()

    _, c_b, _, _, _ = demodulate_and_grad(x_cand[None, :], Q_cand[None, :, :], best_Om[None, :, :], np.zeros((1, M, M)))
    if mode == "frozen":
        cand_score = np.sum(pair_mask * c_b[0], axis=1)
    else:
        cand_score = np.sum(pair_mask * best_Kw, axis=1)
    return {"Omega": best_Om, "K_wave": best_Kw, "cand_score": cand_score}


def _worker(args):
    clash, seed = args
    params = AdiabaticOneWaveParams()
    w = make_disjoint_z30_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g2", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)

    # Canonical integer map: perm[n-1] = site index of integer n in {1..30}
    inv_perm = np.argsort(w.perm)  # inv_perm[site] = n - 1
    rival_map = np.zeros(w.W, dtype=np.int64)
    for site in range(w.W):
        n = int(inv_perm[site]) + 1
        if clash == "galois7":
            # Fixed-point-free exact affine automorphism: n -> (7*n + 1) mod 30 in {1..30}
            # (6n ≡ -1 mod 30 has ZERO solutions since gcd(6,30)=6 ∤ 1!)
            n_r = (7 * n + 1) % w.W
            if n_r == 0:
                n_r = w.W
        else:
            # mirror: n -> 31 - n
            n_r = w.W + 1 - n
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
        res = _run_two_wave(x_cand, Q_cand, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321))
        sc = res["cand_score"]
        auc = _auroc_sym(sc, is_p0)
        # Blind per-site pick; check agreement with EITHER P_0 or P_1 (spontaneous symmetry breaking!)
        picks = np.array([0 if sc[2 * k] >= sc[2 * k + 1] else 1 for k in range(len(tr_idx))])
        acc_p0 = float(np.mean(picks == slot_p0))
        acc_p1 = float(np.mean(picks != slot_p0))
        picked_branch = 0 if acc_p0 >= acc_p1 else 1
        pair_acc = max(acc_p0, acc_p1)

        # Out-of-sample held-site translation evaluated against the CHOSEN branch (P_0 or P_1)!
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
            x2q_ok = 0
            q2x_ok = 0
            for i in w.wave_held_sites:
                i = int(i)
                tgt_q_idx = i if picked_branch == 0 else int(rival_map[i])
                if int(np.argmax(r_dec["Q"] @ psi_all[i])) == tgt_q_idx:
                    x2q_ok += 1
                if int(np.argmax(psi_all @ r_dec["Q"][tgt_q_idx])) == i:
                    q2x_ok += 1
            ht = 0.5 * (x2q_ok + q2x_ok) / len(w.wave_held_sites)
        out[mode] = {"auc": auc, "pair_acc": pair_acc, "held_trans": ht, "branch": picked_branch}
    return out


def main():
    t0 = time.time()
    jobs = [(c, s) for c in ("galois7", "mirror") for s in DEV_SEEDS[:6]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker, jobs))
    for clash in ("galois7", "mirror"):
        sub = [r for r in rows if r["clash"] == clash]
        print(f"\n=== PROBE C ({clash}): Symmetric 50/50 Coherent Two-Wave De-Mixing (Z_30, n={len(sub)}) ===", flush=True)
        for mode in ("live_pool", "discrete_pool", "live_single", "frozen"):
            aucs = [r[mode]["auc"] for r in sub]
            pacc = [r[mode]["pair_acc"] for r in sub]
            hts = [r[mode]["held_trans"] for r in sub]
            exact = sum(r[mode]["pair_acc"] == 1.0 for r in sub)
            b0 = sum(r[mode]["branch"] == 0 for r in sub)
            print(f"  {mode:14s}: sym_AUROC={np.mean(aucs):.4f} | blind_pair_acc={np.mean(pacc):.3f} ({exact}/{len(sub)} exact) | blind_held_trans={np.mean(hts):.3f} | branch(P0/P1)={b0}/{len(sub)-b0}", flush=True)
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
