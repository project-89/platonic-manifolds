"""Fast 90-second DEV test of 100% ZERO-SEED (S=0!) Spontaneous Symmetry Breaking on exact 1:1 50/50
coherent two-wave clashes (galois & mirror) — ZERO seed loophole, ZERO pair-count bias!
Fixes the two bugs that degraded Panel S in diag_rj1_breakthrough_test.py:
  1. Clean zero-clamp decoupled baseline crystals (15% lies, zero folded input lines!).
  2. Smooth local lock-in [0, 3] BEFORE K_wave CLR ramps up over [3, 6] (zero premature starvation
     while Omega is still random!), followed by active variational env_{ij}-gated CLR during the
     adiabatic RG widening sweep [6, 20] -> [20, 24] blend -> [24, 32] autonomous settling!
Tests BOTH Z_18 (W=18, D=phi(18)=6, SO(6), 3 Cartan planes) AND Z_30 (W=30, D=phi(30)=8, SO(8), 4 Cartan planes)
head-to-head: live_pool vs live_single vs discrete_pool vs frozen!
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
from experiments.geometry_of_number.adiabatic_one_wave.worlds import (
    DEV_SEEDS,
    _build_strictly_disjoint_world,
    make_disjoint_z30_world,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import bessel_r0, clr_cost_exact


def make_disjoint_z18_world(seed: int, frac_lie_ar: float = 0.15, frac_lie_fi: float = 0.15):
    """Strictly disjoint Z_18 world: Aff+(R) on {1..18} (+1,+2,+3,*2,*3) vs SO(phi(18))=SO(6) (+5,+7,*5,*7) mod 18."""
    return _build_strictly_disjoint_world(
        seed=seed, W=18, D=6,
        ar_mult_primes=(2, 3),
        fi_add_shifts=(5, 7, 8),
        fi_mult_primes=(5, 7),
        n_wave_held=4,
        frac_lie_ar=frac_lie_ar,
        frac_lie_fi=frac_lie_fi,
        holdout_frac=0.15,
    )


def _auroc_sym(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    a = wins / max(1, len(pos) * len(neg))
    return max(a, 1.0 - a)


def _run_zero_seed_ssb(
    x_cand: np.ndarray,
    Q_cand: np.ndarray,
    sx_full: float,
    D: int,
    W_orig: int,
    mode: str,
    rng: np.random.Generator,
    R_b: int = 16,
    n_rounds: int = 2,
    eta_k_wave: float = 2.0,
) -> dict:
    """100% ZERO-SEED (S=0) variational env_{ij}-gated Foundation CLR on exact 1:1 50/50 union!"""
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
        # Moderate random skew probe (breaks mirror Omega=0 fixed point without violating Nyquist!)
        Om_raw = rng.normal(0.0, 0.65, size=(R_b, D, D))
        Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()
        n_steps = 3600  # 36.0 units

        def sched(t_p: float):
            # [0, 3]: local break-in (m_rg=1.0, ekw ramps smoothly 0 -> eta_k_wave over [2, 6])
            #         so random Omega locks a local direction before CLR amplifies/starves!
            # [8, 22]: smooth adiabatic RG widening m_rg: 1 -> W_orig
            # [22, 26]: blend -> env === 1.0
            # [26, 36]: strictly autonomous zero-work settling!
            u_rg, _ = _smooth_step(t_p, 8.0, 22.0)
            m_rg = float(W_orig) ** u_rg
            bl, _ = _smooth_step(t_p, 22.0, 26.0)
            win_alpha = 1.0 - bl
            kw_ramp = 1.0 if rd > 0 else _smooth_step(t_p, 2.0, 6.0)[0]
            ekw_t = eta_k_wave * kw_ramp
            f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
            inv_eta = max(1e-9, (1.0 - f_g) * (m_rg * m_rg) / eta_Om_local_unit + f_g / eta_om_glob_eff)
            return win_alpha, m_rg, 1.0 / inv_eta, ekw_t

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
        # Single-root branching into Round 1 (Euler Panel S style: consolidate winning attractor!)
        Kw_pool = best_Kw.copy()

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
    kind, seed = args
    p_nc = AdiabaticOneWaveParams(T_cool=24.0, T_k_ar_start=26.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    if kind == "z18":
        w = make_disjoint_z18_world(seed, 0.15, 0.15)
        gal_m = 5
    else:
        w = make_disjoint_z30_world(seed, 0.15, 0.15)
        gal_m = 7
    ib = make_init_bundle(np.random.default_rng(_sub_seed(seed, kind, "init")), p_nc.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p_nc)
    r_c = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p_nc, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    inv_perm = np.argsort(w.perm)
    gal_map = np.array([int(w.perm[(((gal_m * (int(inv_perm[s]) + 1) + 1) % w.W or w.W) - 1)]) for s in range(w.W)], dtype=np.int64)
    mir_map = np.array([int(w.perm[(w.W + 1 - (int(inv_perm[s]) + 1)) - 1]) for s in range(w.W)], dtype=np.int64)
    tr_idx = np.flatnonzero(w.wave_train_mask)
    sx_full = float(np.maximum(np.std(r_c["x"][tr_idx]), 1e-3))

    out = {"kind": kind, "seed": seed}
    for clash, rmap in (("galois", gal_map), ("mirror", mir_map)):
        rng_mix = np.random.default_rng(seed ^ (0xE111 if clash == "galois" else 0xF222))
        x_cand = np.zeros(2 * len(tr_idx))
        Q_cand = np.zeros((2 * len(tr_idx), w.D_compact))
        is_p0 = np.zeros(2 * len(tr_idx), dtype=np.int64)
        slot_p0 = np.zeros(len(tr_idx), dtype=np.int64)
        for k, site in enumerate(tr_idx):
            site = int(site)
            flip = int(rng_mix.integers(0, 2))
            slot_p0[k] = flip
            rs = int(rmap[site])
            x_cand[2 * k] = x_cand[2 * k + 1] = r_c["x"][site]
            if flip == 0:
                Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k] = r_c["Q"][site], r_c["Q"][rs], 1
            else:
                Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k + 1] = r_c["Q"][rs], r_c["Q"][site], 1

        row_c = {}
        for mode in ("live_pool", "live_single", "discrete_pool", "frozen"):
            res = _run_zero_seed_ssb(x_cand, Q_cand, sx_full, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321), R_b=16)
            sc = res["cand_score"]
            auc_sym = _auroc_sym(sc, is_p0)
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
            ht = _eval_ht(r_c["x"], r_c["Q"], r_c["x"][tr_idx], chosen_Q, res["Omega"], w.wave_held_sites, None if win_b == 0 else rmap)
            row_c[mode] = {"auc": auc_sym, "pa": pa, "t1x": t1x, "ht": ht, "win_b": win_b}
        out[clash] = row_c
    return out


def main():
    t0 = time.time()
    jobs = [(k, s) for k in ("z18", "z30") for s in DEV_SEEDS[:6]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker, jobs))
    for k in ("z18", "z30"):
        sub_k = [r for r in rows if r["kind"] == k]
        print(f"\n================ ZERO-SEED SSB (S=0, 100% blind 50/50 1:1 union, {k.upper()}, R_b=16, n=6) ================")
        for clash in ("galois", "mirror"):
            print(f"  --- {clash} ---")
            for m in ("live_pool", "live_single", "discrete_pool", "frozen"):
                sub = [r[clash][m] for r in sub_k]
                b0 = sum(x["win_b"] == 0 for x in sub)
                print(f"    {m:13s}: sym_AUC={np.mean([x['auc'] for x in sub]):.4f} | pa={np.mean([x['pa'] for x in sub]):.3f} ({sum(x['pa']==1.0 for x in sub)}/6 exact) | T1={sum(x['t1x'] for x in sub)}/6 | ht={np.mean([x['ht'] for x in sub]):.3f} | P0/P1={b0}/{len(sub)-b0}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
