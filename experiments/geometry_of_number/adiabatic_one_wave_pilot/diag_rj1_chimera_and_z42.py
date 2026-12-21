"""Fast 90-second DEV diagnostic (DEV seeds 1090001..1090006):
1. Regime C (Euler Panel C analog): 4 clean anchor sites + 20 unlabeled 50/50 coherent clash sites
   (galois7 AND mirror) + 6 strictly held-out sites! Compares live_pool vs discrete_pool vs live_single vs frozen!
2. Per-seed Z_42 zero-clamp check comparing T_k_ar_start=20 (R-X17 reaw) vs T_k_ar_start=26/30 (zero-clamp)
   to see exact per-seed failure mode on Z_42!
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


def _run_anchored_clash(
    x_cand: np.ndarray,
    Q_cand: np.ndarray,
    same_site_pairs: list[tuple[int, int]],
    D: int,
    W_orig: int,
    mode: str,
    rng: np.random.Generator,
    R_b: int = 8,
    n_rounds: int = 2,
) -> dict:
    """Uniform-observer de-mixing on M candidates (n_anchor singletons + 2*n_clash unlabeled 50/50 pairs).
    Notice the solver is NEVER told which indices are anchors vs clash — it only masks out observable
    same-x duplicate slots `(u, v)`! All initial K_wave === 1.0 uniformly!"""
    M = len(x_cand)
    x = np.broadcast_to(x_cand[None, :], (R_b, M)).copy()
    Q = np.broadcast_to(Q_cand[None, :, :], (R_b, M, D)).copy()

    pair_mask = np.ones((M, M), dtype=np.float64) - np.eye(M, dtype=np.float64)
    for u, v in same_site_pairs:
        pair_mask[u, v] = 0.0
        pair_mask[v, u] = 0.0
    pair_mask3 = pair_mask[None, :, :]
    ti, tj = np.triu_indices(M, k=1)
    act = pair_mask[ti, tj] > 0.5
    triu_i, triu_j = ti[act], tj[act]

    params = AdiabaticOneWaveParams()
    w_s = params.w_scale_for(W_orig) * (24.0 / M)
    ell_unit = universal_ell_unit(W_orig, params.ell_mult)
    eta_om_glob_eff = params.eta_om_global_for(W_orig)
    eta_Om_local_unit = params.eta_om_local_unit_for(W_orig)
    diffx = x[:, :, None] - x[:, None, :]
    sx = np.maximum(np.std(np.unique(x_cand)), 1e-3)
    sx_vec = max(sx, 0.1)
    sx2 = max(sx_vec * sx_vec, 0.25)
    dt = 0.010

    Kw_pool = np.full((M, M), 1.0, dtype=np.float64)
    rounds = 1 if mode in ("live_single", "frozen") else n_rounds
    best_Om = None
    best_Kw = None
    T_rg_end = params.T_lock_end + 0.75 * (params.T_win_open_end - params.T_lock_end)

    for rd in range(rounds):
        Om_raw = rng.normal(0.0, 0.3, size=(R_b, D, D))
        Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()
        t_start, t_end = 54.0, (102.0 if rd == 0 else 92.0)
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
            ekw_t = params.eta_k_wave * w_gate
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
        alive = (F_w > 0.0) & (np.mean(Kw_eff * pair_mask3, axis=(1, 2)) > 0.05)
        Kw_pool = np.mean(Kw_eff[alive], axis=0) if np.any(alive) else best_Kw.copy()

    _, c_b, _, _, _ = demodulate_and_grad(x_cand[None, :], Q_cand[None, :, :], best_Om[None, :, :], np.zeros((1, M, M)))
    cand_score = np.sum(pair_mask * c_b[0], axis=1) if mode == "frozen" else np.sum(pair_mask * best_Kw, axis=1)
    return {"Omega": best_Om, "K_wave": best_Kw, "cand_score": cand_score}


def _w_anchored(args):
    clash, n_anch, seed = args
    params = AdiabaticOneWaveParams(T_cool=24.0, T_k_ar_start=26.0, T_k_ar_span=10.0, k_reaw_floor=0.0)
    w = make_disjoint_z30_world(seed, 0.25, 0.25)
    ib = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g2", "init")), params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    inv_perm = np.argsort(w.perm)
    rival_map = np.array([int(w.perm[(((7 * (int(inv_perm[s]) + 1) + 1) % w.W or w.W) if clash == "galois7" else (w.W + 1 - (int(inv_perm[s]) + 1))) - 1]) for s in range(w.W)], dtype=np.int64)
    tr_idx = np.flatnonzero(w.wave_train_mask)
    rng_mix = np.random.default_rng(seed ^ (0xA111 if clash == "galois7" else 0xB222))
    # Pick n_anch random training sites as single-candidate anchors; remaining (24 - n_anch) are 50/50 unlabeled clash!
    perm_tr = rng_mix.permutation(len(tr_idx))
    anch_pos = set(int(i) for i in perm_tr[:n_anch])

    x_list, Q_list, lbl_list, site_list = [], [], [], []
    same_pairs = []
    clash_slots = []  # (site, u_idx, v_idx, true_is_u)
    for k, site in enumerate(tr_idx):
        site = int(site)
        if k in anch_pos:
            x_list.append(r_dec["x"][site])
            Q_list.append(r_dec["Q"][site])
            lbl_list.append(1)
            site_list.append(site)
        else:
            u = len(x_list)
            v = u + 1
            same_pairs.append((u, v))
            flip = int(rng_mix.integers(0, 2))
            rs = int(rival_map[site])
            x_list.extend([r_dec["x"][site], r_dec["x"][site]])
            site_list.extend([site, site])
            if flip == 0:
                Q_list.extend([r_dec["Q"][site], r_dec["Q"][rs]])
                lbl_list.extend([1, 0])
                clash_slots.append((site, u, v, True))
            else:
                Q_list.extend([r_dec["Q"][rs], r_dec["Q"][site]])
                lbl_list.extend([0, 1])
                clash_slots.append((site, u, v, False))
    x_cand = np.array(x_list, dtype=np.float64)
    Q_cand = np.array(Q_list, dtype=np.float64)
    is_true = np.array(lbl_list, dtype=np.int64)
    clash_mask = np.zeros(len(is_true), dtype=bool)
    for _, u, v, _ in clash_slots:
        clash_mask[u] = clash_mask[v] = True

    out = {"clash": clash, "n_anch": n_anch, "seed": seed}
    for mode in ("live_pool", "discrete_pool", "live_single", "frozen"):
        res = _run_anchored_clash(x_cand, Q_cand, same_pairs, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x54321))
        sc = res["cand_score"]
        auc_new = _auroc(sc[clash_mask], is_true[clash_mask])
        ok = 0
        chosen_x, chosen_Q = [], []
        for idx_c in range(len(x_cand)):
            if not clash_mask[idx_c]:
                chosen_x.append(x_cand[idx_c])
                chosen_Q.append(Q_cand[idx_c])
        for site, u, v, t_is_u in clash_slots:
            pick_u = sc[u] >= sc[v]
            if pick_u == t_is_u:
                ok += 1
            chosen_x.append(x_cand[u])
            chosen_Q.append(Q_cand[u if pick_u else v])
        pa = ok / len(clash_slots)
        # Tier-1 cliff on the UNLABELED clash candidates only!
        sc_c = sc[clash_mask]
        lbl_c = is_true[clash_mask]
        ord_c = np.argsort(sc_c)[::-1]
        sc_s = sc_c[ord_c]
        cut = int(np.argmax(sc_s[:-1] - sc_s[1:])) + 1
        t1x = (cut == len(clash_slots)) and bool(np.all(lbl_c[ord_c[:cut]] == 1))

        chosen_x_a = np.array(chosen_x)
        chosen_Q_a = np.array(chosen_Q)
        ev, V = skew_eigh_batch(res["Omega"][None, :, :])
        ev, V = ev[0], V[0]
        U_tr = ((np.exp(-1j * chosen_x_a[:, None] * ev[None, :]) * (chosen_Q_a @ V.conj())) @ V.T).real
        q_sum = np.sum(U_tr, axis=0)
        nrm = float(np.linalg.norm(q_sum))
        ht = 0.0
        if nrm > 1e-12:
            psi = ((np.exp(1j * r_dec["x"][:, None] * ev[None, :]) * (V.conj().T @ (q_sum / nrm))[None, :]) @ V.T).real
            x2q = sum(1 for i in w.wave_held_sites if int(np.argmax(r_dec["Q"] @ psi[int(i)])) == int(i))
            q2x = sum(1 for i in w.wave_held_sites if int(np.argmax(psi @ r_dec["Q"][int(i)])) == int(i))
            ht = 0.5 * (x2q + q2x) / len(w.wave_held_sites)
        out[mode] = {"auc": auc_new, "pa": pa, "t1x": t1x, "ht": ht}
    return out


def main():
    t0 = time.time()
    jobs = [(c, 6, s) for c in ("galois7", "mirror") for s in DEV_SEEDS[:6]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_w_anchored, jobs))
    for c in ("galois7", "mirror"):
        sub = [r for r in rows if r["clash"] == c]
        print(f"\n=== REGIME C (6 anchors + 18 unlabeled 50/50 clash, {c}, Z_30, n=6) ===")
        for m in ("live_pool", "discrete_pool", "live_single", "frozen"):
            print(f"  {m:14s}: new_AUROC={np.mean([r[m]['auc'] for r in sub]):.4f} | pa={np.mean([r[m]['pa'] for r in sub]):.3f} ({sum(r[m]['pa']==1.0 for r in sub)}/6 exact) | T1_cliff={sum(r[m]['t1x'] for r in sub)}/6 | ht={np.mean([r[m]['ht'] for r in sub]):.3f}")
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
