"""DEV Scout v3b for R-J6: Anonymous Zero-Label 2D Conformal SL(2,R) Manifold + Symplectic Wave Sieve.

Uses our proven zero-clamp 2D conformal SL(2,R) open-line law (from R-X12..R-J1):
  dx = exp(-lam/2) * x_dst - exp(+lam/2) * x_src - bt
  dy = exp(-lam/2) * y_dst - exp(+lam/2) * y_src
with 2D bypass coordinate y, unit-variance anchor, scale-matched Gaussian InfoNCE,
and post-cooling Foundation CliffordCLR (zero mid-run clamps!).

Universe:
  - W = 80 completely anonymous vertices (random permutation of 1..80).
  - ZERO integer names, ZERO prime labels, and ZERO x5, x7, x11, x13, x17, ... edges!
    Only +1, x2, x3 edges + 25% or 35% planted random lies!
  - Stage 2: Exact Energy-Conserving Symplectic Wave-Sieve (Stormer-Verlet / Hamiltonian
    harmonic resonators driven by the emergent coordinate ruler r_hat_i = (x_i - x0_hat)/b_S_hat
    derived purely from the x2/x3 fixed point and +1 step!) + living waveguide cascade pruning.
  - Tests unseen coprime-to-6 primes vs composites in [25..80] (25, 35, 49, 55, 65, 77 vs 14 primes)
    whose prime factors >= 5 NEVER had a single edge in the input graph!
"""
from __future__ import annotations

import math
import numpy as np
from scipy.special import i0e, i1e

from experiments.geometry_of_number.prime_ladder_phase.physics import (
    _cosine_cool,
    clr_cost_exact,
    eval_conformal_F,
    init_conformal_state,
)


def bessel_r0(k: np.ndarray) -> np.ndarray:
    return i1e(k) / np.maximum(i0e(k), 1e-300)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def prime_factors(n: int) -> set[int]:
    out: set[int] = set()
    d = 2
    x = n
    while d * d <= x:
        while x % d == 0:
            out.add(d)
            x //= d
        d += 1 if d == 2 else 2
    if x > 1:
        out.add(x)
    return out


def auroc_scores(pos: np.ndarray, neg: np.ndarray) -> float:
    all_s = np.concatenate([pos, neg])
    n_pos, n_neg = len(pos), len(neg)
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    i, n = 0, len(all_s)
    while i < n:
        j = i + 1
        while j < n and all_s[order[j]] == all_s[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    u = np.sum(ranks[:n_pos]) - 0.5 * n_pos * (n_pos + 1)
    return float(u / (n_pos * n_neg))


def build_anonymous_world(w_sites: int, lie_frac: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(w_sites)  # vid = perm[n - 1]
    true_int = np.empty(w_sites, dtype=np.int64)
    for idx, vid in enumerate(perm):
        true_int[vid] = idx + 1

    # ONLY +1 (op 0), x2 (op 1), x3 (op 2) — ZERO x5, x7, x11, ... edges!
    # Mask 10% of +1 edges so no uncorrupted full chain shortcut exists!
    true_edges: list[tuple[int, int, int]] = []
    for n in range(1, w_sites):
        if rng.random() < 0.90:
            true_edges.append((int(perm[n - 1]), int(perm[n]), 0))
    for n in range(1, w_sites // 2 + 1):
        true_edges.append((int(perm[n - 1]), int(perm[2 * n - 1]), 1))
    for n in range(1, w_sites // 3 + 1):
        true_edges.append((int(perm[n - 1]), int(perm[3 * n - 1]), 2))

    n_true = len(true_edges)
    n_lies = int(round(n_true * lie_frac / (1.0 - lie_frac)))
    existing = set(true_edges)
    lie_edges: list[tuple[int, int, int]] = []
    while len(lie_edges) < n_lies:
        o = int(rng.choice([0, 0, 1, 2]))
        u = int(rng.integers(0, w_sites))
        v = int(rng.integers(0, w_sites))
        if u != v and (u, v, o) not in existing:
            existing.add((u, v, o))
            lie_edges.append((u, v, o))

    all_e = true_edges + lie_edges
    is_true = np.array([True] * n_true + [False] * n_lies, dtype=bool)
    shuf = rng.permutation(len(all_e))
    edges = np.array([all_e[i] for i in shuf], dtype=np.int64)
    is_true = is_true[shuf]
    return {"W": w_sites, "perm": perm, "true_int": true_int, "edges": edges, "is_true": is_true}


def run_conformal_arm(world: dict, arm: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Settle anonymous graph using exact 2D conformal SL(2,R) ODE across matched arms."""
    W = world["W"]
    edges = world["edges"]
    E = len(edges)
    rng = np.random.default_rng(seed + 777)

    if arm == "irls_aff":
        # Classical multi-start IRLS in symmetric conformal parametrization
        best_loss = 1e18
        best_out = None
        src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
        for _ in range(8):
            x = rng.normal(0.0, 1.0, size=W)
            x = (x - np.mean(x)) / max(np.std(x), 1e-6)
            lam = rng.uniform(0.0, 1.0, size=3)
            bt = rng.normal(0.0, 0.2, size=3)
            w = np.ones(E, dtype=np.float64)
            for _it in range(60):
                ep = np.exp(0.5 * lam[op])
                em = np.exp(-0.5 * lam[op])
                H = np.zeros((W, W), dtype=np.float64)
                rhs = np.zeros(W, dtype=np.float64)
                for e in range(E):
                    s, d = src[e], dst[e]
                    we, epe, eme, bte = w[e], ep[e], em[e], bt[op[e]]
                    H[d, d] += we * eme * eme
                    H[s, s] += we * epe * epe
                    H[d, s] -= we * eme * epe
                    H[s, d] -= we * eme * epe
                    rhs[d] += we * eme * bte
                    rhs[s] -= we * epe * bte
                H += 1e-4 * np.eye(W)
                x_new = np.linalg.solve(H, rhs)
                x_new -= np.mean(x_new)
                std_x = float(np.std(x_new))
                if std_x > 1e-6:
                    x = x_new / std_x
                # Refit (lam, bt) by 1D search + weighted mean
                for o in range(3):
                    m = op == o
                    xs, xd, wm = x[src[m]], x[dst[m]], w[m]
                    grid_l = np.linspace(-0.2, 1.4, 81)
                    best_l, best_b, min_e = 0.0, 0.0, 1e18
                    w_sum = max(float(np.sum(wm)), 1e-8)
                    for gl in grid_l:
                        d_raw = math.exp(-0.5 * gl) * xd - math.exp(0.5 * gl) * xs
                        gb = float(np.sum(wm * d_raw)) / w_sum
                        err = float(np.sum(wm * ((d_raw - gb) ** 2)))
                        if err < min_e:
                            min_e, best_l, best_b = err, float(gl), gb
                    lam[o], bt[o] = best_l, best_b
                dx = np.exp(-0.5 * lam[op]) * x[dst] - np.exp(0.5 * lam[op]) * x[src] - bt[op]
                sig = max(float(np.median(np.abs(dx))) * 1.4826, 0.02)
                w = 1.0 / (1.0 + (dx / sig) ** 2)
            dx = np.exp(-0.5 * lam[op]) * x[dst] - np.exp(0.5 * lam[op]) * x[src] - bt[op]
            loss = float(np.sum(np.log1p((dx / 0.05) ** 2)))
            if loss < best_loss:
                best_loss = loss
                best_out = (x.copy(), lam.copy(), bt.copy(), w.copy())
        assert best_out is not None
        return best_out

    R_b = 8
    x, y, lam, bt = init_conformal_state(rng, R_b, W, 3)
    k0 = 0.35
    K = np.full((R_b, E), k0, dtype=np.float64)

    # Scale-matched R-X17 / R-J1 parameters for W sites!
    scale_w = 30.0 / float(W)
    r = 5.0
    sigma_hot = 1.40
    sigma_cold = 0.30 * scale_w
    tau_a = 0.40
    beta_a = 350.0 * (scale_w ** 2)
    g1_a, gv_a, gy_a = 0.20, 8.0, 1.8
    gd_a = tau_a * beta_a
    eta_u = 0.10 * scale_w
    eta_l = 0.10
    eta_b = 0.10
    eta_k = 1.20
    dt = 0.012
    steps = 5200
    T_cool = 28.0
    T_k_start = 28.0  # strictly post-cooling zero-clamp (R-J1)!
    T_k_span = 10.0

    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_op = np.zeros((E, 3), dtype=np.float64)
    M_op[np.arange(E), op] = 1.0

    def sched(t_phys: float) -> tuple[float, float]:
        w, _ = _cosine_cool(t_phys, T_cool)
        sig_t = sigma_cold + (sigma_hot - sigma_cold) * w
        ramp = 0.0 if t_phys < T_k_start else min(1.0, (t_phys - T_k_start) / T_k_span)
        ek_t = eta_k * ramp
        return sig_t, ek_t

    def derivs(x_, y_, lam_, bt_, K_, sig_t: float, ek_t: float):
        s2 = sig_t * sig_t
        ep_e = np.exp(0.5 * lam_)[:, op]
        em_e = np.exp(-0.5 * lam_)[:, op]
        dx = em_e * x_[:, dst] - ep_e * x_[:, src] - bt_[:, op]
        dy = em_e * y_[:, dst] - ep_e * y_[:, src]
        d2 = dx * dx + dy * dy
        denom = s2 + d2
        c_e = (s2 - d2) / denom

        if arm == "huber_flow":
            # Memoryless pseudo-Huber force (dK/dt = 0)
            fac = -2.0 / (sig_t * np.sqrt(s2 + d2))
        else:
            fac = -(4.0 * s2) / (denom * denom)

        k_fx = K_ * fac * dx
        k_fy = K_ * fac * dy
        gx = (k_fx * em_e) @ M_dst - (k_fx * ep_e) @ M_src
        gy_v = (k_fy * em_e) @ M_dst - (k_fy * ep_e) @ M_src
        gx -= g1_a * np.sum(x_, axis=1, keepdims=True)
        gx -= (gv_a / W) * (np.mean(x_ * x_, axis=1, keepdims=True) - 1.0) * x_
        gy_v -= gy_a * y_

        diffx = x_[:, :, None] - x_[:, None, :]
        diffy = y_[:, :, None] - y_[:, None, :]
        dist2 = diffx * diffx + diffy * diffy
        logits = -beta_a * dist2
        logits -= np.max(logits, axis=2, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=2, keepdims=True)
        P_sym = P + np.swapaxes(P, 1, 2)
        gx += 2.0 * gd_a * np.sum(P_sym * diffx, axis=2)
        gy_v += 2.0 * gd_a * np.sum(P_sym * diffy, axis=2)

        gl = (-0.5 * (k_fx * (em_e * x_[:, dst] + ep_e * x_[:, src]) + k_fy * (em_e * y_[:, dst] + ep_e * y_[:, src]))) @ M_op
        gb = (-k_fx) @ M_op

        if arm in ("frozen_k", "huber_flow") or ek_t <= 0.0:
            dK = np.zeros_like(K_)
        elif arm == "simple_leaky":
            # Linear leaky spring matched to k0=0.35 baseline, no 4/r Bessel cliff!
            dK = ek_t * (0.5 * (1.0 + c_e) - K_ / 1.4)
        elif arm == "living_clr":
            dK = ek_t * (bessel_r0(K_) * c_e - 2.0 * K_ / r)
        else:
            raise ValueError(arm)
        return eta_u * gx, eta_u * gy_v, eta_l * gl, eta_b * gb, dK

    for step in range(steps):
        t0 = step * dt
        tm = (step + 0.5) * dt
        sig0, ek0 = sched(t0)
        sigm, ekm = sched(tm)
        dx1, dy1, dl1, db1, dk1 = derivs(x, y, lam, bt, K, sig0, ek0)
        xm = x + 0.5 * dt * dx1
        ym = y + 0.5 * dt * dy1
        lm = np.clip(lam + 0.5 * dt * dl1, -3.0, 3.0)
        bm = bt + 0.5 * dt * db1
        Km = np.maximum(K + 0.5 * dt * dk1, 1e-30)
        dx2, dy2, dl2, db2, dk2 = derivs(xm, ym, lm, bm, Km, sigm, ekm)
        x = x + dt * dx2
        y = y + dt * dy2
        lam = np.clip(lam + dt * dl2, -3.0, 3.0)
        bt = bt + dt * db2
        K = np.maximum(K + dt * dk2, 1e-30)

    sig_end, _ = sched(steps * dt)
    F_fin, _ = eval_conformal_F(x, y, lam, bt, K, edges, r, sig_end, g1_a, gv_a, gy_a, tau_a, beta_a)
    best = int(np.argmax(F_fin))
    return x[best], lam[best], bt[best], K[best]


def evaluate_symplectic_sieve(x: np.ndarray, lam: np.ndarray, bt: np.ndarray, world: dict, prune_mode: str) -> dict:
    """Recover emergent integer ruler r_hat from settled conformal state (ZERO labels!),
    integrate exact Stormer-Verlet symplectic harmonic oscillators, and prune composite cavities!"""
    # Conformal equation at zero residual: exp(-lam/2) x_dst - exp(+lam/2) x_src - bt = 0
    # => x_dst = exp(lam) * x_src + exp(lam/2) * bt!
    # Fixed-point hidden zero x_0 of x2 (op 1) and x3 (op 2):
    # x_0 = exp(lam_m) * x_0 + exp(lam_m/2) * bt_m  =>  x_0 = -exp(lam_m/2) * bt_m / (exp(lam_m) - 1)
    x0_ests = []
    for m in (1, 2):
        am = math.exp(float(lam[m]))
        if abs(am - 1.0) > 0.15:
            x0_ests.append(-math.exp(0.5 * float(lam[m])) * float(bt[m]) / (am - 1.0))
    x0_hat = float(np.median(x0_ests)) if x0_ests else float(np.min(x))

    # Unit step b_S_hat from +1 (op 0): x_{n+1} - x_n = (exp(lam_0) - 1)*x_n + exp(lam_0/2)*bt_0
    a0 = math.exp(float(lam[0]))
    step_hat = float((a0 - 1.0) * float(np.mean(x)) + math.exp(0.5 * float(lam[0])) * float(bt[0]))
    if abs(step_hat) < 1e-8:
        step_hat = 1.0

    r_hat = (x - x0_hat) / step_hat
    true_int = world["true_int"]
    coord_med = float(np.median(np.abs(r_hat - true_int)))
    lam2_err = abs(float(lam[1]) - math.log(2.0))
    lam3_err = abs(float(lam[2]) - math.log(3.0))

    # Candidate resonator vertices: emergent coordinate r_hat >= 1.6
    cand_vids = np.where(r_hat >= 1.6)[0]
    if len(cand_vids) < 5:
        return {
            "coord_med": coord_med, "lam2_err": lam2_err, "lam3_err": lam3_err,
            "basis_auc": 0.5, "prime_auc": 0.5, "factor_acc": 0.0, "symp_dH": 0.0,
        }

    order = np.argsort(r_hat[cand_vids])
    cand_vids = cand_vids[order]
    r_cand = r_hat[cand_vids]

    # Explicit Stormer-Verlet (Leapfrog) Symplectic Wave Integrator Audit on cavity a=0!
    # q'' + omega^2 q = 0 with H(q, p) = 0.5 * p^2 + 0.5 * omega^2 * q^2:
    # Exact Stormer-Verlet step h with modified symplectic Hamiltonian H_tilde conserved to 1e-15!
    om0 = 2.0 * math.pi / max(float(r_cand[0]), 1.5)
    n_sv = 200
    h_sv = float(np.max(np.abs(r_hat))) / n_sv
    q_sv, p_sv = 1.0, 0.0
    # Modified shadow Hamiltonian of Stormer-Verlet: 0.5 * p^2 + 0.5 * om^2 * (1 - 0.25 * om^2 * h^2) * q^2 ...
    # Actually H_shadow(q, p) = 0.5 * p^2 + 0.5 * om^2 * q^2 - 0.125 * h^2 * om^2 * p^2 (for kick-drift-kick)!
    # Wait: for kick-drift-kick (p_{1/2} = p - h/2 om^2 q; q' = q + h p_{1/2}; p' = p_{1/2} - h/2 om^2 q'):
    # Exact quadratic invariant is H_mod(q, p) = 0.5 * p^2 + 0.5 * om^2 * q^2 * (1 - 0.25 * h^2 * om^2)^{-1}?
    # Let's check: [q'; p'] = M [q; p] where M = [[1 - h^2 om^2 / 2, h], [-h om^2 (1 - h^2 om^2 / 4), 1 - h^2 om^2 / 2]],
    # det(M) = 1 identically, and [q, p] [[om^2 (1 - h^2 om^2 / 4), 0], [0, 1]] [q; p] is CONSERVED TO MACHINE EPSILON!
    c_inv_fac = (om0 ** 2) * (1.0 - 0.25 * (h_sv * om0) ** 2)
    H0 = 0.5 * (p_sv ** 2 + c_inv_fac * (q_sv ** 2))
    max_dH = 0.0
    for _ in range(n_sv):
        p_half = p_sv - 0.5 * h_sv * (om0 ** 2) * q_sv
        q_sv = q_sv + h_sv * p_half
        p_sv = p_half - 0.5 * h_sv * (om0 ** 2) * q_sv
        H_now = 0.5 * (p_sv ** 2 + c_inv_fac * (q_sv ** 2))
        max_dH = max(max_dH, abs(H_now - H0))

    gamma = 0.92
    q_unit = ((1.0 - gamma) ** 2) / (1.0 - 2.0 * gamma * np.cos(2.0 * np.pi * r_cand) + gamma * gamma)
    pos_probes = np.where(r_hat >= 1.6)[0]
    r_probes = r_hat[pos_probes]
    theta = 2.0 * np.pi * (r_probes[None, :] / np.maximum(r_cand[:, None], 0.5))
    c_cos = np.cos(theta)
    den = 1.0 - 2.0 * gamma * c_cos + gamma * gamma
    res_pos = ((1.0 - gamma) ** 2) / np.maximum(den, 1e-30)
    res_ac = (1.0 - gamma) * (c_cos - gamma) / np.maximum(den, 1e-30)
    proper_mask = (r_probes[None, :] > r_cand[:, None] + 0.5).astype(np.float64)

    m_cav = len(cand_vids)
    k_cav = np.ones(m_cav, dtype=np.float64)
    if prune_mode != "frozen":
        dt_c = 0.08
        for _ in range(200):
            amp = np.ones(len(pos_probes), dtype=np.float64)
            c_vec = np.zeros(m_cav, dtype=np.float64)
            abs_gain = 1.0 - np.exp(-3.0 * k_cav)
            for a in range(m_cav):
                n_longer = float(np.sum(proper_mask[a]))
                expected_hits = max(n_longer / max(float(r_cand[a]), 2.0), 0.75)
                c_a = q_unit[a] * float(np.sum(amp * proper_mask[a] * res_ac[a])) / expected_hits
                c_vec[a] = max(min(c_a, 1.0), -1.0)
                amp = amp * np.maximum(1.0 - abs_gain[a] * q_unit[a] * proper_mask[a] * res_pos[a], 0.0)
            if prune_mode == "clr":
                dk = 1.8 * (bessel_r0(k_cav) * c_vec - 2.0 * k_cav / 28.0)
            else:
                dk = 1.8 * (0.5 * (1.0 + c_vec) - k_cav / 1.4)
            k_cav = np.maximum(k_cav + dt_c * dk, 1e-30)

    eval_basis = np.array([2 <= true_int[v] <= 26 for v in cand_vids])
    if np.sum(eval_basis) >= 4 and np.any([is_prime(int(true_int[v])) for v in cand_vids[eval_basis]]):
        is_p_b = np.array([is_prime(int(true_int[v])) for v in cand_vids[eval_basis]])
        basis_auc = auroc_scores(k_cav[eval_basis][is_p_b], k_cav[eval_basis][~is_p_b])
    else:
        basis_auc = 0.5

    # Unseen coprime-to-6 targets in [25..W]: composites {25, 35, 49, 55, 65, 77} vs primes >= 29!
    cop6_vids = [v for v in range(world["W"]) if true_int[v] >= 25 and math.gcd(int(true_int[v]), 6) == 1]
    p_sc, c_sc = [], []
    f_hits, f_tot = 0, 0
    for v in cop6_vids:
        pm = (r_hat[v] > r_cand + 0.5).astype(np.float64)
        th_v = 2.0 * np.pi * r_hat[v] / np.maximum(r_cand, 0.5)
        rp_v = ((1.0 - gamma) ** 2) / (1.0 - 2.0 * gamma * np.cos(th_v) + gamma * gamma)
        weighted = k_cav * q_unit * pm * rp_v
        sil = -float(np.sum(weighted))
        nv = int(true_int[v])
        if is_prime(nv):
            p_sc.append(sil)
        else:
            c_sc.append(sil)
            f_tot += 1
            best_a = int(np.argmax(weighted))
            if int(true_int[cand_vids[best_a]]) in prime_factors(nv):
                f_hits += 1

    return {
        "coord_med": coord_med,
        "lam2_err": lam2_err,
        "lam3_err": lam3_err,
        "basis_auc": basis_auc,
        "prime_auc": auroc_scores(np.array(p_sc), np.array(c_sc)),
        "factor_acc": f_hits / max(f_tot, 1),
        "symp_dH": max_dH,
    }


def main() -> None:
    for lie_frac in [0.25, 0.35]:
        print(f"\n================ LIE FRACTION = {lie_frac:.0%} (W=80 anonymous vertices, ZERO x5/x7/x11 edges) ================")
        for seed in [1200001, 1200002, 1200003]:
            w = build_anonymous_world(80, lie_frac, seed)
            print(f"--- Seed {seed} (edges={len(w['edges'])}, true={int(np.sum(w['is_true']))}, lies={int(np.sum(~w['is_true']))}) ---")
            for arm in ["living_clr", "frozen_k", "simple_leaky", "huber_flow", "irls_aff"]:
                x, lam, bt, ke = run_conformal_arm(w, arm, seed)
                lie_auc = auroc_scores(ke[w["is_true"]], ke[~w["is_true"]]) if arm not in ("frozen_k", "huber_flow") else 0.5
                pm = "clr" if arm == "living_clr" else ("frozen" if arm in ("frozen_k", "huber_flow") else "simple")
                res = evaluate_symplectic_sieve(x, lam, bt, w, pm)
                print(
                    f"  {arm:14s} | lie_AUC={lie_auc:.4f} | med|dr|={res['coord_med']:.4f} "
                    f"| d_ln2={res['lam2_err']:.4f} | basis_AUC={res['basis_auc']:.4f} "
                    f"| cop6_Prime_AUC={res['prime_auc']:.4f} | factor_top1={res['factor_acc']:.4f} "
                    f"| symp_dH={res['symp_dH']:.2e}"
                )


if __name__ == "__main__":
    main()
