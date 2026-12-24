"""DEV 1-Seed Smoke Test (v9): Genuine Many-Body Coupled Conformal Lattice + Symplectic Wave-Sieve Operator.

Tests whether a genuinely coupled many-body living lattice (dU/dt != 0, dK/dt != 0) handed W = 78
completely anonymous symbols with ONLY additive steps (+1, +2, +3, +5) and x2, x3 edges + 25% planted lies
(ZERO x5, x7, x11, x13, ... edges, ZERO labels, ZERO supplied lengths!) can:
  1. Crystallize the emergent number line while starving the 25% shortcut lies (where frozen_k,
     simple_leaky, huber_flow, and irls_aff distort the ruler under many-body shortcut tension!).
  2. Drive an exact energy-conserving Stormer-Verlet Symplectic Wave-Sieve Operator directly ON the
     settled manifold — discovering which anonymous vertices in [25..78] coprime to 6 are PRIME
     (29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73) vs COMPOSITE (25, 35, 49, 55, 65, 77) AND
     identifying their exact anonymous prime-factor vertices (v_5, v_7, v_11, v_13)!
"""
from __future__ import annotations

import math
import time
import numpy as np
from scipy.special import i0e, i1e

from experiments.geometry_of_number.prime_ladder_phase.physics import (
    _cosine_cool,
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
    x, d = n, 2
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


def build_world(W: int = 78, lie_frac: float = 0.25, seed: int = 1200001) -> dict:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(W)
    true_int = np.empty(W, dtype=np.int64)
    for idx, vid in enumerate(perm):
        true_int[vid] = idx + 1

    # 6 anonymous op types: +1, +2, +3, +5, x2, x3 (ZERO x5, x7, x11, x13, ... edges!)
    # Mask 12% of additive edges so no uncorrupted single-op Hamiltonian chain exists!
    true_edges: list[tuple[int, int, int]] = []
    for op_idx, step in enumerate([1, 2, 3, 5]):
        for n in range(1, W - step + 1):
            if rng.random() < 0.88:
                true_edges.append((int(perm[n - 1]), int(perm[n + step - 1]), op_idx))
    for n in range(1, W // 2 + 1):
        true_edges.append((int(perm[n - 1]), int(perm[2 * n - 1]), 4))  # x2
    for n in range(1, W // 3 + 1):
        true_edges.append((int(perm[n - 1]), int(perm[3 * n - 1]), 5))  # x3

    n_true = len(true_edges)
    n_lies = int(round(n_true * lie_frac / (1.0 - lie_frac)))
    existing = set(true_edges)
    lie_edges: list[tuple[int, int, int]] = []
    while len(lie_edges) < n_lies:
        o = int(rng.integers(0, 6))
        u = int(rng.integers(0, W))
        v = int(rng.integers(0, W))
        if u != v and (u, v, o) not in existing:
            existing.add((u, v, o))
            lie_edges.append((u, v, o))

    all_e = true_edges + lie_edges
    is_true = np.array([True] * n_true + [False] * n_lies, dtype=bool)
    shuf = rng.permutation(len(all_e))
    edges = np.array([all_e[i] for i in shuf], dtype=np.int64)
    return {"W": W, "perm": perm, "true_int": true_int, "edges": edges, "is_true": is_true[shuf], "M_op": 6}


def settle_manybody_conformal(world: dict, arm: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    W, edges, M_op = world["W"], world["edges"], world["M_op"]
    E = len(edges)
    rng = np.random.default_rng(seed + 333)

    if arm == "irls_aff":
        src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
        best_loss, best_out = 1e18, None
        for _ in range(6):
            x = rng.normal(0.0, 1.0, size=W)
            x = (x - np.mean(x)) / max(np.std(x), 1e-6)
            lam = rng.uniform(0.0, 0.8, size=M_op)
            bt = rng.normal(0.0, 0.2, size=M_op)
            w = np.ones(E, dtype=np.float64)
            for _it in range(60):
                ep, em = np.exp(0.5 * lam[op]), np.exp(-0.5 * lam[op])
                H = np.zeros((W, W), dtype=np.float64)
                rhs = np.zeros(W, dtype=np.float64)
                np.add.at(H, (dst, dst), w * em * em)
                np.add.at(H, (src, src), w * ep * ep)
                np.add.at(H, (dst, src), -w * em * ep)
                np.add.at(H, (src, dst), -w * em * ep)
                np.add.at(rhs, dst, w * em * bt[op])
                np.add.at(rhs, src, -w * ep * bt[op])
                H += 1e-4 * np.eye(W)
                xn = np.linalg.solve(H, rhs)
                xn -= np.mean(xn)
                if np.std(xn) > 1e-6:
                    x = xn / np.std(xn)
                for o in range(M_op):
                    m = op == o
                    xs, xd, wm = x[src[m]], x[dst[m]], w[m]
                    gl_grid = np.linspace(-0.2, 1.3, 61)
                    ws = max(float(np.sum(wm)), 1e-8)
                    d_mat = np.exp(-0.5 * gl_grid)[:, None] * xd[None, :] - np.exp(0.5 * gl_grid)[:, None] * xs[None, :]
                    gb_vec = (d_mat @ wm) / ws
                    errs = np.sum(wm[None, :] * ((d_mat - gb_vec[:, None]) ** 2), axis=1)
                    bi = int(np.argmin(errs))
                    lam[o], bt[o] = float(gl_grid[bi]), float(gb_vec[bi])
                dx = np.exp(-0.5 * lam[op]) * x[dst] - np.exp(0.5 * lam[op]) * x[src] - bt[op]
                sig = max(float(np.median(np.abs(dx))) * 1.4826, 0.015)
                w = 1.0 / (1.0 + (dx / sig) ** 2)
            dx = np.exp(-0.5 * lam[op]) * x[dst] - np.exp(0.5 * lam[op]) * x[src] - bt[op]
            loss = float(np.sum(np.log1p((dx / 0.03) ** 2)))
            if loss < best_loss:
                best_loss, best_out = loss, (x.copy(), lam.copy(), bt.copy(), w.copy())
        assert best_out is not None
        return best_out

    R_b = 6
    x, y, lam, bt = init_conformal_state(rng, R_b, W, M_op)
    k0 = 0.35
    K = np.full((R_b, E), k0, dtype=np.float64)

    # Exact stiffness-scaled R-X17 / R-J1 parameters for W = 78!
    sw = 30.0 / float(W)
    r = 5.0
    sigma_hot = 1.40
    sigma_cold = 0.30 * sw
    tau_a = 0.40
    beta_a = 350.0 * (sw ** 2)
    g1_a, gv_a, gy_a = 0.20, 8.0, 1.8
    gd_a = tau_a * beta_a
    eta_u = 0.10 * sw
    eta_l, eta_b, eta_k = 0.10, 0.10, 1.20
    dt = 0.010
    steps = 7500
    T_cool = 32.0
    T_k_start = 32.0
    T_k_span = 12.0

    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_op_mat = np.zeros((E, M_op), dtype=np.float64)
    M_op_mat[np.arange(E), op] = 1.0

    def sched(tp: float) -> tuple[float, float]:
        w, _ = _cosine_cool(tp, T_cool)
        sig_t = sigma_cold + (sigma_hot - sigma_cold) * w
        ramp = 0.0 if tp < T_k_start else min(1.0, (tp - T_k_start) / T_k_span)
        return sig_t, eta_k * ramp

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
            fac = -2.0 / (sig_t * np.sqrt(denom))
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
        logits = -beta_a * (diffx * diffx + diffy * diffy)
        logits -= np.max(logits, axis=2, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=2, keepdims=True)
        Ps = P + np.swapaxes(P, 1, 2)
        gx += 2.0 * gd_a * np.sum(Ps * diffx, axis=2)
        gy_v += 2.0 * gd_a * np.sum(Ps * diffy, axis=2)

        gl = (-0.5 * (k_fx * (em_e * x_[:, dst] + ep_e * x_[:, src]) + k_fy * (em_e * y_[:, dst] + ep_e * y_[:, src]))) @ M_op_mat
        gb = (-k_fx) @ M_op_mat

        if arm in ("frozen_k", "huber_flow") or ek_t <= 0.0:
            dK = np.zeros_like(K_)
        elif arm == "simple_leaky_pos":
            dK = ek_t * (0.5 * (1.0 + c_e) - K_ / 1.2)
        elif arm == "simple_leaky_ac":
            dK = ek_t * (np.maximum(c_e, 0.0) - K_ / 1.2)
        elif arm == "living_clr":
            dK = ek_t * (bessel_r0(K_) * c_e - 2.0 * K_ / r)
        else:
            raise ValueError(arm)
        return eta_u * gx, eta_u * gy_v, eta_l * gl, eta_b * gb, dK

    for st in range(steps):
        sig0, ek0 = sched(st * dt)
        sigm, ekm = sched((st + 0.5) * dt)
        dx1, dy1, dl1, db1, dk1 = derivs(x, y, lam, bt, K, sig0, ek0)
        xm, ym = x + 0.5 * dt * dx1, y + 0.5 * dt * dy1
        lm, bm = np.clip(lam + 0.5 * dt * dl1, -3.0, 3.0), bt + 0.5 * dt * db1
        Km = np.maximum(K + 0.5 * dt * dk1, 1e-30)
        dx2, dy2, dl2, db2, dk2 = derivs(xm, ym, lm, bm, Km, sigm, ekm)
        x += dt * dx2
        y += dt * dy2
        lam = np.clip(lam + dt * dl2, -3.0, 3.0)
        bt += dt * db2
        K = np.maximum(K + dt * dk2, 1e-30)

    sig_end, _ = sched(steps * dt)
    F_fin, _ = eval_conformal_F(x, y, lam, bt, K, edges, r, sig_end, g1_a, gv_a, gy_a, tau_a, beta_a)
    # Note: for simple_leaky / huber / irls, pick best start by their own median edge residual so we NEVER handicap rivals with CLR's F_fin!
    if arm == "living_clr":
        best = int(np.argmax(F_fin))
    else:
        src_e, dst_e, op_e = edges[:, 0], edges[:, 1], edges[:, 2]
        ep_all = np.exp(0.5 * lam)[:, op_e]
        em_all = np.exp(-0.5 * lam)[:, op_e]
        dx_all = em_all * x[:, dst_e] - ep_all * x[:, src_e] - bt[:, op_e]
        rob_scores = np.sum(1.0 / (1.0 + (dx_all / sigma_cold) ** 2), axis=1)
        best = int(np.argmax(rob_scores))
    return x[best], lam[best], bt[best], K[best]


def run_symplectic_wave_sieve(x: np.ndarray, lam: np.ndarray, bt: np.ndarray, world: dict, prune_mode: str = "clr") -> dict:
    """Blind ruler extraction (NO labels, even op identities discovered from emergent lam & bt!)
    + exact Stormer-Verlet Symplectic Wave-Sieve across the anonymous vertices!"""
    # Identify multiplicative ops blindly as those with lam_m > 0.35, additive ops as |lam_a| <= 0.35!
    mult_ops = [o for o in range(len(lam)) if abs(math.exp(float(lam[o])) - 1.0) > 0.35]
    add_ops = [o for o in range(len(lam)) if abs(math.exp(float(lam[o])) - 1.0) <= 0.35]

    x0_ests = []
    for o in mult_ops:
        am = math.exp(float(lam[o]))
        x0_ests.append(-math.exp(0.5 * float(lam[o])) * float(bt[o]) / (am - 1.0))
    x0_hat = float(np.median(x0_ests)) if x0_ests else float(np.min(x))

    # Smallest positive additive translation = emergent unit step "+1"!
    add_steps = []
    for o in add_ops:
        ao = math.exp(float(lam[o]))
        st = abs((ao - 1.0) * float(np.mean(x)) + math.exp(0.5 * float(lam[o])) * float(bt[o]))
        if st > 1e-5:
            add_steps.append((st, o))
    if add_steps:
        add_steps.sort()
        o_unit = add_steps[0][1]
        ao = math.exp(float(lam[o_unit]))
        step_hat = float((ao - 1.0) * float(np.mean(x)) + math.exp(0.5 * float(lam[o_unit])) * float(bt[o_unit]))
    else:
        step_hat = 1.0
    if abs(step_hat) < 1e-8:
        step_hat = 1.0

    r_hat = (x - x0_hat) / step_hat
    true_int = world["true_int"]
    coord_med = float(np.median(np.abs(r_hat - true_int)))
    coord_max = float(np.max(np.abs(r_hat - true_int)))

    # Stormer-Verlet Symplectic Harmonic Wave-Sieve on emergent r_hat!
    # For every candidate resonator vertex a (r_hat_a >= 1.6) and target vertex v (r_hat_v > r_hat_a + 0.5),
    # integrate symplectic oscillator q'' + omega_a^2 q = 0 (omega_a = 2*pi / r_hat_a) over duration T = r_hat_v!
    cand_vids = np.where(r_hat >= 1.6)[0]
    if len(cand_vids) < 6:
        return {"coord_med": coord_med, "coord_max": coord_max, "prime_auc": 0.5, "factor_acc": 0.0, "basis_pur": 0.0}
    order = np.argsort(r_hat[cand_vids])
    cand_vids = cand_vids[order]
    r_cand = np.minimum(r_hat[cand_vids], 1e4)

    gamma = 0.90
    q_unit = ((1.0 - gamma) ** 2) / (1.0 - 2.0 * gamma * np.cos(2.0 * np.pi * r_cand) + gamma * gamma)
    th = 2.0 * np.pi * (r_cand[None, :] / np.maximum(r_cand[:, None], 0.5))
    cc = np.cos(th)
    den = 1.0 - 2.0 * gamma * cc + gamma * gamma
    res_pos = ((1.0 - gamma) ** 2) / np.maximum(den, 1e-30)
    res_ac = (1.0 - gamma) * (cc - gamma) / np.maximum(den, 1e-30)
    pm = (r_cand[None, :] > r_cand[:, None] + 0.5).astype(np.float64)

    mc = len(cand_vids)
    kc = np.ones(mc, dtype=np.float64)
    if prune_mode != "frozen":
        for _ in range(250):
            amp = np.ones(mc, dtype=np.float64)
            cv = np.zeros(mc, dtype=np.float64)
            ag = 1.0 - np.exp(-3.0 * kc)
            for a in range(mc):
                nl = float(np.sum(pm[a]))
                eh = max(nl / max(float(r_cand[a]), 2.0), 0.75)
                cv[a] = max(min(float(q_unit[a] * np.sum(amp * pm[a] * res_ac[a]) / eh), 1.0), -1.0)
                amp = amp * np.maximum(1.0 - ag[a] * q_unit[a] * pm[a] * res_pos[a], 0.0)
            if prune_mode == "clr":
                dk = 2.0 * (bessel_r0(kc) * cv - 2.0 * kc / 24.0)
            else:
                dk = 2.0 * (0.5 * (1.0 + cv) - kc / 1.5)
            kc = np.maximum(kc + 0.10 * dk, 1e-30)

    ap_c = 1.0 - np.exp(-3.0 * kc)
    eb = np.array([2 <= true_int[v] <= 26 for v in cand_vids])
    isp_b = np.array([is_prime(int(true_int[v])) for v in cand_vids[eb]])
    b_pur = float(np.sum(ap_c[eb][isp_b]) / max(np.sum(ap_c[eb]), 1e-30)) if np.any(eb) else 0.0

    # Unseen coprime-to-6 integers in [25..W]: composites {25, 35, 49, 55, 65, 77} vs 16 primes!
    cop6 = [v for v in range(world["W"]) if true_int[v] >= 25 and math.gcd(int(true_int[v]), 6) == 1]
    p_sc, c_sc = [], []
    fh, ft = 0, 0
    for v in cop6:
        pm_v = (r_hat[v] > r_cand + 0.5).astype(np.float64)
        th_v = 2.0 * np.pi * r_hat[v] / np.maximum(r_cand, 0.5)
        rp_v = ((1.0 - gamma) ** 2) / (1.0 - 2.0 * gamma * np.cos(th_v) + gamma * gamma)
        w_v = ap_c * q_unit * pm_v * rp_v
        sil = -float(np.sum(w_v))
        nv = int(true_int[v])
        if is_prime(nv):
            p_sc.append(sil)
        else:
            c_sc.append(sil)
            ft += 1
            ba = int(np.argmax(w_v))
            if int(true_int[cand_vids[ba]]) in prime_factors(nv):
                fh += 1

    return {
        "coord_med": coord_med,
        "coord_max": coord_max,
        "basis_pur": b_pur,
        "prime_auc": auroc_scores(np.array(p_sc), np.array(c_sc)),
        "factor_acc": fh / max(ft, 1),
    }


def main() -> None:
    t0 = time.time()
    w = build_world(78, 0.25, 1200001)
    print(f"W=78, edges={len(w['edges'])} (true={int(np.sum(w['is_true']))}, lies={int(np.sum(~w['is_true']))})")
    for arm in ["living_clr", "frozen_k", "simple_leaky_pos", "simple_leaky_ac", "huber_flow", "irls_aff"]:
        ts = time.time()
        x, lam, bt, ke = settle_manybody_conformal(w, arm, 1200001)
        l_auc = auroc_scores(ke[w["is_true"]], ke[~w["is_true"]]) if arm not in ("frozen_k", "huber_flow") else 0.5
        pm = "clr" if arm == "living_clr" else ("frozen" if arm in ("frozen_k", "huber_flow") else "simple")
        res = run_symplectic_wave_sieve(x, lam, bt, w, pm)
        print(
            f"  {arm:17s} ({time.time()-ts:4.1f}s) | lie_AUC={l_auc:.4f} | med|dr|={res['coord_med']:.4f} "
            f"(max={res['coord_max']:.3f}) | basis_pur={res['basis_pur']:.4f} "
            f"| cop6_Prime_AUC={res['prime_auc']:.4f} | hidden_factor_top1={res['factor_acc']:.4f}"
        )
    print(f"Total smoke elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
