"""
zero_nn.gauge_coherence_capital — Unified Space ⊕ Gauge Coherence Capital,
Zero-Backprop Filler-vs-Operator Discovery, and Algebraic Equivariance Precision
================================================================================
Pure NumPy/SciPy implementation (ZERO neural networks, ZERO backprop, ZERO SGD)
operationalizing Lean 4 Modules 25 & 26 (`project-89/Foundation`):
  - `GaugeCoherenceCapitalAndMetriplecticDynamics.lean` (Module 25, `Foundation/main @ ba83b3b50`)
  - `UnifiedGaugeMetriplecticAscent.lean` (Module 26, `exp/lean-m26-unified-ascent`)
  - `HeteroscedasticFisherAndUnsupervisedFiber.lean` (Wave 17-B, `Foundation/main @ 76a373139`)

Core Primitives:
  1. Exact Module 25/26 Gauge & Unified Space ⊕ Gauge observables (`gauge_gram`,
     `gauge_curvature`, `normalized_gauge_capital`, `direct_sum_density`,
     `unified_space_gauge_observables`), analytical spherical gradients
     (`gauge_spherical_grad`, `unified_spherical_grads`), and single-equation
     coupled metriplectic ascent (`solve_unified_metriplectic_ascent`) obeying
     Jacobi-Noether conservation under shared skew transport `A ∈ so(D)`.
  2. Exact 4D Platonic Chiral Gauge Crystal utilities (`self_dual_su2_4`,
     `anti_self_dual_su2_4`, `hodge_dual_so4`, `chirality_index_so4`,
     `riemannian_hessian_su2_crystal`).
  3. Zero-backprop unsupervised filler (`R = I`, Module 25 Thm 4a) vs. curved
     non-Abelian generator (`C_p^gauge > 0`, Module 25 Thm 3) discovery on raw
     interleaved token streams (`discover_gauge_operators_from_stream`) and
     exact subspace-factored `I_base ⊕ Q_fiber` folding (`apply_subspace_factored_gauge_fold`,
     Module 25 Thm 4b).
  4. Zero-extra-draw cross-prompt algebraic equivariance & orthogonal bijectivity
     precision estimation (`estimate_algebraic_equivariance_precision`) and
     transition consistency partitioning (`filter_transitions_by_equivariance`),
     catching confident state-dependent teacher misconceptions with zero extra
     LLM calls and zero ground-truth verifiers.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from .nematic_lohe import row_l2_normalize
from .trace_manifold_transfer import _polar_orth_canonical
from .unsupervised_fiber_transfer import discover_unsupervised_transition_fiber


# ---------------------------------------------------------------------------
# 1. Exact Module 25 & Module 26 Space ⊕ Gauge Observables & Gradients
# ---------------------------------------------------------------------------
def _frob_inner(X: np.ndarray, Y: np.ndarray) -> float:
    return float(np.sum(X * Y))


def _frob_sq(X: np.ndarray) -> float:
    return float(np.sum(X * X))


def _mat_comm(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return X @ Y - Y @ X


def gauge_gram(Om: np.ndarray) -> np.ndarray:
    """Gauge Gram matrix G^gauge_{ab} = (1/2) <Om_a, Om_b>_F on so(D)^M (Module 25 Thm 3)."""
    Om64 = np.asarray(Om, dtype=np.float64)
    M = Om64.shape[0]
    flat = Om64.reshape(M, -1)
    return 0.5 * (flat @ flat.T)


def gauge_curvature(Om: np.ndarray) -> float:
    """Yang-Mills commutator curvature F = (1/2) sum_{a,b} ||[Om_a, Om_b]||_F^2 (Module 25 Thm 3)."""
    Om64 = np.asarray(Om, dtype=np.float64)
    M = Om64.shape[0]
    total = 0.0
    for a in range(M):
        for b in range(a + 1, M):
            C = _mat_comm(Om64[a], Om64[b])
            total += 2.0 * _frob_sq(C)
    return 0.5 * total


def participation_ratio_gram(G: np.ndarray) -> float:
    """Participation ratio PR(G) = (tr G)^2 / ||G||_F^2."""
    G64 = np.asarray(G, dtype=np.float64)
    tr = float(np.trace(G64))
    fsq = _frob_sq(G64)
    if fsq <= 1e-30:
        return 0.0
    return (tr * tr) / fsq


def direct_sum_density(lam: float, G_S: np.ndarray, G_G: np.ndarray) -> np.ndarray:
    """Unified Space ⊕ Gauge density matrix rho_total(lam) = (1-lam) rho_S ⊕ lam rho_G (Module 25 Thm 6)."""
    G_S64 = np.asarray(G_S, dtype=np.float64)
    G_G64 = np.asarray(G_G, dtype=np.float64)
    N = G_S64.shape[0]
    M = G_G64.shape[0]
    rho = np.zeros((N + M, N + M), dtype=np.float64)
    trS = max(float(np.trace(G_S64)), 1e-30)
    trG = max(float(np.trace(G_G64)), 1e-30)
    rho[:N, :N] = (1.0 - float(lam)) * (G_S64 / trS)
    rho[N:, N:] = float(lam) * (G_G64 / trG)
    return rho


def normalized_gauge_capital(Om: np.ndarray, p: float = 1.0) -> Dict[str, float]:
    """Scale-invariant Gauge Coherence Capital C_hat_p^gauge = F_hat * PR(G^gauge)^p (Module 25 Thm 3)."""
    Om64 = np.asarray(Om, dtype=np.float64)
    G_G = gauge_gram(Om64)
    trG = float(np.trace(G_G))
    F = gauge_curvature(Om64)
    if trG <= 1e-30:
        return {"C_G": 0.0, "F": 0.0, "F_hat": 0.0, "PR_G": 0.0, "trG": 0.0}
    F_hat = F / (trG * trG)
    PR_G = participation_ratio_gram(G_G)
    C_G = F_hat * (PR_G ** float(p)) if PR_G > 0.0 else 0.0
    return {"C_G": float(C_G), "F": float(F), "F_hat": float(F_hat), "PR_G": float(PR_G), "trG": float(trG)}


def unified_space_gauge_observables(
    K: np.ndarray,
    z: np.ndarray,
    Om: np.ndarray,
    lam: float = 0.5,
    p: float = 1.0,
) -> Dict[str, float]:
    """Exact Module 25/26 Unified Space ⊕ Gauge observables for (z, Om)."""
    K64 = np.asarray(K, dtype=np.float64)
    K64 = 0.5 * (K64 + K64.T)
    z64 = np.asarray(z, dtype=np.float64)
    Om64 = np.asarray(Om, dtype=np.float64)
    G_S = z64 @ z64.T
    G_G = gauge_gram(Om64)
    trS = max(float(np.trace(G_S)), 1e-30)
    trG = max(float(np.trace(G_G)), 1e-30)
    I_phi = float(np.sum(K64 * G_S))
    I_hat = I_phi / trS
    F = gauge_curvature(Om64)
    F_hat = F / (trG * trG)
    I_uni = (1.0 - float(lam)) * I_hat + float(lam) * F_hat
    rho = direct_sum_density(lam, G_S, G_G)
    P_S = participation_ratio_gram(G_S)
    P_G = participation_ratio_gram(G_G)
    PR_tot = participation_ratio_gram(rho)
    C_uni = I_uni * (PR_tot ** float(p)) if PR_tot > 0.0 else 0.0
    return {
        "I_phi": float(I_phi),
        "I_hat": float(I_hat),
        "F": float(F),
        "F_hat": float(F_hat),
        "I_uni": float(I_uni),
        "P_S": float(P_S),
        "P_G": float(P_G),
        "PR_tot": float(PR_tot),
        "C_uni": float(C_uni),
        "C_S": float(I_hat * (P_S ** float(p))) if P_S > 0.0 else 0.0,
        "C_G": float(F_hat * (P_G ** float(p))) if P_G > 0.0 else 0.0,
        "trS": float(trS),
        "trG": float(trG),
        "frobSq_rho": float(_frob_sq(rho)),
    }


def _vec_tang_proj(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    uu = max(float(np.dot(u, u)), 1e-30)
    return v - (float(np.dot(v, u)) / uu) * u


def _mat_tang_proj(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    xx = max(_frob_sq(X), 1e-30)
    return V - (_frob_inner(V, X) / xx) * X


def gauge_curv_grad(Om: np.ndarray) -> np.ndarray:
    """Analytical Yang-Mills gradient grad_{Om_a} F = 2 sum_b [Om_b, [Om_a, Om_b]] (Module 26 Thm 1)."""
    Om64 = np.asarray(Om, dtype=np.float64)
    M = Om64.shape[0]
    grad = np.zeros_like(Om64)
    for a in range(M):
        acc = np.zeros_like(Om64[a])
        for b in range(M):
            acc += _mat_comm(Om64[b], _mat_comm(Om64[a], Om64[b]))
        grad[a] = 2.0 * acc
    return grad


def gauge_frobsq_grad(Om: np.ndarray) -> np.ndarray:
    """Analytical Frobenius-Gram gradient grad_{Om_a} (||G^gauge||_F^2) = 2 sum_b G_{ab} Om_b."""
    Om64 = np.asarray(Om, dtype=np.float64)
    G_G = gauge_gram(Om64)
    M = Om64.shape[0]
    grad = np.zeros_like(Om64)
    for a in range(M):
        acc = np.zeros_like(Om64[a])
        for b in range(M):
            acc += G_G[a, b] * Om64[b]
        grad[a] = 2.0 * acc
    return grad


def gauge_spherical_grad(Om: np.ndarray, p: float = 1.0) -> np.ndarray:
    """Riemannian sphere gradient of log C_hat_p^gauge on product Frobenius spheres (Module 26 Thm 1)."""
    Om64 = np.asarray(Om, dtype=np.float64)
    F = max(gauge_curvature(Om64), 1e-30)
    G_G = gauge_gram(Om64)
    fG = max(_frob_sq(G_G), 1e-30)
    cg = gauge_curv_grad(Om64)
    fg = gauge_frobsq_grad(Om64)
    out = np.zeros_like(Om64)
    for a in range(Om64.shape[0]):
        raw = (1.0 / F) * cg[a] - (float(p) / fG) * fg[a]
        out[a] = _mat_tang_proj(Om64[a], raw)
    return out


def unified_spherical_grads(
    K: np.ndarray,
    z: np.ndarray,
    Om: np.ndarray,
    lam: float = 0.5,
    p: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Module 26 Thm 2b analytical spherical gradients (unifiedSpaceGrad, unifiedGaugeGrad)."""
    K64 = np.asarray(K, dtype=np.float64)
    K64 = 0.5 * (K64 + K64.T)
    z64 = np.asarray(z, dtype=np.float64)
    Om64 = np.asarray(Om, dtype=np.float64)
    G_S = z64 @ z64.T
    G_G = gauge_gram(Om64)
    trS = max(float(np.trace(G_S)), 1e-30)
    trG = max(float(np.trace(G_G)), 1e-30)
    I_phi = float(np.sum(K64 * G_S))
    F = gauge_curvature(Om64)
    I_uni = max((1.0 - float(lam)) * (I_phi / trS) + float(lam) * (F / (trG * trG)), 1e-30)
    rho = direct_sum_density(lam, G_S, G_G)
    f_rho = max(_frob_sq(rho), 1e-30)

    Kz = K64 @ z64
    Gz = G_S @ z64
    c_S_align = (2.0 * (1.0 - float(lam))) / (trS * I_uni)
    c_S_pr = (4.0 * float(p) * ((1.0 - float(lam)) ** 2)) / ((trS ** 2) * f_rho)
    g_S = np.zeros_like(z64)
    for i in range(z64.shape[0]):
        raw = c_S_align * Kz[i] - c_S_pr * Gz[i]
        g_S[i] = _vec_tang_proj(z64[i], raw)

    cg = gauge_curv_grad(Om64)
    fg = gauge_frobsq_grad(Om64)
    c_G_curv = float(lam) / ((trG ** 2) * I_uni)
    c_G_pr = (float(p) * (float(lam) ** 2)) / ((trG ** 2) * f_rho)
    g_G = np.zeros_like(Om64)
    for a in range(Om64.shape[0]):
        raw = c_G_curv * cg[a] - c_G_pr * fg[a]
        g_G[a] = _mat_tang_proj(Om64[a], raw)

    return g_S, g_G


def _retract_space_gauge(
    z: np.ndarray,
    Om: np.ndarray,
    z_radii: np.ndarray,
    om_radii: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    z_out = z.copy()
    for i in range(z_out.shape[0]):
        nrm = float(np.linalg.norm(z_out[i]))
        if nrm > 1e-30:
            z_out[i] *= z_radii[i] / nrm
    Om_out = Om.copy()
    for a in range(Om_out.shape[0]):
        skew = 0.5 * (Om_out[a] - Om_out[a].T)
        nrm = math.sqrt(max(_frob_sq(skew), 1e-30))
        Om_out[a] = skew * (om_radii[a] / nrm)
    return z_out, Om_out


def solve_unified_metriplectic_ascent(
    K: np.ndarray,
    z_init: np.ndarray,
    Om_init: np.ndarray,
    lam: float = 0.5,
    p: float = 1.0,
    eta: float = 1.0,
    A_transport: Optional[np.ndarray] = None,
    dt: float = 0.05,
    n_steps: int = 120,
) -> Dict[str, Any]:
    """
    Integrate the Module 26 Thm 2b single coupled Space ⊕ Gauge metriplectic ODE via RK4
    with exact sphere & skew-symmetry retraction:
      z_dot_i   = eta * g_S_i + A z_i
      Om_dot_a  = eta * g_G_a + [A, Om_a]
    """
    K64 = 0.5 * (np.asarray(K, dtype=np.float64) + np.asarray(K, dtype=np.float64).T)
    z = np.asarray(z_init, dtype=np.float64).copy()
    Om = np.asarray(Om_init, dtype=np.float64).copy()
    D = z.shape[1]
    A = np.zeros((D, D), dtype=np.float64) if A_transport is None else 0.5 * (
        np.asarray(A_transport, dtype=np.float64) - np.asarray(A_transport, dtype=np.float64).T
    )
    z_radii = np.array([max(float(np.linalg.norm(z[i])), 1e-12) for i in range(z.shape[0])], dtype=np.float64)
    om_radii = np.array([math.sqrt(max(_frob_sq(0.5 * (Om[a] - Om[a].T)), 1e-12)) for a in range(Om.shape[0])], dtype=np.float64)
    z, Om = _retract_space_gauge(z, Om, z_radii, om_radii)

    def _rhs(zc: np.ndarray, Omc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if abs(float(eta)) > 0.0:
            gS, gG = unified_spherical_grads(K64, zc, Omc, lam=lam, p=p)
        else:
            gS, gG = np.zeros_like(zc), np.zeros_like(Omc)
        dz = float(eta) * gS + (zc @ A.T)
        dOm = float(eta) * gG + np.stack([_mat_comm(A, Omc[a]) for a in range(Omc.shape[0])], axis=0)
        return dz, dOm

    obs0 = unified_space_gauge_observables(K64, z, Om, lam=lam, p=p)
    c_hist = [obs0["C_uni"]]
    min_delta_c = float("inf")
    for _ in range(int(n_steps)):
        dz1, dO1 = _rhs(z, Om)
        dz2, dO2 = _rhs(z + 0.5 * dt * dz1, Om + 0.5 * dt * dO1)
        dz3, dO3 = _rhs(z + 0.5 * dt * dz2, Om + 0.5 * dt * dO2)
        dz4, dO4 = _rhs(z + dt * dz3, Om + dt * dO3)
        z_next = z + (dt / 6.0) * (dz1 + 2.0 * dz2 + 2.0 * dz3 + dz4)
        Om_next = Om + (dt / 6.0) * (dO1 + 2.0 * dO2 + 2.0 * dO3 + dO4)
        z, Om = _retract_space_gauge(z_next, Om_next, z_radii, om_radii)
        ob = unified_space_gauge_observables(K64, z, Om, lam=lam, p=p)
        min_delta_c = min(min_delta_c, ob["C_uni"] - c_hist[-1])
        c_hist.append(ob["C_uni"])

    obs_f = unified_space_gauge_observables(K64, z, Om, lam=lam, p=p)
    gS_f, gG_f = unified_spherical_grads(K64, z, Om, lam=lam, p=p)
    flux_f = float(eta) * obs_f["C_uni"] * (float(np.sum(gS_f * gS_f)) + float(np.sum(gG_f * gG_f)))
    return {
        "z_final": z,
        "Om_final": Om,
        "obs_init": obs0,
        "obs_final": obs_f,
        "C_uni_history": c_hist,
        "min_delta_C_uni": float(min_delta_c),
        "monotone_legal": bool(min_delta_c >= -1e-9),
        "final_intelligence_flux": float(flux_f),
        "final_grad_norm": float(math.sqrt(float(np.sum(gS_f * gS_f)) + float(np.sum(gG_f * gG_f)))),
    }


# ---------------------------------------------------------------------------
# 2. 4D Platonic Chiral Gauge Crystal (su(2)_L / su(2)_R ⊂ so(4)^3)
# ---------------------------------------------------------------------------
def self_dual_su2_4() -> np.ndarray:
    """Exact integer left-handed self-dual su(2)_L ⊂ so(4)^3 crystal (Module 26 Thm 1)."""
    S1 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=np.float64)
    S2 = np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]], dtype=np.float64)
    S3 = np.array([[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.float64)
    return np.stack([S1, S2, S3], axis=0)


def anti_self_dual_su2_4() -> np.ndarray:
    """Exact integer right-handed anti-self-dual su(2)_R ⊂ so(4)^3 crystal (*S = -S)."""
    R1 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], dtype=np.float64)
    R2 = np.array([[0, 0, -1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
    R3 = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, 0]], dtype=np.float64)
    return np.stack([R1, R2, R3], axis=0)


def hodge_dual_so4(X: np.ndarray) -> np.ndarray:
    """Hodge dual *X on so(4): (*X)_{01}=X_{23}, (*X)_{02}=-X_{13}, (*X)_{03}=X_{12}."""
    X64 = np.asarray(X, dtype=np.float64)
    Y = np.zeros((4, 4), dtype=np.float64)
    Y[0, 1], Y[1, 0] = X64[2, 3], -X64[2, 3]
    Y[0, 2], Y[2, 0] = -X64[1, 3], X64[1, 3]
    Y[0, 3], Y[3, 0] = X64[1, 2], -X64[1, 2]
    Y[2, 3], Y[3, 2] = X64[0, 1], -X64[0, 1]
    Y[1, 3], Y[3, 1] = -X64[0, 2], X64[0, 2]
    Y[1, 2], Y[2, 1] = X64[0, 3], -X64[0, 3]
    return Y


def chirality_index_so4(Om: np.ndarray) -> float:
    """Chiral order parameter chi ∈ [-1, +1] (+1 pure su(2)_L, -1 pure su(2)_R, 0 achiral)."""
    Om64 = np.asarray(Om, dtype=np.float64)
    num = sum(_frob_inner(Om64[a], hodge_dual_so4(Om64[a])) for a in range(Om64.shape[0]))
    den = max(sum(_frob_sq(Om64[a]) for a in range(Om64.shape[0])), 1e-30)
    return float(num / den)


def riemannian_hessian_su2_crystal(p: float = 1.0, eps: float = 1e-5) -> Dict[str, Any]:
    """
    Compute the exact 15x15 tangential Riemannian Hessian of log C_hat_p^gauge on
    (S^5_{r=2})^3 at self_dual_su2_4 via central finite differences of gauge_spherical_grad.
    """
    S = self_dual_su2_4()
    basis_so4: List[np.ndarray] = []
    for i in range(4):
        for j in range(i + 1, 4):
            B = np.zeros((4, 4), dtype=np.float64)
            B[i, j], B[j, i] = 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)
            basis_so4.append(B)

    # Orthonormal 5D tangent basis at each S[a] (total 15D tangent space)
    tang_basis: List[Tuple[int, np.ndarray]] = []
    for a in range(3):
        vecs = []
        for B in basis_so4:
            v = _mat_tang_proj(S[a], B)
            for q in vecs:
                v = v - _frob_inner(v, q) * q
            nrm = math.sqrt(max(_frob_sq(v), 0.0))
            if nrm > 1e-8:
                vecs.append(v / nrm)
        assert len(vecs) == 5
        for q in vecs:
            tang_basis.append((a, q))

    H = np.zeros((15, 15), dtype=np.float64)
    for col, (a_c, E_c) in enumerate(tang_basis):
        Om_p = S.copy()
        Om_p[a_c] = (S[a_c] + eps * E_c) * (2.0 / math.sqrt(_frob_sq(S[a_c] + eps * E_c)))
        Om_m = S.copy()
        Om_m[a_c] = (S[a_c] - eps * E_c) * (2.0 / math.sqrt(_frob_sq(S[a_c] - eps * E_c)))
        dg = (gauge_spherical_grad(Om_p, p=p) - gauge_spherical_grad(Om_m, p=p)) / (2.0 * eps)
        for row, (a_r, E_r) in enumerate(tang_basis):
            H[row, col] = _frob_inner(dg[a_r], E_r)
    H = 0.5 * (H + H.T)
    eigs = np.sort(np.linalg.eigvalsh(H))
    expected = np.sort(
        np.array([-(1.0 + 2.0 * float(p)) / 3.0] * 3 + [-1.0 / 3.0] * 9 + [0.0] * 3, dtype=np.float64)
    )
    return {
        "p": float(p),
        "eigenvalues": eigs,
        "expected_rational_spectrum": expected,
        "max_abs_err": float(np.max(np.abs(eigs - expected))),
        "n_positive": int(np.sum(eigs > 1e-6)),
        "n_zero": int(np.sum(np.abs(eigs) <= 1e-6)),
        "n_negative": int(np.sum(eigs < -1e-6)),
    }


# ---------------------------------------------------------------------------
# 3. Zero-Backprop Unsupervised Filler (R = I) vs. Curved Operator Discovery
# ---------------------------------------------------------------------------
def _polar_procrustes(M: np.ndarray) -> np.ndarray:
    """Canonical orthogonal polar factor leaving the zero-singular-value nullspace aligned to I."""
    return _polar_orth_canonical(M)


def discover_gauge_operators_from_stream(
    stream_transitions: Sequence[Tuple[Hashable, Hashable, Hashable]],
    state_vocab: Sequence[Hashable],
    token_vocab: Sequence[Hashable],
    dim: int = 16,
    cc_steps: int = 80,
    shrink_lambda: float = 0.0,
    seed: int = 14001,
    min_disp_floor: float = 0.12,
) -> Dict[str, Any]:
    """
    100% UNSUPERVISED Zero-Backprop Analytical Operator & Filler Discovery (Module 25 Thms 3 & 4a):
      Given anonymous `(token, prev_state, next_state)` transitions with ZERO token-type labels
      and ZERO hand-built state frames:
        1. Discovers the unit-sphere state fiber `Z_CC` strictly from state-to-state co-transitions.
        2. Fits a canonical orthogonal operator `R_v ∈ O(dim)` via nullspace-aligned polar
           Procrustes (`_polar_orth_canonical`) for every token `v`, avoiding arbitrary nullspace
           rotations when `dim > |state_vocab|`.
        3. Scores every token by displacement `delta_v = ||R_v - I||_F / sqrt(dim)`, empirical
           state-change rate, and marginal discrete group commutator activity
           `kappa_v = sqrt(mean_{u != v} ||[R_v, R_u]||_F^2) / sqrt(dim)` (which cleanly detects
           non-Abelian order-2 reflections even when `R_v^T = R_v` has zero skew part).
        4. Separates transparent fillers (`R_v := I`, Module 25 Thm 4a) from curved non-Abelian
           operators (`R_v ∈ O(dim)`, Module 25 Thm 3) via unsupervised largest-gap bimodal
           thresholding guarded by `min_disp_floor` (zero token-type labels!).
    """
    tok_list = list(dict.fromkeys(token_vocab))
    tok_to_idx = {t: i for i, t in enumerate(tok_list)}
    n_toks = len(tok_list)

    # Step 1: Discover unsupervised Coherence Capital state fiber (filtering out self-loops for richer non-identity geometry,
    # while discover_unsupervised_transition_fiber itself adds a controlled diagonal self-loop!)
    non_self_pairs = [(src, dst) for _tok, src, dst in stream_transitions if src != dst]
    all_pairs = non_self_pairs if len(non_self_pairs) >= len(state_vocab) else [(src, dst) for _t, src, dst in stream_transitions]
    fiber = discover_unsupervised_transition_fiber(
        all_pairs, state_vocab, dim=dim, p=1.0, n_steps=cc_steps, self_loop=0.5, seed=seed
    )
    Z_fiber = fiber["Z_fiber"]
    st_to_idx = fiber["state_to_idx"]
    D = Z_fiber.shape[1]

    # Step 2: Fit raw Procrustes operator R_v ∈ O(D) per token v
    by_tok: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(n_toks)}
    for tok, src, dst in stream_transitions:
        ti = tok_to_idx.get(tok)
        si = st_to_idx.get(src)
        di = st_to_idx.get(dst)
        if ti is not None and si is not None and di is not None:
            by_tok[ti].append((si, di))

    R_raw = np.broadcast_to(np.eye(D, dtype=np.float64), (n_toks, D, D)).copy()
    tok_counts = np.zeros(n_toks, dtype=np.int64)
    obs_self_rate = np.ones(n_toks, dtype=np.float64)
    disp_scores = np.zeros(n_toks, dtype=np.float64)
    I_D = np.eye(D, dtype=np.float64)

    for ti in range(n_toks):
        pairs = by_tok[ti]
        tok_counts[ti] = len(pairs)
        if not pairs:
            continue
        obs_self_rate[ti] = float(np.mean([1.0 if s == d else 0.0 for s, d in pairs]))
        Zp = Z_fiber[[s for s, _ in pairs]]
        Zn = Z_fiber[[d for _, d in pairs]]
        M_t = Zn.T @ Zp
        if shrink_lambda > 0.0:
            M_t = M_t + float(shrink_lambda) * I_D
        R_raw[ti] = _polar_procrustes(M_t)
        disp_scores[ti] = math.sqrt(_frob_sq(R_raw[ti] - I_D)) / math.sqrt(float(D))

    # Step 3: Compute skew parts (for Lie-algebra Gauge Capital diagnostic) and marginal discrete
    # group commutator activity ||[R_a, R_b]||_F (detects both rotations and order-2 reflections where R^T=R => Om=0!)
    Om_raw = 0.5 * (R_raw - np.swapaxes(R_raw, 1, 2))
    comm_activity = np.zeros(n_toks, dtype=np.float64)
    for a in range(n_toks):
        if tok_counts[a] == 0:
            continue
        acc = 0.0
        for b in range(n_toks):
            if a == b or tok_counts[b] == 0:
                continue
            acc += _frob_sq(_mat_comm(R_raw[a], R_raw[b]))
        comm_activity[a] = math.sqrt(acc / max(float(n_toks - 1), 1.0)) / math.sqrt(float(D))

    # Combined unsupervised operator score (strictly 0 for identity fillers, strictly > 0 for curved non-Abelian operators!)
    # Uses displacement * (1 - self_rate) + commutator activity — zero token-type labels!
    change_rate = 1.0 - obs_self_rate
    op_scores = 0.5 * disp_scores + 0.35 * change_rate + 0.15 * comm_activity

    # Step 4: Unsupervised Otsu / largest-gap bimodal threshold separating fillers (R=I) from active operators!
    active_vals = np.sort(op_scores[tok_counts > 0])
    if len(active_vals) >= 2:
        gaps = np.diff(active_vals)
        best_gap_idx = int(np.argmax(gaps))
        gap_thresh = 0.5 * float(active_vals[best_gap_idx] + active_vals[best_gap_idx + 1])
        # Guard against all-filler streams using min_disp_floor
        thresh = max(gap_thresh, float(min_disp_floor))
    else:
        thresh = float(min_disp_floor)

    is_operator = (op_scores >= thresh) & (tok_counts > 0)
    R_gated = R_raw.copy()
    for ti in range(n_toks):
        if not is_operator[ti]:
            R_gated[ti] = I_D.copy()

    # Compute Gauge Coherence Capital strictly over discovered operators' skew parts (and group commutator mean)
    op_indices = [i for i in range(n_toks) if is_operator[i]]
    if len(op_indices) >= 2:
        # Use Cayley/skew log proxy + group commutator norm (works for both reflections and rotations!)
        g_cap_skew = normalized_gauge_capital(Om_raw[op_indices], p=1.0)
        grp_comm = float(
            np.mean(
                [
                    math.sqrt(_frob_sq(_mat_comm(R_gated[a], R_gated[b])))
                    for idx_a, a in enumerate(op_indices)
                    for b in op_indices[idx_a + 1 :]
                ]
            )
        )
    else:
        g_cap_skew = {"C_G": 0.0, "F": 0.0, "F_hat": 0.0, "PR_G": 0.0, "trG": 0.0}
        grp_comm = 0.0

    max_orth_err = max(
        float(np.linalg.norm(R_gated[i].T @ R_gated[i] - I_D, ord="fro")) for i in range(n_toks)
    ) if n_toks > 0 else 0.0

    return {
        "fiber": fiber,
        "token_vocab": tok_list,
        "token_to_idx": tok_to_idx,
        "R_raw": R_raw,
        "R_gated": R_gated,
        "is_operator": is_operator,
        "discovered_operators": [tok_list[i] for i in op_indices],
        "discovered_fillers": [tok_list[i] for i in range(n_toks) if not is_operator[i]],
        "op_scores": op_scores,
        "disp_scores": disp_scores,
        "change_rates": change_rate,
        "comm_activity": comm_activity,
        "threshold_used": float(thresh),
        "gauge_capital_skew": g_cap_skew,
        "mean_group_commutator_frob": float(grp_comm),
        "max_orth_err": float(max_orth_err),
    }


def apply_subspace_factored_gauge_fold(
    base_vec: np.ndarray,
    fiber_vec: np.ndarray,
    token_seq: Sequence[int],
    R_bank: np.ndarray,
) -> Dict[str, Any]:
    """
    Exact Module 25 Thm 4b subspace-factored associative fold (I_base ⊕ Q_fiber):
      - Base / radar coordinates are preserved identically (0.0e+00 drift across arbitrary depth).
      - Fiber coordinates undergo associative orthogonal transport `R_{t_L} ... R_{t_1} f_0`.
    """
    b0 = np.asarray(base_vec, dtype=np.float64).copy()
    f = np.asarray(fiber_vec, dtype=np.float64).copy()
    D_f = f.shape[0]
    Q_acc = np.eye(D_f, dtype=np.float64)
    for tid in token_seq:
        R_t = R_bank[int(tid)]
        f = R_t @ f
        Q_acc = R_t @ Q_acc
    f_comp = Q_acc @ np.asarray(fiber_vec, dtype=np.float64)
    assoc_err = float(np.linalg.norm(f - f_comp))
    base_drift = float(np.linalg.norm(b0 - np.asarray(base_vec, dtype=np.float64)))
    return {
        "base_final": b0,
        "fiber_final": f,
        "base_drift": base_drift,
        "associativity_err": assoc_err,
        "Q_composed": Q_acc,
    }


# ---------------------------------------------------------------------------
# 4. Zero-Extra-Draw Algebraic Equivariance Precision & Filtering
# ---------------------------------------------------------------------------
def estimate_algebraic_equivariance_precision(
    transitions: Sequence[Tuple[int, int, Hashable, Hashable]],
    n_sectors: int,
    prior_strength: float = 2.0,
    power: float = 4.0,
    baseline_floor: float = 0.0,
    min_tau: float = 0.01,
) -> Dict[str, Any]:
    """
    100% VERIFIER-FREE, ZERO-EXTRA-DRAW Algebraic Equivariance Precision Estimator:
      Given single-draw `(sector_id, move_id, src_sym, dst_sym)` warm-start transitions
      (ZERO extra `temp > 0` LLM calls, ZERO ground-truth labels!):
        - Computes cross-prompt functional determinism:
            D_s = P(dst_1 = dst_2 | same (s, move, src) across different transitions)
        - Computes orthogonal bijectivity / injectivity:
            B_s = P(src_1 = src_2 | same (s, move, dst) across different transitions)
        - Shrinks raw pairwise matches with an Empirical-Bayes Beta prior of strength
          `prior_strength` (centered at the pooled rate across sectors) to prevent small-count
          division noise, producing sector precision weights:
            tau_s = max(min_tau, baseline_floor + (1 - baseline_floor) * (a_s ** power))
    """
    K = int(n_sectors)
    by_sms: Dict[Tuple[int, int, Hashable], List[Hashable]] = {}
    by_smd: Dict[Tuple[int, int, Hashable], List[Hashable]] = {}
    for s, m, src, dst in transitions:
        by_sms.setdefault((int(s), int(m), src), []).append(dst)
        by_smd.setdefault((int(s), int(m), dst), []).append(src)

    det_ok = np.zeros(K, dtype=np.float64)
    det_tot = np.zeros(K, dtype=np.float64)
    bij_ok = np.zeros(K, dtype=np.float64)
    bij_tot = np.zeros(K, dtype=np.float64)

    for (s, _m, _src), dsts in by_sms.items():
        n = len(dsts)
        if n >= 2 and 0 <= s < K:
            cnt = Counter(dsts)
            det_tot[s] += float(n * (n - 1))
            det_ok[s] += float(sum(c * (c - 1) for c in cnt.values()))

    for (s, _m, _dst), srcs in by_smd.items():
        n = len(srcs)
        if n >= 2 and 0 <= s < K:
            cnt = Counter(srcs)
            bij_tot[s] += float(n * (n - 1))
            bij_ok[s] += float(sum(c * (c - 1) for c in cnt.values()))

    raw_det = np.where(det_tot > 0, det_ok / np.maximum(det_tot, 1.0), np.nan)
    raw_bij = np.where(bij_tot > 0, bij_ok / np.maximum(bij_tot, 1.0), np.nan)
    tot_pairs = det_tot + bij_tot
    tot_ok = det_ok + bij_ok
    global_prior = float(np.sum(tot_ok) / np.sum(tot_pairs)) if np.sum(tot_pairs) > 0 else 0.5

    # Convert pairwise count scale to effective independent sample count (sqrt(pairs) avoids over-confidence on repeated states)
    n_eff = np.sqrt(np.maximum(tot_pairs, 0.0))
    raw_alg = np.where(tot_pairs > 0, tot_ok / np.maximum(tot_pairs, 1.0), global_prior)
    shrunk_alg = (raw_alg * n_eff + float(prior_strength) * global_prior) / (n_eff + float(prior_strength))
    shrunk_alg = np.clip(shrunk_alg, 0.0, 1.0)

    fl = float(baseline_floor)
    taus = np.maximum(float(min_tau), fl + (1.0 - fl) * (shrunk_alg ** float(power)))
    return {
        "sector_taus": taus,
        "sector_alg_scores_shrunk": shrunk_alg,
        "sector_alg_scores_raw": raw_alg,
        "sector_det_raw": np.where(np.isnan(raw_det), global_prior, raw_det),
        "sector_bij_raw": np.where(np.isnan(raw_bij), global_prior, raw_bij),
        "sector_pair_counts": tot_pairs.astype(np.int64),
        "global_prior": float(global_prior),
    }


def filter_transitions_by_equivariance(
    transitions: Sequence[Tuple[int, int, Hashable, Hashable]],
    min_pair_support: int = 2,
    majority_thresh: float = 0.5,
) -> Dict[str, Any]:
    """
    100% VERIFIER-FREE, ZERO-EXTRA-DRAW Cross-Prompt Equivariance Partition:
      Partitions single-draw transitions `(sector_id, move_id, src_sym, dst_sym)` using ONLY
      cross-prompt functional consistency on repeated `(sector, move, src)` buckets:
        - `consistent_indices`: transitions whose `dst_sym` holds a strict majority (`> majority_thresh`)
          among all observed occurrences of `(sector, move, src)` with `count >= min_pair_support`
          (plus `singleton_indices` tracked separately for optional inclusion in fitting).
        - `inconsistent_indices`: transitions contradicted by cross-prompt observations (`frac <= majority_thresh`
          in buckets with `count >= min_pair_support`).
    """
    buckets: Dict[Tuple[int, int, Hashable], Counter] = {}
    for s, m, src, dst in transitions:
        buckets.setdefault((int(s), int(m), src), Counter())[dst] += 1

    consistent_idx: List[int] = []
    inconsistent_idx: List[int] = []
    singleton_idx: List[int] = []
    for idx, (s, m, src, dst) in enumerate(transitions):
        cnt = buckets[(int(s), int(m), src)]
        tot = sum(cnt.values())
        if tot < int(min_pair_support):
            singleton_idx.append(idx)
            continue
        frac = float(cnt[dst]) / float(tot)
        if frac > float(majority_thresh):
            consistent_idx.append(idx)
        else:
            inconsistent_idx.append(idx)

    return {
        "consistent_indices": consistent_idx,
        "inconsistent_indices": inconsistent_idx,
        "singleton_indices": singleton_idx,
        "n_consistent": len(consistent_idx),
        "n_inconsistent": len(inconsistent_idx),
        "n_singleton": len(singleton_idx),
    }
