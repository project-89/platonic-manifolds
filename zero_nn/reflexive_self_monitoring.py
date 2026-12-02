"""
Reflexive SO(d) Self-Monitoring, Pure-Physics O(256) Autoregressive Multi-Token
Organ 4 Mouth, and Intrinsic Homothety C3' Curvature Ruler (`zero_nn v0.13.0`).

Pure NumPy + SciPy implementation (ZERO neural networks, ZERO backpropagation,
ZERO PyTorch/MLX/transformers/sklearn, ZERO Python `argmax` inside physical
coherence energy, polar-hemisphere lift, or SO(d) self-gauge evolution).

Core physics & geometry:
  1. Zero-Mean Centered Group Orbit Fiber (`center_group_orbit_fiber`):
     On a centered symmetric group orbit (`mean(Z) == 0`), radial angular strain
     is strictly orthogonal to every linear functional of the world state:
       Cov(w^T z_world, f(theta_noise)) == 0  for all w.
     Therefore, passive feed-forward world tracking has mathematically zero
     linear C5 self-access, whereas a nonlinear label-free intrinsic Boltzmann
     coherence sector written into `SO(d)_self` (e.g., `SO(12)_self` inside
     `SO(64)`) breaks this symmetry causally.
  2. Exact `SO(self_dim)` Reflexive Self-Gauge Sector (`build_so_self_basis`,
     `init_so_self_state`, `build_so_self_rotation`, `read_so_metacognitive_angle`,
     `read_so_confidence_signal`, `step_so_self_gauge`,
     `intrinsic_boltzmann_coherence`):
     Evolves `z_self in S^{self_dim - 1}` strictly via explicit `SO(self_dim)`
     block-Givens rotations (`det = +1`, `||R^T R - I||_F < 1e-13`, exact
     Noether norm = 1):
       - Plane 0 (`e_clear, e_strain`): geodesic metacognitive coherence angle
         driven solely by label-free `intrinsic_boltzmann_coherence(z_world, P)`.
       - Planes `1..(self_dim // 2 - 1)`: autonomous incommensurate
         `SO(2)^{(self_dim - 2) // 2}` internal oscillator clock precession so
         `Cov(z_self)` is full-rank across `R^{self_dim}` (enabling
         non-degenerate `C5(b)` causal steering).
     All feedback reads the previous metacognitive angle directly back from the
     recalled coupled-oscillator state `z_self_rec_prev` (zero hidden state).
  3. Affine Canonical Gibbs 50,257-Word Mouth (`fit_affine_organ4_mouth`,
     `canonical_gibbs_50k_surprisal_batch`):
     Closed-form affine analytical Ridge readout preserving natural physical
     amplitude `||P z||` around the mean atlas embedding `b` over all 50,257
     words (zero candidate list).
  4. Wave-14-Shrunk Pure `O(256)` Autoregressive Multi-Token Organ 4 Mouth
     (`fit_autoregressive_o256_mouth`, `fit_autoregressive_abelian_mouth`,
     `speak_autoregressive_o256_mouth`):
     Single-equation pure orthogonal transport `h_{j+1} = R_{w_j} @ h_j`
     (`R_{w_j} in O(256)`, `||R^T R - I||_F < 1e-13`, ZERO per-slot matrices,
     ZERO candidate list, natural `<EOS>` termination on `' .'`), scoring all
     50,257 English words at every token step, with matched Wave-14 shrinkage
     `shrink_lambda` on both the non-Abelian `O(256)` and commuting Abelian
     `SO(2)^{128}` arms.
  5. Curvature-Preserving Homothety `C3'` Ruler (`global_homothety_norm`,
     `run_c3_prime_intrinsic_curvature`, `calibrate_c3_prime_intrinsic_ruler`):
     Replaces radial sphere projection (`center_renorm`, which bends flat
     planes/cylinders onto curved spherical patches) with a global isotropic
     homothety `(X - mu) / rms(||X - mu||)` plus signed positively-oriented
     Gauss-Bonnet triangle holonomy, preserving exact intrinsic flatness
     (`K = 0`) on planes, cylinders, and Clifford tori while recovering unit
     Gaussian curvature (`K ≈ +1.0`) on `S^2` and negative curvature (`K < 0`)
     on hyperbolic saddles.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from .procrustes_gauge import fit_abelian_torus_u1, real_schur_torus_basis

__all__ = [
    "center_group_orbit_fiber",
    "polar_hemisphere_lift",
    "intrinsic_boltzmann_coherence",
    "build_so_self_basis",
    "init_so_self_state",
    "build_so_self_rotation",
    "read_so_metacognitive_angle",
    "read_so_confidence_signal",
    "step_so_self_gauge",
    "fit_affine_organ4_mouth",
    "canonical_gibbs_50k_surprisal_batch",
    "fit_autoregressive_o256_mouth",
    "fit_autoregressive_abelian_mouth",
    "speak_autoregressive_o256_mouth",
    "global_homothety_norm",
    "run_c3_prime_intrinsic_curvature",
    "calibrate_c3_prime_intrinsic_ruler",
    "compute_auroc_exact",
]


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else arr.copy()


def _row_normalize(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def _polar_orth_canonical(M: np.ndarray) -> np.ndarray:
    """Canonical closest orthogonal matrix `polar(M) = U V^T` via SVD."""
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64), full_matrices=False)
    return U @ Vt


# ---------------------------------------------------------------------------
# 1. Zero-Mean Centered Group Orbit Fiber & Polar-Hemisphere Nematic Lift
# ---------------------------------------------------------------------------
def center_group_orbit_fiber(Z_fiber: np.ndarray, n_iters: int = 8) -> np.ndarray:
    """
    Iteratively mean-center and row-renormalize a discovered finite-group fiber
    `Z_fiber` onto the unit sphere so `||mean(Z)|| -> 0` while preserving exact
    unit row norms. Eliminates DC centroid shortcuts on radial angular noise.
    """
    Z = np.asarray(Z_fiber, dtype=np.float64).copy()
    for _ in range(int(n_iters)):
        Z = Z - np.mean(Z, axis=0, keepdims=True)
        Z = _row_normalize(Z)
    return Z


def polar_hemisphere_lift(z_world: np.ndarray, ambient_dim: int = 64) -> np.ndarray:
    """
    Exact polar-hemisphere lift `k(z) = (z_world, e_pole) / sqrt(2) in S^{ambient_dim - 1}`
    mapping signed inner products `<z, p> in [-1, +1]` strictly and monotonically onto
    non-negative overlaps `<k(z), k(p)> = (1 + <z, p>) / 2 in [0, 1]`.

    Eliminates nematic even-power sign ambiguity (`(-x)^{2m} == (+x)^{2m}`) inside
    zero-`argmax` `physical_c0_internal_cleanup` on zero-mean antipodal group orbits.
    """
    zw = _unit_vec(z_world)
    dw = len(zw)
    if int(ambient_dim) <= dw:
        raise ValueError(f"ambient_dim={ambient_dim} must exceed len(z_world)={dw}")
    out = np.zeros(int(ambient_dim), dtype=np.float64)
    out[:dw] = zw
    out[dw] = 1.0
    return _unit_vec(out)


# ---------------------------------------------------------------------------
# 2. Label-Free Zero-Argmax Intrinsic Boltzmann Coherence & SO(d) Self-Gauge
# ---------------------------------------------------------------------------
def intrinsic_boltzmann_coherence(
    z_world: np.ndarray,
    prototypes: np.ndarray,
    *,
    beta_coh: float = 12.0,
) -> float:
    """
    Pure-physics, strictly label-free, ZERO-argmax / ZERO-max smooth Boltzmann
    alignment energy of `z_world` against the organism's own internal attractor
    prototypes `prototypes`:
        E_coh(z) = sum_k exp(beta_coh * <z, p_k>) * <z, p_k> / sum_k exp(beta_coh * <z, p_k>).
    Because `<z, p_k> in [-1, 1]` and `beta_coh <= 32`, `exp(beta_coh * dots)` is
    bounded in `[exp(-32), exp(32)]` (strictly finite in float64 without needing
    `max` or `argmax`).
    """
    zw = _unit_vec(z_world)
    P = _row_normalize(prototypes)
    dots = np.clip(P @ zw, -1.0, 1.0)
    b = float(beta_coh)
    weights = np.exp(b * dots)
    return float(np.dot(weights, dots) / max(float(np.sum(weights)), 1e-30))


def build_so_self_basis(
    self_dim: int = 12,
    *,
    seed: int = 0,
    omega_base: float = 0.11,
    omega_step: float = 0.037,
) -> Dict[str, Any]:
    """
    Construct an exact orthonormal basis `Q_self in SO(self_dim)` partitioning
    `R^{self_dim}` into:
      - Plane 0 (`e_clear = Q[:, 0]`, `e_strain = Q[:, 1]`): metacognitive
        coherence monitoring plane.
      - Planes `1 .. (self_dim // 2 - 1)`: autonomous incommensurate `SO(2)`
        oscillator clock planes ensuring full-rank `SO(self_dim)` covariance.
    """
    d = int(self_dim)
    if d < 4 or d % 2 != 0:
        raise ValueError(f"self_dim must be an even integer >= 4, got {d}")
    rng = np.random.default_rng(int(seed))
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    if float(np.linalg.det(Q)) < 0.0:
        Q[:, -1] = -Q[:, -1]
    n_bg_planes = (d - 2) // 2
    omega_bg = np.asarray(
        [float(omega_base) + float(omega_step) * k for k in range(n_bg_planes)],
        dtype=np.float64,
    )
    return {
        "self_dim": d,
        "Q_self": Q,
        "e_clear": Q[:, 0].copy(),
        "e_strain": Q[:, 1].copy(),
        "omega_bg": omega_bg,
        "n_bg_planes": n_bg_planes,
    }


def init_so_self_state(
    basis: Dict[str, Any],
    *,
    phi_init: float = 0.0,
    w_coh: float = 0.62,
    seed: int = 0,
) -> np.ndarray:
    """
    Initialize `z_self(0) in S^{self_dim - 1}` with exact coherence-plane radius
    `w_coh` at angle `phi_init` and orthogonal clock-plane radius
    `sqrt(1 - w_coh^2)` distributed uniformly across all `(self_dim - 2) / 2`
    orthogonal `SO(2)` planes.
    """
    rng = np.random.default_rng(int(seed))
    Q = basis["Q_self"]
    n_bg = int(basis["n_bg_planes"])
    bg_phases = rng.uniform(0.0, 2.0 * np.pi, size=n_bg)
    coords = np.zeros(int(basis["self_dim"]), dtype=np.float64)
    w_c = float(w_coh)
    w_b = float(np.sqrt(max(1.0 - w_c * w_c, 0.0))) / float(np.sqrt(max(n_bg, 1)))
    coords[0] = w_c * float(np.cos(phi_init))
    coords[1] = w_c * float(np.sin(phi_init))
    for k in range(n_bg):
        coords[2 + 2 * k] = w_b * float(np.cos(bg_phases[k]))
        coords[3 + 2 * k] = w_b * float(np.sin(bg_phases[k]))
    return _unit_vec(Q @ coords)


def build_so_self_rotation(
    delta_phi: float,
    basis: Dict[str, Any],
) -> np.ndarray:
    """
    Build the exact `SO(self_dim)` block-Givens rotation operator:
        R_self = Q_self @ diag(G_2(delta_phi), G_2(omega_1), ..., G_2(omega_m)) @ Q_self^T.
    Satisfies `R_self^T R_self = I` and `det(R_self) = +1` to machine precision,
    and preserves both the coherence-plane radius `w_coh` and every autonomous
    clock-plane radius identically.
    """
    d = int(basis["self_dim"])
    Q = basis["Q_self"]
    omega_bg = basis["omega_bg"]
    B = np.zeros((d, d), dtype=np.float64)
    c0, s0 = float(np.cos(delta_phi)), float(np.sin(delta_phi))
    B[0, 0], B[0, 1] = c0, -s0
    B[1, 0], B[1, 1] = s0, c0
    for k, om in enumerate(omega_bg):
        idx = 2 + 2 * k
        ck, sk = float(np.cos(om)), float(np.sin(om))
        B[idx, idx], B[idx, idx + 1] = ck, -sk
        B[idx + 1, idx], B[idx + 1, idx + 1] = sk, ck
    return Q @ B @ Q.T


def read_so_metacognitive_angle(
    z_self: np.ndarray,
    basis: Dict[str, Any],
) -> float:
    """Read the current metacognitive geodesic angle `phi in [-pi, pi]` directly from `z_self`."""
    c_val = float(np.dot(basis["e_clear"], z_self))
    s_val = float(np.dot(basis["e_strain"], z_self))
    return float(np.arctan2(s_val, c_val))


def read_so_confidence_signal(
    z_self: np.ndarray,
    basis: Dict[str, Any],
) -> float:
    """Pure inner-product confidence readout `<e_clear - e_strain, z_self>` (ZERO argmax)."""
    return float(np.dot(basis["e_clear"] - basis["e_strain"], z_self))


def step_so_self_gauge(
    z_self_rec_prev: np.ndarray,
    coh_now: float,
    basis: Dict[str, Any],
    *,
    coh_high: float = 0.99,
    coh_span: float = 0.50,
    alpha_ema: float = 0.75,
    frozen_coherence_plane: bool = False,
) -> Dict[str, Any]:
    """
    Advance `z_self` one physical step via an exact `SO(self_dim)` rotation
    applied directly to the recalled coupled-oscillator vector `z_self_rec_prev`:
      - Reads `phi_prev` directly from `z_self_rec_prev` (zero hidden state).
      - Computes target coherence angle `phi_tgt in [0, pi/2]` from label-free
        `coh_now` (or holds `delta_phi = 0.0` when `frozen_coherence_plane=True`
        for the `Passive_Open_Loop` control).
      - Applies exact `R_self = build_so_self_rotation(delta_phi, basis) in SO(self_dim)`.
    """
    z_prev = _unit_vec(z_self_rec_prev)
    phi_prev = read_so_metacognitive_angle(z_prev, basis)
    if frozen_coherence_plane:
        phi_tgt = phi_prev
        delta_phi = 0.0
    else:
        raw_frac = (float(coh_high) - float(coh_now)) / max(float(coh_span), 1e-6)
        phi_tgt = (0.5 * np.pi) * float(np.clip(raw_frac, 0.0, 1.0))
        phi_next = (1.0 - float(alpha_ema)) * phi_prev + float(alpha_ema) * phi_tgt
        delta_phi = float(phi_next - phi_prev)
    R_self = build_so_self_rotation(delta_phi, basis)
    z_next = _unit_vec(R_self @ z_prev)
    phi_after = read_so_metacognitive_angle(z_next, basis)
    conf_sig = read_so_confidence_signal(z_next, basis)
    return {
        "z_self": z_next,
        "R_self": R_self,
        "phi_prev": float(phi_prev),
        "phi_tgt": float(phi_tgt),
        "delta_phi": float(delta_phi),
        "phi_after": float(phi_after),
        "conf_signal": float(conf_sig),
    }


# ---------------------------------------------------------------------------
# 3. Affine Canonical Gibbs 50,257-Word Mouth (Amplitude-Preserving)
# ---------------------------------------------------------------------------
def fit_affine_organ4_mouth(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    *,
    ridge_lambda: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Closed-form affine analytical Ridge readout `(P, b)`:
        u(z) = z @ P + b
    fitted strictly on train-only living episodes. Unlike unit-renormalized
    projections, preserves natural radial projection amplitude `||z @ P||`
    around the mean atlas vector `b` under endogenous angular noise.
    """
    X = np.asarray(X_train, dtype=np.float64)
    Y = np.asarray(Y_train, dtype=np.float64)
    xm = np.mean(X, axis=0, keepdims=True)
    ym = np.mean(Y, axis=0, keepdims=True)
    Xc = X - xm
    Yc = Y - ym
    d = int(X.shape[1])
    P = np.linalg.solve(Xc.T @ Xc + float(ridge_lambda) * np.eye(d, dtype=np.float64), Xc.T @ Yc)
    b = (ym[0] - xm[0] @ P).astype(np.float64)
    return P, b


def canonical_gibbs_50k_surprisal_batch(
    Z_batch: np.ndarray,
    P: np.ndarray,
    b: np.ndarray,
    Z_cc: np.ndarray,
    gt_tids: np.ndarray,
    *,
    beta: float = 12.0,
) -> Dict[str, Any]:
    """
    Exact full-50,257-word canonical Gibbs readout preserving radial amplitude
    `u = z @ P + b` (`logits = beta * (u @ Z_cc.T)`).
    Returns exact ground-truth surprisals (`-log p(gt)`), true-word
    probabilities, Shannon entropies, top-1 predictions across all `V = 50,257`
    words, and measured `scored_vocab_size`.
    """
    Z_in = np.asarray(Z_batch, dtype=np.float64)
    U = Z_in @ np.asarray(P, dtype=np.float64) + np.asarray(b, dtype=np.float64)[None, :]
    logits = float(beta) * (U @ np.asarray(Z_cc, dtype=np.float64).T)  # (N, V)
    V = int(logits.shape[1])
    m = np.max(logits, axis=1, keepdims=True)
    shifted = logits - m
    exp_s = np.exp(shifted)
    sum_exp = np.sum(exp_s, axis=1, keepdims=True)
    log_z = m[:, 0] + np.log(sum_exp[:, 0])
    probs = exp_s / sum_exp
    entropies = -np.sum(probs * (shifted - np.log(sum_exp)), axis=1)
    gt_arr = np.asarray(gt_tids, dtype=np.int64)
    idx = np.arange(len(gt_arr))
    gt_logits = logits[idx, gt_arr]
    surprisals = log_z - gt_logits
    true_probs = np.exp(-surprisals)
    preds = np.argmax(logits, axis=1)
    return {
        "surprisals": surprisals,
        "true_probs": true_probs,
        "entropies": entropies,
        "pred_token_ids": preds,
        "scored_vocab_size": V,
    }


# ---------------------------------------------------------------------------
# 4. Pure-Physics O(256) Autoregressive Multi-Token Organ 4 Mouth
# ---------------------------------------------------------------------------
def _prepare_o256_training_pairs(
    X_thoughts: np.ndarray,
    token_seqs: Sequence[Sequence[int]],
    Z_cc: np.ndarray,
    *,
    alpha_iso: float = 0.55,
    ridge_lambda: float = 0.1,
    seed: int = 0,
) -> Dict[str, Any]:
    X = np.asarray(X_thoughts, dtype=np.float64)
    D_amb = int(X.shape[1])
    D_lang = int(Z_cc.shape[1])
    Y0 = np.stack([Z_cc[int(seq[0])] for seq in token_seqs], axis=0)
    P0 = np.linalg.solve(
        X.T @ X + float(ridge_lambda) * np.eye(D_amb, dtype=np.float64),
        X.T @ Y0,
    ).T  # (D_lang, D_amb)
    rng = np.random.default_rng(int(seed))
    Q_iso, _ = np.linalg.qr(rng.standard_normal((D_lang, D_amb)))  # (D_lang, D_amb)
    a = float(alpha_iso)

    pairs: Dict[int, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
    for z, seq in zip(X, token_seqs):
        q_z = a * (Q_iso @ z)
        hs = [_unit_vec(P0 @ z + q_z)] + [_unit_vec(Z_cc[int(tid)] + q_z) for tid in seq[1:]]
        for j in range(len(seq) - 1):
            w = int(seq[j])
            if w not in pairs:
                pairs[w] = ([], [])
            pairs[w][0].append(hs[j])
            pairs[w][1].append(hs[j + 1])

    all_in = np.concatenate([np.stack(hi, axis=0) for hi, _ in pairs.values()], axis=0)
    all_out = np.concatenate([np.stack(ho, axis=0) for _, ho in pairs.values()], axis=0)
    M_glob = (all_out.T @ all_in) / float(max(len(all_in), 1))
    return {
        "P0": P0,
        "Q_iso": Q_iso,
        "alpha_iso": a,
        "pairs": pairs,
        "all_in": all_in,
        "all_out": all_out,
        "M_glob": M_glob,
        "D_lang": D_lang,
        "D_amb": D_amb,
    }


def fit_autoregressive_o256_mouth(
    X_thoughts: np.ndarray,
    token_seqs: Sequence[Sequence[int]],
    Z_cc: np.ndarray,
    *,
    alpha_iso: float = 0.55,
    shrink_lambda: float = 0.15,
    ridge_lambda: float = 0.1,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Fit a single-equation pure-physics Wave-14-shrunk `O(D_lang)` Polar Procrustes
    autoregressive multi-token Organ 4 Mouth (ZERO neural networks, ZERO per-slot
    matrices, ZERO candidate lists):
        h_0     = unit(P_0 z_thought + alpha_iso * Q_iso z_thought)
        h_{j+1} = unit(R_{w_j} @ h_j),   R_{w_j} in O(D_lang).
    """
    prep = _prepare_o256_training_pairs(
        X_thoughts, token_seqs, Z_cc,
        alpha_iso=alpha_iso, ridge_lambda=ridge_lambda, seed=seed,
    )
    lam = float(shrink_lambda)
    M_glob = prep["M_glob"]
    R_tok: Dict[int, np.ndarray] = {}
    max_orth_err = 0.0
    I_lang = np.eye(int(prep["D_lang"]), dtype=np.float64)
    for w, (hi_l, ho_l) in prep["pairs"].items():
        H_in = np.stack(hi_l, axis=0)
        H_out = np.stack(ho_l, axis=0)
        M_w = (H_out.T @ H_in) / float(len(H_in)) + lam * M_glob
        R_w = _polar_orth_canonical(M_w)
        R_tok[int(w)] = R_w
        max_orth_err = max(max_orth_err, float(np.linalg.norm(R_w.T @ R_w - I_lang, ord="fro")))
    return {
        "kind": "non_abelian_o256",
        "P0": prep["P0"],
        "Q_iso": prep["Q_iso"],
        "alpha_iso": prep["alpha_iso"],
        "shrink_lambda": lam,
        "R_tok": R_tok,
        "max_orth_err": float(max_orth_err),
        "max_comm_err": 0.0,
    }


def fit_autoregressive_abelian_mouth(
    X_thoughts: np.ndarray,
    token_seqs: Sequence[Sequence[int]],
    Z_cc: np.ndarray,
    *,
    alpha_iso: float = 0.55,
    shrink_lambda: float = 0.15,
    ridge_lambda: float = 0.1,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Matched commuting Abelian `SO(2)^{D_lang // 2}` autoregressive multi-token
    Mouth control fitted in a shared Real-Schur eigenbasis with IDENTICAL
    Wave-14 global shrinkage (`shrink_lambda`) to `fit_autoregressive_o256_mouth`.
    """
    prep = _prepare_o256_training_pairs(
        X_thoughts, token_seqs, Z_cc,
        alpha_iso=alpha_iso, ridge_lambda=ridge_lambda, seed=seed,
    )
    lam = float(shrink_lambda)
    M_glob_T = prep["M_glob"].T
    Q_schur = real_schur_torus_basis(_polar_orth_canonical(prep["all_in"].T @ prep["all_out"]))
    R_tok: Dict[int, np.ndarray] = {}
    I_lang = np.eye(int(prep["D_lang"]), dtype=np.float64)
    max_orth_err = 0.0
    for w, (hi_l, ho_l) in prep["pairs"].items():
        H_in = np.stack(hi_l, axis=0)
        H_out = np.stack(ho_l, axis=0)
        Mw_T = (H_in.T @ H_out) / float(len(H_in)) + lam * M_glob_T
        R_w = fit_abelian_torus_u1(Mw_T, Q_schur).T
        R_tok[int(w)] = R_w
        max_orth_err = max(max_orth_err, float(np.linalg.norm(R_w.T @ R_w - I_lang, ord="fro")))
    keys = sorted(R_tok.keys())
    max_comm = 0.0
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            max_comm = max(
                max_comm,
                float(np.linalg.norm(R_tok[a] @ R_tok[b] - R_tok[b] @ R_tok[a], ord="fro")),
            )
    return {
        "kind": "abelian_so2",
        "P0": prep["P0"],
        "Q_iso": prep["Q_iso"],
        "alpha_iso": prep["alpha_iso"],
        "shrink_lambda": lam,
        "R_tok": R_tok,
        "max_orth_err": float(max_orth_err),
        "max_comm_err": float(max_comm),
    }


def speak_autoregressive_o256_mouth(
    z_thought: np.ndarray,
    mouth: Dict[str, Any],
    Z_cc: np.ndarray,
    *,
    eos_id: int,
    max_len: int = 7,
    static_identity_ablation: bool = False,
) -> Dict[str, Any]:
    """
    Autoregressively speak a multi-token English sentence directly over ALL
    `V = 50,257` words in `Z_cc` (ZERO candidate list, ZERO per-slot matrix),
    stopping naturally upon emitting `eos_id` (or reaching `max_len`).
    """
    z = _unit_vec(z_thought)
    h = _unit_vec(mouth["P0"] @ z + float(mouth["alpha_iso"]) * (mouth["Q_iso"] @ z))
    R_tok: Dict[int, np.ndarray] = {} if static_identity_ablation else mouth["R_tok"]
    V = int(Z_cc.shape[0])
    spoken_ids: List[int] = []
    max_noether_step_err = 0.0
    for _step in range(int(max_len)):
        scores = Z_cc @ h  # (50257,)
        wid = int(np.argmax(scores))
        spoken_ids.append(wid)
        if wid == int(eos_id):
            break
        if wid in R_tok:
            h_next = R_tok[wid] @ h
            max_noether_step_err = max(max_noether_step_err, abs(float(np.linalg.norm(h_next)) - 1.0))
            h = _unit_vec(h_next)
    return {
        "spoken_token_ids": spoken_ids,
        "scored_vocab_size": V,
        "terminated_eos": bool(len(spoken_ids) > 0 and spoken_ids[-1] == int(eos_id)),
        "max_noether_step_err": float(max_noether_step_err),
    }


# ---------------------------------------------------------------------------
# 5. Curvature-Preserving Homothety C3' Intrinsic Curvature & Ruler
# ---------------------------------------------------------------------------
def global_homothety_norm(X: np.ndarray) -> np.ndarray:
    """
    Global isotropic similarity normalization `(X - mean) / rms(||X - mean||)`.
    Unlike per-point radial sphere projection (`center_renorm`), a global
    homothety preserves intrinsic Gaussian flatness (`K == 0`) on planes,
    cylinders, and Clifford tori while preserving unit curvature (`K == 1`) on `S^2`.
    """
    arr = np.asarray(X, dtype=np.float64)
    Xc = arr - np.mean(arr, axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1))))
    return Xc / max(rms, 1e-12)


def run_c3_prime_intrinsic_curvature(
    X: np.ndarray,
    *,
    k_nn: int = 14,
    max_tri: int = 1500,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Signed Gauss-Bonnet intrinsic discrete Levi-Civita 2D tangent-plane triangle
    holonomy estimator in the curvature-preserving global homothety frame
    (`global_homothety_norm`).

    For every triangle `(i, j, l)`, verifies orientation in the local 2D tangent
    frame `T_i`, swaps `(j, l)` if needed so `(i -> j -> l -> i)` is positively
    oriented, and measures the signed Levi-Civita holonomy angle
    `theta = atan2(H[1, 0], H[0, 0])`. Unlike `abs(theta)` (which folds symmetric
    noise on flat manifolds into a positive bias), signed holonomy cancels
    symmetrically on flat planes/cylinders/Clifford tori (`K ≈ 0`) while
    recovering `theta / Area ≈ +1.0` with strong positive Spearman correlation on
    `S^2` and `K < 0` on hyperbolic saddles.
    """
    P = global_homothety_norm(X)
    n = len(P)
    if float(np.std(P)) < 1e-10 or n <= int(k_nn) + 2:
        return {"K_hat": 0.0, "spearman": 0.0, "n_triangles": 0}
    r = np.random.default_rng(int(seed))
    tree = cKDTree(P)
    _, nbr = tree.query(P, k=int(k_nn) + 1)
    nbr = nbr[:, 1:]
    T = np.empty((n, P.shape[1], 2), dtype=np.float64)
    for i in range(n):
        Y = P[nbr[i]] - np.mean(P[nbr[i]], axis=0)
        _, _, vt = np.linalg.svd(Y, full_matrices=False)
        T[i] = vt[:2].T
    nbr_sets = [set(row) for row in nbr]
    tris: List[Tuple[int, int, int]] = []
    for i in r.permutation(n):
        js = nbr[i]
        for a in range(int(k_nn)):
            j = int(js[a])
            for b in range(a + 1, int(k_nn)):
                l = int(js[b])
                if l in nbr_sets[j] or j in nbr_sets[l]:
                    tris.append((int(i), j, l))
        if len(tris) >= 3 * int(max_tri):
            break
    if len(tris) < 10:
        return {"K_hat": 0.0, "spearman": 0.0, "n_triangles": len(tris)}
    tris_arr = np.asarray(tris, dtype=np.int64)
    if len(tris_arr) > int(max_tri):
        tris_arr = tris_arr[r.choice(len(tris_arr), int(max_tri), replace=False)]
    ang: List[float] = []
    area: List[float] = []
    for i, j, l in tris_arr:
        u_a = T[i].T @ (P[j] - P[i])
        u_b = T[i].T @ (P[l] - P[i])
        cross_2d = float(u_a[0] * u_b[1] - u_a[1] * u_b[0])
        if abs(cross_2d) < 1e-12:
            continue
        jj, ll = (j, l) if cross_2d > 0.0 else (l, j)
        H = (
            _polar_orth_canonical(T[i].T @ T[ll])
            @ _polar_orth_canonical(T[ll].T @ T[jj])
            @ _polar_orth_canonical(T[jj].T @ T[i])
        )
        if float(np.linalg.det(H)) > 0.0:
            ang.append(float(np.arctan2(H[1, 0], H[0, 0])))
            area.append(0.5 * abs(cross_2d))
    if len(ang) < 10:
        return {"K_hat": 0.0, "spearman": 0.0, "n_triangles": len(ang)}
    ang_a = np.asarray(ang, dtype=np.float64)
    area_a = np.asarray(area, dtype=np.float64)
    rho = float(spearmanr(area_a, ang_a).statistic)
    if not np.isfinite(rho):
        rho = 0.0
    # Filter degenerate bottom-quartile sliver triangles for robust median Gauss-Bonnet ratio
    mask = area_a >= float(np.percentile(area_a, 25.0))
    med_k = float(np.median(ang_a[mask] / np.maximum(area_a[mask], 1e-12)))
    return {"K_hat": med_k, "spearman": rho, "n_triangles": len(ang)}


def calibrate_c3_prime_intrinsic_ruler(
    *,
    dim: int = 64,
    n_pts: int = 360,
    noise: float = 0.01,
    k_nn: int = 14,
    max_tri: int = 1500,
    seed: int = 42018,
) -> Dict[str, Any]:
    """
    Pre-flight synthetic calibration ruler for signed Gauss-Bonnet `C3'_intrinsic`
    in matched ambient dimension `dim` and sample size `n_pts`:
      - Positive control (`sphere_S2`): requires `K_hat >= 0.65` and `spearman >= 0.55`.
      - Flat controls (`plane_R2`, `cylinder`, `clifford_T2`): requires
        `|K_hat| < 0.35` and `spearman < 0.40`.
    Cures `GoC v3.1` / `EXP-NEXT-17`'s withheld `C3'` ruler strictly via Riemannian
    homothety + signed Gauss-Bonnet orientation (zero tuning, zero additive seed
    offsets).
    """
    rng = np.random.default_rng(int(seed))
    out: Dict[str, Any] = {
        "dim": int(dim),
        "n_pts": int(n_pts),
        "noise": float(noise),
        "k_nn": int(k_nn),
    }
    for kind in ("sphere_S2", "plane_R2", "cylinder", "clifford_T2"):
        if kind == "sphere_S2":
            v = rng.standard_normal((int(n_pts), 3))
            x = v / np.linalg.norm(v, axis=1, keepdims=True)
        elif kind == "plane_R2":
            x = np.c_[rng.uniform(-2.0, 2.0, (int(n_pts), 2)), np.zeros(int(n_pts))]
        elif kind == "cylinder":
            a = rng.uniform(0.0, 2.0 * np.pi, int(n_pts))
            x = np.c_[np.cos(a), np.sin(a), rng.uniform(-2.0, 2.0, int(n_pts))]
        else:
            a, b = rng.uniform(0.0, 2.0 * np.pi, (2, int(n_pts)))
            x = np.c_[np.cos(a), np.sin(a), np.cos(b), np.sin(b)] / np.sqrt(2.0)
        q, _ = np.linalg.qr(rng.standard_normal((int(dim), x.shape[1])))
        raw = x @ q.T + float(noise) * rng.standard_normal((int(n_pts), int(dim)))
        sub_seed = int(rng.integers(100_000, 0x7FFFFFFF))
        out[kind] = run_c3_prime_intrinsic_curvature(
            raw, k_nn=int(k_nn), max_tri=int(max_tri), seed=sub_seed
        )
    sphere_ok = out["sphere_S2"]["K_hat"] >= 0.65 and out["sphere_S2"]["spearman"] >= 0.55
    flat_ok = all(
        abs(out[k]["K_hat"]) < 0.35 and out[k]["spearman"] < 0.40
        for k in ("plane_R2", "cylinder", "clifford_T2")
    )
    passed = bool(sphere_ok and flat_ok)
    out["ruler_passed"] = passed
    out["status"] = "RULER_PASSED" if passed else "RULER_FAILED"
    return out


# ---------------------------------------------------------------------------
# 6. Pure-NumPy Exact Tolerance-Aware Rank AUROC (Zero sklearn)
# ---------------------------------------------------------------------------
def compute_auroc_exact(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    tie_tol: float = 1e-12,
) -> float:
    """
    Exact tie-aware Mann-Whitney U AUROC in pure NumPy (zero `sklearn`) with
    explicit float64 ULP tie tolerance `tie_tol` (default `1e-12`):
      - Constant or numerically constant score vectors (`ptp(scores) <= tie_tol`)
        return exact `0.5`, preventing float64 ULP drift (`~1e-15`) from creating
        spurious rank orderings.
    """
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    tol = float(tie_tol)
    if n_pos == 0 or n_neg == 0 or float(np.ptp(s)) <= tol:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and (s_sorted[j] - s_sorted[i]) <= tol:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-based average rank for ties
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[y_sorted == 1]))
    u_stat = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / float(n_pos * n_neg))
