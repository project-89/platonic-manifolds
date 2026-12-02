"""
zero_nn.spontaneous_organogenesis — Pure-Physics Spontaneous Organogenesis,
Blank-Oscillator Specialization, Tier-2 NPD Meta-Oscillators, and Sympathetic
Cross-Organ Reawakening (zero_nn v0.14.0).

Core scientific principle:
  "No AI, No Neural Networks, All Physics / Math / Geometry."

Architecture boundary (strictly enforced and AST-audited):
  1. Analytical Operator-Geometry Discovery (`discover_spontaneous_organs`):
     Given raw dense-Haar-scrambled transition streams with anonymous sensory
     tokens and ZERO organ labels, ZERO hardcoded organ count K, and ZERO
     hardcoded organ dimensions d_c:
       - Recovers orthogonal operators R_tau in O(D) via exact Procrustes SVD.
       - Rejects identity fillers via displacement spectral gap.
       - Builds the squared Hilbert-Schmidt Operator-Commutant + Activity-Overlap
         affinity matrix:
             A_ij = ||[R_i, R_j]||_F^2 + ||(R_i - I)(R_j - I)||_F^2
         which is strictly invariant to any dense orthogonal scrambling U_mix in O(D)
         and vanishes identically across orthogonal independent organs even when
         static state covariance Cov(X) is completely isotropic (defeating Static PCA).
       - Infers organ count K_hat via the symmetric normalized graph Laplacian
         eigengap and partitions operators deterministically via pivoted QR
         (Damle-Minden-Ying 2019; zero sklearn, zero random initialization).
       - Recovers each organ's hidden dimension d_c_hat and orthonormal subspace
         basis V_c_hat from the log-ratio spectral gap of its activity operator
             H_c = sum_{k in G_c} (R_k - I)^T (R_k - I).
  2. Physical Oscillator Self-Organization & NPD Meta-Oscillators
     (`PHYSICAL_ZERO_ARGMAX_FUNCTIONS`):
     Strictly continuous-time Stuart-Landau / Hopf resonant lateral-inhibition
     ODEs, local Hebbian key rotation with smooth homeostatic fatigue, Hebbian
     co-activation coupling J_ij, sympathetic cross-organ ripple propagation,
     and coupled Kuramoto Tier-2 meta-oscillator synchronization.
     Contains ZERO `argmax`, `argmin`, `argsort`, or `sorted` calls anywhere in
     the physical dynamics path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.linalg import expm, qr as scipy_qr
from scipy.optimize import linear_sum_assignment

__all__ = [
    "PHYSICAL_ZERO_ARGMAX_FUNCTIONS",
    "ScrambledMultiOrganWorld",
    "SpontaneousOrganResult",
    "sample_haar_so",
    "build_scrambled_multi_organ_world",
    "generate_scrambled_organ_stream",
    "discover_stream_operators_procrustes",
    "discover_spontaneous_organs",
    "project_operator_to_organ",
    "fit_static_pca_split",
    "naive_axis_split",
    "random_orthogonal_split",
    "c0_resonant_stuart_landau_ode",
    "evolve_blank_oscillator_bank",
    "grow_cross_organ_coupling",
    "sympathetic_reawakening_cascade",
    "kuramoto_meta_oscillator_sync",
    "grassmann_subspace_alignment",
    "matched_organ_subspace_score",
    "adjusted_rand_index",
    "organ_specialization_metrics",
    "permute_symmetric_coupling",
]

# Audited by unit tests & benchmark runtime AST gate: ZERO argmax/argmin/argsort/sorted!
PHYSICAL_ZERO_ARGMAX_FUNCTIONS: tuple[str, ...] = (
    "c0_resonant_stuart_landau_ode",
    "evolve_blank_oscillator_bank",
    "grow_cross_organ_coupling",
    "sympathetic_reawakening_cascade",
    "kuramoto_meta_oscillator_sync",
)


@dataclass(frozen=True)
class ScrambledMultiOrganWorld:
    """Ground-truth dense-Haar-scrambled multi-organ dynamical cavity."""

    dim: int
    organ_dims: tuple[int, ...]
    u_mix: np.ndarray  # (D, D) Haar SO(D) scrambling matrix
    true_bases: tuple[np.ndarray, ...]  # K arrays of shape (D, d_c)
    operators: tuple[np.ndarray, ...]  # N_tok arrays of shape (D, D) in shuffled order
    true_token_organs: tuple[int, ...]  # organ index 0..K-1, or -1 for filler tokens
    n_active_ops: int
    n_fillers: int


@dataclass(frozen=True)
class SpontaneousOrganResult:
    """Output of analytical Operator-Commutant spontaneous organogenesis."""

    k_hat: int
    active_token_indices: tuple[int, ...]
    filler_token_indices: tuple[int, ...]
    active_cluster_labels: tuple[int, ...]
    discovered_dims: tuple[int, ...]
    discovered_bases: tuple[np.ndarray, ...]
    affinity_matrix: np.ndarray
    laplacian_eigenvalues: np.ndarray
    operator_displacements: np.ndarray
    filler_threshold: float


# =============================================================================
# 1. SCRAMBLED MULTI-ORGAN WORLD GENERATOR (PURE GAUGE GEOMETRY)
# =============================================================================


def sample_haar_so(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a Haar-uniform special orthogonal matrix U in SO(dim)."""
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    g = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(g)
    d_sign = np.sign(np.diag(r))
    d_sign[d_sign == 0.0] = 1.0
    q = q * d_sign[None, :]
    if float(np.linalg.det(q)) < 0.0:
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


def _make_nonabelian_organ_generators(
    d_c: int,
    n_ops: int,
    rng: np.random.Generator,
    angle_scale: float = 0.95,
) -> list[np.ndarray]:
    """Build n_ops non-commuting SO(d_c) rotations spanning the full d_c subspace."""
    ops: list[np.ndarray] = []
    for _ in range(n_ops):
        a = rng.standard_normal((d_c, d_c))
        skew = 0.5 * (a - a.T)
        frob = float(np.linalg.norm(skew, "fro"))
        if frob < 1e-12:
            skew[0, 1] = 1.0
            skew[1, 0] = -1.0
            frob = float(np.linalg.norm(skew, "fro"))
        skew = skew / (frob / np.sqrt(float(d_c)))
        ops.append(np.ascontiguousarray(expm(float(angle_scale) * skew), dtype=np.float64))
    return ops


def build_scrambled_multi_organ_world(
    organ_dims: Sequence[int] = (10, 8, 6),
    n_ops_per_organ: int = 4,
    n_fillers: int = 4,
    rng: np.random.Generator | None = None,
    angle_scale: float = 0.95,
) -> ScrambledMultiOrganWorld:
    """Construct K independent non-Abelian SO(d_c) organs scrambled by dense U_mix in SO(D).

    Token indices are randomly permuted so token order carries ZERO organ cues.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    dims_tuple = tuple(int(d) for d in organ_dims)
    if len(dims_tuple) < 2 or any(d < 2 for d in dims_tuple):
        raise ValueError(f"organ_dims must have >=2 organs of dim >=2, got {dims_tuple}")
    dim = int(sum(dims_tuple))
    u_mix = sample_haar_so(dim, rng)

    true_bases: list[np.ndarray] = []
    raw_ops: list[np.ndarray] = []
    raw_labels: list[int] = []
    offset = 0
    for c, dc in enumerate(dims_tuple):
        true_bases.append(np.ascontiguousarray(u_mix[:, offset : offset + dc], dtype=np.float64))
        local_ops = _make_nonabelian_organ_generators(dc, int(n_ops_per_organ), rng, angle_scale=angle_scale)
        for op_local in local_ops:
            r_block = np.eye(dim, dtype=np.float64)
            r_block[offset : offset + dc, offset : offset + dc] = op_local
            r_scrambled = u_mix @ r_block @ u_mix.T
            raw_ops.append(np.ascontiguousarray(r_scrambled, dtype=np.float64))
            raw_labels.append(c)
        offset += dc

    n_active = len(raw_ops)
    for _ in range(int(n_fillers)):
        raw_ops.append(np.eye(dim, dtype=np.float64))
        raw_labels.append(-1)

    perm = rng.permutation(len(raw_ops))
    shuffled_ops = tuple(raw_ops[int(i)] for i in perm)
    shuffled_labels = tuple(raw_labels[int(i)] for i in perm)

    return ScrambledMultiOrganWorld(
        dim=dim,
        organ_dims=dims_tuple,
        u_mix=u_mix,
        true_bases=tuple(true_bases),
        operators=shuffled_ops,
        true_token_organs=shuffled_labels,
        n_active_ops=n_active,
        n_fillers=int(n_fillers),
    )


def _sample_isotropic_multi_organ_state(
    world: ScrambledMultiOrganWorld,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a scrambled state with equal unit-norm energy per hidden organ.

    Note: Because each organ c has isotropic variance 1/(K * d_c) if normalized equally
    OR variance 1/D when weighted by sqrt(d_c / D), weighting by sqrt(d_c / D) makes
    the ambient state covariance Cov(X) = (1/D) I_D EXACTLY isotropic across all D
    dimensions — a strict adversarial test where Static PCA has ZERO signal!
    """
    parts: list[np.ndarray] = []
    inv_sqrt_d = 1.0 / np.sqrt(float(world.dim))
    for dc in world.organ_dims:
        v = rng.standard_normal(dc)
        v /= float(np.linalg.norm(v)) + 1e-12
        # Scale each organ by sqrt(d_c / D) so per-coordinate variance is uniform 1/D!
        parts.append(v * (np.sqrt(float(dc)) * inv_sqrt_d))
    z_cat = np.concatenate(parts, axis=0)
    return np.ascontiguousarray(world.u_mix @ z_cat, dtype=np.float64)


def generate_scrambled_organ_stream(
    world: ScrambledMultiOrganWorld,
    n_steps: int = 2400,
    filler_prob: float = 0.40,
    noise_std: float = 0.03,
    reset_every: int = 25,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Generate a noisy sequential transition stream from a scrambled multi-organ world.

    Returns anonymous token IDs and observed (x_pre, x_post) pairs with isotropic
    per-coordinate state variance (Cov(X) ~ (1/D) I_D).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n_tok = len(world.operators)
    active_toks = [i for i, lbl in enumerate(world.true_token_organs) if lbl >= 0]
    filler_toks = [i for i, lbl in enumerate(world.true_token_organs) if lbl < 0]

    x_pre_by_tok: list[list[np.ndarray]] = [[] for _ in range(n_tok)]
    x_post_by_tok: list[list[np.ndarray]] = [[] for _ in range(n_tok)]
    states_obs = np.empty((int(n_steps), world.dim), dtype=np.float64)
    token_seq = np.empty(int(n_steps), dtype=np.int64)

    x = _sample_isotropic_multi_organ_state(world, rng)
    for t in range(int(n_steps)):
        if filler_toks and float(rng.random()) < float(filler_prob):
            tok = filler_toks[int(rng.integers(len(filler_toks)))]
        else:
            tok = active_toks[int(rng.integers(len(active_toks)))]
        x_next = world.operators[tok] @ x
        x_obs = x + float(noise_std) * rng.standard_normal(world.dim)
        xn_obs = x_next + float(noise_std) * rng.standard_normal(world.dim)
        x_pre_by_tok[tok].append(x_obs)
        x_post_by_tok[tok].append(xn_obs)
        states_obs[t] = x_obs
        token_seq[t] = tok
        x = x_next
        if reset_every > 0 and (t + 1) % int(reset_every) == 0:
            x = _sample_isotropic_multi_organ_state(world, rng)

    return {
        "x_pre_by_tok": [
            np.asarray(arr, dtype=np.float64) if arr else np.zeros((0, world.dim), dtype=np.float64)
            for arr in x_pre_by_tok
        ],
        "x_post_by_tok": [
            np.asarray(arr, dtype=np.float64) if arr else np.zeros((0, world.dim), dtype=np.float64)
            for arr in x_post_by_tok
        ],
        "states_obs": states_obs,
        "token_seq": token_seq,
    }


# =============================================================================
# 2. FAMILY 1: ANALYTICAL SPONTANEOUS ORGANOGENESIS (OPERATOR-COMMUTANT)
# =============================================================================


def discover_stream_operators_procrustes(
    x_pre_by_tok: Sequence[np.ndarray],
    x_post_by_tok: Sequence[np.ndarray],
    dim: int,
) -> list[np.ndarray]:
    """Recover orthogonal transition operators R_tau in O(dim) via exact Procrustes SVD."""
    ops: list[np.ndarray] = []
    eye_d = np.eye(int(dim), dtype=np.float64)
    for a, b in zip(x_pre_by_tok, x_post_by_tok):
        if a.shape[0] == 0:
            ops.append(eye_d.copy())
            continue
        cov = b.T @ a
        u_s, _, vt_s = np.linalg.svd(cov, full_matrices=False)
        ops.append(np.ascontiguousarray(u_s @ vt_s, dtype=np.float64))
    return ops


def discover_spontaneous_organs(
    operators: Sequence[np.ndarray],
    *,
    k_max: int = 8,
    min_active_disp: float = 0.35,
    min_subspace_dim: int = 2,
    eps_ratio: float = 1e-4,
) -> SpontaneousOrganResult:
    """Spontaneously factorize an undifferentiated operator stream into orthogonal organs.

    Uses ZERO organ labels, ZERO knowledge of K, ZERO knowledge of organ dimensions d_c,
    and is strictly invariant to any dense orthogonal scrambling U_mix in O(D).
    """
    n_tok = len(operators)
    if n_tok < 2:
        raise ValueError(f"Need at least 2 operators, got {n_tok}")
    dim = int(operators[0].shape[0])
    eye_d = np.eye(dim, dtype=np.float64)

    disp = np.array([float(np.linalg.norm(r - eye_d, "fro")) for r in operators], dtype=np.float64)
    order = np.argsort(disp)
    disp_sorted = disp[order]

    # Automatic filler vs. active operator separation via displacement spectral gap
    gaps_disp = np.diff(disp_sorted)
    if gaps_disp.size > 0:
        cut_idx = int(np.argmax(gaps_disp))
        low_val = float(disp_sorted[cut_idx])
        high_val = float(disp_sorted[cut_idx + 1])
        if low_val < 0.5 * high_val and low_val < max(float(min_active_disp) * 2.5, 0.85):
            filler_thresh = 0.5 * (low_val + high_val)
        else:
            filler_thresh = float(min_active_disp)
    else:
        filler_thresh = float(min_active_disp)

    active_indices = tuple(i for i in range(n_tok) if float(disp[i]) > filler_thresh)
    filler_indices = tuple(i for i in range(n_tok) if float(disp[i]) <= filler_thresh)
    m = len(active_indices)
    if m < 2:
        raise ValueError(f"Fewer than 2 active operators discovered (m={m}, thresh={filler_thresh:.4f})")

    # Squared Hilbert-Schmidt Operator-Commutant + Activity-Overlap Affinity Matrix:
    #   A_ij = ||[R_i, R_j]||_F^2 + ||(R_i - I)(R_j - I)||_F^2
    # Strictly invariant to U_mix in O(D); zero across orthogonal independent organs.
    a_aff = np.zeros((m, m), dtype=np.float64)
    diffs = [operators[idx] - eye_d for idx in active_indices]
    for i in range(m):
        ri = operators[active_indices[i]]
        di = diffs[i]
        for j in range(i + 1, m):
            rj = operators[active_indices[j]]
            dj = diffs[j]
            comm = ri @ rj - rj @ ri
            ovlp = di @ dj
            val = float(np.sum(comm * comm) + np.sum(ovlp * ovlp))
            a_aff[i, j] = val
            a_aff[j, i] = val

    # Symmetric normalized graph Laplacian eigengap -> automatic organ count K_hat
    deg = np.sum(a_aff, axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    l_sym = np.eye(m, dtype=np.float64) - (inv_sqrt_d[:, None] * a_aff * inv_sqrt_d[None, :])
    l_sym = 0.5 * (l_sym + l_sym.T)
    evals, evecs = np.linalg.eigh(l_sym)

    upper_k = min(m, int(k_max) + 1)
    if upper_k <= 1:
        k_hat = 1
    else:
        eigengaps = np.diff(evals[:upper_k])
        k_hat = int(np.argmax(eigengaps)) + 1

    # Deterministic pivoted-QR spectral clustering (Damle-Minden-Ying 2019; zero sklearn!)
    if k_hat == 1:
        cluster_labels = tuple(0 for _ in range(m))
    else:
        u_spec = evecs[:, :k_hat].copy()
        row_norms = np.linalg.norm(u_spec, axis=1, keepdims=True)
        u_spec = u_spec / np.maximum(row_norms, 1e-12)
        _, _, piv = scipy_qr(u_spec.T, pivoting=True)
        centroids = u_spec[piv[:k_hat]]
        sim = np.abs(u_spec @ centroids.T)
        cluster_labels = tuple(int(np.argmax(sim[i])) for i in range(m))

    # Recover each discovered organ's hidden dimension d_c_hat and orthonormal basis V_c_hat
    # from the log-ratio spectral gap of its activity operator H_c = sum (R_k - I)^T (R_k - I).
    bases: list[np.ndarray] = []
    dims_hat: list[int] = []
    for c in range(k_hat):
        h_c = np.zeros((dim, dim), dtype=np.float64)
        for i, cl in enumerate(cluster_labels):
            if cl == c:
                dk = diffs[i]
                h_c += dk.T @ dk
        h_c = 0.5 * (h_c + h_c.T)
        ev_h, vec_h = np.linalg.eigh(h_c)
        ev_desc = np.maximum(ev_h[::-1], 0.0)
        vec_desc = vec_h[:, ::-1]

        eps = float(eps_ratio) * max(float(ev_desc[0]), 1e-12)
        log_ratios = np.log((ev_desc[:-1] + eps) / (ev_desc[1:] + eps))
        # Enforce physically valid subspace range [min_subspace_dim, dim - 1]
        lo = max(0, int(min_subspace_dim) - 1)
        hi = max(lo + 1, dim - 1)
        dc_hat = int(lo + int(np.argmax(log_ratios[lo:hi]))) + 1
        dims_hat.append(dc_hat)
        bases.append(np.ascontiguousarray(vec_desc[:, :dc_hat], dtype=np.float64))

    return SpontaneousOrganResult(
        k_hat=k_hat,
        active_token_indices=active_indices,
        filler_token_indices=filler_indices,
        active_cluster_labels=cluster_labels,
        discovered_dims=tuple(dims_hat),
        discovered_bases=tuple(bases),
        affinity_matrix=a_aff,
        laplacian_eigenvalues=evals,
        operator_displacements=disp,
        filler_threshold=float(filler_thresh),
    )


def project_operator_to_organ(operator: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project an ambient operator R in O(D) onto an organ basis V_c and polar-retract to O(d_c)."""
    raw = basis.T @ operator @ basis
    u_s, _, vt_s = np.linalg.svd(raw, full_matrices=False)
    return np.ascontiguousarray(u_s @ vt_s, dtype=np.float64)


def fit_static_pca_split(states: np.ndarray, organ_dims: Sequence[int]) -> tuple[np.ndarray, ...]:
    """Static PCA baseline partition of ambient state covariance into contiguous PC blocks."""
    x = np.asarray(states, dtype=np.float64)
    xc = x - np.mean(x, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    bases: list[np.ndarray] = []
    off = 0
    for dc in organ_dims:
        bases.append(np.ascontiguousarray(vt[off : off + int(dc)].T, dtype=np.float64))
        off += int(dc)
    return tuple(bases)


def naive_axis_split(dim: int, organ_dims: Sequence[int]) -> tuple[np.ndarray, ...]:
    """Naive coordinate-slice baseline (hand-drawn axis walls ignoring U_mix)."""
    eye = np.eye(int(dim), dtype=np.float64)
    bases: list[np.ndarray] = []
    off = 0
    for dc in organ_dims:
        bases.append(np.ascontiguousarray(eye[:, off : off + int(dc)], dtype=np.float64))
        off += int(dc)
    return tuple(bases)


def random_orthogonal_split(
    dim: int,
    organ_dims: Sequence[int],
    rng: np.random.Generator,
) -> tuple[np.ndarray, ...]:
    """Random Haar-orthogonal subspace partition control."""
    q = sample_haar_so(int(dim), rng)
    bases: list[np.ndarray] = []
    off = 0
    for dc in organ_dims:
        bases.append(np.ascontiguousarray(q[:, off : off + int(dc)], dtype=np.float64))
        off += int(dc)
    return tuple(bases)


# =============================================================================
# 3. FAMILY 2: STRICT ZERO-ARGMAX PHYSICAL OSCILLATOR SELF-ORGANIZATION & NPD
# =============================================================================
# EVERY function below in PHYSICAL_ZERO_ARGMAX_FUNCTIONS is pure continuous-time
# physics with ZERO argmax / argmin / argsort / sorted!


def c0_resonant_stuart_landau_ode(
    drive: np.ndarray,
    mu_bias: np.ndarray | None = None,
    *,
    n_steps: int = 35,
    dt: float = 0.06,
    g_drive: float = 14.0,
    gamma_inh: float = 2.2,
    mu_base: float = 0.25,
    init_amp: float = 0.05,
    noise_std: float = 0.002,
    amp_max: float = 3.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Continuous-time Stuart-Landau lateral-inhibition ODE (ZERO argmax/argsort).

    Integrates:
        dr_i / dt = (mu_i + g_drive * max(0, h_i)^4 - r_i^2 - gamma_inh * sum_{j != i} r_j^2) * r_i
    and returns physical resonant oscillator powers p_i = r_i^2.
    """
    h = np.asarray(drive, dtype=np.float64)
    m = h.shape[0]
    p_drive = np.power(np.maximum(0.0, h), 4.0)
    mu = float(mu_base) - float(g_drive) * float(np.mean(p_drive))
    if mu_bias is not None:
        mu_vec = mu + np.asarray(mu_bias, dtype=np.float64)
    else:
        mu_vec = np.full(m, mu, dtype=np.float64)

    r = np.full(m, float(init_amp), dtype=np.float64)
    if rng is not None and float(noise_std) > 0.0:
        r = r + float(noise_std) * rng.standard_normal(m)
    r = np.maximum(r, 1e-4)

    step_dt = float(dt)
    g_eff = float(g_drive)
    g_inh = float(gamma_inh)
    a_max = float(amp_max)

    for _ in range(int(n_steps)):
        p = r * r
        p_sum = float(np.sum(p))
        dr = (mu_vec + g_eff * p_drive - p - g_inh * (p_sum - p)) * r
        r = np.clip(r + step_dt * dr, 1e-5, a_max)
    return np.ascontiguousarray(r * r, dtype=np.float64)


def evolve_blank_oscillator_bank(
    k_init: np.ndarray,
    events: np.ndarray,
    *,
    eta_hebb: float = 0.45,
    fatigue_decay: float = 0.9985,
    fatigue_gain: float = 0.35,
    fatigue_strength: float = 1.2,
    n_steps: int = 30,
    dt: float = 0.06,
    g_drive: float = 14.0,
    gamma_inh: float = 1.8,
    mu_base: float = 0.35,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Self-specialize an undifferentiated pool of blank oscillators from unlabeled events.

    Pure continuous-time physical plasticity:
      - Zero organ labels, zero subspace hints, zero argmax / argmin / argsort.
      - Each sensory event x_t drives the Stuart-Landau resonant ODE with smooth
        homeostatic excitability fatigue (-fatigue_strength * fatigue_i).
      - Lit oscillators smoothly rotate their preferred key vector toward x_t on S^(D-1):
            k_i <- normalize(k_i + eta * w_i * (x_t - (k_i . x_t) k_i))
        where w_i = p_i / (sum(p) + 0.10).
    """
    k_bank = np.array(k_init, dtype=np.float64, copy=True)
    norms = np.linalg.norm(k_bank, axis=1, keepdims=True)
    k_bank /= np.maximum(norms, 1e-12)
    m = k_bank.shape[0]
    fatigue = np.zeros(m, dtype=np.float64)

    evs = np.asarray(events, dtype=np.float64)
    for t in range(evs.shape[0]):
        x = evs[t]
        x_norm = float(np.linalg.norm(x))
        if x_norm < 1e-12:
            continue
        v = x / x_norm
        h = k_bank @ v
        p = c0_resonant_stuart_landau_ode(
            h,
            -float(fatigue_strength) * fatigue,
            n_steps=n_steps,
            dt=dt,
            g_drive=g_drive,
            gamma_inh=gamma_inh,
            mu_base=mu_base,
            rng=rng,
        )
        w_act = p / (float(np.sum(p)) + 0.10)
        proj = k_bank @ v
        k_bank = k_bank + float(eta_hebb) * w_act[:, None] * (v[None, :] - proj[:, None] * k_bank)
        k_norms = np.linalg.norm(k_bank, axis=1, keepdims=True)
        k_bank /= np.maximum(k_norms, 1e-12)
        fatigue = float(fatigue_decay) * fatigue + float(fatigue_gain) * w_act

    return np.ascontiguousarray(k_bank, dtype=np.float64), fatigue


def grow_cross_organ_coupling(
    k_bank: np.ndarray,
    composite_episodes: np.ndarray,
    *,
    n_repeats: int = 6,
    n_steps: int = 45,
    dt: float = 0.06,
    g_drive: float = 16.0,
    gamma_inh: float = 0.15,
    mu_base: float = 0.10,
    noise_std: float = 0.03,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Grow symmetric cross-organ resonant coupling J_ij from raw unsplit composite episodes.

    `composite_episodes` has shape (n_episodes, D) where each row is ONE raw
    dense-scrambled D-dimensional composite event (ZERO organ splitting, ZERO labels).
    Soft lateral inhibition (`gamma_inh = 0.15`) allows co-resonant specialized
    oscillators across hidden organs to co-activate simultaneously, binding into
    Tier-2 NPD Meta-Oscillators via pure Hebbian synchrony (ZERO argmax/argsort):
        J <- sum_{rep, e} p_hat(e) p_hat(e)^T,  diag(J) = 0,  ||J||_F = 1.
    """
    k_mat = np.asarray(k_bank, dtype=np.float64)
    comps = np.asarray(composite_episodes, dtype=np.float64)
    m, dim = k_mat.shape
    n_episodes = int(comps.shape[0])
    j_coup = np.zeros((m, m), dtype=np.float64)

    for _ in range(int(n_repeats)):
        for e in range(n_episodes):
            x_comp = np.array(comps[e], dtype=np.float64, copy=True)
            if rng is not None and float(noise_std) > 0.0:
                x_comp = x_comp + float(noise_std) * rng.standard_normal(dim)
            x_comp /= float(np.linalg.norm(x_comp)) + 1e-12
            p = c0_resonant_stuart_landau_ode(
                k_mat @ x_comp,
                None,
                n_steps=n_steps,
                dt=dt,
                g_drive=g_drive,
                gamma_inh=gamma_inh,
                mu_base=mu_base,
                rng=rng,
            )
            p_norm = p / (float(np.sum(p)) + 1e-6)
            j_coup += np.outer(p_norm, p_norm)

    np.fill_diagonal(j_coup, 0.0)
    j_coup = 0.5 * (j_coup + j_coup.T)
    frob = float(np.linalg.norm(j_coup, "fro"))
    if frob > 1e-12:
        j_coup /= frob
    return np.ascontiguousarray(j_coup, dtype=np.float64)


def sympathetic_reawakening_cascade(
    k_bank: np.ndarray,
    j_coup: np.ndarray,
    partial_cue: np.ndarray,
    *,
    n_steps_cue: int = 40,
    n_steps_symp: int = 40,
    dt: float = 0.06,
    g_cue: float = 14.0,
    gamma_cue: float = 2.5,
    g_symp: float = 12.0,
    gamma_symp: float = 0.20,
    symp_gain: float = 2.2,
    mu_base: float = 0.15,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Propagate a single-organ partial cue through J_ij to sympathetically reawaken partner organs.

    Strictly continuous-time resonant dynamics (ZERO argmax/argsort):
      1. Partial cue drives Tier-1 oscillators -> resonant power p_cue.
      2. Internal sympathetic drive d_symp = J_coup @ p_cue enters the coupled
         resonant ODE -> reawakened power p_symp.
      3. Physical readout vector y_symp = p_symp @ K_bank (and direct y_direct = p_cue @ K_bank).
    """
    k_mat = np.asarray(k_bank, dtype=np.float64)
    j_mat = np.asarray(j_coup, dtype=np.float64)
    cue = np.asarray(partial_cue, dtype=np.float64)
    cue = cue / (float(np.linalg.norm(cue)) + 1e-12)

    p_cue = c0_resonant_stuart_landau_ode(
        k_mat @ cue,
        None,
        n_steps=n_steps_cue,
        dt=dt,
        g_drive=g_cue,
        gamma_inh=gamma_cue,
        mu_base=mu_base,
        rng=rng,
    )
    d_symp = j_mat @ p_cue
    d_norm = float(np.linalg.norm(d_symp))
    if d_norm > 1e-12:
        d_scaled = (d_symp / d_norm) * float(symp_gain)
    else:
        d_scaled = np.zeros_like(d_symp)

    p_symp = c0_resonant_stuart_landau_ode(
        d_scaled,
        None,
        n_steps=n_steps_symp,
        dt=dt,
        g_drive=g_symp,
        gamma_inh=gamma_symp,
        mu_base=mu_base,
        rng=rng,
    )
    y_direct = np.ascontiguousarray(p_cue @ k_mat, dtype=np.float64)
    y_symp = np.ascontiguousarray(p_symp @ k_mat, dtype=np.float64)
    return {
        "p_cue": p_cue,
        "p_symp": p_symp,
        "y_direct": y_direct,
        "y_symp": y_symp,
    }


def kuramoto_meta_oscillator_sync(
    j_coup: np.ndarray,
    node_weights: np.ndarray,
    *,
    n_steps: int = 60,
    dt: float = 0.05,
    k_sync: float = 18.0,
    omega_std: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray]:
    """Integrate coupled Kuramoto phase dynamics on J_ij to measure Tier-2 NPD meta-coherence.

    Returns (R_meta, theta_final) where R_meta = |sum_i w_i exp(i * theta_i)| in [0, 1]
    is the collective phase-locking order parameter of the emergent Tier-2 Meta-Oscillator.
    ZERO argmax/argsort.
    """
    j_mat = np.asarray(j_coup, dtype=np.float64)
    w_raw = np.maximum(np.asarray(node_weights, dtype=np.float64), 0.0)
    w_sum = float(np.sum(w_raw))
    m = j_mat.shape[0]
    w_norm = w_raw / w_sum if w_sum > 1e-12 else np.full(m, 1.0 / float(m), dtype=np.float64)

    if rng is None:
        rng = np.random.default_rng(0)
    theta = rng.uniform(-np.pi, np.pi, size=m)
    omega = float(omega_std) * rng.standard_normal(m)
    step_dt = float(dt)
    k_eff = float(k_sync)

    for _ in range(int(n_steps)):
        z_c = np.exp(1j * theta)
        coupling = np.imag((j_mat @ z_c) * np.conj(z_c))
        theta = theta + step_dt * (omega + k_eff * coupling)

    r_meta = float(np.abs(np.sum(w_norm * np.exp(1j * theta))))
    return r_meta, np.ascontiguousarray(theta, dtype=np.float64)


# =============================================================================
# 4. EVALUATION & STRUCTURAL METRICS (SEPARATE FROM PHYSICAL DYNAMICS)
# =============================================================================


def grassmann_subspace_alignment(v_a: np.ndarray, v_b: np.ndarray) -> float:
    """Normalized Grassmann overlap ||V_a^T V_b||_F^2 / max(d_a, d_b) in [0, 1].

    Penalizes BOTH principal-angle misalignment AND subspace dimension mismatch.
    """
    d_max = max(int(v_a.shape[1]), int(v_b.shape[1]))
    if d_max == 0:
        return 0.0
    ov = v_a.T @ v_b
    return float(np.sum(ov * ov) / float(d_max))


def matched_organ_subspace_score(
    bases_hat: Sequence[np.ndarray],
    bases_true: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Optimal Hungarian matching between discovered and true organ subspaces.

    Handles K_hat != K_true gracefully: missing true organs contribute 0.0 to
    mean_grassmann (strictly penalizing wrong K_hat rather than inflating averages!).
    """
    k_hat = len(bases_hat)
    k_true = len(bases_true)
    mat = np.zeros((k_hat, k_true), dtype=np.float64)
    for i in range(k_hat):
        for j in range(k_true):
            mat[i, j] = grassmann_subspace_alignment(bases_hat[i], bases_true[j])

    row_ind, col_ind = linear_sum_assignment(-mat)
    matched_sum = float(mat[row_ind, col_ind].sum())
    denom_k = max(k_hat, k_true)
    mean_grass = matched_sum / float(denom_k) if denom_k > 0 else 0.0

    off_count = mat.size - len(row_ind)
    mean_cross_leak = float((mat.sum() - matched_sum) / float(off_count)) if off_count > 0 else 0.0
    return {
        "mean_grassmann": float(mean_grass),
        "mean_cross_leakage": float(mean_cross_leak),
        "overlap_matrix": mat,
        "row_ind": tuple(int(r) for r in row_ind),
        "col_ind": tuple(int(c) for c in col_ind),
    }


def adjusted_rand_index(labels_true: Sequence[int], labels_pred: Sequence[int]) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index (pure NumPy, zero sklearn)."""
    lt = np.asarray(labels_true, dtype=np.int64)
    lp = np.asarray(labels_pred, dtype=np.int64)
    if lt.shape != lp.shape:
        raise ValueError("labels_true and labels_pred must have identical length")
    n = int(lt.shape[0])
    if n < 2:
        return 1.0

    _, t_inv = np.unique(lt, return_inverse=True)
    _, p_inv = np.unique(lp, return_inverse=True)
    n_t = int(t_inv.max()) + 1
    n_p = int(p_inv.max()) + 1
    cont = np.zeros((n_t, n_p), dtype=np.int64)
    for ti, pi in zip(t_inv, p_inv):
        cont[int(ti), int(pi)] += 1

    def _comb2(arr: np.ndarray) -> float:
        return float(np.sum(arr * (arr - 1) // 2))

    sum_comb_c = _comb2(cont)
    sum_comb_a = _comb2(cont.sum(axis=1))
    sum_comb_b = _comb2(cont.sum(axis=0))
    total_comb = float(n * (n - 1) // 2)

    expected = (sum_comb_a * sum_comb_b) / total_comb if total_comb > 0.0 else 0.0
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_comb_c - expected) < 1e-12 else 0.0
    return float((sum_comb_c - expected) / denom)


def organ_specialization_metrics(
    k_bank: np.ndarray,
    true_bases: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Measure full-bank blank-oscillator specialization across hidden organ subspaces."""
    k_mat = np.asarray(k_bank, dtype=np.float64)
    k_norm = k_mat / np.maximum(np.linalg.norm(k_mat, axis=1, keepdims=True), 1e-12)
    k_organs = len(true_bases)
    energies = np.stack([np.sum((k_norm @ vc) ** 2, axis=1) for vc in true_bases], axis=1)
    # Normalize rows to sum to 1 (exact when true_bases span R^D)
    e_row = energies / np.maximum(np.sum(energies, axis=1, keepdims=True), 1e-12)
    e_safe = np.maximum(e_row, 1e-12)
    h_norm = -np.sum(e_safe * np.log(e_safe), axis=1) / np.log(float(k_organs))
    max_e = np.max(e_row, axis=1)
    dom = np.argmax(e_row, axis=1)
    counts = tuple(int(np.sum(dom == c)) for c in range(k_organs))
    spec_mask = max_e > 0.85
    spec_counts = tuple(int(np.sum((dom == c) & spec_mask)) for c in range(k_organs))
    return {
        "mean_purity": float(np.mean(max_e)),
        "mean_entropy_spec": float(np.mean(1.0 - h_norm)),
        "frac_above_85": float(np.mean(spec_mask)),
        "territory_counts": counts,
        "specialized_territory_counts": spec_counts,
    }


def permute_symmetric_coupling(
    j_coup: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Symmetric node-permutation null P J P^T preserving exact spectrum and degree distribution."""
    m = j_coup.shape[0]
    perm = rng.permutation(m)
    return np.ascontiguousarray(j_coup[np.ix_(perm, perm)], dtype=np.float64)
