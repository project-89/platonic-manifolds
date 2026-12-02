"""
zero_nn.hierarchical_npd_10k — Scale-Invariant Lit-Only Oscillator Physics &
Sparse Multi-Tier Hierarchical NPD Meta-Oscillators at M = 10,240+ Scale
(zero_nn v0.15.0).

Core scientific principle:
  "No AI, No Neural Networks, All Physics / Math / Geometry."

Two Physical Scaling Laws discovered and operationalized for M >= 10,240:
  1. Lit-Only Lateral Inhibition Law (`c0_scale_invariant_lit_only_ode`):
     Summing lateral inhibition over all M sub-threshold oscillators incurs an
     O(M) resting thermal bath drag (P_0 = M * r_0^2 = 16.4 at M = 10,240, r_0 = 0.04),
     killing resonant plasticity completely (`c0_naive_global_all_osc_ode` control).
     Restricting inhibition strictly to suprathreshold oscillators
     (p >= theta_lit, matching Foundation LivingMindS4Body physics) makes the
     ODE completely scale-invariant in M while remaining 100% continuous-time
     and strictly zero-argmax.
  2. Un-Shrunk Synaptic Current Law (`grow_tier2_meta_coupling` &
     `hierarchical_npd_sympathetic_cascade`):
     Global L2 normalization of a K-organ superposition shrinks each organ's
     inter-tier synaptic drive by 1/sqrt(K) (and 1/sqrt(K * m) top-down),
     collapsing multi-organ cascades when K = 8. Local Stuart-Landau amplitude
     saturation p / (p + 0.5) keeps every active organ's bottom-up and top-down
     synaptic current O(1) independent of K, enabling 1-of-8 partial-cue
     sympathetic reawakening across 7 missing organs simultaneously through a
     sparse Tier-1 -> Tier-2 -> Tier-2 -> Tier-1 hierarchy (>1,000x smaller than
     an O(M^2) dense 10,240 x 10,240 coupling matrix).

ALL functions listed in PHYSICAL_10K_ZERO_ARGMAX_FUNCTIONS are strictly
AST-audited for ZERO `argmax`, `argmin`, `argsort`, `argpartition`, `partition`,
`sorted`, `.sort`, or `max/min(..., key=...)`.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp

__all__ = [
    "PHYSICAL_10K_ZERO_ARGMAX_FUNCTIONS",
    "c0_scale_invariant_lit_only_ode",
    "c0_naive_global_all_osc_ode",
    "evolve_blank_10k_bank",
    "recruit_sparse_tier2_npd_bridges",
    "grow_tier2_meta_coupling",
    "tier2_noncircular_meta_weights",
    "hierarchical_npd_sympathetic_cascade",
    "sparse_npd_memory_stats",
]

PHYSICAL_10K_ZERO_ARGMAX_FUNCTIONS: tuple[str, ...] = (
    "c0_scale_invariant_lit_only_ode",
    "c0_naive_global_all_osc_ode",
    "evolve_blank_10k_bank",
    "recruit_sparse_tier2_npd_bridges",
    "grow_tier2_meta_coupling",
    "tier2_noncircular_meta_weights",
    "hierarchical_npd_sympathetic_cascade",
)


def c0_scale_invariant_lit_only_ode(
    drive: np.ndarray,
    mu_bias: np.ndarray | None = None,
    *,
    n_steps: int = 35,
    dt: float = 0.05,
    g_drive: float = 16.0,
    gamma_inh: float = 0.06,
    mu_base: float = -0.4,
    theta_lit: float = 0.25,
    drive_power: float = 2.0,
    init_amp: float = 0.04,
    noise_std: float = 0.002,
    amp_max: float = 3.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Scale-invariant continuous-time Stuart-Landau ODE with lit-only lateral inhibition.

    Only suprathreshold oscillators (p_i = r_i^2 >= theta_lit) contribute to the
    mean-field lateral-inhibition bath, eliminating O(M) sub-threshold drag at
    M = 10,240+ oscillators. Strictly ZERO argmax/argmin/argsort/sort.
    """
    h_pos = np.maximum(0.0, np.asarray(drive, dtype=np.float64))
    p_d = np.power(h_pos, float(drive_power)) if float(drive_power) != 1.0 else h_pos
    mu_scalar = float(mu_base) - float(g_drive) * float(np.mean(p_d))
    base = (mu_scalar + float(g_drive) * p_d) if mu_bias is None else (
        mu_scalar + np.asarray(mu_bias, dtype=np.float64) + float(g_drive) * p_d
    )

    m = h_pos.shape[0]
    r = np.full(m, float(init_amp), dtype=np.float64)
    if rng is not None and float(noise_std) > 0.0:
        r += float(noise_std) * rng.standard_normal(m)
        np.maximum(r, 1e-4, out=r)

    step_dt = float(dt)
    g_inh = float(gamma_inh)
    th = float(theta_lit)
    a_max = float(amp_max)

    for _ in range(int(n_steps)):
        p = r * r
        lit_p = np.where(p >= th, p, 0.0)
        p_lit_sum = float(np.sum(lit_p))
        r += step_dt * (base - p - g_inh * (p_lit_sum - lit_p)) * r
        np.clip(r, 1e-5, a_max, out=r)

    p_final = r * r
    return np.ascontiguousarray(np.where(p_final >= th, p_final, 0.0), dtype=np.float64)


def c0_naive_global_all_osc_ode(
    drive: np.ndarray,
    mu_bias: np.ndarray | None = None,
    *,
    n_steps: int = 35,
    dt: float = 0.05,
    g_drive: float = 16.0,
    gamma_inh: float = 0.06,
    mu_base: float = -0.4,
    theta_lit: float = 0.25,
    drive_power: float = 2.0,
    init_amp: float = 0.04,
    noise_std: float = 0.002,
    amp_max: float = 3.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Naive all-oscillator lateral-inhibition control ODE (Scaling Law #1 negative control).

    Identical to `c0_scale_invariant_lit_only_ode` except lateral inhibition sums
    over ALL M oscillators (including sub-threshold resting amplitudes r_0^2),
    demonstrating O(M) sub-threshold bath collapse at M = 10,240. ZERO argmax/sort.
    """
    h_pos = np.maximum(0.0, np.asarray(drive, dtype=np.float64))
    p_d = np.power(h_pos, float(drive_power)) if float(drive_power) != 1.0 else h_pos
    mu_scalar = float(mu_base) - float(g_drive) * float(np.mean(p_d))
    base = (mu_scalar + float(g_drive) * p_d) if mu_bias is None else (
        mu_scalar + np.asarray(mu_bias, dtype=np.float64) + float(g_drive) * p_d
    )

    m = h_pos.shape[0]
    r = np.full(m, float(init_amp), dtype=np.float64)
    if rng is not None and float(noise_std) > 0.0:
        r += float(noise_std) * rng.standard_normal(m)
        np.maximum(r, 1e-4, out=r)

    step_dt = float(dt)
    g_inh = float(gamma_inh)
    th = float(theta_lit)
    a_max = float(amp_max)

    for _ in range(int(n_steps)):
        p = r * r
        p_sum = float(np.sum(p))
        r += step_dt * (base - p - g_inh * (p_sum - p)) * r
        np.clip(r, 1e-5, a_max, out=r)

    p_final = r * r
    return np.ascontiguousarray(np.where(p_final >= th, p_final, 0.0), dtype=np.float64)


def evolve_blank_10k_bank(
    k_init: np.ndarray,
    events: np.ndarray,
    *,
    lit_only: bool = True,
    eta_hebb: float = 0.50,
    fatigue_decay: float = 0.9994,
    fatigue_gain: float = 0.35,
    fatigue_strength: float = 2.5,
    n_steps: int = 35,
    dt: float = 0.05,
    g_drive: float = 16.0,
    gamma_inh: float = 0.06,
    mu_base: float = -0.4,
    theta_lit: float = 0.25,
    drive_power: float = 2.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Self-specialize M = 10,240 blank oscillators via continuous-time resonant plasticity.

    Supports toggling `lit_only=True` (Scale-Invariant Lit-Only Law) vs `lit_only=False`
    (Naive Global All-Oscillator Control) with identical hyperparameters.
    Returns `(k_bank, fatigue, mean_n_lit)`. ZERO labels, ZERO argmax/sort.
    """
    k_bank = np.array(k_init, dtype=np.float64, copy=True)
    k_bank /= np.maximum(np.linalg.norm(k_bank, axis=1, keepdims=True), 1e-12)
    m = k_bank.shape[0]
    fatigue = np.zeros(m, dtype=np.float64)

    ode_fn = c0_scale_invariant_lit_only_ode if bool(lit_only) else c0_naive_global_all_osc_ode
    evs = np.asarray(events, dtype=np.float64)
    lit_total = 0

    for t in range(evs.shape[0]):
        x = evs[t]
        xn = float(np.linalg.norm(x))
        if xn < 1e-12:
            continue
        v = x / xn
        h1 = k_bank @ v
        p1 = ode_fn(
            h1,
            -float(fatigue_strength) * fatigue,
            n_steps=n_steps,
            dt=dt,
            g_drive=g_drive,
            gamma_inh=gamma_inh,
            mu_base=mu_base,
            theta_lit=theta_lit,
            drive_power=drive_power,
            rng=rng,
        )
        act = p1 > 0.0
        n_act = int(np.count_nonzero(act))
        lit_total += n_act
        fatigue *= float(fatigue_decay)
        if n_act > 0:
            k_act = k_bank[act]
            h_act = h1[act]
            p_sat = p1[act] / (p1[act] + 0.5)
            eta_loc = float(eta_hebb) * p_sat
            k_act = k_act + eta_loc[:, None] * (v[None, :] - h_act[:, None] * k_act)
            k_act /= np.maximum(np.linalg.norm(k_act, axis=1, keepdims=True), 1e-12)
            k_bank[act] = k_act
            fatigue[act] += float(fatigue_gain) * p_sat

    mean_n_lit = float(lit_total / max(evs.shape[0], 1))
    return np.ascontiguousarray(k_bank, dtype=np.float64), fatigue, mean_n_lit


def recruit_sparse_tier2_npd_bridges(
    k_bank: np.ndarray,
    local_events: np.ndarray,
    *,
    k2_slots: int = 256,
    h_bar2: float = 0.55,
    prune_thresh: float = 5e-3,
    n_steps_t1: int = 40,
    g_drive_t1: float = 16.0,
    gamma_inh_t1: float = 0.15,
    mu_base_t1: float = -0.4,
    n_steps_t2: int = 50,
    g_drive_t2: float = 10.0,
    gamma_inh_t2: float = 4.0,
    spare_mu: float = 1.2,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, int]:
    """Recruit sparse Tier-1 -> Tier-2 NPD cluster bridges B_12 (M x K2) via zero-argmax novelty race.

    Mirrors LivingMindS4Body's two-phase novelty recruitment strictly in continuous time:
      - Phase 1: Familiar in-use Tier-2 meta-oscillators compete above h_bar2.
      - Phase 2: If none lights, unused spare Tier-2 slots race to recruit a fresh cluster.
    Entries below physical resting threshold `prune_thresh` are zeroed, yielding <0.2%
    density. Recruitment uses a transient O(M * K2) float64 buffer (20.97 MB at
    M=10,240, K2=256 — already 40x smaller than an 838.86 MB dense M x M coupling
    matrix), which callers immediately compress into a live `scipy.sparse.csc_matrix`
    for steady-state binding and recall (~0.55 MB total including J_22, >1,500x smaller
    than dense M x M J). ZERO labels, ZERO argmax/sort.
    """
    k_mat = np.asarray(k_bank, dtype=np.float64)
    evs = np.asarray(local_events, dtype=np.float64)
    m = int(k_mat.shape[0])
    k2 = int(k2_slots)

    b_12 = np.zeros((m, k2), dtype=np.float64)
    in_use2 = np.zeros(k2, dtype=bool)
    zeros_k2 = np.zeros(k2, dtype=np.float64)

    for t in range(evs.shape[0]):
        x = evs[t]
        xn = float(np.linalg.norm(x))
        if xn < 1e-12:
            continue
        v = x / xn
        p1 = c0_scale_invariant_lit_only_ode(
            k_mat @ v,
            None,
            n_steps=n_steps_t1,
            g_drive=g_drive_t1,
            gamma_inh=gamma_inh_t1,
            mu_base=mu_base_t1,
            rng=rng,
        )
        p1_norm = float(np.linalg.norm(p1))
        if p1_norm < 1e-12:
            continue
        p1_u = p1 / p1_norm

        p2 = np.zeros(k2, dtype=np.float64)
        if np.any(in_use2):
            col_n = np.maximum(np.linalg.norm(b_12, axis=0), 1e-12)
            h2 = np.where(in_use2, (p1_u @ b_12) / col_n, 0.0)
            mu_fam2 = np.where(in_use2, 0.25 - float(g_drive_t2) * float(h_bar2), -12.0)
            p2 = c0_scale_invariant_lit_only_ode(
                h2,
                mu_fam2,
                n_steps=n_steps_t2,
                g_drive=g_drive_t2,
                gamma_inh=gamma_inh_t2,
                mu_base=0.0,
                drive_power=1.0,
                rng=rng,
            )
        if not np.any(p2 > 0.0):
            spares = ~in_use2
            if np.any(spares):
                mu_sp = np.where(spares, float(spare_mu), -12.0)
                p2 = c0_scale_invariant_lit_only_ode(
                    zeros_k2,
                    mu_sp,
                    n_steps=n_steps_t2 + 5,
                    g_drive=0.0,
                    gamma_inh=gamma_inh_t2,
                    mu_base=0.0,
                    drive_power=1.0,
                    rng=rng,
                )

        act2 = p2 > 0.0
        if np.any(act2):
            w2 = p2[act2] / (p2[act2] + 0.25)
            b_12[:, act2] = 0.50 * b_12[:, act2] + 0.50 * np.outer(p1_u, w2)
            in_use2 |= act2

    b_sp = np.where(b_12 > float(prune_thresh), b_12, 0.0)
    col_norms = np.linalg.norm(b_sp, axis=0, keepdims=True)
    b_sp = np.where(col_norms > 1e-12, b_sp / np.maximum(col_norms, 1e-12), 0.0)
    active_k2 = int(np.sum(col_norms > 1e-12))
    return np.ascontiguousarray(b_sp, dtype=np.float64), active_k2


def grow_tier2_meta_coupling(
    k_bank: np.ndarray,
    b_12_sparse: np.ndarray | sp.spmatrix,
    composite_episodes: np.ndarray,
    *,
    n_repeats: int = 6,
    noise_std: float = 0.02,
    n_steps_t1: int = 50,
    g_drive_t1: float = 180.0,
    gamma_inh_t1: float = 0.002,
    mu_base_t1: float = -0.4,
    drive_power_t1: float = 4.0,
    n_steps_t2: int = 50,
    g_drive_t2: float = 4.0,
    gamma_inh_t2: float = 0.02,
    mu_base_t2: float = -1.0,
    drive_power_t2: float = 2.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Grow compact Tier-2 cross-organ coupling J_22 (K2 x K2) from raw unsplit composite chords.

    Uses Scaling Law #2 (un-shrunk local saturation p / (p + 0.5)) so every active
    organ's bottom-up current into Tier-2 remains O(1) independent of organ count K.
    Accepts either dense `np.ndarray` or live `scipy.sparse.spmatrix` for `b_12_sparse`.
    Returns `(j_22, mean_tier2_lit)`. ZERO organ splitting, ZERO argmax/sort.
    """
    k_mat = np.asarray(k_bank, dtype=np.float64)
    b_mat: Any = b_12_sparse if sp.issparse(b_12_sparse) else np.asarray(b_12_sparse, dtype=np.float64)
    comps = np.asarray(composite_episodes, dtype=np.float64)
    dim = int(k_mat.shape[1])
    k2 = int(b_mat.shape[1])
    n_ep = int(comps.shape[0])

    j_22 = np.zeros((k2, k2), dtype=np.float64)
    lit_total = 0

    for _ in range(int(n_repeats)):
        for e in range(n_ep):
            xc = np.array(comps[e], dtype=np.float64, copy=True)
            if rng is not None and float(noise_std) > 0.0:
                xc += float(noise_std) * rng.standard_normal(dim)
            xc /= float(np.linalg.norm(xc)) + 1e-12

            p1 = c0_scale_invariant_lit_only_ode(
                k_mat @ xc,
                None,
                n_steps=n_steps_t1,
                g_drive=g_drive_t1,
                gamma_inh=gamma_inh_t1,
                mu_base=mu_base_t1,
                drive_power=drive_power_t1,
                rng=rng,
            )
            p1_sat = p1 / (p1 + 0.5)
            h2 = np.asarray(p1_sat @ b_mat, dtype=np.float64).ravel()
            p2 = c0_scale_invariant_lit_only_ode(
                h2,
                None,
                n_steps=n_steps_t2,
                g_drive=g_drive_t2,
                gamma_inh=gamma_inh_t2,
                mu_base=mu_base_t2,
                drive_power=drive_power_t2,
                rng=rng,
            )
            lit_total += int(np.count_nonzero(p2))
            p2_sat = p2 / (p2 + 0.5)
            j_22 += np.outer(p2_sat, p2_sat)

    np.fill_diagonal(j_22, 0.0)
    j_22 = 0.5 * (j_22 + j_22.T)
    frob = float(np.linalg.norm(j_22, "fro"))
    if frob > 1e-12:
        j_22 /= frob
    mean_lit = float(lit_total / max(int(n_repeats) * n_ep, 1))
    return np.ascontiguousarray(j_22, dtype=np.float64), mean_lit


def tier2_noncircular_meta_weights(
    k_bank: np.ndarray,
    b_12_sparse: np.ndarray | sp.spmatrix,
    composite_episode: np.ndarray,
    *,
    n_steps_t1: int = 50,
    g_drive_t1: float = 180.0,
    gamma_inh_t1: float = 0.002,
    mu_base_t1: float = -0.4,
    drive_power_t1: float = 4.0,
    n_steps_t2: int = 50,
    g_drive_t2: float = 4.0,
    gamma_inh_t2: float = 0.02,
    mu_base_t2: float = -1.0,
    drive_power_t2: float = 2.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compute strictly J_22-independent Tier-2 meta-oscillator assembly weights from a raw chord.

    Eliminates any circularity when comparing Kuramoto R_meta across Coupled J_22,
    isospectral Permuted J_22, and Uncoupled J_22 = 0. ZERO argmax/sort.
    """
    xc = np.asarray(composite_episode, dtype=np.float64)
    xc = xc / (float(np.linalg.norm(xc)) + 1e-12)
    b_mat: Any = b_12_sparse if sp.issparse(b_12_sparse) else np.asarray(b_12_sparse, dtype=np.float64)
    p1 = c0_scale_invariant_lit_only_ode(
        np.asarray(k_bank, dtype=np.float64) @ xc,
        None,
        n_steps=n_steps_t1,
        g_drive=g_drive_t1,
        gamma_inh=gamma_inh_t1,
        mu_base=mu_base_t1,
        drive_power=drive_power_t1,
        rng=rng,
    )
    p1_sat = p1 / (p1 + 0.5)
    h2 = np.asarray(p1_sat @ b_mat, dtype=np.float64).ravel()
    return c0_scale_invariant_lit_only_ode(
        h2,
        None,
        n_steps=n_steps_t2,
        g_drive=g_drive_t2,
        gamma_inh=gamma_inh_t2,
        mu_base=mu_base_t2,
        drive_power=drive_power_t2,
        rng=rng,
    )


def hierarchical_npd_sympathetic_cascade(
    k_bank: np.ndarray,
    b_12_sparse: np.ndarray | sp.spmatrix,
    j_22: np.ndarray,
    partial_cue: np.ndarray,
    *,
    n_steps_cue_t1: int = 40,
    g_cue_t1: float = 16.0,
    gamma_cue_t1: float = 0.15,
    mu_cue_t1: float = -0.4,
    n_steps_cue_t2: int = 50,
    g_cue_t2: float = 4.0,
    gamma_cue_t2: float = 3.0,
    mu_cue_t2: float = -0.5,
    j22_gain: float = 30.0,
    n_steps_symp_t2: int = 50,
    g_symp_t2: float = 8.0,
    gamma_symp_t2: float = 0.02,
    mu_symp_t2: float = -0.8,
    topdown_gain: float = 3.0,
    n_steps_symp_t1: int = 45,
    g_symp_t1: float = 8.0,
    gamma_symp_t1: float = 0.002,
    mu_symp_t1: float = -0.5,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Propagate a single-organ cue up Tier-1 -> Tier-2 -> J_22 -> Tier-2 -> Tier-1 (M = 10,240).

    Strictly continuous-time zero-argmax dynamics using un-shrunk local saturation
    p / (p + 0.5) so all 7 missing organs reawaken simultaneously without 1/sqrt(K)
    attenuation. Accepts dense `np.ndarray` or live `scipy.sparse.spmatrix` for `b_12_sparse`.
    """
    k_mat = np.asarray(k_bank, dtype=np.float64)
    b_mat: Any = b_12_sparse if sp.issparse(b_12_sparse) else np.asarray(b_12_sparse, dtype=np.float64)
    j_mat = np.asarray(j_22, dtype=np.float64)
    cue = np.asarray(partial_cue, dtype=np.float64)
    cue = cue / (float(np.linalg.norm(cue)) + 1e-12)

    # Step 1: Tier-1 direct sensory resonance on partial cue
    p1_cue = c0_scale_invariant_lit_only_ode(
        k_mat @ cue,
        None,
        n_steps=n_steps_cue_t1,
        g_drive=g_cue_t1,
        gamma_inh=gamma_cue_t1,
        mu_base=mu_cue_t1,
        rng=rng,
    )
    p1_csat = p1_cue / (p1_cue + 0.5)

    # Step 2: Bottom-up Tier-1 -> Tier-2 Meta-Oscillator activation
    h2_cue = np.asarray(p1_csat @ b_mat, dtype=np.float64).ravel()
    p2_cue = c0_scale_invariant_lit_only_ode(
        h2_cue,
        None,
        n_steps=n_steps_cue_t2,
        g_drive=g_cue_t2,
        gamma_inh=gamma_cue_t2,
        mu_base=mu_cue_t2,
        drive_power=2.0,
        rng=rng,
    )
    p2_csat = p2_cue / (p2_cue + 0.5)

    # Step 3: Cross-organ sympathetic wave across compact Tier-2 meta-coupling J_22
    d2_symp = (j_mat @ p2_csat) * float(j22_gain)
    p2_symp = c0_scale_invariant_lit_only_ode(
        d2_symp,
        None,
        n_steps=n_steps_symp_t2,
        g_drive=g_symp_t2,
        gamma_inh=gamma_symp_t2,
        mu_base=mu_symp_t2,
        drive_power=2.0,
        rng=rng,
    )
    p2_ssat = p2_symp / (p2_symp + 0.5)

    # Step 4: Top-down un-shrunk sympathetic reawakening across Tier-1 (M = 10,240)
    d1_top = np.asarray(b_mat @ p2_ssat, dtype=np.float64).ravel() * float(topdown_gain)
    p1_symp = c0_scale_invariant_lit_only_ode(
        d1_top,
        None,
        n_steps=n_steps_symp_t1,
        g_drive=g_symp_t1,
        gamma_inh=gamma_symp_t1,
        mu_base=mu_symp_t1,
        drive_power=2.0,
        rng=rng,
    )

    y_direct = np.ascontiguousarray(p1_cue @ k_mat, dtype=np.float64)
    y_symp = np.ascontiguousarray(p1_symp @ k_mat, dtype=np.float64)
    return {
        "p1_cue": p1_cue,
        "p2_cue": p2_cue,
        "p2_symp": p2_symp,
        "p1_symp": p1_symp,
        "y_direct": y_direct,
        "y_symp": y_symp,
    }


def sparse_npd_memory_stats(b_12_sparse: np.ndarray | sp.spmatrix, j_22: np.ndarray) -> dict[str, Any]:
    """Compute exact live SciPy CSC RAM footprint of sparse hierarchical NPD vs dense M x M J."""
    b_csc = b_12_sparse.tocsc() if sp.issparse(b_12_sparse) else sp.csc_matrix(b_12_sparse)
    b_csc.eliminate_zeros()
    m, k2 = int(b_csc.shape[0]), int(b_csc.shape[1])
    nnz_b12 = int(b_csc.nnz)
    b12_csc_bytes = int(b_csc.data.nbytes + b_csc.indices.nbytes + b_csc.indptr.nbytes)
    b_csr = b_csc.tocsr()
    b12_csr_bytes = int(b_csr.data.nbytes + b_csr.indices.nbytes + b_csr.indptr.nbytes)
    j22_bytes = int(np.asarray(j_22, dtype=np.float64).nbytes)
    sparse_bytes = b12_csc_bytes + j22_bytes
    dense_bytes = int(m * m * 8)
    density = float(nnz_b12 / max(m * k2, 1))
    compression_ratio = float(dense_bytes / max(sparse_bytes, 1))
    return {
        "m_tier1": m,
        "k2_tier2": k2,
        "nnz_b12": nnz_b12,
        "b12_density": density,
        "b12_csc_bytes": b12_csc_bytes,
        "b12_csr_bytes": b12_csr_bytes,
        "j22_bytes": j22_bytes,
        "dense_j_bytes": dense_bytes,
        "sparse_npd_bytes": sparse_bytes,
        "memory_compression_ratio": compression_ratio,
    }
