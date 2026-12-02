"""
zero_nn.continual_thought_and_sleep — Continual Free-Running Inner Monologue,
Zero-Argmax Physical Voluntary Mouth Gate, Pure-NumPy Sparse CSC Tier-2 NPD
Sleep Replay & Direct `FoldCoreArchive` (Protocol 5 / Organ 12) Sleep
Consolidation (`zero_nn v0.16.0`).

Core scientific principle:
  "No AI, No Neural Networks, All Physics / Math / Geometry."

Strict Runtime Purity (aligned with Foundation `d437_body.py` & FoldCoreArchive v0.2.2):
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL libraries, ZERO `pickle`,
    ZERO bare `assert` statements).
  - ALL 12 physical functions listed in `PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS`
    are strictly AST-audited for literal ZERO `argmax`, `argmin`, `argsort`,
    `argpartition`, `partition`, `sorted`, `.sort`, or `max/min(..., key=...)`.
  - Docks strictly onto unmodified read-only `Foundation` Stage S6 `LivingMindS6Body`
    (`d437_body.py`) and unmodified read-only `coherence-compression` `FoldCoreArchive`
    (`v0.2.2` `LivingMindArchiveAdapter`, Protocol 5 / Organ 12) — zero duplicate archives.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS",
    "PureNumPyCSC",
    "c0_lit_only_pure_np",
    "step_free_running_inner_monologue",
    "run_continual_inner_monologue",
    "compute_physical_speech_certainty_drive",
    "voluntary_mouth_gate_ode",
    "evolve_pure_np_tier1_bank",
    "recruit_pure_np_csc_tier2_bridges",
    "sleep_replay_bind_tier2_j22",
    "sleep_tier2_noncircular_meta_weights",
    "sleep_npd_cross_day_reawakening",
    "kuramoto_meta_sync_pure_np",
    "run_sleep_consolidation_cycle",
    "pure_np_sparse_memory_stats",
    "exact_binary_auroc",
]

PHYSICAL_THOUGHT_SLEEP_ZERO_ARGMAX_FUNCTIONS: tuple[str, ...] = (
    "c0_lit_only_pure_np",
    "step_free_running_inner_monologue",
    "run_continual_inner_monologue",
    "compute_physical_speech_certainty_drive",
    "voluntary_mouth_gate_ode",
    "evolve_pure_np_tier1_bank",
    "recruit_pure_np_csc_tier2_bridges",
    "sleep_replay_bind_tier2_j22",
    "sleep_tier2_noncircular_meta_weights",
    "sleep_npd_cross_day_reawakening",
    "kuramoto_meta_sync_pure_np",
    "run_sleep_consolidation_cycle",
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _unit_vec_np(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(arr))
    return arr / n if n > eps else np.zeros_like(arr)


def _perturb_geodesic_np(
    v: np.ndarray,
    angle_deg: float,
    rng: np.random.Generator | None,
) -> np.ndarray:
    u = _unit_vec_np(v)
    if rng is None or float(angle_deg) <= 0.0 or float(np.linalg.norm(u)) < 1e-12:
        return u
    z = rng.standard_normal(u.shape[0])
    z = z - float(np.dot(z, u)) * u
    zn = float(np.linalg.norm(z))
    if zn < 1e-12:
        return u
    z /= zn
    rad = np.deg2rad(float(angle_deg))
    return np.cos(rad) * u + np.sin(rad) * z


def _so_plane_rotate_self_state(
    self_state: np.ndarray,
    angle_rad: float,
    plane_pair: tuple[int, int] = (0, 1),
) -> np.ndarray:
    """Apply an exact isometric SO(d_self) Givens plane rotation to the reflexive self-loop state."""
    s = np.array(self_state, dtype=np.float64, copy=True).ravel()
    d = s.shape[0]
    i, j = int(plane_pair[0]) % d, int(plane_pair[1]) % d
    if i == j:
        return s
    c = float(np.cos(angle_rad))
    sn = float(np.sin(angle_rad))
    si, sj = float(s[i]), float(s[j])
    s[i] = c * si - sn * sj
    s[j] = sn * si + c * sj
    return s


# =============================================================================
# 1. PURE-NUMPY ZERO-SCIPY SPARSE CSC BRIDGE (PI / RUST ABI READY)
# =============================================================================


class PureNumPyCSC:
    """Strictly zero-`scipy`, zero-`argmax`/sort Compressed Sparse Column matrix.

    Stores nonzeros column-by-column using `float64` `data` and `int32` `indices`/`indptr`,
    achieving exact byte-level parity with SciPy CSC and O(nnz) vectorized matvec/rmatvec
    on pure NumPy for Raspberry Pi / Rust-ABI compatibility.
    """

    def __init__(self, dense: np.ndarray) -> None:
        mat = np.asarray(dense, dtype=np.float64)
        _require(mat.ndim == 2, f"PureNumPyCSC expects 2D array, got shape {mat.shape}")
        self.shape: tuple[int, int] = (int(mat.shape[0]), int(mat.shape[1]))
        # Scanning mat.T via np.nonzero visits columns in ascending order, rows ascending within each col
        cols, rows = np.nonzero(mat.T)
        self.indices: np.ndarray = np.ascontiguousarray(rows, dtype=np.int32)
        self.data: np.ndarray = np.ascontiguousarray(mat[rows, cols], dtype=np.float64)
        counts = np.bincount(cols, minlength=self.shape[1]).astype(np.int32)
        self.indptr: np.ndarray = np.zeros(self.shape[1] + 1, dtype=np.int32)
        np.cumsum(counts, out=self.indptr[1:])
        self.nnz: int = int(self.data.size)

    def nbytes(self) -> int:
        return int(self.data.nbytes + self.indices.nbytes + self.indptr.nbytes)

    def density(self) -> float:
        total = self.shape[0] * self.shape[1]
        return float(self.nnz / max(total, 1))

    def rmatvec(self, x: np.ndarray) -> np.ndarray:
        """Compute `x @ B` (shape `(K2,)`) in O(nnz) pure NumPy via per-column `add.reduceat` (zero cross-column cancellation)."""
        xv = np.asarray(x, dtype=np.float64).ravel()
        _require(xv.shape[0] == self.shape[0], f"rmatvec dim mismatch: {xv.shape[0]} vs {self.shape[0]}")
        out = np.zeros(self.shape[1], dtype=np.float64)
        if self.nnz == 0:
            return out
        prods = xv[self.indices] * self.data
        non_empty = self.indptr[:-1] < self.indptr[1:]
        if np.any(non_empty):
            out[non_empty] = np.add.reduceat(prods, self.indptr[:-1][non_empty])
        return out

    def matvec(self, y: np.ndarray) -> np.ndarray:
        """Compute `B @ y` (shape `(M,)`) in O(nnz) pure NumPy with zero Python loops."""
        yv = np.asarray(y, dtype=np.float64).ravel()
        _require(yv.shape[0] == self.shape[1], f"matvec dim mismatch: {yv.shape[0]} vs {self.shape[1]}")
        out = np.zeros(self.shape[0], dtype=np.float64)
        if self.nnz == 0:
            return out
        col_lens = self.indptr[1:] - self.indptr[:-1]
        y_rep = np.repeat(yv, col_lens)
        np.add.at(out, self.indices, self.data * y_rep)
        return out


# =============================================================================
# 2. SCALE-INVARIANT LIT-ONLY CONTINUOUS-TIME ODE (ZERO SCIPY / ZERO ARGMAX)
# =============================================================================


def c0_lit_only_pure_np(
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
    """Scale-invariant lit-only Stuart-Landau lateral-inhibition ODE (pure NumPy, zero argmax)."""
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


# =============================================================================
# 3. FAMILY 1: CONTINUAL FREE-RUNNING INNER MONOLOGUE & REFLEXIVE SELF-LOOP
# =============================================================================


def step_free_running_inner_monologue(
    body: Any,
    z_current: np.ndarray,
    self_state: np.ndarray,
    *,
    internal_jitter_deg: float = 8.0,
    familiarity_gate: bool = True,
    adaptive_settle: bool = False,
    step_index: int = 0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Execute one autonomous free-running inner-monologue tick with ZERO external input.

    Queries `body.query_recall` (read-only on stored memory traces; zero `I_outer` mutation)
    using the previous internal thought state `z_current` perturbed by natural internal
    thermal jitter, and updates the isometric `SO(d_self)` reflexive self-loop vector
    from the scalar resonant observables `(n_lit, lit_power_sum, cos(z_next, z_current))`.
    """
    z_in = _perturb_geodesic_np(z_current, float(internal_jitter_deg), rng) if step_index > 0 else _unit_vec_np(z_current)
    out = body.query_recall(
        z_in,
        familiarity_gate=bool(familiarity_gate),
        adaptive_settle=bool(adaptive_settle),
    )
    y_raw = np.asarray(out["y_out"], dtype=np.float64).ravel()
    y_norm = float(np.linalg.norm(y_raw))
    n_lit = int(out["n_lit"])
    p_sum = float(out["lit_power_sum"])
    t_stop = int(out["t_stop"])

    z_next = (y_raw / y_norm) if y_norm > 1e-12 else np.zeros_like(z_in)
    step_cos = float(np.dot(z_next, _unit_vec_np(z_current))) if y_norm > 1e-12 else 0.0

    # Isometric SO(d_self) reflexive self-loop rotation on overlapping cyclic Givens planes
    # (p0, p0+1) so every active step couples non-trivially and populates all d_self coordinates
    d_s = int(np.asarray(self_state).ravel().shape[0])
    p0 = int(step_index) % max(d_s, 2)
    p1 = (p0 + 1) % max(d_s, 2)
    theta_self = 0.25 * (p_sum / (p_sum + 0.5)) * (1.0 if n_lit == 1 else 0.0) + 0.10 * step_cos
    self_next = _so_plane_rotate_self_state(self_state, theta_self, (p0, p1))

    metrics = {
        "n_lit": n_lit,
        "lit_power_sum": p_sum,
        "t_stop": t_stop,
        "y_norm": y_norm,
        "step_cos": step_cos,
        "self_norm": float(np.linalg.norm(self_next)),
        "is_active_thought": bool(n_lit == 1 and y_norm > 1e-12),
    }
    return z_next, self_next, metrics


def run_continual_inner_monologue(
    body: Any,
    seed_cue: np.ndarray,
    *,
    n_free_steps: int = 15,
    internal_jitter_deg: float = 8.0,
    self_dim: int = 12,
    familiarity_gate: bool = True,
    adaptive_settle: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Run an autonomous multi-step inner-monologue stream with ZERO external input after `seed_cue`.

    Verifies exact `0.0` drift on `body`'s protected `I_outer` slow memory registers across
    the entire continual thought stream. Strictly zero `argmax`/sort.
    """
    om = body.outer_mask
    k_o0 = body.K[om].copy()
    v_o0 = body.V[om].copy()
    tk_o0 = body.T_key[om].copy()
    tv_o0 = body.T_val[om].copy()

    z_cur = _unit_vec_np(seed_cue)
    d_s = max(int(self_dim), 1)
    self_cur = np.full(d_s, 1.0 / np.sqrt(float(d_s)), dtype=np.float64)

    traj = np.zeros((int(n_free_steps), z_cur.shape[0]), dtype=np.float64)
    self_traj = np.zeros((int(n_free_steps), int(self_dim)), dtype=np.float64)
    step_metrics: list[dict[str, Any]] = []

    for step in range(int(n_free_steps)):
        if float(np.linalg.norm(z_cur)) < 1e-12:
            # Thought halted cleanly in silence (0-lit abstention) — do not fabricate noise
            traj[step] = 0.0
            self_traj[step] = self_cur
            step_metrics.append(
                {
                    "n_lit": 0,
                    "lit_power_sum": 0.0,
                    "t_stop": 0,
                    "y_norm": 0.0,
                    "step_cos": 0.0,
                    "self_norm": float(np.linalg.norm(self_cur)),
                    "is_active_thought": False,
                }
            )
            continue
        z_cur, self_cur, m = step_free_running_inner_monologue(
            body,
            z_cur,
            self_cur,
            internal_jitter_deg=internal_jitter_deg,
            familiarity_gate=familiarity_gate,
            adaptive_settle=adaptive_settle,
            step_index=step,
            rng=rng,
        )
        traj[step] = z_cur
        self_traj[step] = self_cur
        step_metrics.append(m)

    if int(np.sum(om)) > 0:
        max_outer_drift = max(
            float(np.max(np.abs(body.K[om] - k_o0))),
            float(np.max(np.abs(body.V[om] - v_o0))),
            float(np.max(np.abs(body.T_key[om] - tk_o0))),
            float(np.max(np.abs(body.T_val[om] - tv_o0))),
        )
    else:
        max_outer_drift = 0.0

    max_self_norm_err = float(np.max(np.abs(np.linalg.norm(self_traj, axis=1) - 1.0))) if int(n_free_steps) > 0 else 0.0
    n_1lit_steps = sum(1 for m in step_metrics if m["n_lit"] == 1)
    n_0lit_steps = sum(1 for m in step_metrics if m["n_lit"] == 0)
    return {
        "trajectory": traj,
        "self_trajectory": self_traj,
        "step_metrics": step_metrics,
        "n_1lit_steps": int(n_1lit_steps),
        "n_0lit_steps": int(n_0lit_steps),
        "max_outer_drift": float(max_outer_drift),
        "max_self_norm_err": float(max_self_norm_err),
    }


# =============================================================================
# 4. FAMILY 2: ZERO-ARGMAX PHYSICAL VOLUNTARY MOUTH GATE
# =============================================================================


def compute_physical_speech_certainty_drive(
    n_lit: int,
    lit_power_sum: float,
    t_stop: int,
    *,
    t_ref: float = 90.0,
    power_half: float = 0.5,
    speed_cap: float = 1.5,
) -> float:
    """Compute strictly label-free physical speech-gate certainty drive (zero argmax).

    Combines single-attractor crystallization (`n_lit == 1`), locally saturated resonant
    power `p / (p + power_half)`, and Wave 16-A settling-speed sharpness (`t_ref / t_stop`).
    """
    is_1lit = 1.0 if int(n_lit) == 1 else 0.0
    p_pos = max(0.0, float(lit_power_sum))
    p_sat = p_pos / (p_pos + float(power_half))
    speed = min(float(t_ref) / max(float(t_stop), 20.0), float(speed_cap))
    return float(is_1lit * p_sat * speed)


def voluntary_mouth_gate_ode(
    certainty_drive: float,
    fatigue: float = 0.0,
    *,
    mu_gate: float = -0.35,
    g_gate: float = 1.60,
    fatigue_weight: float = 0.05,
    theta_speak: float = 0.25,
    n_steps: int = 35,
    dt: float = 0.06,
    init_amp: float = 0.05,
    noise_std: float = 0.002,
    amp_max: float = 3.0,
    rng: np.random.Generator | None = None,
) -> tuple[bool, float]:
    """Continuous-time Stuart-Landau Voluntary Speech Gate oscillator (zero argmax).

    Integrates:
        dr_mouth / dt = (mu_gate - fatigue_weight * fatigue + g_gate * certainty_drive - r_mouth^2) * r_mouth
    When `r_mouth^2 < theta_speak`, the Mouth stays CLOSED (thought remains strictly internal);
    when `r_mouth^2 >= theta_speak`, the Mouth OPENS to speak aloud via Organ 4.
    """
    r = float(init_amp)
    if rng is not None and float(noise_std) > 0.0:
        r += float(noise_std) * float(rng.standard_normal())
    r = max(r, 1e-4)

    a = float(mu_gate) - float(fatigue_weight) * float(fatigue) + float(g_gate) * max(0.0, float(certainty_drive))
    step_dt = float(dt)
    a_max = float(amp_max)
    for _ in range(int(n_steps)):
        r += step_dt * (a - r * r) * r
        if r < 1e-5:
            r = 1e-5
        elif r > a_max:
            r = a_max
    p_gate = r * r
    return (p_gate >= float(theta_speak)), float(p_gate)


# =============================================================================
# 5. FAMILY 3: PURE-NUMPY SPARSE TIER-2 NPD SLEEP REPLAY & FOLDCORE CONSOLIDATION
# =============================================================================


def evolve_pure_np_tier1_bank(
    k_init: np.ndarray,
    events: np.ndarray,
    *,
    eta_hebb: float = 0.50,
    fatigue_decay: float = 0.999,
    fatigue_gain: float = 0.35,
    fatigue_strength: float = 2.5,
    n_steps: int = 35,
    dt: float = 0.05,
    g_drive: float = 16.0,
    gamma_inh: float = 0.06,
    mu_base: float = -0.4,
    theta_lit: float = 0.25,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Specialize Tier-1 blank oscillators via pure-NumPy lit-only resonant plasticity (zero argmax)."""
    k_bank = np.array(k_init, dtype=np.float64, copy=True)
    k_bank /= np.maximum(np.linalg.norm(k_bank, axis=1, keepdims=True), 1e-12)
    m = k_bank.shape[0]
    fatigue = np.zeros(m, dtype=np.float64)
    evs = np.asarray(events, dtype=np.float64)
    lit_total = 0

    for t in range(evs.shape[0]):
        v = _unit_vec_np(evs[t])
        if float(np.linalg.norm(v)) < 1e-12:
            continue
        h1 = k_bank @ v
        p1 = c0_lit_only_pure_np(
            h1,
            -float(fatigue_strength) * fatigue,
            n_steps=n_steps,
            dt=dt,
            g_drive=g_drive,
            gamma_inh=gamma_inh,
            mu_base=mu_base,
            theta_lit=theta_lit,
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

    return np.ascontiguousarray(k_bank, dtype=np.float64), fatigue, float(lit_total / max(evs.shape[0], 1))


def recruit_pure_np_csc_tier2_bridges(
    k_bank: np.ndarray,
    local_events: np.ndarray,
    *,
    k2_slots: int = 128,
    h_bar2: float = 0.55,
    prune_thresh: float = 5e-3,
    n_steps_t1: int = 40,
    g_drive_t1: float = 16.0,
    gamma_inh_t1: float = 0.12,
    mu_base_t1: float = -0.4,
    n_steps_t2: int = 45,
    g_drive_t2: float = 10.0,
    gamma_inh_t2: float = 4.0,
    spare_mu: float = 1.2,
    rng: np.random.Generator | None = None,
) -> tuple[PureNumPyCSC, int]:
    """Recruit sparse Tier-1 -> Tier-2 NPD bridges directly into a live `PureNumPyCSC` (zero scipy, zero argmax)."""
    k_mat = np.asarray(k_bank, dtype=np.float64)
    evs = np.asarray(local_events, dtype=np.float64)
    m = int(k_mat.shape[0])
    k2 = int(k2_slots)

    b_dense = np.zeros((m, k2), dtype=np.float64)
    in_use2 = np.zeros(k2, dtype=bool)
    zeros_k2 = np.zeros(k2, dtype=np.float64)

    for t in range(evs.shape[0]):
        v = _unit_vec_np(evs[t])
        if float(np.linalg.norm(v)) < 1e-12:
            continue
        p1 = c0_lit_only_pure_np(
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
            col_n = np.maximum(np.linalg.norm(b_dense, axis=0), 1e-12)
            h2 = np.where(in_use2, (p1_u @ b_dense) / col_n, 0.0)
            mu_fam2 = np.where(in_use2, 0.25 - float(g_drive_t2) * float(h_bar2), -12.0)
            p2 = c0_lit_only_pure_np(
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
                p2 = c0_lit_only_pure_np(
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
            b_dense[:, act2] = 0.50 * b_dense[:, act2] + 0.50 * np.outer(p1_u, w2)
            in_use2 |= act2

    b_pruned = np.where(b_dense > float(prune_thresh), b_dense, 0.0)
    col_norms = np.linalg.norm(b_pruned, axis=0, keepdims=True)
    b_pruned = np.where(col_norms > 1e-12, b_pruned / np.maximum(col_norms, 1e-12), 0.0)
    active_k2 = int(np.sum(col_norms > 1e-12))
    b_csc = PureNumPyCSC(b_pruned)
    return b_csc, active_k2


def sleep_replay_bind_tier2_j22(
    k_bank: np.ndarray,
    b_csc: PureNumPyCSC,
    composite_chords: np.ndarray,
    *,
    n_repeats: int = 6,
    noise_std: float = 0.02,
    n_steps_t1: int = 45,
    g_drive_t1: float = 45.0,
    gamma_inh_t1: float = 0.008,
    mu_base_t1: float = -0.4,
    drive_power_t1: float = 4.0,
    n_steps_t2: int = 45,
    g_drive_t2: float = 5.0,
    gamma_inh_t2: float = 0.04,
    mu_base_t2: float = -0.8,
    drive_power_t2: float = 2.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Bind raw unsplit cross-day replay chords into compact symmetric `J_22` (pure NumPy, zero argmax)."""
    k_mat = np.asarray(k_bank, dtype=np.float64)
    comps = np.asarray(composite_chords, dtype=np.float64)
    dim = int(k_mat.shape[1])
    k2 = int(b_csc.shape[1])
    n_ep = int(comps.shape[0])

    j_22 = np.zeros((k2, k2), dtype=np.float64)
    lit_total = 0

    for _ in range(int(n_repeats)):
        for e in range(n_ep):
            xc = np.array(comps[e], dtype=np.float64, copy=True)
            if rng is not None and float(noise_std) > 0.0:
                xc += float(noise_std) * rng.standard_normal(dim)
            xc = _unit_vec_np(xc)
            p1 = c0_lit_only_pure_np(
                k_mat @ xc,
                None,
                n_steps=n_steps_t1,
                g_drive=g_drive_t1,
                gamma_inh=gamma_inh_t1,
                mu_base=mu_base_t1,
                drive_power=drive_power_t1,
                rng=rng,
            )
            h2 = b_csc.rmatvec(p1 / (p1 + 0.5))
            p2 = c0_lit_only_pure_np(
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
    return np.ascontiguousarray(j_22, dtype=np.float64), float(lit_total / max(int(n_repeats) * n_ep, 1))


def sleep_tier2_noncircular_meta_weights(
    k_bank: np.ndarray,
    b_csc: PureNumPyCSC,
    composite_chord: np.ndarray,
    *,
    n_steps_t1: int = 45,
    g_drive_t1: float = 45.0,
    gamma_inh_t1: float = 0.008,
    mu_base_t1: float = -0.4,
    drive_power_t1: float = 4.0,
    n_steps_t2: int = 45,
    g_drive_t2: float = 5.0,
    gamma_inh_t2: float = 0.04,
    mu_base_t2: float = -0.8,
    drive_power_t2: float = 2.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compute strictly `J_22`-independent Tier-2 meta-oscillator assembly weights (zero argmax)."""
    xc = _unit_vec_np(composite_chord)
    p1 = c0_lit_only_pure_np(
        np.asarray(k_bank, dtype=np.float64) @ xc,
        None,
        n_steps=n_steps_t1,
        g_drive=g_drive_t1,
        gamma_inh=gamma_inh_t1,
        mu_base=mu_base_t1,
        drive_power=drive_power_t1,
        rng=rng,
    )
    h2 = b_csc.rmatvec(p1 / (p1 + 0.5))
    return c0_lit_only_pure_np(
        h2,
        None,
        n_steps=n_steps_t2,
        g_drive=g_drive_t2,
        gamma_inh=gamma_inh_t2,
        mu_base=mu_base_t2,
        drive_power=drive_power_t2,
        rng=rng,
    )


def sleep_npd_cross_day_reawakening(
    k_bank: np.ndarray,
    b_csc: PureNumPyCSC,
    j_22: np.ndarray,
    waking_cue: np.ndarray,
    *,
    n_steps_cue_t1: int = 40,
    g_cue_t1: float = 16.0,
    gamma_cue_t1: float = 0.12,
    mu_cue_t1: float = -0.4,
    n_steps_cue_t2: int = 45,
    g_cue_t2: float = 4.0,
    gamma_cue_t2: float = 3.0,
    mu_cue_t2: float = -0.5,
    j22_gain: float = 24.0,
    n_steps_symp_t2: int = 45,
    g_symp_t2: float = 8.0,
    gamma_symp_t2: float = 0.04,
    mu_symp_t2: float = -0.8,
    topdown_gain: float = 3.0,
    n_steps_symp_t1: int = 45,
    g_symp_t1: float = 8.0,
    gamma_symp_t1: float = 0.02,
    mu_symp_t1: float = -0.5,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Zero-oracle raw unsplit cross-day sympathetic cascade (pure NumPy, zero scipy, zero argmax).

    Propagates a waking Day-N cue up Tier-1 -> PureNumPyCSC `B_12` -> zero-diagonal `J_22`
    -> `B_12` -> reconstructed raw Day-1 cue `q_cold_reawakened`, ready to pass directly
    into `FoldCoreArchive` (`LivingMindArchiveAdapter.query_two_tier_recall`) without any
    oracle subspace splitting!
    """
    k_mat = np.asarray(k_bank, dtype=np.float64)
    j_mat = np.asarray(j_22, dtype=np.float64)
    cue = _unit_vec_np(waking_cue)

    p1_cue = c0_lit_only_pure_np(
        k_mat @ cue,
        None,
        n_steps=n_steps_cue_t1,
        g_drive=g_cue_t1,
        gamma_inh=gamma_cue_t1,
        mu_base=mu_cue_t1,
        rng=rng,
    )
    h2_cue = b_csc.rmatvec(p1_cue / (p1_cue + 0.5))
    p2_cue = c0_lit_only_pure_np(
        h2_cue,
        None,
        n_steps=n_steps_cue_t2,
        g_drive=g_cue_t2,
        gamma_inh=gamma_cue_t2,
        mu_base=mu_cue_t2,
        drive_power=2.0,
        rng=rng,
    )
    d2_symp = (j_mat @ (p2_cue / (p2_cue + 0.5))) * float(j22_gain)
    p2_symp = c0_lit_only_pure_np(
        d2_symp,
        None,
        n_steps=n_steps_symp_t2,
        g_drive=g_symp_t2,
        gamma_inh=gamma_symp_t2,
        mu_base=mu_symp_t2,
        drive_power=2.0,
        rng=rng,
    )
    d1_top = b_csc.matvec(p2_symp / (p2_symp + 0.5)) * float(topdown_gain)
    p1_symp = c0_lit_only_pure_np(
        d1_top,
        None,
        n_steps=n_steps_symp_t1,
        g_drive=g_symp_t1,
        gamma_inh=gamma_symp_t1,
        mu_base=mu_symp_t1,
        drive_power=2.0,
        rng=rng,
    )
    q_cold = _unit_vec_np(p1_symp @ k_mat)
    y_direct = _unit_vec_np(p1_cue @ k_mat)
    return {
        "p1_cue": p1_cue,
        "p2_cue": p2_cue,
        "p2_symp": p2_symp,
        "p1_symp": p1_symp,
        "y_direct": y_direct,
        "q_cold_reawakened": q_cold,
    }


def kuramoto_meta_sync_pure_np(
    j_coup: np.ndarray,
    weights: np.ndarray,
    *,
    n_steps: int = 60,
    dt: float = 0.05,
    k_sync: float = 18.0,
    omega_std: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray]:
    """Pure-NumPy continuous-time Kuramoto meta-oscillator synchronization (zero scipy, zero argmax)."""
    j_mat = np.asarray(j_coup, dtype=np.float64)
    w_raw = np.maximum(0.0, np.asarray(weights, dtype=np.float64).ravel())
    m = int(j_mat.shape[0])
    w_sum = float(np.sum(w_raw))
    w_norm = (w_raw / w_sum) if w_sum > 1e-12 else np.full(m, 1.0 / float(max(m, 1)), dtype=np.float64)

    r_use = rng if rng is not None else np.random.default_rng(0)
    theta = r_use.uniform(-np.pi, np.pi, size=m)
    omega = float(omega_std) * r_use.standard_normal(m)
    step_dt = float(dt)
    k_eff = float(k_sync)

    for _ in range(int(n_steps)):
        z_c = np.exp(1j * theta)
        coupling = np.imag((j_mat @ z_c) * np.conj(z_c))
        theta = theta + step_dt * (omega + k_eff * coupling)

    r_meta = float(np.abs(np.sum(w_norm * np.exp(1j * theta))))
    return r_meta, np.ascontiguousarray(theta, dtype=np.float64)


def run_sleep_consolidation_cycle(
    body: Any,
    adapter: Any,
    day_keys: np.ndarray,
    day_values: np.ndarray,
    *,
    reset_episode_seed: int,
    rng_use: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Execute one Day-Ingest + Night-Sleep Consolidation cycle directly on `FoldCoreArchive`.

    1. Streams waking Day episodes through `LivingMindArchiveAdapter.ingest_fact` into the hot
       `LivingMindS6Body` and folds complete cold pages into unmodified `FoldCoreArchive` (Organ 12).
    2. Flushes any partial trailing waking buffer into a cold page via `flush_episode_to_cold`.
    3. Performs synaptic homeostatic sleep reset strictly on fast working registers (`[0:M_fast]`),
       leaving slow `I_outer` registers (`outer_mask`) and any docked `MetriplecticGaugeWire`
       bit-exact (`0.0` drift).
    """
    ks = np.asarray(day_keys, dtype=np.float64)
    vs = np.asarray(day_values, dtype=np.float64)
    _require(ks.ndim == 2 and vs.ndim == 2 and ks.shape[0] == vs.shape[0], "day_keys/day_values shape mismatch")

    om = body.outer_mask
    has_outer = int(np.sum(om)) > 0
    if has_outer:
        k_o0 = body.K[om].copy()
        v_o0 = body.V[om].copy()
        tk_o0 = body.T_key[om].copy()
        tv_o0 = body.T_val[om].copy()

    pages_folded = 0
    for i in range(ks.shape[0]):
        desc = adapter.ingest_fact(ks[i], vs[i], learn_in_hot_body=True, rng_use=rng_use)
        if desc is not None:
            pages_folded += 1

    # Flush any remaining buffered waking facts cleanly into Cold FoldCoreArchive
    if hasattr(adapter, "flush_episode_to_cold"):
        desc_tail = adapter.flush_episode_to_cold(clear_hot_working=True, rng_use=rng_use)
        if desc_tail is not None:
            pages_folded += 1

    # Synaptic homeostatic sleep reset strictly on fast working slice `[0:M_fast]` (0.0 I_outer touch)
    m_fast = int(body.M_fast)
    sl_fast = slice(0, m_fast)
    sleep_rng = np.random.default_rng(int(reset_episode_seed))
    birth_dirs = sleep_rng.standard_normal((m_fast, int(body.dim)))
    birth_dirs /= np.maximum(np.linalg.norm(birth_dirs, axis=1, keepdims=True), 1e-12)
    b_norm = float(body.cfg.birth_trace_norm)
    body.T_key[sl_fast] = birth_dirs * b_norm
    body.K[sl_fast] = birth_dirs
    body.T_val[sl_fast] = 0.0
    body.V[sl_fast] = 0.0
    s0 = float(body.cfg.init_amp) / np.sqrt(2.0)
    body.w[sl_fast] = s0 * (sleep_rng.standard_normal(m_fast) + 1j * sleep_rng.standard_normal(m_fast))
    body.h_bar_state = float(body.cfg.h_bar_init)
    body.h_match_ema = float(body.cfg.h_bar_max) + float(body.cfg.h_match_delta_safe)

    if has_outer:
        cycle_outer_drift = max(
            float(np.max(np.abs(body.K[om] - k_o0))),
            float(np.max(np.abs(body.V[om] - v_o0))),
            float(np.max(np.abs(body.T_key[om] - tk_o0))),
            float(np.max(np.abs(body.T_val[om] - tv_o0))),
        )
    else:
        cycle_outer_drift = 0.0

    return {
        "n_facts_ingested": int(ks.shape[0]),
        "pages_folded_this_night": int(pages_folded),
        "total_cold_pages": int(adapter.archive.n_retained_pages),
        "cycle_outer_drift": float(cycle_outer_drift),
        "max_outer_drift_during_paging": float(adapter.max_outer_drift_during_paging),
        "max_wire_live_om_drift_during_paging": float(adapter.max_wire_live_om_drift_during_paging),
    }


# =============================================================================
# 6. EVALUATION & MEMORY ACCOUNTING HELPERS (PURE NUMPY, ZERO SCIPY)
# =============================================================================


def pure_np_sparse_memory_stats(b_csc: PureNumPyCSC, j_22: np.ndarray) -> dict[str, Any]:
    """Exact live RAM accounting for `PureNumPyCSC` `B_12` + compact `J_22` vs dense `M x M` `J`."""
    m, k2 = b_csc.shape
    b12_bytes = b_csc.nbytes()
    j22_bytes = int(np.asarray(j_22, dtype=np.float64).nbytes)
    sparse_bytes = b12_bytes + j22_bytes
    dense_bytes = int(m * m * 8)
    return {
        "m_tier1": int(m),
        "k2_tier2": int(k2),
        "nnz_b12": int(b_csc.nnz),
        "b12_density": float(b_csc.density()),
        "b12_pure_np_csc_bytes": int(b12_bytes),
        "j22_bytes": int(j22_bytes),
        "dense_j_bytes": int(dense_bytes),
        "sparse_npd_bytes": int(sparse_bytes),
        "memory_compression_ratio": float(dense_bytes / max(sparse_bytes, 1)),
    }


def exact_binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact pure-NumPy Mann-Whitney U binary AUROC (zero sklearn, zero scipy)."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    _require(s.shape == y.shape, "scores and labels must share shape")
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)))
