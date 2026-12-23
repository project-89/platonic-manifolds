"""
Living External Hippocampus (`CliffordCLR` Supercritical Bond-Stream Controller)
================================================================================

Pure-physics, zero-neural-network, continuous-time coupled-oscillator bond
controller for streaming world-fact observations behind a FROZEN orthogonal
Procrustes bridge (`R in O(D)`, `0.0` anchor drift, `0` LLM weight updates,
`0` prompt context tokens added).

Core Physical Mechanism:
  Given a mutable relational group of `M` candidate attribute bonds receiving a
  noisy discrete observation stream `obs_t in {0, ..., M-1}` (with no phase
  labels, no reset signals, and no burst flags):
    1. Local alignment coherence trace (exponential membrane):
         c_j(t) = (1 - gamma) * c_j(t-1) + gamma * 1[obs_t == j]
    2. Canonical supercritical CliffordCLR bond ODE (`r_coord = 4.0 > 2`,
       exact pitchfork bifurcation threshold `c_crit = 2 / r_coord = 0.50`):
         k_j <- max(k_j, k_nucleate)  for j == obs_t   (thermal nucleation seed)
         dk_j = eta_clr * (c_j * tanh(k_j) - (2 * k_j) / r_coord)
         k_j <- max(0, k_j + dk_j)    (iterated `n_substeps` per tick)
       - Every subcritical noise/rumor bond (`c_j < 0.50`) decays asymptotically
         toward `0.0` under the discrete Euler update, suppressing the
         `sqrt(p_noise)` Born-amplitude pollution that degrades linear EMA mixtures.
       - The complete seeded supercritical `CliffordCLR` controller (`(c, k)`
         state with observation-triggered nucleation and crystal basin `k* ~ 1.8`)
         exhibits hysteretic resistance against transient 2-tick false-rumor
         bursts that flip `direct_overwrite` and, under ambient noise, hard
         `argmax_ema`.
       - Sustained contradictory evidence (`c_new > 0.50 > c_old`) melts the
         old crystal cleanly across the bifurcation and locks onto the new
         world state repeatedly (`A -> B -> C` and `A -> B -> A`).

All competing baselines (`linear_ema`, `argmax_ema` fed the IDENTICAL `c(t)`,
`direct_overwrite`, `win5_majority`, `ungated_additive`, and `frozen_dK_zero`)
are stepped synchronously on the exact same observation stream for causally
controlled comparison.

Runtime Purity:
  - Pure Python stdlib + NumPy only.
  - ZERO bare `assert` statements (`-IB` == `-IBO` exact parity).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


@dataclass(frozen=True)
class LivingHippocampusConfig:
    """Hyperparameters for supercritical CliffordCLR and matched streaming controls."""

    gamma: float = 0.28           # local coherence relaxation rate (shared identically by CLR, EMA, argmax_EMA)
    r_coord: float = 4.0          # coordination number -> exact pitchfork threshold c_crit = 2 / r_coord = 0.50
    eta_clr: float = 0.85         # CLR Euler step per physical substep
    n_substeps: int = 4           # internal ODE substeps per observation tick
    k_nucleate: float = 0.04      # small thermal nucleation seed on currently observed bond
    k_init: float = 1.915         # crystal fixed point at c=1.0, r_coord=4.0 (tanh(k*)/k* = 0.5)
    win_len: int = 5              # sliding-window majority baseline ring-buffer length
    ungated_decay: float = 0.85   # ungated additive plasticity retention factor
    ungated_gain: float = 0.50    # ungated additive plasticity impulse gain

    def validate(self) -> None:
        _require(0.0 < self.gamma < 1.0, f"gamma must be in (0, 1), got {self.gamma}")
        _require(self.r_coord > 2.0, f"r_coord must be supercritical (> 2.0), got {self.r_coord}")
        _require(0.0 < self.eta_clr <= 1.0, f"eta_clr must be in (0, 1], got {self.eta_clr}")
        _require(self.n_substeps >= 1, f"n_substeps must be >= 1, got {self.n_substeps}")
        _require(0.0 < self.k_nucleate < 0.5, f"k_nucleate out of range: {self.k_nucleate}")
        _require(self.k_init > 0.0, f"k_init must be > 0, got {self.k_init}")
        _require(self.win_len >= 3 and self.win_len % 2 == 1, f"win_len must be odd >= 3, got {self.win_len}")


CONTROLLER_NAMES: Tuple[str, ...] = (
    "living_clr",
    "linear_ema",
    "argmax_ema",
    "direct_overwrite",
    "win5_majority",
    "ungated_additive",
    "frozen_dK_zero",
)


def solve_clr_crystal_fixed_point(c_val: float, r_coord: float) -> float:
    """Return exact nonnegative fixed point k* >= 0 of c * tanh(k) = 2*k / r_coord."""
    _require(r_coord > 0.0 and c_val >= 0.0, "Invalid parameters for CLR fixed point")
    c_crit = 2.0 / r_coord
    if c_val <= c_crit:
        return 0.0
    lo, hi = 1e-9, max(2.0, c_val * r_coord)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if c_val * math.tanh(mid) > (2.0 * mid) / r_coord:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class HippocampusControllerSuite:
    """
    Synchronous lock-step container advancing `living_clr` and all 6 matched
    streaming baselines on an identical `M`-candidate discrete observation stream.
    """

    def __init__(self, n_candidates: int, init_idx: int, cfg: LivingHippocampusConfig) -> None:
        cfg.validate()
        _require(n_candidates >= 3, f"Need >= 3 candidates, got {n_candidates}")
        _require(0 <= init_idx < n_candidates, f"init_idx={init_idx} out of range [0, {n_candidates})")
        self.n_candidates = int(n_candidates)
        self.init_idx = int(init_idx)
        self.cfg = cfg

        self.c = np.zeros(self.n_candidates, dtype=np.float64)
        self.c[self.init_idx] = 1.0

        self.k_clr = np.zeros(self.n_candidates, dtype=np.float64)
        self.k_clr[self.init_idx] = float(cfg.k_init)

        self.k_ungated = np.zeros(self.n_candidates, dtype=np.float64)
        self.k_ungated[self.init_idx] = 1.0

        self.win_buf: List[int] = [self.init_idx] * int(cfg.win_len)
        self.win_prev_choice: int = self.init_idx
        self.last_obs: int = self.init_idx
        self.total_dk_clr: float = 0.0
        self.step_count: int = 0

    def step(self, obs_idx: int) -> Dict[str, np.ndarray]:
        """Advance all 7 controllers by one unannounced observation `obs_idx`."""
        _require(0 <= obs_idx < self.n_candidates, f"obs_idx={obs_idx} out of range")
        cfg = self.cfg
        x = np.zeros(self.n_candidates, dtype=np.float64)
        x[obs_idx] = 1.0
        self.last_obs = int(obs_idx)
        self.step_count += 1

        # Shared local coherence trace (IDENTICAL input to living_clr, linear_ema, argmax_ema!)
        self.c = (1.0 - cfg.gamma) * self.c + cfg.gamma * x
        c_sum = float(np.sum(self.c))
        w_ema = self.c / max(c_sum, 1e-12)

        # 1) Supercritical CliffordCLR (canonical ODE on shared c)
        k_prev = self.k_clr.copy()
        if self.k_clr[obs_idx] < cfg.k_nucleate:
            self.k_clr[obs_idx] = float(cfg.k_nucleate)
        for _ in range(cfg.n_substeps):
            dk = cfg.eta_clr * (self.c * np.tanh(self.k_clr) - (2.0 * self.k_clr) / cfg.r_coord)
            self.k_clr = np.maximum(0.0, self.k_clr + dk)
        self.total_dk_clr += float(np.linalg.norm(self.k_clr - k_prev))
        k_sum = float(np.sum(self.k_clr))
        if k_sum > 1e-9:
            w_clr = self.k_clr / k_sum
        else:
            w_clr = w_ema.copy()

        # 2) Matched-timescale hard argmax on identical c(t)
        w_argmax_ema = np.zeros(self.n_candidates, dtype=np.float64)
        w_argmax_ema[int(np.argmax(self.c))] = 1.0

        # 3) Instant direct overwrite (the ZN-H2 Test 2 baseline)
        w_direct = x.copy()

        # 4) Discrete ring-buffer sliding-window majority vote (W = win_len)
        #    Uses strong incumbent-preserving tie-breaking (strictest non-strawman rule).
        self.win_buf.append(int(obs_idx))
        self.win_buf = self.win_buf[-cfg.win_len :]
        counts = np.bincount(self.win_buf, minlength=self.n_candidates)
        max_c = int(np.max(counts))
        if int(counts[self.win_prev_choice]) == max_c:
            win_choice = self.win_prev_choice
        else:
            win_choice = int(np.argmax(counts))
        self.win_prev_choice = win_choice
        w_win = np.zeros(self.n_candidates, dtype=np.float64)
        w_win[win_choice] = 1.0

        # 5) Ungated additive plasticity (no pitchfork threshold / no saturation)
        self.k_ungated = cfg.ungated_decay * self.k_ungated + cfg.ungated_gain * x
        w_ungated = self.k_ungated / max(float(np.sum(self.k_ungated)), 1e-12)

        # 6) Frozen baseline (dK/dt = 0)
        w_frozen = np.zeros(self.n_candidates, dtype=np.float64)
        w_frozen[self.init_idx] = 1.0

        return {
            "living_clr": w_clr,
            "linear_ema": w_ema,
            "argmax_ema": w_argmax_ema,
            "direct_overwrite": w_direct,
            "win5_majority": w_win,
            "ungated_additive": w_ungated,
            "frozen_dK_zero": w_frozen,
        }


def generate_three_phase_noisy_stream(
    n_candidates: int,
    phase_values: Tuple[int, int, int],
    rng: np.random.Generator,
    phase_len: int = 20,
    ambient_noise_prob: float = 0.15,
    burst_len: int = 2,
) -> Dict[str, object]:
    """
    Generate an unannounced 3-phase discrete observation stream (`3 * phase_len`
    ticks) with ambient distractor noise plus one randomized coherent
    `burst_len`-tick false-rumor burst inside each phase.

    Controllers receive ONLY `obs_seq`; `true_seq`, `burst_end_ticks`, and
    `burst_rumor_vals` are held strictly by the external evaluator.
    """
    _require(n_candidates >= 4, f"Need >= 4 candidates for clean rumor distractors, got {n_candidates}")
    _require(phase_len >= 16, f"phase_len must be >= 16, got {phase_len}")
    _require(0.0 <= ambient_noise_prob < 0.4, f"ambient_noise_prob out of range: {ambient_noise_prob}")
    _require(burst_len >= 1 and burst_len <= 3, f"burst_len must be in [1, 3], got {burst_len}")

    p0, p1, p2 = int(phase_values[0]), int(phase_values[1]), int(phase_values[2])
    _require(p0 != p1 and p1 != p2, f"Adjacent phases must actually reverse: {phase_values}")

    true_seq: List[int] = [p0] * phase_len + [p1] * phase_len + [p2] * phase_len
    total_len = 3 * phase_len

    # Randomized burst start inside each phase (strictly away from phase boundary & steady probe tick)
    # Phase k spans [k*L, (k+1)*L - 1]; place burst in [k*L + 8, k*L + 13], steady probe at k*L + 18.
    burst_starts: List[int] = []
    burst_ends: List[int] = []
    burst_rumors: List[int] = []
    burst_map: Dict[int, int] = {}

    for k, p_val in enumerate((p0, p1, p2)):
        b_start = int(k * phase_len + int(rng.integers(8, 14)))
        b_end = b_start + burst_len - 1
        # Pick a valid distractor rumor value distinct from current phase truth
        other_vals = [j for j in range(n_candidates) if j != p_val]
        rumor_val = int(other_vals[int(rng.integers(0, len(other_vals)))])
        burst_starts.append(b_start)
        burst_ends.append(b_end)
        burst_rumors.append(rumor_val)
        for t in range(b_start, b_end + 1):
            burst_map[t] = rumor_val

    obs_seq: List[int] = []
    for t in range(total_len):
        tr = true_seq[t]
        if t in burst_map:
            obs = burst_map[t]
        elif float(rng.random()) < ambient_noise_prob:
            others = [j for j in range(n_candidates) if j != tr]
            obs = int(others[int(rng.integers(0, len(others)))])
        else:
            obs = tr
        obs_seq.append(obs)

    # 8 unannounced evaluation checkpoints:
    #   - 3 burst-end ticks (testing rumor-burst hysteresis immunity)
    #   - 3 steady-state noisy ticks (t = L-2, 2L-2, 3L-2; >= 4 ticks after burst)
    #   - 2 post-reversal tracking ticks (t = L+6, 2L+6; early reversal lock-in)
    steady_ticks = [phase_len - 2, 2 * phase_len - 2, 3 * phase_len - 2]
    reversal_ticks = [phase_len + 6, 2 * phase_len + 6]

    return {
        "total_len": total_len,
        "phase_len": phase_len,
        "phase_values": [p0, p1, p2],
        "true_seq": true_seq,
        "obs_seq": obs_seq,
        "burst_starts": burst_starts,
        "burst_ends": burst_ends,
        "burst_rumors": burst_rumors,
        "steady_ticks": steady_ticks,
        "reversal_ticks": reversal_ticks,
    }


def apply_relation_weights_to_donor_vector(
    w_orig_entity: np.ndarray,
    rel_feature_indices: Sequence[int],
    rel_weights: np.ndarray,
    Vr_basis: np.ndarray,
) -> np.ndarray:
    """
    Inject updated relational-group simplex weights `rel_weights` (summing to 1.0)
    into the entity's bond profile `w_orig_entity` while preserving the exact
    group mass (`1/3`) and leaving ALL other attributes/tags untouched, then map
    via Born square-root amplitudes onto the fixed train-only Schmidt basis `Vr_basis`.
    """
    w_new = np.asarray(w_orig_entity, dtype=np.float64).copy()
    idx_arr = np.asarray(rel_feature_indices, dtype=np.int64)
    group_mass = float(np.sum(w_new[idx_arr]))
    _require(group_mass > 0.0, "Relational group mass must be positive")
    rw = np.maximum(np.asarray(rel_weights, dtype=np.float64), 0.0)
    rw_sum = float(np.sum(rw))
    _require(rw_sum > 1e-12, "Relation weights sum must be positive")
    w_new[idx_arr] = group_mass * (rw / rw_sum)
    w_new = w_new / max(float(np.sum(w_new)), 1e-12)
    z = np.sqrt(np.maximum(w_new, 0.0)) @ Vr_basis
    nrm = float(np.linalg.norm(z))
    _require(nrm > 1e-12, "Zero-norm projected donor vector")
    return z / nrm
