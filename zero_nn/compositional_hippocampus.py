"""
Compositional Multi-Fact & Long-Horizon Living External Hippocampus (`ZN-H4`)
=============================================================================

Pure-physics, zero-neural-network, continuous-time coupled-oscillator core for
asynchronously evolving *multiple* mutable relational facts (`language` AND
`currency`) on a single shared continual observation stream behind a FROZEN
orthogonal Procrustes bridge (`R in O(D)`, `0.0` anchor drift, `0` LLM weight
updates, `0` context tokens added to the LLM prompt).

Scientific Questions Tested (Non-Strawman Comparisons):
  1. Compositional multi-fact generalization:
     Can ONE single-token residual-stream injection carry novel out-of-distribution
     `(language, currency)` combinations (0 matches in all 26 training countries)
     into a frozen 8B LLM, simultaneously steering BOTH branches while preserving
     untouched collateral `continent`?
  2. Long-horizon interleaved silent-gap retention (global ring-buffer failure):
     When Attribute A shifts and then stays silent for 24 global ticks while
     Attribute B undergoes updates and reversals, global fixed-window buffers
     (`global_win11_majority`) evict Attribute A completely after 11 unrelated
     events, whereas event-local per-attribute controllers (including ring-buffer-free
     `living_clr` with `(c, k)` scalar states per bond and per-attribute buffers)
     preserve Attribute A across arbitrarily long silent gaps.
  3. Contradictory-burst hysteresis vs reversal agility Pareto frontier:
     Against 3-tick coherent false-rumor bursts (`burst_len = 3`) and early
     post-reversal checkpoints (`+5` ticks = 6th tick of the new phase),
     `living_clr` (`gamma = 0.22`, `r_coord = 4.0`, `c_crit = 0.50`,
     `eta_clr = 0.85`) is compared synchronously against matched-trace
     `linear_ema`/`argmax_ema` (identical per-relation `c(t)`), `direct_overwrite`,
     `per_attr_win5_majority` (hijacked by 3-tick bursts), `per_attr_win11_majority`
     (lags at early reversal `+5`), AND candidly against `per_attr_win9_majority`
     (a strong 9-slot per-attribute discrete ring buffer).

Runtime Purity:
  - Pure Python stdlib + NumPy only.
  - ZERO bare `assert` statements (`-IB == -IBO` exact 0-byte parity).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


@dataclass(frozen=True)
class CompositionalHippocampusConfig:
    """Hyperparameters for compositional multi-fact `CliffordCLR` & matched controls."""

    gamma: float = 0.22                # local per-relation coherence relaxation rate (shared by CLR, EMA, argmax_EMA)
    r_coord: float = 4.0               # supercritical coordination number -> exact pitchfork c_crit = 2/r_coord = 0.50
    eta_clr: float = 0.85              # CLR Euler step per physical substep
    n_substeps: int = 4                # internal ODE substeps per observation event
    k_nucleate: float = 0.04           # observation-triggered thermal nucleation seed
    k_init: float = 1.915              # crystal fixed point at c=1.0, r_coord=4.0
    global_win_len: int = 11           # global shared-stream ring buffer width
    per_attr_short_win: int = 5        # per-attribute short ring buffer (ZN-H3 width)
    per_attr_mid_win: int = 9          # per-attribute medium ring buffer (candid upper-memory control)
    per_attr_long_win: int = 11        # per-attribute wide ring buffer (burst-immune but reversal-lagging)

    def validate(self) -> None:
        _require(0.0 < self.gamma < 1.0, f"gamma out of range: {self.gamma}")
        _require(self.r_coord > 2.0, f"r_coord must be supercritical (>2.0): {self.r_coord}")
        _require(0.0 < self.eta_clr <= 1.0, f"eta_clr out of range: {self.eta_clr}")
        _require(self.n_substeps >= 1, f"n_substeps must be >= 1: {self.n_substeps}")
        _require(0.0 < self.k_nucleate < 0.5, f"k_nucleate out of range: {self.k_nucleate}")
        _require(self.k_init > 0.0, f"k_init must be > 0: {self.k_init}")
        for name, w in (
            ("global_win_len", self.global_win_len),
            ("per_attr_short_win", self.per_attr_short_win),
            ("per_attr_mid_win", self.per_attr_mid_win),
            ("per_attr_long_win", self.per_attr_long_win),
        ):
            _require(w >= 3 and w % 2 == 1, f"{name} must be odd >= 3, got {w}")


COMPOSITIONAL_CONTROLLER_NAMES: Tuple[str, ...] = (
    "living_clr",
    "linear_ema",
    "argmax_ema",
    "direct_overwrite",
    "global_win11_majority",
    "per_attr_win5_majority",
    "per_attr_win9_majority",
    "per_attr_win11_majority",
    "frozen_dK_zero",
)


class CompositionalControllerSuite:
    """
    Synchronous multi-relation controller suite stepping `living_clr` and 8
    matched streaming baselines on a single shared stream of `(rel, obs_idx)`
    events across `relations` (e.g. `("language", "currency")`).
    """

    def __init__(
        self,
        rel_n_candidates: Mapping[str, int],
        rel_init_idx: Mapping[str, int],
        cfg: CompositionalHippocampusConfig,
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self.relations: Tuple[str, ...] = tuple(rel_n_candidates.keys())
        _require(len(self.relations) >= 2, f"Need >= 2 mutable relations, got {self.relations}")
        self.rel_n_candidates: Dict[str, int] = {}
        self.rel_init_idx: Dict[str, int] = {}

        self.c: Dict[str, np.ndarray] = {}
        self.k_clr: Dict[str, np.ndarray] = {}
        self.last_obs: Dict[str, int] = {}
        self.pbuf_short: Dict[str, List[int]] = {}
        self.pprev_short: Dict[str, int] = {}
        self.pbuf_mid: Dict[str, List[int]] = {}
        self.pprev_mid: Dict[str, int] = {}
        self.pbuf_long: Dict[str, List[int]] = {}
        self.pprev_long: Dict[str, int] = {}

        for rel in self.relations:
            m = int(rel_n_candidates[rel])
            init_i = int(rel_init_idx[rel])
            _require(m >= 4, f"Relation {rel!r} needs >= 4 candidates, got {m}")
            _require(0 <= init_i < m, f"Relation {rel!r} init_idx {init_i} out of [0, {m})")
            self.rel_n_candidates[rel] = m
            self.rel_init_idx[rel] = init_i

            c_arr = np.zeros(m, dtype=np.float64)
            c_arr[init_i] = 1.0
            self.c[rel] = c_arr

            k_arr = np.zeros(m, dtype=np.float64)
            k_arr[init_i] = float(cfg.k_init)
            self.k_clr[rel] = k_arr

            self.last_obs[rel] = init_i
            self.pbuf_short[rel] = [init_i] * cfg.per_attr_short_win
            self.pprev_short[rel] = init_i
            self.pbuf_mid[rel] = [init_i] * cfg.per_attr_mid_win
            self.pprev_mid[rel] = init_i
            self.pbuf_long[rel] = [init_i] * cfg.per_attr_long_win
            self.pprev_long[rel] = init_i

        # Global shared-stream ring buffer initialized with alternating initial priors
        self.global_buf: List[Tuple[str, int]] = []
        for idx in range(cfg.global_win_len):
            rel = self.relations[idx % len(self.relations)]
            self.global_buf.append((rel, self.rel_init_idx[rel]))

        self.total_dk_clr: float = 0.0
        self.step_count: int = 0

    @staticmethod
    def _majority_vote_incumbent(buf: Sequence[int], n_cand: int, prev_choice: int) -> int:
        counts = np.bincount(buf, minlength=n_cand)
        max_c = int(np.max(counts))
        if int(counts[prev_choice]) == max_c:
            return int(prev_choice)
        return int(np.argmax(counts))

    def _current_weights(self) -> Dict[str, Dict[str, np.ndarray]]:
        out: Dict[str, Dict[str, np.ndarray]] = {arm: {} for arm in COMPOSITIONAL_CONTROLLER_NAMES}
        for rel in self.relations:
            m = self.rel_n_candidates[rel]
            init_i = self.rel_init_idx[rel]

            c_vec = self.c[rel]
            w_ema = c_vec / max(float(np.sum(c_vec)), 1e-12)
            out["linear_ema"][rel] = w_ema

            k_vec = self.k_clr[rel]
            k_sum = float(np.sum(k_vec))
            out["living_clr"][rel] = (k_vec / k_sum) if k_sum > 1e-9 else w_ema.copy()

            w_aema = np.zeros(m, dtype=np.float64)
            w_aema[int(np.argmax(c_vec))] = 1.0
            out["argmax_ema"][rel] = w_aema

            w_dir = np.zeros(m, dtype=np.float64)
            w_dir[self.last_obs[rel]] = 1.0
            out["direct_overwrite"][rel] = w_dir

            # Global shared-stream fixed-window buffer: if all slots for `rel` were
            # evicted by observations of other relations, falls back to static prior.
            g_vals = [v for (r_ev, v) in self.global_buf if r_ev == rel]
            w_gwin = np.zeros(m, dtype=np.float64)
            if len(g_vals) == 0:
                w_gwin[init_i] = 1.0
            else:
                g_counts = np.bincount(g_vals, minlength=m)
                w_gwin[int(np.argmax(g_counts))] = 1.0
            out["global_win11_majority"][rel] = w_gwin

            w_ps = np.zeros(m, dtype=np.float64)
            w_ps[self.pprev_short[rel]] = 1.0
            out["per_attr_win5_majority"][rel] = w_ps

            w_pm = np.zeros(m, dtype=np.float64)
            w_pm[self.pprev_mid[rel]] = 1.0
            out["per_attr_win9_majority"][rel] = w_pm

            w_pl = np.zeros(m, dtype=np.float64)
            w_pl[self.pprev_long[rel]] = 1.0
            out["per_attr_win11_majority"][rel] = w_pl

            w_frz = np.zeros(m, dtype=np.float64)
            w_frz[init_i] = 1.0
            out["frozen_dK_zero"][rel] = w_frz

        return out

    def step(self, rel: str, obs_idx: int) -> Dict[str, Dict[str, np.ndarray]]:
        """Advance all 9 compositional controllers by one unannounced event `(rel, obs_idx)`."""
        _require(rel in self.rel_n_candidates, f"Unknown relation: {rel!r}")
        m = self.rel_n_candidates[rel]
        _require(0 <= obs_idx < m, f"obs_idx={obs_idx} out of [0, {m}) for {rel!r}")
        cfg = self.cfg

        x = np.zeros(m, dtype=np.float64)
        x[obs_idx] = 1.0
        self.last_obs[rel] = int(obs_idx)
        self.step_count += 1

        # Local per-relation coherence trace (silent relations stay untouched -> indefinite crystal hold!)
        self.c[rel] = (1.0 - cfg.gamma) * self.c[rel] + cfg.gamma * x

        # Supercritical CliffordCLR ODE on driven relation's local (c, k) state
        k_prev = self.k_clr[rel].copy()
        if self.k_clr[rel][obs_idx] < cfg.k_nucleate:
            self.k_clr[rel][obs_idx] = float(cfg.k_nucleate)
        for _ in range(cfg.n_substeps):
            dk = cfg.eta_clr * (self.c[rel] * np.tanh(self.k_clr[rel]) - (2.0 * self.k_clr[rel]) / cfg.r_coord)
            self.k_clr[rel] = np.maximum(0.0, self.k_clr[rel] + dk)
        self.total_dk_clr += float(np.linalg.norm(self.k_clr[rel] - k_prev))

        # Per-attribute ring buffers (short / mid / long) with incumbent-preserving tie-breaking
        self.pbuf_short[rel] = (self.pbuf_short[rel] + [int(obs_idx)])[-cfg.per_attr_short_win :]
        self.pprev_short[rel] = self._majority_vote_incumbent(self.pbuf_short[rel], m, self.pprev_short[rel])

        self.pbuf_mid[rel] = (self.pbuf_mid[rel] + [int(obs_idx)])[-cfg.per_attr_mid_win :]
        self.pprev_mid[rel] = self._majority_vote_incumbent(self.pbuf_mid[rel], m, self.pprev_mid[rel])

        self.pbuf_long[rel] = (self.pbuf_long[rel] + [int(obs_idx)])[-cfg.per_attr_long_win :]
        self.pprev_long[rel] = self._majority_vote_incumbent(self.pbuf_long[rel], m, self.pprev_long[rel])

        # Global shared-stream ring buffer (evicts silent relations after `global_win_len` ticks)
        self.global_buf = (self.global_buf + [(rel, int(obs_idx))])[-cfg.global_win_len :]

        return self._current_weights()


def apply_multi_relation_weights_to_donor_vector(
    w_orig_entity: np.ndarray,
    rel_to_feature_indices: Mapping[str, Sequence[int]],
    rel_to_weights: Mapping[str, np.ndarray],
    Vr_basis: np.ndarray,
) -> np.ndarray:
    """
    Inject updated simplex weights for MULTIPLE mutable relations simultaneously
    into the entity's bond profile `w_orig_entity`, preserving each relation's
    exact group mass (`1/3` each) while leaving all untouched structural/geopolitical
    tags (`1/3` mass) invariant, then project via Born square-root amplitudes onto
    the fixed train-only Schmidt basis `Vr_basis`.
    """
    w_new = np.asarray(w_orig_entity, dtype=np.float64).copy()
    for rel, rel_indices in rel_to_feature_indices.items():
        _require(rel in rel_to_weights, f"Missing relation weights for {rel!r}")
        idx_arr = np.asarray(rel_indices, dtype=np.int64)
        group_mass = float(np.sum(w_new[idx_arr]))
        _require(group_mass > 0.0, f"Relation {rel!r} group mass must be positive")
        rw = np.maximum(np.asarray(rel_to_weights[rel], dtype=np.float64), 0.0)
        rw_sum = float(np.sum(rw))
        _require(rw_sum > 1e-12, f"Relation {rel!r} weights sum must be positive")
        w_new[idx_arr] = group_mass * (rw / rw_sum)
    w_new = w_new / max(float(np.sum(w_new)), 1e-12)
    z = np.sqrt(np.maximum(w_new, 0.0)) @ Vr_basis
    nrm = float(np.linalg.norm(z))
    _require(nrm > 1e-12, "Zero-norm projected compositional donor vector")
    return z / nrm


def generate_compositional_four_phase_stream(
    rel_n_candidates: Mapping[str, int],
    phase_states: Sequence[Mapping[str, int]],
    active_rel_schedule: Sequence[str],
    rng: np.random.Generator,
    phase_len: int = 24,
    ambient_noise_prob: float = 0.15,
    burst_len: int = 3,
) -> Dict[str, object]:
    """
    Generate a `4 * phase_len = 96`-tick unannounced continual compositional stream
    over two mutable relations (`language`, `currency`):
      - Phase 1 (`0..phase_len-1`): interleaved initialization (both relations active,
        15% ambient noise).
      - Phases 2, 3, 4: strictly ONE relation shifts (`active_rel_schedule[p-1]`)
        with `ambient_noise_prob` distractors plus one randomized `burst_len`-tick
        coherent false-rumor burst in `[10..13]` of that phase, while the other
        relation stays SILENT for the full `phase_len` ticks (holding its prior state!).

    Controllers receive ONLY `(rel, obs_idx)` events — zero phase, reset, or burst flags.
    """
    _require(len(phase_states) == 4, f"Expected 4 phase states, got {len(phase_states)}")
    _require(len(active_rel_schedule) == 3, f"Expected 3 shifted active_rel entries, got {len(active_rel_schedule)}")
    _require(phase_len >= 20, f"phase_len must be >= 20, got {phase_len}")
    _require(0.0 <= ambient_noise_prob < 0.4, f"ambient_noise_prob out of range: {ambient_noise_prob}")
    _require(1 <= burst_len <= 4, f"burst_len out of range: {burst_len}")

    rels = tuple(rel_n_candidates.keys())
    _require(len(rels) == 2, f"Expected exactly 2 mutable relations, got {rels}")
    r0, r1 = rels

    # Verify each shifted phase changes ONLY its scheduled active relation
    for ph_idx in range(1, 4):
        act = active_rel_schedule[ph_idx - 1]
        sil = r1 if act == r0 else r0
        _require(act in rels, f"Invalid active relation {act!r}")
        _require(
            int(phase_states[ph_idx][act]) != int(phase_states[ph_idx - 1][act]),
            f"Phase {ph_idx + 1} must change active relation {act!r}",
        )
        _require(
            int(phase_states[ph_idx][sil]) == int(phase_states[ph_idx - 1][sil]),
            f"Phase {ph_idx + 1} must keep silent relation {sil!r} unchanged",
        )

    events: List[Tuple[str, int]] = []
    true_states: List[Dict[str, int]] = []
    checkpoints: List[Dict[str, object]] = []
    burst_meta: List[Dict[str, object]] = []

    # Phase 1: Interleaved initialization (12 ticks each)
    t = 0
    st0 = {r0: int(phase_states[0][r0]), r1: int(phase_states[0][r1])}
    for u in range(phase_len):
        rel = r0 if (u % 2 == 0) else r1
        tr = st0[rel]
        m = int(rel_n_candidates[rel])
        if float(rng.random()) < ambient_noise_prob:
            others = [j for j in range(m) if j != tr]
            obs = int(others[int(rng.integers(0, len(others)))])
        else:
            obs = tr
        events.append((rel, obs))
        true_states.append(dict(st0))
        t += 1

    # Phases 2, 3, 4: Asynchronous active shift + 3-tick rumor burst while other relation stays SILENT
    for ph_num in (2, 3, 4):
        act = active_rel_schedule[ph_num - 2]
        sil = r1 if act == r0 else r0
        st = {r0: int(phase_states[ph_num - 1][r0]), r1: int(phase_states[ph_num - 1][r1])}
        tr_act = st[act]
        m = int(rel_n_candidates[act])

        b_offset = int(rng.integers(10, 14))
        b_start_global = t + b_offset
        b_end_global = b_start_global + burst_len - 1
        other_vals = [j for j in range(m) if j != tr_act]
        rumor_val = int(other_vals[int(rng.integers(0, len(other_vals)))])
        burst_meta.append(
            {
                "phase": ph_num,
                "active_rel": act,
                "silent_rel": sil,
                "burst_start": b_start_global,
                "burst_end": b_end_global,
                "rumor_val_idx": rumor_val,
            }
        )

        for u in range(phase_len):
            if b_offset <= u < b_offset + burst_len:
                obs = rumor_val
            elif float(rng.random()) < ambient_noise_prob:
                obs = int(other_vals[int(rng.integers(0, len(other_vals)))])
            else:
                obs = tr_act
            events.append((act, obs))
            true_states.append(dict(st))

            # 3 unannounced checkpoints per shifted phase (9 total):
            #   - early reversal (`u == 5`, 6th tick of new phase; 6 global ticks silent on `sil`)
            #   - burst endpoint (`u == b_offset + burst_len - 1`; 13..16 global ticks silent on `sil`)
            #   - steady + silent-gap retention (`u == phase_len - 2`, 23 global ticks silent on `sil`)
            if u == 5:
                checkpoints.append(
                    {
                        "tick": t,
                        "phase": ph_num,
                        "kind": f"ph{ph_num}_early_rev",
                        "active_rel": act,
                        "silent_rel": sil,
                        "silent_ticks_elapsed": u + 1,
                        "rumor_val_idx": None,
                        "eval_collateral": False,
                    }
                )
            elif u == b_offset + burst_len - 1:
                checkpoints.append(
                    {
                        "tick": t,
                        "phase": ph_num,
                        "kind": f"ph{ph_num}_burst3",
                        "active_rel": act,
                        "silent_rel": sil,
                        "silent_ticks_elapsed": u + 1,
                        "rumor_val_idx": rumor_val,
                        "eval_collateral": False,
                    }
                )
            elif u == phase_len - 2:
                checkpoints.append(
                    {
                        "tick": t,
                        "phase": ph_num,
                        "kind": f"ph{ph_num}_steady_silent",
                        "active_rel": act,
                        "silent_rel": sil,
                        "silent_ticks_elapsed": u + 1,
                        "rumor_val_idx": None,
                        "eval_collateral": True,
                    }
                )
            t += 1

    return {
        "total_len": len(events),
        "phase_len": phase_len,
        "events": events,
        "true_states": true_states,
        "checkpoints": checkpoints,
        "burst_meta": burst_meta,
    }
