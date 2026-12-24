"""
Living U9 Othello Engine (`ZN-OTHELLO-02A`)
===========================================

Read-only ctypes adapter plugging the frozen compiled `coherence-core` U9 kernel into
the locked `ZN-OTHELLO-01` harness (`zero_nn/othello_harness.py`, untouched).

Pure Python stdlib + NumPy. ZERO neural networks, ZERO SGD, ZERO SciPy, ZERO bare
asserts. Engines see ONLY anonymous token IDs; no rule, coordinate, color or pass
label is ever supplied.

`LivingU9OthelloEngine` and the matched control `MatchedU8OthelloEngine` both inherit
their fitting loop, consequence tickets and online lessons from the harness's
`LivingU8OthelloEngine`, so U8 and U9 are driven by the same host code.

Exact U9 switch semantics (header, kernel README and Rust source agree):

  - `U7_CUT_SITUATION` (1 << 22) set  -> two-stage situation read is OFF (default: on).
  - `U7_CUT_ROLE`      (1 << 23) set  -> roles are silent (default: they speak, if any exist).
  - `U7_CUT_GATE_EACH` (1 << 24) set  -> per-word `BondGate::Each` is ON. This bit turns a
    feature ON: with the bit clear the kernel uses one gate for the whole answer.
  - The gate only exists where a habit competes with the living answer
    (`project_living_arbitrated_consensus`). `step_predict_cut` has no gate, and the kernel
    refuses the bit there (`U7_READ_CUT_MASK` leaves it out).
  - `cc_u7_look_ahead` with `horizon = 0` does not look, 1 sees direct bonds only.

What "situation" means to the kernel: it compares the LAST LESSONS LIVED with earlier
ones. A host that only asks questions leaves it looking at the end of training. So the
situation read is only properly driven where every observed move is lived as a lesson:
in Suite 4 (through `adapt_feedback`) and with `live_context = True`.

Slots: both kernels sweep their bonds in list order, so which token sits in which site slot
changes the answers a little (up to about 1% total variation), while the choice of anchors does
not (about 1e-8). A cipher would thus leak into the numbers. With `canonical_slots` the slot of a
token follows from when it first appears in the anonymous training stream, passed through one
seeded permutation so that sweep order says nothing about time. Renaming the tokens then changes
nothing at all. `canonical_slots = False` is the harness's own order (slot = token ID).

Roles: a slot names whoever filled it LAST, and the kernel keeps no game boundary. At the start of a
game the slots would still name moves of the game before. So `_read_mask` adds `U7_CUT_ROLE` until
every slot has been filled again in the current game (`active_role_fillers`).

Replicas: `fork(n)` returns `n` organisms that are bit for bit the fitted one, so that every one of
`n` games can be lived by an organism that has lived none of the others. A checkpoint may be woken
once for each custody journal; the host copies the retired journal, in its own temporary folder,
once for each replica. This is a laboratory copy of one organism, not a continued life of it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from zero_nn.hankel_realization import _normalize_vec, sample_haar_orthogonal
from zero_nn.othello_harness import (
    NUM_PLAYABLE,
    BornPlusU8Engine,
    BornQMPSHankelEngine,
    LivingU8Config,
    LivingU8OthelloEngine,
    OthelloEngine,
    _normalize_prob_dist,
)

__all__ = [
    "DEFAULT_U9_BUILD_ID",
    "DEFAULT_U9_ROOT",
    "GATE_MASKS",
    "LIVE_SAY_MEANING",
    "MIN_HOLD_MARGIN",
    "U7_CUT_ARBITRATION",
    "U7_CUT_GATE_EACH",
    "U7_CUT_GATE_OPEN",
    "U7_CUT_ROLE",
    "U7_CUT_SITUATION",
    "BornPlusCoreEngine",
    "LivingU9Config",
    "LivingU9OthelloEngine",
    "MatchedU8Config",
    "MatchedU8OthelloEngine",
    "UnigramHabitU9Engine",
    "load_frozen_u9_module",
]

# Where the read-only build is mounted. Receipts name it by build id and manifest digest, never by path.
DEFAULT_U9_ROOT = Path(os.environ.get("COHERENCE_U9_FROZEN_ROOT") or "/Volumes/WOVEN/coherence-core-u9-frozen")
DEFAULT_U9_BUILD_ID = "c3cea33a1b8fcf2bcdff1f74417553c66dc56582d98f4bfa753e79e5be9a35b4"

U7_CUT_ARBITRATION = 1 << 20
U7_CUT_GATE_OPEN = 1 << 21
U7_CUT_SITUATION = 1 << 22
U7_CUT_ROLE = 1 << 23
U7_CUT_GATE_EACH = 1 << 24

# At most one of the three gate bits may be set (`GATE_CUTS` in the kernel).
GATE_MASKS: Dict[str, int] = {
    "global": 0,
    "each": U7_CUT_GATE_EACH,
    "open": U7_CUT_GATE_OPEN,
    "shut": U7_CUT_ARBITRATION,
}

# What the kernel's `lambda_arb` is, and so every `*_live_say` below (`fp_living_bond_arbitrate`).
LIVE_SAY_MEANING: Dict[str, str] = {
    "global": "lambda_arb: the one weight that the living answer gets for all words",
    "each": "lambda_arb: the LARGEST weight that any one candidate word gets in a query, not a weight shared by all",
    "open": "lambda_arb: the one weight that the living answer gets for all words, whatever its bonds say",
    "shut": "lambda_arb: always 0, the living answer is not heard",
}

MIN_HOLD_MARGIN = 0.01  # U8 erratum: rounding may pick between near-equal answers below this

# Fields that change only how a fitted organism is read, never what it learned.
_READ_FIELDS = frozenset({"situation", "gate", "look_horizon", "speak_roles"})


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


_U9_MODULES: Dict[str, Any] = {}


def load_frozen_u9_module(u9_root: Path = DEFAULT_U9_ROOT) -> Tuple[Any, Path, str]:
    """Load the frozen U9 binding read-only; fail closed on any other build or bit layout."""
    root = Path(u9_root)
    py_path = root / "python" / "coherence_u7.py"
    lib_path = root / "target" / "release" / "libcoherence_ffi.dylib"
    _require(py_path.is_file(), "Frozen U9 python binding missing")
    _require(lib_path.is_file(), "Frozen U9 compiled dylib missing")
    key = str(root)
    if key not in _U9_MODULES:
        spec = importlib.util.spec_from_file_location("_frozen_coherence_u9", str(py_path))
        _require(spec is not None and spec.loader is not None, "Failed to load frozen U9 module spec")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        _U9_MODULES[key] = mod
    mod = _U9_MODULES[key]
    # The build is checked before the library is bound: an older one lacks U9's exports.
    bid = mod.build_id(_bare_library(mod, lib_path))
    _require(bid == DEFAULT_U9_BUILD_ID, f"Frozen U9 build_id mismatch: got {bid}, expected {DEFAULT_U9_BUILD_ID}")
    _require(
        mod.CC_U7_CUT_ARBITRATION == U7_CUT_ARBITRATION
        and mod.CC_U7_CUT_GATE_OPEN == U7_CUT_GATE_OPEN
        and mod.CC_U7_CUT_SITUATION == U7_CUT_SITUATION
        and mod.CC_U7_CUT_ROLE == U7_CUT_ROLE
        and mod.CC_U7_CUT_GATE_EACH == U7_CUT_GATE_EACH
        and mod.BLOB_MAGIC == b"CCU7BLBG",
        "Frozen U9 cut-mask layout differs from the documented one",
    )
    return mod, lib_path, bid


def _bare_library(mod: Any, lib_path: Path) -> Any:
    """The compiled library with only `cc_u7_build_id` bound."""
    ct = mod.ctypes
    lib = ct.CDLL(str(lib_path))
    lib.cc_u7_build_id.argtypes = [ct.POINTER(ct.c_uint8), ct.c_size_t]
    lib.cc_u7_build_id.restype = ct.c_size_t
    return lib


# --------------------------------------------------------------------------- #
# Matched configurations
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MatchedU8Config(LivingU8Config):
    """`LivingU8Config` with the hold margin exposed (the harness hard-codes 0.0)."""

    hold_margin: float = MIN_HOLD_MARGIN
    live_context: bool = False       # True: every observed move is also lived as a lesson
    canonical_slots: bool = True     # site slots do not depend on token IDs (see module docstring)


@dataclass(frozen=True)
class LivingU9Config(MatchedU8Config):
    """Every U9 mechanism is one independent field; the rest is matched to U8."""

    u9_root: Path = DEFAULT_U9_ROOT
    situation: bool = True           # False sets U7_CUT_SITUATION
    gate: str = "each"               # see GATE_MASKS; acts only where a habit is present
    look_horizon: int = 3            # 0 = no look-ahead voice
    role_slots: int = 0              # 0..2 roles: "last move", "move before last"
    speak_roles: bool = True         # False sets U7_CUT_ROLE


# --------------------------------------------------------------------------- #
# Behaviour shared by both cores
# --------------------------------------------------------------------------- #


class _MatchedCoreMixin:
    """Host-side reads shared by the U8 and the U9 adapter, plus gate telemetry."""

    cfg: MatchedU8Config
    _owner: Optional["_MatchedCoreMixin"] = None  # set in views: the adapter that lives the lessons

    def _check_matched_cfg(self) -> None:
        _require(self.cfg.hold_margin >= MIN_HOLD_MARGIN, "hold_margin must be >= 0.01 (U8 erratum)")
        _require(int(self.cfg.read_cut_mask) == 0, "Use the named fields, not a raw read_cut_mask")

    # Inside the adapters every token is a slot; tokens are translated only at the public methods.

    def _assign_slots(self, games: Sequence[Sequence[int]], vocab_size: int) -> List[List[int]]:
        """Fix the slot of every token, and return the games to fit in slots."""
        order = list(range(vocab_size))
        if self.cfg.canonical_slots:
            first: Dict[int, None] = {}
            for g in games:
                first.update(dict.fromkeys(int(y) for y in g))
                if len(first) == vocab_size:
                    break
            # A token that never occurs has no anonymous property to order it by.
            order = list(first) + [y for y in range(vocab_size) if y not in first]
        self._slot_of = np.empty(vocab_size, dtype=np.int64)
        places = np.arange(vocab_size)
        if self.cfg.canonical_slots:
            places = np.random.default_rng(int(self.cfg.anchor_seed) + 777).permutation(vocab_size)
        self._slot_of[order] = places
        return [[int(self._slot_of[int(y)]) for y in g] for g in games[: self.cfg.max_fit_games]]

    def _ask_only(self, sym: int) -> None:
        """Move the question on, without living the move."""
        LivingU8OthelloEngine.observe_move(self, int(self._slot_of[int(sym)]))  # type: ignore[arg-type]

    def _build_u8_cfg(self, lifetime: int, freeze_at_wake: int) -> Any:
        c = super()._build_u8_cfg(lifetime, freeze_at_wake)  # type: ignore[misc]
        c.hold_margin = float(self.cfg.hold_margin)
        return c

    def _arbitration_mask(self) -> int:
        return 0

    def reset_gate_telemetry(self) -> None:
        self._gate_n = 0
        self._gate_sum = np.zeros(4, dtype=np.float64)
        self._gate_max_say = 0.0

    def predict_arbitrated_with_prior(self, prior_probs: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Same question, lags and habit floor as `ZN-OTHELLO-01`; only the gate mask may differ."""
        _require(self._org is not None and self._ctx is not None, "Engine not fitted")
        p_prior = np.empty(self.vocab_size, dtype=np.float64)
        p_prior[self._slot_of] = _normalize_prob_dist(prior_probs, floor_eps=1e-6)
        lag_q = [self._ctx.tolist()]
        lag_w = [1.0]
        if self._last_obs_sym is not None:
            lag_q.append(self._anchors[self._last_obs_sym].tolist())
            lag_w.append(0.5)
        rep, _, _, probs = self._org.project_living_arbitrated_consensus(
            lag_q,
            lag_w,
            cand_symbols=list(range(self.vocab_size)),
            prior_logp=np.log(np.maximum(p_prior, 1e-12)).tolist(),
            read_cut_mask=self._arbitration_mask(),
            top_k=8,
            return_probs=True,
        )
        _require(probs is not None and len(probs) == self.vocab_size, "Arbitration returned no probabilities")
        p = np.asarray(probs, dtype=np.float64)
        say = float(rep.lambda_arb)
        self._gate_n += 1
        self._gate_sum += (say, float(rep.k_eff), float(rep.sharpness_s), float(rep.bond_gate_g))
        self._gate_max_say = max(self._gate_max_say, say)
        return _normalize_prob_dist(p)[self._slot_of], {
            "raw_negative_count": int(np.sum(p < -1e-15)),
            "min_raw_score": float(np.min(p)),
            "u8_live_weight": say,
        }

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        """Centered, unit-norm response profile to each anonymous symbol (read-only)."""
        _require(self._org is not None, "Engine not fitted")
        mat = np.stack([self.predict_from_state(self._anchors[s]) for s in self._slot_of], axis=0)
        mat = mat - np.mean(mat, axis=0, keepdims=True)
        return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)

    def gate_telemetry(self) -> Dict[str, float]:
        n = max(self._gate_n, 1)
        say, k_eff, sharp, belief = (float(x) / n for x in self._gate_sum)
        return {
            "n_arbitrated_reads": int(self._gate_n),
            "mean_live_say": say,
            "max_live_say": float(self._gate_max_say),
            "mean_k_eff": k_eff,
            "mean_sharpness": sharp,
            "mean_bond_belief": belief,
            "live_say_meaning": LIVE_SAY_MEANING[self._gate_name()],
        }

    def _gate_name(self) -> str:
        return "global"

    def enter_live_context(self) -> None:
        """From now on every observed move is also lived as a lesson (living organisms only)."""
        self.cfg = replace(self.cfg, live_context=True)

    def adapt_feedback(
        self,
        *,
        chosen_sym: int,
        is_legal: bool,
        actual_legal_sym: Optional[int] = None,
    ) -> Dict[str, float]:
        return super().adapt_feedback(  # type: ignore[misc]
            chosen_sym=int(self._slot_of[int(chosen_sym)]),
            is_legal=is_legal,
            actual_legal_sym=None if actual_legal_sym is None else int(self._slot_of[int(actual_legal_sym)]),
        )

    def sync_with_organism(self) -> None:
        """Bring the reported capital and motion up to the living organism, in views as well."""
        owner = self._owner or self
        if owner._org is not None:
            owner.free_capital_final = float(owner._org.free_capital())
        if owner is not self:
            for field in ("free_capital_final", "online_motion_l1", "online_verdicts_settled", "online_verdicts_negative"):
                setattr(self, field, getattr(owner, field))

    def _check_can_fork(self) -> None:
        _require(self._owner is None, "Fork the owner, not a view of it")
        _require(self._org is not None and self._tmp_dir is not None, "Fit the organism before forking it")
        _require(self.is_living, "A frozen organism never changes; read it instead of forking it")

    def fork(self, n: int) -> List[Any]:
        """
        `n` organisms that are bit for bit this one, each with a custody folder of its own. None of
        them can feel what another one lives. The caller closes them. This adapter goes on as it was,
        but in a newly woken handle, so views taken before the fork are over and refuse to answer.
        """
        self._check_can_fork()
        q = np.eye(self.cfg.dim, dtype=np.float64)
        q[0, 0] = -1.0  # a mirrored axis is mirrored back exactly, sign bit for sign bit
        q_flat = q.reshape(-1).tolist()
        digest, capital = self._org.state_digest(), float(self._org.free_capital())
        entries, _ = self._org.books()
        home = Path(self._tmp_dir.name)
        blob = self._org.save_reflected(q_flat, reflect_mode=2)

        def wake(folder: Path) -> Any:
            org = self._u7.OrganismU7.wake_reflected(
                blob, q_flat, decode_mode=3, expected_lifetime=self._lifetime, expected_ledger_head=entries,
                custody_path=folder / "custody", expected_build_id=self._build_id, lib_path=self._lib_path,
            )
            _require(
                org.state_digest() == digest and float(org.free_capital()) == capital,
                "A woken replica differs from the organism it was taken from",
            )
            return org

        replicas: List[Any] = []
        folders: List[tempfile.TemporaryDirectory[str]] = []
        try:
            for _ in range(int(n)):  # copied before anyone wakes, while the journal is still at rest
                folders.append(tempfile.TemporaryDirectory(prefix="zn-othello-fork-"))
                shutil.copytree(home, folders[-1].name, dirs_exist_ok=True)
            self._org.close()
            self._org = wake(home)
            for folder in folders:
                twin = copy.copy(self)
                twin._org, twin._tmp_dir = wake(Path(folder.name)), folder
                twin._after_fork()
                twin.reset_gate_telemetry()
                twin.reset_game()
                replicas.append(twin)
        except BaseException:
            for twin in replicas:
                twin.close()
            for folder in folders:
                folder.cleanup()
            raise
        self.reset_game()
        return replicas

    def _after_fork(self) -> None:
        """Give a replica its own copy of whatever adapters of one organism share."""

    def _live_current_move(self, slot: int) -> None:
        """Live `(question, move)` as one lesson. A frozen organism only answers, so it is skipped."""
        self._leaf_id += 1
        out, _ = self._org.step_observe(
            lifetime=self._lifetime,
            leaf_id=self._leaf_id,
            key=self._ctx.tolist(),
            val=self._anchors[slot].tolist(),
        )
        self.online_motion_l1 += int(out.motion_l1)
        self.free_capital_final = float(self._org.free_capital())


class MatchedU8OthelloEngine(_MatchedCoreMixin, LivingU8OthelloEngine):
    """The harness's U8 adapter at `hold_margin >= 0.01`, with canonical slots and gate telemetry."""

    def __init__(self, cfg: MatchedU8Config, name: Optional[str] = None) -> None:
        super().__init__(cfg, name=name)
        self._check_matched_cfg()
        self.reset_gate_telemetry()

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        super().fit_transcripts(self._assign_slots(train_games, int(vocab_size)), vocab_size=vocab_size)

    def observe_move(self, sym: int) -> None:
        if self.cfg.live_context and self.is_living:
            self._live_current_move(int(self._slot_of[int(sym)]))
        self._ask_only(sym)

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        p, diag = super().predict_next_distribution()
        return p[self._slot_of], diag

    def predict_from_state(self, state: np.ndarray) -> Optional[np.ndarray]:
        return super().predict_from_state(state)[self._slot_of]

    def diagnostics(self) -> Dict[str, Any]:
        self.sync_with_organism()
        return {
            **super().diagnostics(),
            "core": "u8",
            "hold_margin": float(self.cfg.hold_margin),
            "canonical_slots": bool(self.cfg.canonical_slots),
            "gate": "global",
            "gate_telemetry": self.gate_telemetry(),
        }


# --------------------------------------------------------------------------- #
# U9
# --------------------------------------------------------------------------- #


class LivingU9OthelloEngine(_MatchedCoreMixin, LivingU8OthelloEngine):
    """
    Frozen U9 kernel driven only by anonymous move streams.

    Look-ahead voice: for every candidate `w` the kernel is asked how much the best way of at most
    `look_horizon` bonds from the present question to `w` is worth (`best`, a share of 10^9). The
    answer tilts the readout by the organism's own sharpness: `p(w) ~ p(w) * exp(beta * worth(w))`.
    There is no extra gain to tune, and with `look_horizon = 0` the readout is unchanged bit for bit.
    It acts on the direct readout only. Beside a habit the gate alone decides how much is said.

    `read_view(...)` returns the same organism read with other switches. Views share every bond and
    lesson with their owner, so a difference between two views is caused by the switch alone.
    """

    def __init__(self, cfg: LivingU9Config, name: Optional[str] = None) -> None:
        super().__init__(cfg, name=name or f"u9_{cfg.mode}")
        self._check_matched_cfg()
        _require(cfg.gate in GATE_MASKS, f"Unknown gate: {cfg.gate}")
        _require(0 <= int(cfg.look_horizon) <= 16, "look_horizon out of range [0, 16]")
        _require(0 <= int(cfg.role_slots) <= 2, "role_slots out of range [0, 2]")
        _require(cfg.dim >= NUM_PLAYABLE + 1 + cfg.role_slots, "dim too small for orthogonal role names")
        _require(cfg.use_complete_graph, "The U9 adapter needs the complete bond graph")
        self._role_names: Optional[np.ndarray] = None
        self._is_view = False
        # Shared with every view, so they agree on which organism state a cached look belongs to.
        # `role_fillers`: slots of the moves that the roles were taught in the organism's current game.
        self._shared: Dict[str, Any] = {"version": 0, "look": {}, "role_fillers": ()}
        self.reset_gate_telemetry()

    # -- switches ----------------------------------------------------------- #

    def _switch_mask(self) -> int:
        """Bits for `step_predict_cut` as configured. The gate bits are not allowed there."""
        mask = 0 if self.cfg.situation else U7_CUT_SITUATION
        return mask | (0 if self.cfg.speak_roles else U7_CUT_ROLE)

    def _roles_are_current(self) -> bool:
        """Do all role slots name this reader's own last moves, as taught in this very game?"""
        R = int(self.cfg.role_slots)
        own = tuple(reversed(self._hist_syms[-R:])) if R else ()
        return len(own) == R and own == self._shared["role_fillers"]

    def _read_mask(self) -> int:
        """Bits in force now: the roles stay silent until every slot is refreshed in the current game."""
        mask = self._switch_mask()
        return mask if self._roles_are_current() else mask | U7_CUT_ROLE

    def active_role_fillers(self) -> Tuple[int, ...]:
        """Tokens that the roles speak for in the next read: `(last, before last)`, or none while silent."""
        if int(self.cfg.role_slots) == 0 or self._read_mask() & U7_CUT_ROLE:
            return ()
        token_of = np.argsort(self._slot_of)
        return tuple(int(token_of[s]) for s in self._shared["role_fillers"])

    def _arbitration_mask(self) -> int:
        return self._read_mask() | GATE_MASKS[self.cfg.gate]

    def _gate_name(self) -> str:
        return str(self.cfg.gate)

    def reset_game(self) -> None:
        super().reset_game()
        if not self._is_view:
            self._shared["role_fillers"] = ()

    def _after_fork(self) -> None:
        self._shared = {"version": 0, "look": {}, "role_fillers": ()}

    def read_view(self, name: str, **changes: Any) -> "LivingU9OthelloEngine":
        _require(self._org is not None, "Fit the organism before taking a view of it")
        _require(set(changes) <= _READ_FIELDS, f"Not read-only fields: {sorted(set(changes) - _READ_FIELDS)}")
        view = copy.copy(self)
        view.cfg = replace(self.cfg, **changes)
        _require(view.cfg.gate in GATE_MASKS, f"Unknown gate: {view.cfg.gate}")
        view.name = name
        view._is_view = True
        view._owner = self._owner or self
        view.reset_gate_telemetry()
        view.reset_game()
        return view

    # -- birth and lessons --------------------------------------------------- #

    def _init_fresh_organism(self, vocab_size: int) -> Path:
        _require(not self._is_view, "A view cannot be fitted")
        self.close()
        V, R = int(vocab_size), int(self.cfg.role_slots)
        self.vocab_size = V
        self._u7, self._lib_path, self._build_id = load_frozen_u9_module(self.cfg.u9_root)
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="zn-othello-u9-")
        cust_path = Path(self._tmp_dir.name) / "custody"

        # The same anchors as U8 for the same `anchor_seed`; role names use further columns.
        q_orth = sample_haar_orthogonal(self.cfg.dim, np.random.default_rng(int(self.cfg.anchor_seed)))
        self._anchors = q_orth[:, :V].T.copy()
        self._bos_vec = q_orth[:, V].copy()
        self._role_names = q_orth[:, V + 1 : V + 1 + R].T.copy()

        mode_offset = {"living": 1, "frozen_birth": 2, "shuffled_order": 3, "frozen_post_train": 4}[self.cfg.mode]
        self._lifetime = 70000 + mode_offset
        freeze = 1 if self.cfg.mode in ("frozen_birth", "frozen_post_train") else 0
        c = self._build_u8_cfg(self._lifetime, freeze_at_wake=freeze)
        c.roles = R
        c.e_cap = (V * (V - 1)) // 2 + R * V
        self._org = self._u7.OrganismU7.create(
            c, cust_path, expected_build_id=self._build_id, lib_path=self._lib_path
        )
        # The first `roles` sites are the roles, so places start at site R.
        for r in range(R):
            self._org.admit_site(V + r, self._role_names[r].tolist())
        for s in range(V):
            self._org.admit_site(s, self._anchors[s].tolist())
        k0 = int(self.cfg.init_k_grid)
        for r in range(R):
            for s in range(V):
                self._org.add_edge(r, R + s, k0, 0)
        for i in range(V):
            for j in range(i + 1, V):
                self._org.add_edge(R + i, R + j, k0, 0)
        self.free_capital_init = float(self._org.free_capital())
        if self.cfg.mode == "frozen_birth":
            self._wake_with_reflection(cust_path)
            self.woken_mode_code = 1
        self._changed()
        return cust_path

    def _changed(self) -> None:
        self._shared["version"] += 1
        self._shared["look"].clear()

    def _fill_roles(self, last: int, before_last: Optional[int]) -> int:
        """Lessons "the last move was a" and "the one before was b", in the names of the roles."""
        moved = 0
        for r, sym in list(enumerate((last, before_last)))[: int(self.cfg.role_slots)]:
            if sym is None:
                continue
            self._leaf_id += 1
            out, _ = self._org.step_observe(
                lifetime=self._lifetime,
                leaf_id=self._leaf_id,
                key=self._role_names[r].tolist(),
                val=self._anchors[int(sym)].tolist(),
            )
            moved += int(out.motion_l1)
        taught = (last,) if before_last is None else (last, before_last)
        self._shared["role_fillers"] = tuple(int(s) for s in taught[: int(self.cfg.role_slots)])
        return moved

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        games = self._assign_slots(train_games, int(vocab_size))
        if int(self.cfg.role_slots) == 0:
            super().fit_transcripts(games, vocab_size=vocab_size)
        else:
            _require(self.cfg.mode == "living", "Role slots are only driven in living mode")
            self._init_fresh_organism(vocab_size)
            self.fit_motion_l1, self._leaf_id, self._ticket_serial = 0, 0, 0
            for g in games:
                self.reset_game()
                before: Optional[int] = None
                for y in g:
                    self._leaf_id += 1
                    out, _ = self._org.step_observe(
                        lifetime=self._lifetime,
                        leaf_id=self._leaf_id,
                        key=self._ctx.tolist(),
                        val=self._anchors[y].tolist(),
                    )
                    self.fit_motion_l1 += int(out.motion_l1) + self._fill_roles(y, before)
                    before = y
                    LivingU8OthelloEngine.observe_move(self, y)
            self.free_capital_post_fit = float(self._org.free_capital())
            self.free_capital_final = self.free_capital_post_fit
            self.reset_game()
        self._changed()

    def observe_move(self, sym: int) -> None:
        """Views only move their own question; the owner alone lives lessons."""
        if self.cfg.live_context and self.is_living and not self._is_view:
            before, slot = self._last_obs_sym, int(self._slot_of[int(sym)])
            self._live_current_move(slot)
            self.online_motion_l1 += self._fill_roles(slot, before)
            self.free_capital_final = float(self._org.free_capital())
            self._changed()
        self._ask_only(sym)

    def adapt_feedback(
        self,
        *,
        chosen_sym: int,
        is_legal: bool,
        actual_legal_sym: Optional[int] = None,
    ) -> Dict[str, float]:
        _require(not self._is_view, "A read-only view cannot take feedback")
        _require(int(self.cfg.role_slots) == 0, "Feedback is not wired for role slots")
        out = super().adapt_feedback(
            chosen_sym=chosen_sym, is_legal=is_legal, actual_legal_sym=actual_legal_sym
        )
        self._changed()
        return out

    # -- reads --------------------------------------------------------------- #

    def look_ahead_worth(self, query: np.ndarray) -> np.ndarray:
        """Worth in [0, 1] of the best way of at most `look_horizon` bonds to each slot."""
        horizon = int(self.cfg.look_horizon)
        if horizon == 0:
            return np.zeros(self.vocab_size, dtype=np.float64)
        key = (self._shared["version"], horizon, query.tobytes())
        cache = self._shared["look"]
        if key not in cache:
            start = query.tolist()
            grid = [self._org.look_ahead(start, a.tolist(), horizon=horizon)[0].best for a in self._anchors]
            cache[key] = np.asarray(grid, dtype=np.float64) / 1e9
        return cache[key]

    def _read(self, query: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        _, _, margin, raw = self._org.step_predict_cut(query.tolist(), read_cut_mask=self._read_mask())
        R = int(self.cfg.role_slots)
        p_raw = np.asarray(raw[R : R + self.vocab_size], dtype=np.float64)
        p = _normalize_prob_dist(p_raw)
        worth = self.look_ahead_worth(query)
        if bool(np.any(worth > 0.0)):
            p = _normalize_prob_dist(p * np.exp(float(self.cfg.beta) * worth))
        diag = {
            "raw_negative_count": int(np.sum(p_raw < -1e-15)),
            "min_raw_score": float(np.min(p_raw)),
            "u8_margin": float(margin),
        }
        if R:
            diag["active_role_fillers"] = self.active_role_fillers()
        return p[self._slot_of], diag

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        _require(self._org is not None and self._ctx is not None, "U9 engine not fitted")
        return self._read(self._ctx)

    def predict_from_state(self, state: np.ndarray) -> Optional[np.ndarray]:
        _require(self._org is not None, "U9 engine not fitted")
        return self._read(_normalize_vec(state))[0]

    def diagnostics(self) -> Dict[str, Any]:
        self.sync_with_organism()
        renamed = {k.replace("u8_", "u9_", 1): v for k, v in super().diagnostics().items()}
        return {
            **renamed,
            "core": "u9",
            "hold_margin": float(self.cfg.hold_margin),
            "canonical_slots": bool(self.cfg.canonical_slots),
            "situation": bool(self.cfg.situation),
            "gate": str(self.cfg.gate),
            "look_horizon": int(self.cfg.look_horizon),
            "role_slots": int(self.cfg.role_slots),
            "speak_roles": bool(self.cfg.speak_roles),
            "read_mask": int(self._switch_mask()),
            "arbitration_mask": int(self._switch_mask() | GATE_MASKS[self.cfg.gate]),
            "is_read_view": bool(self._is_view),
            "gate_telemetry": self.gate_telemetry(),
        }

    def close(self) -> None:
        if getattr(self, "_is_view", False):
            self._org, self._tmp_dir = None, None  # the owner closes the organism
            return
        super().close()


# --------------------------------------------------------------------------- #
# Arms with a habit
# --------------------------------------------------------------------------- #


class BornPlusCoreEngine(BornPlusU8Engine):
    """Born-QMPS habit arbitrated by either core's own gate (`BornPlusU8Engine` host code)."""

    def __init__(
        self,
        born_engine: BornQMPSHankelEngine,
        core_engine: LivingU8OthelloEngine,
        *,
        name: str,
    ) -> None:
        _require(isinstance(core_engine, _MatchedCoreMixin), "Core engine must be a matched adapter")
        super().__init__(born_engine, core_engine, name=name)


class UnigramHabitU9Engine(OthelloEngine):
    """
    Standalone gate probe. Without a habit U9 has no gate at all, so the per-word against global
    contrast needs one. This is the plainest: how common each anonymous token was in the games
    this very organism was fitted on.
    """

    def __init__(self, core: LivingU9OthelloEngine, fit_games: Sequence[Sequence[int]], *, name: str) -> None:
        self.core = core
        self.name = name
        self.is_living = bool(core.is_living)
        counts = np.ones(core.vocab_size, dtype=np.float64)
        for g in fit_games[: core.cfg.max_fit_games]:
            for s in g:
                counts[int(s)] += 1.0
        self.habit = counts / float(np.sum(counts))

    def reset_game(self) -> None:
        self.core.reset_game()

    def observe_move(self, sym: int) -> None:
        self.core.observe_move(sym)

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self.core.predict_arbitrated_with_prior(self.habit)

    def diagnostics(self) -> Dict[str, Any]:
        return {"name": self.name, "is_living": self.is_living, "u9": self.core.diagnostics()}
