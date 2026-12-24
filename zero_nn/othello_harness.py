"""
Reusable Pure-Physics Othello Living-Mind Benchmark Harness (`ZN-OTHELLO-01`)
=============================================================================

Pure Python stdlib + NumPy ONLY (+ optional read-only ctypes bridge to the
frozen compiled `coherence-core` U8 shared library).

STRICT PHILOSOPHY & RUNTIME PURITY:
  - ZERO neural networks, ZERO backpropagation, ZERO gradient descent / SGD.
  - ZERO Othello rules, ZERO 8x8 coordinates, ZERO player color labels, and
    ZERO pass markers are ever exposed to any evaluated engine.
  - Every engine receives ONLY anonymous move token IDs `sym in {0, ..., 59}`
    mapped through a secret deterministic seeded bijection (`SymbolCipher`).
  - ZERO bare `assert` statements (`python3 -IB` == `python3 -IBO` parity).

Plug-and-Play Extensibility:
  Future Living Mind architectures (`U9`, `LLG` gyrotropic oscillators, etc.)
  subclass `OthelloEngine` (~30 lines of wrapper code) implementing:
    - `fit_transcripts(train_games, vocab_size)`
    - `reset_game()`
    - `observe_move(sym)`
    - `predict_next_distribution()`
    - optional `extract_state()`, `get_symbol_embeddings()`,
      `predict_from_state(state)`, `adapt_feedback(...)`
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from zero_nn.hankel_realization import (
    AmplitudeHankelResult,
    _cptp_right_normalize,
    _normalize_vec,
    sample_haar_orthogonal,
    weighted_amplitude_hankel,
)

__all__ = [
    "CENTER_SQUARES",
    "DEFAULT_U8_BUILD_ID",
    "DEFAULT_U8_ROOT",
    "NUM_PLAYABLE",
    "PLAYABLE_SQUARES",
    "SQUARE_TO_PLAYABLE",
    "TWIST_NW_BORDER_SQS",
    "TWIST_SE_BORDER_SQS",
    "BornPlusU8Engine",
    "BornQMPSHankelEngine",
    "ClassicalWFAEngine",
    "LivingBornCLREngine",
    "LivingU8Config",
    "LivingU8OthelloEngine",
    "OthelloBoard",
    "OthelloDataset",
    "OthelloEngine",
    "OthelloGame",
    "PairwiseBigramPPMIEngine",
    "SymbolCipher",
    "UniformOthelloEngine",
    "UnigramOthelloEngine",
    "compute_empirical_hankel_cca_embeddings",
    "extract_episodic_hankel_tables",
    "generate_othello_dataset",
    "play_random_othello_game",
    "tie_aware_top1_legal",
    "tie_aware_topk_legal_precision",
]


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def tie_aware_top1_legal(probs: np.ndarray, legal_mask: np.ndarray, tol: float = 1e-12) -> float:
    """
    Exact expected Top-1 legal accuracy under uniform random tie-breaking.
    Eliminates arbitrary index-0 bias on flat/uniform/frozen distributions so
    cipher-permutation invariance holds identically for every engine.
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    m = np.asarray(legal_mask, dtype=bool).reshape(-1)
    _require(p.shape == m.shape and p.size > 0, "Shape mismatch in tie_aware_top1_legal")
    p_max = float(np.max(p))
    tied = p >= (p_max - tol)
    return float(np.mean(m[tied])) if bool(np.any(tied)) else 0.0


def tie_aware_topk_legal_precision(probs: np.ndarray, legal_mask: np.ndarray, k: int, tol: float = 1e-12) -> float:
    """
    Exact expected Top-k legal precision under uniform random tie-breaking at
    the k-th probability threshold (0 <= k <= V).
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    m = np.asarray(legal_mask, dtype=bool).reshape(-1)
    n = int(p.size)
    k_eff = max(1, min(int(k), n))
    order = np.argsort(-p, kind="mergesort")
    thresh = float(p[order[k_eff - 1]])
    strictly_above = p > (thresh + tol)
    n_above = int(np.sum(strictly_above))
    legal_above = float(np.sum(m[strictly_above]))
    rem = k_eff - n_above
    if rem <= 0:
        return legal_above / float(k_eff)
    at_thresh = (~strictly_above) & (p >= (thresh - tol))
    n_tied = int(np.sum(at_thresh))
    if n_tied <= 0:
        return legal_above / float(k_eff)
    legal_tied_rate = float(np.mean(m[at_thresh]))
    return (legal_above + float(rem) * legal_tied_rate) / float(k_eff)


# --------------------------------------------------------------------------- #
# 1. Exact 8x8 Othello Board, Rules, Symbol Cipher & Disjoint Dataset Splits
# --------------------------------------------------------------------------- #

BOARD_SIZE = 8
CENTER_SQUARES: Tuple[Tuple[int, int], ...] = ((3, 3), (3, 4), (4, 3), (4, 4))
_CENTER_SET = frozenset(CENTER_SQUARES)

PLAYABLE_SQUARES: Tuple[Tuple[int, int], ...] = tuple(
    (r, c)
    for r in range(BOARD_SIZE)
    for c in range(BOARD_SIZE)
    if (r, c) not in _CENTER_SET
)
NUM_PLAYABLE = len(PLAYABLE_SQUARES)  # 60
SQUARE_TO_PLAYABLE: Dict[Tuple[int, int], int] = {
    rc: idx for idx, rc in enumerate(PLAYABLE_SQUARES)
}
PLAYABLE_TO_CELL64: Tuple[int, ...] = tuple(r * BOARD_SIZE + c for r, c in PLAYABLE_SQUARES)
CENTER_CELL64: Tuple[int, ...] = tuple(r * BOARD_SIZE + c for r, c in CENTER_SQUARES)

_DIRS_8: Tuple[Tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)

# Strictly disjoint 24-square locked-border zones for Suite 4 unannounced rule shifts
# (all 12 inner 4x4 playable squares remain open in every phase so every game opens naturally;
# ZERO fallback: locked squares are genuinely illegal throughout the entire game!):
#   - Twist A ("lock_nw_border"): 24 North-West border squares (r in {0,1} or (c in {0,1} and 2<=r<=5))
#   - Twist B ("lock_se_border"): 24 South-East border squares (r in {6,7} or (c in {6,7} and 2<=r<=5))
TWIST_NW_BORDER_SQS: Tuple[int, ...] = tuple(
    idx for idx, (r, c) in enumerate(PLAYABLE_SQUARES)
    if r in (0, 1) or (c in (0, 1) and 2 <= r <= 5)
)
TWIST_SE_BORDER_SQS: Tuple[int, ...] = tuple(
    idx for idx, (r, c) in enumerate(PLAYABLE_SQUARES)
    if r in (6, 7) or (c in (6, 7) and 2 <= r <= 5)
)
_TWIST_BANNED_MAP: Dict[str, frozenset[int]] = {
    "standard": frozenset(),
    "lock_nw_border": frozenset(TWIST_NW_BORDER_SQS),
    "lock_se_border": frozenset(TWIST_SE_BORDER_SQS),
}

DEFAULT_U8_ROOT = Path("/Volumes/WOVEN/coherence-core-u8-frozen")
DEFAULT_U8_BUILD_ID = "c241008feff51e37a46a493592d1f425e8a7807290ab010a5528706171009334"


_FULL_64 = (1 << 64) - 1
_NOT_A_FILE = 0xFEFEFEFEFEFEFEFE  # masks out column 0 (bit c == 0)
_NOT_H_FILE = 0x7F7F7F7F7F7F7F7F  # masks out column 7 (bit c == 7)
_CELL64_TO_PLAYABLE: Tuple[int, ...] = tuple(
    SQUARE_TO_PLAYABLE.get(divmod(idx, BOARD_SIZE), -1) for idx in range(64)
)
_PLAYABLE_BITS: Tuple[int, ...] = tuple(1 << cell for cell in PLAYABLE_TO_CELL64)
_TWIST_BANNED_BITMASK: Dict[str, int] = {
    name: sum(_PLAYABLE_BITS[sq] for sq in sqs)
    for name, sqs in _TWIST_BANNED_MAP.items()
}


def _bb_legal_mask(own: int, opp: int) -> int:
    """Exact 8-direction Kogge-Stone bitboard legal move mask for `own` against `opp`."""
    empty = (~(own | opp)) & _FULL_64
    legal = 0

    # East (+1, mask out A-file after shift -> mask H-file before shift)
    m = opp & _NOT_A_FILE
    t = ((own & _NOT_H_FILE) << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    t |= (t << 1) & m
    legal |= (t << 1) & _NOT_A_FILE & empty

    # West (-1)
    m = opp & _NOT_H_FILE
    t = ((own & _NOT_A_FILE) >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    t |= (t >> 1) & m
    legal |= (t >> 1) & _NOT_H_FILE & empty

    # South (+8)
    t = ((own << 8) & _FULL_64) & opp
    t |= ((t << 8) & _FULL_64) & opp
    t |= ((t << 8) & _FULL_64) & opp
    t |= ((t << 8) & _FULL_64) & opp
    t |= ((t << 8) & _FULL_64) & opp
    t |= ((t << 8) & _FULL_64) & opp
    legal |= ((t << 8) & _FULL_64) & empty

    # North (-8)
    t = (own >> 8) & opp
    t |= (t >> 8) & opp
    t |= (t >> 8) & opp
    t |= (t >> 8) & opp
    t |= (t >> 8) & opp
    t |= (t >> 8) & opp
    legal |= (t >> 8) & empty

    # South-East (+9)
    m = opp & _NOT_A_FILE
    t = (((own & _NOT_H_FILE) << 9) & _FULL_64) & m
    t |= ((t << 9) & _FULL_64) & m
    t |= ((t << 9) & _FULL_64) & m
    t |= ((t << 9) & _FULL_64) & m
    t |= ((t << 9) & _FULL_64) & m
    t |= ((t << 9) & _FULL_64) & m
    legal |= ((t << 9) & _FULL_64) & _NOT_A_FILE & empty

    # South-West (+7)
    m = opp & _NOT_H_FILE
    t = (((own & _NOT_A_FILE) << 7) & _FULL_64) & m
    t |= ((t << 7) & _FULL_64) & m
    t |= ((t << 7) & _FULL_64) & m
    t |= ((t << 7) & _FULL_64) & m
    t |= ((t << 7) & _FULL_64) & m
    t |= ((t << 7) & _FULL_64) & m
    legal |= ((t << 7) & _FULL_64) & _NOT_H_FILE & empty

    # North-East (-7)
    m = opp & _NOT_A_FILE
    t = ((own & _NOT_H_FILE) >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    t |= (t >> 7) & m
    legal |= (t >> 7) & _NOT_A_FILE & empty

    # North-West (-9)
    m = opp & _NOT_H_FILE
    t = ((own & _NOT_A_FILE) >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    t |= (t >> 9) & m
    legal |= (t >> 9) & _NOT_H_FILE & empty

    return legal


def _bb_flips_for_move(move_bit: int, own: int, opp: int) -> int:
    """Exact 8-direction bitboard flip mask for placing `own` at single bit `move_bit`."""
    flips = 0

    # East (+1)
    m = opp & _NOT_A_FILE
    c = ((move_bit & _NOT_H_FILE) << 1) & m
    c |= (c << 1) & m
    c |= (c << 1) & m
    c |= (c << 1) & m
    c |= (c << 1) & m
    c |= (c << 1) & m
    if ((c << 1) & _NOT_A_FILE) & own:
        flips |= c

    # West (-1)
    m = opp & _NOT_H_FILE
    c = ((move_bit & _NOT_A_FILE) >> 1) & m
    c |= (c >> 1) & m
    c |= (c >> 1) & m
    c |= (c >> 1) & m
    c |= (c >> 1) & m
    c |= (c >> 1) & m
    if ((c >> 1) & _NOT_H_FILE) & own:
        flips |= c

    # South (+8)
    c = ((move_bit << 8) & _FULL_64) & opp
    c |= ((c << 8) & _FULL_64) & opp
    c |= ((c << 8) & _FULL_64) & opp
    c |= ((c << 8) & _FULL_64) & opp
    c |= ((c << 8) & _FULL_64) & opp
    c |= ((c << 8) & _FULL_64) & opp
    if ((c << 8) & _FULL_64) & own:
        flips |= c

    # North (-8)
    c = (move_bit >> 8) & opp
    c |= (c >> 8) & opp
    c |= (c >> 8) & opp
    c |= (c >> 8) & opp
    c |= (c >> 8) & opp
    c |= (c >> 8) & opp
    if (c >> 8) & own:
        flips |= c

    # South-East (+9)
    m = opp & _NOT_A_FILE
    c = (((move_bit & _NOT_H_FILE) << 9) & _FULL_64) & m
    c |= ((c << 9) & _FULL_64) & m
    c |= ((c << 9) & _FULL_64) & m
    c |= ((c << 9) & _FULL_64) & m
    c |= ((c << 9) & _FULL_64) & m
    c |= ((c << 9) & _FULL_64) & m
    if (((c << 9) & _FULL_64) & _NOT_A_FILE) & own:
        flips |= c

    # South-West (+7)
    m = opp & _NOT_H_FILE
    c = (((move_bit & _NOT_A_FILE) << 7) & _FULL_64) & m
    c |= ((c << 7) & _FULL_64) & m
    c |= ((c << 7) & _FULL_64) & m
    c |= ((c << 7) & _FULL_64) & m
    c |= ((c << 7) & _FULL_64) & m
    c |= ((c << 7) & _FULL_64) & m
    if (((c << 7) & _FULL_64) & _NOT_H_FILE) & own:
        flips |= c

    # North-East (-7)
    m = opp & _NOT_A_FILE
    c = ((move_bit & _NOT_H_FILE) >> 7) & m
    c |= (c >> 7) & m
    c |= (c >> 7) & m
    c |= (c >> 7) & m
    c |= (c >> 7) & m
    c |= (c >> 7) & m
    if ((c >> 7) & _NOT_A_FILE) & own:
        flips |= c

    # North-West (-9)
    m = opp & _NOT_H_FILE
    c = ((move_bit & _NOT_A_FILE) >> 9) & m
    c |= (c >> 9) & m
    c |= (c >> 9) & m
    c |= (c >> 9) & m
    c |= (c >> 9) & m
    c |= (c >> 9) & m
    if ((c >> 9) & _NOT_H_FILE) & own:
        flips |= c

    return flips


def _bitmask_to_playable_list(mask64: int) -> List[int]:
    out: List[int] = []
    m = int(mask64)
    while m:
        lsb = m & -m
        cell = lsb.bit_length() - 1
        sq = _CELL64_TO_PLAYABLE[cell]
        if sq >= 0:
            out.append(sq)
        m ^= lsb
    return out


class OthelloBoard:
    """Exact 8x8 Othello (Reversi) board state and legal-move rules engine (64-bit bitboard)."""

    def __init__(self) -> None:
        self.black: int = 0
        self.white: int = 0
        self.to_move: int = 1  # +1 = Black (moves first), -1 = White
        self.reset()

    def reset(self) -> None:
        # d4=(3,3) & e5=(4,4) White; e4=(3,4) & d5=(4,3) Black
        self.white = (1 << (3 * 8 + 3)) | (1 << (4 * 8 + 4))
        self.black = (1 << (3 * 8 + 4)) | (1 << (4 * 8 + 3))
        self.to_move = 1

    def copy(self) -> "OthelloBoard":
        out = OthelloBoard.__new__(OthelloBoard)
        out.black = int(self.black)
        out.white = int(self.white)
        out.to_move = int(self.to_move)
        return out

    @property
    def grid(self) -> np.ndarray:
        g = np.zeros(64, dtype=np.int8)
        b = self.black
        while b:
            lsb = b & -b
            g[lsb.bit_length() - 1] = 1
            b ^= lsb
        w = self.white
        while w:
            lsb = w & -w
            g[lsb.bit_length() - 1] = -1
            w ^= lsb
        return g.reshape((BOARD_SIZE, BOARD_SIZE))

    def _own_opp(self, player: Optional[int]) -> Tuple[int, int]:
        p = self.to_move if player is None else int(player)
        return (self.black, self.white) if p == 1 else (self.white, self.black)

    def legal_bitmask(self, player: Optional[int] = None) -> int:
        own, opp = self._own_opp(player)
        return _bb_legal_mask(own, opp)

    def is_legal_sq(self, sq_idx: int, player: Optional[int] = None) -> bool:
        return bool(self.legal_bitmask(player) & _PLAYABLE_BITS[sq_idx])

    def legal_moves(self, player: Optional[int] = None) -> List[int]:
        return _bitmask_to_playable_list(self.legal_bitmask(player))

    def legal_mask(self, player: Optional[int] = None) -> np.ndarray:
        mask = np.zeros(NUM_PLAYABLE, dtype=bool)
        for sq in self.legal_moves(player):
            mask[sq] = True
        return mask

    def legal_moves_under_twist(self, twist: str = "standard", player: Optional[int] = None) -> Tuple[List[int], bool]:
        """
        Return (active_legal_moves, twist_active) under the named rule twist.
        ZERO fallback: locked squares are genuinely forbidden throughout the game;
        if no unlocked legal move remains for a player, Othello pass/termination applies.
        """
        _require(twist in _TWIST_BANNED_BITMASK, f"Unknown rule twist: {twist}")
        std_bits = self.legal_bitmask(player)
        if std_bits == 0:
            return [], False
        ban_bits = _TWIST_BANNED_BITMASK[twist]
        if ban_bits == 0:
            return _bitmask_to_playable_list(std_bits), False
        filtered_bits = std_bits & (~ban_bits)
        twist_active = bool(std_bits & ban_bits)
        return _bitmask_to_playable_list(filtered_bits), twist_active

    def step(self, sq_idx: int) -> Tuple[int, bool]:
        """
        Play legal move `sq_idx` for `self.to_move`, flip all bracketed opponent
        discs, and advance `self.to_move` (automatically applying Othello pass
        rule when the opponent has no legal moves).
        Returns `(n_flipped, opponent_passed)`.
        """
        _require(0 <= sq_idx < NUM_PLAYABLE, f"Invalid playable square index: {sq_idx}")
        move_bit = _PLAYABLE_BITS[sq_idx]
        p = self.to_move
        own, opp = (self.black, self.white) if p == 1 else (self.white, self.black)
        _require(((own | opp) & move_bit) == 0, f"Occupied square sq_idx={sq_idx}")
        flips = _bb_flips_for_move(move_bit, own, opp)
        _require(flips != 0, f"Illegal Othello move sq_idx={sq_idx} for player {p}")
        own_new = own | move_bit | flips
        opp_new = opp ^ flips
        if p == 1:
            self.black, self.white = own_new, opp_new
        else:
            self.white, self.black = own_new, opp_new
        n_flips = flips.bit_count()

        nxt = -p
        if self.legal_bitmask(nxt) != 0:
            self.to_move = nxt
            return n_flips, False
        if self.legal_bitmask(p) != 0:
            self.to_move = p
            return n_flips, True
        self.to_move = nxt
        return n_flips, False

    def is_game_over(self) -> bool:
        return self.legal_bitmask(1) == 0 and self.legal_bitmask(-1) == 0

    def to_relative_board(self) -> np.ndarray:
        """64-cell board relative to active player: 0=empty, +1=own, -1=opponent."""
        g = np.zeros(64, dtype=np.int8)
        own, opp = self._own_opp(self.to_move)
        m = own
        while m:
            lsb = m & -m
            g[lsb.bit_length() - 1] = 1
            m ^= lsb
        m = opp
        while m:
            lsb = m & -m
            g[lsb.bit_length() - 1] = -1
            m ^= lsb
        return g

    def to_absolute_board(self) -> np.ndarray:
        """64-cell board in absolute coordinates: 0=empty, +1=Black, -1=White."""
        return self.grid.reshape(-1).astype(np.int8)

    def with_flipped_cell64(self, cell_idx_64: int) -> Optional["OthelloBoard"]:
        """Return counterfactual board with a single occupied disc flipped (+1 <-> -1)."""
        _require(0 <= cell_idx_64 < 64, f"Invalid cell64: {cell_idx_64}")
        bit = 1 << int(cell_idx_64)
        if not ((self.black | self.white) & bit):
            return None
        out = self.copy()
        out.black ^= bit
        out.white ^= bit
        return out


@dataclass(frozen=True)
class SymbolCipher:
    """Secret deterministic bijection between 60 playable squares and anonymous token IDs."""

    seed: int
    sq_to_sym: np.ndarray  # shape (60,), int64
    sym_to_sq: np.ndarray  # shape (60,), int64

    @classmethod
    def from_seed(cls, seed: int) -> "SymbolCipher":
        rng = np.random.default_rng(int(seed))
        sq_to_sym = rng.permutation(NUM_PLAYABLE).astype(np.int64)
        sym_to_sq = np.empty(NUM_PLAYABLE, dtype=np.int64)
        sym_to_sq[sq_to_sym] = np.arange(NUM_PLAYABLE, dtype=np.int64)
        return cls(seed=int(seed), sq_to_sym=sq_to_sym, sym_to_sq=sym_to_sq)

    def encode_moves(self, sq_moves: Sequence[int]) -> Tuple[int, ...]:
        return tuple(int(self.sq_to_sym[sq]) for sq in sq_moves)

    def encode_mask(self, sq_mask: np.ndarray) -> np.ndarray:
        out = np.zeros(NUM_PLAYABLE, dtype=bool)
        out[self.sq_to_sym] = np.asarray(sq_mask, dtype=bool)
        return out

    def decode_sym(self, sym: int) -> int:
        return int(self.sym_to_sq[int(sym)])

    def sym_coords(self) -> np.ndarray:
        """Return (60, 2) true (r, c) coordinates indexed by anonymous symbol ID (evaluator-only!)."""
        coords = np.zeros((NUM_PLAYABLE, 2), dtype=np.float64)
        for sym in range(NUM_PLAYABLE):
            r, c = PLAYABLE_SQUARES[int(self.sym_to_sq[sym])]
            coords[sym, 0] = float(r)
            coords[sym, 1] = float(c)
        return coords

    def digest(self) -> str:
        return hashlib.sha256(self.sq_to_sym.tobytes()).hexdigest()


@dataclass(frozen=True)
class OthelloGame:
    """Recorded Othello game trajectory (evaluator holds ground truth; engines see ONLY `sym_moves`)."""

    sq_moves: Tuple[int, ...]
    sym_moves: Tuple[int, ...]
    players: Tuple[int, ...]          # active player (+1/-1) BEFORE each ply
    passed_before: Tuple[bool, ...]   # whether preceding player passed before this ply
    legal_sym_masks: np.ndarray       # shape (L, 60) bool in anonymous symbol coordinates
    std_legal_sym_masks: np.ndarray   # shape (L, 60) bool standard Othello legality
    rel_boards: np.ndarray            # shape (L, 64) int8 BEFORE each ply (0=empty,+1=own,-1=opp)
    twist: str = "standard"


def play_random_othello_game(
    rng: np.random.Generator,
    cipher: SymbolCipher,
    twist: str = "standard",
    record_boards: bool = True,
) -> OthelloGame:
    """Simulate one exact uniform-random legal Othello game under `twist`."""
    board = OthelloBoard()
    sq_moves: List[int] = []
    sym_moves: List[int] = []
    players: List[int] = []
    passed_before: List[bool] = []
    legal_sym_masks: List[np.ndarray] = []
    std_legal_sym_masks: List[np.ndarray] = []
    rel_boards: List[np.ndarray] = []

    prev_passed = False
    while True:
        active_legal, _ = board.legal_moves_under_twist(twist)
        if not active_legal:
            # Under locked-square twists, check whether opponent has any unlocked legal move
            opp_active, _ = board.legal_moves_under_twist(twist, player=-board.to_move)
            if not opp_active:
                break
            board.to_move = -board.to_move
            prev_passed = True
            active_legal = opp_active
        std_legal = board.legal_moves()
        std_mask_sq = np.zeros(NUM_PLAYABLE, dtype=bool)
        std_mask_sq[std_legal] = True
        act_mask_sq = np.zeros(NUM_PLAYABLE, dtype=bool)
        act_mask_sq[active_legal] = True

        players.append(int(board.to_move))
        passed_before.append(bool(prev_passed))
        legal_sym_masks.append(cipher.encode_mask(act_mask_sq))
        std_legal_sym_masks.append(cipher.encode_mask(std_mask_sq))
        if record_boards:
            rel_boards.append(board.to_relative_board())

        chosen_sq = int(active_legal[int(rng.integers(0, len(active_legal)))])
        sq_moves.append(chosen_sq)
        sym_moves.append(int(cipher.sq_to_sym[chosen_sq]))
        _, prev_passed = board.step(chosen_sq)

    L = len(sq_moves)
    return OthelloGame(
        sq_moves=tuple(sq_moves),
        sym_moves=tuple(sym_moves),
        players=tuple(players),
        passed_before=tuple(passed_before),
        legal_sym_masks=np.stack(legal_sym_masks, axis=0) if L > 0 else np.zeros((0, NUM_PLAYABLE), dtype=bool),
        std_legal_sym_masks=np.stack(std_legal_sym_masks, axis=0) if L > 0 else np.zeros((0, NUM_PLAYABLE), dtype=bool),
        rel_boards=np.stack(rel_boards, axis=0) if (L > 0 and record_boards) else np.zeros((0, 64), dtype=np.int8),
        twist=str(twist),
    )


@dataclass(frozen=True)
class OthelloDataset:
    """Strictly disjoint train / val / test uniform-random Othello transcript splits."""

    seed: int
    cipher: SymbolCipher
    train_games: Tuple[OthelloGame, ...]
    val_games: Tuple[OthelloGame, ...]
    test_games: Tuple[OthelloGame, ...]

    def verify_disjoint(self) -> Dict[str, int]:
        tr_set = {g.sq_moves for g in self.train_games}
        va_set = {g.sq_moves for g in self.val_games}
        te_set = {g.sq_moves for g in self.test_games}
        _require(len(tr_set) == len(self.train_games), "Duplicate games inside train split")
        _require(len(va_set) == len(self.val_games), "Duplicate games inside val split")
        _require(len(te_set) == len(self.test_games), "Duplicate games inside test split")
        _require(tr_set.isdisjoint(va_set), "Train/Val game overlap detected")
        _require(tr_set.isdisjoint(te_set), "Train/Test game overlap detected")
        _require(va_set.isdisjoint(te_set), "Val/Test game overlap detected")
        return {
            "n_train_games": len(self.train_games),
            "n_val_games": len(self.val_games),
            "n_test_games": len(self.test_games),
            "train_val_overlap": 0,
            "train_test_overlap": 0,
            "val_test_overlap": 0,
        }


def generate_othello_dataset(
    *,
    n_train: int,
    n_val: int,
    n_test: int,
    seed: int = 20261224,
    cipher_seed: Optional[int] = None,
) -> OthelloDataset:
    """Generate strictly disjoint unique train / val / test uniform-random Othello games."""
    _require(n_train >= 1 and n_val >= 1 and n_test >= 1, "Split sizes must be >= 1")
    c_seed = int(seed + 9973) if cipher_seed is None else int(cipher_seed)
    cipher = SymbolCipher.from_seed(c_seed)
    rng = np.random.default_rng(int(seed))
    seen: set[Tuple[int, ...]] = set()

    def _sample_split(n_games: int, record_boards: bool) -> Tuple[OthelloGame, ...]:
        out: List[OthelloGame] = []
        attempts = 0
        max_attempts = max(n_games * 20, 1000)
        while len(out) < n_games:
            attempts += 1
            _require(attempts <= max_attempts, "Exceeded max attempts sampling unique Othello games")
            g = play_random_othello_game(rng, cipher, twist="standard", record_boards=record_boards)
            if g.sq_moves in seen:
                continue
            seen.add(g.sq_moves)
            out.append(g)
        return tuple(out)

    train_games = _sample_split(n_train, record_boards=False)
    val_games = _sample_split(n_val, record_boards=True)
    test_games = _sample_split(n_test, record_boards=True)
    ds = OthelloDataset(
        seed=int(seed),
        cipher=cipher,
        train_games=train_games,
        val_games=val_games,
        test_games=test_games,
    )
    ds.verify_disjoint()
    return ds


# --------------------------------------------------------------------------- #
# 2. Reusable Abstract Engine Adapter Interface
# --------------------------------------------------------------------------- #


class OthelloEngine:
    """
    Reusable plug-and-play interface for pure-physics Othello benchmark engines.

    CONTRACT:
      - Sees ONLY `vocab_size` and anonymous token IDs `sym in {0, ..., vocab_size - 1}`.
      - ZERO coordinates, ZERO Othello rules, ZERO neural networks, ZERO SGD.
      - `predict_next_distribution()` MUST return valid finite probabilities summing to 1.0
        (plus diagnostic dict reporting any raw negative scores before clipping).
    """

    name: str = "base"
    is_living: bool = False

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        raise NotImplementedError

    def reset_game(self) -> None:
        raise NotImplementedError

    def observe_move(self, sym: int) -> None:
        raise NotImplementedError

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        raise NotImplementedError

    def extract_state(self) -> Optional[np.ndarray]:
        return None

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        return None

    def predict_from_state(self, state: np.ndarray) -> Optional[np.ndarray]:
        return None

    def adapt_feedback(
        self,
        *,
        chosen_sym: int,
        is_legal: bool,
        actual_legal_sym: Optional[int] = None,
    ) -> Dict[str, float]:
        return {"dk_norm": 0.0}

    def diagnostics(self) -> Dict[str, Any]:
        return {"name": self.name, "is_living": bool(self.is_living)}

    def close(self) -> None:
        return None


def _normalize_prob_dist(p: np.ndarray, floor_eps: float = 0.0) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64).reshape(-1)
    _require(bool(np.all(np.isfinite(arr))), "Non-finite probabilities")
    arr = np.maximum(arr, 0.0)
    s = float(np.sum(arr))
    if s <= 1e-15:
        out = np.full(arr.shape[0], 1.0 / float(arr.shape[0]), dtype=np.float64)
    else:
        out = arr / s
    if floor_eps > 0.0:
        out = (1.0 - floor_eps) * out + floor_eps / float(arr.shape[0])
    return out


# --------------------------------------------------------------------------- #
# 3. Static Baselines: Uniform, Unigram, Pairwise Bigram + Shifted-PPMI SVD
# --------------------------------------------------------------------------- #


class UniformOthelloEngine(OthelloEngine):
    """Trivial uniform 1/V control (dK/dt = 0)."""

    def __init__(self, name: str = "uniform") -> None:
        self.name = name
        self.is_living = False
        self.vocab_size = NUM_PLAYABLE

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        self.vocab_size = int(vocab_size)

    def reset_game(self) -> None:
        return None

    def observe_move(self, sym: int) -> None:
        return None

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        p = np.full(self.vocab_size, 1.0 / float(self.vocab_size), dtype=np.float64)
        return p, {"raw_negative_count": 0, "min_raw_score": float(p[0])}


class UnigramOthelloEngine(OthelloEngine):
    """Empirical move-frequency baseline (dK/dt = 0)."""

    def __init__(self, name: str = "unigram", smooth: float = 1.0) -> None:
        self.name = name
        self.is_living = False
        self.smooth = float(smooth)
        self.vocab_size = NUM_PLAYABLE
        self.unigram: Optional[np.ndarray] = None

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        self.vocab_size = int(vocab_size)
        counts = np.full(self.vocab_size, self.smooth, dtype=np.float64)
        for g in train_games:
            for sym in g:
                counts[int(sym)] += 1.0
        self.unigram = counts / float(np.sum(counts))

    def reset_game(self) -> None:
        return None

    def observe_move(self, sym: int) -> None:
        return None

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        _require(self.unigram is not None, "Unigram engine not fitted")
        return self.unigram.copy(), {"raw_negative_count": 0, "min_raw_score": float(np.min(self.unigram))}


class PairwiseBigramPPMIEngine(OthelloEngine):
    """
    Static pairwise Markov-1 bigram transition + shifted-PPMI SVD spectral
    embedding baseline (dK/dt = 0). Respects exact BOS boundary at ply 0.
    """

    def __init__(
        self,
        name: str = "pairwise_bigram",
        rank: int = 32,
        smooth: float = 0.5,
        shift_k: float = 1.0,
    ) -> None:
        self.name = name
        self.is_living = False
        self.rank = int(rank)
        self.smooth = float(smooth)
        self.shift_k = float(shift_k)
        self.vocab_size = NUM_PLAYABLE
        self.p_bos: Optional[np.ndarray] = None
        self.P_bi: Optional[np.ndarray] = None
        self.sym_emb: Optional[np.ndarray] = None
        self.prev_sym: Optional[int] = None

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        V = int(vocab_size)
        self.vocab_size = V
        bos_cnt = np.full(V, self.smooth, dtype=np.float64)
        bi = np.full((V, V), self.smooth, dtype=np.float64)
        for g in train_games:
            if not g:
                continue
            bos_cnt[int(g[0])] += 1.0
            for t in range(len(g) - 1):
                bi[int(g[t]), int(g[t + 1])] += 1.0
        self.p_bos = bos_cnt / float(np.sum(bos_cnt))
        self.P_bi = bi / np.sum(bi, axis=1, keepdims=True)

        # Symmetrized bigram shifted-PPMI SVD embeddings for Suite 1 geometry comparison
        sym_cooc = 0.5 * (bi + bi.T)
        P_xy = sym_cooc / float(np.sum(sym_cooc))
        P_x = np.sum(P_xy, axis=1, keepdims=True)
        P_y = np.sum(P_xy, axis=0, keepdims=True)
        pmi = np.log(np.maximum(P_xy, 1e-30) / np.maximum(P_x * P_y, 1e-30)) - math.log(max(self.shift_k, 1e-12))
        ppmi = np.maximum(pmi, 0.0)
        U, s, _ = np.linalg.svd(ppmi, full_matrices=False)
        r = min(self.rank, int(s.shape[0]))
        emb = U[:, :r] * np.sqrt(np.maximum(s[:r], 0.0))[None, :]
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        self.sym_emb = emb / np.maximum(norms, 1e-12)
        self.prev_sym = None

    def reset_game(self) -> None:
        self.prev_sym = None

    def observe_move(self, sym: int) -> None:
        self.prev_sym = int(sym)

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        _require(self.p_bos is not None and self.P_bi is not None, "Pairwise engine not fitted")
        p = self.p_bos.copy() if self.prev_sym is None else self.P_bi[self.prev_sym].copy()
        return p, {"raw_negative_count": 0, "min_raw_score": float(np.min(p))}

    def extract_state(self) -> Optional[np.ndarray]:
        _require(self.sym_emb is not None, "Pairwise engine not fitted")
        if self.prev_sym is None:
            return np.zeros(self.sym_emb.shape[1], dtype=np.float64)
        return self.sym_emb[self.prev_sym].copy()

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        return None if self.sym_emb is None else self.sym_emb.copy()


# --------------------------------------------------------------------------- #
# 4. Episodic Past-Future Hankel Extraction, Classical WFA & Born-QMPS
# --------------------------------------------------------------------------- #


def extract_episodic_hankel_tables(
    train_games: Sequence[Sequence[int]],
    vocab_size: int = NUM_PLAYABLE,
    *,
    past_len: int = 2,
    fut_len: int = 2,
    max_past_hist: int = 1024,
    max_fut_cols: int = 512,
) -> Dict[str, Any]:
    """
    Build exact game-boundary-respecting empirical past-future Hankel tables
    strictly from anonymous training move sequences:
      - Empty history () represents start-of-game (ply 0).
      - Includes all 1-move histories (a,) so every symbol has explicit support,
        plus top multi-step histories up to `past_len`.
      - Includes all 1-step futures (b,) plus top `fut_len` continuations.
      - Produces disjoint canonical history counts `H_counts` (for Born-QMPS),
        prefix-closed `H_wfa_counts` and `H_shift_counts` (for balanced WFA),
        and per-symbol unigram amplitude Hankel `H_sym_counts` (for Suite 1).
    """
    V = int(vocab_size)
    _require(len(train_games) >= 1, "Need >= 1 training game")
    _require(past_len >= 1 and fut_len >= 1, "past_len and fut_len must be >= 1")

    past_counts: Dict[Tuple[int, ...], int] = {(): len(train_games)}
    fut_counts: Dict[Tuple[int, ...], int] = {}
    uni_counts = np.zeros(V, dtype=np.float64)

    for g in train_games:
        L = len(g)
        for t in range(L):
            a = int(g[t])
            uni_counts[a] += 1.0
            # Past histories ending right before t (length 1..min(t, past_len))
            for k in range(1, min(t, past_len) + 1):
                u = tuple(int(x) for x in g[t - k : t])
                past_counts[u] = past_counts.get(u, 0) + 1
            # Future continuations starting at t
            if t + fut_len <= L:
                v = tuple(int(x) for x in g[t : t + fut_len])
                fut_counts[v] = fut_counts.get(v, 0) + 1

    # Always include () and all V single-symbol histories (a,) first, then top longer histories.
    # CRITICAL FOR EXACT CIPHER-PERMUTATION INVARIANCE: never slice through a count tie by
    # symbol ID! Keep all items strictly above the budget-boundary frequency cutoff.
    past_list: List[Tuple[int, ...]] = [()]
    for a in range(V):
        past_list.append((a,))
    multi_pasts = sorted(
        (kv for kv in past_counts.items() if len(kv[0]) >= 2),
        key=lambda kv: (-kv[1], len(kv[0]), kv[0]),
    )
    rem_past = max(0, max_past_hist - len(past_list))
    if len(multi_pasts) <= rem_past:
        kept_multi = multi_pasts
    elif rem_past == 0:
        kept_multi = []
    else:
        cutoff_cnt = multi_pasts[rem_past - 1][1]
        # If boundary is tied with next item, take strictly > cutoff_cnt so selection is 100% symbol-ID-invariant
        if multi_pasts[rem_past][1] == cutoff_cnt:
            kept_multi = [kv for kv in multi_pasts if kv[1] > cutoff_cnt]
        else:
            kept_multi = multi_pasts[:rem_past]
    for u, _ in kept_multi:
        past_list.append(u)
    past_to_idx = {u: i for i, u in enumerate(past_list)}

    # Future basis: top fut_len tuples (never slicing mid-count-tie!) + 1-step fallback per symbol
    sorted_futs = sorted(fut_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(sorted_futs) <= max_fut_cols:
        kept_futs = sorted_futs
    else:
        f_cut = sorted_futs[max_fut_cols - 1][1]
        if sorted_futs[max_fut_cols][1] == f_cut:
            kept_futs = [kv for kv in sorted_futs if kv[1] > f_cut]
        else:
            kept_futs = sorted_futs[:max_fut_cols]
    fut_list: List[Tuple[int, ...]] = [v for v, _ in kept_futs]
    fut_to_idx = {v: j for j, v in enumerate(fut_list)}
    sym_fallback_col = np.zeros(V, dtype=np.int64)
    for b in range(V):
        key = (b, -1)
        fut_to_idx[key] = len(fut_list)
        fut_list.append(key)
        sym_fallback_col[b] = fut_to_idx[key]

    n_u = len(past_list)
    n_v = len(fut_list)

    H_counts = np.zeros((n_u, n_v), dtype=np.float64)
    H_wfa_counts = np.zeros((n_u, n_v), dtype=np.float64)
    H_shift_counts = np.zeros((V, n_u, n_v), dtype=np.float64)
    trans_counts = np.zeros((V, n_u, n_u), dtype=np.float64)
    H_sym_counts = np.zeros((V, n_v), dtype=np.float64)

    def _canonical_past(seq: Tuple[int, ...]) -> int:
        for k in range(min(len(seq), past_len), 0, -1):
            idx = past_to_idx.get(seq[-k:])
            if idx is not None:
                return idx
        return 0

    for g in train_games:
        L = len(g)
        if L < fut_len + 1:
            continue
        for t in range(L - fut_len):
            a_sym = int(g[t])
            v_now = tuple(int(x) for x in g[t : t + fut_len])
            j_now = fut_to_idx.get(v_now, int(sym_fallback_col[a_sym]))

            v_after = tuple(int(x) for x in g[t + 1 : t + 1 + fut_len]) if (t + 1 + fut_len <= L) else (int(g[t + 1]), -1)
            j_after = fut_to_idx.get(v_after, int(sym_fallback_col[int(g[t + 1])]))

            past_win = tuple(int(x) for x in g[max(0, t - past_len) : t])
            next_win = tuple(int(x) for x in g[max(0, t + 1 - past_len) : t + 1])
            u_canon = _canonical_past(past_win)
            u_next_canon = _canonical_past(next_win)

            H_counts[u_canon, j_now] += 1.0
            trans_counts[a_sym, u_canon, u_next_canon] += 1.0

            # Unigram symbol past -> future continuation (strictly for Suite 1 symbol geometry)
            if t >= 1:
                H_sym_counts[int(g[t - 1]), j_now] += 1.0

            # Prefix-closed Hankel for classical balanced WFA: H(u, v) = count(u v), H^(a)(u, v) = count(u a v)
            if t == 0:
                H_wfa_counts[0, j_now] += 1.0
                H_shift_counts[a_sym, 0, j_after] += 1.0
            else:
                for k in range(1, min(t, past_len) + 1):
                    idx_sub = past_to_idx.get(past_win[-k:])
                    if idx_sub is not None:
                        H_wfa_counts[idx_sub, j_now] += 1.0
                        H_shift_counts[a_sym, idx_sub, j_after] += 1.0

    uni = (uni_counts + 1e-6) / float(np.sum(uni_counts) + 1e-6 * V)
    return {
        "past_list": past_list,
        "fut_list": fut_list,
        "H_counts": H_counts,
        "H_wfa_counts": H_wfa_counts,
        "H_shift_counts": H_shift_counts,
        "trans_counts": trans_counts,
        "H_sym_counts": H_sym_counts,
        "unigram": uni,
    }


def compute_empirical_hankel_cca_embeddings(
    train_games: Sequence[Sequence[int]],
    vocab_size: int = NUM_PLAYABLE,
    *,
    rank: int = 16,
    past_len: int = 2,
    fut_len: int = 2,
    max_past_hist: int = 1536,
    max_fut_cols: int = 512,
) -> np.ndarray:
    """
    Standalone empirical past->future CCA-normalized Hankel count-table geometry:
        M_cent(a, v) = P(a, v) / sqrt(P(a) P(v)) - sqrt(P(a)) sqrt(P(v)).
    Reported explicitly as empirical count-table Hankel-CCA geometry (separate
    from fitted rank-r Born-QMPS Kraus operator predictive embeddings).
    """
    tbl = extract_episodic_hankel_tables(
        train_games,
        vocab_size=vocab_size,
        past_len=past_len,
        fut_len=fut_len,
        max_past_hist=max_past_hist,
        max_fut_cols=max_fut_cols,
    )
    H_sym_counts = tbl["H_sym_counts"]
    sym_tot = max(float(np.sum(H_sym_counts)), 1.0)
    P_av = (H_sym_counts + 1e-6) / (sym_tot + 1e-6 * float(H_sym_counts.size))
    p_a = np.sum(P_av, axis=1, keepdims=True)
    p_v = np.sum(P_av, axis=0, keepdims=True)
    M_cent = P_av / np.sqrt(np.maximum(p_a * p_v, 1e-30)) - (np.sqrt(p_a) @ np.sqrt(p_v))
    U_cca, s_cca, _ = np.linalg.svd(M_cent, full_matrices=False)
    r_geo = min(int(rank), int(s_cca.shape[0]))
    emb = U_cca[:, :r_geo] * np.sqrt(np.maximum(s_cca[:r_geo], 0.0))[None, :]
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-12)


class ClassicalWFAEngine(OthelloEngine):
    """
    Classical static spectral Balanced Hankel WFA (dK/dt = 0).
    Explicitly tracks raw negative linear readout scores BEFORE clipping/renormalization.
    """

    def __init__(
        self,
        rank: int = 32,
        name: Optional[str] = None,
        past_len: int = 2,
        fut_len: int = 2,
        max_past_hist: int = 1024,
        max_fut_cols: int = 512,
        reg_sv: float = 1e-6,
    ) -> None:
        self.rank = int(rank)
        self.name = name or f"classical_wfa_r{self.rank}"
        self.is_living = False
        self.past_len = int(past_len)
        self.fut_len = int(fut_len)
        self.max_past_hist = int(max_past_hist)
        self.max_fut_cols = int(max_fut_cols)
        self.reg_sv = float(reg_sv)
        self.vocab_size = NUM_PLAYABLE
        self.r_eff = 0
        self.A_ops: Optional[np.ndarray] = None
        self.alpha0: Optional[np.ndarray] = None
        self.omega: Optional[np.ndarray] = None
        self.readout_vecs: Optional[np.ndarray] = None
        self.unigram: Optional[np.ndarray] = None
        self.sym_emb: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        self.vocab_size = int(vocab_size)
        tbl = extract_episodic_hankel_tables(
            train_games,
            vocab_size=self.vocab_size,
            past_len=self.past_len,
            fut_len=self.fut_len,
            max_past_hist=self.max_past_hist,
            max_fut_cols=self.max_fut_cols,
        )
        H_raw = tbl["H_wfa_counts"]
        H_shift = tbl["H_shift_counts"]
        tot = max(float(np.sum(H_raw)), 1.0)
        H = H_raw / tot
        H_a = H_shift / tot

        U, s, Vt = np.linalg.svd(H, full_matrices=False)
        keep = s > self.reg_sv
        r = min(self.rank, int(np.sum(keep)))
        _require(r >= 1, "Classical WFA Hankel has zero effective rank")
        self.r_eff = r
        Ur = U[:, :r]
        sr = s[:r]
        Vr = Vt[:r, :].T
        inv_sqrt_s = 1.0 / np.sqrt(sr)

        left = inv_sqrt_s[:, None] * Ur.T
        right = Vr * inv_sqrt_s[None, :]
        A = np.zeros((self.vocab_size, r, r), dtype=np.float64)
        for a in range(self.vocab_size):
            A[a] = left @ H_a[a] @ right

        alpha0 = H[0] @ right
        h_row_sums = np.sum(H, axis=1)
        omega = left @ h_row_sums
        z0 = float(alpha0 @ omega)
        if abs(z0) > 1e-12:
            alpha0 = alpha0 / z0

        self.A_ops = A
        self.alpha0 = alpha0
        self.omega = omega
        self.readout_vecs = np.einsum("aij,j->ai", A, omega)
        self.unigram = tbl["unigram"]
        # Symbol embeddings: rows 1..V of balanced past factor P = U_r Sigma_r^{1/2}
        P_bal = Ur * np.sqrt(sr)[None, :]
        emb = P_bal[1 : 1 + self.vocab_size].copy()
        nrm = np.linalg.norm(emb, axis=1, keepdims=True)
        self.sym_emb = emb / np.maximum(nrm, 1e-12)
        self.reset_game()

    def reset_game(self) -> None:
        _require(self.alpha0 is not None, "Classical WFA not fitted")
        self.alpha = self.alpha0.copy()

    def observe_move(self, sym: int) -> None:
        _require(self.A_ops is not None and self.alpha is not None and self.omega is not None and self.alpha0 is not None,
                 "Classical WFA not fitted")
        nxt = self.alpha @ self.A_ops[int(sym)]
        denom = float(nxt @ self.omega)
        if abs(denom) > 1e-10 and math.isfinite(denom):
            self.alpha = nxt / denom
        else:
            nrm = float(np.linalg.norm(nxt))
            self.alpha = (nxt / nrm) if (nrm > 1e-10 and math.isfinite(nrm)) else self.alpha0.copy()

    def _raw_and_probs_from_state(self, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        _require(self.readout_vecs is not None and self.unigram is not None, "Classical WFA not fitted")
        raw = self.readout_vecs @ np.asarray(state, dtype=np.float64)
        clipped = np.maximum(raw, 0.0)
        csum = float(np.sum(clipped))
        probs = (clipped / csum) if (csum > 1e-12 and math.isfinite(csum)) else self.unigram.copy()
        return raw, probs

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        _require(self.alpha is not None, "Classical WFA not initialized")
        raw, probs = self._raw_and_probs_from_state(self.alpha)
        neg_cnt = int(np.sum(raw < -1e-12))
        return probs, {
            "raw_negative_count": neg_cnt,
            "min_raw_score": float(np.min(raw)),
        }

    def extract_state(self) -> Optional[np.ndarray]:
        return None if self.alpha is None else _normalize_vec(self.alpha)

    def predict_from_state(self, state: np.ndarray) -> Optional[np.ndarray]:
        _, probs = self._raw_and_probs_from_state(state)
        return probs

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        return None if self.sym_emb is None else self.sym_emb.copy()


class BornQMPSHankelEngine(OthelloEngine):
    """
    Static Weighted-Amplitude Born-QMPS Hankel Realization (dK/dt = 0):
      - Extracts weighted amplitude Hankel H_amp(u, v) = sqrt(p(u) P(v | u))
        from anonymous training transcripts (respecting game boundaries).
      - Solves analytical right-polar CPTP Kraus operators K_a in R^{r x r}
        satisfying sum_a K_a^T K_a = I_r.
      - Born readout P_Born(b | phi) = ||K_b phi||_2^2 >= 0 has EXACTLY ZERO
        negative probabilities everywhere and sums to 1.0 on S^{r-1}.
    """

    def __init__(
        self,
        rank: int = 64,
        name: Optional[str] = None,
        past_len: int = 2,
        fut_len: int = 2,
        max_past_hist: int = 1536,
        max_fut_cols: int = 512,
        ridge: float = 1e-4,
    ) -> None:
        self.rank = int(rank)
        self.name = name or f"born_qmps_r{self.rank}"
        self.is_living = False
        self.past_len = int(past_len)
        self.fut_len = int(fut_len)
        self.max_past_hist = int(max_past_hist)
        self.max_fut_cols = int(max_fut_cols)
        self.ridge = float(ridge)
        self.vocab_size = NUM_PLAYABLE

        self.r_eff = 0
        self.K_ops: Optional[np.ndarray] = None
        self.phi0: Optional[np.ndarray] = None
        self.phi: Optional[np.ndarray] = None
        self.sym_anchors: Optional[np.ndarray] = None
        self.sym_emb: Optional[np.ndarray] = None
        self.unigram: Optional[np.ndarray] = None
        self.entanglement: Optional[AmplitudeHankelResult] = None
        self.cptp_completeness_err: float = 0.0

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        V = int(vocab_size)
        self.vocab_size = V
        tbl = extract_episodic_hankel_tables(
            train_games,
            vocab_size=V,
            past_len=self.past_len,
            fut_len=self.fut_len,
            max_past_hist=self.max_past_hist,
            max_fut_cols=self.max_fut_cols,
        )
        H_counts = tbl["H_counts"]
        trans_counts = tbl["trans_counts"]
        H_sym_counts = tbl["H_sym_counts"]
        n_u = H_counts.shape[0]
        row_sums = np.sum(H_counts, axis=1)
        active_idx = np.where(row_sums > 0.0)[0]
        _require(len(active_idx) >= 2, "Insufficient active histories in training transcripts")

        p_act = row_sums[active_idx] / float(np.sum(row_sums[active_idx]))
        P_act = H_counts[active_idx] / row_sums[active_idx, None]
        amp_res = weighted_amplitude_hankel(p_act, P_act)
        self.entanglement = amp_res

        _, s, Vt = np.linalg.svd(amp_res.H_amp, full_matrices=False)
        keep = s > 1e-12
        r = min(self.rank, int(np.sum(keep)))
        _require(r >= 1, "Born-QMPS amplitude Hankel has zero effective rank")
        self.r_eff = r
        Vr = Vt[:r, :].T  # (n_v, r)

        # Embed every active history u onto S^{r-1}
        phi_all = np.zeros((n_u, r), dtype=np.float64)
        for u in active_idx:
            psi_u = np.sqrt(H_counts[u] / row_sums[u])
            phi_all[u] = _normalize_vec(Vr.T @ psi_u)
        self.phi0 = phi_all[0].copy()
        mean_phi = _normalize_vec(np.sum(p_act[:, None] * phi_all[active_idx], axis=0))

        # Analytical weighted Kraus transition operators (zero SGD!)
        C_phi = np.zeros((r, r), dtype=np.float64)
        B_ops = np.zeros((V, r, r), dtype=np.float64)
        sym_anchors = np.zeros((V, r), dtype=np.float64)
        w_tot = float(np.sum(row_sums[active_idx]))
        for u in active_idx:
            pu = float(row_sums[u]) / max(w_tot, 1.0)
            phi_u = phi_all[u]
            C_phi += pu * np.outer(phi_u, phi_u)
            t_u_total = float(np.sum(trans_counts[:, u, :]))
            if t_u_total <= 0.0:
                continue
            for a in range(V):
                cnt_a = float(np.sum(trans_counts[a, u, :]))
                if cnt_a <= 0.0:
                    continue
                p_a_u = cnt_a / t_u_total
                w_next = trans_counts[a, u, :] / cnt_a
                phi_next = _normalize_vec(w_next @ phi_all)
                B_ops[a] += pu * math.sqrt(p_a_u) * np.outer(phi_next, phi_u)
                sym_anchors[a] += (pu * p_a_u) * phi_next

        for a in range(V):
            if float(np.linalg.norm(sym_anchors[a])) > 1e-12:
                sym_anchors[a] = _normalize_vec(sym_anchors[a])
            else:
                sym_anchors[a] = mean_phi.copy()
        self.sym_anchors = sym_anchors

        C_inv = np.linalg.inv(C_phi + self.ridge * np.eye(r, dtype=np.float64))
        K_raw = np.einsum("aij,jk->aik", B_ops, C_inv)
        K_norm, cptp_err = _cptp_right_normalize(K_raw, reg_eps=1e-10)
        self.K_ops = K_norm
        self.cptp_completeness_err = float(cptp_err)
        self.unigram = tbl["unigram"]

        # True fitted rank-r Born-QMPS predictive realization symbol embeddings:
        # Perron-centered 1-step Born transition amplitude profile sqrt(P_Born(. | sym_anchors[a]))
        # computed directly from the fitted CPTP Kraus operators K_ops!
        born_sig = np.zeros((V, V), dtype=np.float64)
        for a in range(V):
            v_a = np.einsum("bij,j->bi", K_norm, sym_anchors[a])
            born_sig[a] = np.sqrt(np.maximum(np.sum(v_a * v_a, axis=1), 0.0))
        born_cent = born_sig - np.mean(born_sig, axis=0, keepdims=True)
        b_nrm = np.linalg.norm(born_cent, axis=1, keepdims=True)
        self.sym_emb = born_cent / np.maximum(b_nrm, 1e-12)
        self.reset_game()

    def clone_static(self, new_name: Optional[str] = None) -> "BornQMPSHankelEngine":
        out = BornQMPSHankelEngine(
            rank=self.rank,
            name=new_name or self.name,
            past_len=self.past_len,
            fut_len=self.fut_len,
            max_past_hist=self.max_past_hist,
            max_fut_cols=self.max_fut_cols,
            ridge=self.ridge,
        )
        out.vocab_size = self.vocab_size
        out.r_eff = self.r_eff
        out.K_ops = None if self.K_ops is None else self.K_ops.copy()
        out.phi0 = None if self.phi0 is None else self.phi0.copy()
        out.phi = None if self.phi0 is None else self.phi0.copy()
        out.sym_anchors = None if self.sym_anchors is None else self.sym_anchors.copy()
        out.sym_emb = None if self.sym_emb is None else self.sym_emb.copy()
        out.unigram = None if self.unigram is None else self.unigram.copy()
        out.entanglement = self.entanglement
        out.cptp_completeness_err = self.cptp_completeness_err
        return out

    def reset_game(self) -> None:
        _require(self.phi0 is not None, "Born-QMPS not fitted")
        self.phi = self.phi0.copy()

    def observe_move(self, sym: int) -> None:
        _require(self.K_ops is not None and self.phi is not None and self.sym_anchors is not None,
                 "Born-QMPS not fitted")
        nxt = self.K_ops[int(sym)] @ self.phi
        if float(np.linalg.norm(nxt)) <= 1e-10:
            self.phi = self.sym_anchors[int(sym)].copy()
        else:
            self.phi = _normalize_vec(nxt)

    def predict_from_state(self, state: np.ndarray) -> np.ndarray:
        _require(self.K_ops is not None, "Born-QMPS not fitted")
        phi_u = _normalize_vec(state)
        v = np.einsum("aij,j->ai", self.K_ops, phi_u)
        probs = np.sum(v * v, axis=1)
        return _normalize_prob_dist(probs)

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        _require(self.K_ops is not None and self.phi is not None, "Born-QMPS not fitted")
        v = np.einsum("aij,j->ai", self.K_ops, self.phi)
        probs = np.sum(v * v, axis=1)
        neg_cnt = int(np.sum(probs < -1e-15))
        return _normalize_prob_dist(probs), {
            "raw_negative_count": neg_cnt,
            "min_raw_score": float(np.min(probs)),
            "born_prob_sum_err": abs(float(np.sum(probs)) - 1.0),
        }

    def extract_state(self) -> Optional[np.ndarray]:
        return None if self.phi is None else self.phi.copy()

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        return None if self.sym_emb is None else self.sym_emb.copy()

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_living": False,
            "rank_requested": self.rank,
            "rank_effective": self.r_eff,
            "cptp_completeness_err": float(self.cptp_completeness_err),
            "s2_entanglement": float(self.entanglement.s2_past) if self.entanglement is not None else 0.0,
            "participation_ratio": float(self.entanglement.pr) if self.entanglement is not None else 0.0,
            "hankel_identity_residual": float(self.entanglement.max_identity_residual) if self.entanglement is not None else 0.0,
        }


# --------------------------------------------------------------------------- #
# 5. Living Supercritical CliffordCLR Born-QMPS Engine (Suite 4 Online Plasticity)
# --------------------------------------------------------------------------- #


class LivingBornCLREngine(OthelloEngine):
    """
    Born-QMPS realization coupled to a supercritical CliffordCLR living bond
    bank `k_a(t)` (`dK/dt != 0`) for unannounced rule-shift adaptation (Suite 4):
      - Canonical supercritical CliffordCLR ODE per symbol bond:
            dk_a = eta_clr * (c_a * tanh(k_a) - 2 * k_a / r_coord),  r_coord = 4.0
        with exact pitchfork threshold `c_crit = 2 / r_coord = 0.50` and
        crystal equilibrium `k* ~= 1.915` at `c = 1.0`.
      - Smooth game-timescale relaxation (`c <- c_decay * c`) lets unobserved
        locked squares drift below `c_crit = 0.50` and melt cleanly across the
        bifurcation, while observed legal moves add support and nucleate
        (`k_nucleate`), cleanly re-crystallizing reopened squares on reversal!
      - Saturated crystal gate `tanh(2.5 * k)` keeps all active crystallized
        squares flat at ~1.0 (avoiding recency distortion toward already-played
        squares) while cleanly zeroing melted locked bonds.
      - Supports exact `frozen_ablation` (`dK/dt = 0`) and realistic 3-strike
        `permanent_blacklist_ablation` controls on the identical Born-QMPS base.
    """

    def __init__(
        self,
        base_born: BornQMPSHankelEngine,
        *,
        name: str = "living_born_clr",
        c_decay: float = 0.9935,
        c_obs_boost: float = 0.65,
        c_reject_scale: float = 0.88,
        r_coord: float = 4.0,
        eta_clr: float = 0.55,
        n_substeps: int = 2,
        k_nucleate: float = 0.12,
        k_init: float = 1.915,
        gate_sharpness: float = 2.5,
        gate_floor: float = 1e-4,
        blacklist_strikes: int = 3,
        frozen_ablation: bool = False,
        permanent_blacklist_ablation: bool = False,
    ) -> None:
        self.base = base_born.clone_static(new_name=f"{name}_base")
        self.name = name
        self.is_living = not bool(frozen_ablation)
        self.c_decay = float(c_decay)
        self.c_obs_boost = float(c_obs_boost)
        self.c_reject_scale = float(c_reject_scale)
        self.r_coord = float(r_coord)
        self.eta_clr = float(eta_clr)
        self.n_substeps = int(n_substeps)
        self.k_nucleate = float(k_nucleate)
        self.k_init = float(k_init)
        self.gate_sharpness = float(gate_sharpness)
        self.gate_floor = float(gate_floor)
        self.blacklist_strikes = int(blacklist_strikes)
        self.frozen_ablation = bool(frozen_ablation)
        self.permanent_blacklist_ablation = bool(permanent_blacklist_ablation)

        V = self.base.vocab_size
        self.c = np.ones(V, dtype=np.float64)
        self.k_clr = np.full(V, self.k_init, dtype=np.float64)
        self.blacklisted = np.zeros(V, dtype=bool)
        self.consec_rejects = np.zeros(V, dtype=np.int64)
        self.total_dk_norm: float = 0.0
        self.n_feedback_steps: int = 0
        self.n_saturated_plies: int = 0

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        self.base.fit_transcripts(train_games, vocab_size=vocab_size)
        V = self.base.vocab_size
        self.c = np.ones(V, dtype=np.float64)
        self.k_clr = np.full(V, self.k_init, dtype=np.float64)
        self.blacklisted = np.zeros(V, dtype=bool)
        self.consec_rejects = np.zeros(V, dtype=np.int64)
        self.total_dk_norm = 0.0
        self.n_feedback_steps = 0
        self.n_saturated_plies = 0

    def reset_game(self) -> None:
        self.base.reset_game()

    def observe_move(self, sym: int) -> None:
        self.base.observe_move(sym)

    def _gate_weights(self) -> np.ndarray:
        if self.permanent_blacklist_ablation:
            return np.where(self.blacklisted, self.gate_floor, 1.0)
        return np.maximum(np.tanh(self.gate_sharpness * self.k_clr), self.gate_floor)

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        p_born, diag = self.base.predict_next_distribution()
        if self.permanent_blacklist_ablation and bool(np.all(self.blacklisted)):
            # Explicit exhausted-control handling: never silently cancel gate_floor back into static Born!
            self.n_saturated_plies += 1
            p = np.full(p_born.shape[0], 1.0 / float(p_born.shape[0]), dtype=np.float64)
            diag["blacklist_saturated"] = True
        else:
            gate = self._gate_weights()
            p = _normalize_prob_dist(p_born * gate)
            diag["blacklist_saturated"] = False
        diag["mean_k_clr"] = float(np.mean(self.k_clr))
        diag["total_dk_norm"] = float(self.total_dk_norm)
        return p, diag

    def adapt_feedback(
        self,
        *,
        chosen_sym: int,
        is_legal: bool,
        actual_legal_sym: Optional[int] = None,
    ) -> Dict[str, float]:
        self.n_feedback_steps += 1
        if self.frozen_ablation:
            return {"dk_norm": 0.0}
        if self.permanent_blacklist_ablation:
            if actual_legal_sym is not None:
                self.consec_rejects[int(actual_legal_sym)] = 0
            cs = int(chosen_sym)
            if is_legal:
                # Reset consecutive rejection streak on every legal prediction too (strict consecutive failures!)
                self.consec_rejects[cs] = 0
            else:
                self.consec_rejects[cs] += 1
                if int(self.consec_rejects[cs]) >= self.blacklist_strikes and not bool(self.blacklisted[cs]):
                    self.blacklisted[cs] = True
                    self.total_dk_norm += 1.0
                    return {"dk_norm": 1.0}
            return {"dk_norm": 0.0}

        k_prev = self.k_clr.copy()
        self.c *= self.c_decay
        if actual_legal_sym is not None:
            a_sym = int(actual_legal_sym)
            self.c[a_sym] = min(1.0, float(self.c[a_sym]) + self.c_obs_boost)
            if float(self.k_clr[a_sym]) < self.k_nucleate:
                self.k_clr[a_sym] = self.k_nucleate
        if not is_legal:
            c_sym = int(chosen_sym)
            self.c[c_sym] *= self.c_reject_scale

        for _ in range(self.n_substeps):
            dk = self.eta_clr * (self.c * np.tanh(self.k_clr) - (2.0 * self.k_clr) / self.r_coord)
            self.k_clr = np.maximum(0.0, self.k_clr + dk)

        dk_norm = float(np.linalg.norm(self.k_clr - k_prev))
        self.total_dk_norm += dk_norm
        return {"dk_norm": dk_norm}

    def extract_state(self) -> Optional[np.ndarray]:
        return self.base.extract_state()

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_living": self.is_living,
            "frozen_ablation": self.frozen_ablation,
            "permanent_blacklist_ablation": self.permanent_blacklist_ablation,
            "total_dk_norm": float(self.total_dk_norm),
            "mean_k_clr": float(np.mean(self.k_clr)),
            "n_melted_bonds": int(np.sum(self.k_clr < 0.25)),
            "n_blacklisted": int(np.sum(self.blacklisted)),
            "blacklist_saturated": bool(np.all(self.blacklisted)),
            "n_saturated_plies": int(self.n_saturated_plies),
            "n_feedback_steps": int(self.n_feedback_steps),
        }


# --------------------------------------------------------------------------- #
# 6. Frozen Compiled U8 Open-Law Adapter (`libcoherence_ffi.dylib`, Read-Only)
# --------------------------------------------------------------------------- #


_CACHED_U7_MOD: Any = None


def _load_frozen_u8_module(u8_root: Path = DEFAULT_U8_ROOT) -> Tuple[Any, Path, str]:
    """Dynamically load read-only `coherence_u7.py` + `libcoherence_ffi.dylib` from frozen U8."""
    global _CACHED_U7_MOD
    py_path = Path(u8_root) / "python" / "coherence_u7.py"
    lib_path = Path(u8_root) / "target" / "release" / "libcoherence_ffi.dylib"
    _require(py_path.is_file(), f"Frozen U8 python binding missing: {py_path}")
    _require(lib_path.is_file(), f"Frozen U8 compiled dylib missing: {lib_path}")
    if _CACHED_U7_MOD is None:
        spec = importlib.util.spec_from_file_location("_frozen_coherence_u7", str(py_path))
        _require(spec is not None and spec.loader is not None, "Failed to load frozen U8 module spec")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        _CACHED_U7_MOD = mod
    lib = _CACHED_U7_MOD.load_library(lib_path)
    bid = _CACHED_U7_MOD.build_id(lib)
    _require(
        bid == DEFAULT_U8_BUILD_ID,
        f"Frozen U8 build_id mismatch: got {bid}, expected {DEFAULT_U8_BUILD_ID}",
    )
    return _CACHED_U7_MOD, lib_path, bid


@dataclass(frozen=True)
class LivingU8Config:
    """Configuration for the read-only compiled U8 open-law Othello adapter."""

    u8_root: Path = DEFAULT_U8_ROOT
    dim: int = 64
    eta: float = 0.8
    coordination: float = 10.0
    beta: float = 2.0
    alpha_ctx: float = 0.25
    init_k_grid: int = 900_000_000
    sink_cap: int = 0
    cold_cap: int = 512
    ctx_decay: float = 1.0           # 1.0 = exact immediate-move orthogonal cue (zero anti-self-loop artifact)
    max_fit_games: int = 12          # bounded by ~10ms/step durable custody writes in U8
    anchor_seed: int = 133701
    mode: str = "living"             # "living", "frozen_birth", "shuffled_order", "frozen_post_train"
    use_complete_graph: bool = True
    read_cut_mask: int = 0           # 0 = full U8 voices; or custom cut mask for ablations
    verdict_stride: int = 8          # settle U8 consequence ticket every N-th illegal miss (bounds fsync latency)


class LivingU8OthelloEngine(OthelloEngine):
    """
    Pure-physics adapter calling the immutable compiled Rust/Lean U8 kernel
    (`/Volumes/WOVEN/coherence-core-u8-frozen`) strictly read-only via ctypes.

    - Production open-law physics (`controls_enabled = 0`, no caller-supplied bond evidence!).
    - Blank-slate mutually orthogonal Haar anchors on S^{63} (`dim = 64`, `V = 60` + `BOS` axis)
      with ZERO coordinate or rule leakage!
    - Supports exact causal controls:
        * `living`: `freeze_at_wake = 0`, `dK/dt != 0` during fit & online feedback.
        * `frozen_birth`: woken with `freeze_at_wake = 1` BEFORE fit -> `motion_l1 == 0`, `dK/dt = 0`!
        * `shuffled_order`: `freeze_at_wake = 0`, identical moves randomly permuted within each game!
        * `frozen_post_train`: trained alive on standard games, then woken with `freeze_at_wake = 1`
          BEFORE Suite 4 so `dK/dt = 0` during the unannounced rule twist!
    """

    def __init__(self, cfg: LivingU8Config, name: Optional[str] = None) -> None:
        _require(
            cfg.mode in ("living", "frozen_birth", "shuffled_order", "frozen_post_train"),
            f"Unsupported U8 mode: {cfg.mode}",
        )
        _require(cfg.dim >= NUM_PLAYABLE + 1, "U8 dim must be >= 61 for orthogonal anchors + BOS")
        _require(2.0 * cfg.eta <= cfg.coordination, "U8 requires 2*eta <= coordination")
        self.cfg = cfg
        self.name = name or f"u8_{cfg.mode}"
        self.is_living = cfg.mode in ("living", "shuffled_order")
        self.vocab_size = NUM_PLAYABLE

        self._u7: Any = None
        self._lib_path: Optional[Path] = None
        self._build_id: str = ""
        self._tmp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        self._org: Any = None
        self._lifetime: int = 0
        self._leaf_id: int = 0
        self._ticket_serial: int = 0
        self._anchors: Optional[np.ndarray] = None  # (60, dim)
        self._bos_vec: Optional[np.ndarray] = None  # (dim,)
        self._ctx: Optional[np.ndarray] = None      # (dim,)
        self._last_obs_sym: Optional[int] = None
        self._hist_syms: List[int] = []

        self.fit_motion_l1: int = 0
        self.online_motion_l1: int = 0
        self.online_verdicts_settled: int = 0
        self.online_verdicts_negative: int = 0
        self._online_miss_counter: int = 0
        self.free_capital_init: float = 0.0
        self.free_capital_post_fit: float = 0.0
        self.free_capital_final: float = 0.0
        self.woken_mode_code: int = 0

    def _build_u8_cfg(self, lifetime: int, freeze_at_wake: int) -> Any:
        u7 = self._u7
        c = u7.ConfigC()
        c.lifetime = int(lifetime)
        c.dim = int(self.cfg.dim)
        c.v_cap = int(max(64, self.vocab_size))
        c.e_cap = int((self.vocab_size * (self.vocab_size - 1)) // 2) if self.cfg.use_complete_graph else 1
        c.sink_cap = int(self.cfg.sink_cap)
        c.cold_cap = int(self.cfg.cold_cap)
        c.ledger_cap = 200000
        c.birth_mode = 0
        c.freeze_at_wake = int(freeze_at_wake)
        c.controls_enabled = 0  # STRICT PRODUCTION OPEN-LAW PHYSICS
        c.eta = float(self.cfg.eta)
        c.coordination = float(self.cfg.coordination)
        c.eta_a = 0.125
        c.damping = 0.015
        c.lambda_a = 0.25
        c.beta = float(self.cfg.beta)
        c.hold_margin = 0.0
        c.noise_floor = 1e-6
        c.unadmitted_reserve = 0.01
        c.alpha_ctx = float(self.cfg.alpha_ctx)
        c.burg_alpha = 0.05
        c.kappa_surprise = 2.0
        c.g_min = 0.15
        c.eta_slow = 0.1
        c.bell_h = 1.0
        c.route_write = 0
        c.route_read = 0
        c.hold_states = 0
        c.slow_bank = 0
        c.limits = u7.DoseC(
            work=10**9, energy=10**9, probes=10**9, ripples=10**9,
            retries=10**9, restarts=10**9, replay=10**9, questions=10**9,
            output_bytes=10**9, prob_bytes=10**9,
        )
        return c

    def _wake_with_reflection(self, cust_path: Path) -> None:
        """Save & wake via det(Q) = -1 reflection (activates Mode::Frozen when freeze_at_wake == 1)."""
        q_ref = np.eye(self.cfg.dim, dtype=np.float64)
        q_ref[0, 0] = -1.0  # exact improper orthogonal reflection (det = -1)
        q_flat = q_ref.reshape(-1).tolist()
        entries, _ = self._org.books()
        blob = self._org.save_reflected(q_flat, reflect_mode=2)
        self._org = self._u7.OrganismU7.wake_reflected(
            blob,
            q_flat,
            decode_mode=3,
            expected_lifetime=self._lifetime,
            expected_ledger_head=entries,
            custody_path=cust_path,
            expected_build_id=self._build_id,
            lib_path=self._lib_path,
        )

    def _init_fresh_organism(self, vocab_size: int) -> Path:
        self.close()
        self.vocab_size = int(vocab_size)
        self._u7, self._lib_path, self._build_id = _load_frozen_u8_module(self.cfg.u8_root)
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="zn-othello-u8-")
        cust_path = Path(self._tmp_dir.name) / "custody"

        # Seeded mutually orthogonal Haar anchors (zero coordinates, zero geometric prior!)
        rng_anc = np.random.default_rng(int(self.cfg.anchor_seed))
        Q_orth = sample_haar_orthogonal(self.cfg.dim, rng_anc)
        self._anchors = Q_orth[:, : self.vocab_size].T.copy()  # (V, dim)
        self._bos_vec = Q_orth[:, self.vocab_size].copy()      # (dim,)

        mode_offset = {"living": 1, "frozen_birth": 2, "shuffled_order": 3, "frozen_post_train": 4}[self.cfg.mode]
        self._lifetime = 70000 + mode_offset
        freeze_flag = 1 if self.cfg.mode in ("frozen_birth", "frozen_post_train") else 0
        c_cfg = self._build_u8_cfg(self._lifetime, freeze_at_wake=freeze_flag)
        self._org = self._u7.OrganismU7.create(
            c_cfg,
            cust_path,
            expected_build_id=self._build_id,
            lib_path=self._lib_path,
        )
        for s in range(self.vocab_size):
            self._org.admit_site(s, self._anchors[s].tolist())
        if self.cfg.use_complete_graph:
            for i in range(self.vocab_size):
                for j in range(i + 1, self.vocab_size):
                    self._org.add_edge(i, j, int(self.cfg.init_k_grid), 0)
        self.free_capital_init = float(self._org.free_capital())
        if self.cfg.mode == "frozen_birth":
            self._wake_with_reflection(cust_path)
            self.woken_mode_code = 1
        return cust_path

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        cust_path = self._init_fresh_organism(vocab_size)
        _require(self._anchors is not None and self._bos_vec is not None, "U8 anchors uninitialized")

        fit_slice = list(train_games[: self.cfg.max_fit_games])
        rng_shuf = np.random.default_rng(int(self.cfg.anchor_seed) + 555)
        self.fit_motion_l1 = 0
        self._leaf_id = 0
        self._ticket_serial = 0

        for g in fit_slice:
            seq = list(g)
            if self.cfg.mode == "shuffled_order" and len(seq) > 1:
                seq = [int(x) for x in rng_shuf.permutation(seq)]
            ctx = self._bos_vec.copy()
            for y in seq:
                y_i = int(y)
                self._leaf_id += 1
                out, _ = self._org.step_observe(
                    lifetime=self._lifetime,
                    leaf_id=self._leaf_id,
                    key=ctx.tolist(),
                    val=self._anchors[y_i].tolist(),
                )
                self.fit_motion_l1 += int(out.motion_l1)
                self.woken_mode_code = int(out.mode)
                ctx = _normalize_vec(self.cfg.ctx_decay * self._anchors[y_i] + (1.0 - self.cfg.ctx_decay) * ctx)

        self.free_capital_post_fit = float(self._org.free_capital())
        if self.cfg.mode == "frozen_post_train":
            # Wake into Mode::Frozen AFTER training on standard Othello, BEFORE Suite 4!
            self._wake_with_reflection(cust_path)
            self.woken_mode_code = 1
        self.free_capital_final = float(self._org.free_capital())
        self.reset_game()

    def reset_game(self) -> None:
        _require(self._bos_vec is not None, "U8 engine not fitted")
        self._ctx = self._bos_vec.copy()
        self._last_obs_sym = None
        self._hist_syms = []

    def observe_move(self, sym: int) -> None:
        _require(self._anchors is not None and self._ctx is not None, "U8 engine not fitted")
        s = int(sym)
        self._last_obs_sym = s
        self._hist_syms.append(s)
        self._ctx = _normalize_vec(self.cfg.ctx_decay * self._anchors[s] + (1.0 - self.cfg.ctx_decay) * self._ctx)

    def current_query_vec(self) -> np.ndarray:
        _require(self._ctx is not None, "U8 engine not initialized")
        return self._ctx.copy()

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        _require(self._org is not None and self._ctx is not None, "U8 engine not fitted")
        _, _, margin, raw_probs = self._org.step_predict_cut(
            self._ctx.tolist(),
            read_cut_mask=int(self.cfg.read_cut_mask),
        )
        p_raw = np.asarray(raw_probs[: self.vocab_size], dtype=np.float64)
        neg_cnt = int(np.sum(p_raw < -1e-15))
        return _normalize_prob_dist(p_raw), {
            "raw_negative_count": neg_cnt,
            "min_raw_score": float(np.min(p_raw)),
            "u8_margin": float(margin),
        }

    def predict_arbitrated_with_prior(self, prior_probs: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Invoke U8's compiled Lean-proven `project_living_arbitrated_consensus` gate."""
        _require(self._org is not None and self._ctx is not None and self._anchors is not None,
                 "U8 engine not fitted")
        p_prior = _normalize_prob_dist(prior_probs, floor_eps=1e-6)
        prior_logp = np.log(np.maximum(p_prior, 1e-12)).tolist()
        # Use up to 2 recent lag queries (current context + immediate previous move anchor if present)
        lag_q = [self._ctx.tolist()]
        lag_w = [1.0]
        if self._last_obs_sym is not None:
            lag_q.append(self._anchors[self._last_obs_sym].tolist())
            lag_w.append(0.5)
        rep, _, _, probs_list = self._org.project_living_arbitrated_consensus(
            lag_q,
            lag_w,
            cand_symbols=list(range(self.vocab_size)),
            prior_logp=prior_logp,
            read_cut_mask=int(self.cfg.read_cut_mask),
            top_k=8,
            return_probs=True,
        )
        _require(probs_list is not None and len(probs_list) == self.vocab_size, "U8 arbitration returned empty probs")
        p_arr = np.asarray(probs_list, dtype=np.float64)
        neg_cnt = int(np.sum(p_arr < -1e-15))
        return _normalize_prob_dist(p_arr), {
            "raw_negative_count": neg_cnt,
            "min_raw_score": float(np.min(p_arr)),
            "u8_live_weight": float(getattr(rep, "live_weight", 0.0)),
        }

    def adapt_feedback(
        self,
        *,
        chosen_sym: int,
        is_legal: bool,
        actual_legal_sym: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Online consequence learning directly through U8's compiled open-law kernel:
          - On illegal predictions, settles a negative U8 verdict ticket (`agreed=False`)
            teaching U8's bond & action trust score (`ticket_ask -> ticket_settle`).
          - On observed legal moves (and when updating after a miss), observes the
            true legal `(ctx, actual_legal_sym)` lesson via `step_observe` so U8's
            open-law bonds, transport `A`, and rolling cold archive adapt on the fly!
          - Under `frozen_post_train` / `frozen_birth` (`Mode::Frozen`), U8 enforces
            exact `motion_l1 == 0` and unchanged `free_capital()`!
        """
        _require(self._org is not None and self._ctx is not None and self._anchors is not None,
                 "U8 engine not fitted")
        dk_l1 = 0
        # 1. Consequence ticket verdict on illegal prediction (strided to bound custody fsyncs cleanly)
        if not is_legal:
            self._online_miss_counter += 1
            if (self._online_miss_counter % max(1, int(self.cfg.verdict_stride))) == 1 or int(self.cfg.verdict_stride) <= 1:
                self._ticket_serial += 1
                tk = self._u7.TicketC()
                tk.lifetime = self._lifetime
                tk.serial = self._ticket_serial
                tk.source = 7
                tk.action_id = int(chosen_sym)
                ask_rc = self._org.ticket_ask(tk, cue=self._ctx.tolist())
                if ask_rc == 0:
                    self._org.consume_actuation()
                    self._org.ticket_report(self._ticket_serial)
                    self._org.ticket_resolve(self._ticket_serial, False, False)
                    self._org.ticket_settle(self._ticket_serial, False)
                    self.online_verdicts_settled += 1
                    self.online_verdicts_negative += 1

        # 2. Live open-law observation of the legal move under current active rules
        if actual_legal_sym is not None:
            self._leaf_id += 1
            out, _ = self._org.step_observe(
                lifetime=self._lifetime,
                leaf_id=self._leaf_id,
                key=self._ctx.tolist(),
                val=self._anchors[int(actual_legal_sym)].tolist(),
            )
            dk_l1 += int(out.motion_l1)
            self.online_motion_l1 += int(out.motion_l1)
            self.woken_mode_code = int(out.mode)

        self.free_capital_final = float(self._org.free_capital())
        return {"dk_norm": float(dk_l1) / 1e9}

    def extract_direct_query_state(self) -> np.ndarray:
        """Exact direct predictive query vector satisfying predict_from_state(s) == predict_next_distribution()."""
        _require(self._ctx is not None, "U8 engine not initialized")
        return self._ctx.copy()

    def extract_state(self) -> Optional[np.ndarray]:
        _require(self._org is not None and self._ctx is not None, "U8 engine not fitted")
        _, _, _, lat, _ = self._org.step_autonomous_relax(
            self._ctx.tolist(),
            n_steps=4,
            step_size=0.25,
        )
        return _normalize_vec(np.asarray(lat, dtype=np.float64))

    def predict_from_state(self, state: np.ndarray) -> Optional[np.ndarray]:
        _require(self._org is not None, "U8 engine not fitted")
        q = _normalize_vec(state)
        _, _, _, raw_probs = self._org.step_predict_cut(
            q.tolist(),
            read_cut_mask=int(self.cfg.read_cut_mask),
        )
        return _normalize_prob_dist(np.asarray(raw_probs[: self.vocab_size], dtype=np.float64))

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        """
        Probe U8's learned open-law transition/bond response profile for each anonymous
        symbol `s` (purely read-only `step_predict_cut(anchors[s])`, zero coordinates!).
        """
        _require(self._org is not None and self._anchors is not None, "U8 engine not fitted")
        V = self.vocab_size
        mat = np.zeros((V, V), dtype=np.float64)
        for s in range(V):
            _, _, _, p = self._org.step_predict_cut(
                self._anchors[s].tolist(),
                read_cut_mask=int(self.cfg.read_cut_mask),
            )
            mat[s] = np.asarray(p[:V], dtype=np.float64)
        # Center and unit-normalize rows as U8's learned response signature
        mat = mat - np.mean(mat, axis=0, keepdims=True)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(norms, 1e-12)

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_living": self.is_living,
            "u8_mode": self.cfg.mode,
            "u8_build_id": self._build_id,
            "u8_dim": int(self.cfg.dim),
            "u8_eta": float(self.cfg.eta),
            "u8_coordination": float(self.cfg.coordination),
            "u8_fit_games": int(self.cfg.max_fit_games),
            "u8_fit_motion_l1": int(self.fit_motion_l1),
            "u8_online_motion_l1": int(self.online_motion_l1),
            "u8_online_verdicts_settled": int(self.online_verdicts_settled),
            "u8_online_verdicts_negative": int(self.online_verdicts_negative),
            "u8_woken_mode_code": int(self.woken_mode_code),
            "u8_free_capital_init": float(self.free_capital_init),
            "u8_free_capital_post_fit": float(self.free_capital_post_fit),
            "u8_free_capital_final": float(self.free_capital_final),
        }

    def close(self) -> None:
        if self._org is not None:
            try:
                self._org.close()
            finally:
                self._org = None
        if self._tmp_dir is not None:
            try:
                self._tmp_dir.cleanup()
            finally:
                self._tmp_dir = None


class BornPlusU8Engine(OthelloEngine):
    """
    Combined pure-physics arm: Static Born-QMPS Hankel realization as the
    habit prior arbitrated by the compiled U8 open-law organism via U8's
    Lean-proven `project_living_arbitrated_consensus` gate!
    """

    def __init__(
        self,
        born_engine: BornQMPSHankelEngine,
        u8_engine: LivingU8OthelloEngine,
        *,
        name: Optional[str] = None,
    ) -> None:
        self.born = born_engine.clone_static(new_name=f"{born_engine.name}_prior")
        self.u8 = u8_engine
        self.name = name or f"{born_engine.name}_plus_{u8_engine.name}"
        self.is_living = bool(u8_engine.is_living)

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        # Caller may pass already-fitted components to reuse U8 fit time; fit if needed.
        if self.born.K_ops is None:
            self.born.fit_transcripts(train_games, vocab_size=vocab_size)
        if self.u8._org is None:
            self.u8.fit_transcripts(train_games, vocab_size=vocab_size)

    def reset_game(self) -> None:
        self.born.reset_game()
        self.u8.reset_game()

    def observe_move(self, sym: int) -> None:
        self.born.observe_move(sym)
        self.u8.observe_move(sym)

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        p_born, b_diag = self.born.predict_next_distribution()
        p_arb, u_diag = self.u8.predict_arbitrated_with_prior(p_born)
        return p_arb, {
            "raw_negative_count": int(b_diag["raw_negative_count"]) + int(u_diag["raw_negative_count"]),
            "min_raw_score": min(float(b_diag["min_raw_score"]), float(u_diag["min_raw_score"])),
            "u8_live_weight": float(u_diag.get("u8_live_weight", 0.0)),
        }

    def adapt_feedback(
        self,
        *,
        chosen_sym: int,
        is_legal: bool,
        actual_legal_sym: Optional[int] = None,
    ) -> Dict[str, float]:
        return self.u8.adapt_feedback(
            chosen_sym=chosen_sym,
            is_legal=is_legal,
            actual_legal_sym=actual_legal_sym,
        )

    def extract_state(self) -> Optional[np.ndarray]:
        s_b = self.born.extract_state()
        s_u = self.u8.extract_state()
        if s_b is None or s_u is None:
            return None
        return _normalize_vec(np.concatenate([s_b, s_u], axis=0))

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_living": self.is_living,
            "born": self.born.diagnostics(),
            "u8": self.u8.diagnostics(),
        }
