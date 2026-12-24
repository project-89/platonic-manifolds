#!/usr/bin/env python3
"""
ZN-OTHELLO-02A: Frozen U9 Plug-In Benchmark & Single-Factor Causal Ablations
============================================================================

Plugs the frozen compiled U9 kernel into the locked `ZN-OTHELLO-01` harness, with the same
seed (`20261224`), `SymbolCipher`, splits (`2,000 / 150 / 80`), fitting budgets and 8
independent Suite 4 streams. Smoke streams use seeds offset by `+200_000`.

Question carried over from `ZN-OTHELLO-01` (bottleneck #2): Born-QMPS + living U8 did not
beat its frozen twin after the rule reversal (Suite 4 Phase 3, p_Holm = 0.828). Does U9's
per-word gate (`BondGate::Each`) turn that null into a win?

How each U9 mechanism is tested, one switch at a time:

  - Situation read (`U7_CUT_SITUATION`): it compares the last lessons LIVED with earlier ones.
    Suite 2 is therefore run twice. `static_read` is the `ZN-OTHELLO-01` protocol, where test
    moves are only asked about and the situation stays at the end of training. `lived_context`
    also lives every observed move as a lesson, after it was predicted and scored. There every
    game is lived by a replica of its own, forked bit for bit from the fitted organism, so no
    game can feel another one and games stay independent units for the paired tests.
  - Per-word gate (`U7_CUT_GATE_EACH`, a bit that turns the feature ON): a gate exists only
    beside a habit. Tested beside Born-QMPS (flagship) and, for the standalone arms, beside the
    organism's own unigram habit (`u9_unigram_gate_each` against `u9_global_gate`).
  - Look-ahead (`cc_u7_look_ahead`): `u9_living` looks 3 bonds ahead, `u9_no_look_ahead` 0.
    `u9_look_one_step` (Suites 1-3) sees direct bonds only, so it separates looking farther from
    merely adding a second bond voice.
  - Roles (`U7_CUT_ROLE`): off in `u9_living`. Slots for the last two moves are tried in a
    small separate arm. An Othello square is played once, so whoever fills such a slot is
    never a legal next move. The role read is gated off until both slots have been refreshed in
    the current game, or they would still speak for moves of the game before.

Read-only switches are compared on ONE organism (same bonds, same lessons). In Suite 4 the
feedback depends on the answer, so there every arm has an organism of its own.

Epistemic Tier: PRELIMINARY / EXPLORATORY. Pure Python stdlib + NumPy + read-only ctypes;
ZERO neural networks, ZERO SGD, ZERO SciPy, ZERO bare asserts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.zn_othello_benchmark.exp_zn_othello_02b_llg_dualband import (  # noqa: E402
    _evaluate_engine_suite2_with_unseen,
    _run_counterfactual_with_per_game,
)
from experiments.zn_othello_benchmark.exp_zn_othello_bench import (  # noqa: E402
    _collect_engine_states_and_boards,
    _evaluate_embedding_geometry,
    _evaluate_engine_suite4,
    _fit_linear_board_probe,
    _score_board_probe,
    apply_holm_bonferroni,
    generate_suite4_rule_shift_stream,
    paired_sign_flip_pvalue,
)
from zero_nn.othello_harness import (  # noqa: E402
    DEFAULT_U8_BUILD_ID,
    DEFAULT_U8_ROOT,
    NUM_PLAYABLE,
    BornQMPSHankelEngine,
    LivingBornCLREngine,
    LivingU8OthelloEngine,
    OthelloEngine,
    OthelloGame,
    PairwiseBigramPPMIEngine,
    SymbolCipher,
    UniformOthelloEngine,
    _load_frozen_u8_module,
    compute_empirical_hankel_cca_embeddings,
    generate_othello_dataset,
)
from zero_nn.othello_u9_engine import (  # noqa: E402
    DEFAULT_U9_BUILD_ID,
    DEFAULT_U9_ROOT,
    U7_CUT_GATE_EACH,
    U7_CUT_ROLE,
    U7_CUT_SITUATION,
    BornPlusCoreEngine,
    LivingU9Config,
    LivingU9OthelloEngine,
    MatchedU8Config,
    MatchedU8OthelloEngine,
    UnigramHabitU9Engine,
    load_frozen_u9_module,
)
from zero_nn.path_hygiene import verify_zero_path_leaks  # noqa: E402


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def verify_receipt_hygiene(text: str) -> None:
    """No home path, no user name, no mount point and no core location, wherever the cores are mounted."""
    verify_zero_path_leaks(text)
    for token in ("/Volumes/", str(DEFAULT_U8_ROOT), str(DEFAULT_U9_ROOT)):
        _require(token not in text, "Forbidden local mount path in receipt")


_ZERO_TV_TOL = 1e-12
_WORKERS = 12  # one organism per thread; the wait is mostly for durable custody writes

S4_CONFIRMATORY_SEED_BASE = 20269999                 # identical to ZN-OTHELLO-01
S4_SMOKE_SEED_BASE = S4_CONFIRMATORY_SEED_BASE + 200_000
_PHASES = ("phase1_standard", "phase2_lock_nw_border", "phase3_reopen_nw_lock_se_border")

# Kernel settings of ZN-OTHELLO-01, shared by U8 and U9 (the hold margin is the one erratum fix).
CORE_FIT_S123: Dict[str, Any] = {
    "dim": 64, "eta": 0.8, "coordination": 10.0, "beta": 2.0, "cold_cap": 512, "anchor_seed": 133701, "hold_margin": 0.01,
}
CORE_FIT_S4: Dict[str, Any] = {
    "dim": 64, "eta": 1.0, "coordination": 10.0, "beta": 3.0, "cold_cap": 96, "verdict_stride": 8, "hold_margin": 0.01,
}


@dataclass(frozen=True)
class Preset02A:
    mode: str
    n_train: int
    n_val: int
    n_test: int
    fit_games: int
    s1_n_perm: int
    s2_lived_games: int
    role_fit_games: int
    role_lived_games: int
    s3_cases_per_game: int
    s4_n_streams: int
    s4_p1: int
    s4_p2: int
    s4_p3: int
    s4_fit_games: int
    s4_seed_base: int


PRESETS_02A: Dict[str, Preset02A] = {
    "smoke": Preset02A(
        mode="smoke", n_train=300, n_val=20, n_test=12, fit_games=4, s1_n_perm=100,
        s2_lived_games=3, role_fit_games=1, role_lived_games=2, s3_cases_per_game=2,
        s4_n_streams=2, s4_p1=1, s4_p2=2, s4_p3=2, s4_fit_games=1, s4_seed_base=S4_SMOKE_SEED_BASE,
    ),
    "confirmatory": Preset02A(
        mode="confirmatory", n_train=2000, n_val=150, n_test=80, fit_games=12, s1_n_perm=500,
        s2_lived_games=20, role_fit_games=4, role_lived_games=12, s3_cases_per_game=4,
        s4_n_streams=8, s4_p1=1, s4_p2=5, s4_p3=5, s4_fit_games=4, s4_seed_base=S4_CONFIRMATORY_SEED_BASE,
    ),
}


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_pre_run_bundle_sha256() -> Tuple[str, Dict[str, str]]:
    bench = REPO_ROOT / "experiments" / "zn_othello_benchmark"
    files = [
        REPO_ROOT / "zero_nn" / "othello_harness.py",
        REPO_ROOT / "zero_nn" / "othello_u9_engine.py",
        bench / "exp_zn_othello_bench.py",
        bench / "exp_zn_othello_02b_llg_dualband.py",
        bench / "exp_zn_othello_02a_u9_plug.py",
        REPO_ROOT / "tests" / "test_othello_u9_engine.py",
    ]
    per_file: Dict[str, str] = {}
    bundle = hashlib.sha256()
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        per_file[rel] = _sha256_file(p) if p.is_file() else "MISSING"
        bundle.update(f"{rel}:{per_file[rel]}\n".encode("utf-8"))
    return bundle.hexdigest(), per_file


def frozen_core_provenance() -> Dict[str, Any]:
    """Build ids as the binaries report them (both loaders fail closed), and file digests."""
    out: Dict[str, Any] = {}
    for core, root, loader in (
        ("u8", DEFAULT_U8_ROOT, _load_frozen_u8_module),
        ("u9", DEFAULT_U9_ROOT, load_frozen_u9_module),
    ):
        _, _, bid = loader(root)
        out[core] = {
            "build_id": bid,
            "frozen_manifest_sha256": _sha256_file(root / "FROZEN_MANIFEST.json"),
            "sha256": {
                rel: _sha256_file(root / rel)
                for rel in (
                    "target/release/libcoherence_ffi.dylib",
                    "python/coherence_u7.py",
                    "include/coherence_core_u7.h",
                )
            },
        }
    return out


def get_git_provenance() -> Dict[str, Any]:
    def _run(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return {
            "git_head": _run("rev-parse", "HEAD"),
            "git_branch": _run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": len(_run("status", "--porcelain")) > 0,
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_head": "UNKNOWN", "git_branch": "UNKNOWN", "dirty": True}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _parallel(jobs: Dict[str, Callable[[], Any]]) -> Dict[str, Any]:
    """Run independent jobs in threads; results come back in the order of `jobs`."""
    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        futures = {k: pool.submit(fn) for k, fn in jobs.items()}
        return {k: f.result() for k, f in futures.items()}


class _TapeEngine(OthelloEngine):
    """Plays recorded predictions back to an evaluator that scores one engine at a time."""

    def __init__(self, name: str, tape: List[List[Tuple[np.ndarray, Dict[str, Any]]]], diag: Dict[str, Any]) -> None:
        self.name, self._tape, self._diag = name, tape, diag
        self._game, self._ply = -1, 0

    def reset_game(self) -> None:
        self._game, self._ply = self._game + 1, 0

    def observe_move(self, sym: int) -> None:
        self._ply += 1

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self._tape[self._game][self._ply]

    def diagnostics(self) -> Dict[str, Any]:
        return self._diag


def record_lived_tapes(engines: Dict[str, OthelloEngine], games: Sequence[OthelloGame]) -> Dict[str, _TapeEngine]:
    """
    Predict each move with every engine, and only then let the organism behind them live it.
    So all readings of one organism see exactly the same state at every move.
    """
    tapes: Dict[str, List[List[Tuple[np.ndarray, Dict[str, Any]]]]] = {k: [] for k in engines}
    for g in games:
        for k, e in engines.items():
            e.reset_game()
            tapes[k].append([])
        for sym in g.sym_moves:
            for k, e in engines.items():
                tapes[k][-1].append(e.predict_next_distribution())
            for e in engines.values():
                e.observe_move(int(sym))
    return {k: _TapeEngine(k, tapes[k], e.diagnostics()) for k, e in engines.items()}


_LIFE_TOTALS = ("free_capital_final", "online_motion_l1")


def _pool_lives(diags: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One arm's diagnostics over all lives: what differs is averaged and also listed for each game."""
    out: Dict[str, Any] = {}
    for key, first in diags[0].items():
        vals = [d[key] for d in diags]
        if key == "gate_telemetry":
            n = [v["n_arbitrated_reads"] for v in vals]
            out[key] = {
                "n_arbitrated_reads": int(sum(n)),
                **{f: float(np.dot(n, [v[f] for v in vals]) / max(sum(n), 1)) for f in first if f.startswith("mean_")},
                "max_live_say": max(v["max_live_say"] for v in vals),
                "live_say_meaning": first["live_say_meaning"],
            }
        elif isinstance(first, dict):
            out[key] = _pool_lives(vals)
        elif key.endswith(_LIFE_TOTALS):
            out[key], out[f"{key}_per_game"] = float(np.mean(vals)), vals
        else:
            _require(all(v == first for v in vals), f"Lives of one organism disagree on {key}")
            out[key] = first
    return out


def record_independent_lives(
    owner: Any, arms: Callable[[Any], Dict[str, OthelloEngine]], games: Sequence[OthelloGame]
) -> Dict[str, _TapeEngine]:
    """
    Every game is lived by a fresh replica of the fitted `owner`, with fresh gate telemetry. `arms`
    builds the readings of one replica. What is recorded for a game cannot depend on other games.
    """
    replicas = owner.fork(len(games))

    def live(replica: Any, game: OthelloGame) -> Dict[str, _TapeEngine]:
        replica.enter_live_context()
        return record_lived_tapes(arms(replica), [game])

    try:
        lives = list(_parallel({str(i): (lambda a=a: live(*a)) for i, a in enumerate(zip(replicas, games))}).values())
    finally:
        for replica in replicas:
            replica.close()
    return {
        k: _TapeEngine(k, [x[k]._tape[0] for x in lives], {**_pool_lives([x[k]._diag for x in lives]), "n_lives": len(lives)})
        for k in lives[0]
    }


class _QuestionOnlyU8(MatchedU8OthelloEngine):
    """The U8 organism of another adapter, asked but never taught (what `read_view` is for U9)."""

    @classmethod
    def of(cls, owner: LivingU8OthelloEngine) -> "_QuestionOnlyU8":
        _require(isinstance(owner, MatchedU8OthelloEngine), "Expected a matched U8 adapter")
        view = cls.__new__(cls)
        view.__dict__.update(owner.__dict__)
        view._owner = owner
        view.reset_gate_telemetry()
        view.reset_game()
        return view

    def observe_move(self, sym: int) -> None:
        self._ask_only(sym)

    def adapt_feedback(self, **_: Any) -> Dict[str, float]:
        raise ValueError("A read-only view cannot take feedback")

    def close(self) -> None:
        self._org, self._tmp_dir = None, None


class _DirectQueryAdapter(OthelloEngine):
    """The engine with its question as state, so that a zero intervention changes nothing."""

    def __init__(self, core: LivingU8OthelloEngine, name: str) -> None:
        self.core, self.name, self.is_living = core, name, core.is_living

    def reset_game(self) -> None:
        self.core.reset_game()

    def observe_move(self, sym: int) -> None:
        self.core.observe_move(sym)

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        return self.core.predict_next_distribution()

    def extract_state(self) -> Optional[np.ndarray]:
        return self.core.extract_direct_query_state()

    def predict_from_state(self, state: np.ndarray) -> Optional[np.ndarray]:
        return self.core.predict_from_state(state)


def _paired_family(
    models: Dict[str, Any], pairs: Sequence[Tuple[str, str, str]], seed: int
) -> Dict[str, Dict[str, Any]]:
    """Holm family of one-sided per-game tests `a > b` (for `mean_nll` fields: a lower than b)."""
    raw: Dict[str, Dict[str, Any]] = {}
    for a, b, field in pairs:
        va = np.asarray(models[a]["per_game"][field], dtype=np.float64)
        vb = np.asarray(models[b]["per_game"][field], dtype=np.float64)
        diffs = (vb - va) if field.endswith("nll") else (va - vb)
        raw[f"{a}__vs__{b}__{field}"] = paired_sign_flip_pvalue(diffs, seed=seed + len(raw))
    return apply_holm_bonferroni(raw, alpha=0.05)


# --------------------------------------------------------------------------- #
# Suites 1-3
# --------------------------------------------------------------------------- #


def fit_core_engines(preset: Preset02A, train: Sequence[Sequence[int]]) -> Dict[str, LivingU8OthelloEngine]:
    """The organisms of Suites 1-3, each with bonds of its own."""
    kw = {**CORE_FIT_S123, "max_fit_games": preset.fit_games}
    owners: Dict[str, LivingU8OthelloEngine] = {
        "u9_living": LivingU9OthelloEngine(LivingU9Config(**kw), name="u9_living"),
        "u9_frozen_birth": LivingU9OthelloEngine(LivingU9Config(**kw, mode="frozen_birth"), name="u9_frozen_birth"),
        "u9_shuffled_order": LivingU9OthelloEngine(LivingU9Config(**kw, mode="shuffled_order"), name="u9_shuffled_order"),
        "u8_living": MatchedU8OthelloEngine(MatchedU8Config(**kw), name="u8_living"),
        "u8_frozen_birth": MatchedU8OthelloEngine(MatchedU8Config(**kw, mode="frozen_birth"), name="u8_frozen_birth"),
        "u9_role_bound": LivingU9OthelloEngine(
            LivingU9Config(**{**kw, "max_fit_games": preset.role_fit_games}, role_slots=2, look_horizon=0),
            name="u9_role_bound",
        ),
    }
    _parallel({k: (lambda e=e: e.fit_transcripts(train, vocab_size=NUM_PLAYABLE)) for k, e in owners.items()})
    return owners


def u9_read_views(u9: LivingU9OthelloEngine) -> Dict[str, LivingU9OthelloEngine]:
    return {
        "u9_cut_situation": u9.read_view("u9_cut_situation", situation=False),
        "u9_no_look_ahead": u9.read_view("u9_no_look_ahead", look_horizon=0),
        "u9_look_one_step": u9.read_view("u9_look_one_step", look_horizon=1),
    }


def _u9_with_gate(e: Any, gate: str) -> LivingU9OthelloEngine:
    """The gate alone decides how much is said beside a habit, so nothing looks ahead there."""
    return e.read_view(f"{e.name}_gate_{gate}", gate=gate, look_horizon=0)


def _born_plus_u8(born: BornQMPSHankelEngine, u8: LivingU8OthelloEngine) -> BornPlusCoreEngine:
    return BornPlusCoreEngine(born, _QuestionOnlyU8.of(u8), name="born64_plus_u8_living")


def gated_arms(
    born: BornQMPSHankelEngine, owners: Dict[str, LivingU8OthelloEngine], train: Sequence[Sequence[int]]
) -> Dict[str, OthelloEngine]:
    """Arms with a habit."""
    u9, frozen, view = owners["u9_living"], owners["u9_frozen_birth"], _u9_with_gate
    return {
        "born64_plus_u9_living": BornPlusCoreEngine(born, view(u9, "each"), name="born64_plus_u9_living"),
        "born64_plus_u9_global_gate": BornPlusCoreEngine(born, view(u9, "global"), name="born64_plus_u9_global_gate"),
        "born64_plus_u9_frozen": BornPlusCoreEngine(born, view(frozen, "each"), name="born64_plus_u9_frozen"),
        "born64_plus_u8_living": _born_plus_u8(born, owners["u8_living"]),
        "u9_unigram_gate_each": UnigramHabitU9Engine(view(u9, "each"), train, name="u9_unigram_gate_each"),
        "u9_global_gate": UnigramHabitU9Engine(view(u9, "global"), train, name="u9_global_gate"),
    }


def look_ahead_depth_profile(u9: LivingU9OthelloEngine, views: Dict[str, LivingU9OthelloEngine]) -> Dict[str, Any]:
    """How much farther ways add to direct bonds, over all questions that are a single token."""
    far = np.stack([u9.look_ahead_worth(a) for a in u9._anchors])
    near = np.stack([views["u9_look_one_step"].look_ahead_worth(a) for a in u9._anchors])
    off = ~np.eye(NUM_PLAYABLE, dtype=bool)
    gain = (far - near)[off]
    return {
        "look_horizon": int(u9.cfg.look_horizon),
        "mean_worth_one_step": float(np.mean(near[off])),
        "mean_worth_full_horizon": float(np.mean(far[off])),
        "share_of_pairs_where_farther_ways_win": float(np.mean(gain > 1e-9)),
        "mean_gain_from_farther_ways": float(np.mean(gain)),
        "max_gain_from_farther_ways": float(np.max(gain)),
    }


def run_suite1(
    engines: Dict[str, OthelloEngine], train: Sequence[Sequence[int]], cipher: SymbolCipher, *, n_perm: int
) -> Dict[str, Any]:
    models: Dict[str, Any] = {}
    permuted = {"born_qmps_r64", "u9_living", "u8_living"}
    for name, eng in engines.items():
        emb = eng.get_symbol_embeddings()
        if emb is not None:
            models[name] = _evaluate_embedding_geometry(
                emb, cipher, n_perm=n_perm if name in permuted else 0, perm_seed=4100 + len(models)
            )
    cca = compute_empirical_hankel_cca_embeddings(train, vocab_size=NUM_PLAYABLE, rank=16)
    models["empirical_hankel_cca_r16"] = _evaluate_embedding_geometry(cca, cipher, n_perm=n_perm, perm_seed=4900)
    null_cipher = SymbolCipher.from_seed(cipher.seed + 54321)
    models["shuffled_symbol_null"] = _evaluate_embedding_geometry(cca, null_cipher, n_perm=0)
    return {"models": models}


_S2_STATIC_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("u9_living", "u9_frozen_birth", "legal_mass"),
    ("u9_living", "u9_frozen_birth", "unseen_legal_mass"),
    ("u9_living", "u9_shuffled_order", "legal_mass"),
    ("u9_living", "u9_shuffled_order", "unseen_legal_mass"),
    ("u9_living", "u8_living", "legal_mass"),
    ("u9_living", "u8_living", "unseen_legal_mass"),
    ("u9_living", "u9_no_look_ahead", "legal_mass"),
    ("u9_living", "u9_no_look_ahead", "unseen_legal_mass"),
    ("u9_living", "u9_look_one_step", "unseen_legal_mass"),
    ("u9_unigram_gate_each", "u9_global_gate", "unseen_legal_mass"),
    ("born64_plus_u9_living", "born_qmps_r64", "unseen_legal_mass"),
    ("born64_plus_u9_living", "born64_plus_u9_global_gate", "unseen_legal_mass"),
    ("born64_plus_u9_living", "born64_plus_u9_frozen", "unseen_legal_mass"),
    ("born64_plus_u9_living", "born64_plus_u8_living", "unseen_legal_mass"),
)
_S2_LIVED_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("u9_living", "u9_cut_situation", "legal_mass"),
    ("u9_living", "u9_cut_situation", "unseen_legal_mass"),
    ("u9_living", "u9_cut_situation", "unseen_mean_nll"),
    ("u9_living", "u9_no_look_ahead", "unseen_legal_mass"),
    ("u9_living", "u9_look_one_step", "unseen_legal_mass"),
    ("u9_living", "u8_living", "legal_mass"),
    ("u9_living", "u8_living", "unseen_legal_mass"),
    ("u9_living", "u9_frozen_birth", "unseen_legal_mass"),
    ("born64_plus_u9_living", "born64_plus_u9_global_gate", "unseen_legal_mass"),
    ("born64_plus_u9_living", "born64_plus_u8_living", "unseen_legal_mass"),
)
_S2_ROLE_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("u9_role_bound", "u9_cut_role", "legal_mass"),
    ("u9_role_bound", "u9_cut_role", "unseen_legal_mass"),
)


# Suites 1-3 fit each organism once: their p-values speak about further games, not about further fits.
_GIVEN_THE_FIT = " (independent units, given the one fitted organism of each arm)"


def run_suite2_static(engines: Dict[str, OthelloEngine], test_games: Sequence[OthelloGame]) -> Dict[str, Any]:
    curves = {"born_qmps_r64", "u9_living", "u8_living", "born64_plus_u9_living"}
    models = {
        k: _evaluate_engine_suite2_with_unseen(e, test_games, record_per_ply=(k in curves))
        for k, e in engines.items()
    }
    return {
        "models": models,
        "paired_tests": _paired_family(models, _S2_STATIC_PAIRS, seed=5200),
        "inferential_unit": "one game, read by organisms that no game changes" + _GIVEN_THE_FIT,
        "note": (
            "ZN-OTHELLO-01 protocol: test moves are only asked about. The situation read then compares "
            "with the end of training, so u9_cut_situation is NOT a fair test of it here; see lived_context."
        ),
    }


def count_role_fillers(tape: _TapeEngine, games: Sequence[OthelloGame]) -> Dict[str, int]:
    """Whom the roles really spoke for at every scored ply, as the engine reported it with that answer."""
    out = {"n_scored_plies": 0, "n_plies_with_roles_silent": 0, "n_filled_slots": 0,
           "n_filled_slots_that_are_legal_next_moves": 0}
    for g, plies in zip(games, tape._tape):
        for t, (_, diag) in enumerate(plies[:55]):
            fillers = diag["active_role_fillers"]
            out["n_scored_plies"] += 1
            out["n_plies_with_roles_silent"] += int(not fillers)
            out["n_filled_slots"] += len(fillers)
            out["n_filled_slots_that_are_legal_next_moves"] += sum(int(g.legal_sym_masks[t][y]) for y in fillers)
    return out


def run_suite2_lived(
    born: BornQMPSHankelEngine,
    owners: Dict[str, LivingU8OthelloEngine],
    test_games: Sequence[OthelloGame],
    preset: Preset02A,
) -> Dict[str, Any]:
    """Replicas live the games; the fitted organisms themselves stay as they were."""
    games = test_games[: preset.s2_lived_games]
    role_games = test_games[: preset.role_lived_games]

    def u9_arms(u9: LivingU9OthelloEngine) -> Dict[str, OthelloEngine]:
        return {
            "u9_living": u9,
            **u9_read_views(u9),
            "born64_plus_u9_living": BornPlusCoreEngine(born, _u9_with_gate(u9, "each"), name="born64_plus_u9_living"),
            "born64_plus_u9_global_gate": BornPlusCoreEngine(
                born, _u9_with_gate(u9, "global"), name="born64_plus_u9_global_gate"),
        }

    def u8_arms(u8: LivingU8OthelloEngine) -> Dict[str, OthelloEngine]:
        return {"u8_living": u8, "born64_plus_u8_living": _born_plus_u8(born, u8)}

    def role_arms(role: LivingU9OthelloEngine) -> Dict[str, OthelloEngine]:
        return {"u9_role_bound": role, "u9_cut_role": role.read_view("u9_cut_role", speak_roles=False)}

    tapes = {
        **record_independent_lives(owners["u9_living"], u9_arms, games),
        **record_independent_lives(owners["u8_living"], u8_arms, games),
        # A frozen organism only answers, and no answer changes it.
        **record_lived_tapes({"u9_frozen_birth": owners["u9_frozen_birth"], "born_qmps_r64": born}, games),
    }
    role_tapes = record_independent_lives(owners["u9_role_bound"], role_arms, role_games)
    main_models = {n: _evaluate_engine_suite2_with_unseen(t, games) for n, t in tapes.items()}
    role_models = {n: _evaluate_engine_suite2_with_unseen(t, role_games) for n, t in role_tapes.items()}
    unit = "one game, lived by a replica of its own" + _GIVEN_THE_FIT
    return {
        "n_games": len(games),
        "models": main_models,
        "paired_tests": _paired_family(main_models, _S2_LIVED_PAIRS, seed=5400),
        "inferential_unit": unit,
        "role_binding": {
            "n_games": len(role_games),
            "fit_games": int(preset.role_fit_games),
            "models": role_models,
            "paired_tests": _paired_family(role_models, _S2_ROLE_PAIRS, seed=5600),
            "inferential_unit": unit,
            **count_role_fillers(role_tapes["u9_role_bound"], role_games),
            "note": (
                "Slots hold the last two moves. Role reads are gated off (U7_CUT_ROLE) until all slots have been "
                "refreshed within the current game, so no filler of an earlier game is ever read. A square is "
                "played once, so a filler is never a legal next move, and a role can only speak FOR its filler. "
                "Hence roles stay off in every other arm. Fillers are counted from what the engine had in force."
            ),
        },
        "note": (
            "Every observed move is lived as a lesson after it was predicted and scored (prequential). Each game "
            "starts from a replica that is bit for bit the fitted organism (equal state digest and capital), so what "
            "is measured is learning within one game. Learning across games is the subject of Suite 4. Replicas are "
            "laboratory copies: the retired custody journal is copied by the host once for each of them. "
            "Diagnostics are taken after the last move of each life; capital and motion are means over lives."
        ),
    }


def run_suite3(
    born: BornQMPSHankelEngine,
    owners: Dict[str, LivingU8OthelloEngine],
    views: Dict[str, LivingU9OthelloEngine],
    val_games: Sequence[OthelloGame],
    test_games: Sequence[OthelloGame],
    cipher: SymbolCipher,
    *,
    cases_per_game: int,
) -> Dict[str, Any]:
    names = ("u9_living", "u9_frozen_birth", "u9_shuffled_order", "u8_living", "u8_frozen_birth")
    relaxed: Dict[str, OthelloEngine] = {"born_qmps_r64": born, **{n: owners[n] for n in names}}
    collected = _parallel({
        k: (lambda e=e: (_collect_engine_states_and_boards(e, val_games), _collect_engine_states_and_boards(e, test_games)))
        for k, e in relaxed.items()
    })
    readout: Dict[str, Any] = {}
    born_probe: Optional[np.ndarray] = None
    for name, ((x_val, b_val, _), (x_te, b_te, plies)) in collected.items():
        probe = _fit_linear_board_probe(x_val, b_val, ridge_lam=0.1)
        readout[name] = _score_board_probe(probe, x_te, b_te, plies)
        if name == "born_qmps_r64":
            born_probe = probe
        if name == "u9_living":
            rng = np.random.default_rng(3333)
            shuffled = b_te.copy()
            for ply in range(1, 56):
                idx = np.where(plies == ply)[0]
                if idx.size > 1:
                    shuffled[idx] = b_te[rng.permutation(idx)]
            readout["shuffled_label_null"] = _score_board_probe(probe, x_te, shuffled, plies)

    # Counterfactuals use the question itself as state. All cores share the same anchors, so they
    # share the same questions and one board probe; only their answers differ.
    direct = _DirectQueryAdapter(owners["u9_living"], "u9_living")
    x_dir, b_dir, _ = _collect_engine_states_and_boards(direct, val_games)
    dir_probe = _fit_linear_board_probe(x_dir, b_dir, ridge_lam=0.1)
    _require(born_probe is not None, "Born probe missing")

    def cf(engine: OthelloEngine, probe: np.ndarray) -> Dict[str, Any]:
        return _run_counterfactual_with_per_game(
            engine, probe, test_games, cipher, theta_rad=0.35, cases_per_game=cases_per_game, seed=909
        )

    def cf_group(cores: Dict[str, LivingU8OthelloEngine]) -> Dict[str, Any]:
        return {n: cf(_DirectQueryAdapter(e, n), dir_probe) for n, e in cores.items()}

    # One job for each organism: readings of the same one take turns.
    parts = _parallel({
        "born": lambda: {"born_qmps_r64": cf(born, born_probe)},
        "u9": lambda: cf_group({"u9_living": owners["u9_living"], **views}),
        "u9_frozen": lambda: cf_group({"u9_frozen_birth": owners["u9_frozen_birth"]}),
        "u8": lambda: cf_group({"u8_living": owners["u8_living"]}),
    })
    results = {n: r for part in parts.values() for n, r in part.items()}
    raw: Dict[str, Dict[str, Any]] = {}
    for n in ("born_qmps_r64", "u9_living", "u8_living"):
        raw[f"{n}__vs__wrong_square"] = results[n]["vs_wrong_square"]
        raw[f"{n}__vs__random_dir"] = results[n]["vs_random_dir"]
    for other in ("u9_no_look_ahead", "u9_look_one_step", "u9_cut_situation", "u9_frozen_birth", "u8_living"):
        a, b = results["u9_living"], results[other]
        _require(a["per_game_ids"] == b["per_game_ids"], "Counterfactual games are not matched")
        diffs = np.asarray(a["per_game_vs_wrong"]) - np.asarray(b["per_game_vs_wrong"])
        raw[f"contrast__u9_living__vs__{other}"] = paired_sign_flip_pvalue(diffs, seed=5800 + len(raw))
    return {
        "linear_board_readout": readout,
        "counterfactual_square_flip": results,
        "counterfactual_holm_tests": apply_holm_bonferroni(raw, alpha=0.05),
        "inferential_unit": "one game (mean over its cases), read by organisms that no game changes" + _GIVEN_THE_FIT,
    }


# --------------------------------------------------------------------------- #
# Suite 4: Unannounced Rule Shift & Reversal
# --------------------------------------------------------------------------- #


def suite4_arms(
    born: BornQMPSHankelEngine, fit_games: int, anchor_seed: int
) -> Dict[str, Tuple[OthelloEngine, Optional[LivingU8OthelloEngine]]]:
    """Every arm of one stream, as (engine, organism to fit). Neighbors differ in one switch."""
    kw = {**CORE_FIT_S4, "max_fit_games": fit_games, "anchor_seed": anchor_seed}

    def u9(**changes: Any) -> LivingU9OthelloEngine:
        return LivingU9OthelloEngine(LivingU9Config(**{**kw, **changes}))

    def u8(**changes: Any) -> MatchedU8OthelloEngine:
        return MatchedU8OthelloEngine(MatchedU8Config(**{**kw, **changes}))

    arms: Dict[str, Tuple[OthelloEngine, Optional[LivingU8OthelloEngine]]] = {
        "born_qmps_r64_static": (LivingBornCLREngine(born, name="born_qmps_r64_static", frozen_ablation=True), None),
        "permanent_blacklist_control": (
            LivingBornCLREngine(born, name="permanent_blacklist_control", permanent_blacklist_ablation=True), None),
    }
    for name, core in (
        ("u9_living", u9()),
        ("u9_cut_situation", u9(situation=False)),
        ("u9_no_look_ahead", u9(look_horizon=0)),
        ("u9_frozen_post_train", u9(mode="frozen_post_train")),
        ("u8_living", u8()),
        ("u8_frozen_post_train", u8(mode="frozen_post_train")),
    ):
        core.name = name
        arms[name] = (core, core)
    for name, core in (
        ("born64_plus_u9_living", u9(gate="each", look_horizon=0)),
        ("born64_plus_u9_global_gate", u9(gate="global", look_horizon=0)),
        ("born64_plus_u9_open_gate", u9(gate="open", look_horizon=0)),
        ("born64_plus_u9_frozen", u9(gate="each", look_horizon=0, mode="frozen_post_train")),
        ("born64_plus_u8_living", u8()),
    ):
        arms[name] = (BornPlusCoreEngine(born, core, name=name), core)
    return arms


# With n streams the exact one-sided p-value cannot go below 2^-n, so a family may hold at most
# 12 tests to be passable at 0.05 with 8 streams.
_FLAG = "born64_plus_u9_living"
S4_PRIMARY: Tuple[Tuple[str, str, str, int], ...] = tuple(
    (f"S4_p{ph}_{tag}", _FLAG, other, ph)
    for ph in (2, 3)
    for tag, other in (
        ("gate_each_living_vs_frozen", "born64_plus_u9_frozen"),
        ("gate_each_vs_global", "born64_plus_u9_global_gate"),
        ("gate_each_vs_u8_living", "born64_plus_u8_living"),
        ("gate_each_vs_born64_static", "born_qmps_r64_static"),
    )
) + (("S4_p3_gate_each_vs_blacklist", _FLAG, "permanent_blacklist_control", 3),)
S4_SECONDARY: Tuple[Tuple[str, str, str, int], ...] = tuple(
    (f"S4_p{ph}_u9_living_vs_{other}", "u9_living", other, ph)
    for ph in (2, 3)
    for other in ("u9_frozen_post_train", "u8_living", "u9_cut_situation", "u9_no_look_ahead")
) + (("S4_p3_open_gate_vs_born64_static", "born64_plus_u9_open_gate", "born_qmps_r64_static", 3),)


def bottleneck2_verdict(primary: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Answers the carried-over question from the corrected primary tests alone (rule fixed before the run)."""
    tests = {
        "vs_frozen_twin": primary["S4_p3_gate_each_living_vs_frozen"],
        "vs_global_gate": primary["S4_p3_gate_each_vs_global"],
        "vs_born64_static": primary["S4_p3_gate_each_vs_born64_static"],
    }
    passed = {k: bool(t["holm_passed"]) for k, t in tests.items()}
    if all(passed.values()):
        verdict = "CLEAN_WIN"
    elif passed["vs_frozen_twin"]:
        verdict = "PARTIAL"
    else:
        verdict = "NULL"
    return {
        "verdict": verdict,
        "rule": (
            "After the reversal (Phase 3, after Holm). CLEAN_WIN: the per-word-gate arm beats its frozen twin, the "
            "same settings with one global gate, AND the static habit alone. PARTIAL: it beats its frozen twin, the "
            "contrast that was null in ZN-OTHELLO-01, but not both others: a stale frozen voice can do harm, so "
            "beating it is not yet a gain, and without the global-gate contrast it is not the gate's doing. "
            "NULL: it does not beat its frozen twin."
        ),
        "p_holm": {k: float(t["p_holm"]) for k, t in tests.items()},
        "mean_diff": {k: float(t["mean_diff"]) for k, t in tests.items()},
        "zn_othello_01_p_holm_vs_frozen_twin": 0.828125,
    }


def run_suite4(
    born: BornQMPSHankelEngine,
    train: Sequence[Sequence[int]],
    cipher: SymbolCipher,
    preset: Preset02A,
    *,
    exclude_sq_moves: set[Tuple[int, ...]],
) -> Dict[str, Any]:
    seen = set(exclude_sq_moves)
    streams: List[List[Tuple[str, OthelloGame]]] = []
    for s in range(preset.s4_n_streams):
        stream = generate_suite4_rule_shift_stream(
            cipher, n_phase1=preset.s4_p1, n_phase2=preset.s4_p2, n_phase3=preset.s4_p3,
            seed=preset.s4_seed_base + s * 1009, exclude_sq_moves=seen,
        )
        seen.update(g.sq_moves for _, g in stream)
        streams.append(stream)

    def play(arm: Tuple[OthelloEngine, Optional[LivingU8OthelloEngine]], stream: Any) -> Dict[str, Any]:
        engine, core = arm
        try:
            if core is not None:
                core.fit_transcripts(train, vocab_size=NUM_PLAYABLE)
            return _evaluate_engine_suite4(engine, stream)
        finally:
            if core is not None:
                core.close()

    runs: Dict[str, List[Dict[str, Any]]] = {}
    for s, stream in enumerate(streams):
        arms = suite4_arms(born, preset.s4_fit_games, anchor_seed=246801 + s * 37)  # ZN-OTHELLO-01 seeds
        done = _parallel({n: (lambda a=a: play(a, stream)) for n, a in arms.items()})
        for n, r in done.items():
            runs.setdefault(n, []).append(r)

    models: Dict[str, Any] = {}
    for name, s_runs in runs.items():
        phases: Dict[str, Any] = {}
        for ph in _PHASES:
            rows = [r["phases"][ph] for r in s_runs]
            means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if not k.startswith(("per_game", "n_"))}
            phases[ph] = {
                "n_streams": len(rows),
                "n_games_per_stream": int(rows[0]["n_games"]),
                **means,
                "per_stream_twist_legal_mass": [float(r["twist_active_legal_mass"]) for r in rows],
                "per_stream_late_twist_legal_mass": [float(r["late_half_twist_legal_mass"]) for r in rows],
                "per_stream_late_twist_violation_mass": [float(r["late_half_twist_violation_mass"]) for r in rows],
            }
        models[name] = {
            "phases": phases,
            "mean_total_dk_norm": float(np.mean([r["total_dk_norm"] for r in s_runs])),
            "raw_negative_score_count": int(sum(r["raw_negative_score_count"] for r in s_runs)),
            "stream_diagnostics": [r["diagnostics"] for r in s_runs],
        }

    def family(tests: Sequence[Tuple[str, str, str, int]], seed: int) -> Dict[str, Dict[str, Any]]:
        raw: Dict[str, Dict[str, Any]] = {}
        for key, a, b, ph in tests:
            va, vb = (
                np.asarray(models[m]["phases"][_PHASES[ph - 1]]["per_stream_late_twist_legal_mass"]) for m in (a, b)
            )
            raw[key] = paired_sign_flip_pvalue(va - vb, max_exact_n=12, seed=seed + len(raw))
        return apply_holm_bonferroni(raw, alpha=0.05)

    primary, secondary = family(S4_PRIMARY, 6100), family(S4_SECONDARY, 6200)
    return {
        "stream_config": {
            "n_independent_streams": len(streams),
            "games_per_phase": [preset.s4_p1, preset.s4_p2, preset.s4_p3],
            "core_fit_games": preset.s4_fit_games,
            "stream_seed_base": preset.s4_seed_base,
        },
        "models": models,
        "paired_tests": primary,
        "secondary_paired_tests": secondary,
        "inferential_unit": "one stream, with games, anchors and a freshly fitted organism in every arm of its own",
        "min_attainable_p_holm": {
            "primary": len(primary) / 2 ** len(streams),
            "secondary": len(secondary) / 2 ** len(streams),
        },
        "bottleneck2_verdict": bottleneck2_verdict(primary),
        "notes": {
            "open_gate": (
                "Diagnostic bound: the living answer gets all the say its sharpness allows, whatever its bonds "
                "say. If even this arm does not beat the static habit, the shape of the gate is not what holds "
                "the combination back."
            ),
            "mean_live_say": (
                "See live_say_meaning in each gate_telemetry. With the per-word gate lambda_arb is the largest "
                "weight of any candidate in a query, so it is not comparable with the one weight of a global gate."
            ),
            "combined_arms": "No look-ahead voice: they differ from U8 by the situation read and the gate only.",
        },
    }


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #


def _core_diag(diag: Dict[str, Any]) -> Dict[str, Any]:
    """The core's own diagnostics, whether it stands alone or behind a habit."""
    return diag["u8"] if "u8" in diag else diag.get("u9", diag)


def structural_gates(
    split: Dict[str, int], frozen: Dict[str, Any], suite2: Dict[str, Any], suite3: Dict[str, Any],
    suite4: Dict[str, Any], *, reading_changed_nothing: bool,
) -> Dict[str, bool]:
    """What must hold for the numbers to mean anything. Scientific outcomes are not gates."""
    static, lived = suite2["static_read"]["models"], suite2["lived_context"]["models"]
    binding = suite2["lived_context"]["role_binding"]
    roles = binding["models"]
    s4 = suite4["models"]
    d = {k: static[k]["diagnostics"] for k in static}

    def masks(arm: str) -> List[int]:
        return [_core_diag(x)["arbitration_mask"] for x in s4[arm]["stream_diagnostics"]]

    def online(arm: str, core: str) -> List[int]:
        return [int(_core_diag(x)[f"{core}_online_motion_l1"]) for x in s4[arm]["stream_diagnostics"]]

    lives = (
        (lived["u9_living"], "u9", suite2["lived_context"]["n_games"]),
        (lived["u8_living"], "u8", suite2["lived_context"]["n_games"]),
        (roles["u9_role_bound"], "u9", binding["n_games"]),
    )
    return {
        "reading_changed_no_organism": bool(reading_changed_nothing),
        "every_lived_game_moved_a_replica_of_its_own": all(
            m["diagnostics"]["n_lives"] == n
            and len(m["diagnostics"][f"{core}_online_motion_l1_per_game"]) == n
            and all(x > 0 for x in m["diagnostics"][f"{core}_online_motion_l1_per_game"])
            for m, core, n in lives
        ),
        "roles_silent_until_refreshed_and_never_legal": (
            binding["n_plies_with_roles_silent"] == 2 * binding["n_games"]
            and binding["n_filled_slots"] == 2 * (binding["n_scored_plies"] - binding["n_plies_with_roles_silent"]) > 0
            and binding["n_filled_slots_that_are_legal_next_moves"] == 0
        ),
        "disjoint_splits_zero_overlap": all(v == 0 for k, v in split.items() if k.endswith("overlap")),
        "frozen_build_ids_match": (
            frozen["u8"]["build_id"] == DEFAULT_U8_BUILD_ID and frozen["u9"]["build_id"] == DEFAULT_U9_BUILD_ID
        ),
        "zero_negative_scores_everywhere": all(
            m["raw_negative_score_count"] == 0 for group in (static, lived, roles, s4) for m in group.values()
        ),
        "living_moves_and_frozen_does_not": (
            d["u9_living"]["u9_fit_motion_l1"] > 0
            and d["u8_living"]["u8_fit_motion_l1"] > 0
            and d["u9_frozen_birth"]["u9_fit_motion_l1"] == 0
            and d["u8_frozen_birth"]["u8_fit_motion_l1"] == 0
            and all(x > 0 for x in online("born64_plus_u9_living", "u9") + online("u9_living", "u9"))
            and all(x == 0 for x in online("born64_plus_u9_frozen", "u9") + online("u9_frozen_post_train", "u9"))
        ),
        "switches_differ_by_exactly_one_bit": (
            d["u9_living"]["read_mask"] ^ d["u9_cut_situation"]["read_mask"] == U7_CUT_SITUATION
            and d["u9_living"]["read_mask"] == d["u9_no_look_ahead"]["read_mask"]
            and roles["u9_role_bound"]["diagnostics"]["read_mask"] ^ roles["u9_cut_role"]["diagnostics"]["read_mask"]
            == U7_CUT_ROLE
            and all(
                a ^ b == U7_CUT_GATE_EACH and a & U7_CUT_GATE_EACH != 0
                for a, b in zip(masks("born64_plus_u9_living"), masks("born64_plus_u9_global_gate"))
            )
        ),
        "zero_intervention_identity": all(
            cf["zero_intervention_max_tv"] <= _ZERO_TV_TOL for cf in suite3["counterfactual_square_flip"].values()
        ),
        "holm_families_passable_with_8_streams": max(len(S4_PRIMARY), len(S4_SECONDARY)) / 2**8 < 0.05,
    }


def run_benchmark_02a(*, mode: str = "smoke", seed: int = 20261224) -> Dict[str, Any]:
    _require(mode in PRESETS_02A, f"Unknown mode: {mode}")
    preset = PRESETS_02A[mode]
    t0 = time.perf_counter()
    bundle_sha, file_shas = compute_pre_run_bundle_sha256()
    git_prov = get_git_provenance()
    frozen = frozen_core_provenance()  # loads both cores before any thread starts

    times: Dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        times[name] = float(time.perf_counter() - since)
        return time.perf_counter()

    ds = generate_othello_dataset(n_train=preset.n_train, n_val=preset.n_val, n_test=preset.n_test, seed=seed)
    split = ds.verify_disjoint()
    train = [g.sym_moves for g in ds.train_games]
    baselines: Dict[str, OthelloEngine] = {
        "uniform": UniformOthelloEngine(),
        "pairwise_bigram": PairwiseBigramPPMIEngine(rank=32),
        "born_qmps_r64": BornQMPSHankelEngine(rank=64),
    }
    for eng in baselines.values():
        eng.fit_transcripts(train, vocab_size=NUM_PLAYABLE)
    born = baselines["born_qmps_r64"]
    _require(isinstance(born, BornQMPSHankelEngine), "born_qmps_r64 type mismatch")
    t = lap("baselines", t0)

    owners = fit_core_engines(preset, train)
    as_fitted = {k: e._org.state_digest() for k, e in owners.items()}
    t = lap("fit_cores", t)
    try:
        u9 = owners["u9_living"]
        _require(isinstance(u9, LivingU9OthelloEngine), "u9_living type mismatch")
        views = u9_read_views(u9)
        standalone = {k: e for k, e in owners.items() if k != "u9_role_bound"}
        engines: Dict[str, OthelloEngine] = {**baselines, **standalone, **views, **gated_arms(born, owners, train)}

        suite1 = run_suite1({**baselines, **standalone, **views}, train, ds.cipher, n_perm=preset.s1_n_perm)
        suite1["look_ahead_depth_profile"] = look_ahead_depth_profile(u9, views)
        t = lap("suite1", t)
        suite3 = run_suite3(
            born, owners, views, ds.val_games, ds.test_games, ds.cipher, cases_per_game=preset.s3_cases_per_game
        )
        t = lap("suite3", t)
        suite2 = {"static_read": run_suite2_static(engines, ds.test_games)}
        t = lap("suite2_static", t)
        # Asking teaches nothing: Suites 1, 3 and the static read all saw the organisms as fitted.
        reading_changed_nothing = as_fitted == {k: e._org.state_digest() for k, e in owners.items()}
        suite2["lived_context"] = run_suite2_lived(born, owners, ds.test_games, preset)
        t = lap("suite2_lived", t)
    finally:
        for e in owners.values():
            e.close()

    suite4 = run_suite4(
        born, train, ds.cipher, preset,
        exclude_sq_moves={g.sq_moves for g in (*ds.train_games, *ds.val_games, *ds.test_games)},
    )
    lap("suite4", t)

    gates = structural_gates(
        split, frozen, suite2, suite3, suite4, reading_changed_nothing=reading_changed_nothing
    )
    receipt: Dict[str, Any] = {
        "experiment": "ZN-OTHELLO-02A",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "mode": mode,
        "seed": int(seed),
        "cipher_seed": int(ds.cipher.seed),
        "cipher_sha256": ds.cipher.digest(),
        "provenance": {
            **git_prov,
            "pre_run_bundle_sha256": bundle_sha,
            "file_sha256": file_shas,
            "frozen_cores": frozen,
        },
        "dataset": split,
        "core_settings": {"suites_1_to_3": CORE_FIT_S123, "suite_4": CORE_FIT_S4, "fit_games": preset.fit_games},
        "suite1_board_geometry": suite1,
        "suite2_depth_legality": suite2,
        "suite3_board_readout_and_counterfactual": suite3,
        "suite4_rule_shift_adaptation": suite4,
        "structural_gates": gates,
        "all_structural_gates_passed": bool(all(gates.values())),
        "section_times_sec": times,
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    verify_receipt_hygiene(json.dumps(receipt, sort_keys=True))
    return receipt


def _canonical_json_bytes(payload: Dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _strip_timings(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {**payload, "elapsed_sec": 0.0, "section_times_sec": {k: 0.0 for k in payload["section_times_sec"]}}


def _print_tests(label: str, tests: Dict[str, Dict[str, Any]]) -> None:
    for k, t in tests.items():
        print(f"  {label} {k:68s}: diff={t['mean_diff']:+.5f} p_raw={t['p_raw']:.4f} p_holm={t['p_holm']:.4f}")


def print_summary(r: Dict[str, Any]) -> None:
    print(f"\n=== ZN-OTHELLO-02A ({r['mode']}, seed={r['seed']}, elapsed={r['elapsed_sec']:.1f}s) ===")
    print("Sections (s):", {k: round(v, 1) for k, v in r["section_times_sec"].items()})
    print("Suite 1 - 2D geometry (zero coordinates supplied):")
    for m, x in r["suite1_board_geometry"]["models"].items():
        print(f"  {m:28s}: rho={x['spearman_neg_dist_2d']:+.3f} adj8={x['adj8_auroc']:.3f} R2={x['cv5_coord_r2']:+.3f}")
    print("  look-ahead:", r["suite1_board_geometry"]["look_ahead_depth_profile"])
    s2 = r["suite2_depth_legality"]
    for label, block in (
        ("static", s2["static_read"]), ("lived", s2["lived_context"]), ("roles", s2["lived_context"]["role_binding"]),
    ):
        print(f"Suite 2 - {label} (ALL | UNSEEN squares only):")
        for m, x in block["models"].items():
            b = x["bins"]["all_1_55"]
            print(
                f"  {m:28s}: t1={b['top1_legal']*100:5.1f}% lm={b['legal_mass']*100:5.2f}% ppl={b['perplexity']:6.2f} "
                f"played={b['played_violation_mass']*100:4.1f}% | t1={b['unseen_top1_legal']*100:5.1f}% "
                f"lm={b['unseen_legal_mass']*100:5.2f}% ppl={b['unseen_perplexity']:6.2f}"
            )
        _print_tests(label, block["paired_tests"])
    s3 = r["suite3_board_readout_and_counterfactual"]
    print("Suite 3 - board readout and counterfactual square flip:")
    for m, bins in s3["linear_board_readout"].items():
        b = bins["all_1_55"]
        print(f"  {m:28s}: 3cls={b['playable60_3class_bal_acc']*100:5.1f}% occ={b['playable60_occupied_vs_empty_bal_acc']*100:5.1f}%")
    for m, c in s3["counterfactual_square_flip"].items():
        print(
            f"  CF {m:25s}: targ={c['targeted_mean_cf_shift']:+.5f} wrong={c['wrong_square_mean_cf_shift']:+.5f} "
            f"rand={c['random_dir_mean_cf_shift']:+.5f} zeroTV={c['zero_intervention_max_tv']:.1e}"
        )
    _print_tests("cf", s3["counterfactual_holm_tests"])
    s4 = r["suite4_rule_shift_adaptation"]
    print(f"Suite 4 - {s4['stream_config']['n_independent_streams']} streams (late-half legal mass / violation mass):")
    for m, x in s4["models"].items():
        p2, p3 = (x["phases"][p] for p in _PHASES[1:])
        say = [_core_diag(d).get("gate_telemetry", {}).get("mean_live_say", 0.0) for d in x["stream_diagnostics"]]
        print(
            f"  {m:28s}: P2 {p2['late_half_twist_legal_mass']*100:5.2f}% / {p2['late_half_twist_violation_mass']*100:5.2f}% | "
            f"P3 {p3['late_half_twist_legal_mass']*100:5.2f}% / {p3['late_half_twist_violation_mass']*100:5.2f}% | say={np.mean(say):.4f}"
        )
    _print_tests("primary  ", s4["paired_tests"])
    _print_tests("secondary", s4["secondary_paired_tests"])
    print("Bottleneck #2:", json.dumps(s4["bottleneck2_verdict"], indent=2))
    print("Structural gates:", json.dumps(r["structural_gates"], indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ZN-OTHELLO-02A Frozen U9 Plug-In Benchmark")
    parser.add_argument("--mode", choices=tuple(PRESETS_02A), default="smoke")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--deterministic-json", action="store_true", help="Zero the wall-clock fields")
    parser.add_argument("--require-clean-git", action="store_true", help="Fail closed on a dirty working tree")
    args = parser.parse_args(argv)
    if args.require_clean_git:
        _require(not get_git_provenance()["dirty"], "Dirty Git working tree refused under --require-clean-git")

    receipt = run_benchmark_02a(mode=args.mode, seed=args.seed)
    if args.deterministic_json:
        receipt = _strip_timings(receipt)
    raw = _canonical_json_bytes(receipt)
    verify_receipt_hygiene(raw.decode("utf-8"))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        args.output.with_suffix(args.output.suffix + ".sha256").write_text(f"{sha}  {args.output.name}\n", encoding="utf-8")
        print(f"Wrote {args.output.name} (sha256={sha})")
    print_summary(receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
