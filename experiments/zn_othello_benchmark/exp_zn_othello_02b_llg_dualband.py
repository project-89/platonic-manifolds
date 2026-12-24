#!/usr/bin/env python3
"""
ZN-OTHELLO-02B: Living Gyrotropic (LLG) + Dual-Band + Euler Low-Floor Bessel +
Non-Commuting so(D) Operator Plug-In Benchmark & 1-by-1 Causal Ablation Suite
==============================================================================

Builds cleanly on top of the locked `ZN-OTHELLO-01` reusable Othello Living-Mind
benchmark harness (`zero_nn/othello_harness.py` — untouched) using the exact
same seed (`20261224`), `SymbolCipher`, disjoint dataset splits (`2,000 / 150 / 80`),
and 8 strictly independent 3-phase Suite 4 streams (smoke streams use offset seeds).

Evaluates:
  - Locked `ZN-OTHELLO-01` baselines: `uniform`, `pairwise_bigram`,
    `born_qmps_r64`, `born_qmps_r128`, `living_born_clr`, `permanent_blacklist_control`
  - Candid non-living comparators (`dK/dt = 0`, ZERO LLG fast spins):
    `born_qmps_r64_seen_refractory`, `pairwise_bigram_seen_refractory`,
    `q_slow_ridge_only`, `slow_dualband_ridge_only`
  - Full Living LLG Dual-Band engine (`living_llg_dualband`), frozen control
    (`living_llg_frozen_dK0`), shuffled-order control (`living_llg_shuffled_order`)
  - Mandatory 1-by-1 single-factor causal ablations:
    `ablate_no_precession`, `ablate_no_refractory_band`, `living_llg_qslow_only`
    (drops only the move-parity band), `ablate_no_cayley_transport` (identity transport,
    same field and precession drive), `ablate_no_weak_link_abstention`,
    `ablate_high_floor_local` (site floor 0.25 vs 0.01 only), `ablate_global_scalar_gate`
  - Site bonds move only under Suite 4 feedback, so the two site-kinetics controls are
    reported in Suites 1-3 as an exact identity check, never as a causal contrast
  - Cleanly separated combined arm: `born64_plus_living_llg`

Explicitly decomposes Suite 2 into BOTH overall `(top1_legal, legal_mass, PPL)`
AND unseen-square-conditioned `(unseen_top1_legal, unseen_legal_mass, unseen_PPL)`
so seen-symbol refractory suppression is never conflated with genuine unseen-square
sequence/board modeling lift.

Epistemic Tier: PRELIMINARY / EXPLORATORY.
Runtime Purity: Pure Python stdlib + NumPy ONLY; ZERO neural networks, ZERO SGD,
ZERO SciPy, ZERO Othello rules/coordinates/colors leaked to any engine, ZERO
bare `assert`s (`-IB` == `-IBO` byte-exact deterministic parity).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.zn_othello_benchmark.exp_zn_othello_bench import (  # noqa: E402
    DEPTH_BINS,
    _collect_engine_states_and_boards,
    _evaluate_embedding_geometry,
    _evaluate_engine_suite4,
    _fit_linear_board_probe,
    _geodesic_rotate_on_sphere,
    _score_board_probe,
    apply_holm_bonferroni,
    generate_suite4_rule_shift_stream,
    paired_sign_flip_pvalue,
)
from zero_nn.othello_harness import (  # noqa: E402
    NUM_PLAYABLE,
    PLAYABLE_SQUARES,
    TWIST_NW_BORDER_SQS,
    TWIST_SE_BORDER_SQS,
    BornQMPSHankelEngine,
    LivingBornCLREngine,
    OthelloBoard,
    OthelloDataset,
    OthelloEngine,
    OthelloGame,
    PairwiseBigramPPMIEngine,
    SymbolCipher,
    UniformOthelloEngine,
    compute_empirical_hankel_cca_embeddings,
    generate_othello_dataset,
    tie_aware_top1_legal,
    tie_aware_topk_legal_precision,
)
from zero_nn.othello_llg_engine import (  # noqa: E402
    BornPlusLivingLLGEngine,
    LivingLLGConfig,
    LivingLLGDualBandEngine,
    SeenRefractoryWrapperEngine,
    SlowDualBandRidgeEngine,
)
from zero_nn.path_hygiene import verify_zero_path_leaks  # noqa: E402


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


# Evaluator-only physical twist regions for post-stream Euler bond telemetry (NEVER shown to any engine!)
_NW_BORDER_SQ = frozenset(TWIST_NW_BORDER_SQS)
_SE_BORDER_SQ = frozenset(TWIST_SE_BORDER_SQS)

_MELT_K = 0.20    # bond counts as melted strictly below this
_REVIVE_K = 0.50  # a previously melted bond counts as revived strictly above this
_ZERO_TV_TOL = 1e-12

_S4_CONFIRMATORY_SEED_BASE = 20269999          # identical to ZN-OTHELLO-01
_S4_SMOKE_SEED_BASE = 20269999 + 100_000       # disjoint from every confirmatory stream seed

# Identical fit and identical feedback-free dynamics to `living_llg_dualband`
_SITE_KINETICS_CONTROLS = ("ablate_high_floor_local", "ablate_global_scalar_gate")


# --------------------------------------------------------------------------- #
# Provenance Helpers
# --------------------------------------------------------------------------- #


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def compute_pre_run_bundle_sha256() -> Tuple[str, Dict[str, str]]:
    """Deterministic SHA-256 bundle over core harness, LLG engine, benchmark, and tests."""
    files = [
        REPO_ROOT / "zero_nn" / "othello_harness.py",
        REPO_ROOT / "zero_nn" / "othello_llg_engine.py",
        REPO_ROOT / "experiments" / "zn_othello_benchmark" / "exp_zn_othello_bench.py",
        REPO_ROOT / "experiments" / "zn_othello_benchmark" / "exp_zn_othello_02b_llg_dualband.py",
        REPO_ROOT / "tests" / "test_othello_llg_engine.py",
    ]
    per_file: Dict[str, str] = {}
    bundle = hashlib.sha256()
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        dig = _sha256_file(p) if p.is_file() else "MISSING"
        per_file[rel] = dig
        bundle.update(f"{rel}:{dig}\n".encode("utf-8"))
    return bundle.hexdigest(), per_file


def get_git_provenance() -> Dict[str, Any]:
    def _run(args: Sequence[str]) -> str:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    try:
        head = _run(["rev-parse", "HEAD"])
        branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
        status = _run(["status", "--porcelain"])
        dirty = len(status) > 0
    except Exception:
        head, branch, dirty = "UNKNOWN", "UNKNOWN", True
    return {"git_head": head, "git_branch": branch, "dirty": bool(dirty)}


# --------------------------------------------------------------------------- #
# Suite 1: Emergent 2D Board Geometry (Zero Coordinates Supplied)
# --------------------------------------------------------------------------- #


def run_suite1_02b(
    engines: Dict[str, OthelloEngine],
    train_sym_games: Sequence[Sequence[int]],
    cipher: SymbolCipher,
    *,
    n_perm: int = 1000,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    perm_targets = {
        "born_qmps_r64",
        "q_slow_ridge_only",
        "slow_dualband_ridge_only",
        "living_llg_dualband",
        "living_llg_qslow_only",
        "ablate_no_refractory_band",
        "ablate_no_cayley_transport",
    }
    for name, eng in engines.items():
        if name in _SITE_KINETICS_CONTROLS or name in (
            "born_qmps_r64_seen_refractory", "pairwise_bigram_seen_refractory", "born64_plus_living_llg"
        ):
            continue  # Shares exact same base embedding (avoid redundant duplicate entries)
        emb = eng.get_symbol_embeddings()
        if emb is None:
            continue
        np_i = n_perm if name in perm_targets else 0
        results[name] = _evaluate_embedding_geometry(emb, cipher, n_perm=np_i, perm_seed=2100 + len(results))

    cca_emb = compute_empirical_hankel_cca_embeddings(train_sym_games, vocab_size=NUM_PLAYABLE, rank=16)
    results["empirical_hankel_cca_r16"] = _evaluate_embedding_geometry(
        cca_emb, cipher, n_perm=n_perm, perm_seed=2900
    )
    null_cipher = SymbolCipher.from_seed(cipher.seed + 54321)
    results["shuffled_symbol_null"] = _evaluate_embedding_geometry(cca_emb, null_cipher, n_perm=0)
    return {"models": results}


# --------------------------------------------------------------------------- #
# Suite 2: Overall & Unseen-Square-Conditioned Depth Legality (ply 1..55)
# --------------------------------------------------------------------------- #


def _evaluate_engine_suite2_with_unseen(
    engine: OthelloEngine,
    test_games: Sequence[OthelloGame],
    *,
    floor_eps: float = 1e-6,
    record_per_ply: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate Suite 2 with BOTH overall AND strictly unseen-square-conditioned
    legality metrics so seen-symbol refractoriness is transparently separated
    from genuine unseen-square sequence/board modeling lift.
    """
    V = NUM_PLAYABLE
    bin_acc: Dict[str, Dict[str, List[float]]] = {
        bname: {
            "top1_legal": [],
            "top_min3_legal_prec": [],
            "prec_at_L": [],
            "legal_mass": [],
            "played_viol_mass": [],
            "nll": [],
            "oracle_nll": [],
            "unseen_top1_legal": [],
            "unseen_legal_mass": [],
            "unseen_nll": [],
        }
        for bname, _, _ in DEPTH_BINS
    }
    per_game: Dict[str, List[float]] = {
        "legal_mass": [],
        "top1_legal": [],
        "mean_nll": [],
        "unseen_legal_mass": [],
        "unseen_top1_legal": [],
        "unseen_mean_nll": [],
        "opening_top1_legal": [],
        "opening_unseen_legal_mass": [],
        "endgame_unseen_top1_legal": [],
    }
    per_ply_acc: Dict[int, Dict[str, List[float]]] = {
        ply: {
            "top1_legal": [],
            "legal_mass": [],
            "unseen_top1_legal": [],
            "unseen_legal_mass": [],
            "nll": [],
            "oracle_nll": [],
        }
        for ply in range(1, 56)
    }

    total_neg_count = 0
    total_score_entries = 0
    min_raw_score = float("inf")
    total_plies = 0

    for g in test_games:
        engine.reset_game()
        played_mask = np.zeros(V, dtype=bool)
        g_acc: Dict[str, List[float]] = {k: [] for k in per_game}

        for t, sym in enumerate(g.sym_moves):
            ply = t + 1
            if ply > 55:
                break
            p, diag = engine.predict_next_distribution()
            total_neg_count += int(diag.get("raw_negative_count", 0))
            total_score_entries += V
            mr = float(diag.get("min_raw_score", float(np.min(p))))
            if mr < min_raw_score:
                min_raw_score = mr

            lmask = g.legal_sym_masks[t]
            n_legal = int(np.sum(lmask))
            _require(n_legal >= 1, "Empty legal mask in test game")
            t1 = tie_aware_top1_legal(p, lmask)
            t3 = tie_aware_topk_legal_precision(p, lmask, k=min(3, n_legal))
            pL = tie_aware_topk_legal_precision(p, lmask, k=n_legal)
            lm = float(np.sum(p[lmask]))
            pv = float(np.sum(p[played_mask])) if bool(np.any(played_mask)) else 0.0
            p_safe = (1.0 - floor_eps) * float(p[int(sym)]) + floor_eps / float(V)
            nll = -math.log(max(p_safe, 1e-30))
            or_nll = math.log(float(n_legal))

            # Strictly unseen-square-conditioned distribution (zeroes already-played symbols!)
            unseen_mask = ~played_mask
            n_unseen = int(np.sum(unseen_mask))
            _require(n_unseen >= n_legal >= 1, "Invalid unseen mask count")
            p_un = p * unseen_mask
            s_un = float(np.sum(p_un))
            if s_un > 1e-15:
                p_un = p_un / s_un
            else:
                p_un = unseen_mask.astype(np.float64) / float(n_unseen)
            un_t1 = tie_aware_top1_legal(p_un, lmask)
            un_lm = float(np.sum(p_un[lmask]))
            p_un_safe = (1.0 - floor_eps) * float(p_un[int(sym)]) + floor_eps / float(n_unseen)
            un_nll = -math.log(max(p_un_safe, 1e-30))

            for bname, lo, hi in DEPTH_BINS:
                if lo <= ply <= hi:
                    ba = bin_acc[bname]
                    ba["top1_legal"].append(t1)
                    ba["top_min3_legal_prec"].append(t3)
                    ba["prec_at_L"].append(pL)
                    ba["legal_mass"].append(lm)
                    ba["played_viol_mass"].append(pv)
                    ba["nll"].append(nll)
                    ba["oracle_nll"].append(or_nll)
                    ba["unseen_top1_legal"].append(un_t1)
                    ba["unseen_legal_mass"].append(un_lm)
                    ba["unseen_nll"].append(un_nll)

            if record_per_ply:
                pp = per_ply_acc[ply]
                pp["top1_legal"].append(t1)
                pp["legal_mass"].append(lm)
                pp["unseen_top1_legal"].append(un_t1)
                pp["unseen_legal_mass"].append(un_lm)
                pp["nll"].append(nll)
                pp["oracle_nll"].append(or_nll)

            g_acc["legal_mass"].append(lm)
            g_acc["top1_legal"].append(t1)
            g_acc["mean_nll"].append(nll)
            g_acc["unseen_legal_mass"].append(un_lm)
            g_acc["unseen_top1_legal"].append(un_t1)
            g_acc["unseen_mean_nll"].append(un_nll)
            if ply <= 12:
                g_acc["opening_top1_legal"].append(t1)
                g_acc["opening_unseen_legal_mass"].append(un_lm)
            if ply >= 37:
                g_acc["endgame_unseen_top1_legal"].append(un_t1)

            played_mask[int(sym)] = True
            total_plies += 1
            engine.observe_move(int(sym))

        for k in per_game:
            per_game[k].append(float(np.mean(g_acc[k])) if g_acc[k] else 0.0)

    bins_summary: Dict[str, Any] = {}
    for bname, _, _ in DEPTH_BINS:
        ba = bin_acc[bname]
        mean_nll = float(np.mean(ba["nll"]))
        mean_un_nll = float(np.mean(ba["unseen_nll"]))
        mean_or = float(np.mean(ba["oracle_nll"]))
        bins_summary[bname] = {
            "n_plies": int(len(ba["nll"])),
            "top1_legal": float(np.mean(ba["top1_legal"])),
            "top_min3_legal_prec": float(np.mean(ba["top_min3_legal_prec"])),
            "prec_at_L": float(np.mean(ba["prec_at_L"])),
            "legal_mass": float(np.mean(ba["legal_mass"])),
            "played_violation_mass": float(np.mean(ba["played_viol_mass"])),
            "mean_nll": mean_nll,
            "perplexity": float(math.exp(mean_nll)),
            "unseen_top1_legal": float(np.mean(ba["unseen_top1_legal"])),
            "unseen_legal_mass": float(np.mean(ba["unseen_legal_mass"])),
            "unseen_mean_nll": mean_un_nll,
            "unseen_perplexity": float(math.exp(mean_un_nll)),
            "oracle_nll": mean_or,
            "oracle_ppl": float(math.exp(mean_or)),
            "kl_to_oracle": float(mean_nll - mean_or),
            "unseen_kl_to_oracle": float(mean_un_nll - mean_or),
        }

    out: Dict[str, Any] = {
        "bins": bins_summary,
        "total_plies": int(total_plies),
        "raw_negative_score_count": int(total_neg_count),
        "raw_negative_score_rate": float(total_neg_count / max(total_score_entries, 1)),
        "min_raw_score": float(min_raw_score),
        "diagnostics": engine.diagnostics(),
        "per_game": per_game,
    }
    if record_per_ply:
        curve: List[Dict[str, Any]] = []
        for ply in range(1, 56):
            pp = per_ply_acc[ply]
            if not pp["nll"]:
                continue
            curve.append(
                {
                    "ply": int(ply),
                    "top1_legal": float(np.mean(pp["top1_legal"])),
                    "legal_mass": float(np.mean(pp["legal_mass"])),
                    "unseen_top1_legal": float(np.mean(pp["unseen_top1_legal"])),
                    "unseen_legal_mass": float(np.mean(pp["unseen_legal_mass"])),
                    "mean_nll": float(np.mean(pp["nll"])),
                    "oracle_nll": float(np.mean(pp["oracle_nll"])),
                }
            )
        out["per_ply_curve"] = curve
        out["first_ply_below_50pct_top1"] = next((c["ply"] for c in curve if c["top1_legal"] < 0.50), None)
        out["first_ply_below_30pct_top1"] = next((c["ply"] for c in curve if c["top1_legal"] < 0.30), None)
    return out


def run_suite2_02b(
    engines: Dict[str, OthelloEngine],
    test_games: Sequence[OthelloGame],
) -> Dict[str, Any]:
    curve_targets = {
        "born_qmps_r64",
        "born_qmps_r64_seen_refractory",
        "q_slow_ridge_only",
        "slow_dualband_ridge_only",
        "living_llg_dualband",
        "living_llg_qslow_only",
        "ablate_no_precession",
        "ablate_no_refractory_band",
        "ablate_no_weak_link_abstention",
        "ablate_no_cayley_transport",
        "born64_plus_living_llg",
    }
    model_res: Dict[str, Any] = {}
    for name, eng in engines.items():
        model_res[name] = _evaluate_engine_suite2_with_unseen(
            eng, test_games, record_per_ply=(name in curve_targets)
        )

    paired_raw: Dict[str, Dict[str, Any]] = {}

    def _add_pair(key: str, a_name: str, b_name: str, field: str, invert: bool = False) -> None:
        if a_name not in model_res or b_name not in model_res:
            return
        va = np.asarray(model_res[a_name]["per_game"][field], dtype=np.float64)
        vb = np.asarray(model_res[b_name]["per_game"][field], dtype=np.float64)
        diffs = (vb - va) if invert else (va - vb)
        paired_raw[key] = paired_sign_flip_pvalue(diffs, seed=1200 + len(paired_raw))

    # Core comparator tests (overall + strictly unseen-square-conditioned!)
    _add_pair("llg_vs_born64_lmass", "living_llg_dualband", "born_qmps_r64", "legal_mass")
    _add_pair("llg_vs_born64_unseen_lmass", "living_llg_dualband", "born_qmps_r64", "unseen_legal_mass")
    _add_pair("llg_vs_born64_seen_ref_unseen_lmass", "living_llg_dualband", "born_qmps_r64_seen_refractory", "unseen_legal_mass")
    _add_pair("llg_vs_born64_seen_ref_unseen_top1", "living_llg_dualband", "born_qmps_r64_seen_refractory", "unseen_top1_legal")
    _add_pair("llg_vs_bigram_seen_ref_unseen_lmass", "living_llg_dualband", "pairwise_bigram_seen_refractory", "unseen_legal_mass")
    _add_pair("llg_vs_q_slow_ridge_unseen_lmass", "living_llg_dualband", "q_slow_ridge_only", "unseen_legal_mass")
    _add_pair("llg_vs_q_slow_ridge_unseen_top1", "living_llg_dualband", "q_slow_ridge_only", "unseen_top1_legal")
    _add_pair("llg_vs_slow_dualband_ridge_unseen_lmass", "living_llg_dualband", "slow_dualband_ridge_only", "unseen_legal_mass")
    _add_pair("llg_vs_slow_dualband_ridge_unseen_top1", "living_llg_dualband", "slow_dualband_ridge_only", "unseen_top1_legal")
    # Parity vs. non-parity attribution (2x2: living LLG on/off x rotary parity band on/off)
    _add_pair("llg_qslow_only_vs_q_slow_ridge_unseen_lmass", "living_llg_qslow_only", "q_slow_ridge_only", "unseen_legal_mass")
    _add_pair("llg_qslow_only_vs_q_slow_ridge_unseen_top1", "living_llg_qslow_only", "q_slow_ridge_only", "unseen_top1_legal")
    _add_pair("llg_parity_band_vs_llg_qslow_only_unseen_lmass", "living_llg_dualband", "living_llg_qslow_only", "unseen_legal_mass")
    _add_pair("ridge_parity_band_vs_q_slow_ridge_unseen_lmass", "slow_dualband_ridge_only", "q_slow_ridge_only", "unseen_legal_mass")
    # 1-by-1 causal ablations & controls
    _add_pair("llg_vs_no_precession_unseen_lmass", "living_llg_dualband", "ablate_no_precession", "unseen_legal_mass")
    _add_pair("llg_vs_no_refractory_lmass", "living_llg_dualband", "ablate_no_refractory_band", "legal_mass")
    _add_pair("llg_vs_no_refractory_unseen_lmass", "living_llg_dualband", "ablate_no_refractory_band", "unseen_legal_mass")
    _add_pair("llg_vs_no_weak_link_abstention_unseen_lmass", "living_llg_dualband", "ablate_no_weak_link_abstention", "unseen_legal_mass")
    _add_pair("llg_vs_no_cayley_transport_unseen_lmass", "living_llg_dualband", "ablate_no_cayley_transport", "unseen_legal_mass")
    _add_pair("llg_vs_frozen_unseen_lmass", "living_llg_dualband", "living_llg_frozen_dK0", "unseen_legal_mass")
    _add_pair("llg_vs_shuffled_order_lmass", "living_llg_dualband", "living_llg_shuffled_order", "legal_mass")
    # Pure fast-wave LLG (zero slow band!) vs Born-QMPS r=64
    _add_pair("fast_only_vs_born64_unseen_lmass", "ablate_no_refractory_band", "born_qmps_r64", "unseen_legal_mass")
    # Cleanly separated combined arm vs seen-refractory comparator
    _add_pair("born64_plus_llg_vs_born64_seen_ref_unseen_top1", "born64_plus_living_llg", "born_qmps_r64_seen_refractory", "unseen_top1_legal")

    # Suite 2 supplies no feedback, so site bonds never move: site-kinetics controls must match the
    # full engine exactly. Reported as an identity check, NOT as a causal contrast.
    full_pg = model_res["living_llg_dualband"]["per_game"]
    site_identity = {
        name: float(
            max(
                np.max(np.abs(np.asarray(full_pg[f]) - np.asarray(model_res[name]["per_game"][f])))
                for f in full_pg
            )
        )
        for name in _SITE_KINETICS_CONTROLS
    }

    return {
        "models": model_res,
        "paired_tests": apply_holm_bonferroni(paired_raw, alpha=0.05),
        "site_kinetics_not_identifiable_without_feedback": {
            "max_abs_per_game_diff_vs_full": site_identity,
            "note": "Site bonds update only in Suite 4; no Suite 2 causal claim is made for them.",
        },
    }


# --------------------------------------------------------------------------- #
# Suite 3: Board Readout & Paired Zero-TV-Exact Counterfactual Square-Flip
# --------------------------------------------------------------------------- #


def _run_counterfactual_with_per_game(
    engine: OthelloEngine,
    W_probe: np.ndarray,
    test_games: Sequence[OthelloGame],
    cipher: SymbolCipher,
    *,
    theta_rad: float = 0.35,
    cases_per_game: int = 4,
    seed: int = 909,
) -> Dict[str, Any]:
    """
    Identical geodesic counterfactual square-flip probe to `ZN-OTHELLO-01`
    with strict `zero_intervention_max_tv <= 1e-12` enforcement AND per-game
    specificity vectors archived for exact paired cross-model Holm contrasts!
    """
    # Decouple position/cell RNG from dimension-dependent random-direction RNG so EVERY
    # model is evaluated on the EXACT same (game, ply, chosen_cell, w_cell) pairs!
    rng_pos = np.random.default_rng(int(seed))
    rng_dir = np.random.default_rng(int(seed) + 100003)
    W_dir = W_probe[:-1, :, :]
    d = W_dir.shape[0]

    per_game_targ: List[float] = []
    per_game_wrong: List[float] = []
    per_game_rand: List[float] = []
    per_game_vs_wrong: List[float] = []
    per_game_vs_rand: List[float] = []
    game_ids: List[int] = []
    targ_added_list: List[float] = []
    targ_removed_list: List[float] = []
    zero_int_tvs: List[float] = []
    total_cases = 0

    for g_idx, g in enumerate(test_games):
        board = OthelloBoard()
        engine.reset_game()
        target_plies = set(
            int(x) for x in rng_pos.choice(np.arange(8, 33), size=min(cases_per_game, 25), replace=False)
        )
        g_t: List[float] = []
        g_w: List[float] = []
        g_r: List[float] = []

        for t, (sq, sym) in enumerate(zip(g.sq_moves, g.sym_moves)):
            ply = t + 1
            if ply in target_plies:
                st_opt = engine.extract_state()
                _require(st_opt is not None, f"Engine {engine.name} missing state for CF probe")
                st = np.asarray(st_opt, dtype=np.float64).reshape(-1)
                st = st / max(float(np.linalg.norm(st)), 1e-12)
                p_direct, _ = engine.predict_next_distribution()
                p_base = engine.predict_from_state(st)
                _require(p_base is not None, f"Engine {engine.name} missing predict_from_state")
                tv0 = 0.5 * float(np.sum(np.abs(p_base - p_direct)))
                zero_int_tvs.append(tv0)
                _require(
                    tv0 <= _ZERO_TV_TOL,
                    f"Zero-intervention prediction identity violated on {engine.name}: TV={tv0}",
                )

                rel = board.to_relative_board()
                occ_cells = [c for c in range(64) if int(rel[c]) != 0]
                if len(occ_cells) >= 2:
                    cand_order = [int(occ_cells[idx]) for idx in rng_pos.permutation(len(occ_cells))]
                    base_legal = set(board.legal_moves())
                    chosen_cell: Optional[int] = None
                    added_syms: List[int] = []
                    removed_syms: List[int] = []
                    for cell in cand_order:
                        b_cf = board.with_flipped_cell64(cell)
                        if b_cf is None:
                            continue
                        cf_legal = set(b_cf.legal_moves())
                        add_sq = sorted(cf_legal - base_legal)
                        rem_sq = sorted(base_legal - cf_legal)
                        if add_sq or rem_sq:
                            chosen_cell = cell
                            added_syms = [int(cipher.sq_to_sym[x]) for x in add_sq]
                            removed_syms = [int(cipher.sq_to_sym[x]) for x in rem_sq]
                            break

                    if chosen_cell is not None:
                        cur_rel = int(rel[chosen_cell])
                        cur_cls, tgt_cls = (1, 2) if cur_rel == 1 else (2, 1)
                        v_targ = W_dir[:, chosen_cell, tgt_cls] - W_dir[:, chosen_cell, cur_cls]
                        others = [c for c in occ_cells if c != chosen_cell]
                        w_cell = int(others[int(rng_pos.integers(0, len(others)))])
                        w_rel = int(rel[w_cell])
                        w_cur, w_tgt = (1, 2) if w_rel == 1 else (2, 1)
                        v_wrong = W_dir[:, w_cell, w_tgt] - W_dir[:, w_cell, w_cur]
                        v_rand = rng_dir.standard_normal(d)
                        if float(np.linalg.norm(v_targ - float(np.dot(v_targ, st)) * st)) > 1e-12:
                            def _shift_for(v_dir: np.ndarray) -> Tuple[float, Optional[float], Optional[float]]:
                                st_cf = _geodesic_rotate_on_sphere(st, v_dir, theta_rad)
                                p_cf = engine.predict_from_state(st_cf)
                                _require(p_cf is not None, "predict_from_state returned None")
                                add_d = float(np.mean(p_cf[added_syms] - p_base[added_syms])) if added_syms else None
                                rem_d = float(np.mean(p_base[removed_syms] - p_cf[removed_syms])) if removed_syms else None
                                parts = [x for x in (add_d, rem_d) if x is not None]
                                return float(np.mean(parts)), add_d, rem_d

                            s_t, a_t, r_t = _shift_for(v_targ)
                            s_w, _, _ = _shift_for(v_wrong)
                            s_r, _, _ = _shift_for(v_rand)
                            g_t.append(s_t)
                            g_w.append(s_w)
                            g_r.append(s_r)
                            if a_t is not None:
                                targ_added_list.append(a_t)
                            if r_t is not None:
                                targ_removed_list.append(r_t)
                            total_cases += 1

            board.step(int(sq))
            engine.observe_move(int(sym))

        if g_t:
            mt, mw, mr = float(np.mean(g_t)), float(np.mean(g_w)), float(np.mean(g_r))
            game_ids.append(g_idx)
            per_game_targ.append(mt)
            per_game_wrong.append(mw)
            per_game_rand.append(mr)
            per_game_vs_wrong.append(mt - mw)
            per_game_vs_rand.append(mt - mr)

    vs_wrong = paired_sign_flip_pvalue(per_game_vs_wrong, seed=1911)
    vs_rand = paired_sign_flip_pvalue(per_game_vs_rand, seed=1912)
    return {
        "n_games": int(len(per_game_targ)),
        "n_total_cases": int(total_cases),
        "theta_rad": float(theta_rad),
        "zero_intervention_max_tv": float(max(zero_int_tvs)) if zero_int_tvs else 0.0,
        "zero_intervention_mean_tv": float(np.mean(zero_int_tvs)) if zero_int_tvs else 0.0,
        "zero_intervention_identity_enforced": True,
        "targeted_mean_cf_shift": float(np.mean(per_game_targ)) if per_game_targ else 0.0,
        "wrong_square_mean_cf_shift": float(np.mean(per_game_wrong)) if per_game_wrong else 0.0,
        "random_dir_mean_cf_shift": float(np.mean(per_game_rand)) if per_game_rand else 0.0,
        "targeted_added_legality_prob_gain": float(np.mean(targ_added_list)) if targ_added_list else 0.0,
        "targeted_removed_legality_prob_drop": float(np.mean(targ_removed_list)) if targ_removed_list else 0.0,
        "vs_wrong_square": vs_wrong,
        "vs_random_dir": vs_rand,
        "per_game_ids": game_ids,
        "per_game_targeted": per_game_targ,
        "per_game_wrong_square": per_game_wrong,
        "per_game_random_dir": per_game_rand,
        "per_game_vs_wrong": per_game_vs_wrong,
        "per_game_vs_rand": per_game_vs_rand,
    }


def run_suite3_02b(
    engines: Dict[str, OthelloEngine],
    val_games: Sequence[OthelloGame],
    test_games: Sequence[OthelloGame],
    cipher: SymbolCipher,
    *,
    cases_per_game: int = 4,
) -> Dict[str, Any]:
    probe_targets = [
        k for k in (
            "born_qmps_r64",
            "born_qmps_r128",
            "q_slow_ridge_only",
            "slow_dualband_ridge_only",
            "living_llg_dualband",
            "living_llg_qslow_only",
            "living_llg_frozen_dK0",
            "ablate_no_precession",
            "ablate_no_refractory_band",
            "ablate_no_weak_link_abstention",
            "ablate_no_cayley_transport",
        )
        if k in engines
    ]
    cf_targets = {
        "born_qmps_r64",
        "q_slow_ridge_only",
        "slow_dualband_ridge_only",
        "living_llg_dualband",
        "living_llg_qslow_only",
        "ablate_no_precession",
        "ablate_no_refractory_band",
        "ablate_no_weak_link_abstention",
        "ablate_no_cayley_transport",
    }

    readout_results: Dict[str, Any] = {}
    cf_results: Dict[str, Any] = {}
    cf_raw_tests: Dict[str, Dict[str, Any]] = {}

    for name in probe_targets:
        eng = engines[name]
        X_val, B_val, _ = _collect_engine_states_and_boards(eng, val_games)
        X_te, B_te, plies_te = _collect_engine_states_and_boards(eng, test_games)
        W = _fit_linear_board_probe(X_val, B_val, ridge_lam=0.1)
        readout_results[name] = _score_board_probe(W, X_te, B_te, plies_te)

        if name == "living_llg_dualband":
            rng_null = np.random.default_rng(3333)
            B_shuf = B_te.copy()
            for ply in range(1, 56):
                idx = np.where(plies_te == ply)[0]
                if idx.size > 1:
                    B_shuf[idx] = B_te[rng_null.permutation(idx)]
            readout_results["shuffled_label_null"] = _score_board_probe(W, X_te, B_shuf, plies_te)

        if name in cf_targets:
            # Shared seed=909 ensures IDENTICAL test positions & cells sampled across models!
            cf = _run_counterfactual_with_per_game(
                eng, W, test_games, cipher, theta_rad=0.35, cases_per_game=cases_per_game, seed=909
            )
            cf_results[name] = cf
            cf_raw_tests[f"{name}_vs_wrong_square"] = cf["vs_wrong_square"]
            cf_raw_tests[f"{name}_vs_random_dir"] = cf["vs_random_dir"]

    # Direct paired per-game specificity contrasts (targeted - wrong_square) on matched games!
    def _add_cf_model_contrast(key: str, a: str, b: str) -> None:
        if a not in cf_results or b not in cf_results:
            return
        ma = dict(zip(cf_results[a]["per_game_ids"], cf_results[a]["per_game_vs_wrong"]))
        mb = dict(zip(cf_results[b]["per_game_ids"], cf_results[b]["per_game_vs_wrong"]))
        shared = sorted(set(ma.keys()) & set(mb.keys()))
        if shared:
            diffs = [ma[g] - mb[g] for g in shared]
            cf_raw_tests[key] = paired_sign_flip_pvalue(diffs, seed=2950 + len(cf_raw_tests))

    _add_cf_model_contrast("CF_contrast_llg_vs_born64", "living_llg_dualband", "born_qmps_r64")
    _add_cf_model_contrast("CF_contrast_llg_vs_slow_dualband", "living_llg_dualband", "slow_dualband_ridge_only")
    _add_cf_model_contrast("CF_contrast_llg_qslow_only_vs_q_slow_ridge", "living_llg_qslow_only", "q_slow_ridge_only")
    _add_cf_model_contrast("CF_contrast_fast_only_vs_born64", "ablate_no_refractory_band", "born_qmps_r64")

    return {
        "linear_board_readout": readout_results,
        "counterfactual_square_flip": cf_results,
        "counterfactual_holm_tests": apply_holm_bonferroni(cf_raw_tests, alpha=0.05),
    }


# --------------------------------------------------------------------------- #
# Suite 4: Unannounced 3-Phase Continual Rule-Shift & Reversal (8 Streams)
# --------------------------------------------------------------------------- #


def _site_bonds(engine: OthelloEngine) -> Optional[np.ndarray]:
    if isinstance(engine, LivingLLGDualBandEngine):
        return engine.site_bond_snapshot()
    if isinstance(engine, BornPlusLivingLLGEngine):
        return engine.llg.site_bond_snapshot()
    return None


def _stream_with_phase_end_snapshots(
    stream: Sequence[Tuple[str, OthelloGame]],
    snapshot: Callable[[], Optional[np.ndarray]],
    out: Dict[str, Optional[np.ndarray]],
) -> Iterator[Tuple[str, OthelloGame]]:
    """
    Yield `stream` unchanged, recording `snapshot()` after the last game of each phase has been
    fully processed. The locked Suite 4 evaluator consumes the stream lazily, so this is
    evaluator-side, read-only observation: the engine's trajectory is unaffected.
    """
    prev: Optional[str] = None
    for phase_name, game in stream:
        if prev is not None and phase_name != prev:
            out[prev] = snapshot()
        prev = phase_name
        yield phase_name, game
    if prev is not None:
        out[prev] = snapshot()


def _euler_region_telemetry(
    k_p2: Optional[np.ndarray],
    k_p3: Optional[np.ndarray],
    cipher: SymbolCipher,
) -> Dict[str, Any]:
    """
    Evaluator-only melt/revival identities from the bonds at the END of Phase 2 (`k_p2`, NW locked)
    and the END of Phase 3 (`k_p3`, NW reopened, SE locked). A square counts as revived only if it
    was actually melted at the end of Phase 2, so controls that never melt report zero revivals.
    """
    if k_p2 is None or k_p3 is None:
        return {}
    k2 = np.asarray(k_p2, dtype=np.float64)[cipher.sq_to_sym]  # indexed by playable square
    k3 = np.asarray(k_p3, dtype=np.float64)[cipher.sq_to_sym]
    nw = np.array([sq in _NW_BORDER_SQ for sq in range(NUM_PLAYABLE)], dtype=bool)
    se = np.array([sq in _SE_BORDER_SQ for sq in range(NUM_PLAYABLE)], dtype=bool)
    melted2 = k2 < _MELT_K
    melted3 = k3 < _MELT_K
    revived = melted2 & (k3 > _REVIVE_K)
    return {
        "p2_nw_n_melted": int(np.sum(melted2 & nw)),
        "p2_n_false_melts_outside_nw": int(np.sum(melted2 & ~nw)),
        "p3_nw_n_true_revived": int(np.sum(revived & nw)),
        "p3_se_n_melted": int(np.sum(melted3 & se)),
        "p3_n_false_melts_outside_se": int(np.sum(melted3 & ~se)),
        "exact_melt_revive_identity": bool(
            np.array_equal(melted2, nw) and np.array_equal(melted3, se) and np.array_equal(revived, nw)
        ),
        "p2_nw_mean_k": float(np.mean(k2[nw])),
        "p3_nw_mean_k": float(np.mean(k3[nw])),
        "p3_se_mean_k": float(np.mean(k3[se])),
        "p3_inner_mean_k": float(np.mean(k3[~nw & ~se])),
        "k_end_phase2_by_playable_sq": [float(x) for x in k2],
        "k_end_phase3_by_playable_sq": [float(x) for x in k3],
    }


def run_suite4_02b(
    fitted_engines: Dict[str, OthelloEngine],
    cipher: SymbolCipher,
    *,
    n_streams: int,
    n_phase1: int,
    n_phase2: int,
    n_phase3: int,
    stream_seed_base: int,
    exclude_sq_moves: Optional[set[Tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """
    In confirmatory mode, exact same 8 disjoint 3-phase continual rule-shift streams as `ZN-OTHELLO-01`
    (`standard -> lock_nw_border -> reopen_nw_lock_se_border`), re-instantiating
    fresh matched engines per stream for exact 2^{n_streams} paired sign-flip tests.
    """
    phases = ("phase1_standard", "phase2_lock_nw_border", "phase3_reopen_nw_lock_se_border")
    seen: set[Tuple[int, ...]] = set(exclude_sq_moves) if exclude_sq_moves is not None else set()
    streams: List[List[Tuple[str, OthelloGame]]] = []
    for s_idx in range(n_streams):
        st = generate_suite4_rule_shift_stream(
            cipher,
            n_phase1=n_phase1,
            n_phase2=n_phase2,
            n_phase3=n_phase3,
            seed=int(stream_seed_base) + s_idx * 1009,
            exclude_sq_moves=seen,
        )
        for _, g in st:
            seen.add(g.sq_moves)
        streams.append(st)

    born_r64 = fitted_engines["born_qmps_r64"]
    _require(isinstance(born_r64, BornQMPSHankelEngine), "born_qmps_r64 type mismatch")
    slow_db = fitted_engines["slow_dualband_ridge_only"]
    _require(isinstance(slow_db, SlowDualBandRidgeEngine), "slow_dualband_ridge_only type mismatch")
    llg_full = fitted_engines["living_llg_dualband"]
    _require(isinstance(llg_full, LivingLLGDualBandEngine), "living_llg_dualband type mismatch")
    # Same 0.25 kinetic floor as `ablate_high_floor_local`, but with the readout zero moved to the
    # floor as well. Shows how far the floor contrast depends on the fixed readout reference.
    rezeroed_cfg = replace(llg_full.cfg, site_k_floor=0.25, site_gate_zero=0.25)

    llg_arms = (
        "living_llg_dualband",
        "living_llg_qslow_only",
        "living_llg_frozen_dK0",
        "ablate_no_precession",
        "ablate_no_refractory_band",
        "ablate_high_floor_local",
        "ablate_global_scalar_gate",
        "ablate_no_weak_link_abstention",
        "ablate_no_cayley_transport",
    )
    for arm in llg_arms:
        _require(isinstance(fitted_engines[arm], LivingLLGDualBandEngine), f"{arm} type mismatch")

    model_names = [
        "born_qmps_r64_static",
        "living_born_clr",
        "permanent_blacklist_control",
        "slow_dualband_ridge_static",
        *llg_arms,
        "ablate_high_floor_rezeroed_gate",
        "born64_plus_living_llg",
    ]
    per_model_streams: Dict[str, List[Dict[str, Any]]] = {m: [] for m in model_names}

    for stream in streams:
        s4_engines: Dict[str, OthelloEngine] = {
            "born_qmps_r64_static": LivingBornCLREngine(
                born_r64, name="born_qmps_r64_static", frozen_ablation=True
            ),
            "living_born_clr": LivingBornCLREngine(
                born_r64, name="living_born_clr", frozen_ablation=False
            ),
            "permanent_blacklist_control": LivingBornCLREngine(
                born_r64, name="permanent_blacklist_control", permanent_blacklist_ablation=True
            ),
            "slow_dualband_ridge_static": slow_db.clone_fitted(new_name="slow_dualband_ridge_static"),
            **{arm: fitted_engines[arm].clone_fitted() for arm in llg_arms},  # type: ignore[attr-defined]
            "ablate_high_floor_rezeroed_gate": llg_full.clone_fitted(
                rezeroed_cfg, new_name="ablate_high_floor_rezeroed_gate"
            ),
            "born64_plus_living_llg": BornPlusLivingLLGEngine(
                born_r64, llg_full, name="born64_plus_living_llg"
            ),
        }
        for name in model_names:
            eng = s4_engines[name]
            snaps: Dict[str, Optional[np.ndarray]] = {}
            res = _evaluate_engine_suite4(
                eng,
                _stream_with_phase_end_snapshots(stream, lambda e=eng: _site_bonds(e), snaps),  # type: ignore[arg-type]
            )
            res["euler_region_telemetry"] = _euler_region_telemetry(snaps[phases[1]], snaps[phases[2]], cipher)
            per_model_streams[name].append(res)

    model_res: Dict[str, Any] = {}
    for name in model_names:
        s_runs = per_model_streams[name]
        agg_phases: Dict[str, Any] = {}
        for ph in phases:
            p_runs = [r["phases"][ph] for r in s_runs]
            agg_phases[ph] = {
                "n_streams": int(n_streams),
                "n_games_per_stream": int(p_runs[0]["n_games"]),
                "all_top1_legal": float(np.mean([p["all_top1_legal"] for p in p_runs])),
                "all_legal_mass": float(np.mean([p["all_legal_mass"] for p in p_runs])),
                "all_mean_nll": float(np.mean([p["all_mean_nll"] for p in p_runs])),
                "twist_active_top1_legal": float(np.mean([p["twist_active_top1_legal"] for p in p_runs])),
                "twist_active_legal_mass": float(np.mean([p["twist_active_legal_mass"] for p in p_runs])),
                "twist_violation_mass": float(np.mean([p["twist_violation_mass"] for p in p_runs])),
                "late_half_twist_top1_legal": float(np.mean([p["late_half_twist_top1_legal"] for p in p_runs])),
                "late_half_twist_legal_mass": float(np.mean([p["late_half_twist_legal_mass"] for p in p_runs])),
                "late_half_twist_violation_mass": float(np.mean([p["late_half_twist_violation_mass"] for p in p_runs])),
                "per_stream_twist_legal_mass": [float(p["twist_active_legal_mass"]) for p in p_runs],
                "per_stream_late_twist_legal_mass": [float(p["late_half_twist_legal_mass"]) for p in p_runs],
                "per_stream_twist_violation_mass": [float(p["twist_violation_mass"]) for p in p_runs],
            }
        model_res[name] = {
            "phases": agg_phases,
            "mean_total_dk_norm": float(np.mean([r["total_dk_norm"] for r in s_runs])),
            "raw_negative_score_count": int(sum(r["raw_negative_score_count"] for r in s_runs)),
            "stream_diagnostics": [r["diagnostics"] for r in s_runs],
            "stream_euler_telemetry": [r["euler_region_telemetry"] for r in s_runs],
        }

    # With n streams the exact one-sided sign-flip p-value cannot go below 2^-n (1/256 for n = 8), so
    # a Holm family of 13+ tests could never pass at alpha = 0.05. Mechanism-attribution contrasts form
    # the primary family; baseline comparisons and the readout-convention check form a separate one.
    primary: Dict[str, Dict[str, Any]] = {}
    secondary: Dict[str, Dict[str, Any]] = {}
    p2, p3 = phases[1], phases[2]

    def _s4_pair(fam: Dict[str, Dict[str, Any]], key: str, a: str, b: str, phase: str) -> None:
        va = np.asarray(model_res[a]["phases"][phase]["per_stream_late_twist_legal_mass"], dtype=np.float64)
        vb = np.asarray(model_res[b]["phases"][phase]["per_stream_late_twist_legal_mass"], dtype=np.float64)
        fam[key] = paired_sign_flip_pvalue(va - vb, max_exact_n=12, seed=3400 + len(primary) + len(secondary))

    full = "living_llg_dualband"
    for ph_tag, ph in (("p2", p2), ("p3", p3)):
        _s4_pair(primary, f"S4_{ph_tag}_llg_vs_frozen", full, "living_llg_frozen_dK0", ph)
        _s4_pair(primary, f"S4_{ph_tag}_llg_vs_global_scalar_gate", full, "ablate_global_scalar_gate", ph)
        _s4_pair(primary, f"S4_{ph_tag}_llg_vs_high_floor_local", full, "ablate_high_floor_local", ph)
        _s4_pair(primary, f"S4_{ph_tag}_llg_vs_no_weak_link_abstention", full, "ablate_no_weak_link_abstention", ph)
        _s4_pair(secondary, f"S4_{ph_tag}_llg_vs_high_floor_rezeroed_gate", full, "ablate_high_floor_rezeroed_gate", ph)
        _s4_pair(secondary, f"S4_{ph_tag}_llg_vs_slow_static", full, "slow_dualband_ridge_static", ph)
        _s4_pair(secondary, f"S4_{ph_tag}_llg_vs_living_born_clr", full, "living_born_clr", ph)
        _s4_pair(secondary, f"S4_{ph_tag}_born64_llg_vs_frozen", "born64_plus_living_llg", "living_llg_frozen_dK0", ph)
    _s4_pair(primary, "S4_p3_llg_vs_blacklist", full, "permanent_blacklist_control", p3)

    return {
        "stream_config": {
            "n_independent_streams": int(n_streams),
            "n_phase1_standard": int(n_phase1),
            "n_phase2_lock_nw_border": int(n_phase2),
            "n_phase3_reopen_nw_lock_se_border": int(n_phase3),
            "stream_seed_base": int(stream_seed_base),
        },
        "models": model_res,
        "paired_tests": apply_holm_bonferroni(primary, alpha=0.05),
        "secondary_paired_tests": apply_holm_bonferroni(secondary, alpha=0.05),
        "min_attainable_p_holm": {
            "primary": float(len(primary)) / float(2**n_streams),
            "secondary": float(len(secondary)) / float(2**n_streams),
        },
        "notes": {
            "high_floor_local": (
                "Changes only site_k_floor (0.01 -> 0.25) with the readout zero fixed at 0.01, so a bond at "
                "the 0.25 floor still transmits. Read together with ablate_high_floor_rezeroed_gate, which "
                "moves the readout zero to 0.25 too: the low-floor advantage is conditional on that convention."
            ),
            "global_scalar_gate": (
                "A shared scalar multiplies all symbols equally and cancels on normalization, so this control "
                "tests site locality, not floor height."
            ),
        },
    }


# --------------------------------------------------------------------------- #
# Main Orchestrator
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class BenchmarkPreset02B:
    mode: str
    n_train: int
    n_val: int
    n_test: int
    s1_n_perm: int
    s3_cases_per_game: int
    s4_n_streams: int
    s4_p1: int
    s4_p2: int
    s4_p3: int
    s4_seed_base: int


PRESETS_02B: Dict[str, BenchmarkPreset02B] = {
    "smoke": BenchmarkPreset02B(
        mode="smoke",
        n_train=300,
        n_val=30,
        n_test=20,
        s1_n_perm=200,
        s3_cases_per_game=3,
        s4_n_streams=2,
        s4_p1=1,
        s4_p2=3,
        s4_p3=3,
        s4_seed_base=_S4_SMOKE_SEED_BASE,
    ),
    "confirmatory": BenchmarkPreset02B(
        mode="confirmatory",
        n_train=2000,
        n_val=150,
        n_test=80,
        s1_n_perm=1000,
        s3_cases_per_game=4,
        s4_n_streams=8,
        s4_p1=1,
        s4_p2=5,
        s4_p3=5,
        s4_seed_base=_S4_CONFIRMATORY_SEED_BASE,
    ),
}


def _rotary_parity_disclosure(
    test_games: Sequence[OthelloGame],
    llg: LivingLLGDualBandEngine,
    slow: SlowDualBandRidgeEngine,
    *,
    max_ply: int = 55,
) -> Dict[str, Any]:
    """Measure (never hardcode) what the omega = pi band encodes on the scored test plies."""
    llg_c, slow_c = llg.clone_fitted(), slow.clone_fitted()
    n_pass_games = 0
    strictly_alternating = True
    traces_identical = True
    for g in test_games:
        n = min(len(g.sym_moves), max_ply)
        n_pass_games += int(any(g.passed_before[:n]))
        strictly_alternating &= all(g.players[t] == (1 if t % 2 == 0 else -1) for t in range(n))
        llg_c.reset_game()
        slow_c.reset_game()
        for sym in g.sym_moves[:n]:
            llg_c.observe_move(int(sym))
            slow_c.observe_move(int(sym))
            traces_identical &= bool(
                np.array_equal(llg_c.q_slow, slow_c.q_slow) and np.array_equal(llg_c.p_phase, slow_c.p_phase)
            )
    return {
        "phase_omega": float(llg.cfg.phase_omega),
        "cos_phase_omega": float(math.cos(llg.cfg.phase_omega)),
        "encodes": "relative move parity (sign flip per ply since each symbol fired)",
        "n_test_games": int(len(test_games)),
        "max_scored_ply": int(max_ply),
        "n_test_games_with_pass_through_scored_plies": int(n_pass_games),
        "movers_strictly_alternate_on_scored_plies": bool(strictly_alternating),
        "static_dualband_comparator_receives_bit_identical_traces": bool(traces_identical),
        "interpretation": (
            "With no passes, relative move parity equals same-mover vs. other-mover for every past move. "
            "Engines receive no color, side or pass label, but lift from this band is parity information. "
            "living_llg_qslow_only vs. q_slow_ridge_only isolates living LLG lift without a parity band."
        ),
    }


def run_benchmark_02b(
    *,
    mode: str = "smoke",
    seed: int = 20261224,
) -> Dict[str, Any]:
    _require(mode in PRESETS_02B, f"Unknown mode: {mode}")
    preset = PRESETS_02B[mode]
    t_start = time.perf_counter()

    bundle_sha, file_shas = compute_pre_run_bundle_sha256()
    git_prov = get_git_provenance()

    ds: OthelloDataset = generate_othello_dataset(
        n_train=preset.n_train,
        n_val=preset.n_val,
        n_test=preset.n_test,
        seed=seed,
    )
    split_check = ds.verify_disjoint()
    train_sym = [g.sym_moves for g in ds.train_games]

    # Instantiate & fit all Suite 1-3 engines purely on anonymous train_sym
    born64 = BornQMPSHankelEngine(rank=64)
    born128 = BornQMPSHankelEngine(rank=128)
    bigram = PairwiseBigramPPMIEngine(rank=32)

    engines: Dict[str, OthelloEngine] = {
        "uniform": UniformOthelloEngine(),
        "pairwise_bigram": bigram,
        "born_qmps_r64": born64,
        "born_qmps_r128": born128,
        "q_slow_ridge_only": SlowDualBandRidgeEngine(name="q_slow_ridge_only", use_rotary_phase=False),
        "slow_dualband_ridge_only": SlowDualBandRidgeEngine(name="slow_dualband_ridge_only", use_rotary_phase=True),
        "living_llg_dualband": LivingLLGDualBandEngine(LivingLLGConfig(), name="living_llg_dualband"),
        "living_llg_frozen_dK0": LivingLLGDualBandEngine(LivingLLGConfig(frozen_dK0=True), name="living_llg_frozen_dK0"),
        "living_llg_shuffled_order": LivingLLGDualBandEngine(LivingLLGConfig(shuffled_order_fit=True), name="living_llg_shuffled_order"),
        "ablate_no_precession": LivingLLGDualBandEngine(LivingLLGConfig(use_precession=False), name="ablate_no_precession"),
        "ablate_no_refractory_band": LivingLLGDualBandEngine(LivingLLGConfig(use_refractory_band=False), name="ablate_no_refractory_band"),
        "living_llg_qslow_only": LivingLLGDualBandEngine(LivingLLGConfig(use_rotary_parity_band=False), name="living_llg_qslow_only"),
        "ablate_no_weak_link_abstention": LivingLLGDualBandEngine(LivingLLGConfig(use_weak_link_abstention=False), name="ablate_no_weak_link_abstention"),
        "ablate_no_cayley_transport": LivingLLGDualBandEngine(LivingLLGConfig(use_move_operator=False), name="ablate_no_cayley_transport"),
    }

    fit_times: Dict[str, float] = {}
    for name, eng in engines.items():
        t0 = time.perf_counter()
        eng.fit_transcripts(train_sym, vocab_size=NUM_PLAYABLE)
        fit_times[name] = float(time.perf_counter() - t0)

    # Candid seen-refractory wrappers & cleanly separated combined arm (share fitted static bases via clone)
    engines["born_qmps_r64_seen_refractory"] = SeenRefractoryWrapperEngine(
        born64.clone_static(new_name="born64_for_seen_ref"), name="born_qmps_r64_seen_refractory"
    )
    bigram_copy = PairwiseBigramPPMIEngine(rank=32)
    bigram_copy.fit_transcripts(train_sym, vocab_size=NUM_PLAYABLE)
    engines["pairwise_bigram_seen_refractory"] = SeenRefractoryWrapperEngine(
        bigram_copy, name="pairwise_bigram_seen_refractory"
    )
    llg_main = engines["living_llg_dualband"]
    _require(isinstance(llg_main, LivingLLGDualBandEngine), "living_llg_dualband type mismatch")
    # Site kinetics never enter the fit, so these two controls share the full engine's exact fitted operators
    engines["ablate_high_floor_local"] = llg_main.clone_fitted(
        replace(llg_main.cfg, site_k_floor=0.25), new_name="ablate_high_floor_local"
    )
    engines["ablate_global_scalar_gate"] = llg_main.clone_fitted(
        replace(llg_main.cfg, use_euler_local_floor=False), new_name="ablate_global_scalar_gate"
    )
    slow_main = engines["slow_dualband_ridge_only"]
    _require(isinstance(slow_main, SlowDualBandRidgeEngine), "slow_dualband_ridge_only type mismatch")
    parity_disclosure = _rotary_parity_disclosure(ds.test_games, llg_main, slow_main)
    engines["born64_plus_living_llg"] = BornPlusLivingLLGEngine(
        born64, llg_main, name="born64_plus_living_llg"
    )

    suite1 = run_suite1_02b(engines, train_sym, ds.cipher, n_perm=preset.s1_n_perm)
    suite2 = run_suite2_02b(engines, ds.test_games)
    suite3 = run_suite3_02b(
        engines, ds.val_games, ds.test_games, ds.cipher, cases_per_game=preset.s3_cases_per_game
    )

    all_seen_sq = {g.sq_moves for g in (*ds.train_games, *ds.val_games, *ds.test_games)}
    suite4 = run_suite4_02b(
        engines,
        ds.cipher,
        n_streams=preset.s4_n_streams,
        n_phase1=preset.s4_p1,
        n_phase2=preset.s4_p2,
        n_phase3=preset.s4_p3,
        stream_seed_base=preset.s4_seed_base,
        exclude_sq_moves=all_seen_sq,
    )

    elapsed = float(time.perf_counter() - t_start)

    # Structural & physical invariant gates (honestly verifying conservation laws + core outcomes)
    s1_m = suite1["models"]
    s2_m = suite2["models"]
    s2_t = suite2["paired_tests"]
    s3_cf = suite3["counterfactual_square_flip"]
    s3_t = suite3["counterfactual_holm_tests"]
    s4_m = suite4["models"]
    s4_t = suite4["paired_tests"]
    llg_diag = s2_m["living_llg_dualband"]["diagnostics"]
    frz_diag = s2_m["living_llg_frozen_dK0"]["diagnostics"]
    nwl_diag = s2_m["ablate_no_weak_link_abstention"]["diagnostics"]
    s2_site = suite2["site_kinetics_not_identifiable_without_feedback"]["max_abs_per_game_diff_vs_full"]

    def _telemetry(arm: str) -> List[Dict[str, Any]]:
        return s4_m[arm]["stream_euler_telemetry"]

    gates = {
        "disjoint_splits_zero_overlap": (
            split_check["train_val_overlap"] == 0
            and split_check["train_test_overlap"] == 0
            and split_check["val_test_overlap"] == 0
        ),
        "zero_negative_scores_all_llg_engines": all(
            s2_m[k]["raw_negative_score_count"] == 0
            for k in (
                "living_llg_dualband",
                "living_llg_qslow_only",
                "living_llg_frozen_dK0",
                "ablate_no_precession",
                "ablate_no_refractory_band",
                "ablate_high_floor_local",
                "ablate_global_scalar_gate",
                "ablate_no_weak_link_abstention",
                "ablate_no_cayley_transport",
                "born64_plus_living_llg",
            )
        ),
        "llg_exact_conservation_and_monotonic_ascent": (
            llg_diag["max_precess_delta_F"] <= 1e-12
            and llg_diag["min_align_delta_F"] >= -1e-12
            and llg_diag["min_bond_delta_F"] >= -1e-12
            and llg_diag["max_unit_norm_err"] <= 1e-12
            and llg_diag["total_dk12"] > 0.0
            and frz_diag["total_dk12"] == 0.0
            and llg_diag["n_weak_link_abstentions"] > 0
            and nwl_diag["n_weak_link_abstentions"] == 0
        ),
        "ablations_isolate_single_mechanisms": bool(
            all(v <= 1e-12 for v in s2_site.values())
            and all(
                s2_m[k]["diagnostics"]["n_weak_link_abstentions"] == llg_diag["n_weak_link_abstentions"]
                for k in _SITE_KINETICS_CONTROLS
            )
        ),
        "suite1_llg_recovers_2d_board_geometry": (
            s1_m["living_llg_dualband"]["adj8_auroc"] > 0.90
            and s1_m["living_llg_dualband"]["spearman_neg_dist_2d"] > 0.50
            and s1_m["living_llg_dualband"]["cv5_coord_r2"] > 0.60
            and s1_m["living_llg_dualband"].get("perm_p_adj8_auroc", 1.0) < 0.05
        ),
        "suite2_llg_beats_seen_refractory_and_q_slow_on_unseen": bool(
            s2_t["llg_vs_born64_seen_ref_unseen_lmass"]["holm_passed"]
            and s2_t["llg_vs_bigram_seen_ref_unseen_lmass"]["holm_passed"]
            and s2_t["llg_vs_q_slow_ridge_unseen_lmass"]["holm_passed"]
            and s2_t["llg_vs_shuffled_order_lmass"]["holm_passed"]
        ),
        "suite2_llg_beats_slow_dualband_ridge_on_unseen_lmass": bool(
            s2_t["llg_vs_slow_dualband_ridge_unseen_lmass"]["holm_passed"]
        ),
        "suite2_fast_only_beats_born64_on_unseen_lmass": bool(
            s2_t["fast_only_vs_born64_unseen_lmass"]["holm_passed"]
        ),
        "suite3_llg_counterfactual_zero_tv_and_holm_specific": bool(
            s3_cf["living_llg_dualband"]["zero_intervention_max_tv"] <= _ZERO_TV_TOL
            and s3_t["living_llg_dualband_vs_wrong_square"]["holm_passed"]
            and s3_t["living_llg_dualband_vs_random_dir"]["holm_passed"]
            and s3_t["CF_contrast_llg_vs_born64"]["holm_passed"]
            and s3_t["CF_contrast_llg_vs_slow_dualband"]["holm_passed"]
        ),
        "suite4_llg_beats_frozen_global_gate_high_floor_and_blacklist": bool(
            all(
                s4_t[f"S4_{ph}_llg_vs_{ctl}"]["holm_passed"]
                for ph in ("p2", "p3")
                for ctl in ("frozen", "global_scalar_gate", "high_floor_local")
            )
            and s4_t["S4_p3_llg_vs_blacklist"]["holm_passed"]
        ),
        "suite4_exact_nw_melt_nw_revival_se_melt_identity": bool(
            all(
                t["p2_nw_n_melted"] == 24
                and t["p2_n_false_melts_outside_nw"] == 0
                and t["p3_nw_n_true_revived"] == 24
                and t["p3_se_n_melted"] == 24
                and t["p3_n_false_melts_outside_se"] == 0
                and t["exact_melt_revive_identity"]
                for t in _telemetry("living_llg_dualband")
            )
            and all(
                t["p2_nw_n_melted"] == 0 and t["p3_nw_n_true_revived"] == 0
                for arm in ("living_llg_frozen_dK0", "ablate_global_scalar_gate")
                for t in _telemetry(arm)
            )
        ),
    }

    receipt: Dict[str, Any] = {
        "experiment": "ZN-OTHELLO-02B",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "mode": mode,
        "seed": int(seed),
        "cipher_seed": int(ds.cipher.seed),
        "cipher_sha256": ds.cipher.digest(),
        "provenance": {
            **git_prov,
            "pre_run_bundle_sha256": bundle_sha,
            "file_sha256": file_shas,
        },
        "dataset": split_check,
        "rotary_parity_disclosure": parity_disclosure,
        "fit_times_sec": fit_times,
        "suite1_board_geometry": suite1,
        "suite2_depth_legality": suite2,
        "suite3_board_readout_and_counterfactual": suite3,
        "suite4_rule_shift_adaptation": suite4,
        "gates": gates,
        "all_core_gates_passed": bool(all(gates.values())),
        "elapsed_sec": elapsed,
    }
    verify_zero_path_leaks(receipt)
    return receipt


def _canonical_json_bytes(payload: Dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _strip_timings(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(payload)
    out["elapsed_sec"] = 0.0
    out["fit_times_sec"] = {k: 0.0 for k in payload.get("fit_times_sec", {})}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ZN-OTHELLO-02B Living LLG + Dual-Band + Euler Benchmark")
    parser.add_argument("--mode", choices=("smoke", "confirmatory"), default="smoke")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--deterministic-json", action="store_true", help="Zero wall-clock timing fields for -IB == -IBO parity")
    parser.add_argument("--require-clean-git", action="store_true", help="Fail closed if Git working tree is dirty")
    args = parser.parse_args(argv)

    if args.require_clean_git:
        gp = get_git_provenance()
        _require(not bool(gp["dirty"]), "Dirty Git working tree refused under --require-clean-git")

    receipt = run_benchmark_02b(mode=args.mode, seed=args.seed)
    if args.deterministic_json:
        receipt = _strip_timings(receipt)

    raw_bytes = _canonical_json_bytes(receipt)
    verify_zero_path_leaks(raw_bytes.decode("utf-8"))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        sidecar = args.output.with_suffix(args.output.suffix + ".sha256")
        sidecar.write_text(f"{sha}  {args.output.name}\n", encoding="utf-8")
        print(f"Wrote {args.output.name} (sha256={sha})")

    s1 = receipt["suite1_board_geometry"]["models"]
    s2 = receipt["suite2_depth_legality"]["models"]
    s3 = receipt["suite3_board_readout_and_counterfactual"]
    s4 = receipt["suite4_rule_shift_adaptation"]["models"]

    print(f"\n=== ZN-OTHELLO-02B ({args.mode}, seed={args.seed}, elapsed={receipt['elapsed_sec']:.1f}s) ===")
    print("Suite 1 — 2D Board Geometry (Zero Coordinates):")
    for m, r in s1.items():
        print(
            f"  {m:28s}: rho={r['spearman_neg_dist_2d']:+.3f}, adj8={r['adj8_auroc']:.3f}, "
            f"exact_col={r['exact_matched_dist_collinear_auroc']:.3f}, CV5_R2={r['cv5_coord_r2']:+.3f}"
        )

    print("Suite 2 — Depth Legality (ALL 1-55 | UNSEEN-ONLY | O/M/E top1):")
    for m, r in s2.items():
        ba = r["bins"]["all_1_55"]
        bo = r["bins"]["opening_1_12"]
        bm = r["bins"]["midgame_13_36"]
        be = r["bins"]["endgame_37_55"]
        print(
            f"  {m:30s}: ALL t1={ba['top1_legal']*100:5.1f}% lm={ba['legal_mass']*100:4.1f}% ppl={ba['perplexity']:5.2f} | "
            f"UN t1={ba['unseen_top1_legal']*100:5.1f}% lm={ba['unseen_legal_mass']*100:4.1f}% ppl={ba['unseen_perplexity']:5.2f} | "
            f"O:{bo['top1_legal']*100:4.1f}% M:{bm['top1_legal']*100:4.1f}% E:{be['top1_legal']*100:4.1f}%"
        )

    print("Suite 3 — Board Readout (all 1-55) & Zero-TV Counterfactual:")
    for m, bins in s3["linear_board_readout"].items():
        ba = bins["all_1_55"]
        print(
            f"  {m:28s}: 3cls={ba['playable60_3class_bal_acc']*100:5.1f}%, "
            f"occ={ba['playable60_occupied_vs_empty_bal_acc']*100:5.1f}%, "
            f"col@occ={ba['playable60_own_vs_opp_on_occupied_bal_acc']*100:5.1f}%, "
            f"ctr4={ba['center4_own_vs_opp_bal_acc']*100:5.1f}%"
        )
    for m, cf in s3["counterfactual_square_flip"].items():
        print(
            f"  CF {m:27s}: targ={cf['targeted_mean_cf_shift']:+.5f} vs wr={cf['wrong_square_mean_cf_shift']:+.5f} "
            f"(p={cf['vs_wrong_square']['p_raw']:.4f}) vs rnd={cf['random_dir_mean_cf_shift']:+.5f} "
            f"zTV={cf['zero_intervention_max_tv']:.1e}"
        )

    n_s4 = receipt["suite4_rule_shift_adaptation"]["stream_config"]["n_independent_streams"]
    print(f"Suite 4 — Unannounced Rule-Shift ({n_s4} Independent Streams: P2 lock_nw | P3 reopen_nw_lock_se):")
    print("  [per stream: P2 NW melted / P3 NW truly revived / P3 SE melted (+false melts P2/P3)]")
    for m, r in s4.items():
        p2 = r["phases"]["phase2_lock_nw_border"]
        p3 = r["phases"]["phase3_reopen_nw_lock_se_border"]
        ident = [
            f"{t['p2_nw_n_melted']}/{t['p3_nw_n_true_revived']}/{t['p3_se_n_melted']}"
            f"(+{t['p2_n_false_melts_outside_nw']}/{t['p3_n_false_melts_outside_se']})"
            for t in r["stream_euler_telemetry"]
            if t
        ]
        print(
            f"  {m:28s}: P2 late_lm={p2['late_half_twist_legal_mass']*100:4.1f}% viol={p2['late_half_twist_violation_mass']*100:4.1f}% | "
            f"P3 late_lm={p3['late_half_twist_legal_mass']*100:4.1f}% viol={p3['late_half_twist_violation_mass']*100:4.1f}% | {ident}"
        )

    for fam, label in (("paired_tests", "primary"), ("secondary_paired_tests", "secondary")):
        for k, t in receipt["suite4_rule_shift_adaptation"][fam].items():
            print(f"  {label:9s} {k:45s}: diff={t['mean_diff']:+.4f} p_raw={t['p_raw']:.4f} p_holm={t['p_holm']:.4f}")
    print("Suite 2 paired tests (unseen/overall, per-game):")
    for k, t in receipt["suite2_depth_legality"]["paired_tests"].items():
        print(f"  {k:50s}: diff={t['mean_diff']:+.4f} p_holm={t['p_holm']:.4f} pass={t['holm_passed']}")
    print("Gates:", json.dumps(receipt["gates"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
