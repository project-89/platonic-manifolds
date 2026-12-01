#!/usr/bin/env python3
"""
EXP-NEXT-15 Process 1: Strictly Fresh (seed=15000) Cross-Company 3-Donor Single-Draw Trace Collector
====================================================================================================
STRICT OS PROCESS SEPARATION:
  - Runs MLX inference sequentially for three cross-company ~4B black-box models:
      1. `qwen3_4b`  (Alibaba `mlx-community/Qwen3-4B-4bit`, `enable_thinking=False`)
      2. `phi4_mini` (Microsoft `mlx-community/Phi-4-mini-instruct-4bit`)
      3. `gemma3_4b` (Google `mlx-community/gemma-3-4b-it-4bit`)
    using EXACTLY ONE deterministic `temp = 0.0` pass (`0` extra draws, `max_tokens = 384`),
    writes plain UTF-8 JSONL traces to gitignored `cache/exp_next_15_<donor>_traces.jsonl`
    strictly before releasing model memory, logs exact token counts / truncation / parse /
    final-line rates, and writes the cryptographic SHA-256 lock manifest
    `cache/exp_next_15_traces_manifest.json`.
  - Process 2 (`bench_exp_next_15_multimodel_harvesting.py`) then runs pure CPU float64
    NumPy/SciPy + `zero_nn v0.10.0` analysis with ZERO ML library imports.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
PLATONIC_ROOT = ROOT.parents[1]
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PREREG_MD = ROOT / "PREREGISTRATION_EXP_NEXT_15_EXEC.md"
BENCH_PY = ROOT / "bench_exp_next_15_multimodel_harvesting.py"
HARV_MODULE_PY = PLATONIC_ROOT / "zero_nn" / "multimodel_geometric_harvesting.py"

HUB_DIR = Path.home() / ".cache" / "huggingface" / "hub"
DONOR_SPECS: List[Dict[str, Any]] = [
    {
        "name": "qwen3_4b",
        "company": "Alibaba",
        "repo_id": "mlx-community/Qwen3-4B-4bit",
        "snapshot": "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
        "path": HUB_DIR / "models--mlx-community--Qwen3-4B-4bit" / "snapshots" / "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
        "disable_thinking": True,
    },
    {
        "name": "phi4_mini",
        "company": "Microsoft",
        "repo_id": "mlx-community/Phi-4-mini-instruct-4bit",
        "snapshot": "ac1c269cb4222a4e136a3d09edad301056c1f36a",
        "path": HUB_DIR / "models--mlx-community--Phi-4-mini-instruct-4bit" / "snapshots" / "ac1c269cb4222a4e136a3d09edad301056c1f36a",
        "disable_thinking": False,
    },
    {
        "name": "gemma3_4b",
        "company": "Google",
        "repo_id": "mlx-community/gemma-3-4b-it-4bit",
        "snapshot": "93724907d4ed1745d2fe50baadf3b0b01a65abf2",
        "path": HUB_DIR / "models--mlx-community--gemma-3-4b-it-4bit" / "snapshots" / "93724907d4ed1745d2fe50baadf3b0b01a65abf2",
        "disable_thinking": False,
    },
]

# ---------------------------------------------------------------------------
# Brand-New seed=15000 Closed Finite Non-Abelian 3-Group Benchmark
# ---------------------------------------------------------------------------
# Domain 1: Non-Abelian S_3 (order 6) on Left/Middle/Right slots with strictly disjoint train/test cards
D1_CARD_TRIPLES: Dict[str, List[List[str]]] = {
    "train": [["A", "B", "C"], ["D", "E", "F"], ["G", "H", "J"]],
    "test": [["P", "Q", "R"], ["X", "Y", "Z"]],
}
D1_OPS = ["swap_LM", "swap_MR", "swap_LR", "shift_R"]
ALL_S3_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]

# Domain 2: Exact Closed Finite Non-Abelian Aff(Z/13Z) on {0..12} with strictly disjoint train/test starts
D2_STARTS: Dict[str, List[int]] = {
    "train": [1, 2, 4, 5, 7, 8, 10, 11],
    "test": [0, 3, 6, 9, 12],
}
D2_OPS = ["double", "negate", "add3", "sub1"]

# Domain 3: Exact Closed Finite Non-Abelian Dihedral D_4 (order 8) with strictly disjoint train/test starts
D3_DIRS = ["North", "East", "South", "West"]
D3_SIDES = ["up", "down"]
ALL_D3_STATES = [(d, s) for d in D3_DIRS for s in D3_SIDES]
D3_STARTS: Dict[str, List[Tuple[str, str]]] = {
    "train": [("North", "down"), ("East", "up"), ("South", "down"), ("West", "up")],
    "test": [("North", "up"), ("East", "down"), ("South", "up"), ("West", "down")],
}
D3_OPS = ["turn_cw", "turn_ccw", "flip_h", "flip_v"]

STEP_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*step\s*(\d+)\b", flags=re.IGNORECASE)
FINAL_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*final\b", flags=re.IGNORECASE)
D2_MOD13_RE = re.compile(r"\(?\s*(?:mod(?:ulo)?|%)\s*13\s*\)?", flags=re.IGNORECASE)
D2_INSTR_ECHO_RE = re.compile(
    r"\b(?:multiply\s+by|times\s+\d|add\s+\d|plus\s+\d|subtract\s+\d|minus\s+\d|"
    r"take\s+remainder|flip\s+sign|negate\s+then|so\s+-x)\b",
    flags=re.IGNORECASE,
)
D3_ECHO_PAREN_RE = re.compile(
    r"\([^)]*(?:up\s*/\s*down|down\s*/\s*up|north\s*/\s*south|east\s*/\s*west|"
    r"east\s+and\s+west|north\s+and\s+south|clockwise|counterclockwise)[^)]*\)",
    flags=re.IGNORECASE,
)
D3_SLASH_SIDE_RE = re.compile(r"\b(?:up|down)\s*/\s*(?:up|down)\b", flags=re.IGNORECASE)
D3_SLASH_DIR_RE = re.compile(r"\b(?:north|east|south|west)\s*/\s*(?:north|east|south|west)\b", flags=re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo_dir: Path, ref: str = "HEAD") -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", ref], text=True).strip()


def git_is_dirty(repo_dir: Path) -> bool:
    out = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True)
    return bool(out.strip())


# ---------------------------------------------------------------------------
# Exact Ground-Truth Group Actions (for problem generation & grading ONLY)
# ---------------------------------------------------------------------------
def apply_d1_op(perm: Tuple[int, int, int], op: str) -> Tuple[int, int, int]:
    a, b, c = perm
    if op == "swap_LM":
        return (b, a, c)
    if op == "swap_MR":
        return (a, c, b)
    if op == "swap_LR":
        return (c, b, a)
    if op == "shift_R":
        return (c, a, b)
    raise ValueError(op)


def apply_d2_op(val: int, op: str) -> int:
    if op == "double":
        return (2 * val) % 13
    if op == "negate":
        return (-val) % 13
    if op == "add3":
        return (val + 3) % 13
    if op == "sub1":
        return (val - 1) % 13
    raise ValueError(op)


def apply_d3_op(state: Tuple[str, str], op: str) -> Tuple[str, str]:
    d, side = state
    idx = D3_DIRS.index(d)
    other_side = "down" if side == "up" else "up"
    if op == "turn_cw":
        return (D3_DIRS[(idx + 1) % 4], side)
    if op == "turn_ccw":
        return (D3_DIRS[(idx - 1) % 4], side)
    if op == "flip_h":
        d_new = {"North": "North", "South": "South", "East": "West", "West": "East"}[d]
        return (d_new, other_side)
    if op == "flip_v":
        d_new = {"North": "South", "South": "North", "East": "East", "West": "West"}[d]
        return (d_new, other_side)
    raise ValueError(op)


def ops_non_commuting(init_st: Any, ops: Sequence[str], apply_fn) -> bool:
    cur = init_st
    for op in ops:
        cur = apply_fn(cur, op)
    for k in range(len(ops) - 1):
        sw = list(ops)
        sw[k], sw[k + 1] = sw[k + 1], sw[k]
        t = init_st
        for op in sw:
            t = apply_fn(t, op)
        if t != cur:
            return True
    return False


def format_d1_instruction(op: str, split: str) -> Tuple[str, str]:
    if split == "test":
        surf = {
            "swap_LM": "exchange Left and Middle",
            "swap_MR": "exchange Middle and Right",
            "swap_LR": "exchange Left and Right",
            "shift_R": "cycle forward right (Right moves to Left, Left moves to Middle, Middle moves to Right)",
        }[op]
        norm = {
            "swap_LM": "exchange Left and Middle",
            "swap_MR": "exchange Middle and Right",
            "swap_LR": "exchange Left and Right",
            "shift_R": "cycle forward right",
        }[op]
        return surf, norm
    surf = {
        "swap_LM": "swap Left and Middle",
        "swap_MR": "swap Middle and Right",
        "swap_LR": "swap Left and Right",
        "shift_R": "shift right (Right moves to Left, Left moves to Middle, Middle moves to Right)",
    }[op]
    norm = {
        "swap_LM": "swap Left and Middle",
        "swap_MR": "swap Middle and Right",
        "swap_LR": "swap Left and Right",
        "shift_R": "shift right",
    }[op]
    return surf, norm


def format_d2_instruction(op: str, split: str) -> Tuple[str, str]:
    if split == "test":
        surf = {
            "double": "times 2 modulo 13",
            "negate": "flip sign modulo 13 (so -x mod 13 = (13 - x) mod 13)",
            "add3": "plus 3 modulo 13",
            "sub1": "minus 1 modulo 13",
        }[op]
        norm = {
            "double": "times 2",
            "negate": "flip its sign",
            "add3": "plus 3",
            "sub1": "minus 1",
        }[op]
        return surf, norm
    surf = {
        "double": "multiply by 2 then take remainder mod 13",
        "negate": "negate then take remainder mod 13 (so -x mod 13 = (13 - x) mod 13)",
        "add3": "add 3 then take remainder mod 13",
        "sub1": "subtract 1 then take remainder mod 13",
    }[op]
    norm = {
        "double": "multiply by 2",
        "negate": "reverse the sign",
        "add3": "add 3",
        "sub1": "subtract 1",
    }[op]
    return surf, norm


def format_d3_instruction(op: str, split: str) -> Tuple[str, str]:
    if split == "test":
        surf = {
            "turn_cw": "rotate right quarter (90 degrees clockwise, side unchanged)",
            "turn_ccw": "rotate left quarter (90 degrees counterclockwise, side unchanged)",
            "flip_h": "mirror horizontal (swap East and West, North/South stay, flip side up/down)",
            "flip_v": "mirror vertical (swap North and South, East/West stay, flip side up/down)",
        }[op]
        norm = {
            "turn_cw": "rotate right quarter",
            "turn_ccw": "rotate left quarter",
            "flip_h": "mirror horizontal",
            "flip_v": "mirror vertical",
        }[op]
        return surf, norm
    surf = {
        "turn_cw": "turn right 90 (clockwise, side unchanged)",
        "turn_ccw": "turn left 90 (counterclockwise, side unchanged)",
        "flip_h": "flip horizontal (swap East and West, North/South stay, flip side up/down)",
        "flip_v": "flip vertical (swap North and South, East/West stay, flip side up/down)",
    }[op]
    norm = {
        "turn_cw": "turn right 90",
        "turn_ccw": "turn left 90",
        "flip_h": "flip horizontal",
        "flip_v": "flip vertical",
    }[op]
    return surf, norm


def generate_benchmark_problems(seed: int = 15000) -> List[Dict[str, Any]]:
    # Assert strict train/test entity & start-state disjointness
    tr_cards = {c for trip in D1_CARD_TRIPLES["train"] for c in trip}
    te_cards = {c for trip in D1_CARD_TRIPLES["test"] for c in trip}
    assert not (tr_cards & te_cards), "D1 cards must be strictly disjoint across train/test"
    assert not (set(D2_STARTS["train"]) & set(D2_STARTS["test"])), "D2 starts must be strictly disjoint"
    assert not (set(D3_STARTS["train"]) & set(D3_STARTS["test"])), "D3 starts must be strictly disjoint"

    rng = np.random.default_rng(seed)
    split_counts = [("train", 90), ("test", 60)]

    def _partition_seqs(ops_list: Sequence[str], check_fn, n_draw: int = 6000) -> Dict[str, List[Tuple[str, ...]]]:
        raw: List[Tuple[str, ...]] = []
        for L in (3, 4):
            for _ in range(n_draw):
                seq = tuple(ops_list[int(x)] for x in rng.integers(0, len(ops_list), size=L))
                if check_fn(seq):
                    raw.append(seq)
        uniq = list(dict.fromkeys(raw))
        rng.shuffle(uniq)
        cut = int(0.60 * len(uniq))
        pools = {"train": uniq[:cut], "test": uniq[cut:]}
        assert not (set(pools["train"]) & set(pools["test"])), "Sequence pools must be strictly disjoint"
        assert len(pools["train"]) >= 90 and len(pools["test"]) >= 60
        return pools

    d1_seq_pool = _partition_seqs(D1_OPS, lambda s: ops_non_commuting((0, 1, 2), s, apply_d1_op))
    d2_seq_pool = _partition_seqs(D2_OPS, lambda s: ("negate" in s) and len(set(s)) >= 2)
    d3_seq_pool = _partition_seqs(D3_OPS, lambda s: ops_non_commuting(("North", "down"), s, apply_d3_op))

    problems: List[Dict[str, Any]] = []
    pid = 0
    for split, n_each in split_counts:
        # Domain 1: S_3 card slots
        triples_pool = D1_CARD_TRIPLES[split]
        d1_seqs = d1_seq_pool[split]
        for idx_i in range(n_each):
            cards = list(triples_pool[idx_i % len(triples_pool)])
            ops = list(d1_seqs[idx_i % len(d1_seqs)])
            states = [(0, 1, 2)]
            cur = (0, 1, 2)
            for op in ops:
                cur = apply_d1_op(cur, op)
                states.append(cur)
            step_lines, step_norms = [], []
            for k_i, op in enumerate(ops, start=1):
                s_txt, n_txt = format_d1_instruction(op, split)
                step_lines.append(f"Step {k_i}: {s_txt}.")
                step_norms.append(n_txt)
            prompt = (
                f"Track the 3-letter order (Left, Middle, Right) of cards {cards[0]}, {cards[1]}, {cards[2]} step by step. "
                "Output concise lines starting with 'Step 1:', 'Step 2:', ..., and end with 'Final:'.\n"
                f"Initially: Left={cards[0]}, Middle={cards[1]}, Right={cards[2]}.\n"
                + "\n".join(step_lines)
                + f"\nAfter each step write the full order (e.g., 'Step 1: Left={cards[1]}, Middle={cards[0]}, Right={cards[2]}'). "
                + "End with 'Final: Left=..., Middle=..., Right=...'."
            )
            cands = [list(p) for p in ALL_S3_PERMS]
            rng.shuffle(cands)
            gt_final = list(states[-1])
            problems.append({
                "problem_id": pid,
                "split": split,
                "fold_id": (idx_i % 20) if split == "test" else -1,
                "train_fold_id": (idx_i % 20) if split == "train" else -1,
                "domain": "d1_s3_slots",
                "cards": cards,
                "ops": ops,
                "step_norm_texts": step_norms,
                "gt_states": [list(s) for s in states],
                "gt_final": gt_final,
                "candidates": cands,
                "gt_cand_idx": cands.index(gt_final),
                "prompt": prompt,
            })
            pid += 1

        # Domain 2: Aff(Z/13Z) exact closed modular affine group on {0..12}
        starts_pool = D2_STARTS[split]
        d2_seqs = d2_seq_pool[split]
        d2_made, scan2 = 0, 0
        while d2_made < n_each:
            ops = list(d2_seqs[scan2 % len(d2_seqs)])
            scan2 += 1
            v0 = int(starts_pool[d2_made % len(starts_pool)])
            if not ops_non_commuting(v0, ops, apply_d2_op):
                continue
            states_v = [v0]
            cur_v = v0
            for op in ops:
                cur_v = apply_d2_op(cur_v, op)
                states_v.append(cur_v)
            final_v = states_v[-1]
            cands_v = [final_v]
            for k_i in range(len(ops) - 1):
                sw = list(ops)
                sw[k_i], sw[k_i + 1] = sw[k_i + 1], sw[k_i]
                tv = v0
                for op in sw:
                    tv = apply_d2_op(tv, op)
                if tv not in cands_v:
                    cands_v.append(tv)
                    break
            tv_no_neg = v0
            for op in ops:
                if op != "negate":
                    tv_no_neg = apply_d2_op(tv_no_neg, op)
            if tv_no_neg not in cands_v:
                cands_v.append(tv_no_neg)
            if ((-final_v) % 13) not in cands_v:
                cands_v.append((-final_v) % 13)
            for delta in [1, -1, 2, -2, 3, -3, 4, -4, 5, -5]:
                if len(cands_v) >= 6:
                    break
                cand = (final_v + delta) % 13
                if cand not in cands_v:
                    cands_v.append(cand)
            cands_v = cands_v[:6]
            rng.shuffle(cands_v)
            step_lines2, step_norms2 = [], []
            for k_i, op in enumerate(ops, start=1):
                s_txt, n_txt = format_d2_instruction(op, split)
                step_lines2.append(f"Step {k_i}: {s_txt}.")
                step_norms2.append(n_txt)
            prompt = (
                "Compute the integer modulo 13 (always in 0..12) step by step. "
                "Output concise lines starting with 'Step 1:', 'Step 2:', ..., and end with 'Final:'.\n"
                f"Start with {v0}.\n"
                + "\n".join(step_lines2)
                + "\nAfter each step write the resulting integer in 0..12 (e.g., 'Step 1: 7'). "
                + "End with 'Final: <integer>'."
            )
            problems.append({
                "problem_id": pid,
                "split": split,
                "fold_id": (d2_made % 20) if split == "test" else -1,
                "train_fold_id": (d2_made % 20) if split == "train" else -1,
                "domain": "d2_aff_mod13",
                "start_val": v0,
                "ops": ops,
                "step_norm_texts": step_norms2,
                "gt_states": states_v,
                "gt_final": final_v,
                "candidates": cands_v,
                "gt_cand_idx": cands_v.index(final_v),
                "prompt": prompt,
            })
            pid += 1
            d2_made += 1

        # Domain 3: Dihedral D_4 compass & mirror tracking
        d3_starts_pool = D3_STARTS[split]
        d3_seqs = d3_seq_pool[split]
        d3_made, scan3 = 0, 0
        while d3_made < n_each:
            ops = list(d3_seqs[scan3 % len(d3_seqs)])
            scan3 += 1
            s0 = d3_starts_pool[d3_made % len(d3_starts_pool)]
            if not ops_non_commuting(s0, ops, apply_d3_op):
                continue
            states_d3 = [s0]
            cur_s = s0
            for op in ops:
                cur_s = apply_d3_op(cur_s, op)
                states_d3.append(cur_s)
            final_s = states_d3[-1]
            cands_d3: List[Tuple[str, str]] = [final_s]
            for k_i in range(len(ops) - 1):
                sw = list(ops)
                sw[k_i], sw[k_i + 1] = sw[k_i + 1], sw[k_i]
                ts = s0
                for op in sw:
                    ts = apply_d3_op(ts, op)
                if ts not in cands_d3:
                    cands_d3.append(ts)
            opp_side = (final_s[0], "down" if final_s[1] == "up" else "up")
            if opp_side not in cands_d3:
                cands_d3.append(opp_side)
            rest = [st for st in ALL_D3_STATES if st not in cands_d3]
            rng.shuffle(rest)
            for st in rest:
                if len(cands_d3) >= 6:
                    break
                cands_d3.append(st)
            cands_d3_l = [list(x) for x in cands_d3[:6]]
            rng.shuffle(cands_d3_l)
            gt_final_d3 = list(final_s)
            step_lines3, step_norms3 = [], []
            for k_i, op in enumerate(ops, start=1):
                s_txt, n_txt = format_d3_instruction(op, split)
                step_lines3.append(f"Step {k_i}: {s_txt}.")
                step_norms3.append(n_txt)
            prompt = (
                "Track a compass card's facing direction (North, East, South, West) and face side (up or down) step by step. "
                "Output concise lines starting with 'Step 1:', 'Step 2:', ..., and end with 'Final:'.\n"
                f"Initially, facing={s0[0]}, side={s0[1]}.\n"
                + "\n".join(step_lines3)
                + "\nAfter each step write the state (e.g., 'Step 1: facing=East, side=up'). "
                + "End with 'Final: facing=<North|East|South|West>, side=<up|down>'."
            )
            problems.append({
                "problem_id": pid,
                "split": split,
                "fold_id": (d3_made % 20) if split == "test" else -1,
                "train_fold_id": (d3_made % 20) if split == "train" else -1,
                "domain": "d3_dihedral_d4",
                "start_state": list(s0),
                "ops": ops,
                "step_norm_texts": step_norms3,
                "gt_states": [list(s) for s in states_d3],
                "gt_final": gt_final_d3,
                "candidates": cands_d3_l,
                "gt_cand_idx": cands_d3_l.index(gt_final_d3),
                "prompt": prompt,
            })
            pid += 1
            d3_made += 1

    # Verify balanced 20 test folds and 20 train folds
    for f in range(20):
        fp = [p for p in problems if p["split"] == "test" and p["fold_id"] == f]
        assert len(fp) == 9
        assert sum(p["domain"] == "d1_s3_slots" for p in fp) == 3
        assert sum(p["domain"] == "d2_aff_mod13" for p in fp) == 3
        assert sum(p["domain"] == "d3_dihedral_d4" for p in fp) == 3
        tfp = [p for p in problems if p["split"] == "train" and p["train_fold_id"] == f]
        assert len(tfp) in (12, 15)
    return problems


# ---------------------------------------------------------------------------
# Neutral Identical Multi-Line Step Block Parser (byte-identical in Process 2)
# ---------------------------------------------------------------------------
def parse_d1_state_from_line(line: str, cards: Sequence[str]) -> Optional[List[int]]:
    low = re.sub(r"[*`]+", "", line).lower()
    card_pat = "|".join(re.escape(c.lower()) for c in cards)
    card_lut = {c.lower(): ci for ci, c in enumerate(cards)}
    mL = list(re.finditer(rf"\bleft\s*(?:=|:|is|->|→|-)?\s*\b({card_pat})\b", low))
    mM = list(re.finditer(rf"\bmiddle\s*(?:=|:|is|->|→|-)?\s*\b({card_pat})\b", low))
    mR = list(re.finditer(rf"\bright\s*(?:=|:|is|->|→|-)?\s*\b({card_pat})\b", low))
    if mL and mM and mR:
        vals = [card_lut[mL[-1].group(1)], card_lut[mM[-1].group(1)], card_lut[mR[-1].group(1)]]
        if len(set(vals)) == 3:
            return vals
    return None


def parse_d2_int_from_line(line: str) -> Optional[int]:
    clean = re.sub(r"[*`]+", "", line)
    clean = clean.replace("−", "-").replace("–", "-")
    clean = re.sub(r"^\s*(?:[-*•#]+\s*)?(?:step\s*\d+|final(?:\s*value)?)\s*[:\-]\s*", "", clean, flags=re.IGNORECASE)
    clean = D2_MOD13_RE.sub(" ", clean)
    clean = re.sub(r"(^|[=≡→>:(,\s])-\s+(\d+)", r"\1-\2", clean)
    best_pos, best_sep_len = -1, 0
    for sep in ("=", "≡", "→", "->"):
        pos = clean.rfind(sep)
        if pos > best_pos:
            best_pos, best_sep_len = pos, len(sep)
    if best_pos >= 0:
        rhs = clean[best_pos + best_sep_len :]
        nums = [int(x) for x in re.findall(r"(?<![a-zA-Z0-9_])-?\d+", rhs)]
        valid = [v for v in nums if 0 <= v <= 12]
        if valid:
            return valid[-1]
        return None
    # Guard pure instruction-echo lines with no result separator (e.g. "Step 1: multiply by 2 then take remainder.")
    if D2_INSTR_ECHO_RE.search(clean):
        return None
    nums = [int(x) for x in re.findall(r"(?<![a-zA-Z0-9_])-?\d+", clean)]
    if nums:
        v = nums[-1]
        return v if 0 <= v <= 12 else None
    return None


def _extract_d3_from_segment(seg: str) -> Optional[List[str]]:
    clean = D3_SLASH_SIDE_RE.sub(" ", D3_SLASH_DIR_RE.sub(" ", seg))
    m_dir = list(re.finditer(r"\b(?:facing|direction)\s*(?:=|:|is|->|→|-)?\s*(north|east|south|west)\b", clean))
    m_side = list(re.finditer(r"\b(?:side|face)\s*(?:=|:|is|->|→|-)?\s*(?:face[\-\s]*)?(up|down)\b", clean))
    d_val = m_dir[-1].group(1) if m_dir else None
    s_val = m_side[-1].group(1) if m_side else None
    if d_val is None:
        all_d = list(re.finditer(r"\b(north|east|south|west)\b", clean))
        if all_d:
            d_val = all_d[-1].group(1)
    if s_val is None:
        all_s = list(re.finditer(r"\b(?:face[\-\s]*)?(up|down)\b", clean))
        if all_s:
            s_val = all_s[-1].group(1)
    if d_val is not None and s_val is not None:
        return [d_val.capitalize(), s_val]
    return None


def parse_d3_state_from_line(line: str) -> Optional[List[str]]:
    low = re.sub(r"[*`]+", "", line).lower()
    low = D3_ECHO_PAREN_RE.sub(" ", low)
    best_pos, best_len = -1, 0
    for sep in ("->", "→"):
        pos = low.rfind(sep)
        if pos > best_pos:
            best_pos, best_len = pos, len(sep)
    if best_pos >= 0:
        rhs_res = _extract_d3_from_segment(low[best_pos + best_len :])
        if rhs_res is not None:
            return rhs_res
    return _extract_d3_from_segment(low)


def parse_and_grade_trace(prob: Dict[str, Any], raw_text: str) -> Dict[str, Any]:
    L = len(prob["ops"])
    dom = prob["domain"]

    def _parse_ln(ln: str) -> Optional[Any]:
        if dom == "d1_s3_slots":
            return parse_d1_state_from_line(ln, prob["cards"])
        if dom == "d2_aff_mod13":
            return parse_d2_int_from_line(ln)
        return parse_d3_state_from_line(ln)

    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    blocks: Dict[int, List[str]] = {k: [] for k in range(1, L + 1)}
    final_lines: List[str] = []
    cur_k: Optional[int] = None
    in_final = False
    has_final_line = False

    for ln in lines:
        m_step = STEP_LINE_RE.match(ln)
        if m_step:
            k = int(m_step.group(1))
            if 1 <= k <= L:
                cur_k = k
                in_final = False
                blocks[k].append(ln)
                continue
        if FINAL_LINE_RE.match(ln) or re.search(r"\bfinal\s*[:=\-]", ln, flags=re.IGNORECASE):
            cur_k = None
            in_final = True
            has_final_line = True
            final_lines.append(ln)
            continue
        if cur_k is not None:
            blocks[cur_k].append(ln)
        elif in_final:
            final_lines.append(ln)

    step_states: List[Optional[Any]] = [None] * L
    for k in range(1, L + 1):
        bl = blocks[k]
        if not bl:
            continue
        st = None
        for ln in reversed(bl):
            st = _parse_ln(ln)
            if st is not None:
                break
        if st is None and len(bl) > 1:
            st = _parse_ln(" ".join(bl))
        step_states[k - 1] = st

    explicit_final_state: Optional[Any] = None
    for ln in reversed(final_lines):
        st = _parse_ln(ln)
        if st is not None:
            explicit_final_state = st
            break
    if explicit_final_state is None and len(final_lines) > 1:
        explicit_final_state = _parse_ln(" ".join(final_lines))

    if step_states[-1] is None and explicit_final_state is not None:
        step_states[-1] = explicit_final_state
    parsed_final = explicit_final_state
    if parsed_final is None:
        for st in reversed(step_states):
            if st is not None:
                parsed_final = st
                break

    # Oracle step-transition & final-answer grading (stored for audit/evaluation ONLY, NEVER read by student!)
    seq_states = [prob["gt_states"][0]] + step_states
    step_correct: List[Optional[bool]] = []
    for k, op in enumerate(prob["ops"]):
        sp, sn = seq_states[k], seq_states[k + 1]
        if sp is None or sn is None:
            step_correct.append(None)
        else:
            if dom == "d1_s3_slots":
                exp_n: Any = list(apply_d1_op(tuple(sp), op))
            elif dom == "d2_aff_mod13":
                exp_n = apply_d2_op(int(sp), op)
            else:
                exp_n = list(apply_d3_op(tuple(sp), op))
            step_correct.append(bool(sn == exp_n))

    return {
        "parsed_step_states": step_states,
        "parsed_final_state": parsed_final,
        "has_final_line": bool(has_final_line),
        "step_parse_rate": float(sum(x is not None for x in step_states) / max(L, 1)),
        "step_transition_correct": step_correct,
        "final_correct": bool(parsed_final == prob["gt_final"]),
    }


def _synthesize_dry_run_trace(prob: Dict[str, Any], donor_name: str, rng: np.random.Generator) -> str:
    """Synthetic deterministic trace generator for `--dry-run` pipeline verification ONLY."""
    dom = prob["domain"]
    # Realistic cross-company accuracy profile: Qwen3 -> D1+D2, Gemma3 -> D3(+D2), Phi4 -> D2 only
    acc_map = {
        "qwen3_4b": {"d1_s3_slots": 0.78, "d2_aff_mod13": 0.99, "d3_dihedral_d4": 0.35},
        "phi4_mini": {"d1_s3_slots": 0.25, "d2_aff_mod13": 0.94, "d3_dihedral_d4": 0.28},
        "gemma3_4b": {"d1_s3_slots": 0.35, "d2_aff_mod13": 0.78, "d3_dihedral_d4": 0.80},
    }
    p_acc = acc_map[donor_name][dom]
    cur = prob["gt_states"][0]
    lines: List[str] = []
    for k, op in enumerate(prob["ops"], start=1):
        if dom == "d1_s3_slots":
            nxt = list(apply_d1_op(tuple(cur), op))
            if rng.random() > p_acc:
                # Coherent rival permutation (Wave 17-B Thm 4b2 realistic LLM misconception)
                nxt = list(apply_d1_op(tuple(cur), "swap_LR" if op != "swap_LR" else "swap_LM"))
            cards = prob["cards"]
            lines.append(f"Step {k}: Left={cards[nxt[0]]}, Middle={cards[nxt[1]]}, Right={cards[nxt[2]]}")
        elif dom == "d2_aff_mod13":
            nxt = apply_d2_op(int(cur), op)
            if rng.random() > p_acc:
                nxt = (nxt + 5) % 13
            lines.append(f"Step {k}: {nxt}")
        else:
            nxt = list(apply_d3_op(tuple(cur), op))
            if rng.random() > p_acc:
                nxt = list(apply_d3_op(tuple(cur), "turn_ccw" if op != "turn_ccw" else "flip_h"))
            lines.append(f"Step {k}: facing={nxt[0]}, side={nxt[1]}")
        cur = nxt
    if dom == "d1_s3_slots":
        cards = prob["cards"]
        lines.append(f"Final: Left={cards[cur[0]]}, Middle={cards[cur[1]]}, Right={cards[cur[2]]}")
    elif dom == "d2_aff_mod13":
        lines.append(f"Final: {cur}")
    else:
        lines.append(f"Final: facing={cur[0]}, side={cur[1]}")
    return "\n".join(lines)


def _summarize_donor_records(records: Sequence[Dict[str, Any]], problems_by_id: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for split in ("train", "test"):
        sub = [r for r in records if r["split"] == split]
        split_d: Dict[str, Any] = {
            "n": len(sub),
            "overall_final_acc": float(np.mean([r["final_correct"] for r in sub])) if sub else 0.0,
            "mean_step_parse_rate": float(np.mean([r["step_parse_rate"] for r in sub])) if sub else 0.0,
            "final_line_rate": float(np.mean([r["has_final_line"] for r in sub])) if sub else 0.0,
            "truncation_rate": float(np.mean([r["hit_max_tokens"] for r in sub])) if sub else 0.0,
            "mean_completion_tokens": float(np.mean([r["completion_tokens"] for r in sub])) if sub else 0.0,
        }
        for dom in ("d1_s3_slots", "d2_aff_mod13", "d3_dihedral_d4"):
            dsub = [r for r in sub if r["domain"] == dom]
            st_flags = [b for r in dsub for b in r["step_transition_correct"] if b is not None]
            split_d[f"{dom}_final_acc"] = float(np.mean([r["final_correct"] for r in dsub])) if dsub else 0.0
            split_d[f"{dom}_1step_acc"] = float(np.mean(st_flags)) if st_flags else 0.0
            split_d[f"{dom}_parse_rate"] = float(np.mean([r["step_parse_rate"] for r in dsub])) if dsub else 0.0
        out[split] = split_d
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-NEXT-15 Process 1 Cross-Company Single-Draw Trace Collector")
    ap.add_argument("--dry-run", action="store_true", help="Write synthetic dry-run traces to cache/dry_run/ (zero MLX)")
    ap.add_argument("--seed", type=int, default=15000)
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()

    out_dir = (CACHE_DIR / "dry_run") if args.dry_run else CACHE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = generate_benchmark_problems(seed=args.seed)
    probs_by_id = {p["problem_id"]: p for p in problems}
    probs_path = out_dir / "exp_next_15_problems.json"
    probs_path.write_text(json.dumps(problems, indent=2), encoding="utf-8")
    print(f"[Process 1] Wrote {len(problems)} fresh seed={args.seed} problems -> {probs_path.name}", flush=True)

    t_start = time.time()
    donor_manifest: Dict[str, Any] = {}
    donor_summaries: Dict[str, Any] = {}

    if args.dry_run:
        rng = np.random.default_rng(args.seed + 77)
        for spec in DONOR_SPECS:
            dname = spec["name"]
            t0 = time.time()
            recs: List[Dict[str, Any]] = []
            for p in problems:
                raw = _synthesize_dry_run_trace(p, dname, rng)
                gr = parse_and_grade_trace(p, raw)
                recs.append({
                    "donor": dname,
                    "problem_id": p["problem_id"],
                    "split": p["split"],
                    "domain": p["domain"],
                    "fold_id": p["fold_id"],
                    "train_fold_id": p["train_fold_id"],
                    "raw_response": raw,
                    "completion_tokens": len(raw.split()),
                    "hit_max_tokens": False,
                    "latency_s": 0.0,
                    **gr,
                })
            trace_path = out_dir / f"exp_next_15_{dname}_traces.jsonl"
            with trace_path.open("w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            donor_summaries[dname] = _summarize_donor_records(recs, probs_by_id)
            donor_manifest[dname] = {
                "company": spec["company"],
                "repo_id": spec["repo_id"],
                "snapshot": spec["snapshot"],
                "trace_file": trace_path.name,
                "trace_sha256": sha256_file(trace_path),
                "n_records": len(recs),
                "n_draws_per_prompt": 1,
                "temperature": 0.0,
                "max_tokens": int(args.max_tokens),
                "wall_s": round(time.time() - t0, 3),
            }
            print(f"  [dry-run {dname}] test_EM={donor_summaries[dname]['test']['overall_final_acc']:.3f}", flush=True)
    else:
        os.environ["USE_TORCH"] = "0"
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.modules["torchvision"] = None  # type: ignore[assignment]
        import mlx.core as mx  # noqa: E402
        import mlx_lm  # noqa: E402
        from mlx_lm.sample_utils import make_sampler  # noqa: E402

        sampler = make_sampler(temp=0.0)
        for spec in DONOR_SPECS:
            dname = spec["name"]
            snap_dir = spec["path"]
            assert snap_dir.exists(), f"Missing offline snapshot for {dname}: {snap_dir.name}"
            t0 = time.time()
            print(f"\n[Process 1] Loading {dname} ({spec['company']}, {spec['repo_id']}@{spec['snapshot'][:12]})...", flush=True)
            model, tok = mlx_lm.load(str(snap_dir))
            recs = []
            for idx_p, p in enumerate(problems):
                msgs = [{"role": "user", "content": p["prompt"]}]
                if spec["disable_thinking"]:
                    prompt_str = tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                else:
                    prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                tp0 = time.time()
                raw = mlx_lm.generate(
                    model, tok, prompt=prompt_str, max_tokens=args.max_tokens, sampler=sampler, verbose=False
                )
                dt = time.time() - tp0
                n_tok = len(tok.encode(raw))
                gr = parse_and_grade_trace(p, raw)
                recs.append({
                    "donor": dname,
                    "problem_id": p["problem_id"],
                    "split": p["split"],
                    "domain": p["domain"],
                    "fold_id": p["fold_id"],
                    "train_fold_id": p["train_fold_id"],
                    "raw_response": raw,
                    "completion_tokens": int(n_tok),
                    "hit_max_tokens": bool(n_tok >= args.max_tokens - 1),
                    "latency_s": round(dt, 4),
                    **gr,
                })
                if (idx_p + 1) % 90 == 0 or (idx_p + 1) == len(problems):
                    print(
                        f"  [{dname}] {idx_p + 1}/{len(problems)} ({time.time() - t0:.1f}s) | "
                        f"cum_parse={np.mean([r['step_parse_rate'] for r in recs]):.3f} | "
                        f"cum_EM={np.mean([r['final_correct'] for r in recs]):.3f}",
                        flush=True,
                    )
            trace_path = out_dir / f"exp_next_15_{dname}_traces.jsonl"
            with trace_path.open("w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            donor_summaries[dname] = _summarize_donor_records(recs, probs_by_id)
            donor_manifest[dname] = {
                "company": spec["company"],
                "repo_id": spec["repo_id"],
                "snapshot": spec["snapshot"],
                "trace_file": trace_path.name,
                "trace_sha256": sha256_file(trace_path),
                "n_records": len(recs),
                "n_draws_per_prompt": 1,
                "temperature": 0.0,
                "max_tokens": int(args.max_tokens),
                "wall_s": round(time.time() - t0, 2),
            }
            tr_s = donor_summaries[dname]["train"]
            te_s = donor_summaries[dname]["test"]
            print(
                f"  [DONE {dname}] train_1step=(D1={tr_s['d1_s3_slots_1step_acc']:.3f}, "
                f"D2={tr_s['d2_aff_mod13_1step_acc']:.3f}, D3={tr_s['d3_dihedral_d4_1step_acc']:.3f}) | "
                f"test_EM={te_s['overall_final_acc']:.3f} | trunc={te_s['truncation_rate']:.3f}",
                flush=True,
            )
            del model, tok
            gc.collect()
            mx.clear_cache()

    assert PREREG_MD.exists(), f"Missing preregistration: {PREREG_MD.name}"
    assert BENCH_PY.exists(), f"Missing benchmark script: {BENCH_PY.name}"
    assert HARV_MODULE_PY.exists(), f"Missing zero_nn module: {HARV_MODULE_PY.name}"

    manifest = {
        "experiment": "EXP-NEXT-15",
        "mode": "dry_run" if args.dry_run else "real_mlx_single_draw",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(args.seed),
        "max_tokens": int(args.max_tokens),
        "total_wall_s": round(time.time() - t_start, 2),
        "git_head_platonic_manifolds": git_rev_parse(PLATONIC_ROOT),
        "git_dirty_platonic_manifolds": git_is_dirty(PLATONIC_ROOT),
        "sha256_locks": {
            "preregistration_md": sha256_file(PREREG_MD),
            "collector_py": sha256_file(Path(__file__).resolve()),
            "bench_py": sha256_file(BENCH_PY),
            "multimodel_geometric_harvesting_py": sha256_file(HARV_MODULE_PY),
            "problems_json": sha256_file(probs_path),
        },
        "donors": donor_manifest,
        "donor_accuracy_summaries": donor_summaries,
    }
    man_path = out_dir / "exp_next_15_traces_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[Process 1] Locked manifest -> {man_path.name} (total {manifest['total_wall_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
