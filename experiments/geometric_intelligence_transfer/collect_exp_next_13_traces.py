#!/usr/bin/env python3
"""
EXP-NEXT-13 Process 1: Fresh 3-Domain (S_3, Aff(Z/31Z), Dihedral D_4) Problem Generator
& Black-Box MLX Donor Trace Collector (`seed = 13000`).
========================================================================================
STRICT PROCESS SEPARATION CONTRACT:
  Generates 540 strictly entity/start/sequence/phrasing-disjoint 3-domain symbolic problems
  (270 train / 90 val / 180 test = 20 disjoint 9-problem folds of 3 D1 + 3 D2 + 3 D3)
  and collects raw UTF-8 text traces from local 4-bit MLX donors:
    1. Teacher A (Strong):     mlx-community/Qwen3-4B-4bit (temp=0.0 on all 540 + s1/s2 temp=0.8 on 270 train)
    2. Teacher B (Weak, same): mlx-community/Qwen3-0.6B-4bit (temp=0.0 on all 540)
  Outputs plain UTF-8 JSONL files + manifest SHA-256 and EXITS completely before Process 2 runs.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Block broken torchvision import inside transformers (MLX does not use torch/torchvision)
sys.modules["torchvision"] = None

import numpy as np
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parent
WAYFARING_ROOT = ROOT.parents[3]
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PREREG_MD = ROOT / "PREREGISTRATION_EXP_NEXT_13_EXEC.md"

DONOR_SNAPSHOTS = {
    "qwen3_4b": Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-4B-4bit/snapshots/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
    "qwen3_06b": Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/73e3e38d981303bc594367cd910ea6eb48349da8",
}

# Strictly disjoint split vocabularies (asserted programmatically!)
D1_NAMES = {
    "train": ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Iris", "Jack", "Kate", "Liam"],
    "val": ["Maya", "Noah", "Olive", "Paul", "Quinn", "Rosa"],
    "test": ["Soren", "Tessa", "Uma", "Victor", "Wendy", "Xander", "Yara", "Zane", "Clara", "Owen", "Petra", "Felix"],
}
D1_OBJECTS = {
    "train": ["apple", "book", "coin", "drum", "flute", "globe", "harp", "jade", "key", "lamp", "map", "ring"],
    "val": ["bell", "cup", "fan", "gem", "hat", "orb"],
    "test": ["amber", "badge", "crown", "dagger", "easel", "flask", "goblet", "helmet", "ingot", "jewel", "locket", "medal"],
}
D2_STARTS = {
    "train": [-5, -3, -2, 1, 2, 4, 5, 6],
    "val": [-4, 3],
    "test": [-6, -1, 7, 8],
}
D3_DIRS = ["North", "East", "South", "West"]
D3_SIDES = ["up", "down"]
ALL_D3_STATES: List[Tuple[str, str]] = [(d, s) for d in D3_DIRS for s in D3_SIDES]
D3_STARTS = {
    "train": [("North", "up"), ("East", "down"), ("South", "up"), ("West", "down")],
    "val": [("East", "up"), ("West", "up")],
    "test": [("North", "down"), ("South", "down")],
}

D1_OPS = ["swap_01", "swap_12", "swap_02", "rotate_fwd"]
D2_OPS = ["double", "negate", "add3", "sub1"]
D3_OPS = ["turn_cw", "turn_ccw", "flip_h", "flip_v"]
ALL_S3_PERMS: List[Tuple[int, int, int]] = [
    (0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1),
]
STEP_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*step\s*(\d+)\b", flags=re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo_dir: Path, ref: str = "HEAD") -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", ref], text=True).strip()


def apply_d1_op(perm: Tuple[int, int, int], op: str) -> Tuple[int, int, int]:
    a, b, c = perm
    if op == "swap_01":
        return (b, a, c)
    if op == "swap_12":
        return (a, c, b)
    if op == "swap_02":
        return (c, b, a)
    if op == "rotate_fwd":
        return (c, a, b)
    raise ValueError(op)


def apply_d2_op(val: int, op: str) -> int:
    if op == "double":
        return 2 * val
    if op == "negate":
        return -val
    if op == "add3":
        return val + 3
    if op == "sub1":
        return val - 1
    raise ValueError(op)


def apply_d3_op(state: Tuple[str, str], op: str) -> Tuple[str, str]:
    d, side = state
    di = D3_DIRS.index(d)
    other_side = "down" if side == "up" else "up"
    if op == "turn_cw":
        return (D3_DIRS[(di + 1) % 4], side)
    if op == "turn_ccw":
        return (D3_DIRS[(di - 1) % 4], side)
    if op == "flip_h":
        # Mirror horizontally across N-S line: East <-> West, N/S unchanged, side flips!
        mp = {"North": "North", "South": "South", "East": "West", "West": "East"}
        return (mp[d], other_side)
    if op == "flip_v":
        # Mirror vertically across E-W line: North <-> South, E/W unchanged, side flips!
        mp = {"North": "South", "South": "North", "East": "East", "West": "West"}
        return (mp[d], other_side)
    raise ValueError(op)


def ops_non_commuting_d1(ops: Sequence[str]) -> bool:
    for i in range(len(ops) - 1):
        p0 = (0, 1, 2)
        if apply_d1_op(apply_d1_op(p0, ops[i]), ops[i + 1]) != apply_d1_op(apply_d1_op(p0, ops[i + 1]), ops[i]):
            return True
    return False


def ops_non_commuting_d2(v0: int, ops: Sequence[str]) -> bool:
    v = v0
    for i in range(len(ops) - 1):
        if apply_d2_op(apply_d2_op(v, ops[i]), ops[i + 1]) != apply_d2_op(apply_d2_op(v, ops[i + 1]), ops[i]):
            return True
        v = apply_d2_op(v, ops[i])
    return False


def ops_non_commuting_d3(s0: Tuple[str, str], ops: Sequence[str]) -> bool:
    s = s0
    for i in range(len(ops) - 1):
        if apply_d3_op(apply_d3_op(s, ops[i]), ops[i + 1]) != apply_d3_op(apply_d3_op(s, ops[i + 1]), ops[i]):
            return True
        s = apply_d3_op(s, ops[i])
    return False


def format_d1_instruction(op: str, names: Sequence[str], split: str) -> Tuple[str, str]:
    if split == "test":
        if op == "swap_01":
            return f"{names[0]} and {names[1]} exchange", "first second exchange"
        if op == "swap_12":
            return f"{names[1]} and {names[2]} exchange", "second third exchange"
        if op == "swap_02":
            return f"{names[0]} and {names[2]} exchange", "first third exchange"
        return f"shift forward loop ({names[0]} passes to {names[1]}, {names[1]} to {names[2]}, {names[2]} to {names[0]})", "shift forward loop"
    if op == "swap_01":
        return f"{names[0]} and {names[1]} swap", "first second swap"
    if op == "swap_12":
        return f"{names[1]} and {names[2]} swap", "second third swap"
    if op == "swap_02":
        return f"{names[0]} and {names[2]} swap", "first third swap"
    return f"cycle rotate forward ({names[0]} passes to {names[1]}, {names[1]} to {names[2]}, {names[2]} to {names[0]})", "cycle rotate forward"


def format_d2_instruction(op: str, split: str) -> str:
    if split == "test":
        return {"double": "times 2", "negate": "flip its sign", "add3": "plus 3", "sub1": "minus 1"}[op]
    return {"double": "multiply by 2", "negate": "reverse the sign", "add3": "add 3", "sub1": "subtract 1"}[op]


def format_d3_instruction(op: str, split: str) -> Tuple[str, str]:
    if split == "test":
        surf = {
            "turn_cw": "rotate right quarter (90 degrees clockwise, side unchanged)",
            "turn_ccw": "rotate left quarter (90 degrees counterclockwise, side unchanged)",
            "flip_h": "mirror horizontal (swap East and West, North/South stay, flip side up/down)",
            "flip_v": "mirror vertical (swap North and South, East/West stay, flip side up/down)",
        }[op]
        norm = {"turn_cw": "rotate right quarter", "turn_ccw": "rotate left quarter", "flip_h": "mirror horizontal", "flip_v": "mirror vertical"}[op]
        return surf, norm
    surf = {
        "turn_cw": "turn right 90 (clockwise, side unchanged)",
        "turn_ccw": "turn left 90 (counterclockwise, side unchanged)",
        "flip_h": "flip horizontal (swap East and West, North/South stay, flip side up/down)",
        "flip_v": "flip vertical (swap North and South, East/West stay, flip side up/down)",
    }[op]
    norm = {"turn_cw": "turn right 90", "turn_ccw": "turn left 90", "flip_h": "flip horizontal", "flip_v": "flip vertical"}[op]
    return surf, norm


def generate_benchmark_problems(seed: int = 13000) -> List[Dict[str, Any]]:
    for d_map in (D1_NAMES, D1_OBJECTS, D2_STARTS, D3_STARTS):
        s_tr, s_va, s_te = set(d_map["train"]), set(d_map["val"]), set(d_map["test"])
        assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)

    rng = np.random.default_rng(seed)
    split_counts = [("train", 90), ("val", 30), ("test", 60)]

    def _partition_seqs(ops_list: Sequence[str], check_fn, n_draw: int = 5000) -> Dict[str, List[Tuple[str, ...]]]:
        raw: List[Tuple[str, ...]] = []
        for L in (3, 4):
            for _ in range(n_draw):
                seq = tuple(ops_list[int(x)] for x in rng.integers(0, len(ops_list), size=L))
                if check_fn(seq):
                    raw.append(seq)
        uniq = list(dict.fromkeys(raw))
        rng.shuffle(uniq)
        n = len(uniq)
        pools = {
            "train": uniq[: int(0.55 * n)],
            "val": uniq[int(0.55 * n) : int(0.75 * n)],
            "test": uniq[int(0.75 * n) :],
        }
        assert not (set(pools["train"]) & set(pools["val"]))
        assert not (set(pools["train"]) & set(pools["test"]))
        assert not (set(pools["val"]) & set(pools["test"]))
        return pools

    d1_seq_pool = _partition_seqs(D1_OPS, ops_non_commuting_d1)
    d2_seq_pool = _partition_seqs(D2_OPS, lambda s: "negate" in s and len(set(s)) >= 2)
    d3_seq_pool = _partition_seqs(D3_OPS, lambda s: ops_non_commuting_d3(("North", "up"), s))

    problems: List[Dict[str, Any]] = []
    pid = 0
    for split, n_each in split_counts:
        # Domain 1: S_3 swaps & cycle
        names_pool, objs_pool, d1_seqs = D1_NAMES[split], D1_OBJECTS[split], d1_seq_pool[split]
        for idx_i in range(n_each):
            names = [names_pool[int(j)] for j in rng.choice(len(names_pool), size=3, replace=False)]
            objs = [objs_pool[int(j)] for j in rng.choice(len(objs_pool), size=3, replace=False)]
            ops = list(d1_seqs[idx_i % len(d1_seqs)])
            states = [(0, 1, 2)]
            cur = (0, 1, 2)
            for op in ops:
                cur = apply_d1_op(cur, op)
                states.append(cur)
            step_lines, step_norms = [], []
            for k_i, op in enumerate(ops, start=1):
                s_txt, n_txt = format_d1_instruction(op, names, split)
                step_lines.append(f"Step {k_i}: {s_txt}.")
                step_norms.append(n_txt)
            prompt = (
                "Track who holds which item step by step. "
                "Output concise lines starting with 'Step 1:', 'Step 2:', ..., and end with 'Final:'.\n"
                f"Initially, {names[0]} holds {objs[0]}, {names[1]} holds {objs[1]}, and {names[2]} holds {objs[2]}.\n"
                + "\n".join(step_lines)
                + f"\nAfter each step write who holds each item (e.g., 'Step 1: {names[0]}=..., {names[1]}=..., {names[2]}=...'). "
                + f"End with 'Final: {names[0]}=..., {names[1]}=..., {names[2]}=...'."
            )
            cands = [list(p) for p in ALL_S3_PERMS]
            rng.shuffle(cands)
            gt_final = list(states[-1])
            problems.append({
                "problem_id": pid,
                "split": split,
                "fold_id": (idx_i % 20) if split == "test" else -1,
                "domain": "d1_s3_swap",
                "names": names,
                "objects": objs,
                "ops": ops,
                "step_norm_texts": step_norms,
                "gt_states": [list(s) for s in states],
                "gt_final": gt_final,
                "candidates": cands,
                "gt_cand_idx": cands.index(gt_final),
                "prompt": prompt,
            })
            pid += 1

        # Domain 2: Affine arithmetic & sign flip on [-15, 15]
        starts_pool, d2_seqs = D2_STARTS[split], d2_seq_pool[split]
        d2_made, scan_ptr = 0, 0
        while d2_made < n_each:
            ops = list(d2_seqs[scan_ptr % len(d2_seqs)])
            scan_ptr += 1
            v0 = int(starts_pool[int(rng.integers(0, len(starts_pool)))])
            states_v = [v0]
            ok, cur_v = True, v0
            for op in ops:
                cur_v = apply_d2_op(cur_v, op)
                if cur_v < -15 or cur_v > 15:
                    ok = False
                    break
                states_v.append(cur_v)
            if not ok or not ops_non_commuting_d2(v0, ops):
                continue
            final_v = states_v[-1]
            cands_v = [final_v]
            for k_i in range(len(ops) - 1):
                sw = list(ops)
                sw[k_i], sw[k_i + 1] = sw[k_i + 1], sw[k_i]
                tv = v0
                for op in sw:
                    tv = apply_d2_op(tv, op)
                if -15 <= tv <= 15 and tv not in cands_v:
                    cands_v.append(tv)
                    break
            tv_no_neg = v0
            for op in ops:
                if op != "negate":
                    tv_no_neg = apply_d2_op(tv_no_neg, op)
            if -15 <= tv_no_neg <= 15 and tv_no_neg not in cands_v:
                cands_v.append(tv_no_neg)
            if -final_v not in cands_v and -15 <= -final_v <= 15:
                cands_v.append(-final_v)
            for delta in [1, -1, 2, -2, 3, -3, 4, -4, 5, -5]:
                if len(cands_v) >= 6:
                    break
                cd = final_v + delta
                if -15 <= cd <= 15 and cd not in cands_v:
                    cands_v.append(cd)
            cands_v = cands_v[:6]
            rng.shuffle(cands_v)
            step_texts = [format_d2_instruction(op, split) for op in ops]
            step_lines = [f"Step {k_i}: {t}." for k_i, t in enumerate(step_texts, start=1)]
            prompt = (
                "Compute the value step by step. "
                "Output concise lines starting with 'Step 1:', 'Step 2:', ..., and end with 'Final:'.\n"
                f"Start with value = {v0}.\n"
                + "\n".join(step_lines)
                + "\nAfter each step write the resulting integer (e.g., 'Step 1: value = 8'). "
                + "End with 'Final: value = <integer>'."
            )
            problems.append({
                "problem_id": pid,
                "split": split,
                "fold_id": (d2_made % 20) if split == "test" else -1,
                "domain": "d2_affine_neg",
                "start_val": v0,
                "ops": ops,
                "step_norm_texts": step_texts,
                "gt_states": states_v,
                "gt_final": final_v,
                "candidates": cands_v,
                "gt_cand_idx": cands_v.index(final_v),
                "prompt": prompt,
            })
            pid += 1
            d2_made += 1

        # Domain 3: Non-Abelian Dihedral D_4 2D compass & mirror orientation
        d3_starts_pool, d3_seqs = D3_STARTS[split], d3_seq_pool[split]
        d3_made, scan3 = 0, 0
        while d3_made < n_each:
            ops = list(d3_seqs[scan3 % len(d3_seqs)])
            scan3 += 1
            s0 = d3_starts_pool[int(rng.integers(0, len(d3_starts_pool)))]
            if not ops_non_commuting_d3(s0, ops):
                continue
            states_d3 = [s0]
            cur_s = s0
            for op in ops:
                cur_s = apply_d3_op(cur_s, op)
                states_d3.append(cur_s)
            final_s = states_d3[-1]
            # Build 6 distinct candidates from ALL_D3_STATES: 1 true + 5 plausible near-misses!
            cands_d3: List[Tuple[str, str]] = [final_s]
            # Near-miss 1: swap first non-commuting adjacent pair
            for k_i in range(len(ops) - 1):
                sw = list(ops)
                sw[k_i], sw[k_i + 1] = sw[k_i + 1], sw[k_i]
                ts = s0
                for op in sw:
                    ts = apply_d3_op(ts, op)
                if ts not in cands_d3:
                    cands_d3.append(ts)
                    break
            # Near-miss 2: opposite side with same facing
            opp_side = (final_s[0], "down" if final_s[1] == "up" else "up")
            if opp_side not in cands_d3:
                cands_d3.append(opp_side)
            # Fill remaining up to 6 deterministically from shuffled ALL_D3_STATES
            rem = [st for st in ALL_D3_STATES if st not in cands_d3]
            rng.shuffle(rem)
            cands_d3.extend(rem[: max(0, 6 - len(cands_d3))])
            cands_d3 = cands_d3[:6]
            rng.shuffle(cands_d3)
            cands_d3_l = [list(x) for x in cands_d3]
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

    # Verify exact 20 disjoint test folds of 9 problems each (3 D1 + 3 D2 + 3 D3)
    for f in range(20):
        fp = [p for p in problems if p["split"] == "test" and p["fold_id"] == f]
        assert len(fp) == 9
        assert sum(p["domain"] == "d1_s3_swap" for p in fp) == 3
        assert sum(p["domain"] == "d2_affine_neg" for p in fp) == 3
        assert sum(p["domain"] == "d3_dihedral_d4" for p in fp) == 3
    return problems


def parse_d1_state_from_line(line: str, names: Sequence[str], objs: Sequence[str]) -> Optional[List[int]]:
    low = re.sub(r"[*`]+", "", line).lower()
    obj_pat = "|".join(re.escape(ob.lower()) for ob in objs)
    obj_lut = {ob.lower(): oi for oi, ob in enumerate(objs)}
    assigned: List[Optional[int]] = [None, None, None]
    for ni, nm in enumerate(names):
        pat = (
            rf"\b{re.escape(nm.lower())}\b\s*"
            rf"(?:=|:|->|→|(?:now\s+)?(?:holds|has|gets|receives|keeps)|is\s+holding)?\s*"
            rf"(?:the\s+)?\b({obj_pat})\b"
        )
        matches = list(re.finditer(pat, low))
        if matches:
            assigned[ni] = obj_lut[matches[-1].group(1)]
    if all(x is not None for x in assigned) and len(set(assigned)) == 3:
        return [int(x) for x in assigned]  # type: ignore[arg-type]
    return None


def parse_d2_int_from_line(line: str) -> Optional[int]:
    clean = re.sub(r"[*`]+", "", line)
    clean = clean.replace("−", "-").replace("–", "-")
    clean = re.sub(r"^\s*(?:[-*•#]+\s*)?(?:step\s*\d+|final(?:\s*value)?)\s*[:\-]\s*", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"(^|[=→>:(,\s])-\s+(\d+)", r"\1-\2", clean)
    best_pos, best_sep_len = -1, 0
    for sep in ("=", "→", "->"):
        pos = clean.rfind(sep)
        if pos > best_pos:
            best_pos, best_sep_len = pos, len(sep)
    if best_pos >= 0:
        rhs = clean[best_pos + best_sep_len :]
        nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", rhs)
        if nums:
            return int(nums[0])
    nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", clean)
    if nums:
        return int(nums[-1])
    return None


D3_ECHO_PAREN_RE = re.compile(
    r"\([^)]*(?:up\s*/\s*down|down\s*/\s*up|north\s*/\s*south|east\s*/\s*west|"
    r"east\s+and\s+west|north\s+and\s+south|clockwise|counterclockwise)[^)]*\)",
    flags=re.IGNORECASE,
)
D3_SLASH_SIDE_RE = re.compile(r"\b(?:up|down)\s*/\s*(?:up|down)\b", flags=re.IGNORECASE)
D3_SLASH_DIR_RE = re.compile(r"\b(?:north|east|south|west)\s*/\s*(?:north|east|south|west)\b", flags=re.IGNORECASE)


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
    """Extract [North|East|South|West, up|down] from a Step k / Final line, immune to echoed rule parentheticals."""
    low = re.sub(r"[*`]+", "", line).lower()
    low = D3_ECHO_PAREN_RE.sub(" ", low)
    # Prefer substring after rightmost arrow ('->' or '→') when present, falling back to full cleaned line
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
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    step_states: List[Optional[Any]] = [None] * L
    explicit_final_state: Optional[Any] = None
    final_state: Optional[Any] = None
    dom = prob["domain"]

    def _parse_ln(ln: str) -> Optional[Any]:
        if dom == "d1_s3_swap":
            return parse_d1_state_from_line(ln, prob["names"], prob["objects"])
        if dom == "d2_affine_neg":
            iv = parse_d2_int_from_line(ln)
            return iv if (iv is not None and -15 <= iv <= 15) else None
        return parse_d3_state_from_line(ln)

    for ln in lines:
        m_step = STEP_LINE_RE.match(ln)
        if m_step:
            k = int(m_step.group(1))
            st = _parse_ln(ln)
            if 1 <= k <= L and st is not None:
                step_states[k - 1] = st
        elif re.search(r"\bfinal\b", ln, flags=re.IGNORECASE):
            st = _parse_ln(ln)
            if st is not None:
                explicit_final_state = st
                final_state = st

    if step_states[-1] is None and explicit_final_state is not None:
        step_states[-1] = explicit_final_state
    if final_state is None:
        for ln in reversed(lines):
            st = _parse_ln(ln)
            if st is not None:
                final_state = st
                break

    final_correct = bool(final_state == prob["gt_final"])
    step_correct = [bool(step_states[k] == prob["gt_states"][k + 1]) for k in range(L)]
    return {
        "parsed_step_states": step_states,
        "parsed_final": final_state,
        "final_correct": final_correct,
        "step_correct": step_correct,
        "n_steps_parsed": int(sum(x is not None for x in step_states)),
        "all_steps_parsed": bool(all(x is not None for x in step_states)),
    }


def collect_donor_traces(
    donor_key: str,
    model_path: Path,
    problems: List[Dict[str, Any]],
    out_jsonl: Path,
    temp: float = 0.0,
    max_tokens: int = 140,
    batch_size: int = 16,
    mlx_seed: Optional[int] = None,
) -> Dict[str, Any]:
    import mlx.core as mx

    if mlx_seed is not None:
        mx.random.seed(int(mlx_seed))
    t0 = time.perf_counter()
    print(f"\n[Collector] Loading {donor_key} from {model_path} (temp={temp}, max_tokens={max_tokens})...", flush=True)
    model, tok = load(str(model_path))
    sampler = make_sampler(temp=float(temp))

    prompt_token_lists: List[List[int]] = []
    for p in problems:
        msgs = [{"role": "user", "content": p["prompt"]}]
        try:
            ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_token_lists.append(tok.encode(ptxt, add_special_tokens=False))

    all_texts: List[str] = []
    for i0 in range(0, len(prompt_token_lists), batch_size):
        batch_ids = prompt_token_lists[i0 : i0 + batch_size]
        resp = batch_generate(
            model, tok, prompts=batch_ids, max_tokens=max_tokens, sampler=sampler, verbose=False
        )
        all_texts.extend(resp.texts)
        if (i0 // batch_size) % 8 == 0 or (i0 + batch_size) >= len(prompt_token_lists):
            print(f"  {donor_key}: {min(i0 + batch_size, len(problems))}/{len(problems)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model, tok
    mx.clear_cache()

    records: List[Dict[str, Any]] = []
    for p, txt in zip(problems, all_texts):
        gr = parse_and_grade_trace(p, txt)
        records.append({
            "problem_id": p["problem_id"],
            "split": p["split"],
            "fold_id": p["fold_id"],
            "domain": p["domain"],
            "donor": donor_key,
            "temp": float(temp),
            "raw_text": txt,
            **gr,
        })

    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    stats_by_split: Dict[str, Dict[str, float]] = {}
    for sp in ("train", "val", "test"):
        sub = [r for r in records if r["split"] == sp]
        if not sub:
            continue
        d1_sub = [r for r in sub if r["domain"] == "d1_s3_swap"]
        d2_sub = [r for r in sub if r["domain"] == "d2_affine_neg"]
        d3_sub = [r for r in sub if r["domain"] == "d3_dihedral_d4"]
        stats_by_split[sp] = {
            "n": len(sub),
            "final_acc": float(np.mean([r["final_correct"] for r in sub])),
            "d1_final_acc": float(np.mean([r["final_correct"] for r in d1_sub])) if d1_sub else 0.0,
            "d2_final_acc": float(np.mean([r["final_correct"] for r in d2_sub])) if d2_sub else 0.0,
            "d3_final_acc": float(np.mean([r["final_correct"] for r in d3_sub])) if d3_sub else 0.0,
            "step_parse_rate": float(np.mean([r["n_steps_parsed"] / len(r["step_correct"]) for r in sub])),
            "all_steps_parsed_rate": float(np.mean([r["all_steps_parsed"] for r in sub])),
        }
    elapsed = time.perf_counter() - t0
    print(f"  [{donor_key} DONE in {elapsed:.1f}s] stats={json.dumps(stats_by_split)}", flush=True)
    return {
        "jsonl_path": out_jsonl.name,
        "sha256": sha256_file(out_jsonl),
        "elapsed_sec": float(elapsed),
        "stats_by_split": stats_by_split,
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"[EXP-NEXT-13 Collector] Starting (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)
    assert PREREG_MD.exists(), f"Missing preregistration: {PREREG_MD}"
    for dkey, dpath in DONOR_SNAPSHOTS.items():
        assert dpath.exists(), f"Missing donor snapshot {dkey}: {dpath}"

    problems = generate_benchmark_problems(seed=13000)
    probs_path = CACHE_DIR / "exp_next_13_problems.json"
    probs_path.write_text(json.dumps(problems, indent=2), encoding="utf-8")
    print(f"  Generated {len(problems)} strictly disjoint 3-domain problems -> {probs_path}", flush=True)

    train_problems = [p for p in problems if p["split"] == "train"]
    donor_meta: Dict[str, Any] = {}
    for dkey in ("qwen3_4b", "qwen3_06b"):
        out_p = CACHE_DIR / f"exp_next_13_traces_{dkey}.jsonl"
        donor_meta[dkey] = collect_donor_traces(
            dkey, DONOR_SNAPSHOTS[dkey], problems, out_p, temp=0.0, max_tokens=140, batch_size=16
        )

    for si, sd in enumerate([13101, 13102], start=1):
        out_p = CACHE_DIR / f"exp_next_13_traces_qwen3_4b_train_s{si}.jsonl"
        donor_meta[f"qwen3_4b_train_s{si}"] = collect_donor_traces(
            f"qwen3_4b_train_s{si}",
            DONOR_SNAPSHOTS["qwen3_4b"],
            train_problems,
            out_p,
            temp=0.8,
            max_tokens=140,
            batch_size=16,
            mlx_seed=sd,
        )

    manifest = {
        "experiment_id": "EXP-NEXT-13",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": float(time.perf_counter() - t0),
        "provenance": {
            "preregistration_exec_sha256": sha256_file(PREREG_MD),
            "collector_script_sha256": sha256_file(Path(__file__)),
            "code_git_commit_wayfaring": git_rev_parse(WAYFARING_ROOT, "HEAD"),
            "problems_sha256": sha256_file(probs_path),
        },
        "n_problems": len(problems),
        "donors": donor_meta,
    }
    man_path = CACHE_DIR / "exp_next_13_traces_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[EXP-NEXT-13 Collector] DONE in {time.perf_counter()-t0:.1f}s -> {man_path}", flush=True)


if __name__ == "__main__":
    main()
