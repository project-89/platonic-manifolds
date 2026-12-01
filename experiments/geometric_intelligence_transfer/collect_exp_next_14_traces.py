#!/usr/bin/env python3
"""
EXP-NEXT-14 Process 1: Strictly Fresh (seed=14000) 3-Domain Single-Draw Black-Box Trace Collector
=================================================================================================
STRICT OS PROCESS SEPARATION:
  - Runs MLX inference for Teacher A (`Qwen3-4B-4bit`, ONE deterministic `temp = 0.0` pass ONLY —
    ZERO extra `temp = 0.8` draws needed by EXP-NEXT-14's zero-extra-draw algebraic equivariance!),
    writes plain UTF-8 JSONL traces to disk BEFORE releasing model memory, logs token counts /
    truncation / final-line rates, hashes preregistration + collector + bench + platonic-manifolds
    HEAD/dirty state into `cache/exp_next_14_traces_manifest.json`, and exits completely.
  - Process 2 (`bench_exp_next_14_gauge_capital.py`) then runs pure float64 NumPy/SciPy Zero-NN
    analysis with zero MLX/PyTorch/Transformers imports.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
WAYFARING_ROOT = ROOT.parents[3]
PLATONIC_ROOT = ROOT.parents[4] / "coherence-lattice" / "platonic-manifolds"
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PREREG_MD = ROOT / "PREREGISTRATION_EXP_NEXT_14_EXEC.md"
BENCH_PY = ROOT / "bench_exp_next_14_gauge_capital.py"

QWEN4B_DIR = (
    Path.home()
    / ".cache/huggingface/hub/models--mlx-community--Qwen3-4B-4bit/snapshots/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25"
)

# Brand-new disjoint Domain 1 (S_3) names & objects for seed=14000 (100% disjoint from EXP-NEXT-13 seed=13000!)
D1_NAMES: Dict[str, List[str]] = {
    "train": ["Avery", "Blake", "Caleb", "Diana", "Ethan", "Fiona", "Gavin", "Hazel"],
    "val": ["Isaac", "Julia", "Kevin", "Layla", "Miles", "Nadia"],
    "test": ["Oscar", "Paula", "Quentin", "Riley", "Simon", "Vera"],
}
D1_OBJECTS: Dict[str, List[str]] = {
    "train": ["acorn", "brush", "chair", "diary", "eagle", "ferry", "guitar", "hammer"],
    "val": ["ivory", "jar", "kettle", "lemon", "mirror", "novel"],
    "test": ["ochre", "pearl", "quartz", "ribbon", "scroll", "ticket"],
}
_EXP13_D1_ALL_LOWER = {
    "alice", "bob", "carol", "david", "emma", "frank", "grace", "henry", "iris", "jack", "kate", "liam",
    "maya", "noah", "olive", "paul", "quinn", "rosa", "soren", "tessa", "uma", "victor", "wendy", "xander",
    "yara", "zane", "clara", "owen", "petra", "felix", "apple", "book", "coin", "drum", "flute", "globe",
    "harp", "jade", "key", "lamp", "map", "ring", "bell", "cup", "fan", "gem", "hat", "orb", "amber",
    "badge", "crown", "dagger", "easel", "flask", "goblet", "helmet", "ingot", "jewel", "locket", "medal",
}
assert not ({s.lower() for v in D1_NAMES.values() for s in v} & _EXP13_D1_ALL_LOWER)
assert not ({s.lower() for v in D1_OBJECTS.values() for s in v} & _EXP13_D1_ALL_LOWER)
D1_OPS = ["swap_01", "swap_12", "swap_02", "rotate_fwd"]
ALL_S3_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]

# Domain 2 (Aff(Z/31Z)) strictly disjoint start integers across train/val/test
D2_STARTS: Dict[str, List[int]] = {
    "train": [-10, -8, -6, -4, -2, 1, 3, 5, 7, 9],
    "val": [-9, -5, -1, 4, 8],
    "test": [-7, -3, 2, 6, 10],
}
D2_OPS = ["double", "negate", "add3", "sub1"]

# Domain 3 (Dihedral D_4) strictly disjoint starting orientations across train/val/test
D3_DIRS = ["North", "East", "South", "West"]
D3_SIDES = ["up", "down"]
ALL_D3_STATES = [(d, s) for d in D3_DIRS for s in D3_SIDES]
D3_STARTS: Dict[str, List[Tuple[str, str]]] = {
    "train": [("North", "down"), ("East", "up"), ("South", "down"), ("West", "up")],
    "val": [("North", "up"), ("South", "up")],
    "test": [("East", "down"), ("West", "down")],
}
D3_OPS = ["turn_cw", "turn_ccw", "flip_h", "flip_v"]
STEP_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*step\s*(\d+)\b", flags=re.IGNORECASE)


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


def ops_non_commuting_d1(ops: Sequence[str]) -> bool:
    cur = (0, 1, 2)
    for op in ops:
        cur = apply_d1_op(cur, op)
    for k in range(len(ops) - 1):
        sw = list(ops)
        sw[k], sw[k + 1] = sw[k + 1], sw[k]
        t = (0, 1, 2)
        for op in sw:
            t = apply_d1_op(t, op)
        if t != cur:
            return True
    return False


def ops_non_commuting_d2(v0: int, ops: Sequence[str]) -> bool:
    cur = v0
    for op in ops:
        cur = apply_d2_op(cur, op)
    for k in range(len(ops) - 1):
        sw = list(ops)
        sw[k], sw[k + 1] = sw[k + 1], sw[k]
        t = v0
        for op in sw:
            t = apply_d2_op(t, op)
        if t != cur:
            return True
    return False


def ops_non_commuting_d3(s0: Tuple[str, str], ops: Sequence[str]) -> bool:
    cur = s0
    for op in ops:
        cur = apply_d3_op(cur, op)
    for k in range(len(ops) - 1):
        sw = list(ops)
        sw[k], sw[k + 1] = sw[k + 1], sw[k]
        t = s0
        for op in sw:
            t = apply_d3_op(t, op)
        if t != cur:
            return True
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


def generate_benchmark_problems(seed: int = 14000) -> List[Dict[str, Any]]:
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
    d3_seq_pool = _partition_seqs(D3_OPS, lambda s: ops_non_commuting_d3(("North", "down"), s))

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
                cand = final_v + delta
                if -15 <= cand <= 15 and cand not in cands_v:
                    cands_v.append(cand)
            cands_v = cands_v[:6]
            rng.shuffle(cands_v)
            step_lines2, step_norms2 = [], []
            for k_i, op in enumerate(ops, start=1):
                phr = format_d2_instruction(op, split)
                step_lines2.append(f"Step {k_i}: {phr}.")
                step_norms2.append(phr)
            prompt = (
                "Compute the integer step by step. "
                "Output concise lines starting with 'Step 1:', 'Step 2:', ..., and end with 'Final:'.\n"
                f"Start with {v0}.\n"
                + "\n".join(step_lines2)
                + "\nAfter each step write the resulting integer (e.g., 'Step 1: 12'). End with 'Final: <integer>'."
            )
            problems.append({
                "problem_id": pid,
                "split": split,
                "fold_id": (d2_made % 20) if split == "test" else -1,
                "domain": "d2_affine_neg",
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

        # Domain 3: Non-Abelian Dihedral D_4 compass & mirror tracking
        d3_starts_pool, d3_seqs = D3_STARTS[split], d3_seq_pool[split]
        d3_made, scan3 = 0, 0
        while d3_made < n_each:
            ops = list(d3_seqs[scan3 % len(d3_seqs)])
            scan3 += 1
            s0 = d3_starts_pool[d3_made % len(d3_starts_pool)]
            if not ops_non_commuting_d3(s0, ops):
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
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    step_states: List[Optional[Any]] = [None] * L
    explicit_final_state: Optional[Any] = None
    has_final_line = False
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
            has_final_line = True
            st = _parse_ln(ln)
            if st is not None:
                explicit_final_state = st

    if step_states[-1] is None and explicit_final_state is not None:
        step_states[-1] = explicit_final_state
    parsed_final = explicit_final_state
    if parsed_final is None:
        for st in reversed(step_states):
            if st is not None:
                parsed_final = st
                break
    return {
        "parsed_steps": step_states,
        "parsed_final": parsed_final,
        "final_correct": bool(parsed_final == prob["gt_final"]),
        "n_steps_parsed": int(sum(x is not None for x in step_states)),
        "all_steps_parsed": bool(all(x is not None for x in step_states)),
        "has_final_line": bool(has_final_line),
    }


def collect_mlx_donor(
    donor_key: str,
    model_dir: Path,
    problems_sub: List[Dict[str, Any]],
    out_jsonl: Path,
    max_tokens: int = 140,
    batch_size: int = 16,
) -> Dict[str, Any]:
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    t0 = time.perf_counter()
    print(f"\n[Collector] Loading {donor_key} from {model_dir} (temp=0.0, max_tokens={max_tokens})...", flush=True)
    model, tokenizer = load(str(model_dir))
    sampler = make_sampler(temp=0.0)

    def _encode_prompt(p_text: str) -> List[int]:
        msgs = [{"role": "user", "content": p_text}]
        try:
            chat_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            chat_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(chat_str, add_special_tokens=False)

    prompt_ids = [_encode_prompt(p["prompt"]) for p in problems_sub]
    records: List[Dict[str, Any]] = []
    for start in range(0, len(problems_sub), batch_size):
        end = min(start + batch_size, len(problems_sub))
        resp = batch_generate(
            model,
            tokenizer,
            prompt_ids[start:end],
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        for prob, raw_txt in zip(problems_sub[start:end], resp.texts):
            gen_toks = len(tokenizer.encode(raw_txt, add_special_tokens=False))
            graded = parse_and_grade_trace(prob, raw_txt)
            records.append({
                "problem_id": prob["problem_id"],
                "split": prob["split"],
                "domain": prob["domain"],
                "donor": donor_key,
                "raw_text": raw_txt,
                "gen_tokens": int(gen_toks),
                "hit_max_tokens": bool(gen_toks >= max_tokens - 1),
                "has_final_line": graded["has_final_line"],
                "parsed_steps": graded["parsed_steps"],
                "parsed_final": graded["parsed_final"],
                "final_correct": graded["final_correct"],
                "n_steps_parsed": graded["n_steps_parsed"],
                "all_steps_parsed": graded["all_steps_parsed"],
            })
        if (start // batch_size) % 8 == 0 or end == len(problems_sub):
            print(f"  {donor_key}: {end}/{len(problems_sub)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Write JSONL strictly BEFORE releasing model memory (Opus P2 hardening!)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    del model, tokenizer
    mx.clear_cache()

    stats_by_split: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        sub = [r for r in records if r["split"] == sp]
        if not sub:
            continue
        d1 = [r for r in sub if r["domain"] == "d1_s3_swap"]
        d2 = [r for r in sub if r["domain"] == "d2_affine_neg"]
        d3 = [r for r in sub if r["domain"] == "d3_dihedral_d4"]
        stats_by_split[sp] = {
            "n": len(sub),
            "final_acc": float(np.mean([r["final_correct"] for r in sub])),
            "d1_final_acc": float(np.mean([r["final_correct"] for r in d1])) if d1 else 0.0,
            "d2_final_acc": float(np.mean([r["final_correct"] for r in d2])) if d2 else 0.0,
            "d3_final_acc": float(np.mean([r["final_correct"] for r in d3])) if d3 else 0.0,
            "step_parse_rate": float(np.mean([r["n_steps_parsed"] / max(len(r["parsed_steps"]), 1) for r in sub])),
            "all_steps_parsed_rate": float(np.mean([r["all_steps_parsed"] for r in sub])),
            "hit_max_tokens_rate": float(np.mean([r["hit_max_tokens"] for r in sub])),
            "has_final_line_rate": float(np.mean([r["has_final_line"] for r in sub])),
        }
    elapsed = time.perf_counter() - t0
    print(f"  [{donor_key} DONE in {elapsed:.1f}s] stats={json.dumps(stats_by_split)}", flush=True)
    return {
        "jsonl_path": out_jsonl.name,
        "sha256": sha256_file(out_jsonl),
        "elapsed_sec": elapsed,
        "stats_by_split": stats_by_split,
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"[EXP-NEXT-14 Collector] Starting (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)
    problems = generate_benchmark_problems(seed=14000)
    probs_path = CACHE_DIR / "exp_next_14_problems.json"
    probs_path.write_text(json.dumps(problems, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Generated {len(problems)} strictly disjoint seed=14000 3-domain problems -> {probs_path.name}", flush=True)

    q4_info = collect_mlx_donor(
        "qwen3_4b",
        QWEN4B_DIR,
        problems,
        CACHE_DIR / "exp_next_14_traces_qwen3_4b.jsonl",
        max_tokens=140,
        batch_size=16,
    )

    manifest = {
        "experiment_id": "EXP-NEXT-14",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": float(time.perf_counter() - t0),
        "provenance": {
            "preregistration_exec_sha256": sha256_file(PREREG_MD),
            "collector_script_sha256": sha256_file(Path(__file__)),
            "bench_script_sha256": sha256_file(BENCH_PY),
            "code_git_commit_wayfaring": git_rev_parse(WAYFARING_ROOT, "HEAD"),
            "code_git_commit_platonic_manifolds": git_rev_parse(PLATONIC_ROOT, "HEAD"),
            "platonic_manifolds_dirty": git_is_dirty(PLATONIC_ROOT),
            "problems_sha256": sha256_file(probs_path),
        },
        "n_problems": len(problems),
        "donors": {"qwen3_4b": q4_info},
    }
    man_path = CACHE_DIR / "exp_next_14_traces_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[EXP-NEXT-14 Collector] DONE in {time.perf_counter()-t0:.1f}s -> {man_path.name}", flush=True)


if __name__ == "__main__":
    main()
