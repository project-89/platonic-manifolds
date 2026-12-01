#!/usr/bin/env python3
"""
EXP-NEXT-12 Process 1: Deterministic Problem Generator & Black-Box Donor Trace Collector.
========================================================================================
STRICT PROCESS SEPARATION CONTRACT:
  This script ONLY generates the 600 strictly entity/template-disjoint symbolic problems
  and collects raw UTF-8 black-box text traces from local 4-bit MLX donors:
    1. Teacher A (Strong):       mlx-community/Qwen3-4B-4bit
    2. Teacher B (Weak, same):   mlx-community/Qwen3-0.6B-4bit
    3. Teacher C (Weak, cross):  mlx-community/Llama-3.2-1B-Instruct-4bit
    4. Corpus Null:              length-matched WikiText-103 prose snippets
  plus 2 extra temperature-sampled (temp=0.8) train-only runs on Teacher A to harvest
  organic verified-wrong near-miss failure traces for contrastive dark knowledge (H4).

  Outputs plain UTF-8 JSONL files + manifest SHA-256 and EXITS completely.
  NO student geometry, NO Zero-NN solvers, NO teacher weights/logits/hidden states are
  ever saved or passed to Process 2 (`bench_exp_next_12_trace_transfer.py`).
"""

from __future__ import annotations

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

# Block broken torchvision import inside transformers (MLX does not use torch/torchvision)
sys.modules["torchvision"] = None

import numpy as np
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
WAYFARING_ROOT = ROOT.parents[3]
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PREREG_MD = ROOT / "PREREGISTRATION_EXP_NEXT_12_EXEC.md"
WT103_TOK_PATH = ROOT.parents[1] / "coherence-lattice-compression" / "results" / "gate20a_v2_dryrun_svd" / "wikitext103_gpt2_tokens.pt"
GPT2_SNAP = Path.home() / ".cache" / "huggingface" / "hub" / "models--gpt2" / "snapshots" / "607a30d783dfa663caf39e06633721c8d4cfcd7e"

DONOR_SNAPSHOTS = {
    "qwen3_4b": Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-4B-4bit/snapshots/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
    "qwen3_06b": Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/73e3e38d981303bc594367cd910ea6eb48349da8",
    "llama32_1b": Path.home() / ".cache/huggingface/hub/models--mlx-community--Llama-3.2-1B-Instruct-4bit/snapshots/08231374eeacb049a0eade7922910865b8fce912",
}

# Strictly disjoint split vocabularies (asserted below!)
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

D1_OPS = ["swap_01", "swap_12", "swap_02", "rotate_fwd"]
D2_OPS = ["double", "negate", "add3", "sub1"]
ALL_S3_PERMS: List[Tuple[int, int, int]] = [
    (0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1),
]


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
        # Slot 0->1, 1->2, 2->0 (so Slot 0 receives old Slot 2, Slot 1 gets old 0, Slot 2 gets old 1)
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


def ops_non_commuting_d1(ops: Sequence[str]) -> bool:
    for i in range(len(ops) - 1):
        p0 = (0, 1, 2)
        if apply_d1_op(apply_d1_op(p0, ops[i]), ops[i + 1]) != apply_d1_op(apply_d1_op(p0, ops[i + 1]), ops[i]):
            return True
    return False


def ops_non_commuting_d2(v0: int, ops: Sequence[str]) -> bool:
    v = v0
    for i in range(len(ops) - 1):
        v_ab = apply_d2_op(apply_d2_op(v, ops[i]), ops[i + 1])
        v_ba = apply_d2_op(apply_d2_op(v, ops[i + 1]), ops[i])
        if v_ab != v_ba:
            return True
        v = apply_d2_op(v, ops[i])
    return False


def format_d1_instruction(op: str, names: Sequence[str], split: str) -> Tuple[str, str]:
    """Return (surface_text, role_normalized_text) with strictly disjoint test phrasing."""
    if split == "test":
        if op == "swap_01":
            return f"{names[0]} and {names[1]} exchange", "first second exchange"
        if op == "swap_12":
            return f"{names[1]} and {names[2]} exchange", "second third exchange"
        if op == "swap_02":
            return f"{names[0]} and {names[2]} exchange", "first third exchange"
        return f"shift forward loop ({names[0]} passes to {names[1]}, {names[1]} to {names[2]}, {names[2]} to {names[0]})", "shift forward loop"
    else:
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


def generate_benchmark_problems(seed: int = 12000) -> List[Dict[str, Any]]:
    # Assert strict lexical disjointness
    for d_map in (D1_NAMES, D1_OBJECTS, D2_STARTS):
        s_tr, s_va, s_te = set(d_map["train"]), set(d_map["val"]), set(d_map["test"])
        assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)

    rng = np.random.default_rng(seed)
    split_counts = [("train", 150), ("val", 50), ("test", 100)]

    # Pre-build strictly disjoint Domain 2 op sequences across splits!
    all_d2_op_seqs: List[Tuple[str, ...]] = []
    for L in (3, 4):
        for _ in range(5000):
            seq = tuple(D2_OPS[int(x)] for x in rng.integers(0, len(D2_OPS), size=L))
            if "negate" in seq and len(set(seq)) >= 2:
                all_d2_op_seqs.append(seq)
    uniq_d2_seqs = list(dict.fromkeys(all_d2_op_seqs))
    rng.shuffle(uniq_d2_seqs)
    # Partition unique op sequences across splits so ZERO op tuples overlap across train/val/test
    n_seq = len(uniq_d2_seqs)
    d2_seq_pool = {
        "train": uniq_d2_seqs[: int(0.55 * n_seq)],
        "val": uniq_d2_seqs[int(0.55 * n_seq) : int(0.75 * n_seq)],
        "test": uniq_d2_seqs[int(0.75 * n_seq) :],
    }
    assert not (set(d2_seq_pool["train"]) & set(d2_seq_pool["val"]))
    assert not (set(d2_seq_pool["train"]) & set(d2_seq_pool["test"]))
    assert not (set(d2_seq_pool["val"]) & set(d2_seq_pool["test"]))

    # Similarly partition Domain 1 op sequences across splits!
    all_d1_op_seqs: List[Tuple[str, ...]] = []
    for L in (3, 4):
        for _ in range(4000):
            seq = tuple(D1_OPS[int(x)] for x in rng.integers(0, len(D1_OPS), size=L))
            if ops_non_commuting_d1(seq):
                all_d1_op_seqs.append(seq)
    uniq_d1_seqs = list(dict.fromkeys(all_d1_op_seqs))
    rng.shuffle(uniq_d1_seqs)
    n1 = len(uniq_d1_seqs)
    d1_seq_pool = {
        "train": uniq_d1_seqs[: int(0.55 * n1)],
        "val": uniq_d1_seqs[int(0.55 * n1) : int(0.75 * n1)],
        "test": uniq_d1_seqs[int(0.75 * n1) :],
    }
    assert not (set(d1_seq_pool["train"]) & set(d1_seq_pool["val"]))
    assert not (set(d1_seq_pool["train"]) & set(d1_seq_pool["test"]))
    assert not (set(d1_seq_pool["val"]) & set(d1_seq_pool["test"]))

    problems: List[Dict[str, Any]] = []
    pid = 0
    for split, n_each in split_counts:
        # Domain 1 problems
        names_pool = D1_NAMES[split]
        objs_pool = D1_OBJECTS[split]
        d1_seqs = d1_seq_pool[split]
        for idx_i in range(n_each):
            names = [names_pool[int(j)] for j in rng.choice(len(names_pool), size=3, replace=False)]
            objs = [objs_pool[int(j)] for j in rng.choice(len(objs_pool), size=3, replace=False)]
            ops = list(d1_seqs[idx_i % len(d1_seqs)])
            states = [(0, 1, 2)]
            cur = (0, 1, 2)
            for op in ops:
                cur = apply_d1_op(cur, op)
                states.append(cur)
            step_lines = []
            step_norm_texts = []
            for k_i, op in enumerate(ops, start=1):
                s_txt, n_txt = format_d1_instruction(op, names, split)
                step_lines.append(f"Step {k_i}: {s_txt}.")
                step_norm_texts.append(n_txt)
            prompt = (
                "Track who holds which item step by step. "
                "Output concise lines starting with 'Step 1:', 'Step 2:', ..., and end with 'Final:'.\n"
                f"Initially, {names[0]} holds {objs[0]}, {names[1]} holds {objs[1]}, and {names[2]} holds {objs[2]}.\n"
                + "\n".join(step_lines)
                + f"\nAfter each step write who holds each item (e.g., 'Step 1: {names[0]}=..., {names[1]}=..., {names[2]}=...'). "
                + f"End with 'Final: {names[0]}=..., {names[1]}=..., {names[2]}=...'."
            )
            problems.append({
                "problem_id": pid,
                "split": split,
                "fold_id": (idx_i % 20) if split == "test" else -1,
                "domain": "d1_s3_swap",
                "names": names,
                "objects": objs,
                "ops": ops,
                "step_norm_texts": step_norm_texts,
                "gt_states": [list(s) for s in states],
                "gt_final": list(states[-1]),
                "candidates": [list(p) for p in ALL_S3_PERMS],
                "gt_cand_idx": ALL_S3_PERMS.index(states[-1]),
                "prompt": prompt,
            })
            pid += 1

        # Domain 2 problems
        starts_pool = D2_STARTS[split]
        d2_seqs = d2_seq_pool[split]
        d2_made = 0
        scan_ptr = 0
        while d2_made < n_each:
            ops = list(d2_seqs[scan_ptr % len(d2_seqs)])
            scan_ptr += 1
            v0 = int(starts_pool[int(rng.integers(0, len(starts_pool)))])
            states_v = [v0]
            ok = True
            cur_v = v0
            for op in ops:
                cur_v = apply_d2_op(cur_v, op)
                if cur_v < -15 or cur_v > 15:
                    ok = False
                    break
                states_v.append(cur_v)
            if not ok or not ops_non_commuting_d2(v0, ops):
                continue
            final_v = states_v[-1]
            # Build 6 distinct integer candidates in [-15, 15]: 1 true + 5 plausible near-misses!
            cands = [final_v]
            # Plausible near-miss 1: swap first non-commuting adjacent pair
            for k_i in range(len(ops) - 1):
                sw = list(ops)
                sw[k_i], sw[k_i + 1] = sw[k_i + 1], sw[k_i]
                tv = v0
                for op in sw:
                    tv = apply_d2_op(tv, op)
                if -15 <= tv <= 15 and tv not in cands:
                    cands.append(tv)
                    break
            # Plausible near-miss 2: skip negate (or skip last op)
            tv_no_neg = v0
            for op in ops:
                if op != "negate":
                    tv_no_neg = apply_d2_op(tv_no_neg, op)
            if -15 <= tv_no_neg <= 15 and tv_no_neg not in cands:
                cands.append(tv_no_neg)
            # Plausible near-miss 3: sign flip of final
            if -final_v not in cands and -15 <= -final_v <= 15:
                cands.append(-final_v)
            # Fill remaining up to 6 with nearby integers in [-15, 15]
            for delta in [1, -1, 2, -2, 3, -3, 4, -4, 5, -5]:
                if len(cands) >= 6:
                    break
                cand_d = final_v + delta
                if -15 <= cand_d <= 15 and cand_d not in cands:
                    cands.append(cand_d)
            cands = cands[:6]
            rng.shuffle(cands)
            gt_idx = cands.index(final_v)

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
                "candidates": cands,
                "gt_cand_idx": gt_idx,
                "prompt": prompt,
            })
            pid += 1
            d2_made += 1

    # Verify exact 20 disjoint test folds of 10 problems each (5 D1 + 5 D2)
    for f in range(20):
        f_probs = [p for p in problems if p["split"] == "test" and p["fold_id"] == f]
        assert len(f_probs) == 10
        assert sum(p["domain"] == "d1_s3_swap" for p in f_probs) == 5
        assert sum(p["domain"] == "d2_affine_neg" for p in f_probs) == 5
    return problems


STEP_LINE_RE = re.compile(r"^\s*(?:[-*•#]+\s*)?(?:\*\*)?\s*step\s*(\d+)\b", flags=re.IGNORECASE)


def parse_d1_state_from_line(line: str, names: Sequence[str], objs: Sequence[str]) -> Optional[List[int]]:
    """Extract emitted [obj_idx_for_name0, obj_idx_for_name1, obj_idx_for_name2] from a single line."""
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
    """Extract the resulting signed integer from a Step k / Final line."""
    clean = re.sub(r"[*`]+", "", line)
    clean = clean.replace("−", "-").replace("–", "-")
    clean = re.sub(r"^\s*(?:[-*•#]+\s*)?(?:step\s*\d+|final(?:\s*value)?)\s*[:\-]\s*", "", clean, flags=re.IGNORECASE)
    # Collapse unary space between minus sign and digits (e.g. "= - 6")
    clean = re.sub(r"(^|[=→>:(,\s])-\s+(\d+)", r"\1-\2", clean)
    # Find rightmost separator among '=', '→', '->' and take the first integer immediately after it
    best_pos = -1
    best_sep_len = 0
    for sep in ("=", "→", "->"):
        pos = clean.rfind(sep)
        if pos > best_pos:
            best_pos = pos
            best_sep_len = len(sep)
    if best_pos >= 0:
        rhs = clean[best_pos + best_sep_len :]
        nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", rhs)
        if nums:
            return int(nums[0])
    nums = re.findall(r"(?<![a-zA-Z0-9_])-?\d+", clean)
    if nums:
        return int(nums[-1])
    return None


def parse_and_grade_trace(prob: Dict[str, Any], raw_text: str) -> Dict[str, Any]:
    """Programmatically parse emitted step states & final answer from raw UTF-8 donor trace."""
    L = len(prob["ops"])
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    step_states: List[Optional[Any]] = [None] * L
    explicit_final_state: Optional[Any] = None
    final_state: Optional[Any] = None

    if prob["domain"] == "d1_s3_swap":
        names, objs = prob["names"], prob["objects"]
        for ln in lines:
            m_step = STEP_LINE_RE.match(ln)
            if m_step:
                k = int(m_step.group(1))
                st = parse_d1_state_from_line(ln, names, objs)
                if 1 <= k <= L and st is not None:
                    step_states[k - 1] = st
            elif re.search(r"\bfinal\b", ln, flags=re.IGNORECASE):
                st = parse_d1_state_from_line(ln, names, objs)
                if st is not None:
                    explicit_final_state = st
                    final_state = st
        # Backfill step_states[-1] ONLY from an explicit 'Final:' line (never from an earlier Step k < L!)
        if step_states[-1] is None and explicit_final_state is not None:
            step_states[-1] = explicit_final_state
        if final_state is None:
            # Reverse-scan fallback strictly for final-answer grading (does NOT fabricate step_states!)
            for ln in reversed(lines):
                st = parse_d1_state_from_line(ln, names, objs)
                if st is not None:
                    final_state = st
                    break
        final_correct = bool(final_state == prob["gt_final"])
        step_correct = [bool(step_states[k] == prob["gt_states"][k + 1]) for k in range(L)]
    else:
        for ln in lines:
            m_step = STEP_LINE_RE.match(ln)
            if m_step:
                k = int(m_step.group(1))
                iv = parse_d2_int_from_line(ln)
                if 1 <= k <= L and iv is not None and -15 <= iv <= 15:
                    step_states[k - 1] = iv
            elif re.search(r"\bfinal\b", ln, flags=re.IGNORECASE):
                iv = parse_d2_int_from_line(ln)
                if iv is not None:
                    explicit_final_state = iv
                    final_state = iv
        if step_states[-1] is None and explicit_final_state is not None and -15 <= explicit_final_state <= 15:
            step_states[-1] = explicit_final_state
        if final_state is None:
            for ln in reversed(lines):
                iv = parse_d2_int_from_line(ln)
                if iv is not None:
                    final_state = iv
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
            model,
            tok,
            prompts=batch_ids,
            max_tokens=max_tokens,
            sampler=sampler,
            verbose=False,
        )
        all_texts.extend(resp.texts)
        if (i0 // batch_size) % 8 == 0 or (i0 + batch_size) >= len(prompt_token_lists):
            print(f"  {donor_key}: {min(i0 + batch_size, len(problems))}/{len(problems)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del model, tok
    mx.clear_cache()

    stats_by_split: Dict[str, Dict[str, float]] = {}
    records: List[Dict[str, Any]] = []
    for p, txt in zip(problems, all_texts):
        gr = parse_and_grade_trace(p, txt)
        rec = {
            "problem_id": p["problem_id"],
            "split": p["split"],
            "fold_id": p["fold_id"],
            "domain": p["domain"],
            "donor": donor_key,
            "temp": float(temp),
            "raw_text": txt,
            **gr,
        }
        records.append(rec)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    for sp in ("train", "val", "test"):
        sub = [r for r in records if r["split"] == sp]
        if not sub:
            continue
        d1_sub = [r for r in sub if r["domain"] == "d1_s3_swap"]
        d2_sub = [r for r in sub if r["domain"] == "d2_affine_neg"]
        stats_by_split[sp] = {
            "n": len(sub),
            "final_acc": float(np.mean([r["final_correct"] for r in sub])),
            "d1_final_acc": float(np.mean([r["final_correct"] for r in d1_sub])) if d1_sub else 0.0,
            "d2_final_acc": float(np.mean([r["final_correct"] for r in d2_sub])) if d2_sub else 0.0,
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


def build_wikitext_corpus_null(
    problems: List[Dict[str, Any]],
    ref_jsonl: Path,
    out_jsonl: Path,
) -> Dict[str, Any]:
    """Create length-matched WikiText-103 prose null matching exact GPT-2 BPE token count of Teacher A."""
    import torch

    tok = AutoTokenizer.from_pretrained(str(GPT2_SNAP), local_files_only=True)
    bundle = torch.load(WT103_TOK_PATH, map_location="cpu", weights_only=False)
    tr_toks = bundle["train"].numpy().astype(np.int64)
    del bundle

    ref_recs = [json.loads(ln) for ln in ref_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cursor = 100_000
    records = []
    for p, rr in zip(problems, ref_recs):
        n_tok = max(24, len(tok.encode(rr["raw_text"], add_special_tokens=False)))
        seg = tr_toks[cursor : cursor + n_tok]
        cursor += n_tok + 17
        txt = tok.decode(seg.tolist())
        gr = parse_and_grade_trace(p, txt)
        records.append({
            "problem_id": p["problem_id"],
            "split": p["split"],
            "fold_id": p["fold_id"],
            "domain": p["domain"],
            "donor": "wikitext_null",
            "temp": 0.0,
            "raw_text": txt,
            **gr,
        })
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return {"jsonl_path": out_jsonl.name, "sha256": sha256_file(out_jsonl), "n_records": len(records)}


def main() -> None:
    t0 = time.perf_counter()
    print(f"[EXP-NEXT-12 Collector] Starting (UTC {datetime.now(timezone.utc).isoformat()})", flush=True)
    # Fail fast if any required local snapshot or corpus asset is missing
    assert PREREG_MD.exists(), f"Missing preregistration: {PREREG_MD}"
    assert WT103_TOK_PATH.exists(), f"Missing WikiText-103 tokens: {WT103_TOK_PATH}"
    assert GPT2_SNAP.exists(), f"Missing GPT-2 tokenizer snapshot: {GPT2_SNAP}"
    for dkey, dpath in DONOR_SNAPSHOTS.items():
        assert dpath.exists(), f"Missing donor snapshot {dkey}: {dpath}"
    problems = generate_benchmark_problems(seed=12000)
    probs_path = CACHE_DIR / "exp_next_12_problems.json"
    probs_path.write_text(json.dumps(problems, indent=2), encoding="utf-8")
    print(f"  Generated {len(problems)} strictly disjoint problems -> {probs_path}", flush=True)

    train_problems = [p for p in problems if p["split"] == "train"]
    donor_meta: Dict[str, Any] = {}
    for dkey in ["qwen3_4b", "qwen3_06b", "llama32_1b"]:
        out_p = CACHE_DIR / f"exp_next_12_traces_{dkey}.jsonl"
        donor_meta[dkey] = collect_donor_traces(
            dkey, DONOR_SNAPSHOTS[dkey], problems, out_p, temp=0.0, max_tokens=140, batch_size=16
        )

    # Collect 2 extra temperature-sampled (temp=0.8) train-only runs on Qwen3-4B for organic failure traces (H4)
    for si, sd in enumerate([12101, 12102], start=1):
        out_p = CACHE_DIR / f"exp_next_12_traces_qwen3_4b_train_s{si}.jsonl"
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

    # Length-matched WikiText-103 corpus null
    null_path = CACHE_DIR / "exp_next_12_traces_wikitext_null.jsonl"
    donor_meta["wikitext_null"] = build_wikitext_corpus_null(
        problems, CACHE_DIR / "exp_next_12_traces_qwen3_4b.jsonl", null_path
    )

    manifest = {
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
    man_path = CACHE_DIR / "exp_next_12_traces_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[EXP-NEXT-12 Collector] DONE in {time.perf_counter()-t0:.1f}s -> {man_path}", flush=True)


if __name__ == "__main__":
    main()
