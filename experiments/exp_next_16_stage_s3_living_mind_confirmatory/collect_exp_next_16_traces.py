#!/usr/bin/env python3
"""
Process 1 Collector for `EXP-NEXT-16` (`CONV-022`): Fresh `seed = 16000` 4-Model Cross-Company
Single-Draw Trace Collection (Strictly Offline MLX).

Models (4 real pinned MLX snapshots, 1 deterministic `temp = 0.0` draw per prompt, `max_tokens = 384`):
  1. Alibaba `Qwen3-4B-4bit` (`4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25`)
  2. Microsoft `Phi-4-mini-instruct-4bit` (`ac1c269cb4222a4e136a3d09edad301056c1f36a`)
  3. Google `Gemma-3-4B-it-4bit` (`93724907d4ed1745d2fe50baadf3b0b01a65abf2`)
  4. Alibaba `Qwen3-0.6B-4bit` (`73e3e38d981303bc594367cd910ea6eb48349da8`) [real weak 4th donor]

Strict Disjointness (100% Enforced & Audited):
  - Generates `450` fresh `seed = 16000` problems (`270 train` + `180 test`, `20` disjoint folds).
  - Enforces `0` `(domain, start_state, ops)` overlap between `train` and `test` inside `seed = 16000`,
    AND `0` `(domain, start_state, ops)` overlap against ALL `450` frozen `EXP-NEXT-15` (`seed = 15000`)
    problems (train AND test!).
  - Supports `--dry-run` (synthetic traces in `cache/dry_run/`, zero MLX load) for fast pre-run audit.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PM_ROOT = SCRIPT_DIR.parents[1]
EXP15_DIR = PM_ROOT / "experiments" / "exp_next_15_multimodel_harvesting"
CACHE_DIR = SCRIPT_DIR / "cache"

for _p in (str(PM_ROOT), str(EXP15_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Reuse exact group operators, instruction paraphrases, and hardened parsers from EXP-NEXT-15
import collect_exp_next_15_traces as exp15_col  # noqa: E402

SEED_EXP16 = 16000

MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "qwen3_4b": {
        "company": "Alibaba",
        "repo_id": "mlx-community/Qwen3-4B-4bit",
        "snapshot": "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
    },
    "phi4_mini": {
        "company": "Microsoft",
        "repo_id": "mlx-community/Phi-4-mini-instruct-4bit",
        "snapshot": "ac1c269cb4222a4e136a3d09edad301056c1f36a",
    },
    "gemma3_4b": {
        "company": "Google",
        "repo_id": "mlx-community/gemma-3-4b-it-4bit",
        "snapshot": "93724907d4ed1745d2fe50baadf3b0b01a65abf2",
    },
    "qwen3_06b": {
        "company": "Alibaba",
        "repo_id": "mlx-community/Qwen3-0.6B-4bit",
        "snapshot": "73e3e38d981303bc594367cd910ea6eb48349da8",
    },
}

DONOR_ORDER = ["qwen3_4b", "phi4_mini", "gemma3_4b", "qwen3_06b"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev_parse(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()


def git_is_dirty(repo_dir: Path) -> bool:
    out = subprocess.check_output(["git", "-C", str(repo_dir), "status", "--porcelain"], text=True).strip()
    return len(out) > 0


def _seq_sig(p: Dict[str, Any]) -> Tuple[str, str, Tuple[str, ...]]:
    return (str(p["domain"]), json.dumps(p["gt_states"][0], sort_keys=True), tuple(str(o) for o in p["ops"]))


def load_exp15_reference() -> Tuple[set[Tuple[str, str, Tuple[str, ...]]], set[Tuple[str, ...]]]:
    p15 = EXP15_DIR / "cache" / "exp_next_15_problems.json"
    if not p15.exists():
        # Fallback: regenerate deterministically from EXP-NEXT-15's exact generator so disjointness
        # holds identically even on a fresh clone without EXP-NEXT-15 cache!
        probs15 = exp15_col.generate_benchmark_problems(seed=15000)
    else:
        probs15 = json.loads(p15.read_text(encoding="utf-8"))
    sigs15 = {_seq_sig(p) for p in probs15}
    d1_ops15 = {tuple(str(o) for o in p["ops"]) for p in probs15 if p["domain"] == "d1_s3_slots"}
    return sigs15, d1_ops15


def generate_fresh_exp16_problems(seed: int = SEED_EXP16) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Generate `450` fresh `seed = 16000` problems (`270 train` + `180 test`, `20` disjoint folds)
    strictly disjoint in `(domain, start_state, ops)` from BOTH `train` vs `test` AND ALL `450`
    `EXP-NEXT-15` (`seed = 15000`) problems!
    """
    rng = np.random.default_rng(int(seed))
    sigs15, d1_ops15 = load_exp15_reference()

    # Exact complete enumerations of non-commuting L=3,4 op sequences
    d1_all = [
        s for L in (3, 4) for s in itertools.product(exp15_col.D1_OPS, repeat=L)
        if exp15_col.ops_non_commuting((0, 1, 2), s, exp15_col.apply_d1_op) and s not in d1_ops15
    ]
    d2_all = [
        s for L in (3, 4) for s in itertools.product(exp15_col.D2_OPS, repeat=L)
        if ("negate" in s) and len(set(s)) >= 2
    ]
    d3_all = [
        s for L in (3, 4) for s in itertools.product(exp15_col.D3_OPS, repeat=L)
        if exp15_col.ops_non_commuting(("North", "down"), s, exp15_col.apply_d3_op)
    ]
    rng.shuffle(d1_all)
    rng.shuffle(d2_all)
    rng.shuffle(d3_all)

    # Disjoint train/test sequence pools inside seed=16000
    if len(d1_all) < 150:
        raise RuntimeError(f"Insufficient untouched D1 sequences: {len(d1_all)} < 150")
    d1_pool = {"train": d1_all[:90], "test": d1_all[90:150]}
    d2_cut = int(0.60 * len(d2_all))
    d2_pool = {"train": d2_all[:d2_cut], "test": d2_all[d2_cut:]}
    d3_cut = int(0.60 * len(d3_all))
    d3_pool = {"train": d3_all[:d3_cut], "test": d3_all[d3_cut:]}

    used_sigs: set[Tuple[str, str, Tuple[str, ...]]] = set(sigs15)
    problems: List[Dict[str, Any]] = []
    pid = 160000

    for split, n_each in (("train", 90), ("test", 60)):
        # --- Domain 1: S_3 card slots ---
        triples_pool = exp15_col.D1_CARD_TRIPLES[split]
        for idx_i in range(n_each):
            cards = list(triples_pool[idx_i % len(triples_pool)])
            ops = list(d1_pool[split][idx_i])
            sig = ("d1_s3_slots", json.dumps([0, 1, 2]), tuple(ops))
            if sig in used_sigs:
                raise RuntimeError(f"Unexpected D1 overlap: {sig}")
            used_sigs.add(sig)
            states = [(0, 1, 2)]
            cur = (0, 1, 2)
            for op in ops:
                cur = exp15_col.apply_d1_op(cur, op)
                states.append(cur)
            step_lines, step_norms = [], []
            for k_i, op in enumerate(ops, start=1):
                s_txt, n_txt = exp15_col.format_d1_instruction(op, split)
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
            cands = [list(p) for p in exp15_col.ALL_S3_PERMS]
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

        # --- Domain 2: Aff(Z/13Z) ---
        starts_pool = exp15_col.D2_STARTS[split]
        d2_pairs = [(int(v0), list(ops)) for ops in d2_pool[split] for v0 in starts_pool]
        rng.shuffle(d2_pairs)
        d2_made = 0
        for v0, ops in d2_pairs:
            if d2_made >= n_each:
                break
            if not exp15_col.ops_non_commuting(v0, ops, exp15_col.apply_d2_op):
                continue
            sig = ("d2_aff_mod13", json.dumps(v0), tuple(ops))
            if sig in used_sigs:
                continue
            used_sigs.add(sig)
            states_v = [v0]
            cur_v = v0
            for op in ops:
                cur_v = exp15_col.apply_d2_op(cur_v, op)
                states_v.append(cur_v)
            final_v = states_v[-1]
            cands_v = [final_v]
            for k_i in range(len(ops) - 1):
                sw = list(ops)
                sw[k_i], sw[k_i + 1] = sw[k_i + 1], sw[k_i]
                tv = v0
                for op in sw:
                    tv = exp15_col.apply_d2_op(tv, op)
                if tv not in cands_v:
                    cands_v.append(tv)
                    break
            tv_no_neg = v0
            for op in ops:
                if op != "negate":
                    tv_no_neg = exp15_col.apply_d2_op(tv_no_neg, op)
            if tv_no_neg not in cands_v:
                cands_v.append(tv_no_neg)
            if ((-final_v) % 13) not in cands_v:
                cands_v.append((-final_v) % 13)
            for delta in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
                if len(cands_v) >= 6:
                    break
                cand = (final_v + delta) % 13
                if cand not in cands_v:
                    cands_v.append(cand)
            cands_v = cands_v[:6]
            rng.shuffle(cands_v)
            step_lines2, step_norms2 = [], []
            for k_i, op in enumerate(ops, start=1):
                s_txt, n_txt = exp15_col.format_d2_instruction(op, split)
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
                "cards": None,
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
        if d2_made < n_each:
            raise RuntimeError(f"Insufficient disjoint D2 problems for {split}: {d2_made} < {n_each}")

        # --- Domain 3: Dihedral D_4 compass & mirror ---
        d3_starts = exp15_col.D3_STARTS[split]
        d3_pairs = [(st0, list(ops)) for ops in d3_pool[split] for st0 in d3_starts]
        rng.shuffle(d3_pairs)
        d3_made = 0
        for st0, ops in d3_pairs:
            if d3_made >= n_each:
                break
            if not exp15_col.ops_non_commuting(st0, ops, exp15_col.apply_d3_op):
                continue
            sig = ("d3_dihedral_d4", json.dumps(list(st0)), tuple(ops))
            if sig in used_sigs:
                continue
            used_sigs.add(sig)
            states_d3 = [st0]
            cur_d3 = st0
            for op in ops:
                cur_d3 = exp15_col.apply_d3_op(cur_d3, op)
                states_d3.append(cur_d3)
            final_d3 = list(states_d3[-1])
            all_d3 = [list(s) for s in exp15_col.ALL_D3_STATES]
            cands_d3 = [final_d3]
            for k_i in range(len(ops) - 1):
                sw = list(ops)
                sw[k_i], sw[k_i + 1] = sw[k_i + 1], sw[k_i]
                td = st0
                for op in sw:
                    td = exp15_col.apply_d3_op(td, op)
                if list(td) not in cands_d3:
                    cands_d3.append(list(td))
                    break
            other_d3 = [x for x in all_d3 if x not in cands_d3]
            rng.shuffle(other_d3)
            cands_d3 = (cands_d3 + other_d3)[:6]
            rng.shuffle(cands_d3)
            step_lines3, step_norms3 = [], []
            for k_i, op in enumerate(ops, start=1):
                s_txt, n_txt = exp15_col.format_d3_instruction(op, split)
                step_lines3.append(f"Step {k_i}: {s_txt}.")
                step_norms3.append(n_txt)
            prompt = (
                "Track a 2-sided tile's compass direction (North, East, South, West) and visible side (up or down) step by step. "
                "Output concise lines starting with 'Step 1:', 'Step 2:', ..., and end with 'Final:'.\n"
                f"Initially: direction={st0[0]}, side={st0[1]}.\n"
                + "\n".join(step_lines3)
                + "\nAfter each step write the state (e.g., 'Step 1: direction=East, side=up'). "
                + "End with 'Final: direction=..., side=...'."
            )
            problems.append({
                "problem_id": pid,
                "split": split,
                "fold_id": (d3_made % 20) if split == "test" else -1,
                "train_fold_id": (d3_made % 20) if split == "train" else -1,
                "domain": "d3_dihedral_d4",
                "cards": None,
                "ops": ops,
                "step_norm_texts": step_norms3,
                "gt_states": [list(s) for s in states_d3],
                "gt_final": final_d3,
                "candidates": cands_d3,
                "gt_cand_idx": cands_d3.index(final_d3),
                "prompt": prompt,
            })
            pid += 1
            d3_made += 1
        if d3_made < n_each:
            raise RuntimeError(f"Insufficient disjoint D3 problems for {split}: {d3_made} < {n_each}")

    tr_sigs = {_seq_sig(p) for p in problems if p["split"] == "train"}
    te_sigs = {_seq_sig(p) for p in problems if p["split"] == "test"}
    audit = {
        "n_train": sum(1 for p in problems if p["split"] == "train"),
        "n_test": sum(1 for p in problems if p["split"] == "test"),
        "overlap_train_vs_test": len(tr_sigs & te_sigs),
        "overlap_test_vs_exp15": len(te_sigs & sigs15),
        "overlap_train_vs_exp15": len(tr_sigs & sigs15),
        "n_exp15_reference_sigs": len(sigs15),
    }
    if audit["overlap_train_vs_test"] != 0 or audit["overlap_test_vs_exp15"] != 0 or audit["overlap_train_vs_exp15"] != 0:
        raise RuntimeError(f"Disjointness audit failed: {audit}")
    return problems, audit


def resolve_local_snapshot_dir(repo_id: str, snapshot: str) -> Path:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    folder = "models--" + repo_id.replace("/", "--")
    snap_dir = hub / folder / "snapshots" / snapshot
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Missing pinned offline snapshot: {snap_dir}")
    return snap_dir


def format_chat_prompt(tokenizer: Any, prompt_text: str, donor: str) -> str:
    msgs = [{"role": "user", "content": prompt_text}]
    if hasattr(tokenizer, "apply_chat_template"):
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if donor in ("qwen3_4b", "qwen3_06b"):
            kwargs["enable_thinking"] = False
        try:
            return str(tokenizer.apply_chat_template(msgs, **kwargs))
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return str(tokenizer.apply_chat_template(msgs, **kwargs))
    return prompt_text


def synthesize_dry_run_trace(prob: Dict[str, Any], donor: str, rng: np.random.Generator) -> str:
    """Realistic synthetic trace generator for `--dry-run` pre-run audit ONLY (zero MLX)."""
    err_map = {
        "qwen3_4b": {"d1_s3_slots": 0.35, "d2_aff_mod13": 0.02, "d3_dihedral_d4": 0.45},
        "phi4_mini": {"d1_s3_slots": 0.48, "d2_aff_mod13": 0.06, "d3_dihedral_d4": 0.40},
        "gemma3_4b": {"d1_s3_slots": 0.32, "d2_aff_mod13": 0.25, "d3_dihedral_d4": 0.25},
        "qwen3_06b": {"d1_s3_slots": 0.82, "d2_aff_mod13": 0.78, "d3_dihedral_d4": 0.84},
    }[donor]
    dom = prob["domain"]
    er = err_map[dom]
    lines: List[str] = []
    if dom == "d1_s3_slots":
        cards = prob["cards"]
        cur = tuple(prob["gt_states"][0])
        for k, op in enumerate(prob["ops"], start=1):
            gt = exp15_col.apply_d1_op(cur, op)
            if rng.random() < er:
                wrongs = [s for s in exp15_col.ALL_S3_PERMS if s != gt]
                cur = wrongs[int(rng.integers(0, len(wrongs)))]
            else:
                cur = gt
            lines.append(f"Step {k}: Left={cards[cur[0]]}, Middle={cards[cur[1]]}, Right={cards[cur[2]]}")
        lines.append(f"Final: Left={cards[cur[0]]}, Middle={cards[cur[1]]}, Right={cards[cur[2]]}")
    elif dom == "d2_aff_mod13":
        cur_v = int(prob["gt_states"][0])
        for k, op in enumerate(prob["ops"], start=1):
            gt = exp15_col.apply_d2_op(cur_v, op)
            if rng.random() < er:
                wrongs = [v for v in range(13) if v != gt]
                cur_v = wrongs[int(rng.integers(0, len(wrongs)))]
            else:
                cur_v = gt
            lines.append(f"Step {k}: {cur_v}")
        lines.append(f"Final: {cur_v}")
    else:
        cur_d = tuple(prob["gt_states"][0])
        for k, op in enumerate(prob["ops"], start=1):
            gt = exp15_col.apply_d3_op(cur_d, op)
            if rng.random() < er:
                wrongs = [s for s in exp15_col.ALL_D3_STATES if s != gt]
                cur_d = wrongs[int(rng.integers(0, len(wrongs)))]
            else:
                cur_d = gt
            lines.append(f"Step {k}: direction={cur_d[0]}, side={cur_d[1]}")
        lines.append(f"Final: direction={cur_d[0]}, side={cur_d[1]}")
    return "\n".join(lines)


def collect_mlx_traces_for_donor(
    problems: Sequence[Dict[str, Any]],
    donor: str,
    max_tokens: int = 384,
) -> Tuple[List[Dict[str, Any]], float]:
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    spec = MODEL_SPECS[donor]
    snap_dir = resolve_local_snapshot_dir(spec["repo_id"], spec["snapshot"])
    print(f"\n[Process 1] Loading {donor} ({spec['company']} {spec['repo_id']} @ {spec['snapshot'][:12]})...", flush=True)
    t_load = time.perf_counter()
    model, tokenizer = load(str(snap_dir))
    sampler = make_sampler(temp=0.0)
    print(f"  Loaded in {time.perf_counter() - t_load:.1f}s. Collecting {len(problems)} single-draw traces...", flush=True)

    t0 = time.perf_counter()
    records: List[Dict[str, Any]] = []
    for idx, p in enumerate(problems):
        formatted = format_chat_prompt(tokenizer, p["prompt"], donor)
        ts = time.perf_counter()
        raw_resp = generate(
            model,
            tokenizer,
            prompt=formatted,
            max_tokens=int(max_tokens),
            sampler=sampler,
            verbose=False,
        )
        lat = time.perf_counter() - ts
        comp_toks = len(tokenizer.encode(raw_resp))
        hit_max = comp_toks >= int(max_tokens) - 2
        gr = exp15_col.parse_and_grade_trace(p, raw_resp)
        records.append({
            "donor": donor,
            "problem_id": p["problem_id"],
            "split": p["split"],
            "domain": p["domain"],
            "fold_id": p["fold_id"],
            "train_fold_id": p["train_fold_id"],
            "raw_response": raw_resp,
            "completion_tokens": int(comp_toks),
            "hit_max_tokens": bool(hit_max),
            "latency_s": round(float(lat), 4),
            **gr,
        })
        if (idx + 1) % 75 == 0 or (idx + 1) == len(problems):
            elapsed = time.perf_counter() - t0
            print(f"  [{donor}] {idx + 1}/{len(problems)} done ({elapsed:.1f}s)", flush=True)

    wall = time.perf_counter() - t0
    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    return records, wall


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-NEXT-16 Process 1 4-model trace collector")
    parser.add_argument("--dry-run", action="store_true", help="Write synthetic dry-run traces to cache/dry_run/")
    parser.add_argument("--max-tokens", type=int, default=384)
    args = parser.parse_args()

    out_dir = (CACHE_DIR / "dry_run") if args.dry_run else CACHE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = "dry_run_synthetic" if args.dry_run else "real_mlx_single_draw"

    print(f"=== EXP-NEXT-16 Process 1 Collector (mode={mode}, seed={SEED_EXP16}) ===", flush=True)
    problems, disj_audit = generate_fresh_exp16_problems(SEED_EXP16)
    probs_by_id = {int(p["problem_id"]): p for p in problems}
    prob_path = out_dir / "exp_next_16_problems.json"
    prob_path.write_text(json.dumps(problems, indent=2), encoding="utf-8")
    print(f"Generated fresh seed={SEED_EXP16} problems: {disj_audit}", flush=True)

    donor_manifest: Dict[str, Any] = {}
    donor_summaries: Dict[str, Any] = {}
    rng_dry = np.random.default_rng(SEED_EXP16 + 77)

    for donor in DONOR_ORDER:
        t_path = out_dir / f"exp_next_16_{donor}_traces.jsonl"
        if args.dry_run:
            t0 = time.perf_counter()
            recs = []
            for p in problems:
                raw = synthesize_dry_run_trace(p, donor, rng_dry)
                gr = exp15_col.parse_and_grade_trace(p, raw)
                recs.append({
                    "donor": donor,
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
            wall_s = time.perf_counter() - t0
        else:
            recs, wall_s = collect_mlx_traces_for_donor(problems, donor, max_tokens=args.max_tokens)

        with t_path.open("w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")

        spec = MODEL_SPECS[donor]
        donor_manifest[donor] = {
            "company": spec["company"],
            "repo_id": spec["repo_id"],
            "snapshot": spec["snapshot"],
            "trace_file": t_path.name,
            "trace_sha256": sha256_file(t_path),
            "n_records": len(recs),
            "n_draws_per_prompt": 1,
            "temperature": 0.0,
            "max_tokens": int(args.max_tokens),
            "wall_s": round(float(wall_s), 2),
        }
        donor_summaries[donor] = exp15_col._summarize_donor_records(recs, probs_by_id)
        tr_s = donor_summaries[donor]["train"]
        te_s = donor_summaries[donor]["test"]
        print(
            f"  Summary [{donor}]: train_1step=(D1={tr_s['d1_s3_slots_1step_acc']:.3f}, "
            f"D2={tr_s['d2_aff_mod13_1step_acc']:.3f}, D3={tr_s['d3_dihedral_d4_1step_acc']:.3f}), "
            f"test_EM={te_s['overall_final_acc']:.3f}, parse={te_s['mean_step_parse_rate']:.3f}",
            flush=True,
        )

    d433_body_py = (
        PM_ROOT.parent
        / "foundation"
        / "experiments"
        / "lm_core"
        / "organism"
        / "studies"
        / "d433_stage_s1b_s2_metriplectic_dual_task_nonabelian"
        / "d433_body.py"
    )
    sha256_locks: Dict[str, str] = {
        "preregistration_md": sha256_file(SCRIPT_DIR / "PREREGISTRATION_EXP_NEXT_16_EXEC.md"),
        "collector_py": sha256_file(SCRIPT_DIR / "collect_exp_next_16_traces.py"),
        "bench_py": sha256_file(SCRIPT_DIR / "bench_exp_next_16_stage_s3_confirmatory.py"),
        "living_mind_organ_transplant_py": sha256_file(PM_ROOT / "zero_nn" / "living_mind_organ_transplant.py"),
        "d433_body_py": sha256_file(d433_body_py),
        "problems_json": sha256_file(prob_path),
        **{f"trace_{dn}": donor_manifest[dn]["trace_sha256"] for dn in DONOR_ORDER},
    }
    manifest = {
        "experiment": "exp_next_16_stage_s3_living_mind_confirmatory",
        "mode": mode,
        "seed": SEED_EXP16,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head_platonic_manifolds": git_rev_parse(PM_ROOT),
        "git_dirty_platonic_manifolds": git_is_dirty(PM_ROOT),
        "problems_file": prob_path.name,
        "problems_sha256": sha256_locks["problems_json"],
        "sha256_locks": sha256_locks,
        "disjointness_audit": disj_audit,
        "donors": donor_manifest,
        "donor_accuracy_summaries": donor_summaries,
    }
    man_path = out_dir / "exp_next_16_traces_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest -> {man_path.name} (git_dirty={manifest['git_dirty_platonic_manifolds']})", flush=True)


if __name__ == "__main__":
    main()
