"""Deterministic zero-padding hidden-state & Yes/No logit extractor for Experiment R-J4.

Strictly ZERO training, ZERO weight updates, ZERO gradient computation (`torch.no_grad()`, `eval()`).
Extracts exact final-token float32 hidden states at 9 evenly spaced fractional depths
`f in {0.000, 0.125, 0.250, 0.375, 0.500, 0.625, 0.750, 0.875, 1.000}` across all six pinned
7B-9B base models under two prompts:
  1. `p_integer`: "The integer is {n}"          (neutral representation, matching R-J2 / R-J3)
  2. `p_prime_q`: "Is {n} a prime number? Answer:" (explicit primality question + native Yes/No logits)

Exhaustively verifies tokenizer segmentation uniformity across all 2,097 integers and verifies
exact single-token next-token IDs for `" Yes"` and `" No"` on every model.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_operator_bridge.extract_extra import CONFIRMATORY_SIX_MODELS
from experiments.geometry_of_number.llm_prime_horizon.dataset import build_confirmatory_dataset
from experiments.geometry_of_number.llm_prime_microscope.extract import resolve_model_source, sha256_file

DEPTH_FRACTIONS_RJ4: Tuple[float, ...] = (0.000, 0.125, 0.250, 0.375, 0.500, 0.625, 0.750, 0.875, 1.000)

PROMPTS_RJ4: Dict[str, str] = {
    "p_integer": "The integer is {n}",
    "p_prime_q": "Is {n} a prime number? Answer:",
}


def depth_layer_indices_rj4(num_hidden_layers: int) -> List[int]:
    return [min(num_hidden_layers, max(0, int(round(f * num_hidden_layers)))) for f in DEPTH_FRACTIONS_RJ4]


def resolve_yes_no_token_ids(tok) -> Tuple[int, int, str, str]:
    """Programmatically resolve exact single-token continuation IDs for ' Yes' and ' No'."""
    base = tok.encode("Is 1009 a prime number? Answer:", add_special_tokens=True)
    y_full = tok.encode("Is 1009 a prime number? Answer: Yes", add_special_tokens=True)
    n_full = tok.encode("Is 1009 a prime number? Answer: No", add_special_tokens=True)
    y_tail = y_full[len(base):]
    n_tail = n_full[len(base):]
    if len(y_tail) != 1 or len(n_tail) != 1:
        raise RuntimeError(f"Expected single-token Yes/No continuations, got Yes={y_tail}, No={n_tail}")
    return int(y_tail[0]), int(n_tail[0]), tok.decode([y_tail[0]]), tok.decode([n_tail[0]])


def verify_tokenizer_uniformity(
    tok,
    tag: str,
    declared_tok_class: str,
    integers: List[int],
    digits: List[int],
) -> Dict[str, object]:
    """Exhaustively verify uniform per-digit-length tokenization on 'The integer is {n}'."""
    base_len = len(tok.encode("The integer is", add_special_tokens=True))
    per_d_lens: Dict[str, List[int]] = {}
    full_digit_matches = 0
    for n, D in zip(integers, digits):
        ids = tok.encode(f"The integer is {n}", add_special_tokens=True)
        extra = len(ids) - base_len
        per_d_lens.setdefault(str(D), []).append(extra)
        if declared_tok_class == "digit_by_digit":
            if len(ids) >= D and [tok.decode([tid]).strip() for tid in ids[-D:]] == list(str(n)):
                full_digit_matches += 1
    unique_by_d = {d: sorted(set(v)) for d, v in sorted(per_d_lens.items())}
    if declared_tok_class == "digit_by_digit":
        if full_digit_matches != len(integers):
            raise RuntimeError(
                f"Tokenizer mismatch for {tag}: expected 100% exact digit_by_digit across D=3..6, "
                f"got {full_digit_matches}/{len(integers)}"
            )
    else:
        # 3-digit chunk BPE (OLMo-2, Llama-3.1): verify strictly constant token count within each D
        for d, ulens in unique_by_d.items():
            if len(ulens) != 1:
                raise RuntimeError(
                    f"Non-uniform chunk token count for {tag} at D={d}: unique extra_toks={ulens}"
                )
    return {
        "declared_tok_class": declared_tok_class,
        "unique_extra_toks_by_digits": unique_by_d,
        "full_digit_matches": int(full_digit_matches),
        "uniformity_verified": True,
    }


def extract_one_model(
    spec: Dict[str, str],
    ds: Dict[str, object],
    device: str,
    out_dir: Path,
    hf_cache: str | None,
    local_only: bool,
    batch_size: int = 32,
) -> Dict[str, object]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tag = spec["tag"]
    repo = spec["repo"]
    expected_rev = spec["revision"]
    declared_tok_class = spec["tokenizer_class"]
    integers = [int(x) for x in ds["integers"]]
    digits = [int(x) for x in ds["digits"]]

    src, rev_id = resolve_model_source(repo, expected_rev, hf_cache, local_only=local_only)
    t0 = time.time()
    print(f"\n=== Extracting R-J4 {tag} ({repo}, rev={rev_id}) on {device} | N={len(integers)} ===", flush=True)

    load_kwargs = {"local_files_only": local_only}
    if src == repo:
        load_kwargs["revision"] = expected_rev

    tok = AutoTokenizer.from_pretrained(src, **load_kwargs)
    tok_audit = verify_tokenizer_uniformity(tok, tag, declared_tok_class, integers, digits)
    yes_id, no_id, yes_str, no_str = resolve_yes_no_token_ids(tok)
    print(
        f"  [{tag}] tok_uniform={tok_audit['unique_extra_toks_by_digits']} | "
        f"Yes={yes_id} ({yes_str!r}), No={no_id} ({no_str!r})",
        flush=True,
    )

    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype, **load_kwargs)
    model.to(device)
    model.eval()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    hidden_size = int(cfg.hidden_size)
    layer_ids = depth_layer_indices_rj4(n_layers)

    arrays: Dict[str, np.ndarray] = {
        "integers": np.asarray(ds["integers"], dtype=np.int64),
        "digits": np.asarray(ds["digits"], dtype=np.int32),
        "depth_fractions": np.asarray(DEPTH_FRACTIONS_RJ4, dtype=np.float64),
        "layer_indices": np.asarray(layer_ids, dtype=np.int32),
    }
    prompt_meta: Dict[str, object] = {}

    with torch.no_grad():
        for pkey, tmpl in PROMPTS_RJ4.items():
            texts = [tmpl.format(n=n) for n in integers]
            encoded = [tok.encode(t, add_special_tokens=True) for t in texts]
            tok_lens = [len(ids) for ids in encoded]
            states = np.zeros((len(layer_ids), len(integers), hidden_size), dtype=np.float32)
            logit_yes = np.zeros(len(integers), dtype=np.float32)
            logit_no = np.zeros(len(integers), dtype=np.float32)

            # Group strictly by identical token length => ZERO PADDING TOKENS!
            by_len: Dict[int, List[int]] = {}
            for i, ids in enumerate(encoded):
                by_len.setdefault(len(ids), []).append(i)

            for _, idxs in sorted(by_len.items()):
                for start in range(0, len(idxs), batch_size):
                    chunk = idxs[start : start + batch_size]
                    input_ids = torch.tensor([encoded[i] for i in chunk], dtype=torch.long, device=device)
                    out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
                    if pkey == "p_prime_q":
                        last_logits = out.logits[:, -1, :].float()
                        ly = last_logits[:, yes_id].cpu().numpy()
                        ln = last_logits[:, no_id].cpu().numpy()
                        for ci, orig in enumerate(chunk):
                            logit_yes[orig] = ly[ci]
                            logit_no[orig] = ln[ci]
                    for out_slot, li in enumerate(layer_ids):
                        vals = out.hidden_states[li][:, -1, :].float().cpu().numpy()
                        for ci, orig in enumerate(chunk):
                            states[out_slot, orig] = vals[ci]

            if not bool(np.all(np.isfinite(states))):
                raise RuntimeError(f"Non-finite hidden states in {tag} | {pkey}")
            arrays[f"H_{pkey}"] = states
            arrays[f"tok_len_{pkey}"] = np.asarray(tok_lens, dtype=np.int32)
            if pkey == "p_prime_q":
                if not bool(np.all(np.isfinite(logit_yes)) and np.all(np.isfinite(logit_no))):
                    raise RuntimeError(f"Non-finite Yes/No logits in {tag}")
                arrays["logit_yes_p_prime_q"] = logit_yes
                arrays["logit_no_p_prime_q"] = logit_no
            prompt_meta[pkey] = {
                "template": tmpl,
                "unique_tok_lens": sorted(set(tok_lens)),
                "max_abs": float(np.max(np.abs(states))),
                "all_finite": True,
            }
            print(
                f"  [{tag} | {pkey}] shape={states.shape}, unique_tok_lens={sorted(set(tok_lens))}, "
                f"max_abs={prompt_meta[pkey]['max_abs']:.2f}",
                flush=True,
            )

    out_npz = out_dir / f"{tag}_rj4_horizon.npz"
    np.savez(out_npz, **arrays)
    digest = sha256_file(out_npz)
    wall = round(time.time() - t0, 2)
    print(f"Saved {out_npz.name} ({out_npz.stat().st_size / 1e6:.1f} MB, sha256={digest[:16]}...) in {wall}s", flush=True)

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()

    return {
        "tag": tag,
        "repo": repo,
        "snapshot_revision": rev_id,
        "tokenizer_class": declared_tok_class,
        "tokenizer_audit": tok_audit,
        "yes_token_id": yes_id,
        "no_token_id": no_id,
        "yes_token_str": yes_str,
        "no_token_str": no_str,
        "hidden_size": hidden_size,
        "num_hidden_layers": n_layers,
        "depth_fractions": list(DEPTH_FRACTIONS_RJ4),
        "layer_indices": layer_ids,
        "dtype": str(dtype),
        "npz_filename": out_npz.name,
        "npz_sha256": digest,
        "npz_bytes": int(out_npz.stat().st_size),
        "wall_seconds": wall,
        "prompts": prompt_meta,
    }


def main():
    ap = argparse.ArgumentParser(description="R-J4 deterministic multi-scale extractor across 6 frozen LLMs.")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--hf-cache", default=os.environ.get("HF_HOME", ""))
    ap.add_argument("--out-dir", required=True, help="Output directory for R-J4 confirmatory .npz archives.")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    import torch
    import transformers

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    ds = build_confirmatory_dataset()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    models_info: Dict[str, object] = {}
    for spec in CONFIRMATORY_SIX_MODELS:
        models_info[spec["tag"]] = extract_one_model(
            spec=spec,
            ds=ds,
            device=device,
            out_dir=out_dir,
            hf_cache=args.hf_cache or None,
            local_only=args.local_only,
            batch_size=args.batch_size,
        )

    manifest = {
        "experiment": "R-J4",
        "split": "SEALED_POOL_D4_D5_D6_PLUS_D3_ANCHOR",
        "dataset_sha256": ds["dataset_sha256"],
        "n_models": len(CONFIRMATORY_SIX_MODELS),
        "n_integers": ds["n_total"],
        "device": device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "wall_seconds": round(time.time() - t_start, 2),
        "models": models_info,
    }
    mpath = out_dir / "extraction_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"\nR-J4 extraction manifest written: {mpath.name} (total {manifest['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
