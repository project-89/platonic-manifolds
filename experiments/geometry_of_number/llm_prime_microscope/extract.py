"""Deterministic zero-padding hidden-state extractor for Experiment R-J2 (confirmatory 201..999).

Strictly ZERO training, ZERO weight updates, ZERO gradient computation (`torch.no_grad()`, `eval()`).
Extracts exact final-token hidden states at the five pre-registered fractional depths
`f in {0.00, 0.25, 0.50, 0.75, 1.00}` across four independent 7B-8B base model families
(2 single-token: OLMo-2-1124-7B, Meta-Llama-3.1-8B; 2 digit-by-digit: Qwen2.5-7B, Mistral-7B-v0.3)
pinned to exact HuggingFace snapshot commit revisions, under two neutral prompts
(`"The integer is {n}"` and `"Number: {n}"`) on the strictly sealed confirmatory 3-digit
integer set `201..999` (disjoint from DEV `1..200`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

CONFIRMATORY_INTEGERS: List[int] = list(range(201, 1000))  # 799 unseen 3-digit integers
DEV_MAX_INTEGER: int = 200  # Strictly disjoint DEV ceiling
DEPTH_FRACTIONS: Tuple[float, ...] = (0.00, 0.25, 0.50, 0.75, 1.00)

PROMPTS: Dict[str, str] = {
    "p_integer": "The integer is {n}",
    "p_number": "Number: {n}",
}

CONFIRMATORY_MODELS: List[Dict[str, str]] = [
    {
        "tag": "olmo2_7b_base",
        "repo": "allenai/OLMo-2-1124-7B",
        "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
        "tokenizer_class": "single_token",
        "family_split": "dev_calibrated",
    },
    {
        "tag": "qwen25_7b_base",
        "repo": "Qwen/Qwen2.5-7B",
        "revision": "d149729398750b98c0af14eb82c78cfe92750796",
        "tokenizer_class": "digit_by_digit",
        "family_split": "dev_calibrated",
    },
    {
        "tag": "llama31_8b_base",
        "repo": "NousResearch/Meta-Llama-3.1-8B",
        "revision": "1f47e50cdbe801ad8a5174156ec3a0655108fb9f",
        "tokenizer_class": "single_token",
        "family_split": "unseen_replication",
    },
    {
        "tag": "mistral_7b_v03",
        "repo": "mistralai/Mistral-7B-v0.3",
        "revision": "caa1feb0e54d415e2df31207e5f4e273e33509b1",
        "tokenizer_class": "digit_by_digit",
        "family_split": "unseen_replication",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_model_source(
    repo: str,
    expected_revision: str,
    hf_cache: str | None,
    local_only: bool,
) -> Tuple[str, str]:
    """Resolve the exact pinned HuggingFace snapshot directory under hf_cache."""
    if hf_cache:
        slug = "models--" + repo.replace("/", "--")
        snap_dir = os.path.join(hf_cache, "hub", slug, "snapshots", expected_revision)
        if os.path.exists(os.path.join(snap_dir, "config.json")):
            return snap_dir, expected_revision
    if local_only:
        raise FileNotFoundError(
            f"Pinned local snapshot for {repo} at revision {expected_revision} not found under HF cache."
        )
    return repo, expected_revision


def depth_layer_indices(num_hidden_layers: int) -> List[int]:
    """Deterministic fractional depth -> layer index map (0 = embeddings, L = final block)."""
    return [min(num_hidden_layers, max(0, int(round(f * num_hidden_layers)))) for f in DEPTH_FRACTIONS]


def extract_one_model(
    spec: Dict[str, str],
    device: str,
    out_dir: Path,
    hf_cache: str | None,
    local_only: bool,
    integers: List[int],
    batch_size: int = 32,
) -> Dict[str, object]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tag = spec["tag"]
    repo = spec["repo"]
    expected_rev = spec["revision"]
    declared_tok_class = spec["tokenizer_class"]
    src, rev_id = resolve_model_source(repo, expected_rev, hf_cache, local_only=local_only)
    t0 = time.time()
    print(f"\n=== Extracting {tag} ({repo}, rev={rev_id}) on {device} | N={len(integers)} ===", flush=True)

    load_kwargs = {"local_files_only": local_only}
    if src == repo:
        load_kwargs["revision"] = expected_rev

    tok = AutoTokenizer.from_pretrained(src, **load_kwargs)
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype, **load_kwargs)
    model.to(device)
    model.eval()

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    hidden_size = int(cfg.hidden_size)
    layer_ids = depth_layer_indices(n_layers)

    arrays: Dict[str, np.ndarray] = {
        "integers": np.array(integers, dtype=np.int32),
        "depth_fractions": np.array(DEPTH_FRACTIONS, dtype=np.float64),
        "layer_indices": np.array(layer_ids, dtype=np.int32),
    }
    prompt_meta: Dict[str, object] = {}

    with torch.no_grad():
        for pkey, tmpl in PROMPTS.items():
            texts = [tmpl.format(n=n) for n in integers]
            encoded_list = [tok.encode(t, add_special_tokens=True) for t in texts]
            tok_lens = [len(ids) for ids in encoded_list]
            last_tok_strs = [tok.decode([ids[-1]]) for ids in encoded_list]

            # Exhaustively validate declared tokenizer class across ALL integers!
            full_int_matches = sum(
                1 for n, s in zip(integers, last_tok_strs) if s.strip() == str(n)
            )
            full_digit_seq_matches = sum(
                1
                for n, ids in zip(integers, encoded_list)
                if len(ids) >= len(str(n))
                and [tok.decode([tid]).strip() for tid in ids[-len(str(n)):]] == list(str(n))
            )
            if declared_tok_class == "single_token" and full_int_matches != len(integers):
                raise RuntimeError(
                    f"Tokenizer class mismatch for {tag} ({pkey}): expected 100% single_token, "
                    f"got {full_int_matches}/{len(integers)} full-integer final tokens."
                )
            if declared_tok_class == "digit_by_digit" and full_digit_seq_matches != len(integers):
                raise RuntimeError(
                    f"Tokenizer class mismatch for {tag} ({pkey}): expected 100% digit_by_digit, "
                    f"got {full_digit_seq_matches}/{len(integers)} complete digit-sequence suffixes."
                )

            states = np.zeros((len(layer_ids), len(integers), hidden_size), dtype=np.float32)

            # Group strictly by identical token length => ZERO PADDING TOKENS!
            by_len: Dict[int, List[int]] = {}
            for idx, ids in enumerate(encoded_list):
                by_len.setdefault(len(ids), []).append(idx)

            for _, idxs in sorted(by_len.items()):
                for start in range(0, len(idxs), batch_size):
                    chunk = idxs[start : start + batch_size]
                    input_ids = torch.tensor([encoded_list[i] for i in chunk], dtype=torch.long, device=device)
                    out = model(
                        input_ids=input_ids,
                        output_hidden_states=True,
                        use_cache=False,
                    )
                    for out_slot, li in enumerate(layer_ids):
                        vals = out.hidden_states[li][:, -1, :].float().cpu().numpy()
                        for ci, orig_idx in enumerate(chunk):
                            states[out_slot, orig_idx] = vals[ci]

            if not bool(np.all(np.isfinite(states))):
                raise RuntimeError(f"Non-finite hidden states detected in {tag} | {pkey}")

            arrays[f"H_{pkey}"] = states
            arrays[f"tok_len_{pkey}"] = np.array(tok_lens, dtype=np.int32)
            sample_pos = [0, 16, 106, len(integers) - 1]
            prompt_meta[pkey] = {
                "template": tmpl,
                "unique_tok_lens": sorted(set(tok_lens)),
                "full_int_last_token_count": int(full_int_matches),
                "full_digit_seq_suffix_count": int(full_digit_seq_matches),
                "tokenizer_class_verified": True,
                "max_abs": float(np.max(np.abs(states))),
                "all_finite": True,
                "sample_last_tokens": {str(integers[i]): last_tok_strs[i] for i in sample_pos if i < len(integers)},
            }
            print(
                f"  [{tag} | {pkey}] shape={states.shape}, unique_tok_lens={sorted(set(tok_lens))}, "
                f"tok_verified={declared_tok_class}, max_abs={prompt_meta[pkey]['max_abs']:.2f}",
                flush=True,
            )

    out_npz = out_dir / f"{tag}_confirm_201_999.npz"
    np.savez(out_npz, **arrays)
    digest = sha256_file(out_npz)
    wall = round(time.time() - t0, 2)
    print(f"Saved {out_npz.name} ({out_npz.stat().st_size / 1e6:.2f} MB, sha256={digest[:16]}...) in {wall}s", flush=True)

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
        "family_split": spec["family_split"],
        "hidden_size": hidden_size,
        "num_hidden_layers": n_layers,
        "depth_fractions": list(DEPTH_FRACTIONS),
        "layer_indices": layer_ids,
        "dtype": str(dtype),
        "npz_filename": out_npz.name,
        "npz_sha256": digest,
        "npz_bytes": int(out_npz.stat().st_size),
        "wall_seconds": wall,
        "prompts": prompt_meta,
    }


def main():
    ap = argparse.ArgumentParser(description="R-J2 deterministic confirmatory hidden-state extractor (201..999).")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--hf-cache", default=os.environ.get("HF_HOME", ""))
    ap.add_argument("--out-dir", required=True, help="Directory to write confirmatory .npz activations + extraction_manifest.json.")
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

    if min(CONFIRMATORY_INTEGERS) <= DEV_MAX_INTEGER:
        raise RuntimeError("Confirmatory integer set overlaps DEV ceiling!")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    models_info: Dict[str, object] = {}
    for spec in CONFIRMATORY_MODELS:
        models_info[spec["tag"]] = extract_one_model(
            spec=spec,
            device=device,
            out_dir=out_dir,
            hf_cache=args.hf_cache or None,
            local_only=args.local_only,
            integers=CONFIRMATORY_INTEGERS,
            batch_size=args.batch_size,
        )

    manifest = {
        "experiment": "R-J2",
        "split": "CONFIRMATORY_201_TO_999",
        "n_integers": len(CONFIRMATORY_INTEGERS),
        "min_integer": min(CONFIRMATORY_INTEGERS),
        "max_integer": max(CONFIRMATORY_INTEGERS),
        "device": device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "wall_seconds": round(time.time() - t_start, 2),
        "models": models_info,
    }
    mpath = out_dir / "extraction_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"\nExtraction manifest written: {mpath.name} (total {manifest['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
