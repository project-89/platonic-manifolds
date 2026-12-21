"""Deterministic zero-padding hidden-state extractor for the 2 unseen R-J3 replication models
(Falcon3-7B-Base and Gemma-2-9B) + cryptographic SHA-256 verification of the 4 locked R-J2
confirmatory `.npz` archives into a unified 6-model confirmatory directory (201..999).

Strictly ZERO training, ZERO weight updates, ZERO gradient computation (`torch.no_grad()`, `eval()`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.llm_prime_microscope.extract import (
    CONFIRMATORY_INTEGERS,
    CONFIRMATORY_MODELS as RJ2_FOUR_MODELS,
    DEPTH_FRACTIONS,
    DEV_MAX_INTEGER,
    PROMPTS,
    depth_layer_indices,
    resolve_model_source,
    sha256_file,
)

# Exact locked SHA-256 digests from R-J2 ARCHIVE (bc501769a15f29eb6f1505923cb8e1feacdd2c90)
LOCKED_RJ2_NPZ_SHA256: Dict[str, str] = {
    "olmo2_7b_base": "aad2f36ea25f9fd35c853d697acb63ba3d68cca297934c47df2c12250c3d2ec6",
    "qwen25_7b_base": "fc1c652b05d318fef9235c2618077cbd238eb7346bc6ff5cd894ad08d99ca282",
    "llama31_8b_base": "253ef589782c15cff3e525ab4e5124f2f67a3b0eaa820b42cd62e954bac841c9",
    "mistral_7b_v03": "acbc1ec31e1ee868c8ab35b1b19ff2877f30daed77391f1d78d7e5a54654f13a",
}

RJ3_EXTRA_MODELS: List[Dict[str, str]] = [
    {
        "tag": "falcon3_7b_base",
        "repo": "tiiuae/Falcon3-7B-Base",
        "revision": "bf3d7ed586cb22a921520e2d681a9d3d7642cde8",
        "tokenizer_class": "digit_by_digit",
        "family_split": "rj3_unseen_replication",
    },
    {
        "tag": "gemma2_9b_base",
        "repo": "unsloth/gemma-2-9b",
        "revision": "9145841c83add11c48155cd7bb87d8656703f997",
        "tokenizer_class": "digit_by_digit",
        "family_split": "rj3_unseen_replication",
    },
]

CONFIRMATORY_SIX_MODELS: List[Dict[str, str]] = [
    *RJ2_FOUR_MODELS,
    *RJ3_EXTRA_MODELS,
]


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
                    f"got {full_int_matches}/{len(integers)}."
                )
            if declared_tok_class == "digit_by_digit" and full_digit_seq_matches != len(integers):
                raise RuntimeError(
                    f"Tokenizer class mismatch for {tag} ({pkey}): expected 100% digit_by_digit, "
                    f"got {full_digit_seq_matches}/{len(integers)}."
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
    ap = argparse.ArgumentParser(
        description="R-J3 extractor: verify 4 locked R-J2 .npz caches + extract 2 unseen replication models (201..999)."
    )
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--hf-cache", default=os.environ.get("HF_HOME", ""))
    ap.add_argument("--rj2-dir", required=True, help="Existing R-J2 confirmatory 201..999 directory (read-only).")
    ap.add_argument("--out-dir", required=True, help="Output 6-model R-J3 confirmatory 201..999 directory.")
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

    rj2_dir = Path(args.rj2_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    rj2_manifest_path = rj2_dir / "extraction_manifest.json"
    if not rj2_manifest_path.exists():
        raise FileNotFoundError(f"Missing R-J2 extraction_manifest.json in {rj2_dir}")
    rj2_manifest = json.loads(rj2_manifest_path.read_text())

    models_info: Dict[str, object] = {}

    # 1. Verify and link/copy the 4 cryptographically locked R-J2 confirmatory .npz archives
    for spec in RJ2_FOUR_MODELS:
        tag = spec["tag"]
        fname = f"{tag}_confirm_201_999.npz"
        src_npz = rj2_dir / fname
        if not src_npz.exists():
            raise FileNotFoundError(f"Missing locked R-J2 archive: {src_npz}")
        actual_sha = sha256_file(src_npz)
        expected_sha = LOCKED_RJ2_NPZ_SHA256[tag]
        if actual_sha != expected_sha:
            raise RuntimeError(f"Locked R-J2 SHA-256 mismatch for {tag}: {actual_sha} != {expected_sha}")
        dst_npz = out_dir / fname
        if dst_npz.exists():
            if sha256_file(dst_npz) != expected_sha:
                raise RuntimeError(f"Existing destination {dst_npz} does not match locked R-J2 SHA-256!")
        else:
            try:
                os.link(src_npz, dst_npz)
            except OSError:
                shutil.copy2(src_npz, dst_npz)
        models_info[tag] = rj2_manifest["models"][tag]
        print(f"Verified locked R-J2 archive {fname} (sha256={actual_sha[:16]}...)", flush=True)

    # 2. Extract the 2 brand-new 100%-unseen R-J3 replication models
    for spec in RJ3_EXTRA_MODELS:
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
        "experiment": "R-J3",
        "split": "CONFIRMATORY_201_TO_999",
        "n_models": len(CONFIRMATORY_SIX_MODELS),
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
    print(f"\nUnified 6-model extraction manifest written: {mpath.name} (total {manifest['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
