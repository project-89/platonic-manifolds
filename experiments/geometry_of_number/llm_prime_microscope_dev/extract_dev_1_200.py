"""DEV-ONLY (n = 1..200) hidden-state extraction scout for Milestone 2 (R-J2).

Strictly restricted to integers 1..200 (confirmatory integers 201..999 are NEVER touched here).
Extracts all-layer final-token hidden states under two neutral prompts on two contrasting
base model families already cached locally:
  1. allenai/OLMo-2-1124-7B   (single-token integers 1..999)
  2. Qwen/Qwen2.5-7B          (digit-by-digit integer tokenization)
Zero-padding batching (grouped strictly by identical token length) and lossless float32 storage.
"""
import argparse
import gc
import glob
import json
import os
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV_INTEGERS = list(range(1, 201))  # STRICTLY DEV 1..200 ONLY
PROMPTS = {
    "p_integer": "The integer is {n}",
    "p_number": "Number: {n}",
}

DEV_MODELS = [
    ("olmo2_7b_base", "allenai/OLMo-2-1124-7B"),
    ("qwen25_7b_base", "Qwen/Qwen2.5-7B"),
]


def resolve_model_source(repo: str, hf_cache: str | None) -> str:
    """Resolve local snapshot path under HF_HOME if cached without refs/main."""
    if hf_cache:
        slug = "models--" + repo.replace("/", "--")
        snaps = sorted(glob.glob(os.path.join(hf_cache, "hub", slug, "snapshots", "*")))
        for s in snaps:
            if os.path.exists(os.path.join(s, "config.json")):
                return s
    return repo


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def extract_model(tag: str, repo: str, device: str, out_dir: str, local_only: bool, hf_cache: str | None):
    t0 = time.time()
    src = resolve_model_source(repo, hf_cache)
    print(f"\n=== Loading {tag} ({repo}) on {device} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(src, local_files_only=local_only)
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        src,
        dtype=dtype,
        local_files_only=local_only,
    )
    model.to(device)
    model.eval()
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    hidden_size = int(cfg.hidden_size)
    print(f"Loaded {tag} in {time.time() - t0:.1f}s | L={n_layers}, d={hidden_size}, dtype={dtype}", flush=True)

    meta = {
        "tag": tag,
        "repo": repo,
        "device": device,
        "dtype": str(dtype),
        "hidden_size": hidden_size,
        "num_hidden_layers": n_layers,
        "integers": DEV_INTEGERS,
        "prompts": {},
    }
    arrays = {"integers": np.array(DEV_INTEGERS, dtype=np.int32)}

    for pkey, tmpl in PROMPTS.items():
        texts = [tmpl.format(n=n) for n in DEV_INTEGERS]
        encoded_list = [tok.encode(t, add_special_tokens=True) for t in texts]
        tok_lens = [len(ids) for ids in encoded_list]
        last_tok_strs = [tok.decode([ids[-1]]) for ids in encoded_list]
        all_layer_states = np.zeros((n_layers + 1, len(DEV_INTEGERS), hidden_size), dtype=np.float32)

        by_len = {}
        for idx, ids in enumerate(encoded_list):
            by_len.setdefault(len(ids), []).append(idx)

        batch_size = 32
        for seq_len, idxs in sorted(by_len.items()):
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                input_ids = torch.tensor([encoded_list[i] for i in chunk], dtype=torch.long, device=device)
                out = model(
                    input_ids=input_ids,
                    output_hidden_states=True,
                    use_cache=False,
                )
                for li, h in enumerate(out.hidden_states):
                    vals = h[:, -1, :].float().cpu().numpy()
                    for ci, orig_idx in enumerate(chunk):
                        all_layer_states[li, orig_idx] = vals[ci]

        max_abs = float(np.max(np.abs(all_layer_states)))
        all_finite = bool(np.all(np.isfinite(all_layer_states)))
        arrays[f"H_{pkey}"] = all_layer_states
        arrays[f"tok_len_{pkey}"] = np.array(tok_lens, dtype=np.int32)
        meta["prompts"][pkey] = {
            "template": tmpl,
            "unique_tok_lens": sorted(set(tok_lens)),
            "max_abs": max_abs,
            "all_finite": all_finite,
            "sample_last_tokens": {str(DEV_INTEGERS[i]): last_tok_strs[i] for i in [0, 6, 41, 99, 136, 199]},
        }
        print(
            f"  [{tag} | {pkey}] shape={all_layer_states.shape}, unique_tok_lens={sorted(set(tok_lens))}, "
            f"max_abs={max_abs:.1f}, finite={all_finite}, sample_last={meta['prompts'][pkey]['sample_last_tokens']}",
            flush=True,
        )

    out_npz = os.path.join(out_dir, f"{tag}_dev_1_200.npz")
    np.savez(out_npz, **arrays)
    print(f"Saved {out_npz} ({os.path.getsize(out_npz) / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "dev_cache"))
    ap.add_argument("--hf-cache", default=os.environ.get("HF_HOME", ""))
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = pick_device(args.device)
    t_start = time.time()
    print(f"Device: {device} | PyTorch {torch.__version__}", flush=True)

    models_meta = {}
    for tag, repo in DEV_MODELS:
        models_meta[tag] = extract_model(tag, repo, device, args.out_dir, args.local_only, args.hf_cache or None)

    summary = {
        "split": "DEV_ONLY_1_TO_200",
        "device": device,
        "torch_version": torch.__version__,
        "wall_seconds": round(time.time() - t_start, 2),
        "dev_models": models_meta,
    }
    with open(os.path.join(args.out_dir, "dev_meta.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL DONE in {summary['wall_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
