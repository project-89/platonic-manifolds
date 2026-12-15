"""Extract six Qwen2.5-7B subject states after block seven on local MPS."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import Qwen2Config, Qwen2Model


ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "experiments/molecular_2d_gpu/models.json"
CUT, WIDTH, SLOTS, BATCH = 7, 3584, 6, 64


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**23), b""):
            h.update(chunk)
    return h.hexdigest()


def prefix(config_dir, weights_dir, spec):
    """Read the original embedding and blocks 0 through 6 from two verified shards."""
    names = ("config.json", "model.safetensors.index.json")
    sources = {name: config_dir / name for name in names}
    sources.update({f"model-{i:05d}-of-00004.safetensors": weights_dir /
                    f"model-{i:05d}-of-00004.safetensors" for i in (1, 2)})
    hashes = {name: digest(path) for name, path in sources.items()}
    if any(h != spec["files"][name] for name, h in hashes.items()):
        raise ValueError("Qwen 7B checkpoint digest mismatch")
    params = json.loads(sources[names[0]].read_bytes())
    if params["num_hidden_layers"] != spec["layers"] or params["hidden_size"] != WIDTH:
        raise ValueError("Wrong checkpoint dimensions")
    params.update(num_hidden_layers=CUT, attn_implementation="sdpa", use_cache=False)
    with init_empty_weights(include_buffers=False):
        model = Qwen2Model(Qwen2Config(**params))
    # Qwen2Model applies norm after the last layer. I5 took the raw layer output.
    model.norm = torch.nn.Identity()
    index = json.loads(sources[names[1]].read_bytes())["weight_map"]
    keys = {"model." + k: k for k in model.state_dict()}
    if len(keys) != 85 or model.config._attn_implementation != "sdpa":
        raise ValueError("Unexpected Qwen prefix")
    weights = {}
    for name in sorted({index[key] for key in keys}):
        with safe_open(sources[name], framework="pt", device="cpu") as shard:
            for key, local in keys.items():
                if index[key] == name:
                    weights[local] = shard.get_tensor(key)
    model.load_state_dict(weights, strict=True, assign=True)
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("Expected BF16 parameters")
    return model.eval().to("mps"), hashes


@torch.inference_mode()
def extract(config_dir, weights_dir, inputs, output):
    if output.suffix != ".npz" or output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Choose a fresh .npz output and matching .json sidecar")
    if version("transformers") != "4.57.6" or not torch.backends.mps.is_available():
        raise RuntimeError("Use Transformers 4.57.6 and MPS")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    spec = json.loads(MODELS.read_bytes())["7"]
    with np.load(inputs) as data:
        prompts, start = data["prompts"], int(data["start"].item())
    if (prompts.dtype != np.int64 or prompts.ndim != 2 or not len(prompts)
            or start < 0 or start + SLOTS > prompts.shape[1]):
        raise ValueError("Expected integer I5 prompts with six subject positions")
    model, hashes = prefix(config_dir, weights_dir, spec)
    states = np.empty((len(prompts), SLOTS, WIDTH), dtype=np.float32)
    for i in range(0, len(prompts), BATCH):
        tokens = torch.as_tensor(prompts[i:i+BATCH], device="mps")
        result = model(input_ids=tokens, use_cache=False, return_dict=True).last_hidden_state
        if result.dtype != torch.bfloat16:
            raise ValueError("Expected BF16 output")
        states[i:i+BATCH] = result[:, start:start+SLOTS].float().cpu().numpy()
    if not np.isfinite(states).all():
        raise ValueError("Nonfinite recipient state")
    with output.open("xb") as stream:
        np.savez_compressed(stream, states=states)
    receipt = dict(tier="PRELIMINARY / EXPLORATORY", commit=commit, repo=spec["repo"],
                   revision=spec["revision"], cut=CUT, slots=SLOTS, start=start, shape=states.shape,
                   device="mps", precision="BF16", stored="float32", batch=BATCH,
                   attention="sdpa", final_norm=False, checkpoint=hashes,
                   input_sha256=digest(inputs), output_sha256=digest(output),
                   python=platform.python_version(), macos=platform.mac_ver()[0],
                   versions={k: version(k) for k in
                             ("numpy", "torch", "transformers", "accelerate", "safetensors")})
    with output.with_suffix(".json").open("x") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=1, allow_nan=False)
        stream.write("\n")
    print(states.shape, receipt["output_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config_dir", "weights_dir", "inputs", "output"):
        parser.add_argument(arg, type=Path)
    extract(**vars(parser.parse_args()))
