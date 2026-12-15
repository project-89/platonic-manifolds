"""Frozen Qwen2.5-7B block-seven mean states of anonymous property text."""
import argparse
from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import Qwen2Config, Qwen2Model

from experiments.molecular_2d_contrasts.qwen import CUT, WIDTH, digest
from .getweights import FIRST, SECOND, SUBSET, KEYS, ROOT, SPEC

PREFIX = "Properties:"
BATCH = 32


def prompts(config_dir, rows):
    """Tokenize the text field alone in panel order. No padding and no suffix."""
    path = config_dir/"tokenizer.json"
    if digest(path) != SPEC["files"][path.name]:
        raise ValueError("Qwen tokenizer pin")
    tok = Tokenizer.from_file(str(path))
    prefix = tok.encode(PREFIX, add_special_tokens=False).ids
    seqs = []
    for row in rows:
        text = row["text"]
        ids = tok.encode(PREFIX+" "+text, add_special_tokens=False).ids
        if not text.strip() or ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError("Empty description or changed prefix boundary")
        seqs.append(ids)
    return len(prefix), seqs


def model_prefix(config_dir, weights_dir):
    """Same embedding and blocks 0–6 as I5E, with only the necessary shard-2 tensors."""
    paths = {name:config_dir/name for name in
             ("tokenizer.json","config.json","model.safetensors.index.json")}
    paths[FIRST] = weights_dir/FIRST
    slim = weights_dir/SUBSET
    subset = json.loads(slim.with_suffix(".json").read_bytes())
    pins = {k:digest(p) for k,p in paths.items()}
    pins[SECOND] = subset["source_sha256"]
    if (any(SPEC["files"][k] != h for k,h in pins.items())
            or subset["revision"] != SPEC["revision"] or subset["source"] != SECOND
            or subset["sha256"] != "ef55f6adba4af3592d919e9f859137e9963a7c30d8fd597be0f56291c488cd48"
            or subset["subset"] != SUBSET or subset["sha256"] != digest(slim)):
        raise ValueError("Qwen checkpoint pin")
    params = json.loads(paths["config.json"].read_bytes())
    if params["num_hidden_layers"] != SPEC["layers"] or params["hidden_size"] != WIDTH:
        raise ValueError("Qwen architecture changed")
    params.update(num_hidden_layers=CUT, attn_implementation="sdpa", use_cache=False)
    with init_empty_weights(include_buffers=False):
        model = Qwen2Model(Qwen2Config(**params))
    model.norm = torch.nn.Identity()
    index = json.loads(paths["model.safetensors.index.json"].read_bytes())["weight_map"]
    keys = {"model."+name:name for name in model.state_dict()}
    if (len(keys) != 85 or model.config._attn_implementation != "sdpa"
            or {k for k in keys if index[k]==SECOND} != KEYS):
        raise ValueError("Block-seven parameter set changed")
    weights = {}
    for name, path in ((FIRST, paths[FIRST]),(SECOND, slim)):
        with safe_open(path, framework="pt", device="cpu") as file:
            for k, local in keys.items():
                if index[k]==name:
                    weights[local] = file.get_tensor(k)
    model.load_state_dict(weights, strict=True, assign=True)
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("Expected BF16 weights")
    return model.eval().to("mps"), pins, subset


def pool(model, seqs, start, device="mps"):
    """Each distinct prompt gets one causal pass. Combine only property positions."""
    buckets = defaultdict(dict)
    for i, ids in enumerate(seqs):
        buckets[len(ids)].setdefault(tuple(ids), []).append(i)
    states = np.empty((len(seqs),WIDTH),dtype=np.float32)
    for length in sorted(buckets):
        group = buckets[length]
        keys = list(group)
        for j in range(0,len(keys),BATCH):
            batch = keys[j:j+BATCH]
            # Keep the batch shape independent of the final bucket occupancy.
            rows = batch + [batch[-1]]*(BATCH-len(batch))
            tokens = torch.as_tensor(rows,device=device,dtype=torch.long)
            h = model(input_ids=tokens, use_cache=False, return_dict=True).last_hidden_state
            if h.dtype != torch.bfloat16:
                raise ValueError("Expected BF16 activations")
            pooled = h[:len(batch),start:].cpu().float().numpy().mean(1,dtype=np.float32)
            for key, row in zip(batch,pooled):
                states[group[key]] = row
    if not np.isfinite(states).all():
        raise ValueError("Nonfinite Qwen states")
    return states


@torch.inference_mode()
def extract(config_dir, weights_dir, panel, output):
    if output.suffix != ".npz" or output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Choose a fresh .npz and matching .json sidecar")
    if version("transformers")!="4.57.6" or not torch.backends.mps.is_available():
        raise RuntimeError("Use Transformers 4.57.6 and MPS")
    commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    panel_sha = digest(panel)
    start, seqs = prompts(config_dir,json.loads(panel.read_bytes())["rows"])
    model, pins, subset = model_prefix(config_dir,weights_dir)
    states = pool(model,seqs,start)
    lengths = np.array(list(map(len,seqs)),dtype=np.int64)
    offsets = np.r_[0,lengths.cumsum()]
    tokens = np.concatenate(seqs).astype(np.int64)
    with output.open("xb") as f:
        np.savez_compressed(f,states=states,lengths=lengths-start,offsets=offsets,tokens=tokens)
    receipt = dict(tier="PRELIMINARY / EXPLORATORY",commit=commit,repo=SPEC["repo"],
                   revision=SPEC["revision"],cut=CUT,final_norm=False,attention="sdpa",
                   prefix=PREFIX,start=start,pooling="float32 mean of post-prefix token states",
                   precision="BF16",stored="float32",shape=states.shape,batch=BATCH,
                   device="mps",checkpoint=pins,subset=subset,panel=panel_sha,
                   input_sha256=panel_sha,output_sha256=digest(output),
                   python=platform.python_version(),macos=platform.mac_ver()[0],
                   versions={k:version(k) for k in ("accelerate","numpy","safetensors",
                                                  "tokenizers","torch","transformers")})
    with output.with_suffix(".json").open("x") as f:
        json.dump(receipt,f,sort_keys=True,indent=1,allow_nan=False)
        f.write("\n")
    print(states.shape,receipt["output_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("config_dir","weights_dir","panel","output"):
        cli.add_argument(arg,type=Path)
    extract(**vars(cli.parse_args()))
