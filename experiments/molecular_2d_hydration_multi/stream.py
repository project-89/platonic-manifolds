"""Capture frozen Qwen block-seven states for the I5L phrase table only."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import torch

from experiments.molecular_2d_hydration_language.stream import (
    PREVIOUS, RESULTS, q, clean, model_prefix)

TEXT = RESULTS/"molecular_2d_hydration_multi/texts.json"


@torch.inference_mode()
def extract(config,out):
    commit = clean()
    if version("transformers")!="4.57.6" or not torch.backends.mps.is_available():
        raise RuntimeError("Use Transformers 4.57.6 and MPS")
    if out.exists():
        raise FileExistsError("Use a new destination")
    start,seqs = q.prompts(config,json.loads(TEXT.read_bytes())["rows"])
    if len(seqs)!=54:
        raise ValueError("Expected 54 joint phrases")
    model,pins = model_prefix(config)
    verified = {}
    for name,path in PREVIOUS:
        src = RESULTS/name
        meta = json.loads((src/"qwen.json").read_bytes())
        old = src/"qwen.npz"
        if (q.digest(old)!=meta["output_sha256"] or q.digest(src/path)!=meta["panel"]
                or pins!=meta["checkpoint"]):
            raise ValueError("Original phrase receipt changed")
        offset,batch = q.prompts(config,json.loads((src/path).read_bytes())["rows"])
        with np.load(old) as archive:
            np.testing.assert_array_equal(q.pool(model,batch,offset),archive["states"])
        verified[name] = q.digest(old)
    states = q.pool(model,seqs,start)
    np.testing.assert_array_equal(q.pool(model,seqs,start),states)
    lengths = np.array(list(map(len,seqs)),dtype=np.int64)
    out.mkdir()
    dest = out/"qwen.npz"
    np.savez_compressed(dest,states=states,lengths=lengths-start,offsets=np.r_[0,lengths.cumsum()],
                        tokens=np.concatenate(seqs).astype(np.int64))
    meta = dict(tier="PRELIMINARY / EXPLORATORY",commit=commit,repo=q.SPEC["repo"],
                revision=q.SPEC["revision"],cut=q.CUT,final_norm=False,attention="sdpa",
                prefix=q.PREFIX,start=start,pooling="float32 mean of post-prefix token states",
                precision="BF16",stored="float32",shape=states.shape,batch=q.BATCH,device="mps",
                checkpoint=pins,panel=q.digest(TEXT),input_sha256=q.digest(TEXT),
                output_sha256=q.digest(dest),verified_previous=verified,identical_passes=2,
                python=platform.python_version(),macos=platform.mac_ver()[0],
                versions={k:version(k) for k in ("accelerate","numpy","safetensors",
                                                 "tokenizers","torch","transformers")})
    (out/"qwen.json").write_text(json.dumps(meta,sort_keys=True,indent=1,allow_nan=False)+"\n")
    print(states.shape,meta["output_sha256"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("out",type=Path)
    extract(**vars(parser.parse_args()))
