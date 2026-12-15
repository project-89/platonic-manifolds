"""Extract only new phrase states on Metal, streaming both pinned shards through RAM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import struct
import subprocess

import numpy as np
import torch

from experiments.molecular_2d_properties import qwen as q

RESULTS = q.ROOT/"results"
TEXT = RESULTS/"molecular_2d_hydration_language/texts.json"
PREVIOUS = (("molecular_2d_hydration","panel/texts.json"),
            ("molecular_2d_hydration_matched","texts.json"))


def clean():
    def git(*cmd):
        return subprocess.check_output(["git",*cmd],cwd=q.ROOT,text=True).strip()
    if git("status","--porcelain"):
        raise RuntimeError("Requires a clean checkout")
    return git("rev-parse","HEAD")


def shard(name):
    """Hash the entire response before using the safetensors header or any data."""
    url = f'https://huggingface.co/{q.SPEC["repo"]}/resolve/{q.SPEC["revision"]}/{name}'
    for suffix in ("","?download=true"):
        buf = bytearray()
        h = sha256()
        with subprocess.Popen(["curl","-fsSL","--connect-timeout","30","--speed-limit","1024",
                               "--speed-time","60",url+suffix],stdout=subprocess.PIPE) as proc:
            while chunk := proc.stdout.read(4*1024*1024):
                h.update(chunk)
                buf.extend(chunk)
        if proc.returncode==0 and h.hexdigest()==q.SPEC["files"][name]:
            print("Verified",name,len(buf),flush=True)
            return buf
    raise ValueError("Incomplete or unverified Qwen shard "+name)


def model_prefix(config):
    pins = {name:q.digest(config/name) for name in
            ("tokenizer.json","config.json","model.safetensors.index.json")}
    if any(q.SPEC["files"][k]!=v for k,v in pins.items()):
        raise ValueError("Checkpoint metadata changed")
    params = json.loads((config/"config.json").read_bytes())
    if params["num_hidden_layers"]!=q.SPEC["layers"] or params["hidden_size"]!=q.WIDTH:
        raise ValueError("Qwen architecture changed")
    params.update(num_hidden_layers=q.CUT,attn_implementation="sdpa",use_cache=False)
    with q.init_empty_weights(include_buffers=False):
        model = q.Qwen2Model(q.Qwen2Config(**params))
    model.norm = torch.nn.Identity()
    index = json.loads((config/"model.safetensors.index.json").read_bytes())["weight_map"]
    names = {"model."+name:name for name in model.state_dict()}
    if (len(names)!=85 or model.config._attn_implementation!="sdpa"
            or {k for k in names if index[k]==q.SECOND}!=q.KEYS):
        raise ValueError("Block-seven parameter set changed")
    weights = {}
    shards = (q.FIRST,q.SECOND)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for filename,buf in zip(shards,pool.map(shard,shards)):
            pins[filename] = q.SPEC["files"][filename]
            size, = struct.unpack_from("<Q",buf)
            header = json.loads(buf[8:8+size])
            for key,local in names.items():
                if index[key]!=filename:
                    continue
                info = header[key]
                a,b = info["data_offsets"]
                if info["dtype"]!="BF16":
                    raise ValueError("Expected BF16")
                tensor = torch.frombuffer(buf,dtype=torch.bfloat16,offset=8+size+a,count=(b-a)//2)
                weights[local] = tensor.reshape(info["shape"])
    model.load_state_dict(weights,strict=True,assign=True)
    return model.eval().to("mps"),pins


@torch.inference_mode()
def extract(config,out):
    commit = clean()
    if version("transformers")!="4.57.6" or not torch.backends.mps.is_available():
        raise RuntimeError("Use Transformers 4.57.6 and MPS")
    if out.exists():
        raise FileExistsError("Use a new destination")
    start,seqs = q.prompts(config,json.loads(TEXT.read_bytes())["rows"])
    if len(seqs)!=20:
        raise ValueError("Expected twenty new phrases")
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
