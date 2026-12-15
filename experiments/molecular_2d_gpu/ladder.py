"""One exact Qwen2.5 base checkpoint per process. No remote code or fitting to test names."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

if __package__:
    from experiments.molecular_2d_intervention.maps import _chart
    from experiments.molecular_2d_matrix.views import unit,rotate
    from experiments.molecular_2d_triples.maps import geometry
else:
    from numerics import _chart,unit,rotate,geometry

HERE = Path(__file__).resolve().parent


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**23),b""):
            h.update(chunk)
    return h.hexdigest()


def save(path,record):
    with path.open("x") as f:
        json.dump(record,f,sort_keys=True,indent=1,allow_nan=False)
        f.write("\n")


def project(data,ref,states):
    """The only model-dependent fit is to the 768 training residuals."""
    target = ref.reshape(len(ref),-1)
    y,mu,basis = _chart(target)
    radius = np.linalg.norm(target-mu,axis=1).mean()
    shape = (21,3,*states.shape[1:])
    out = {}

    def decode(pred):
        return (mu+radius*(pred@basis.T)).reshape(shape).astype(np.float32)

    for arm in ("live","zeronn","random","fixed","fp","spelling"):
        x,q = data[arm+"_x"],data[arm+"_q"]
        rotation = rotate(x,y)[0]
        out[arm] = decode(q@rotation)
        if arm=="spelling":
            continue
        out[arm+"_shuffle"] = decode(q@rotate(x,y[data["shuffle"]])[0])
        out[arm+"_donor"] = out[arm].reshape(states.shape)[data["donor"]]
        if arm=="zeronn":
            out["name"] = decode(data["name_q"]@rotation)
    out["native"] = states.reshape(shape)
    out["oracle"] = decode(unit((states.reshape(len(states),-1)-mu)@basis))
    out["shared"] = np.repeat(out["native"].mean(1,keepdims=True),3,axis=1)
    order = [k for k in out if k!="spelling"]+["spelling"]
    return {k:out[k] for k in order},mu


def checkpoint(spec,local,device):
    import torch
    from transformers import Qwen2ForCausalLM
    if device=="cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requires a BF16 CUDA device")
        free,_ = torch.cuda.mem_get_info()
        if free < spec["weight_bytes"]+4*2**30:
            raise RuntimeError("Insufficient free GPU memory for BF16 weights plus 4 GiB reserve")
    if local is None:
        from huggingface_hub import snapshot_download
        local = Path(snapshot_download(spec["repo"],revision=spec["revision"],
                                       allow_patterns=list(spec["files"]),max_workers=4))
    for name,pin in spec["files"].items():
        if digest(local/name)!=pin:
            raise ValueError("Unexpected checkpoint file "+name)
    if {p.name for p in local.glob("*.safetensors")} != {f for f in spec["files"] if f.endswith(".safetensors")}:
        raise ValueError("Unexpected shards")
    kwargs = {"local_files_only":True,"use_safetensors":True,"attn_implementation":"sdpa"}
    if device=="cuda":
        kwargs["device_map"] = {"":0}
    # Transformers 4 uses torch_dtype. Transformers 5 uses dtype.
    kwargs["dtype" if int(version("transformers").split(".")[0])>=5 else "torch_dtype"] = torch.bfloat16
    model = Qwen2ForCausalLM.from_pretrained(str(local),**kwargs).eval()
    if device!="cuda":
        model.to(device)
    if (len(model.model.layers)!=spec["layers"] or model.config.hidden_size!=spec["hidden"]
            or any(p.device.type!=device or p.dtype!=torch.bfloat16 for p in model.parameters())):
        raise ValueError("Changed recipient size, precision or placement")
    return model


def forward(model,tokens,cut,lo,patch=None,capture=False):
    """Replace only the six subject positions immediately after the chosen block."""
    seen = []
    def after_block(module,args,output):
        h = output[0] if isinstance(output,tuple) else output
        if capture:
            seen.append(h[:,lo:lo+6].clone())
        if patch is not None:
            if patch.shape!=h[:,lo:lo+6].shape:
                raise ValueError("Patch shape")
            value = h.clone()
            value[:,lo:lo+6] = patch.to(h.dtype)
            return (value,*output[1:]) if isinstance(output,tuple) else value
    hook = model.model.layers[cut-1].register_forward_hook(after_block)
    try:
        h = model.model(input_ids=tokens,use_cache=False,return_dict=True).last_hidden_state
    finally:
        hook.remove()
    return h,seen[0] if capture else None


def parity(model,host,cut,lo):
    import torch
    tokens = torch.cat([host[None].repeat(2,1),host.new_tensor([[22,33],[44,55]])],1)
    h,native = forward(model,tokens,cut,lo,capture=True)
    unchanged,_ = forward(model,tokens,cut,lo,native)
    changed,_ = forward(model,tokens,cut,lo,torch.zeros_like(native))
    def error(a,b):
        return float((a.float()-b.float()).abs().max().item())
    reference = model(input_ids=tokens,use_cache=False,return_dict=True).logits
    check = dict(noop=error(h,unchanged),prefix=error(h[0,:len(host)],h[1,:len(host)]),
                 before=error(h[:,:lo],changed[:,:lo]),zero_change=error(h[:,lo:],changed[:,lo:]),
                 head=error(model.lm_head(h),reference))
    if max(check[k] for k in ("noop","prefix","before","head"))!=0 or check["zero_change"]<=0:
        raise ValueError(check)
    return check


def evaluate(model,data,device,cut,batch):
    import torch
    lo = int(data["start"])
    prompts = torch.as_tensor(data["prompts"],device=device)
    host = torch.as_tensor(data["host"],device=device)
    checks = parity(model,host,cut,lo)
    states = []
    for chunk in prompts.split(64):
        _,v = forward(model,chunk,cut,lo,capture=True)
        states.append(v.float().cpu().numpy())
    full = np.concatenate(states)
    patches,mu = project(data,full[:768],full[768:])
    geo = geometry(patches,mu)
    arms = [*patches,"unpatched","named"]
    lengths,targets = data["lengths"],data["ids"]
    # Complete tables, ordered by triple then patch then answer.
    n,width = len(lengths),targets.shape[-1]
    lp = np.zeros((len(arms),n,3,3,width),np.float32)
    first = np.zeros((len(arms),n,3,3),np.int32)
    for start in range(0,n,batch):
        end = min(start+batch,n)
        donors = np.repeat(np.arange(3*start,3*end),3)
        answers = np.tile(targets[start:end],(1,3,1)).reshape(-1,width)
        row,col = np.where(answers>=0)
        y = torch.as_tensor(answers[row,col],dtype=torch.long,device=device)
        suffix = torch.as_tensor(answers[:,:-1].clip(min=0),dtype=torch.long,device=device)
        ids = torch.cat([host.expand(len(donors),-1),suffix],1)
        named = torch.cat([prompts[768:][donors.tolist()],suffix],1)
        ii,jj = [torch.as_tensor(a,device=device) for a in (row,len(host)-1+col)]
        for k,arm in enumerate(arms):
            patch = None
            if arm in patches:
                v = patches[arm].reshape(3*n,6,-1)[donors]
                patch = torch.as_tensor(v,device=device)
            h,_ = forward(model,named if arm=="named" else ids,cut,lo,patch)
            # Project scored positions only. Large checkpoints have an untied head.
            logits = model.lm_head(h[ii,jj]).float()
            best = logits[torch.as_tensor(np.flatnonzero(col==0),device=device)].argmax(1)
            first[k,start:end] = best.cpu().numpy().reshape(-1,3,3)
            probs = logits.gather(1,y[:,None]).squeeze(1)-logits.logsumexp(-1)
            lp[k,start+row//9,(row%9)//3,row%3,col] = probs.cpu().numpy()
            del logits
        print("triples",end,"/",n,flush=True)
    for arm in ("shared","unpatched"):
        v = lp[arms.index(arm)]
        if np.any(v!=v[:,:1]):
            raise ValueError("Identical rows disagree")
    if np.any(first!=first[...,:1]) or not np.isfinite(lp).all() or not np.isfinite(geo["scores"]).all():
        raise ValueError("Prefix causality or finiteness")
    # No predicted states exist for unpatched and named decoder calls.
    return dict(arms=np.array(arms),scores=np.pad(geo["scores"],((0,2),(0,0),(0,0),(0,0))),
                cosines=geo["cosines"],states=full[768:],lengths=lengths,ids=targets,
                token_logp=lp,greedy_first=first[...,0]),checks


def main():
    import torch
    cli = argparse.ArgumentParser()
    cli.add_argument("size")
    cli.add_argument("out",type=Path)
    cli.add_argument("--local",type=Path)
    cli.add_argument("--device",choices=("cuda","mps","cpu"),default="cuda")
    cli.add_argument("--batch",type=int,default=4)
    opt = cli.parse_args()
    started = time.monotonic()
    lock = json.loads((HERE/"bundle.json").read_text())
    for name,pin in lock["files"].items():
        if digest(HERE/name)!=pin:
            raise ValueError("Changed bundle file "+name)
    spec = json.loads((HERE/"models.json").read_text())[opt.size]
    cut = (spec["layers"]+2)//4
    torch.manual_seed(891584)
    torch.set_grad_enabled(False)
    if opt.batch<1 or opt.batch>21:
        raise ValueError("Batch counts whole triples")
    opt.out.mkdir()
    print("Loading",spec["repo"],"block",cut,"device",opt.device,flush=True)
    model = checkpoint(spec,opt.local,opt.device)
    with torch.inference_mode():
        scores,checks = evaluate(model,dict(np.load(HERE/"inputs.npz")),opt.device,cut,opt.batch)
    np.savez_compressed(opt.out/"scores.npz",**scores)
    meta = dict(tier=lock["tier"],commit=lock["commit"],bundle_sha256=digest(HERE/"bundle.json"),
                size=opt.size,revision=spec["revision"],cut=cut,device=opt.device,precision="BF16",
                batch=opt.batch,checks=checks,seconds=time.monotonic()-started,
                rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024),
                versions={k:version(k) for k in ("numpy","scipy","torch","transformers","safetensors")},
                scores_sha256=digest(opt.out/"scores.npz"))
    if opt.device=="cuda":
        meta.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                    allocated_bytes=torch.cuda.max_memory_allocated())
    save(opt.out/"run.json",meta)
    print("complete",opt.size,meta["scores_sha256"],flush=True)


if __name__=="__main__":
    main()
