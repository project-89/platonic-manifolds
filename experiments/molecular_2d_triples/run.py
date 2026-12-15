"""M2D-I4. Every patch faces all three answers in a single scoring table."""
from importlib.metadata import version
import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np

from experiments.molecular_2d_intervention.recipient import Recipient, padded
from experiments.molecular_2d_intervention.run import archive, likelihood
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_names.maps import controls, SEED
from experiments.molecular_2d_sites.panel import MODELS, completion, cut, layout, prompt, span
from experiments.molecular_2d_sites.run import extract, replace
from .analysis import load_panel, subset, summarize
from .maps import geometry, project
from .panel import ORDER, TIER, HERE, RESULTS, clean, digest, save


def evaluate(model, host, named, answers, patches, triples, lo, hi):
    """Batches of complete 3 × 3 tables. Keep row 0 fixed for both comparisons."""
    n = len(triples)
    arms = [*patches, "unpatched", "named"]
    lengths = np.array(list(map(len,answers))).reshape(n,3)
    width = int(lengths.max())
    tokens = np.full((3*n,width),-1,np.int32)
    for dst,answer in zip(tokens,answers,strict=True):
        dst[:len(answer)] = answer
    lp = np.zeros((len(arms),n,3,3,width),np.float32)
    first = np.empty(lp.shape[:-1],np.int32)
    for step in range(0,n,4):
        ix = np.arange(step,min(n,step+4))
        donors = np.repeat(np.arange(3*step,3*(step+len(ix))),3)
        targets = (3*ix[:,None]+np.tile(np.arange(3),3)).ravel()
        a = [answers[i] for i in targets]
        ids,_ = padded([host+ans[:-1] for ans in a])
        z,mask = model.lower(ids)
        mx.eval(z)
        for k,arm in enumerate(arms):
            if arm == "named":
                full,_ = padded([named[i]+ans[:-1] for i,ans in zip(donors,a,strict=True)])
                h = model.upper(*model.lower(full))
            elif arm == "unpatched":
                h = model.upper(z,mask)
            else:
                patch = patches[arm].reshape(3*n,hi-lo,-1)[donors]
                h = model.upper(replace(z,lo,hi,mx.array(patch)),mask)
            row,col,logp,best = likelihood(model,h,np.full(len(a),len(host)),a)
            lp[k,ix[row//9],(row%9)//3,row%3,col] = logp
            first[k,ix] = best.reshape(-1,3,3)
    if np.any(first != first[..., :1]):
        raise ValueError("Future token dependence")
    for arm in ("shared","unpatched"):
        scores = lp[arms.index(arm)]
        if np.any(scores != scores[:,:1]):
            raise ValueError("Inconsistent shared rows")
    return dict(arms=np.array(arms),triples=triples,ids=tokens.reshape(n,3,width),
                lengths=lengths,token_logp=lp,greedy_first=first[...,0])


def run_model(model,tag,panel,features,out):
    names = [r["subject"] for r in panel["rows"]]
    ids = np.arange(len(names))
    host,seqs,lengths,start = layout(model.encode,names,"name")
    if not np.array_equal(lengths,[r["lengths"][ORDER.index(tag)] for r in panel["rows"]]):
        raise ValueError("Changed token counts")
    lo,hi = span(start,len(host),"span")
    states = extract(model,seqs,ids,lo,hi)
    patches,mu = project(tag,panel,features,states)
    triples = ids.reshape(-1,3)
    archive(out/(tag+"_state.npz"), triples=triples,states=states,**geometry(patches,mu))
    for task in ("name","mechanism"):
        print(tag,task,flush=True)
        ix = subset(panel,task)
        host,contexts,_,start2 = layout(model.encode,names,task)
        if start != start2 or [x[:hi] for x in contexts] != [x[:hi] for x in seqs]:
            raise ValueError("Changed prefix")
        flat = triples[ix].ravel()
        named = [contexts[i] for i in flat]
        answers = [completion(model.encode,prompt("unknown",task),
                              names[i] if task=="name" else panel["rows"][i]["mechanism"])
                   for i in flat]
        if any(answers[k] in answers[k+1:k+3] for k in range(0,len(flat),3)):
            raise ValueError("Duplicate focal answer")
        data = evaluate(model,host,named,answers,{k:v[ix] for k,v in patches.items()},triples[ix],lo,hi)
        archive(out/(tag+"_"+task+".npz"),**data,host=np.array(host),named=np.array(named),
                start=np.array(start))
        mx.clear_cache()


def main(out,paths):
    stamp = clean()
    panel = load_panel()
    folder = RESULTS/"features"
    verify(folder)
    pin = digest(RESULTS/"panel/panel.json")
    if json.loads((folder/"lock.json").read_text())["panel"] != pin:
        raise ValueError("Wrong donor features")
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,models=MODELS,panel=pin,
         features=digest(folder/"manifest.json"),protocol=digest(HERE/"PROTOCOL.md"),
         seeds=dict(shuffle=SEED,donor=SEED+10,bootstrap=891584),
         versions={k:version(k) for k in ("numpy","scipy","mlx","mlx-lm","tokenizers")}))
    archive(out/"controls.npz",**controls(len(panel["triples"]),3))
    features = dict(np.load(folder/"features.npz"))
    for tag,path in zip(ORDER,paths,strict=True):
        print("load",tag,flush=True)
        model = Recipient(path,tag)
        model.cut = cut(tag,"early")
        save(out/(tag+"_parity.json"),model.check())
        run_model(model,tag,panel,features,out)
        del model
        mx.clear_cache()
    save(out/"summary.json",summarize(out))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})
    print("complete",flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
