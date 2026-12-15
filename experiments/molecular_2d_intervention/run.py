"""M2D-I1 single-state causal intervention, with per-token teacher-forced receipts."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from . import maps
from .prepare import (HERE, HOST, MODELS, RESULTS, TARGETS, TIER, clean, completion,
                      digest, inputs, prompt, save)
from .recipient import Recipient, padded

ARMS=("live","fixed","fp","shuffle","random_donor","zeronn","random","name",
      "centroid","native","unpatched","named")


def archive(path,**arrays):
    with path.open("xb") as f:
        np.savez_compressed(f,**arrays)


def likelihood(model,h,prefix,answers):
    # Gather the state immediately before every scored token. No EOS.
    lengths=np.array(list(map(len,answers)),np.int32)
    row,col=np.where(np.arange(max(lengths))[None,:]<lengths[:,None])
    pos=prefix[row]-1+col
    logits=model.head(h[mx.array(row.astype(np.int32)),mx.array(pos.astype(np.int32))])
    y=mx.array(np.concatenate(answers).astype(np.int32))
    lp=logits[mx.arange(len(y)),y]-mx.logsumexp(logits,axis=-1)
    best=mx.argmax(logits[mx.array(np.flatnonzero(col==0).astype(np.int32))],axis=-1)
    mx.eval(lp,best)
    if not np.isfinite(np.asarray(lp)).all():
        raise ValueError("Non-finite conditional score")
    return row,col,np.asarray(lp),np.asarray(best)


def evaluate(model,host,named,answers,patches):
    # Each quartet has donor-major, answer-minor order AA AB BA BB.
    n=len(answers)//2
    lengths=np.array(list(map(len,answers))).reshape(n,2)
    width=lengths.max()
    ids=np.full((n*2,width),-1,np.int32)
    for dst,a in zip(ids,answers):
        dst[:len(a)]=a
    logp=np.zeros((len(ARMS),n,2,2,width),np.float32)
    greedy=np.empty((len(ARMS),n,2,2),np.int32)
    order=np.argsort(lengths.max(1),kind="stable")
    for start in range(0,n,10):
        ix=order[start:start+10]
        donors=np.repeat(ix[:,None]*2+[0,1],2,axis=1).ravel()
        targets=(ix[:,None]*2+[0,1,0,1]).ravel()
        a=[answers[i] for i in targets]
        seqs,lens=padded([host+v[:-1] for v in a])
        z,mask=model.lower(seqs)
        mx.eval(z)
        for arm_i,arm in enumerate(ARMS):
            prefix=np.full_like(lens,len(host))
            if arm=="named":
                seqs,_=padded([named[i]+v[:-1] for i,v in zip(donors,a)])
                prefix=np.array([len(named[i]) for i in donors])
                h=model.upper(*model.lower(seqs))
            elif arm=="unpatched":
                h=model.upper(z,mask)
            else:
                patch=np.repeat(patches[arm][ix].reshape(len(ix)*2,-1),2,axis=0)
                h=model.upper(z,mask,len(host)-1,mx.array(patch))
            row,col,lp,best=likelihood(model,h,prefix,a)
            logp[arm_i,ix[row//4],(row%4)//2,row%2,col]=lp
            greedy[arm_i,ix]=best.reshape(-1,2,2)
    if not np.array_equal(greedy[:,:,:,0],greedy[:,:,:,1]):
        raise ValueError("First prediction depends on answer suffix")
    for arm in ("centroid","unpatched"):
        v=logp[ARMS.index(arm)]
        if not np.array_equal(v[:,0],v[:,1]):
            raise ValueError("Identical donors disagree")
    return dict(arms=np.array(ARMS),ids=ids.reshape(n,2,width),lengths=lengths,
                token_logp=logp,greedy_first=greedy[:,:,:,0])


def main(tag,path,base,out):
    stamp=clean()
    panel=RESULTS/"panel"
    source=RESULTS/"physical"
    for folder in (panel,source):
        verify(folder)
    chosen=json.loads((panel/"selection.json").read_bytes())
    physical=np.load(source/"molecules.npz")
    items,phrases=inputs()
    names=[r["subject"] for r in items]
    ids=[p[k] for p in chosen["pairs"] for k in ("i","j")]
    if not np.array_equal(physical["ids"],np.arange(len(names))):
        raise ValueError("Physical row order")
    model=Recipient(path,tag)
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,model=tag,weights=MODELS[tag],
         protocol=digest(HERE/"PROTOCOL.md"),panel=digest(panel/"manifest.json"),
         physical=digest(source/"manifest.json"),parity=model.check(),
         versions={k:version(k) for k in ("numpy","scipy","mlx","mlx-lm","tokenizers")}))
    words=maps.language(base)
    archive(out/"controls.npz",**maps.controls(chosen))
    if tag=="smol":
        archive(out/"words.npz",**words)
    checks={}
    for task in TARGETS:
        print(tag,task,"extract",flush=True)
        prompts=[prompt(s,task) for s in names]
        enc=model.encode
        seqs=list(map(enc,prompts))
        states=model.extract(seqs)
        archive(out/(task+"_states.npz"),states=states)
        print(tag,task,"project",flush=True)
        patches=maps.project(chosen,physical,words,states)
        checks[task]={k:hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                      for k,v in patches.items()}
        context=prompt(HOST,task)
        answers=[completion(enc,context,phrases[i][0] if task=="mechanism" else names[i])
                 for i in ids]
        named=[seqs[i] for i in ids]
        for i,j in enumerate(ids):
            for k in (i//2*2,i//2*2+1):
                text=phrases[ids[k]][0] if task=="mechanism" else names[ids[k]]
                if completion(enc,prompts[j],text)!=answers[k]:
                    raise ValueError("Answer boundary differs on named prompt")
        print(tag,task,"intervene",flush=True)
        data=evaluate(model,enc(context),named,answers,patches)
        archive(out/(task+".npz"),**data)
        mx.clear_cache()
    save(out/"patches.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
                                 patches=checks))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})
    print(tag,"complete",flush=True)


if __name__=="__main__":
    main(sys.argv[1],*map(Path,sys.argv[2:]))
