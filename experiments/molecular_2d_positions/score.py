"""L8 positional assignment. No target molecule or test description fits the rotation."""
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

from experiments.molecular_2d_minimal_pairs.score import (ARMS, N_PERM, TOL, VIEWS, L6, OLD, SOURCES,
    assignment, credit, differences, encode, physical_chart, rotate, rows, sentence_checks, table,
    tag, text_chart, unit)
from .panel import (GROUPS, SITE, TIER, WORDS, POSITIONS, clean, digest, save, seal, verify)
from .structure import layout, replay, HERE

SOURCES_TEXT = ("prose","systematic")
OUTPUTS = ("words","digits")
AXES = 32
SEED = 891811
EDITS = ("original","mask",*GROUPS)


def probes():
    strings,look = [],{}
    def add(s):
        strings.append(s)
        return len(strings)-1
    for style in OUTPUTS:
        site = {j:f"the {WORDS[j]} position" if style=="words" else f"position {j}" for j in POSITIONS}
        ids = {name:add(f"The halogen is present at {name}.") for name in site.values()}
        for g in GROUPS:
            a,b = (site[int(k)] for k in g.split("-"))
            bundle = []
            for pos,neg in ((a,b),(b,a)):
                clauses = ("present at "+pos,"absent from "+neg)
                for order in (clauses,clauses[::-1]):
                    full = "The halogen is "+" and ".join(order)+"."
                    roles = {s.split()[0]:" ".join(s.split()[2:]) for s in order}
                    first,second = [ids[" ".join(s.split()[2:])] for s in order]
                    bundle.append([add(full),ids[roles["present"]],ids[roles["absent"]],first,second])
            look[style,g] = np.array(bundle)
    return strings,look


def references(refs,source,edit):
    move = {k:k for k in POSITIONS}
    if edit in GROUPS:
        a,b = map(int,edit.split("-"))
        move[a],move[b] = b,a
    strings = []
    for r in refs:
        j = r["position"]
        if source=="systematic":
            text = r["name"]
            site = SITE.search(text)
            assert int(site[1])==j
            label = str(move[j]) if edit!="mask" else ""
            text = text[:site.start(1)]+label+text[site.end(1):]
        else:
            text = r["prose"]
            role = " is "+WORDS[j]+" to "
            assert text.count(role)==1
            label = WORDS[move[j]] if edit!="mask" else "relative"
            text = text.replace(role," is "+label+" to ")
        strings.append(text)
    return strings


def shuffled(rng,element):
    ix = np.arange(len(element))
    for v in np.unique(element):
        group = np.flatnonzero(element==v)
        ix[group] = rng.permutation(group)
    return ix


def null(train,ref,query,axes,group,element):
    rng = np.random.default_rng(SEED+1)
    trials = np.empty((N_PERM,len(group)),dtype=np.uint8)
    for i in range(N_PERM):
        rot,_ = rotate(train,ref[shuffled(rng,element)])
        delta = assignment(query@rot,axes,group)
        trials[i] = 2*credit(delta.sum(1))
    return trials


def evaluate(mat,ids,banks,key,look,size,physical,context,shuffle_index,task):
    source,edit,domain = task
    group,element = context
    train,query,fixed = physical
    if domain=="counts":
        y = rows(mat.toarray())
    else:
        with np.load(banks/(key+".npz")) as bank:
            pos = np.searchsorted(bank["ids"],ids)
            np.testing.assert_array_equal(bank["ids"][pos],ids)
            y = rows(mat@table(bank["code"][pos],4096))
    a,b,n,r = text_chart(y[:size],y[size:],AXES)
    assert r>=AXES and np.min(n)>1e-14 and np.isfinite(y).all()
    ref = unit(a)
    vectors = differences(b/n,look)
    rot,_ = rotate(train,ref)
    sham,_ = rotate(train,ref[shuffle_index])
    preds = (query@rot,fixed@rot,query@sham)
    payload = {}
    for style in OUTPUTS:
        for j,name in enumerate(("role","pooled","reversed_pool")):
            axes = np.stack([vectors[style,g][j] for g in GROUPS])
            scores = np.stack([assignment(q,axes,group) for q in preds])
            assert np.isfinite(scores).all()
            payload[style+"_"+name] = scores
            if (source,edit,domain,style,j)==("prose","original","chemistry","words",0):
                payload["null_twice_credit"] = null(train,ref,query,axes,group,element)
    return payload


def main(panel,direct,banks,l4,tok,out):
    stamp = clean()
    gate = replay(direct)
    prior = json.loads((direct/"lock.json").read_bytes())
    assert prior["panel"]==digest(panel/"manifest.json") and prior["protocol"]==digest(HERE/"PROTOCOL.md")
    if not gate["eligible"]:
        raise ValueError("Structural gate failed. Stop here.")
    for root,pin in ((banks,L6/"banks"),(l4,OLD/"banks")):
        assert digest(root/"manifest.json")==digest(pin/"manifest.json")
        verify(root)
    assert digest(tok)==SOURCES["gpt2_tokenizer.json"]
    refs,pairs,groups,test,_ = layout(panel)
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,protocol=prior["protocol"],panel=prior["panel"],
        direct=digest(direct/"manifest.json"),banks=digest(banks/"manifest.json"),
        l4=digest(l4/"manifest.json"),tokenizer=digest(tok),arms=ARMS,views=VIEWS,
        groups=GROUPS,edits=EDITS,outputs=OUTPUTS,sources=SOURCES_TEXT,seed=SEED,
        n_perm=N_PERM,tolerance=TOL,axes=AXES,python=platform.python_version(),
        numpy=np.__version__,scipy=scipy.__version__))
    size = len(refs)
    element = np.array([r["element"] for r in refs])
    order = shuffled(np.random.default_rng(SEED),element)
    assert np.array_equal(element[order],element)
    q = size+(2*test[:,None]+[0,1]).ravel()
    with np.load(panel/"physical.npz") as z:
        physical = physical_chart(z["live"][:size],z["live"][q],z["fixed"][q],AXES)
    strings,look = probes()
    details = {}
    for source in SOURCES_TEXT:
        for edit in EDITS:
            start = time.monotonic()
            text = references(refs,source,edit)
            assert len(text)==size
            mat,ids,stats = encode(text+strings,tok,l4,banks)
            token_ids = sentence_checks(strings,look,tok,ids)
            result = {}
            for rep,d in ARMS:
                if edit!="original" and d not in ("chemistry","counts"):
                    continue
                key = tag(rep,d)
                values = evaluate(mat,ids,banks,key,look,size,physical,(groups[test],element),
                                  order,(source,edit,d))
                result.update({key+"/"+k:v for k,v in values.items()})
            label = source+"_"+edit
            details[label] = stats
            np.savez_compressed(out/(label+".npz"),**result)
            print(label,round(time.monotonic()-start,1),flush=True)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         probes=strings,token_ids=token_ids,coverage=details,test=test.tolist()))
    seal(out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
