"""Post hoc. Edit only the systematic-name references. Preserve all individual scores."""
import json
from pathlib import Path
import re
import sys

import numpy as np

from .panel import GROUPS,TIER
from .score import (HERE,REFS,assignment,credit,differences,layout,physical_chart,
                    probes,rotate,rows,table,text_chart,unit,encode,sentence_checks,verify,
                    save,clean,digest,SOURCES)
from .analyze import samples,estimate,compare

WORDS = ("fluoro","chloro","bromo")
STEMS = re.compile("|".join(WORDS))
MAPS = ("100a_chemistry","100b_chemistry","100_counts")
RAW = "0d262b8040845862832fc73cafc029951fe3f37b37007c4a665623dda16f9629"


def treatments():
    yield "original",WORDS
    for word in WORDS:
        yield "all_"+word,(word,)*3
    for k,(a,b) in zip(GROUPS,((0,1),(0,2),(1,2)),strict=True):
        names = list(WORDS)
        names[a],names[b] = names[b],names[a]
        yield "swap_"+k,tuple(names)


def rewrite(texts,to):
    rep = dict(zip(WORDS,to,strict=True))
    return [STEMS.sub(lambda m:rep[m[0]],s) for s in texts]


def projected(pairs,group,test,live,fixed,ref):
    # Training PCA is independent of both diagnostic calibration pairs and test pairs.
    train,x,_ = physical_chart(ref,live,fixed,128)
    dx = x[::2].astype(float)-x[1::2].astype(float)
    fit = np.array([r["split"]=="calibration" for r in pairs])
    basis = np.array([dx[fit&(group==g)].mean(0) for g in range(3)])
    use = (2*test[:,None]+[0,1]).ravel()
    return train,x[use],dx[test]@basis.T


def simulate(panel,banks,old,l4,tok,raw,out):
    stamp = clean()
    assert digest(raw/"manifest.json")==RAW
    verify(raw)
    lock = json.loads((raw/"lock.json").read_text())
    for src,k in ((panel,"panel"),(banks,"banks"),(old,"old"),(l4,"l4")):
        verify(src)
        assert digest(src/"manifest.json")==lock[k]
    assert digest(tok)==SOURCES["gpt2_tokenizer.json"]
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,post_hoc=True,commit=stamp,protocol=digest(HERE/"WORDING.md"),
         raw=RAW,treatments=dict(treatments()),maps=MAPS))
    pairs = json.loads((panel/"pairs.json").read_text())
    test,group = layout(pairs)
    results = dict(group=group[test])
    with np.load(panel/"physical.npz") as z,np.load(old/"physical.npz") as charts:
        live,fixed = z["live"],z["fixed"]
        for ref in REFS:
            train,x,results["projected_"+ref] = projected(pairs,group,test,live,fixed,charts[ref])
            if ref=="iupac":
                train_x,queries = train,x
    refs = json.loads((old/"texts.json").read_text())["iupac"]
    strings,look = probes()
    details = {}
    for label,to in treatments():
        texts = rewrite(refs,to)
        mat,ids,stats = encode(texts+strings,tok,l4,banks)
        sentence_checks(strings,look,tok,ids)
        details[label] = dict(stats,changed=sum(s!=t for s,t in zip(texts,refs)))
        deltas = []
        for atlas in MAPS:
            if atlas=="100_counts":
                y = rows(mat.toarray())
            else:
                with np.load(banks/(atlas+".npz")) as z:
                    pos = np.searchsorted(z["ids"],ids)
                    np.testing.assert_array_equal(z["ids"][pos],ids)
                    y = rows(mat@table(z["code"][pos],4096))
            a,b,n,r = text_chart(y[:4096],y[4096:],128)
            assert r>=128 and n.min()>1e-14
            rot,_ = rotate(train_x,unit(a))
            vectors = differences(b/n,look)
            axes = np.stack([vectors["names",g][0] for g in GROUPS])
            delta = assignment(queries@rot,axes,group[test])
            if label=="original":
                with np.load(raw/("iupac_"+atlas+".npz")) as z:
                    np.testing.assert_array_equal(delta,z["names_role"][0])
            deltas.append(delta)
        results[label] = np.stack(deltas)
        print(label,flush=True)
    np.savez_compressed(out/"margins.npz",**results)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),edits=details,
        references={word:sum(word in t for t in refs) for word in WORDS}))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


def analyze(src,out):
    verify(src)
    with np.load(src/"margins.npz") as z:
        group = z["group"]
        assert all(np.isfinite(a).all() for a in z.values())
        ix = samples(group)
        projected_scores = {ref:estimate(credit(z["projected_"+ref][np.arange(len(group)),group])[None],ix)
                            for ref in REFS}
        scores = {name:credit(z[name].sum(2)) for name,_ in treatments()}
    scores["collapsed"] = np.mean([scores["all_"+w] for w in WORDS],axis=0)
    swap = np.zeros_like(scores["original"])
    for j,key in enumerate(GROUPS):
        swap[:,group==j] = scores["swap_"+key][:,group==j]
    scores["targeted"] = swap
    result = {}
    for name,v in scores.items():
        result[name] = dict(chemistry=estimate(v[:2],ix),counts=estimate(v[2:],ix),
              difference=compare(scores["original"][:2]-v[:2],ix),
              by_group=[float(v[:2,group==g].mean()) for g in range(3)])
    save(out,dict(tier=TIER,post_hoc=True,raw=digest(src/"manifest.json"),
                  projected=projected_scores,results=result))


if __name__=="__main__":
    {"simulate":simulate,"analyze":analyze}[sys.argv[1]](*map(Path,sys.argv[2:]))
