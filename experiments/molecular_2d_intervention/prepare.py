"""Lock same-class, structure-group-disjoint pairs without model scores."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np
from tokenizers import Tokenizer

from experiments.molecular_2d_matrix.prepare import ROOT, clean, digest, save
from experiments.molecular_2d_scaling import cohort

HERE=Path(__file__).resolve().parent
RESULTS=ROOT/"results/molecular_2d_intervention"
MODELS=json.loads((HERE/"models.json").read_bytes())
ORDER=("smol","qwen","gemma")
TARGETS=("mechanism","name")
TIER="PRELIMINARY / EXPLORATORY"
SEED=891281
MECH=HERE.parent/"molecular_2d_alignment/mechanisms.json"
HOST="unknown"


def prompt(subject,task):
    end={"mechanism":"Mechanism of action:","name":"Drug name:"}[task]
    return "Drug: "+subject+"\n"+end


def tokenizer(path,model):
    if digest(path/"tokenizer.json")!=MODELS[model]["files"]["tokenizer.json"]:
        raise ValueError("Tokenizer mismatch")
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    def encode(text):
        return ([2] if MODELS[model]["bos"] else [])+tok.encode(text,add_special_tokens=False).ids
    return encode


def completion(encode,context,answer):
    prefix=encode(context)
    seq=encode(context+" "+answer)
    if seq[:len(prefix)]!=prefix or len(seq)<=len(prefix):
        raise ValueError("Candidate retokenizes the prompt")
    return seq[len(prefix):]


def inputs():
    src=cohort.sources()[0]
    if digest(MECH)!="984c9053df83f51b5176bcf93f6fb9976388e4b76366c0eb600c893a27599e91":
        raise ValueError("Mechanism file changed")
    mechanisms=json.loads(MECH.read_bytes())
    items=json.loads(src.read_bytes())["items"]
    if digest(src)!=mechanisms["cohort_sha256"] or [x["id"] for x in items]!=list(range(1011)):
        raise ValueError("Cohort mismatch")
    return items,mechanisms["phrases"]


def select(encoders):
    items,phrases=inputs()
    groups=np.array([x["cluster_id"] for x in items])
    folds=cohort.grouped_folds(groups)
    table=json.loads((ROOT/"results/molecular_2d_scaling/raw/cohort.json").read_bytes())
    if folds.tolist()!=table["folds"] or groups.tolist()!=table["groups"]:
        raise ValueError("Grouped partition changed")
    names=[x["subject"] for x in items]
    train=[cohort.training(f,0,folds,cohort.EXTRA)[0][:768] for f in range(5)]
    for f,tr in enumerate(train):
        if set(groups[tr])&set(groups[folds==f]):
            raise ValueError("Cluster crossing")
    eligible=[]
    status=[]
    tokens={}
    for i,(r,v) in enumerate(zip(items,phrases)):
        reason="eligible"
        if len(v)!=1:
            reason="no single label"
        elif "[masked]" in v[0]:
            reason="masked string"
        else:
            ids=[[completion(enc,prompt(HOST,t),a) for t,a in zip(TARGETS,(v[0],names[i]))]
                 for enc in encoders]
            if max(len(x) for pair in ids for x in pair)>24:
                reason="over 24 tokens"
            else:
                tokens[i]=ids
                eligible.append(i)
        status.append(reason)
    edges={}
    for i,j in combinations(eligible,2):
        if (folds[i]!=folds[j] or groups[i]==groups[j] or items[i]["object"]!=items[j]["object"]
                or phrases[i][0].casefold()==phrases[j][0].casefold()):
            continue
        lengths=[]
        for a,b in zip(tokens[i],tokens[j]):
            if any(x==y for x,y in zip(a,b)):
                break
            lengths.append([abs(len(x)-len(y)) for x,y in zip(a,b)])
        if len(lengths)!=len(encoders) or max(v[1] for v in lengths)>1:
            continue
        # Prefer similarly tokenized answers and names among equal-size matchings.
        cost=sum(m+2*n for m,n in lengths)+abs(len(names[i])-len(names[j]))
        key=tuple(sorted((int(groups[i]),int(groups[j]))))
        value=(cost,i,j)
        if key not in edges or value<edges[key]:
            edges[key]=value
    g=nx.Graph()
    for (a,b),(cost,i,j) in sorted(edges.items()):
        g.add_edge(a,b,weight=-cost)
    chosen=nx.max_weight_matching(g,maxcardinality=True)
    pairs=[]
    for a,b in chosen:
        _,i,j=edges[tuple(sorted((a,b)))]
        pairs.append(dict(i=i,j=j,fold=int(folds[i]),label=items[i]["object"],
                          strict=all(table["strict"][z] for z in (i,j))))
        status[i]=status[j]="selected"
    pairs.sort(key=lambda x:(x["fold"],x["i"],x["j"]))
    ids=[p[k] for p in pairs for k in ("i","j")]
    if len(set(groups[ids]))!=len(ids):
        raise ValueError("Repeated structure group")
    return dict(tier=TIER,pairs=pairs,counts=Counter(status),row_status=status,
                folds=folds.tolist(),train=[s.tolist() for s in train],
                classes=Counter(p["label"] for p in pairs),strict=sum(p["strict"] for p in pairs))


def main(out,*paths):
    stamp=clean()
    encoders=[tokenizer(p,m) for p,m in zip(paths,ORDER,strict=True)]
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,models=digest(HERE/"models.json"),
         cohort=digest(cohort.sources()[0]),mechanisms=digest(MECH)))
    panel=select(encoders)
    save(out/"selection.json",panel)
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})
    print(panel["counts"],panel["classes"],panel["strict"])


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
