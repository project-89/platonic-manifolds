"""Text-only calibration. Never load molecule identifiers, physical vectors, or labels."""
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_hydration.measure import normalized
from experiments.molecular_2d_hydration_multi import language as prior
from .panel import HERE, TIER, clean, digest, save

H = ("enormous sizable slight", "pronounced intermediate minimal", "substantial modest minor",
     "huge limited tiny", "considerable noticeable negligible", "major partial marginal")
M = (("in the {} band","lowest intermediate highest"),("{} average","below near above"),
     ("comparatively {}","cool mild warm"),("in the {} group on a rising scale","first second third"),
     ("classed as {}","reduced standard elevated"),("relatively {}","cold normal hot"))
PAIRS = np.array(list(combinations(range(3),2)))


def sentences():
    h = [s.split() for s in H]
    m = [[fmt.format(t) for t in s.split()] for fmt,s in M]
    train = [r["text"] for r in prior.texts()["rows"][:27]]
    calibration = [["The size of the effect is "+v+"." for v in level] for level in h]
    calibration += [["The reported temperature is "+v+"." for v in level] for level in m]
    evaluation = [[["The drop in free energy upon hydration is "+x+". The melting temperature is "+y+"."
                    for x in left for y in right] for right in m] for left in h]
    return dict(tier=TIER,train=train,calibration=calibration,evaluation=evaluation)


def tokens(path,table):
    tok = prior.Tokenizer.from_file(str(path))
    def changed(block):
        seqs = [tok.encode(" "+text,add_special_tokens=False).ids for text in block]
        if len(set(map(len,seqs)))!=1 or len(set(map(tuple,seqs)))!=len(block):
            raise ValueError(block)
        return {t for col in zip(*seqs) if len(set(col))>1 for t in col}
    fit = set.union(*(changed(table["train"][i:i+9]) for i in range(0,27,9)))
    held = set.union(*(changed(block) for family in table["evaluation"] for block in family))
    if fit & held or held!=set.union(*(changed(block) for block in table["calibration"])):
        raise ValueError("Changing tokens")
    return dict(fit=sorted(fit),held=sorted(held))


def directions(table,axis):
    """Contrast every pair of levels in each fixed band, with uniform cell weights."""
    t = table.reshape(len(table),3,3,-1)
    if axis==0:
        t = t.transpose(0,2,1,3)
    return normalized(t[:,:,PAIRS[:,0]]-t[:,:,PAIRS[:,1]])


def choose(train,cal):
    order,cosine = [],[]
    for axis,values in enumerate((cal[:6],cal[6:])):
        # Only three isolated phrases per possible scale enter selection.
        anchor = directions(train,axis).mean((0,1))
        v = normalized(values[:,PAIRS[:,0]]-values[:,PAIRS[:,1]])
        c = np.einsum("kd,skd->sk",anchor,v).mean(1)
        order.append(np.argsort(-c,kind="stable"))
        cosine.append(c)
    return np.stack(order),np.stack(cosine)


def prepare(base,dest):
    stamp = clean()
    table = sentences()
    if (digest(base/"spectral_prefix.npz")!=prior.ATLAS or digest(base/"gpt2_tokenizer.json")!=prior.TOKENIZER
            or json.loads((HERE/"texts.json").read_bytes())!=table):
        raise ValueError("Input pin")
    dest.mkdir()
    save(dest/"language_pre.json",dict(tier=TIER,commit=stamp,atlas=prior.ATLAS,
        tokenizer=prior.TOKENIZER,texts=digest(HERE/"texts.json"),tokens=tokens(base/"gpt2_tokenizer.json",table)))
    phrases = table["train"]+sum(table["calibration"],[])+[s for f in table["evaluation"] for b in f for s in b]
    counts,lens,vocab,p,vectors = prior.count_table(base,phrases)
    counts = counts[-len(phrases):]
    cols = np.unique(counts.indices)
    arrays = dict(vocabulary=vocab[cols],lengths=lens)
    audit = {}
    for key,book in prior.dictionaries(vocab,p,vectors):
        def embed(block):
            return block[:,cols].toarray() if book is None else prior.pool(block,book)
        train = embed(counts[:27]).reshape(3,9,-1)
        cal = embed(counts[27:63]).reshape(12,3,-1)
        order,c = choose(train,cal)
        # Pair same-ranked scales across properties only after both rankings are frozen.
        indices = 63+9*(6*order[0]+order[1])[:,None]+np.arange(9)
        new = embed(counts[indices.ravel()]).reshape(6,9,-1)
        if book is not None:
            with np.load(prior.HERE/"language.npz") as z:
                np.testing.assert_allclose(train.reshape(27,-1),z[key][:27],rtol=0,atol=1e-12)
        align = []
        for axis in range(2):
            alignment = np.einsum("abkd,cbkd->acbk",directions(train,axis),directions(new,axis))
            align.append(alignment.mean((0,2,3)).tolist())
        audit[key] = dict(order=order.tolist(),calibration=c.tolist(),evaluation=align)
        arrays[key] = np.concatenate((train,new))
        arrays[key+"_cal"] = cal
    np.savez_compressed(dest/"language.npz",**arrays)
    save(dest/"language.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"language_pre.json"),
         scores=audit,output=digest(dest/"language.npz")))
    print(audit["atlas"])


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
