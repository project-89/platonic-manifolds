"""Post hoc I5O sensitivity. Keep the printed quantities and strip the sentence and units."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

from .measure import GROUPS, LINKS, blocks, center, inputs, reordered, triplets
from .prepare import (ATLAS, AXES, FORMATS, HERE, TIER, TOKENIZER, clean, count_table,
                      digest, pool, quantities, save, spell)
from .report import describe, summarize


def numbers(row,key):
    a,b = quantities(key,row[key]["value"])
    result = [a,b,spell(a),spell(b)]
    for number,phrase in zip(result,row[key]["texts"]):
        if " "+number+" " not in phrase:
            raise ValueError("Mismatch with printed number")
    return result


def encode(rows,base):
    bare = [s for row in rows for key in AXES for s in numbers(row,key)]
    x,_,vocab,_,_ = count_table(base,bare)
    x = x[-len(bare):]
    cols = np.unique(x.indices)
    # Reuse the sealed atlas. Leading spaces match the full sentences.
    with np.load(HERE/"inputs/inputs.npz") as z:
        ids = np.searchsorted(z["vocabulary"],vocab[cols])
        np.testing.assert_array_equal(z["vocabulary"][ids],vocab[cols])
        if np.any((x[:,cols].toarray()>0) & (z["counts"][:,ids]==0)):
            raise ValueError("Bare token absent from the corresponding sentence")
    return dict(columns=ids,counts=x[:,cols].toarray())


def score(counts,columns):
    with np.load(HERE/"inputs/inputs.npz") as z:
        v = pool(csr_matrix(counts),z["atlas"][columns]).reshape(-1,2,4,1024)
    result = {}
    for name in GROUPS:
        with np.load(HERE/"scores"/(name+".npz")) as z:
            groups,ix,orders = blocks(z["cells"]),z["indices"],z["orders"]
        for axis,key in enumerate(AXES):
            prefix = name+"_"+key
            a = v[ix,axis].transpose(1,0,2)
            grams = a@a.transpose(0,2,1)
            bare = np.stack([center(g,groups) for g in grams])
            with np.load(HERE/"scores"/(prefix+".npz")) as z:
                result[prefix] = np.stack([bare@reordered(z[k],groups,orders).T
                                            for k in ("scalar_edges","molecule_edges")])
                result[prefix+"_choice"] = np.stack([triplets(z["values"],g,groups) for g in grams])
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("Nonfinite results")
    return result


def report(folder):
    summarize(HERE/"scores")
    pre = json.loads((folder/"pre.json").read_bytes())
    if pre["source"]!=digest(HERE/"scores/lock.json"):
        raise ValueError("Primary scores changed")
    out = dict(tier=TIER,post_hoc=True,pre_run_bundle_sha256=digest(folder/"pre.json"),
               results=digest(folder/"bare.npz"),samples={})
    with np.load(folder/"bare.npz") as data:
        for name in GROUPS:
            sample = out["samples"][name] = {}
            for key in AXES:
                prefix = name+"_"+key
                with np.load(HERE/"scores"/(prefix+".npz")) as z:
                    full = z["raw"][:,0]
                item = sample[key] = dict(choice=float(data[prefix+"_choice"].mean()))
                for link,b,f in zip(LINKS,data[prefix],full):
                    item[link] = dict(bare=describe(b.mean(0)),
                        full_minus_bare=describe((f-b).mean(0)),
                        formats={k:describe(x) for k,x in zip(FORMATS,b)})
    return out


def run(base,folder):
    stamp = clean()
    rows,_ = inputs()
    if digest(base/"spectral_prefix.npz")!=ATLAS or digest(base/"gpt2_tokenizer.json")!=TOKENIZER:
        raise ValueError("Language input pin")
    folder.mkdir()
    save(folder/"pre.json",dict(tier=TIER,post_hoc=True,commit=stamp,
         source=digest(HERE/"scores/lock.json"),atlas=ATLAS,tokenizer=TOKENIZER))
    parts = encode(rows,base)
    np.savez_compressed(folder/"bare.npz",**parts,**score(**parts))
    save(folder/"report.json",report(folder))


def check():
    folder = HERE/"bare"
    if report(folder)!=json.loads((folder/"report.json").read_bytes()):
        raise ValueError("Bare summary changed")
    with np.load(folder/"bare.npz") as z:
        for k,x in score(z["counts"],z["columns"]).items():
            np.testing.assert_array_equal(z[k],x)
    print(digest(folder/"report.json"))


if __name__=="__main__":
    if len(sys.argv)>1:
        run(*map(Path,sys.argv[1:]))
    else:
        check()
