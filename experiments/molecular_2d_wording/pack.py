"""Archive just the frozen reference and answer vectors needed for a full offline refit."""
from pathlib import Path
import json
import sys

import numpy as np
from tokenizers import Tokenizer

from experiments.molecular_2d_crosswidth.score import GRID, VOCAB, encode, tag
from experiments.molecular_2d_positions.score import L6, OLD, SOURCES, probes
from .panel import HERE, L8, TIER, clean, digest, save, seal, verify

PRIMARY = tuple(c+str(i) for c in "ab" for i in range(1,5))
NAMES = (*PRIMARY,"example","familiar")


def texts(tok):
    variants = json.loads((HERE/"prompts.json").read_bytes())
    variants["familiar"] = probes()[0][:3]
    screen = json.loads((HERE/"screen.json").read_bytes())
    assert sorted(screen["order_zero_based"])==list(range(27))
    assert screen["reader"]==[1+i%3 for i in screen["order_zero_based"]]
    lines = [v for k in NAMES for v in variants[k]]
    t = Tokenizer.from_file(str(tok))
    words = ("ortho","meta","para")
    pieces = {i for w in words for i in t.encode(" "+w).ids}
    ids = [t.encode(" "+s,add_special_tokens=False).ids for s in lines]
    for s,seq in zip(lines[:-3],ids[:-3],strict=True):
        assert not pieces.intersection(seq) and not any(c.isdigit() for c in s)
        assert not set(s.lower().split()) & set(words)
    assert len(lines)==30
    return lines, ids


def weights(refs, tok, old, original, answers):
    # The query-only vocabulary restoration must leave *every* fitted
    # reference at its original L8 support and weighting.
    mat, ref_ids, stats = encode([r["prose"] for r in refs],tok,old,original)
    ids = np.union1d(ref_ids,np.concatenate(answers))
    x = np.zeros((len(refs)+len(answers),len(ids)))
    x[:len(refs),np.searchsorted(ids,ref_ids)] = mat.toarray()
    freq = np.zeros(VOCAB)
    for d in ("chemistry","general","physics"):
        with np.load(old/f"20ab_{d}.npz") as z:
            freq += z["freq"]
    p = (freq+.5)/(freq.sum()+.5*VOCAB)
    for i,seq in enumerate(answers,len(refs)):
        x[i] = np.bincount(seq,minlength=VOCAB)[ids]*(1e-4/(1e-4+p[ids]))
        x[i] /= np.linalg.norm(x[i])
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=1e-12)
    return x,ids,stats


def main(full,original,old,tok,out):
    stamp = clean()
    for src,pinned in ((original,L6/"banks"),(old,OLD/"banks")):
        verify(src)
        assert digest(src/"manifest.json")==digest(pinned/"manifest.json")
    verify(full)
    verify(L8/"panel")
    assert digest(tok)==SOURCES["gpt2_tokenizer.json"]
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,full=digest(full/"manifest.json"),
           l8=digest(L8/"panel/manifest.json"),original=digest(original/"manifest.json"),
           old=digest(old/"manifest.json"),tokenizer=digest(tok),prompts=digest(HERE/"prompts.json"),
           protocol=digest(HERE/"PROTOCOL.md")))
    refs = json.loads((L8/"panel/references.json").read_bytes())
    lines,answers = texts(tok)
    x,ids,stats = weights(refs,tok,old,original,answers)
    np.savez_compressed(out/"weights.npz",x=x,ids=ids)
    for cfg in GRID:
        key = tag(*cfg)
        meta = json.loads((full/(key+".json")).read_bytes())
        assert meta["full_code"]==json.loads((original/(key+".json")).read_bytes())["full_code"]
        with np.load(full/(key+".npz")) as z:
            ix = np.searchsorted(z["ids"],ids)
            np.testing.assert_array_equal(z["ids"][ix],ids)
            code = z["code"][ix]
            valid = z["positive"][ix]
            for h in np.hsplit(code,2):
                valid &= np.any(h[:,:128]!=0,axis=1)
            if not valid.all():
                raise ValueError((key,ids[~valid].tolist()))
        with np.load(original/(key+".npz")) as z:
            _,a,b = np.intersect1d(ids,z["ids"],return_indices=True)
            np.testing.assert_array_equal(code[a],z["code"][b])
        np.savez_compressed(out/(key+".npz"),code=code)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         n=len(refs),order=NAMES,answers=lines,token_ids=answers,reference_coverage=stats,
         supported_answer_tokens=len(set(np.concatenate(answers))),total=len(ids)))
    seal(out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
