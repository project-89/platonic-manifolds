"""Freeze identical text rows across six restored L6 languages. No molecular inputs."""
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
L9 = ROOT/"results/molecular_2d_wording"
TIER = "PRELIMINARY / EXPLORATORY"
TERMS = ("ortho","meta","para")
SETS = tuple(k+str(i) for k in "abc" for i in range(1,6))
OLD = tuple(k+str(i) for k in "ab" for i in range(1,5))
DOMAINS = ("chemistry","general","scrambled")
BANKS = tuple(f"100{r}_{d}" for r in "ab" for d in DOMAINS)
PINS = dict(banks="2595f8ffb280623b831cbbdf3fe72229b85a81ab5c1526467b6c17e9c4a4a574",
            frequency="679ff100940d8994652693c81b4e33e5c764e36cd377fbfc64e2f143dfa9998e",
            tokenizer="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
            corpus="f220c07b3ce0ef0588dcc95a6be32215be80909bb8b4e4cd5586e148b75f1667",
            prior="a468c8f5e982fccabeee27fce180c0fbecfa2060b0bf650fd3304add1b648d09",
            cosines="b14d5cfb5410ca2be85ba549f91cd7f03aa3aaa0b93dd57e1ed9cb191b756064")
CUES = ("ring","benzene","phenyl","aromatic","substituted","halogen","substituent")


def digest(f):
    with f.open("rb") as src:
        return file_digest(src,"sha256").hexdigest()


def save(f,x):
    with f.open("x") as handle:
        json.dump(x,handle,indent=1,sort_keys=True,allow_nan=False)
        handle.write("\n")


def verify(folder):
    for name,pin in json.loads((folder/"manifest.json").read_bytes()).items():
        assert digest(folder/name)==pin,name


def seal(folder):
    save(folder/"manifest.json",{f.name:digest(f) for f in sorted(folder.iterdir())})


def clean():
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()
    if git("status","--porcelain"):
        raise RuntimeError("A clean build is required")
    return git("rev-parse","HEAD")


def material(tok):
    fresh = json.loads((HERE/"prompts.json").read_bytes())
    assert sorted(fresh)==list(SETS)
    screen = json.loads((HERE/"screen.json").read_bytes())
    ix = screen["order_zero_based"]
    assert not screen["ambiguous"] and sorted(ix)==list(range(45))
    assert [1+j%3 for j in ix]==screen["reader"]
    prior = L9/"pack/setup.json"
    assert digest(prior)==PINS["prior"]
    l9 = json.loads(prior.read_bytes())
    assert l9["order"]==[*OLD,"example","familiar"]
    new = [s for k in SETS for s in fresh[k]]
    assert all(len(fresh[k])==3 for k in SETS)
    assert len(set(new))==45 and not set(new)&set(l9["answers"])
    blocks = dict(fresh=new,prior=l9["answers"][:24],example=l9["answers"][24:27],
        familiar=l9["answers"][-3:],control=[f"The groups are in the {t} position." for t in TERMS],
        bare=list(TERMS),binary=["adjacent","opposite"])
    texts = [s for v in blocks.values() for s in v]
    ids = [tok.encode(" "+s,add_special_tokens=False).ids for s in texts]
    labels = set(sum(ids[-5:-2],[]))
    assert ids[45:75]==l9["token_ids"] and labels
    for line,series in zip(new,ids[:45],strict=True):
        assert not labels.intersection(series) and not any(c.isdigit() for c in line)
    return blocks,ids


def occurrences(tokens,ends,series,alphabetic):
    """Start offsets, excluding split articles or a continuation by letters."""
    n = len(series)
    loc = np.flatnonzero(tokens==series[0])
    loc = loc[loc+n<=len(tokens)]
    for i,x in enumerate(series[1:],1):
        loc = loc[tokens[loc+i]==x]
    stop = ends[np.searchsorted(ends,loc,side="right")]
    tail = tokens[np.minimum(loc+n,len(tokens)-1)]
    return loc[(loc+n<=stop)&((loc+n==stop)|~alphabetic[tail])]


def exposure(f,tok):
    with np.load(f) as src:
        x = src["token"][:100_000_000]
        e = src["end"]
        ends = np.r_[e[e<len(x)],len(x)]
    assert len(x)==100_000_000 and (np.diff(ends)>0).all()
    starts = np.r_[0,ends[:-1]]
    vocab = [tok.decode([i],skip_special_tokens=False) for i in range(tok.get_vocab_size())]
    alpha = np.array([w[:1].isalpha() for w in vocab])
    hyphen = np.array([w.startswith("-") for w in vocab])
    ids = {w:tok.encode(" "+w,add_special_tokens=False).ids for w in TERMS+CUES}
    hits = {w:occurrences(x,ends,t,alpha) for w,t in ids.items()}
    payload = {}
    for term in TERMS:
        pos = hits[term]
        document = np.searchsorted(ends,pos,side="right")
        last = pos+len(ids[term])
        dash = (last<ends[document])&hyphen[x[np.minimum(last,len(x)-1)]]
        left = np.maximum(pos-12,starts[document])
        right = np.minimum(last+12,ends[document])
        near = np.stack([np.searchsorted(hits[w],right-len(ids[w]),side="right")>
                         np.searchsorted(hits[w],left) for w in CUES],axis=1)
        payload[term] = np.column_stack((document,pos,dash,near)).astype(np.int32)
    return payload


def main(banks,old,tok,articles,out):
    stamp = clean()
    for key,src in (("banks",banks),("frequency",old),("corpus",articles)):
        assert digest(src/"manifest.json")==PINS[key]
        verify(src)
    assert digest(tok)==PINS["tokenizer"]
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,pins=PINS,protocol=digest(HERE/"PROTOCOL.md"),
        prompts=digest(HERE/"prompts.json"),screen=digest(HERE/"screen.json")))
    tokenizer = Tokenizer.from_file(str(tok))
    blocks,rows = material(tokenizer)
    ids = np.unique(np.concatenate(rows))
    freq = np.zeros(50257)
    for d in ("chemistry","general","physics"):
        with np.load(old/f"20ab_{d}.npz") as z:
            freq += z["freq"]
    p = (freq+.5)/(freq.sum()+.5*len(freq))
    counts = np.stack([np.bincount(row,minlength=len(freq))[ids] for row in rows])
    weights = counts*(1e-4/(1e-4+p[ids]))
    weights /= np.linalg.norm(weights,axis=1,keepdims=True)
    np.savez_compressed(out/"weights.npz",weights=weights,ids=ids,p=p[ids])
    for key in BANKS:
        with np.load(banks/(key+".npz")) as z:
            idx = np.searchsorted(z["ids"],ids)
            np.testing.assert_array_equal(z["ids"][idx],ids)
            code = z["code"][idx]
            assert np.isfinite(code).all() and z["positive"][idx].all()
            assert all(np.any(h[:,:128]!=0,axis=1).all() for h in np.hsplit(code,2))
        np.savez_compressed(out/(key+".npz"),code=code)
    for d in ("chemistry","general"):
        for r in "ab":
            np.savez_compressed(out/f"exposure_{d}_{r}.npz",**exposure(articles/f"{d}_{r}.npz",tokenizer))
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
         blocks=blocks,order=list(blocks),tokens=rows,vocabulary=len(ids),cues=CUES,
         token_pieces={t:tokenizer.encode(" "+t).tokens for t in TERMS}))
    seal(out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
