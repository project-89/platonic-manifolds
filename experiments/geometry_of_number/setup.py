"""Seal the number vocabulary, matched rings and triplets. No scoring."""
from pathlib import Path
import sys
import subprocess
import json
import numpy as np

from .anonymous.study import TIER, require, sha, write
from .rings import START, STOP, SEED, panels

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"results/geometry_of_number"
ATLAS = "45115d02c6e72e24f6fce5c851a5b49e9d4b8c67e828e4fcc9926b265ef5c404"
TOKENIZER = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
VIEWS = ("plain","leading","words","spaced","celsius","kelvin","fahrenheit","reflected")
LOW = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def clean():
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()
    require(not git("status","--porcelain"),"Clean checkout required")
    return git("rev-parse","HEAD")


def words(n):
    if n<20:
        return LOW[n]
    if n<100:
        return TENS[n//10]+(" "+LOW[n%10] if n%10 else "")
    return LOW[n//100]+" hundred"+(" "+words(n%100) if n%100 else "")


def render(n):
    # Exact affine transforms, with a common two-place decimal convention.
    f = 180*n+3200
    return (str(n)," "+str(n)," "+words(n)," "+" ".join(str(n)),f" {n}.00",
            f" {n+273}.15",f" {f//100}.{f%100:02d}",f" -{n}.00")


def trips():
    # Each crossing has a within-hundred translation on the same side.
    cases = []
    for boundary in range(200,1000,100):
        for side in (-1,1):
            for j in range(10):
                x = boundary+j if side==1 else boundary-j-1
                t = np.array([x,x-10*side,x+20*side])
                cases.append([t,t+40*side])
    return np.array(cases)


def encode(base,folder):
    from tokenizers import Tokenizer
    import tokenizers
    rev = clean()
    require(sha(base/"gpt2_tokenizer.json")==TOKENIZER,"Tokenizer")
    require(sha(base/"spectral_prefix.npz")==ATLAS,"Atlas")
    folder.mkdir()
    write(folder/"pre.json",dict(tier=TIER,commit=rev,atlas=ATLAS,tokenizer=TOKENIZER,
        seed=SEED,numpy=np.__version__,tokenizers=tokenizers.__version__,
        source={p:sha(HERE/p) for p in ["setup.py","rings.py"]}))
    tok = Tokenizer.from_file(str(base/"gpt2_tokenizer.json"))
    texts = list(zip(*(render(i) for i in range(START,STOP))))
    rows = [r.ids for t in texts for r in tok.encode_batch(t,add_special_tokens=False)]
    lengths = np.array(list(map(len,rows))).reshape(len(VIEWS),-1)
    span = np.zeros((2,STOP),bool)
    span[:,START:] = lengths[:2]==1
    groups = panels(span)
    table = dict(tier=TIER,views=VIEWS,panels=groups,cases=trips().tolist(),texts=texts)
    write(folder/"panel.json",table)
    vocab,indices = np.unique(np.concatenate(rows),return_inverse=True)
    with np.load(base/"spectral_prefix.npz") as a:
        p = a["p1"][vocab].astype(float)
        vectors = a["z_spec_d1024"][vocab]
    require((p>0).all() and np.isfinite(vectors).all(),"Missing inputs")
    require((np.linalg.norm(vectors.astype(float).reshape(-1,512),axis=1)>0).all(),"Zero token")
    np.savez_compressed(folder/"rows.npz",lengths=lengths,indices=indices,vocab=vocab,p=p,vectors=vectors)
    write(folder/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=sha(folder/"pre.json"),
        rows=sha(folder/"rows.npz"),panel=sha(folder/"panel.json"),vocab=len(vocab)))
    print(sha(folder/"lock.json"),len(vocab),{k:len(v) for k,v in groups.items()})


def inputs(folder):
    seal = json.loads((folder/"lock.json").read_bytes())
    for key,file in (("pre_run_bundle_sha256","pre.json"),("rows","rows.npz"),("panel","panel.json")):
        require(seal[key]==sha(folder/file),file)
    table = json.loads((folder/"panel.json").read_bytes())
    require(tuple(table["views"])==VIEWS,"View order")
    with np.load(folder/"rows.npz") as z:
        data = dict(z)
    return table,data


if __name__=="__main__":
    encode(*map(Path,sys.argv[1:]))
