"""M2D-L3A. New structural panels, no text vectors or outcome access."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from rdkit import Chem, DataStructs as DS
from experiments.molecular_2d_matrix.prepare import (
    ROOT, SOURCES, as_batches, clean, cohort, components, digest, features, save, screen)
from experiments.molecular_2d_matrix.graph import K, verify

OLD = ROOT / "results/molecular_2d_matrix"
SEED, SIZE, N = 891230, 256, 100000
TASKS = ("description", "source", "iupac")
TIER = "PRELIMINARY / EXPLORATORY"


def norm(text):
    # Suppress repeats of an identical sentence in the source export.
    sentences = re.split(r"(?<=\.)\s+", " ".join(text.lower().split()))
    return " ".join(dict.fromkeys(sentences))


def batches(base, task):
    if task == "iupac":
        for i, block in enumerate(as_batches(base/"shard_001.parquet")):
            if i >= 32:
                yield block
        return
    candidates = []
    with (base/"pubchem.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            t = r["description"].strip()
            if not t.startswith("The molecule "):
                continue
            if task == "source":
                if not re.fullmatch(r"the molecule is a natural product found in [^.]+ with data available\.", norm(t)):
                    continue
            elif "natural product" in t.lower():
                continue
            candidates.append((r["inchikey"],r["standardized_molecule"],t))
    order = np.random.default_rng(SEED).permutation(len(candidates))
    for i in range(0,len(order),2048):
        yield [candidates[j] for j in order[i:i+2048]]


def external(lib, bits, desc, history, n):
    count = len(bits)-history
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    x = np.ascontiguousarray((desc-desc[:n].mean(0))/np.maximum(desc[:n].std(0),1e-6), dtype=float)
    if not (K < n <= history and count > 0 and bits.shape==(len(x),536)
            and x.shape[1:]==(15,) and np.isfinite(x).all()):
        raise ValueError("Unexpected inputs")
    j = np.empty((count,K),np.int32)
    w = np.empty(j.shape,float)
    peak = np.empty(count)
    func = ctypes.CDLL(str(lib.resolve())).external
    func.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*5
    func.restype = None
    func(n,history,count,*(v.ctypes.data for v in (bits,x,j,w,peak)))
    if not (np.isfinite(peak).all() and np.isfinite(w).all() and w.min()>0 and j.min()>=0 and j.max()<n):
        raise ValueError("Invalid neighbors")
    return j,w,peak


def select(base, out, lib):
    inp = base/"input"
    bits = np.load(inp/"bits.npy")
    desc = np.load(inp/"descriptors.npy")
    old = [json.loads(s) for s in (inp/"cohort.jsonl").read_text().splitlines()]
    keys, scaffolds, texts = ({r[3] for r in old}, {r[4] for r in old}, {norm(r[2]) for r in old})
    extra = []
    source, _, _, *pages = cohort.sources()
    items = json.loads(source.read_bytes())["items"]
    main = [components(Chem.MolFromSmiles(r["smiles"])) for r in items]
    other = cohort.supplementary(pages, items, [x[2] for x in main])
    expected = json.loads((ROOT/"results/molecular_2d_scaling/raw/cohort.json").read_bytes())
    if [r["chembl_id"] for r in other]!=expected["extra_ids"]:
        raise ValueError("Historical supplementary pool changed")
    supplement = [components(Chem.MolFromSmiles(r["smiles"])) for r in other]
    for key,scaf,fp in main+supplement:
        keys.add(key)
        scaffolds.add(scaf)
        extra.append(fp)
    rows, fresh, closest, secondary = [], [], [], []
    with ProcessPoolExecutor(6) as pool:
        for task in TASKS:
            start=len(rows)
            for batch in batches(base,task):
                valid = [z for z in pool.map(screen,batch,chunksize=40) if z and z[0][4]
                         and z[0][3] not in keys and z[0][4] not in scaffolds and norm(z[0][2]) not in texts
                         and (task=="iupac" or z[0][0]==z[0][3])]
                if not valid:
                    continue
                q = np.zeros((len(valid),536),np.uint8)
                for i,(_,fp) in enumerate(valid):
                    q[i,:256] = np.frombuffer(DS.BitVectToBinaryText(fp),np.uint8)
                # n=26 keeps the first pass cheap. Screening uses the entire historical pool.
                _,_,peak = external(lib,np.vstack((bits,q)),np.vstack((desc,np.zeros((len(q),15)))),
                                    len(bits),K+1)
                for (row,fp),mx in zip(valid,peak):
                    _,_,text,key,scaf=row
                    if mx>=.4 or key in keys or scaf in scaffolds or norm(text) in texts:
                        continue
                    other = max(DS.BulkTanimotoSimilarity(fp,extra+fresh),default=0.)
                    if other>=.4:
                        continue
                    keys.add(key)
                    texts.add(norm(text))
                    scaffolds.add(scaf)
                    rows.append(row)
                    fresh.append(fp)
                    closest.append(mx)
                    secondary.append(other)
                    if len(rows)-start == 2*SIZE:
                        break
                print(task,len(rows)-start,flush=True)
                if len(rows)-start == 2*SIZE:
                    break
            if len(rows)-start != 2*SIZE:
                raise ValueError("Insufficient examples for "+task)
        raw = list(pool.map(features,rows,chunksize=20))
    qbits = np.zeros((len(rows),536),np.uint8)
    for i,(packed,_) in enumerate(raw):
        qbits[i,:len(packed)] = np.frombuffer(packed,np.uint8)
    qdesc = np.stack([x for _,x in raw])
    j,w,mx = external(lib,np.vstack((bits,qbits)),np.vstack((desc,qdesc)),len(bits),N)
    np.testing.assert_array_equal(mx,closest)
    # Validate fresh-query edge scores and top-k against a separate exhaustive implementation.
    test = np.linspace(0,len(rows)-1,16,dtype=int)
    from scipy.spatial.distance import cdist
    scale = np.maximum(desc[:N].std(0), 1e-6)
    sim = .1*np.exp(-cdist(qdesc[test]/scale,desc[:N]/scale,"sqeuclidean")/30)
    for l,r,weight in [(0,256,.45),(256,512,.25),(512,536,.20)]:
        ref = bits[:N,l:r]
        sizes = np.bitwise_count(ref).sum(1)
        for result,query in zip(sim,qbits[test,l:r]):
            inter = np.bitwise_count(ref & query).sum(1)
            union = sizes + np.bitwise_count(query).sum() - inter
            result += weight*np.divide(inter,union,out=np.ones(N),where=union>0)
    err = float(np.max(abs(np.sort(sim,axis=1)[:,:-K-1:-1]-w[test])))
    np.testing.assert_allclose(np.take_along_axis(sim,j[test],axis=1),w[test],atol=2e-14,rtol=0.)
    if err>2e-14:
        raise ValueError("Top-25 parity")
    with (out/"queries.jsonl").open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    with (out/"queries.npz").open("xb") as f:
        np.savez(f,j=j,w=w,peak=mx,secondary=secondary,descriptors=qdesc,bits=qbits)
    save(out/"selection.json",dict(tier=TIER,seed=SEED,panels=TASKS,per_half=SIZE,
         previous=len(old),extra=len(extra),max_old=float(mx.max()),max_other=max(secondary),parity=err,
         query_keys=[r[3] for r in rows],scaffolds=len({r[4] for r in rows}),texts=len({norm(r[2]) for r in rows})))


def main(base,out):
    stamp=clean()
    for sub in ("input","graphs","baths"):
        if digest(base/sub/"manifest.json")!=digest(OLD/sub/"manifest.json"):
            raise ValueError(sub)
    verify(base/"input")
    for name,pin in SOURCES.items():
        if digest(base/name)!=pin:
            raise ValueError(name)
    if digest(base/"graphs/g100000.npz")!=json.loads((OLD/"graphs/manifest.json").read_bytes())["g100000.npz"]:
        raise ValueError("Graph digest")
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,seed=SEED,sources=SOURCES,
         manifests={sub:digest(OLD/sub/"manifest.json") for sub in ("input","graphs","baths")}))
    lib=out/"query.so"
    subprocess.run(["clang++","-O3","-ffp-contract=off","-std=c++17","-shared","-fPIC","-pthread",
                    str(Path(__file__).with_name("query.cpp")),"-o",str(lib)],check=True)
    select(base,out,lib)
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    main(a.base,a.out)
