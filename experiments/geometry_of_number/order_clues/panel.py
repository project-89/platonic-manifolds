"""Make separate blinded products, comparison clues, evaluation pairs and hidden keys."""
from pathlib import Path
import json
import sys
import numpy as np

from ..anonymous.study import world, validate, require, sha, write, TIER
from ..setup import clean, OUT as PRIOR

HERE = Path(__file__).resolve().parent
OUT = PRIOR/"order_clues"
BOXES = ((3,4),(4,2),(4,3),(5,2))
SEEDS = tuple(range(892101,892109))
LEVELS = (0,4,16,64,256)
PRIMES = (2,3,5,7,11)
HELD = 96


def schedule():
    for axes,cap in BOXES:
        for seed in SEEDS:
            yield f"d{axes}c{cap}_{seed}",seed,axes,cap


def pairs(ids):
    return np.array(ids)[np.array(np.triu_indices(len(ids),1))].T


def make(seed,axes,cap):
    seq = np.random.SeedSequence([seed,axes,cap]).spawn(3)
    codes,table = world(seq[0],axes,cap)
    validate(codes,table)
    facts,hidden = table[HELD:],table[:HELD]
    n = len(codes)
    bank,probe = np.split(np.random.default_rng(seq[1]).permutation(n),[3*n//5])
    # Integer scores give exact comparisons. Nothing here weights a reader's predictions.
    p = np.array(PRIMES[:axes],dtype=np.int64)
    sizes = np.stack([(q**codes).prod(1) for q in (p,p[::-1])])
    require(all(len(np.unique(x))==n for x in sizes),"Tied quantities")
    uv = pairs(probe)
    orbit = np.sort(codes,axis=1)
    same = np.all(orbit[uv[:,0]]==orbit[uv[:,1]],axis=1)
    signs = np.sign(sizes[:,uv[:,1]]-sizes[:,uv[:,0]])
    reverse = same & (signs[0]!=signs[1])
    require(reverse.any(),"Empty reversal panel")
    a = np.random.default_rng(seq[2]).permutation(pairs(bank))
    degree = codes.sum(1)
    # Test ratios always have zero total exponent difference. Training ratios never do.
    transfer = a[degree[a[:,0]]!=degree[a[:,1]]]
    clues = []
    for pool in (transfer,a):
        require(len(pool)>=max(LEVELS),"Short pool")
        c = pool[:max(LEVELS)]
        clues.append(np.stack([np.where((s[c[:,0]]<s[c[:,1]])[:,None],c,c[:,::-1]) for s in sizes]))
    # Censor the observed product rows to equal budgets. Ties keep the input order.
    limit = len(facts)//2
    keep = np.stack([np.argsort(s[facts[:,2]],kind="stable")[:limit] for s in sizes])
    return dict(products=dict(n=np.array(n),facts=facts),clues=dict(order=np.array(clues),keep=keep),
                probes=dict(pairs=uv,operands=hidden[:,:2]),truth=dict(codes=codes,sizes=sizes,
                products=hidden[:,2],reverse=reverse,same_orbit=same))


def check(parts):
    x,y,q,t = [parts[k] for k in ("products","clues","probes","truth")]
    c = y["order"]
    require(c.shape==(2,2,max(LEVELS),2),"Clue dimensions")
    require(np.array_equal(np.sort(c[:,0],axis=2),np.sort(c[:,1],axis=2)),"Unpaired clues")
    require(not np.isin(q["pairs"],c).any(),"Order ID leakage")
    require(not (set(map(tuple,x["facts"][:,:2])) & set(map(tuple,q["operands"]))),"Training product")
    require(np.array_equal(t["codes"][q["operands"]].sum(1),t["codes"][t["products"]]),"Truth")
    require((t["reverse"]<=t["same_orbit"]).all(),"Wrong strata")


def inputs(tag,groups,folder=OUT/"panels"):
    seal = json.loads((folder/"lock.json").read_bytes())
    require(sha(folder/"pre.json")==seal["pre_run_bundle_sha256"],"Generation seal")
    data = {}
    for group in groups:
        path = folder/group/(tag+".npz")
        require(sha(path)==seal["files"][f"{group}/{tag}.npz"],"Input digest")
        with np.load(path) as z:
            data[group] = dict(z)
    return data


def run(folder):
    stamp = clean()
    folder.mkdir()
    write(folder/"pre.json",dict(tier=TIER,commit=stamp,source=sha(Path(__file__)),
          boxes=BOXES,seeds=SEEDS,clues=LEVELS,test=HELD,primes=PRIMES))
    census = {}
    for tag,seed,axes,cap in schedule():
        parts = make(seed,axes,cap)
        check(parts)
        for key,record in parts.items():
            (folder/key).mkdir(exist_ok=True)
            np.savez_compressed(folder/key/(tag+".npz"),**record)
        census[tag]=int(parts["truth"]["reverse"].sum())
    write(folder/"lock.json",dict(pre_run_bundle_sha256=sha(folder/"pre.json"),
          files={str(p.relative_to(folder)):sha(p) for p in sorted(folder.glob("*/*.npz"))}))
    print(sha(folder/"lock.json"),len(census),sum(census.values()),min(census.values()))


if __name__=="__main__":
    run(Path(sys.argv[1]))
