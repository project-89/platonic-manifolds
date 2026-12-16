"""Anonymous product completion. A static instrument for testing identifiability."""
import hashlib
import itertools
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TIER = "PRELIMINARY / EXPLORATORY"
SEEDS = tuple(range(890101,890109))
BUDGETS = (128,256,512,1024,2048,4096)
HELD = 512
ARMS = ("observed","shuffled")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,sort_keys=True,indent=1,allow_nan=False)
        f.write("\n")


def world(seed,axes=4,cap=3):
    """Generate a partial table, then hide names before fitting."""
    rng = np.random.default_rng(seed)
    exponents = np.array(list(itertools.product(range(cap+1),repeat=axes))[1:])
    codes = rng.permutation(exponents)
    a,b = np.triu_indices(len(codes))
    total = codes[a]+codes[b]
    inside = np.all(total<=cap,axis=1)
    names = {tuple(row):i for i,row in enumerate(codes)}
    c = [names[tuple(row)] for row in total[inside]]
    triples = np.column_stack((a[inside],b[inside],c))
    return codes,rng.permutation(triples)


def shuffle(train,rng):
    """Preserve both operand roles and the multiset of output identities."""
    perm = rng.permutation(len(train))
    y = train[:,2]
    for i in range(len(train)):
        if y[perm[i]] in train[i]:
            valid = np.all(y[perm,None]!=train[i],axis=1) & np.all(train!=y[perm[i]],axis=1)
            j = rng.choice(np.flatnonzero(valid))
            perm[i],perm[j] = perm[j],perm[i]
    bad = train.copy()
    bad[:,2] = y[perm]
    require(np.all(bad[:,2,None]!=train),"Output unchanged or equals input")
    require(np.array_equal(np.sort(bad[:,2]),np.sort(y)),"Output frequencies changed")
    return bad


def solve(n,train):
    """Return a complete orthonormal basis of additive coordinates on the ID set."""
    a,b,c = train.T
    eye = np.eye(n)
    matrix = eye[a]+eye[b]-eye[c]
    _,s,vh = np.linalg.svd(matrix,full_matrices=len(train)<n)
    require(np.isfinite(s).all(),"Nonfinite spectrum")
    require(not np.any((s>1e-10)&(s<1e-7)),"Ambiguous singular value")
    return vh[np.count_nonzero(s>=1e-7):].T,s


def complete(z,pairs):
    """Unique forced output among all symbols. Abstain on zero or multiple matches."""
    query = z[pairs[:,0]]+z[pairs[:,1]]
    answers = np.full(len(query),-1,dtype=int)
    counts = np.zeros(len(query),dtype=int)
    for i in range(0,len(query),16):
        residual = np.linalg.norm(query[i:i+16,None,:]-z[None,:,:],axis=2)
        require(np.isfinite(residual).all(),"Nonfinite residual")
        require(not np.any((residual>1e-9)&(residual<1e-7)),"Ambiguous closure")
        hit = residual<=1e-9
        count = hit.sum(axis=1)
        counts[i:i+len(hit)] = count
        answers[i:i+len(hit)] = np.where(count==1,hit.argmax(axis=1),-1)
    return answers,counts


def validate(codes,triples):
    require(np.all(triples[:,0]<=triples[:,1]),"Unordered pair convention")
    require(len(np.unique(triples[:,:2],axis=0))==len(triples),"Repeated pair")
    a,b,c = triples.T
    require(np.array_equal(codes[a]+codes[b],codes[c]),"Table mismatch")


def trial(seed):
    codes,triples = world(seed)
    validate(codes,triples)
    require(triples.shape==(4752,3),"Table size")
    query = triples[:HELD,:2]
    payload = dict(codes=codes,triples=triples)
    for budget in BUDGETS:
        train = triples[HELD:HELD+budget]
        control = shuffle(train,np.random.default_rng([seed,budget]))
        payload[f"control_{budget}"] = control[:,2]
        payload[f"seen_{budget}"] = np.bincount(train.ravel(),minlength=len(codes))
        for key,rows in zip(ARMS,(train,control)):
            z,s = solve(len(codes),rows)
            answer,count = complete(z,query)
            prefix = f"{key}_{budget}_"
            payload[prefix+"singular"] = s
            payload[prefix+"answer"] = answer
            payload[prefix+"count"] = count
    return payload


def summarize(folder):
    lock = json.loads((folder/"lock.json").read_bytes())
    require(sha(folder/"pre.json")==lock["pre_run_bundle_sha256"],"Pre-run digest")
    rows = []
    for seed in SEEDS:
        path = folder/f"{seed}.npz"
        require(sha(path)==lock["files"][path.name],"Trial digest")
        with np.load(path) as z:
            codes,triples = z["codes"],z["triples"]
            validate(codes,triples)
            test = triples[:HELD]
            for budget in BUDGETS:
                visible = (z[f"seen_{budget}"][test]>0).all(axis=1)
                for arm in ARMS:
                    prefix = f"{arm}_{budget}_"
                    nullity = len(codes)-int(np.count_nonzero(z[prefix+"singular"]>=1e-7))
                    answer,count = z[prefix+"answer"],z[prefix+"count"]
                    hits = answer==test[:,2]
                    rows.append(dict(seed=seed,budget=budget,arm=arm,nullity=nullity,
                        hits=int(hits.sum()),wrong=int(((answer>=0)&~hits).sum()),
                        none=int((count==0).sum()),multiple=int((count>1).sum()),
                        all_symbols_seen=int(visible.sum()),seen_hits=int((visible&hits).sum())))
    summary = {}
    for budget in BUDGETS:
        point = {}
        for arm in ARMS:
            group = [r for r in rows if r["budget"]==budget and r["arm"]==arm]
            hits = sum(r["hits"] for r in group)
            point[arm] = dict(accuracy=hits/(len(group)*HELD),
                hits=hits,total=len(group)*HELD,
                nullities=[r["nullity"] for r in group],
                exact_worlds=sum(r["nullity"]==4 and r["hits"]==HELD for r in group))
        summary[str(budget)] = point
    dense = summary[str(BUDGETS[-1])]
    passed = dense["observed"]["exact_worlds"]==len(SEEDS) and dense["shuffled"]["accuracy"]<=.05
    return dict(tier=TIER,lock=sha(folder/"lock.json"),passed=passed,summary=summary,worlds=rows)


def run(folder):
    start = perf_counter()
    def git(*cmd):
        return subprocess.check_output(["git",*cmd],cwd=ROOT,text=True).strip()
    require(not git("status","--porcelain"),"Require clean checkout")
    folder.mkdir()
    write(folder/"pre.json",dict(tier=TIER,commit=git("rev-parse","HEAD"),seeds=SEEDS,
        budgets=BUDGETS,held=HELD,arms=ARMS,numpy=np.__version__,
        protocol=sha(HERE/"PROTOCOL.md"),code=sha(Path(__file__))))
    for seed in SEEDS:
        np.savez_compressed(folder/f"{seed}.npz",**trial(seed))
    write(folder/"lock.json",dict(pre_run_bundle_sha256=sha(folder/"pre.json"),
        files={p.name:sha(p) for p in sorted(folder.glob("*.npz"))}))
    write(folder/"report.json",summarize(folder))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(seconds=perf_counter()-start,
                          peak_rss_bytes=rss if sys.platform=="darwin" else 1024*rss,
                          report_sha256=sha(folder/"report.json"))))


if __name__=="__main__":
    if len(sys.argv)==2:
        run(Path(sys.argv[1]))
    elif len(sys.argv)==3 and sys.argv[1]=="--check":
        dest = Path(sys.argv[2])
        require(summarize(dest)==json.loads((dest/"report.json").read_bytes()),"Summary changed")
        print(sha(dest/"report.json"))
    else:
        raise SystemExit("study [--check] DEST")
