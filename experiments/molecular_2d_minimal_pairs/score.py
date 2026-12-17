"""L7 same-word test. Only the reference table enters the language calibration."""
from itertools import combinations
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from tokenizers import Tokenizer
from experiments.molecular_2d_crosswidth.score import encode,GRID,tag
from experiments.molecular_2d_domain.score import (rows,physical_chart,text_chart,table,SEED,VIEWS)
from experiments.molecular_2d_matrix.prepare import SOURCES,clean,digest,save
from experiments.molecular_2d_matrix.views import unit,rotate
from experiments.molecular_2d_matrix.graph import verify
from .panel import GROUPS,L6,OLD,TIER

HERE = Path(__file__).parent
PANEL = "c6d85cfa9c02310e7670b216897fcc8c2a19e0f815be917c30f42d00b4942cc6"
LABELS = dict(names=("fluorine","chlorine","bromine"),symbols=("F","Cl","Br"))
REFS = ("prose","iupac")
ARMS = [("","counts")]+GRID
PERM_SEED = 891701
N_PERM = 999
TOL = 1e-10


def credit(x):
    return (x>TOL).astype(float)+.5*(np.abs(x)<=TOL)


def probes():
    strings,look = [],{}
    def add(s):
        strings.append(s)
        return len(strings)-1
    for style,names in LABELS.items():
        atoms = {a:add(f"The molecule contains {a}.") for a in names}
        for g,(a,b) in zip(GROUPS,combinations(names,2),strict=True):
            candidates = []
            for present,absent in ((a,b),(b,a)):
                for left,right in (("contains "+present,"lacks "+absent),
                                   ("lacks "+absent,"contains "+present)):
                    full = "The molecule "+left+" and "+right+"."
                    roles = dict(part.split() for part in full[13:-1].split(" and "))
                    candidates.append((add(full),atoms[roles["contains"]],atoms[roles["lacks"]],
                                       atoms[left.split()[1]],atoms[right.split()[1]]))
            look[style,g] = np.array(candidates)
    return strings,look


def sentence_checks(strings,look,tok,ids):
    encoded = Tokenizer.from_file(str(tok)).encode_batch([" "+s for s in strings],add_special_tokens=False)
    if not set(i for t in encoded for i in t.ids).issubset(set(ids)):
        raise ValueError("Unsupported word")
    for index in look.values():
        multisets = [sorted(encoded[i].ids) for i in index[:,0]]
        assert all(x==multisets[0] for x in multisets)
    return [r.ids for r in encoded]


def differences(t,look):
    # Columns are opposing candidate score differences, before seeing any query.
    # Candidate order [A present, A present reversed, B present, B present reversed].
    vectors = {}
    for key,indices in look.items():
        pooled,pos,neg,first,second = (t[i] for i in indices.T)
        np.testing.assert_allclose(pooled, np.tile(pooled[0],(4,1)),rtol=0,atol=1e-12)
        role = pos-neg
        order = first-second
        np.testing.assert_array_equal(role[[0,2]],role[[1,3]])
        np.testing.assert_array_equal(order[[0,2]],-order[[1,3]])
        np.testing.assert_array_equal(order[[0,2]],role[[0,2]])
        vectors[key] = (role[0]-role[2],pooled[0]-pooled[2],pooled[1]-pooled[3])
    return vectors


def layout(pairs):
    split = np.array([r["split"] for r in pairs])
    test = np.flatnonzero(split=="test")
    groups = np.array([GROUPS.index(r["group"]) for r in pairs])
    assert len(test)==723 and np.all(np.bincount(groups[test])==241)
    return test,groups


def direct(pairs,physical,test,groups):
    """Positive control calibrated separately with labels, one direction per substitution."""
    train = np.array([r["split"]=="calibration" for r in pairs])
    assert not train[test].any()
    result = []
    for version in ("live","fixed"):
        x = physical[version].astype(float).reshape(len(pairs),2,-1)
        dx = x[:,0]-x[:,1]
        direction = []
        for g in range(3):
            ix = train&(groups==g)
            assert ix.sum()==60
            direction.append(dx[ix].mean(axis=0))
        result.append(dx[test]@np.stack(direction).T)
    return np.stack(result)


def assignment(pred,axes,group):
    # Compute all three margins before selecting which question is being asked.
    s = (pred.astype(float)@axes.T).reshape(len(group),2,3)
    correct = s[np.arange(len(group)),:,group]*[1,-1]
    return correct


def permutations(train,ref,query,axes,group):
    # Only the target reference ordering changes. Every trial uses a common
    # order for both draws, all three atom contrasts and every molecule.
    rng = np.random.default_rng(PERM_SEED)
    trials = np.empty((N_PERM,len(group)),dtype=np.uint8)
    for i in range(N_PERM):
        r,_ = rotate(train,ref[rng.permutation(len(ref))])
        # Multiply in the same order and precision as the observed test.
        delta = assignment(query@r,axes,group)
        trials[i] = 2*credit(delta.sum(1))
    return trials


def main(panel,banks,old,l4,tok,out):
    stamp = clean()
    for root,pin in ((panel,PANEL),(banks,digest(L6/"banks/manifest.json")),
                     (old,digest(OLD/"panels/manifest.json")),(l4,digest(OLD/"banks/manifest.json"))):
        assert digest(root/"manifest.json")==pin
        verify(root)
    assert digest(tok)==SOURCES["gpt2_tokenizer.json"]
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,protocol=digest(HERE/"PROTOCOL.md"),
        panel=PANEL,banks=digest(banks/"manifest.json"),old=digest(old/"manifest.json"),
        l4=digest(l4/"manifest.json"),tokenizer=digest(tok),arms=ARMS,views=VIEWS,
        groups=GROUPS,labels=LABELS,seed=PERM_SEED,n_permutations=N_PERM,tolerance=TOL,
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    pairs = json.loads((panel/"pairs.json").read_text())
    test,all_groups = layout(pairs)
    group = all_groups[test]
    with np.load(panel/"physical.npz") as raw:
        calibrated = direct(pairs,raw,test,all_groups)
        indices = (2*test[:,None]+[0,1]).ravel()
        live,fixed = raw["live"][indices],raw["fixed"][indices]
    np.savez_compressed(out/"direct.npz",test=test,group=group,scores=calibrated)
    strings,look = probes()
    hist = json.loads((old/"texts.json").read_text())
    info = {}
    for source in REFS:
        with np.load(old/"physical.npz") as data:
            train,query,static = physical_chart(data[source],live,fixed,128)
        refs = hist[source]
        assert len(refs)==len(train)==4096
        mat,ids,info[source] = encode(refs+strings,tok,l4,banks)
        token_ids = sentence_checks(strings,look,tok,ids)
        wrong = np.random.default_rng(SEED+len(train)).permutation(len(train))
        for rep,domain in ARMS:
            k = tag(rep,domain)
            start = time.monotonic()
            if domain=="counts":
                y = rows(mat.toarray())
            else:
                with np.load(banks/(k+".npz")) as bank:
                    pos = np.searchsorted(bank["ids"],ids)
                    np.testing.assert_array_equal(bank["ids"][pos],ids)
                    y = rows(mat@table(bank["code"][pos],4096))
            a,b,n,r = text_chart(y[:4096],y[4096:],128)
            assert r>=128 and np.min(n)>1e-14
            ref = unit(a)
            vectors = differences(b/n,look)
            rot,_ = rotate(train,ref)
            sham,_ = rotate(train,ref[wrong])
            preds = (query@rot,static@rot,query@sham)
            payload = {}
            for style in LABELS:
                for j,view in enumerate(("role","pooled","reverse_pool")):
                    axes = np.stack([vectors[style,g][j] for g in GROUPS])
                    v = np.stack([assignment(q,axes,group) for q in preds])
                    assert np.isfinite(v).all()
                    payload[style+"_"+view] = v
                    if j==0 and style=="names" and source=="prose" and domain=="chemistry":
                        payload["permutation_twice_credit"] = permutations(train,ref,query,axes,group)
            np.savez_compressed(out/(source+"_"+k+".npz"),**payload)
            print(source,k,round(time.monotonic()-start,2),flush=True)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
             probes=strings,token_ids=token_ids,coverage=info))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
