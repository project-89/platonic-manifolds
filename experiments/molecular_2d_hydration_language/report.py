"""Recompute I5K predictions and no-map geometry from paired trials."""
import argparse
import json
from pathlib import Path

import numpy as np

from .measure import ARMS,FAMILIES,PANELS,ROUTES,TEST,SEED,i,j,jr,inputs
from .prepare import HERE,TIER,digest,save

CONTROLS = ("ordinal","shared","counts","gaussian","permute")


def describe_trial(x):
    return dict(value=float(x[0]),swapped=float(x[1:].mean()),gain=float(x[0]-x[1:].mean()),
                tail=float(np.mean(x>=x[0]-1e-12)))


def geometry(path,indices):
    with np.load(path) as z:
        cka,equal,flips = z["cka"],z["equality"],z["flips"]
        np.testing.assert_array_equal(z["indices"],indices)
    expected = np.random.default_rng(SEED).integers(0,2,size=(999,len(indices)))
    np.testing.assert_array_equal(flips,np.vstack([np.zeros(len(indices),int),expected]))
    if cka.shape!=(3,1000,len(ARMS),4) or not np.isfinite(cka).all() or not np.isfinite(equal).all():
        raise ValueError("Geometry rows")
    out = {}
    for name,values in zip(("live","fixed","descriptors"),cka):
        # The shared one-hot kernel measures same-band membership only.
        same = values[:,ARMS.index("shared"),:][:,None,:]
        adjusted = values-same*equal[None,:,:]
        np.testing.assert_allclose(adjusted[:,ARMS.index("shared")],0,atol=1e-11)
        block = {}
        for key in ARMS+list(FAMILIES):
            ix = [ARMS.index(k) for k in FAMILIES.get(key,[key])]
            raw = values[:,ix].mean((1,2))
            residual = adjusted[:,ix].mean((1,2))
            block[key] = dict(raw=describe_trial(raw),after_equality=describe_trial(residual),
                              per_wording=values[0,ix].mean(0).tolist())
        out[name] = block
    return out


def score(arm,ix,w):
    margins,real,swapped,perm,prior = arm
    m = margins[:,ix]
    overall = jr.describe(m,w)
    per = perm[:,ix]@w
    acc = jr.credit(perm[:,ix])@w
    np.testing.assert_allclose([per.mean(),acc.mean()],[0,.5],atol=1e-11,rtol=0)
    rank = lambda values:int(np.sum(values>=values[0]-1e-10))
    overall["meaning_rank"] = rank(per)
    overall["accuracy_rank"] = rank(acc)
    overall["permutation_margins"] = per.tolist()
    overall["permutation_accuracy"] = acc.tolist()
    overall["previous_wording_accuracy"] = float(jr.credit(prior[:,ix].mean(0))@w)
    gains = (real[:,ix]-swapped[:,ix])@w
    overall["wordings"] = {}
    for key in TEST:
        use = np.array([r[1]==key for r in ROUTES])
        overall["wordings"][key] = dict(gain=float(gains[use].mean()),
            accuracy=float(jr.credit(real[use][:,ix].mean(0))@w),omit_gain=float(gains[~use].mean()))
    np.testing.assert_allclose(overall["gain"],gains.mean(),atol=1e-11)
    return overall,jr.credit(m)@w


def evaluate(arms,ix,w):
    detail,acc = {},{}
    for key,a in arms.items():
        detail[key],acc[key] = score(a,ix,w)
    for family,keys in FAMILIES.items():
        acc[family] = np.mean([acc[k] for k in keys],axis=0)
        detail[family] = dict(accuracy=float(acc[family][0]),shuffled_accuracy=float(acc[family][1:].mean()),
             range=np.quantile([acc[k][0] for k in keys],[0,1]).tolist())
    diff = {}
    for name in ("qwen","atlas"):
        diff[name] = {key:describe_trial(acc[name]-acc[key]) for key in CONTROLS}
        a = jr.credit(arms[name][0][0,ix])
        b = jr.credit(arms["ordinal"][0][0,ix])
        diff[name]["ordinal"].update(improved=int((a>b).sum()),worsened=int((a<b).sum()))
    return dict(indices=ix.tolist(),weights=w.tolist(),n=len(ix),detail=detail,contrasts=diff)


def verdict(panel,name):
    arm = panel["detail"][name]
    gates = dict(transfer=bool(jr.transfer(arm)),correct_meaning=arm["meaning_rank"]==1,
                 omissions=all(x["omit_gain"]>0 for x in arm["wordings"].values()))
    for k,x in panel["contrasts"][name].items():
        gates["beats_"+k] = x["value"]>1e-10 and x["gain"]>0 and x["tail"]<=.05
    return dict(gates=gates,language_advantage=all(gates.values()))


def summary(src):
    lock = json.loads((src/"lock.json").read_bytes())
    if digest(src/"pre.json")!=lock["pre_run_bundle_sha256"]:
        raise ValueError("Pre-run pin")
    for name,sha in lock["files"].items():
        if digest(src/name)!=sha:
            raise ValueError(name)
    g,v,_,bands,x,_ = inputs()
    with np.load(src/"setup.npz") as z:
        for k,val in dict(bands=bands,arms=ARMS,swaps=i.old.signs(),routes=ROUTES,permutations=i.PERMS).items():
            np.testing.assert_array_equal(z[k],val)
        np.testing.assert_allclose(z["chart"],x,rtol=0,atol=1e-12)
    arms = {}
    n = len(bands)-i.N
    for name in ARMS:
        with np.load(src/(name+".npz")) as z:
            a = [z[k] for k in ("margins","actual","swapped","permutations","prior")]
        if any(t.shape!=(r,n) or not np.isfinite(t).all() for t,r in zip(a,(1000,16,16,24,12))):
            raise ValueError(name)
        np.testing.assert_allclose(a[0][0],a[1].mean(0),atol=1e-11,rtol=0)
        np.testing.assert_allclose(a[0][1:].mean(0),a[2].mean(0),atol=1e-11,rtol=0)
        np.testing.assert_allclose(a[0][0],a[3][0],atol=1e-11,rtol=0)
        arms[name] = a
    panels,cka = {},{}
    for key,ix,w in jr.samples(g,v):
        panels[key] = evaluate(arms,ix,w)
        if key in PANELS:
            cka[key] = geometry(src/(key+"_geometry.npz"),ix)
    return dict(tier=TIER,seal=digest(src/"lock.json"),panels=panels,geometry=cka,
                decisions={k:verdict(panels["fresh"],k) for k in ("qwen","atlas")})


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path",nargs="?",type=Path,default=HERE/"scores")
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    body = summary(args.path)
    out = args.path/"report.json"
    if args.write:
        if out.exists():
            raise FileExistsError(out)
        save(out,body)
    if out.read_text()!=json.dumps(body,sort_keys=True,indent=1,allow_nan=False)+"\n":
        raise ValueError("Summary recomputation changed")
    print(body["decisions"])
