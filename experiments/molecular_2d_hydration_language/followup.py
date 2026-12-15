"""Post hoc. Keep the locked wordings and compare the actual 2D charts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .measure import i,j,jr,ARMS,PANELS,inputs,transfer,hollow
from .report import score,describe_trial
from .prepare import HERE,TIER,clean,digest,save

VIEWS = ("raw","fixed")
TARGETS = ("qwen","atlas","ordinal")


def remove_order(labels,words,cka):
    ident = hollow(np.eye(5)[labels])
    ordinal = hollow(labels[:,None].astype(float))
    orth = ordinal-np.sum(ordinal*ident)*ident
    orth /= np.linalg.norm(orth)
    np.testing.assert_allclose(np.sum(orth*ident),0,atol=1e-11)
    e = cka[:,:,ARMS.index("shared")]
    o = (cka[:,:,ARMS.index("ordinal")]-e*np.sum(ordinal*ident))/np.sum(ordinal*orth)
    out = {}
    for target in TARGETS:
        y = np.stack([hollow(v[labels]) for v in words[target][4:]])
        x = cka[:,:,ARMS.index(target)]
        res = x-e*np.einsum("kij,ij->k",y,ident)-o*np.einsum("kij,ij->k",y,orth)
        out[target] = res.mean(-1)
    np.testing.assert_allclose(out["ordinal"],0,atol=1e-11)
    return out


def run(dest):
    stamp = clean()
    g,v,_,bands,_,words = inputs()
    dest.mkdir()
    src = HERE/"scores"
    pins = json.loads((src/"lock.json").read_bytes())["files"]
    save(dest/"pre.json",dict(tier=TIER,post_hoc=True,commit=stamp,primary=digest(src/"lock.json"),
         protocol=digest(Path(__file__).with_name("FOLLOWUP.md"))))
    with np.load(j.HERE/"scores/charts.npz") as charts:
        for view in VIEWS:
            for name in TARGETS:
                result = transfer(charts[view],words[name],bands,i.old.signs(),1 if name=="ordinal" else 4)
                if name!="ordinal":
                    with np.load(j.HERE/"scores"/(name+"_"+view+".npz")) as z:
                        np.testing.assert_allclose(result["prior"],z["actual"],atol=1e-11,rtol=0)
                np.savez_compressed(dest/(view+"_"+name+".npz"),**result)
    for key,ix,_ in jr.samples(g,v):
        if key in PANELS:
            filename = key+"_geometry.npz"
            if digest(src/filename)!=pins[filename]:
                raise ValueError(filename)
            with np.load(src/filename) as z:
                np.testing.assert_array_equal(ix,z["indices"])
                data = remove_order(bands[i.N:][ix].ravel(),words,z["cka"])
                np.savez_compressed(dest/filename,**data)
    save(dest/"lock.json",dict(tier=TIER,pre_run_bundle_sha256=digest(dest/"pre.json"),
         files={f.name:digest(f) for f in sorted(dest.glob("*.npz"))}))


def report(dest):
    seal = json.loads((dest/"lock.json").read_bytes())
    if digest(dest/"pre.json")!=seal["pre_run_bundle_sha256"]:
        raise ValueError("Pre-run seal")
    for name,sha in seal["files"].items():
        if digest(dest/name)!=sha:
            raise ValueError(name)
    out = dict(tier=TIER,post_hoc=True,seal=digest(dest/"lock.json"),transfer={},geometry={})
    g,v,*_ = inputs()
    for k,ix,w in jr.samples(g,v):
        if k in PANELS:
            with np.load(dest/(k+"_geometry.npz")) as z:
                out["geometry"][k] = {name:{view:describe_trial(x) for view,x in
                    zip(("live","fixed","descriptors"),z[name])} for name in ("qwen","atlas")}
        out["transfer"][k] = {}
        for view in VIEWS:
            for name in TARGETS:
                tag = view+"_"+name
                with np.load(dest/(tag+".npz")) as z:
                    a = [z[key] for key in ("margins","actual","swapped","permutations","prior")]
                if not all(np.isfinite(x).all() for x in a):
                    raise ValueError(tag)
                out["transfer"][k][tag] = score(a,ix,w)[0]
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run",type=Path)
    path = cli.parse_args().run
    if path is None:
        path = HERE/"followup"
    else:
        run(path)
        save(path/"report.json",report(path))
    result = report(path)
    if (path/"report.json").read_text()!=json.dumps(result,sort_keys=True,indent=1,allow_nan=False)+"\n":
        raise ValueError("Recomputation changed")
    for k in PANELS:
        print(k,result["geometry"][k]["atlas"]["live"])
        for tag,m in result["transfer"][k].items():
            print(tag,*(round(m[f],5) for f in ("raw_credit","accuracy","previous_wording_accuracy","tail")))
