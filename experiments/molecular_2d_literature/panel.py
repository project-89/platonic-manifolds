"""Freeze new structure queries before reading any literature alignment scores."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from rdkit import Chem, DataStructs as DS

from experiments.molecular_2d_matrix.prepare import (
    ROOT, SOURCES, clean, components, digest, features, save, screen)
from experiments.molecular_2d_matrix.graph import verify, K
from experiments.molecular_2d_multiview.prepare import history
from experiments.molecular_2d_replication.inventory import exclusions
from experiments.molecular_2d_subspace import prepare as l3, study
from experiments.molecular_2d_domain.corpus import TIER

OLD = ROOT/"results/molecular_2d_domain"
PANELS = ("names","triples","replication_gpu","contrasts","differences","orientation",
          "properties","hydration","hydration_balance","hydration_external","hydration_multi")


def past(base,sub,mv,asp,rep):
    keys,scafs,texts = exclusions(base,sub,mv,asp)
    _,_,_,fps = history(base,sub)
    if digest(rep/"manifest.json")!=digest(ROOT/"results/molecular_2d_replication/panel/manifest.json"):
        raise ValueError("L3D split")
    verify(rep)
    structures = set()
    for folder in (mv/"panel",mv/"coverage",asp,rep):
        for line in (folder/"panel.jsonl").read_text().splitlines():
            row = json.loads(line)
            structures.add(row["smiles"])
            texts.update(l3.norm(row[t]) for t in ("s","f") if t in row)
    for name in PANELS:
        panel = ROOT/f"results/molecular_2d_{name}/panel/panel.json"
        structures.update(row["smiles"] for row in json.loads(panel.read_bytes())["rows"])
    for sm in sorted(structures):
        k,s,fp = components(Chem.MolFromSmiles(sm))
        keys.add(k)
        scafs.add(s)
        fps.append(fp)
    bits = np.load(base/"input/bits.npy")
    desc = np.load(base/"input/descriptors.npy")
    with np.load(sub/"queries.npz") as z:
        bits = np.vstack((bits,z["bits"]))
        desc = np.vstack((desc,z["descriptors"]))
    return keys,scafs,texts,fps,bits,desc


def main(base,sub,mv,asp,rep,old,out):
    stamp = clean()
    study.validate(base,sub)
    if digest(old/"manifest.json")!=digest(OLD/"panels/manifest.json"):
        raise ValueError("L4 input")
    verify(old)
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=TIER,l4=digest(old/"manifest.json"),
         inputs=SOURCES,multiview=digest(mv/"panel/manifest.json"),aspects=digest(asp/"manifest.json"),
         l3d=digest(rep/"manifest.json"),l3a=digest(sub/"manifest.json"),past=PANELS))
    keys,scafs,texts,fps,bits,desc = past(base,sub,mv,asp,rep)
    past_size = len(keys)
    lib = out/"query.so"
    subprocess.run(["clang++","-O3","-ffp-contract=off","-std=c++17","-shared",
        "-fPIC","-pthread",str(Path(l3.__file__).with_name("query.cpp")),"-o",str(lib)],check=True)
    chosen,peaks,other = [],[],[]
    with ProcessPoolExecutor(3) as pool:
        for i,batch in enumerate(l3.batches(base,"description")):
            if i<13:
                continue
            valid = [(r,fp) for z in pool.map(screen,batch,chunksize=48) if z
                     for r,fp in [z] if r[0]==r[3] and r[4] and r[3] not in keys
                     and r[4] not in scafs and l3.norm(r[2]) not in texts]
            if not valid:
                continue
            q = np.zeros((len(valid),536),np.uint8)
            for j,(_,fp) in enumerate(valid):
                q[j,:256] = np.frombuffer(DS.BitVectToBinaryText(fp),np.uint8)
            _,_,near = l3.external(lib,np.vstack((bits,q)),np.vstack((desc,np.zeros((len(q),15)))),
                                   len(bits),K+1)
            for (r,fp),mx in zip(valid,near):
                if mx>=.4 or r[3] in keys or r[4] in scafs or l3.norm(r[2]) in texts:
                    continue
                alt = max(DS.BulkTanimotoSimilarity(fp,fps))
                if alt>=.4:
                    continue
                keys.add(r[3])
                scafs.add(r[4])
                texts.add(l3.norm(r[2]))
                fps.append(fp)
                peaks.append(mx)
                other.append(alt)
                chosen.append(r)
                if len(chosen)==512:
                    break
            print(i+1,len(chosen),flush=True)
            if len(chosen)==512:
                break
        if len(chosen)<256:
            raise ValueError("Less than one fresh panel")
        n = len(chosen)//256*256
        rows = chosen[:n]
        raw = list(pool.map(features,rows,chunksize=20))
    qb = np.zeros((n,536),np.uint8)
    for j,(packed,_) in enumerate(raw):
        qb[j,:len(packed)] = np.frombuffer(packed,np.uint8)
    qd = np.stack([r[1] for r in raw])
    j,w,near = l3.external(lib,np.vstack((bits,qb)),np.vstack((desc,qd)),len(bits),l3.N)
    np.testing.assert_array_equal(near,peaks[:n])
    ref,x,f,motion = study.molecular(base,{"j":j,"w":w},out)
    with np.load(old/"physical.npz") as z:
        np.testing.assert_array_equal(z["prose"],ref["prose"])
    np.savez(out/"physical.npz",live=x,fixed=f,desc=qd,j=j,w=w,peak=near,other=other[:n])
    with (out/"queries.jsonl").open("x") as fp:
        for r in rows:
            print(json.dumps(r),file=fp)
    save(out/"selection.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
          historical_keys=past_size,eligible_at_stop=len(chosen),n=n,edge_motion=motion,
          max_similarity=float(max(max(peaks[:n]),max(other[:n]))),keys=[r[3] for r in rows]))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
