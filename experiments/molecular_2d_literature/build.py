"""Build journal atlases with the L4 spectral estimator and an article-level order control."""
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer

from experiments.build_platonic_atlas_v2 import _rand_svd_linop, build_shifted_ppmi_win5
from experiments.molecular_2d_domain.corpus import VOCAB, TIER
from experiments.molecular_2d_zeronn.atlas import pack
from experiments.molecular_2d_matrix.prepare import SOURCES, clean, digest, save
from experiments.molecular_2d_matrix.graph import verify
from .corpus import GROUPS, KEYS
from .panel import OLD

HERE = Path(__file__).parent
GRID = [(n,r,d) for n in (100,10) for r in "ab" for d in
        (("chemistry","general","scrambled") if n==100 else GROUPS)]
GRID += [(200,"ab",d) for d in GROUPS]


def compile_window(lib):
    subprocess.run(["clang++","-std=c++17","-O3","-ffp-contract=off","-fPIC",
                    "-shared",str(HERE/"window.cpp"),"-o",str(lib)],check=True)


def counts(lib,ids,end,v=VOCAB):
    a = np.ascontiguousarray(ids,dtype=np.uint16)
    b = np.ascontiguousarray(end,dtype=np.int32)
    if a.max()>=v or b[0]<=0 or b[-1]!=len(a) or (np.diff(b)<=0).any():
        raise ValueError("Token or article boundaries")
    fn = ct.CDLL(str(lib))
    ip,fp = ct.POINTER(ct.c_int),ct.POINTER(ct.c_float)
    rows,cols,vals = ip(),ip(),fp()
    fn.count5.argtypes = [ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,
                           ct.POINTER(ip),ct.POINTER(ip),ct.POINTER(fp)]
    fn.count5.restype = ct.c_void_p
    fn.release_counts.argtypes = [ct.c_void_p]
    fn.release_counts.restype = None
    h = fn.count5(v,a.ctypes.data,len(a),b.ctypes.data,len(b),
                  ct.byref(rows),ct.byref(cols),ct.byref(vals))
    try:
        indptr = np.ctypeslib.as_array(rows,(v+1,)).copy()
        k = int(indptr[-1])
        data = np.ctypeslib.as_array(vals,(k,)).copy()
        idx = np.ctypeslib.as_array(cols,(k,)).copy()
        return csr_matrix((data,idx,indptr),shape=(v,v))
    finally:
        fn.release_counts(h)


def word_starts(tok):
    vocab = json.loads(tok.read_bytes())["model"]["vocab"]
    is_start = np.zeros(VOCAB,bool)
    for token,i in vocab.items():
        is_start[i] = token.startswith("Ġ")  # GPT-2 ByteLevel U+0020
    return is_start


def reorder_words(x,end,boundary,seed):
    """Permute complete whitespace-delimited units within article, preserving token runs."""
    rng = np.random.default_rng(seed)
    start = 0
    for stop in end:
        seq = x[start:stop]
        begins = np.flatnonzero(boundary[seq])
        # Keep the last fragment at the end in case of budget truncation.
        if len(begins)>2:
            order = rng.permutation(len(begins)-1)
            starts = begins[order]
            lengths = np.diff(begins)[order]
            new = np.r_[0,np.cumsum(lengths)[:-1]]
            indices = np.arange(begins[-1]-begins[0])+np.repeat(starts-new,lengths)
            seq[begins[0]:begins[-1]] = seq[indices]
        start = stop


def articles(src,n,rep,domain,boundary):
    chunks,ends = [],[]
    offset = 0
    for r in rep:
        group = "chemistry" if domain=="scrambled" else domain
        with np.load(src/f"{group}_{r}.npz") as z:
            ids = z["token"][:n*10**6//len(rep)]
            e = z["end"]
            ends.append(offset+np.r_[e[e<len(ids)],len(ids)])
            chunks.append(ids)
            offset += len(ids)
    if offset!=n*10**6:
        raise ValueError("Budget mismatch")
    ids,end = np.concatenate(chunks),np.concatenate(ends)
    freq = np.bincount(ids,minlength=VOCAB)
    if domain=="scrambled":
        reorder_words(ids,end,boundary,891629+ord(rep))
        np.testing.assert_array_equal(freq,np.bincount(ids,minlength=VOCAB))
    return ids,end,freq


def train(src,vocab,out,boundary,n,rep,domain):
    tag = f"{n}{rep}_{domain}"
    start = time.monotonic()
    ids,end,freq = articles(src,n,rep,domain,boundary)
    c = counts(out/"window.so",ids,end)
    del ids
    m = build_shifted_ppmi_win5(c,shift_k=5.)
    del c
    active = np.flatnonzero((m.getnnz(axis=0)>0)|(m.getnnz(axis=1)>0))
    m = m[active][:,active]
    ok = (m.getnnz(axis=0)>0)&(m.getnnz(axis=1)>0)
    print(tag,"counted",m.nnz,round(time.monotonic()-start,2),flush=True)
    mt = m.T.tocsr()
    u,s,vt = _rand_svd_linop(lambda x:m@x,lambda x:mt@x,*m.shape,rank=1024,n_iter=4,seed=42)
    code = pack(u,s,vt,2048)
    if s[-1]<=0 or not np.isfinite(code).all():
        raise ValueError("Invalid spectrum")
    # Hash the entire dictionary. Keep only the vocabulary needed to replay every readout.
    take = np.isin(active,vocab)
    np.savez(out/(tag+".npz"),ids=active[take],code=code[take],positive=ok[take],freq=freq,singular=s)
    record = dict(tokens=int(freq.sum()),articles=len(end),active=len(active),positive=int(ok.sum()),
                  selected=int(take.sum()),nnz=m.nnz,full_code=sha256(code.tobytes()).hexdigest(),
                  ids=sha256(active.tobytes()).hexdigest(),sha256=digest(out/(tag+".npz")))
    save(out/(tag+".json"),record)
    print(tag,"done",round(time.monotonic()-start,2),flush=True)
    return record


def vocabulary(old,panel,tok):
    data = json.loads((old/"texts.json").read_bytes())
    texts = data["prose"]+data["query"][:512]+data["chebi"]+data["ncit"]
    texts += [json.loads(r)[2] for r in (panel/"queries.jsonl").read_text().splitlines()]
    enc = Tokenizer.from_file(str(tok)).encode_batch([" "+s for s in texts],add_special_tokens=False)
    return np.unique(np.concatenate([e.ids for e in enc]))


def main(src,old,panel,tok,out):
    stamp = clean()
    for root in (src,old,panel):
        verify(root)
    if digest(old/"manifest.json")!=digest(OLD/"panels/manifest.json") or digest(tok)!=SOURCES["gpt2_tokenizer.json"]:
        raise ValueError("L4 input")
    if digest(panel/"manifest.json")!=json.loads((src/"lock.json").read_text())["panel"]:
        raise ValueError("Panel changed")
    seen,keys = set(),set()
    for key in KEYS:
        for pmc,h,_ in json.loads((src/(key+".json")).read_bytes()):
            if pmc in seen or h in keys:
                raise ValueError("Duplicate article")
            seen.add(pmc)
            keys.add(h)
    vocab = vocabulary(old,panel,tok)
    out.mkdir()
    compile_window(out/"window.so")
    save(out/"lock.json",dict(tier=TIER,commit=stamp,corpus=digest(src/"manifest.json"),grid=GRID,
         panel=digest(panel/"manifest.json"),vocabulary=len(vocab)))
    boundary = word_starts(tok)
    with ProcessPoolExecutor(3) as pool:
        jobs = {f"{n}{r}_{d}":pool.submit(train,src,vocab,out,boundary,n,r,d) for n,r,d in GRID}
        report = {k:v.result() for k,v in jobs.items()}
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),banks=report))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
