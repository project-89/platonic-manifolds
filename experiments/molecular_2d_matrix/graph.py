"""Build exact E7c top-25 graphs, without embedding or outcome access."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix

from .prepare import clean, digest, save

SIZES = (1280, 5000, 10000, 50000, 100000)
WIDTHS = (128, 256, 512, 1024, 2048)
TASKS = ("iupac", "prose", "drug")
K = 25


def build(dst):
    subprocess.run(["clang++", "-O3", "-ffp-contract=off", "-std=c++17", "-shared",
                    "-fPIC", "-pthread", str(Path(__file__).with_name("nearest.cpp")),
                    "-o", str(dst)], check=True)


def nearest(lib, bits, desc, n, workers):
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    x = np.ascontiguousarray((desc-desc[:n].mean(0))/np.maximum(desc[:n].std(0), 1e-6))
    if (bits.shape != (len(x), 536) or x.shape[1:] != (15,) or x.dtype != np.float64
            or not K < n <= len(x) or workers < 1 or not np.isfinite(x).all()):
        raise ValueError("Unexpected data layout")
    j = np.empty((len(bits), K), np.int32)
    w = np.empty(j.shape, float)
    mx = np.empty(len(x))
    fn = ctypes.CDLL(str(lib.resolve())).nearest
    fn.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*5
    fn.restype = None
    fn(n, len(x), workers, *(a.ctypes.data for a in (bits, x, j, w, mx)))
    if np.any(j[:n] == np.arange(n)[:, None]) or np.min(w) <= 0 or not np.isfinite(w).all():
        raise ValueError("Invalid top-25 support")
    return j, w, mx


def operators(j, w, n):
    a = csr_matrix((w[:n].ravel(), j[:n].ravel(), np.arange(n+1)*K), shape=(n,n))
    sym = a.maximum(a.T)
    rev = np.asarray(sym.sum(1)).ravel()**-.5
    m = sym.multiply(rev[:, None]).multiply(rev[None, :]).tocsr()
    cross = (w / np.sqrt(w.sum(1, keepdims=True))) * rev[j]
    return ((m+m.T)*.5).tocsr(), cross


def parity(bits, desc, n, j, w):
    # Independent, exhaustive vectorized calculation on 16 rows per graph.
    ids = np.linspace(0, len(j)-1, 16).astype(int)
    sim = np.zeros((len(ids), n))
    for l, r, weight in [(0,256,.45), (256,512,.25), (512,536,.20)]:
        data = bits[:,l:r]
        pop = np.bitwise_count(data[:n]).sum(1)
        for row, q in zip(sim, ids):
            inter = np.bitwise_count(data[:n] & data[q]).sum(1)
            union = pop + np.bitwise_count(data[q]).sum() - inter
            row += weight * np.divide(inter, union, out=np.ones(n), where=union>0)
    x = (desc-desc[:n].mean(0))/np.maximum(desc[:n].std(0), 1e-6)
    sim += .10*np.exp(-cdist(x[ids], x[:n], "sqeuclidean")/30)
    for row, q in zip(sim, ids):
        if q < n:
            row[q] = 0
    err = np.max(abs(np.sort(sim, axis=1)[:, :-K-1:-1] - w[ids]))
    np.testing.assert_allclose(np.take_along_axis(sim, j[ids], axis=1), w[ids], atol=2e-14, rtol=0.)
    if err > 2e-14:
        raise ValueError("Top-25 score mismatch")
    return float(err)


def check_split(inp, bounds):
    records = [json.loads(r) for r in (inp/"cohort.jsonl").read_text().splitlines()]
    for t in TASKS:
        train = records[slice(*bounds[t+"_train"])]
        test = records[slice(*bounds[t+"_test"])]
        graph = records[:SIZES[-1]]
        for field in (3, 4):
            if ({r[field] for r in test} & {r[field] for r in train+graph}) - {""}:
                raise ValueError("Connectivity or scaffold overlap")


def verify(inp):
    for name, pin in json.loads((inp/"manifest.json").read_bytes()).items():
        if digest(inp/name) != pin:
            raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    inp, out = args.src, args.dest
    commit = clean()
    verify(inp)
    bounds = json.loads((inp/"bounds.json").read_bytes())
    check_split(inp, bounds)
    out.mkdir(exist_ok=False)
    save(out/"lock.json", dict(commit=commit, input_sha256=digest(inp/"manifest.json")))
    lib = out/"libnearest.so"
    build(lib)
    bits = np.load(inp/"bits.npy")
    desc = np.load(inp/"descriptors.npy")
    summary = {}
    for n in SIZES:
        tick = time.monotonic()
        rows = np.r_[:n, SIZES[-1]:len(bits)]
        b, d = bits[rows], desc[rows]
        j, w, mx = nearest(lib, b, d, n, args.workers)
        peaks = {k:float(mx[np.array(range(*v))-SIZES[-1]+n].max())
                 for k,v in bounds.items() if k.endswith("_test")}
        if max(peaks.values()) >= .4:
            raise ValueError("Held-out ECFP4 overlap")
        err = parity(b, d, n, j, w)
        path = out/f"g{n}.npz"
        with path.open("xb") as f:
            np.savez(f, j=j, w=w, mx=mx)
        summary[str(n)] = dict(sha256=digest(path), parity=err, peaks=peaks)
        print(n, round(time.monotonic()-tick, 3), err, peaks, flush=True)
    save(out/"summary.json", summary)
    save(out/"manifest.json", {f.name:digest(f) for f in sorted(out.iterdir()) if f.suffix!=".so"})


if __name__ == "__main__":
    main()
