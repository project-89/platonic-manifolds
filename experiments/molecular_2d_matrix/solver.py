"""Finite-step p=1/2 Capital with preconditioned Riemannian L-BFGS."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import time

import numpy as np

from experiments.molecular_2d_solvers.iterative import _lbfgs, _update, _rows, _unit
from .graph import SIZES, WIDTHS, operators, verify
from .prepare import SEED, clean, digest, save

STEPS = 12


def compile_ops(dst):
    subprocess.run(["clang++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared",
                    "-fPIC", "-pthread", str(Path(__file__).with_name("ops.cpp")),
                    "-o", str(dst)], check=True)


class Ops:
    def __init__(self, lib, workers=6):
        self.workers = workers
        self.dll = ctypes.CDLL(str(lib.resolve()))
        for name, count in [("apply", 5), ("secular", 4)]:
            fn = getattr(self.dll, name)
            fn.restype = None
            fn.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*count

    def apply(self, k, z):
        z = np.ascontiguousarray(z, dtype="f")
        n, d = k.shape[0], z.shape[1]
        if k.shape[1] != len(z) or k.format != "csr" or n*d >= 2**31:
            raise ValueError("Expected CSR operator aligned with rows")
        out = np.empty((n,d), "f")
        args = [np.ascontiguousarray(t, dtype="i") for t in (k.indptr, k.indices)]
        args += [np.ascontiguousarray(k.data, dtype="f"), z, out]
        self.dll.apply(n, d, self.workers if n*d > 500000 else 1,
                       *(t.ctypes.data for t in args))
        return out

    def insert(self, spectrum, pull):
        b = np.ascontiguousarray(pull, dtype="f")
        e = np.ascontiguousarray(spectrum - spectrum.min(), dtype=float)
        n, d = b.shape
        if e.shape != (d,) or n*d >= 2**31:
            raise ValueError("Wrong covariance width")
        q, err = np.empty_like(b), np.empty(n)
        self.dll.secular(n, d, self.workers, *(a.ctypes.data for a in (e,b,q,err)))
        if not np.all(err < 2e-6) or not np.isfinite(q).all():
            raise ValueError("Local sphere solve failed or encountered a hard case")
        return q


def dot(x,y):
    return float(np.sum(_rows(x,y), dtype=float))


def evaluate(z,k,ops):
    pull = ops.apply(k,z)
    gram = z.T @ z
    i = dot(z,pull)
    pr = len(z)**2 / dot(gram,gram)
    gamma = i*pr/len(z)
    return i*pr**.5, i, pr, gamma, gram, pull


def solve(k, d, ops, steps=STEPS):
    """Identical 2048-column random stream at every N. No target data."""
    n = k.shape[0]
    z = np.empty((n,d), "f")
    rng = np.random.default_rng(SEED+1)
    for a in range(0,n,1024):
        z[a:a+1024] = rng.standard_normal((len(z[a:a+1024]),max(WIDTHS)),dtype="f")[:,:d]
    for _ in range(2):
        z += ops.apply(k,z)
    z = _unit(z)
    deg = np.asarray(k.sum(1), dtype="f")
    rms = float(np.linalg.norm(k.data))/n**.5
    history, trace = [], []
    obj, i, pr, gamma, gram, g = evaluate(z,k,ops)
    stop = "budget"
    old = None
    for step in range(steps+1):
        g -= z @ (gram * (gamma/n))
        g -= _rows(g,z)*z
        scale = max(abs(i)/n, rms)
        residual = float(np.sqrt(_rows(g,g).max()))/scale
        mult = 2*pr**.5
        g *= mult
        trace.append(dict(step=step, objective=obj, I=i, pr=pr, gamma=gamma,
                          relative_gradient=residual))
        if not np.isfinite(residual) or i <= 0:
            raise ValueError("Invalid Capital state")
        if residual <= 1e-5:
            stop = "tolerance"
            break
        if step == steps:
            break
        if old is not None:
            _update(history, *old, g)
            old = None
            history = history[-2:]
        inv = 1/(mult*(deg+gamma/d))
        direction = _lbfgs(g, history, inv)
        direction -= _rows(direction,z)*z
        slope = dot(g,direction)
        if not slope > 0:
            history.clear()
            direction = inv*g
            slope = dot(g,direction)
        for back in range(18):
            alpha = .5**back
            candidate = _unit(z+alpha*direction)
            trial = evaluate(candidate,k,ops)
            if trial[0]-obj >= 1e-4*alpha*slope:
                trace[-1]["backtracks"] = back
                break
            del trial, candidate
        else:
            stop = "rollback"
            break
        direction *= alpha
        old = z, candidate, direction, g
        z = candidate
        obj, i, pr, gamma, gram, g = trial
        del candidate, direction, trial
    return z, dict(stop=stop, trace=trace)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("graphs", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    stamp = clean()
    verify(args.graphs)
    out = args.out
    out.mkdir(exist_ok=False)
    lock = out/"lock.json"
    save(lock, dict(commit=stamp, graphs=digest(args.graphs/"manifest.json"),
                    sizes=SIZES, dimensions=WIDTHS, steps=STEPS, seed=SEED+1))
    compile_ops(out/"ops.so")
    ops = Ops(out/"ops.so")
    for n in SIZES:
        with np.load(args.graphs/f"g{n}.npz") as data:
            k = operators(data["j"], data["w"], n)[0].astype("f")
        for d in WIDTHS:
            start = time.monotonic()
            z, diagnostics = solve(k,d,ops)
            tag = f"n{n}d{d}"
            path = out/(tag+".npy")
            with path.open("xb") as f:
                np.save(f,z)
            diagnostics.update(sha256=digest(path), pre_run_bundle_sha256=digest(lock))
            save(out/(tag+".json"), diagnostics)
            print(tag, diagnostics["stop"], round(diagnostics["trace"][-1]["relative_gradient"],6),
                  round(time.monotonic()-start,2), flush=True)
            del z
    save(out/"manifest.json", {f.name:digest(f) for f in sorted(out.glob("*.json"))})


if __name__ == "__main__":
    main()
