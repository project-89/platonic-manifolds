"""M3D-15. Seal the starting measurements and forecasts before the first held-out transverse probe."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import tempfile
import time

import numpy as np
import scipy

from .adapter import HERE, ROOT, RESULTS, digest, require
from .native_run import TIER, check, encode
from .response_force import LARGE, Instrument
from .response_observations import audit_log, stress, withheld
from .response_run import pack
from .offset_atlas import (ARMS, LEVELS, SEED, SHUFFLE, starts, blind, describe, fit,
                           libraries, queries, split)
from .offset_score import LIBRARIES, assess
from .tension_paths import fixed, fixed_value
from .tension_run import large_side

PLAN = "ec0d0b4f92b1a67ed0df3db3f852c0d88403fc73"
OUT = RESULTS/"offset01"
FILES = ("OFFSET_PROTOCOL.md", "offset_inputs.sha256", "lean/Offset.lean",
         "offset_score.py", "offset_atlas.py", "offset_run.py", "test_offset.py",
         "test_offset_score.py", "OFFSET_REVIEW_R1.md")
PRE = ("axial", "nominal", "nominal_small", "centers")
POST = ("large", "fixed", "small")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def lock():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    inputs = {}
    for line in (HERE / "offset_inputs.sha256").read_text().splitlines():
        checksum, name = line.split()
        require(digest(ROOT/name) == checksum, "Input drift "+name)
        inputs[name] = checksum
    local = [f for f in inputs if not f.startswith("../")]
    files = [str((HERE/f).relative_to(ROOT)) for f in FILES]
    git("ls-files", "--error-unmatch", "--", *files, *local)
    require(not git("status", "--porcelain", "--", *files, *local), "Uncommitted study files")
    git("diff", "--exit-code", PLAN, "HEAD", "--", *files[:2], *local)
    rev = git("log", "-1", "--format=%H", "--", *files)
    git("diff", "--exit-code", rev, "--", *files, *local)
    return dict(tier=TIER, plan=PLAN, commit=rev, tree=git("rev-parse", rev+"^{tree}"),
                sources={f: digest(ROOT/f) for f in files}, inputs=inputs, seeds=[SEED, SHUFFLE],
                cases=queries(), libraries=libraries(), split=split(),
                cc=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), machine=platform.machine())


def targets(pre, post):
    audit = audit_log()
    checks = []
    values = {k: [] for k in ("large", "small", "fixed_length")}
    for i, case in enumerate(queries()):
        hi = pre["centers"][4+i]["center"]
        lo = pre["axial"][4+i]["center"]
        a, b, c = (post[k][i] for k in POST)
        require(all(row["case"] == case for row in (a, b, c)) and
                a["center"] == hi and c["center"] == lo, "Measurement center mismatch")
        k = withheld(a, audit)[0]
        diag = fixed_value(b, hi)
        alt = stress(hi) + diag["b"]
        gap = abs(k-alt)
        require(gap < 1e-4, "Fixed length and total response disagree")
        checks.append(dict(**diag, closure=gap))
        values["large"].append(k)
        values["fixed_length"].append(alt)
        values["small"].append(withheld(c, audit)[0])
    return values, dict(fixed=checks, maxima={k: max(v) for k, v in audit.items()})


def read(key):
    row = json.loads(gzip.decompress((OUT/(key+".json.gz")).read_bytes()))
    require(row["pre_run_bundle_sha256"] == digest(OUT/"lock.json"), "Mixed records")
    return row["data"]


def forecasts():
    pre = {k: read(k) for k in PRE}
    view, maps = describe(pre), read("maps")
    pred = blind(view["views"], maps, view["b0"])
    require(dict(**view, predictions=pred) == read("forecasts"), "Forecast drift")
    return pre, maps, pred


def reconstruct():
    pre, maps, pred = forecasts()
    truth, audit = targets(pre, {k: read(k) for k in POST})
    diag = {l: {lib: {a: {k: maps["fits"][l][lib][a][k]
                          for k in ("steps", "pr", "stop", "converged", "gradient")}
                      for a in ARMS} for lib in LIBRARIES} for l in LEVELS}
    results = {name: assess(pred["small" if name == "small" else "large"], y)
               for name, y in truth.items()}
    return dict(tier=TIER, pre_run_bundle_sha256=digest(OUT/"lock.json"), checks=audit,
                fits=diag, ids=[c["id"] for c in queries()], **results)


def confirm_blind():
    """Do not open the measurement phase until blind files have their own clean commit."""
    names = ["blind.sha256"]
    for line in (OUT/"blind.sha256").read_text().splitlines():
        checksum, name = line.split()
        require(digest(OUT/name) == checksum, "Blind receipt drift "+name)
        names.append(name)
    files = [str((OUT/name).relative_to(ROOT)) for name in names]
    git("ls-files", "--error-unmatch", "--", *files)
    require(not git("status", "--porcelain", "--", *files), "Commit the forecasts first")
    forecasts()
    return git("log", "-1", "--format=%H", "--", *files)


def phase(first, replay=False):
    start = time.perf_counter()
    stage = "blind" if first else "outcome"
    sealed = lock()
    if first and not replay:
        OUT.mkdir(exist_ok=False)
    bundle = sha256(encode(sealed)).hexdigest()
    hashes = {}

    def emit(name, data):
        path = OUT/name
        if replay:
            require(data == path.read_bytes(), "Replay mismatch "+name)
        else:
            with path.open("xb") as stream:
                stream.write(data)
        hashes[name] = sha256(data).hexdigest()

    if first:
        emit("lock.json", encode(sealed))
        print("Locked", bundle, flush=True)
    else:
        require(digest(OUT/"lock.json") == bundle, "Lock mismatch")
        print("Blind commit", confirm_blind(), flush=True)
        if not replay:
            require(not any((OUT/(k+".json.gz")).exists() for k in POST+("outcome_failure",)),
                    "Existing measurement or failure")

    def raw(key, data):
        emit(key+".json.gz", pack(dict(tier=TIER, pre_run_bundle_sha256=bundle, data=data)))
        print(key, inst.calls, "solves", round(time.perf_counter()-start, 2), "s", flush=True)

    pending = {}
    q, base = queries(), starts()
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        inst = Instrument(Path(work))

        def batch(name, items, fn):
            pending.clear()
            for case in (reversed(items) if replay else items):
                pending[case["id"]] = fn(inst, case)
            ordered = [pending[c["id"]] for c in items]
            raw(name, ordered)
            pending.clear()
            return ordered

        try:
            if first:
                pre = dict(axial=batch("axial", base+q, Instrument.stretch),
                           centers=batch("centers", base+q, lambda i, c: i.center(c, LARGE)[0]),
                           nominal=batch("nominal", base, fixed),
                           nominal_small=batch("nominal_small", base, Instrument.bend))
                view = describe(pre)
                maps = fit(view["views"], reverse=replay)
                raw("maps", maps)
                raw("forecasts", dict(**view, predictions=blind(view["views"], maps, view["b0"])))
                forecasts()
            else:
                batch("large", q, large_side)
                batch("fixed", q, fixed)
                batch("small", q, Instrument.bend)
                emit("summary.json", encode(reconstruct()))
            require(sealed == lock() and inst.calls == (332 if first else 288),
                    "Source or solve count changed")
        except Exception as error:
            if not replay:
                raw(stage+"_failure", dict(done=pending, calls=inst.calls, context=inst.context,
                    error=type(error).__name__, detail=str(error).splitlines()[0][:160]))
            raise
    if not replay:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit(stage+"_resources.json", encode(dict(tier=TIER, pre_run_bundle_sha256=bundle,
             kernel_sha256=inst.kernel, wall_seconds=time.perf_counter()-start,
             peak_rss_bytes=rss if platform.system()=="Darwin" else rss*1024,
             solves=inst.calls, fits=16 if first else 0, workers=1, blas_threads=1,
             accelerator=False, abstentions=0)))
        manifest = "".join(f"{h}  {f}\n" for f, h in hashes.items())
        if not first:
            manifest = ((OUT/"blind.sha256").read_text() +
                        digest(OUT/"blind.sha256")+"  blind.sha256\n"+manifest)
        emit("blind.sha256" if first else "receipts.sha256", manifest.encode())
    print(stage, "verified" if replay else "recorded", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("blind", "outcome", "verify", "summarize"))
    action = parser.parse_args().action
    if action in ("blind", "outcome"):
        phase(action == "blind")
    else:
        check(OUT)
        require(encode(lock()) == (OUT/"lock.json").read_bytes(), "Lock mismatch")
        if action == "verify":
            phase(True, replay=True)
            phase(False, replay=True)
        require(encode(reconstruct()) == (OUT/"summary.json").read_bytes(), "Summary drift")
        print("verified", digest(OUT/"summary.json"))
