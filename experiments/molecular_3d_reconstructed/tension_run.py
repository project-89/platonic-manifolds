"""M3D-12. Predict before generating any new transverse label. Single local worker."""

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
from .response_force import LARGE, Instrument, cases, transverse
from .response_observations import audit_log, stress, withheld
from .response_run import pack
from .tension_atlas import (ARMS, LEVELS, SEED, SHUFFLE, assess, blind, describe, fit,
                            fresh_cases, ordered_refs, prior, seals)
from .tension_paths import axial_mode, axial_value, fixed, fixed_value

PLAN = "5bc0867acf87d1cf4e13e106fae495051606d2c5"
OUT = RESULTS/"tension01"
FILES = ("TENSION_PROTOCOL.md", "tension_inputs.sha256", "lean/Tension.lean",
         "tension_paths.py", "tension_score.py", "tension_atlas.py", "tension_run.py",
         "test_tension.py", "test_tension_paths.py", "test_tension_score.py", "TENSION_REVIEW_R1.md")
PRE = ("reference_large", "reference_along", "stretch", "centers")
POST = ("large", "fixed", "small", "along")


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    inputs = {}
    for line in (HERE / "tension_inputs.sha256").read_text().splitlines():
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
                cases=fresh_cases(), split=seals(cases(), fresh_cases()),
                cc=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), machine=platform.machine())


def large_side(inst, case):
    row, probe = inst.center(case, LARGE)
    v = transverse(np.array(row["masses"]), (0., 1., 0.))
    require(np.all(v[:, 0] == 0.) and abs(v[1, 1]-v[0, 1]-1) < 1e-12,
            "Non-transverse probe")
    row["side"] = [probe(v, h) for h in (.004, .002)]
    return row


def observed(pre):
    axial, side, known = prior()
    return describe(axial + pre["stretch"],
                    dict(large=ordered_refs(known, pre["reference_large"]), small=side),
                    dict(large=pre["centers"], small=pre["stretch"]), pre["reference_along"])


def targets(pre, post):
    audit = audit_log()
    checks = []
    values = {k: [] for k in ("large", "small", "fixed_length", "along")}
    for i, case in enumerate(fresh_cases()):
        hi, lo = pre["centers"][i]["center"], pre["stretch"][i]["center"]
        a, b, c, d = (post[k][i] for k in POST)
        require(all(row["case"] == case for row in (a, b, c, d)) and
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
        values["along"].append(axial_value(d, lo))
    return values, dict(fixed=checks, maxima={k: max(v) for k, v in audit.items()})


def reconstruct(folder):
    bundle = digest(folder/"lock.json")

    def read(name):
        record = json.loads(gzip.decompress((folder/(name+".json.gz")).read_bytes()))
        require(record["pre_run_bundle_sha256"] == bundle, "Pre-run lock mismatch")
        return record["data"]

    pre = {k: read(k) for k in PRE}
    view, maps = observed(pre), read("maps")
    pred = blind(view, maps)
    require(dict(view=view, predictions=pred) == read("forecasts"), "Forecast reconstruction drift")
    post = {k: read(k) for k in POST}
    truth, audit = targets(pre, post)
    diag = {level: {arm: {k: maps["fits"][level][arm][k]
                           for k in ("steps", "pr", "stop", "converged", "gradient")}
                    for arm in ARMS} for level in LEVELS}
    return dict(tier=TIER, pre_run_bundle_sha256=bundle, checks=audit, fits=diag,
                ids=[c["id"] for c in fresh_cases()], **assess(view, pred, truth))


def run(record):
    start = time.perf_counter()
    sealed = lock()
    if record:
        OUT.mkdir(exist_ok=False)
    else:
        check(OUT)
    hashes = {}

    def emit(name, data):
        path = OUT/name
        if record:
            with path.open("xb") as stream:
                stream.write(data)
        else:
            require(data == path.read_bytes(), "Replay mismatch "+name)
        hashes[name] = sha256(data).hexdigest()

    emit("lock.json", encode(sealed))
    bundle = hashes["lock.json"]
    print("Locked", bundle, flush=True)

    def raw(key, data):
        emit(key+".json.gz", pack(dict(tier=TIER, pre_run_bundle_sha256=bundle, data=data)))
        print(key, inst.calls, "solves", round(time.perf_counter()-start, 2), "s", flush=True)

    pending = {}
    queries = fresh_cases()
    known = prior()[2]
    missing = [c for c in cases() if c["id"] not in known]
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        inst = Instrument(Path(work))

        def batch(name, items, fn):
            pending.clear()
            for case in (items if record else reversed(items)):
                pending[case["id"]] = fn(inst, case)
            ordered = [pending[c["id"]] for c in items]
            raw(name, ordered)
            pending.clear()
            return ordered

        try:
            pre = dict(reference_large=batch("reference_large", missing, large_side),
                       reference_along=batch("reference_along", cases(), axial_mode),
                       stretch=batch("stretch", queries, Instrument.stretch),
                       centers=batch("centers", queries, lambda i, c: i.center(c, LARGE)[0]))
            view = observed(pre)
            maps = fit(view, reverse=not record)
            raw("maps", maps)
            raw("forecasts", dict(view=view, predictions=blind(view, maps)))
            # Only now may the solver evaluate a new structure off the axis.
            batch("large", queries, large_side)
            batch("fixed", queries, fixed)
            batch("small", queries, Instrument.bend)
            batch("along", queries, axial_mode)
            summary = reconstruct(OUT)
            require(sealed == lock() and inst.calls == 767, "Source or solve count changed")
            emit("summary.json", encode(summary))
        except Exception as error:
            if record:
                raw("failure", dict(done=pending, calls=inst.calls, context=inst.context,
                                    error=type(error).__name__, detail=str(error).splitlines()[0][:160]))
            raise
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", encode(dict(tier=TIER, pre_run_bundle_sha256=bundle,
             kernel_sha256=inst.kernel, wall_seconds=time.perf_counter()-start,
             peak_rss_bytes=rss if platform.system()=="Darwin" else rss*1024,
             solves=inst.calls, fits=8, workers=1, blas_threads=1, accelerator=False, abstentions=0)))
        with (OUT/"receipts.sha256").open("x") as stream:
            for name, checksum in hashes.items():
                stream.write(f"{checksum}  {name}\n")
    check(OUT)
    print("recorded" if record else "verified", hashes["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "verify", "summarize"))
    action = parser.parse_args().action
    if action == "summarize":
        check(OUT)
        require(encode(lock()) == (OUT/"lock.json").read_bytes(), "Lock mismatch")
        require(encode(reconstruct(OUT)) == (OUT/"summary.json").read_bytes(), "Summary drift")
        print("verified", digest(OUT/"summary.json"))
    else:
        run(action == "record")
