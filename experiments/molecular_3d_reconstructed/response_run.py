"""M3D-11. Compute all axial-only maps, seal votes, then observe transverse forces."""

import argparse
import gzip
from hashlib import sha256
import json
import os
import platform
import resource
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import scipy

from .adapter import HERE, ROOT, RESULTS, digest, require
from .native_run import TIER, check, encode
from .response_atlas import measure
from .response_force import Instrument, cases
from .response_observations import calibration, validate, features, evaluate, sensitivity

PLAN = "58c30bab154c111ea0cba020ddc7abceae22e4cb"
FOLDER = RESULTS / "response01"
FILES = ("RESPONSE_PROTOCOL.md", "response_inputs.sha256", "lean/Response.lean",
         "response_force.py", "response_observations.py", "response_atlas.py", "response_score.py",
         "response_run.py", "test_response.py", "test_response_atlas.py", "test_response_score.py",
         "RESPONSE_REVIEW_R1.md")


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    inputs = {}
    for line in (HERE / "response_inputs.sha256").read_text().splitlines():
        checksum, name = line.split()
        require(digest(ROOT / name) == checksum, f"Input drift {name}")
        inputs[name] = checksum
    local = [name for name in inputs if not name.startswith("../")]
    sources = [str((HERE / f).relative_to(ROOT)) for f in FILES]
    git("ls-files", "--error-unmatch", "--", *sources, *local)
    require(not git("status", "--porcelain", "--", *sources, *local), "Uncommitted changes")
    git("diff", "--exit-code", PLAN, "HEAD", "--", *sources[:2], *local)
    rev = git("log", "-1", "--format=%H", "--", *sources)
    git("diff", "--exit-code", rev, "--", *sources, *local)
    cc = subprocess.check_output(["cc", "--version"], text=True).splitlines()[0]
    return dict(tier=TIER, plan=PLAN, commit=rev, tree=git("rev-parse", rev+"^{tree}"),
                sources={f: digest(ROOT/f) for f in sources}, inputs=inputs, cases=cases(), cc=cc,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), machine=platform.machine())


def pack(data):
    return gzip.compress(encode(data), compresslevel=6, mtime=0)


def reconstruct(folder):
    bundle = digest(folder / "lock.json")

    def read(key):
        body = json.loads(gzip.decompress((folder / (key+".json.gz")).read_bytes()))
        require(body["pre_run_bundle_sha256"] == bundle, "Receipt lock drift")
        return body["data"]

    dev, inputs, atlas, targets, larger = map(read, ("calibration", "axial", "maps", "side", "larger"))
    require([i["case"] for i in inputs] == cases() and features(inputs) == atlas["features"],
            "Geometry or measurement drift")
    return dict(tier=TIER, pre_run_bundle_sha256=bundle, calibration=validate(dev),
                basis=sensitivity(targets, larger), **evaluate(inputs, atlas["folds"], targets))


def run(record):
    start = time.perf_counter()
    sealed = lock()
    if record:
        FOLDER.mkdir(exist_ok=False)
    else:
        check(FOLDER)
    hashes = {}

    def emit(name, data):
        path = FOLDER / name
        if record:
            with path.open("xb") as stream:
                stream.write(data)
        else:
            require(data == path.read_bytes(), "Replay mismatch " + name)
        hashes[name] = sha256(data).hexdigest()

    emit("lock.json", encode(sealed))
    bundle = hashes["lock.json"]
    print("Locked", bundle, flush=True)

    def raw(name, data):
        emit(name+".json.gz", pack(dict(tier=TIER, pre_run_bundle_sha256=bundle, data=data)))
        print(name, hashes[name+".json.gz"], flush=True)

    frames = cases()
    with TemporaryDirectory(dir=FOLDER) as work:
        from pathlib import Path
        inst = Instrument(Path(work))
        partial = []
        try:
            dev = calibration(inst)
            raw("calibration", dev)
            validate(dev)
            for case in frames:
                partial.append(inst.stretch(case))
            inputs, partial = partial, []
            raw("axial", inputs)
            rows = features(inputs)
            folds = measure(rows, reverse=not record)
            raw("maps", dict(features=rows, folds=folds))
            # No test transverse solve occurs before all votes are on disk.
            for case in frames:
                partial.append(inst.bend(case))
            targets, partial = partial, []
            raw("side", targets)
            primary = evaluate(inputs, folds, targets)
            for case in frames:
                if case["id"].endswith("-100"):
                    partial.append(inst.bend(case, large=True))
            raw("larger", partial)
            summary = reconstruct(FOLDER)
            require(all(primary[k] == summary[k] for k in primary) and sealed == lock(),
                    "Recomputed verdict or source mismatch")
            emit("summary.json", encode(summary))
        except Exception as error:
            if record:
                raw("failure", dict(partial=partial, calls=inst.calls, context=inst.context,
                                    error=type(error).__name__, detail=str(error).splitlines()[0][:160]))
            raise
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        costs = dict(tier=TIER, pre_run_bundle_sha256=bundle, kernel_sha256=inst.kernel,
                     wall_seconds=time.perf_counter()-start, workers=1, blas_threads=1,
                     peak_rss_bytes=rss if platform.system()=="Darwin" else rss*1024,
                     solves=inst.calls, accelerator=False, abstentions=0,
                     reference_fits=sum(len(f["arms"]) for f in folds.values()))
        emit("resources.json", encode(costs))
        with (FOLDER/"receipts.sha256").open("x") as stream:
            for name, checksum in hashes.items():
                stream.write(f"{checksum}  {name}\n")
    check(FOLDER)
    print("recorded" if record else "verified", hashes["summary.json"], summary["force"]["verdict"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "verify", "summarize"))
    action = parser.parse_args().action
    if action == "summarize":
        require(encode(lock()) == (FOLDER/"lock.json").read_bytes(), "Lock mismatch")
        check(FOLDER)
        summary = encode(reconstruct(FOLDER))
        require(summary == (FOLDER/"summary.json").read_bytes(), "Summary mismatch")
        print("summary verified", sha256(summary).hexdigest())
    else:
        run(action == "record")
