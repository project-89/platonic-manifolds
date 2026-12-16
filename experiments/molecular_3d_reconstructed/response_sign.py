"""Separate, post-result basis sensitivity for the ten compressed geometries."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import platform
import resource
import subprocess
import tempfile
import time

import numpy as np

from .adapter import HERE, ROOT, RESULTS, digest, require
from .native_run import TIER, check, encode
from .response_force import Instrument, LARGE, transverse
from .response_observations import audit_log, withheld, stress
from .response_run import FOLDER, lock, pack

OUT = RESULTS/"response01_sign"
PLAN = "8b330dcbeb0c3fa69aefb4ecc55ed6a3a2885cf7"


def seal():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()

    prior = lock()
    check(FOLDER)
    require(encode(prior) == (FOLDER/"lock.json").read_bytes(), "Primary lock drift")
    files = [str((HERE/f).relative_to(ROOT)) for f in
             ("RESPONSE_SIGN_CHECK.md", "response_sign.py", "RESPONSE_SIGN_REVIEW.md")]
    git("ls-files", "--error-unmatch", "--", *files)
    require(not git("status", "--porcelain", "--", *files), "Uncommitted addendum")
    git("diff", "--exit-code", PLAN, "HEAD", "--", files[0])
    manifest = digest(FOLDER/"receipts.sha256")
    require(manifest == "7f050ddca0122a1c35729bb5fe5c8f25657f5cce9daa3912fe7a40ffcaa7a38e",
            "Prior manifest drift")
    cases = [c for c in prior["cases"] if c["id"].endswith(("-92", "-96"))]
    require(len(cases) == 10, "Compressed case drift")
    return dict(tier=TIER, plan=PLAN, commit=git("log", "-1", "--format=%H", "--", *files),
                sources={name: digest(ROOT/name) for name in files}, cases=cases, manifest=manifest)


def summarize(rows):
    small = json.loads(gzip.decompress((FOLDER/"side.json.gz").read_bytes()))["data"]
    by_id = {row["case"]["id"]: row for row in small}
    audit = audit_log()
    result = {}

    def parts(row):
        k = withheld(row, audit)[0]
        t = stress(row["center"])
        return dict(k=k, tension=t, residual=k-t, sign=0 if abs(k) <= 1e-4 else int(np.sign(k)))

    for name, row in sorted(rows.items()):
        a = by_id[name]
        require(a["case"] == row["case"] and row["basis"] == LARGE
                and [p["u"] for p in row["side"]] == [p["u"] for p in a["side"]],
                "Changed geometry or direction")
        result[name] = dict(small=parts(a), large=parts(row))
    return dict(rows=result, maxima={k: max(v) for k, v in audit.items() if v},
                changes=[i for i, r in result.items() if r["small"]["sign"] != r["large"]["sign"]])


def run(record):
    t0 = time.perf_counter()
    sealed = seal()
    if record:
        OUT.mkdir(exist_ok=False)
    else:
        check(OUT)
    hashes = {}

    def emit(name, data):
        path = OUT / name
        if record:
            with path.open("xb") as stream:
                stream.write(data)
        else:
            require(path.read_bytes() == data, f"Replay mismatch {name}")
        hashes[name] = sha256(data).hexdigest()

    emit("lock.json", encode(sealed))
    meta = dict(tier=TIER, pre_run_bundle_sha256=hashes["lock.json"])
    rows = {}
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        inst = Instrument(Path(work))
        try:
            for case in sealed["cases"][::1 if record else -1]:
                row, probe = inst.center(case, LARGE)
                v = transverse(np.array(row["masses"]), (0., 1., 0.))
                rows[case["id"]] = row
                row["side"] = []
                for h in (.004, .002):
                    row["side"].append(probe(v, h))
                print(case["id"], inst.calls, flush=True)
        except Exception as error:
            if record:
                emit("failure.json.gz", pack(dict(**meta, done=rows, context=inst.context,
                                                  error=type(error).__name__)))
            raise
    emit("raw.json.gz", pack(dict(**meta, rows=rows)))
    saved = json.loads(gzip.decompress((OUT/"raw.json.gz").read_bytes()))
    require(inst.calls == 50 and seal() == sealed, "Audit coverage or source drift")
    emit("summary.json", encode(dict(**meta, **summarize(saved["rows"]))))
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", encode(dict(**meta, solves=inst.calls, wall_seconds=time.perf_counter()-t0,
            peak_rss_bytes=rss if platform.system() == "Darwin" else rss*1024,
            workers=1, blas_threads=1, accelerator=False, abstentions=0)))
        with (OUT/"receipts.sha256").open("x") as stream:
            for f, checksum in hashes.items():
                stream.write(f"{checksum}  {f}\n")
    check(OUT)
    print("recorded" if record else "verified", hashes["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "verify"))
    run(parser.parse_args().action == "record")
