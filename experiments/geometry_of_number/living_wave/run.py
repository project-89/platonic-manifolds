"""Run from this directory with -I -B. All result writes are exclusive."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "results/geometry_of_number/living_wave"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "living"))
import flow
import predict as p
import source as s
from score import loss, summarize

SOURCES = ("source.py", "predict.py", "score.py", "run.py", "test_wave.py", "PROTOCOL.md",
           "../living/flow.py", "../ring_response_note/WaveBalance.lean",
           "../ring_response_note/receipts.sha256")


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def array_bytes(arrays):
    buf = BytesIO()
    np.savez(buf, **dict(sorted(arrays.items())))
    return buf.getvalue()


def sha(data):
    return sha256(data).hexdigest()


def write_file(path, data):
    with path.open("xb") as f:
        f.write(data)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()


def sidecar(directory, names):
    return "".join(f"{sha((directory / name).read_bytes())}  {name}\n"
                   for name in sorted(names)).encode()


def bundle():
    return sidecar(HERE, SOURCES)


def verify_lock():
    if (HERE / "lock.sha256").read_bytes() != bundle():
        raise ValueError("Locked sources changed")
    if len(set(s.DEV + s.TEST)) != len(s.DEV) + len(s.TEST):
        raise ValueError("Duplicate seed")
    if len(set(s.VISIBLE + (s.DEV_SITE, s.TEST_SITE))) != len(s.VISIBLE)+2:
        raise ValueError("Sensor overlap")


def split_check(dev, test):
    for key in ("seed", "pulse_sha256", "device_sha256", "observed_sha256"):
        if len({r[key] for r in dev+test}) != len(dev)+len(test):
            raise ValueError(f"Overlap in {key}")


def development(timings, reverse):
    evidence, device = s.listen(s.DEV)
    truth = s.decay(device, s.DEV_SITE)
    candidates, settings = {}, {}
    for name in (reversed(p.FAMILIES) if reverse else p.FAMILIES):
        t = perf_counter()
        grid = p.grid(name)
        errors = {}
        order = range(len(grid))
        for i in (reversed(order) if reverse else order):
            errors[i] = loss(p.predict(evidence, grid[i], s.DEV_SITE), truth)
        best = min(order, key=lambda i: errors[i].mean())
        settings[name] = grid[best]
        candidates[name] = dict(selected_index=best,
                                candidates=[dict(params=asdict(c), mean=float(errors[i].mean()),
                                                 loss=errors[i].tolist()) for i,c in enumerate(grid)])
        timings["development_"+name] = perf_counter() - t
    return settings, dict(arms=candidates, rows=device.rows, site=s.DEV_SITE)


def evaluation(evidence, settings, reverse, timings, steps=p.SUBSTEPS):
    t = perf_counter()
    arm, diag, release, end = p.interventions(evidence, settings["live"], s.TEST_SITE,
                                               flow.capital, steps, reverse)
    timings["live_and_interventions"] = perf_counter()-t
    for name in (reversed(p.FAMILIES) if reverse else p.FAMILIES):
        if name != "live":
            t = perf_counter()
            arm[name] = p.predict(evidence, settings[name], s.TEST_SITE, steps)
            timings["test_"+name] = perf_counter()-t
    return arm, diag, release, end


def physics(diag):
    if not all(np.isfinite(v).all() for v in diag.values()):
        raise ValueError("Nonfinite dynamics")
    if (max(np.max(abs(diag[k])) for k in ("pulse_residual", "quiet_residual")) > 1e-5
            or np.any(diag["quiet_work"] != 0) or np.any(diag["quiet_writing"] <= 0)
            or np.any(diag["score_final"] <= diag["score_release"])
            or np.any(diag["release_spread"] <= 0) or np.any(diag["k_move"] <= 0)
            or np.any(diag["cut_change"] <= 1e-8)):
        raise ValueError("Unresolved physics or disconnected intervention")


def raw_rows(device, truth, forecasts, diag):
    errors = {n: loss(y, truth) for n,y in forecasts.items()}
    return [dict(row, rms=float(np.sqrt(np.mean(truth[j]**2))),
                 diagnostics={n: float(v[j]) for n,v in diag.items()},
                 losses={n: float(v[j]) for n,v in errors.items()})
            for j,row in enumerate(device.rows)]


def finalize(coarse, fine):
    """Gate the only reportable verdict on numerical stability, including memory."""
    changed_gates = {k: [v, fine["gates"][k]] for k,v in coarse["gates"].items()
                     if v != fine["gates"][k]}
    changed_decisions = {k: [v["result"], fine["pairs"][k]["result"]]
                         for k,v in coarse["pairs"].items()
                         if v["result"] != fine["pairs"][k]["result"]}
    checks = dict(same_gates=not changed_gates, changed_gates=changed_gates,
                  same_decisions=not changed_decisions, changed_decisions=changed_decisions)
    final = dict(coarse, nominal_verdict=coarse["verdict"], nominal_gates=coarse["gates"],
                 refinement=checks)
    if changed_gates:
        final["verdict"] = "WITHHELD (step sensitivity)"
        final["gates"] = {k: None if v or fine["gates"][k] else False
                          for k,v in coarse["gates"].items()}
    return final, checks


def execute(replay=False):
    verify_lock()
    start = perf_counter()
    if replay:
        verify()
        pin = json.loads((OUT / "manifest.json").read_bytes())["pin"]
    else:
        if git("status", "--porcelain", "--untracked-files=all"):
            raise ValueError("Confirmation requires a clean leaf worktree")
        pin = git("rev-parse", "HEAD")
        OUT.mkdir(parents=True, exist_ok=False)
    records, timings = {}, {}

    def seal(name, data):
        if replay:
            if data != (OUT / name).read_bytes():
                raise ValueError(f"Replay mismatch for {name}")
        else:
            write_file(OUT / name, data)
        records[name] = sha(data)
        print("matched" if replay else "sealed", name, records[name], flush=True)

    seal("manifest.json", encode(dict(pin=pin, pre_run_bundle_sha256=sha(bundle()),
                                      dev=list(s.DEV), test=list(s.TEST), visible=s.VISIBLE,
                                      dev_site=s.DEV_SITE, test_site=s.TEST_SITE,
                                      settings_per_family=27, pulse_observations=s.PULSE*len(s.VISIBLE),
                                      forecast_observations=0, abstentions=0)))
    settings, dev = development(timings, replay)
    seal("development.json", encode(dev))
    # Only now is the confirmatory pulse generated. The future does not yet exist.
    evidence, device = s.listen(s.TEST)
    split_check(dev["rows"], device.rows)
    arm, diag, release, end = evaluation(evidence, settings, replay, timings)
    physics(diag)
    seal("forecasts.npz", array_bytes(arm))
    truth = s.decay(device, s.TEST_SITE)
    seal("traces.npz", array_bytes(dict(torque=evidence.torque, sensors=evidence.observed,
                                       truth=truth, private_release=device.release,
                                       live_release=release, live_end=end)))
    rows = raw_rows(device, truth, arm, diag)
    seal("raw.json", encode(rows))
    nominal = summarize(truth, arm, rows)
    # End-to-end numerical sensitivity with the same settings, noises and pulse histories.
    fine_e, fine_d = s.listen(s.TEST, 32)
    fine, fine_diag, _, _ = evaluation(fine_e, settings, replay, {}, 2*p.SUBSTEPS)
    physics(fine_diag)
    target = s.decay(fine_d, s.TEST_SITE, 32)
    fine_rows = raw_rows(fine_d, target, fine, fine_diag)
    fine_summary = summarize(target, fine, fine_rows)
    verdict, checks = finalize(nominal, fine_summary)
    seal("refined.npz", array_bytes(dict(fine, truth=target)))
    seal("refinement.json", encode(dict(checks=checks, summary=fine_summary, rows=fine_rows,
         peak_target_change=float(np.abs(target-truth).max()),
         peak_forecast_change={a: float(abs(fine[a]-arm[a]).max()) for a in arm})))
    seal("summary.json", encode(verdict))
    if not replay:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        timings["overall"] = perf_counter()-start
        seal("runtime.json", encode(dict(seconds=timings, peak_rss_bytes=rss if
                                         sys.platform == "darwin" else 1024*rss,
                                         machine=platform.machine(), os=platform.system(),
                                         python=platform.python_version(), numpy=np.__version__,
                                         scipy=scipy.__version__, optimize=sys.flags.optimize)))
        write_file(OUT / "receipts.sha256", sidecar(OUT, records))
    verify()
    print(verdict["verdict"], verdict["gates"], checks["same_gates"], checks["same_decisions"])


def verify():
    verify_lock()
    names = ("manifest.json", "development.json", "forecasts.npz", "traces.npz",
             "raw.json", "summary.json", "refinement.json", "refined.npz", "runtime.json")
    if sidecar(OUT, names) != (OUT / "receipts.sha256").read_bytes():
        raise ValueError("Receipt mismatch")
    get = lambda name: json.loads((OUT/name).read_bytes())
    manifest = get("manifest.json")
    if manifest["pre_run_bundle_sha256"] != sha(bundle()):
        raise ValueError("Bundle mismatch")
    prefix = HERE.relative_to(ROOT).as_posix()
    if git("show", f"{manifest['pin']}:{prefix}/lock.sha256") != bundle().decode().strip():
        raise ValueError("Pin mismatch")
    rows, dev = get("raw.json"), get("development.json")
    split_check(dev["rows"], rows)
    if [r["seed"] for r in rows] != list(s.TEST) or [r["seed"] for r in dev["rows"]] != list(s.DEV):
        raise ValueError("Seed mismatch")
    for name in p.FAMILIES:
        record = dev["arms"][name]
        grid = p.grid(name)
        means = [float(np.mean(c["loss"])) for c in record["candidates"]]
        if len(means) != 27 or int(np.argmin(means)) != record["selected_index"]:
            raise ValueError("Development choice")
        for i, c in enumerate(record["candidates"]):
            if c["params"] != asdict(grid[i]) or len(c["loss"]) != len(s.DEV) or means[i] != c["mean"]:
                raise ValueError("Development data")
    def rescore(truth, forecasts, records):
        for n, y in forecasts.items():
            if loss(y, truth).tolist() != [r["losses"][n] for r in records]:
                raise ValueError("Trace loss mismatch")
        return summarize(truth, forecasts, records)

    ref = get("refinement.json")
    with np.load(OUT/"traces.npz") as raw, np.load(OUT/"forecasts.npz") as archive:
        nominal = rescore(raw["truth"], dict(archive), rows)
    with np.load(OUT/"refined.npz") as archive:
        fine = dict(archive)
        target = fine.pop("truth")
        refined = rescore(target, fine, ref["rows"])
    verdict, checks = finalize(nominal, refined)
    if refined != ref["summary"] or checks != ref["checks"]:
        raise ValueError("Refinement mismatch")
    if encode(verdict) != (OUT/"summary.json").read_bytes():
        raise ValueError("Summary mismatch")
    print("Receipts, split, development choices, losses, multiplicity and verdict verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("confirm", "verify", "replay", "bundle"))
    mode = parser.parse_args().mode
    if mode == "bundle":
        sys.stdout.buffer.write(bundle())
    elif mode == "verify":
        verify()
    else:
        execute(mode == "replay")
