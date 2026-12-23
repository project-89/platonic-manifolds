"""R-J5c. Only confirm may create the archive. Replay is read-only."""
import argparse
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter

import numpy as np
import scipy

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (DEV, HERE, OUT, PRACTICE, ROOT, SITE_D, SITE_P, SITE_T, TEST,
                    arrays, code, d, git, hashes, old_scores as s, p, sha, verify_source)
import checks
import competition as c
import judge

LOCK = ("PROTOCOL.md","GuidedBalance.lean","lean.log","common.py","estimator.py",
        "writer.py","judge.py","checks.py","competition.py","practice.py",
        "practice.json","test_innovation.py","study.py",
        "../wave_locality/device.py","../wave_locality/observers.py",
        "../wave_locality/decision.py","../wave_locality/diagnostics.py",
        "../wave_locality/ProbeBalance.lean","../wave_locality/InnovationPort.lean",
        "../living_wave/predict.py","../living_wave/source.py",
        "../living/flow.py","../ring_response_note/WaveBalance.lean")
LARGE = ("alignment","power","q","reference_strain")
TRACE = ("strain","links")


def bundle():
    return hashes(HERE,LOCK)


def source_check():
    actual = bundle()
    if actual != (HERE/"lock.sha256").read_bytes():
        raise ValueError("Changed source")
    all_seeds = PRACTICE+DEV+TEST+d.PRACTICE+d.DEV+d.TEST
    sites = d.VISIBLE+(SITE_P,SITE_D,SITE_T)
    if len(set(all_seeds))!=len(all_seeds) or len(set(sites))!=len(sites):
        raise ValueError("Split overlap")
    return sha(actual)


def disjoint(*splits):
    for key in ("seed","device_sha256","pulse_sha256","noise_sha256","observed_sha256"):
        entries = [r[key] for split in splits for r in split]
        if len(entries)!=len(set(entries)):
            raise ValueError(f"Device or input reused across histories ({key})")


def evaluate(tag,settings,practice_rows,dev_rows,seal,times,reverse):
    scale = 1 if tag=="base" else 2
    e,private = d.listen(TEST,SITE_T,d.STEPS*scale)
    disjoint(practice_rows,dev_rows,private.rows)
    seal(tag+"_rows.json",code(private.rows))
    seal(tag+"_input.npz",arrays(vars(e)))
    arms,logs,meta = c.forecast(e,settings,SITE_T,p.STEPS*scale,reverse,times)
    physics = checks.physical(arms,logs,meta)
    for name in sorted(arms):
        seal(f"{tag}_forecast_{name}.npz",arrays({"y":arms[name]}))
    for label,values,large in (("estimator",meta,LARGE),("writer",logs,TRACE)):
        for key in large:
            seal(f"{tag}_{key}.npz",arrays({key:values[key]}))
        seal(f"{tag}_{label}.npz",arrays({k:v for k,v in values.items() if k not in large}))
    # All forecasts and observer traces sealed before advancing the target.
    truth,actual,work = d.measure(private,SITE_T,d.STEPS*scale)
    physics.update(verify_source(work))
    seal(tag+"_targets.npz",arrays(truth))
    seal(tag+"_source.npz",arrays(dict(**work,true_release=private.release,true_gap=actual)))
    seal(tag+"_physics.json",code(physics))
    source,metrics = judge.metrics(truth,arms)
    seal(tag+"_scores.json",code(judge.table(source,metrics)))
    result = judge.summary(source,metrics)
    seal(tag+"_timing.json",code(checks.timing(logs,meta,SITE_T)))
    return result,truth,arms


def refinement(coarse,fine):
    result = s.finalize(coarse[0],fine[0])
    return dict(final=result, fine=fine[0],
                peak_source_shift={k:float(abs(v-fine[1][k]).max()) for k,v in coarse[1].items()},
                peak_forecast_shift={k:float(abs(v-fine[2][k]).max()) for k,v in coarse[2].items()})


def execute(replay):
    digest = source_check()
    start = perf_counter()
    if replay:
        verify()
        pin = json.loads((OUT/"manifest.json").read_bytes())["pin"]
    else:
        if git("status","--porcelain","--untracked-files=all"):
            raise ValueError("Clean checkout required")
        pin = git("rev-parse","HEAD")
        OUT.mkdir(parents=True,exist_ok=False)
    names = []

    def seal(name,data):
        if replay:
            if data != (OUT/name).read_bytes():
                raise ValueError("Replay mismatch in "+name)
        else:
            with (OUT/name).open("xb") as f:
                f.write(data)
        names.append(name)
        if not name.endswith(".npz"):
            print("matched" if replay else "sealed",name,sha(data),flush=True)

    seal("manifest.json",code(dict(pin=pin,pre_run_bundle_sha256=digest,
        practice=PRACTICE,dev=DEV,test=TEST,practice_site=SITE_P,dev_site=SITE_D,test_site=SITE_T,
        conditioning_observations=d.PULSE*len(d.VISIBLE),subsequent_observations=0,
        development_budget_per_policy=c.BUDGET,abstentions=0)))
    times = {"development":{},"base":{},"fine":{}}
    settings,dev = c.choose(replay,times["development"])
    seal("development.json",code(dev))
    practice = json.loads((HERE/"practice.json").read_bytes())["rows"]
    base,fine = [evaluate(tag,settings,practice,dev["rows"],seal,times[tag],replay)
                 for tag in ("base","fine")]
    report = refinement(base,fine)
    seal("summary.json",code(report))
    if not replay:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        times["total"] = perf_counter()-start
        seal("runtime.json",code(dict(seconds=times,peak_rss_bytes=rss if
            sys.platform=="darwin" else rss*1024,python=platform.python_version(),
            machine=platform.machine(),os=platform.system(),numpy=np.__version__,
            scipy=scipy.__version__,optimization=sys.flags.optimize)))
        seal("receipts.sha256",hashes(OUT,names))
    print(len(names),"files processed",report["final"]["verdict"],report["final"]["gates"])
    verify()


def load_arrays(name):
    with np.load(OUT/name,allow_pickle=False) as f:
        return dict(f)


def verify():
    digest = source_check()
    files = (OUT/"receipts.sha256").read_bytes()
    names = [line.split("  ",1)[1] for line in files.decode().splitlines()]
    if hashes(OUT,names) != files:
        raise ValueError("Receipt mismatch")
    def get(name):
        return json.loads((OUT/name).read_bytes())
    manifest = get("manifest.json")
    prefix = HERE.relative_to(ROOT).as_posix()
    if digest!=manifest["pre_run_bundle_sha256"] or git("show",f"{manifest['pin']}:{prefix}/lock.sha256")!=bundle().decode().strip():
        raise ValueError("Wrong bundle or source commit")
    practice = json.loads((HERE/"practice.json").read_bytes())["rows"]
    dev = get("development.json")
    for name in c.FAMILIES:
        g = dev["grids"][name]
        items = []
        for params,item in zip(c.grid(name),g["candidates"],strict=True):
            if any(len(v)!=len(DEV) for v in item["values"].values()):
                raise ValueError("Development count")
            items.append(c.candidate(params,item["values"]))
        if c.select(items)!=g:
            raise ValueError("Selection mismatch")
    scored = []
    for tag in ("base","fine"):
        rows = get(tag+"_rows.json")
        disjoint(practice,dev["rows"],rows)
        for seeds,split in ((DEV,dev["rows"]),(TEST,rows),(PRACTICE,practice)):
            if list(seeds)!=[r["seed"] for r in split]:
                raise ValueError("Seed discrepancy")
        truth = load_arrays(tag+"_targets.npz")
        start = tag+"_forecast_"
        arms = {n[len(start):-4]:load_arrays(n)["y"] for n in names if n.startswith(start)}
        if len(truth["free"])!=len(rows):
            raise ValueError("Missing device")
        logs = load_arrays(tag+"_writer.npz")
        meta = load_arrays(tag+"_estimator.npz")
        for values,large in ((logs,TRACE),(meta,LARGE)):
            for key in large:
                values.update(load_arrays(f"{tag}_{key}.npz"))
        diag = checks.physical(arms,logs,meta)
        diag.update(verify_source(load_arrays(tag+"_source.npz")))
        if diag!=get(tag+"_physics.json") or checks.timing(logs,meta,SITE_T)!=get(tag+"_timing.json"):
            raise ValueError("Observer or accounting mismatch")
        source,metrics = judge.metrics(truth,arms)
        if code(judge.table(source,metrics))!=(OUT/(tag+"_scores.json")).read_bytes():
            raise ValueError("Per-device rows differ")
        scored.append((judge.summary(source,metrics),truth,arms))
    if code(refinement(*scored))!=(OUT/"summary.json").read_bytes():
        raise ValueError("Decision mismatch")
    print(len(names),"digests, splits, grids, physical checks, losses and decisions verified.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("bundle","confirm","replay","verify"))
    mode = parser.parse_args().mode
    if mode=="bundle":
        sys.stdout.buffer.write(bundle())
    elif mode=="verify":
        verify()
    else:
        execute(mode=="replay")
