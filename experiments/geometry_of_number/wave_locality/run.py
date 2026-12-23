"""Two-pulse locality run. Only 'confirm' can create the primary archive."""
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
OUT = ROOT/"results/geometry_of_number/wave_locality"
sys.path.insert(0,str(HERE))
import device as d
import observers as p
import decision as s
from diagnostics import verify_live, verify_source, swaps

LOCK = ("PROTOCOL.md","device.py","observers.py","decision.py","diagnostics.py",
        "run.py","test_locality.py","ProbeBalance.lean","practice.py","practice.json",
        "../living_wave/predict.py","../living_wave/source.py","../living/flow.py",
        "../ring_response_note/WaveBalance.lean")


def encode(x):
    return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def arrays(values):
    f = BytesIO()
    np.savez(f, **dict(sorted(values.items())))
    return f.getvalue()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT).decode().strip()


def sha(b):
    return sha256(b).hexdigest()


def hashes(folder,names):
    return "".join(f"{sha((folder/k).read_bytes())}  {k}\n" for k in sorted(names)).encode()


def bundle():
    return hashes(HERE,LOCK)


def source_check():
    actual = bundle()
    if actual != (HERE/"lock.sha256").read_bytes():
        raise ValueError("Changed source")
    all_seeds = d.PRACTICE+d.DEV+d.TEST
    sites = d.VISIBLE+(d.PRACTICE_SITE,d.DEV_SITE,d.TEST_SITE)
    if len(set(all_seeds))!=len(all_seeds) or len(set(sites))!=len(sites):
        raise ValueError("Split overlap")
    return sha(actual)


def disjoint(*splits):
    for key in ("seed","device_sha256","pulse_sha256","noise_sha256","observed_sha256"):
        entries = [r[key] for split in splits for r in split]
        if len(entries)!=len(set(entries)):
            raise ValueError(f"Device or input reused across histories ({key})")


def choose(reverse,times):
    e,private = d.listen(d.DEV,d.DEV_SITE)
    truth,_,dev_work = d.measure(private,d.DEV_SITE)
    verify_source(dev_work)
    # No labels are supplied. Select for the local-target forecast on development
    # data only, then keep those settings for the shared and instant probes.
    def local(x):
        y = x.reshape(d.PULSE,-1,3,2,x.shape[-1])[:,:,0]
        return y.reshape(d.PULSE,-1,x.shape[-1])
    evidence = d.Evidence(local(e.torque),local(e.observed))
    y = truth["free"][:,0]
    settings, records = {}, {}
    families = p.POLICIES+p.DIAGNOSTIC
    for name in (reversed(families) if reverse else families):
        t = perf_counter()
        options = p.grid(name)
        if len(set(options))!=45:
            raise ValueError("Unequal selection budget")
        order = range(len(options))
        losses = {}
        for i in (reversed(order) if reverse else order):
            value = p.predict(evidence,options[i],d.DEV_SITE).reshape(y.shape)
            losses[i] = s.local_loss(value,y)
        index = min(order,key=lambda i:losses[i].mean())
        settings[name] = options[index]
        records[name] = dict(index=index,candidates=[
            dict(params=asdict(c), mean=float(losses[i].mean()), values=losses[i].tolist())
            for i,c in enumerate(options)])
        times[name] = perf_counter()-t
        print("development complete",name,flush=True)
    return settings, dict(rows=private.rows,grids=records)


def forecast(evidence,settings,site,steps,reverse,times):
    t = perf_counter()
    arms,states,logs = p.intervention(evidence,settings["live"],site,steps,reverse)
    times["live_with_forks"] = perf_counter()-t
    families = p.POLICIES[1:]+p.DIAGNOSTIC
    for name in (reversed(families) if reverse else families):
        t = perf_counter()
        arms[name] = p.predict(evidence,settings[name],site,steps)
        times[name] = perf_counter()-t
    arms["zero"] = np.zeros_like(arms["live"])
    return {k:d.layout(v) for k,v in arms.items()},states,logs


def table(source,metrics):
    return dict(source={k:v.tolist() for k,v in source.items()},
                arms={a:{k:v.tolist() for k,v in vals.items()} for a,vals in metrics.items()})


def evaluate(tag,settings,practice_rows,dev_rows,seal,times,reverse):
    scale = 1 if tag=="base" else 2
    evidence,private = d.listen(d.TEST,d.TEST_SITE,d.STEPS*scale)
    disjoint(practice_rows,dev_rows,private.rows)
    seal(tag+"_rows.json",encode(private.rows))
    seal(tag+"_input.npz",arrays(vars(evidence)))
    arms,states,log = forecast(evidence,settings,d.TEST_SITE,p.STEPS*scale,reverse,times)
    live_diag = verify_live(log,arms,states)
    for armname in sorted(arms):
        seal(f"{tag}_forecast_{armname}.npz",arrays({"y":arms[armname]}))
    # No private release, gap state or reference signal entered a policy.
    # Only after sealing *every* arm do we evolve the device past release.
    truth,actual,work = d.measure(private,d.TEST_SITE,d.STEPS*scale)
    source_diag = verify_source(work)
    seal(tag+"_targets.npz",arrays(truth))
    seal(tag+"_states.npz",arrays(dict(**states,true_release=private.release,true_gap=actual)))
    seal(tag+"_account.npz",arrays({**{"live_"+k:v for k,v in log.items()},**work}))
    seal(tag+"_physics.json",encode(dict(**live_diag,**source_diag)))
    source,metrics = s.metrics(truth,arms)
    seal(tag+"_scores.json",encode(table(source,metrics)))
    result = s.summary(source,metrics)
    if scale==1:
        # One-way diagnostic only. No recalibration, inclusion in scoring or
        # routing back into the predictors at either resolution.
        data = swaps(private,actual,states,truth,settings["live"],d.TEST_SITE)
        seal("transplants.npz",arrays(data))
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

    seal("manifest.json",encode(dict(pin=pin,pre_run_bundle_sha256=digest,
        practice=d.PRACTICE,dev=d.DEV,test=d.TEST,dev_site=d.DEV_SITE,test_site=d.TEST_SITE,
        conditioning_observations=d.PULSE*len(d.VISIBLE),subsequent_observations=0,
        development_budget_per_policy=45,abstentions=0)))
    times = {"development":{},"base":{},"fine":{}}
    settings,dev = choose(replay,times["development"])
    seal("development.json",encode(dev))
    practice = json.loads((HERE/"practice.json").read_bytes())["rows"]
    base,fine = [evaluate(tag,settings,practice,dev["rows"],seal,times[tag],replay)
                 for tag in ("base","fine")]
    report = refinement(base,fine)
    seal("summary.json",encode(report))
    if not replay:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        times["total"] = perf_counter()-start
        seal("runtime.json",encode(dict(seconds=times,peak_rss_bytes=rss if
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
    for n in p.POLICIES+p.DIAGNOSTIC:
        g = dev["grids"][n]
        grid = p.grid(n)
        if len(g["candidates"])!=45:
            raise ValueError("Grid length")
        for cfg,item in zip(grid,g["candidates"],strict=True):
            if (asdict(cfg)!=item["params"] or len(item["values"])!=len(d.DEV)
                    or float(np.mean(item["values"]))!=item["mean"]):
                raise ValueError("Development row")
        if int(np.argmin([v["mean"] for v in g["candidates"]]))!=g["index"]:
            raise ValueError("Selection mismatch")
    scored = []
    for tag in ("base","fine"):
        rows = get(tag+"_rows.json")
        disjoint(practice,dev["rows"],rows)
        for seeds,split in ((d.DEV,dev["rows"]),(d.TEST,rows),(d.PRACTICE,practice)):
            if list(seeds)!=[r["seed"] for r in split]:
                raise ValueError("Seed discrepancy")
        truth = load_arrays(tag+"_targets.npz")
        start = tag+"_forecast_"
        arms = {n[len(start):-4]:load_arrays(n)["y"] for n in names if n.startswith(start)}
        if len(truth["free"])!=len(rows):
            raise ValueError("Missing device")
        account = load_arrays(tag+"_account.npz")
        live_log = {k[5:]:v for k,v in account.items() if k.startswith("live_")}
        log = {k:v for k,v in account.items() if not k.startswith("live_")}
        diag = verify_live(live_log,arms,load_arrays(tag+"_states.npz"))
        if dict(**diag,**verify_source(log))!=get(tag+"_physics.json"):
            raise ValueError("Accounting mismatch")
        source,metrics = s.metrics(truth,arms)
        if encode(table(source,metrics))!=(OUT/(tag+"_scores.json")).read_bytes():
            raise ValueError("Per-device rows differ")
        scored.append((s.summary(source,metrics),truth,arms))
    if encode(refinement(*scored))!=(OUT/"summary.json").read_bytes():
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
