"""Post-run single-batch tuning sensitivity. No effect on the confirmed gate calls."""
import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
from run import HERE, OUT, encode, flow, loss, p, s

DEV = tuple(range(514000, 514048))
HIDDEN = tuple(range(515000, 515128))
SITE = 5
DEST = OUT / "sensitivity"
LOCK = ("sensitivity.py", "SENSITIVITY.md", "lock.sha256", "practice.json")


def grids(name):
    drag = (.10, .15, .20, .25, .30)
    if name in ("kalman", "frozen"):
        wide = [p.Config(name, k/100, g) for k,g in product(range(65,136,5), drag)]
    else:
        knob = (.25, .5, 1.25, 2.5, 5.) if name == "elastic" else (2.,5.,12.,24.,48.)
        wide = [p.Config(name, *c) for c in product((.85,1.,1.15), drag, knob)]
    base = p.grid(name)
    if not (len(set(base)) == 27 and len(set(wide)) == 75 and set(base) < set(wide)):
        raise ValueError("Budget mismatch")
    return dict(original=base, wider=wide)


def order(names, reverse):
    return reversed(names) if reverse else names


def previous_rows():
    practice = json.loads((HERE/"practice.json").read_bytes())["practice_rows"]
    dev = json.loads((OUT/"development.json").read_bytes())["rows"]
    return practice + dev + json.loads((OUT/"raw.json").read_bytes())


def choose(reverse):
    evidence, device = s.listen(DEV)
    run.split_check(previous_rows(), device.rows)
    y = s.decay(device, s.DEV_SITE)
    candidates, settings = {}, {"original":{}, "wider":{}}
    for n in order(p.FAMILIES, reverse):
        groups = grids(n)
        errors = {c:loss(p.predict(evidence, c, s.DEV_SITE), y)
                  for c in order(groups["wider"], reverse)}
        for key, subset in groups.items():
            settings[key][n] = min(subset, key=lambda c:errors[c].mean())
        candidates[n] = [dict(config=asdict(c), losses=errors[c].tolist())
                         for c in groups["wider"]]
    selected = {k:{n:asdict(c) for n,c in v.items()} for k,v in settings.items()}
    return settings, dict(rows=device.rows, candidates=candidates, selected=selected)


def forecasts(evidence, settings, reverse):
    result, diagnostics = {}, {}
    for label in order(tuple(settings), reverse):
        chosen = settings[label]
        arms, diag, _, _ = p.interventions(evidence, chosen["live"], SITE, flow.capital,
                                          reverse=reverse)
        run.physics(diag)
        diagnostics[label] = {k:a.tolist() for k,a in diag.items()}
        for name in order(p.FAMILIES, reverse):
            if name != "live":
                arms[name] = p.predict(evidence, chosen[name], SITE)
        result.update({label+"__"+k:v for k,v in arms.items()})
    return result, diagnostics


def study(replay):
    start = perf_counter()
    run.verify_lock()
    digest = run.sidecar(HERE, LOCK)
    if digest != (HERE/"sensitivity.sha256").read_bytes():
        raise ValueError("Sensitivity source changed")
    if len(set(DEV+HIDDEN+s.DEV+s.TEST)) != len(DEV+HIDDEN+s.DEV+s.TEST):
        raise ValueError("Seed overlap")
    if SITE in s.VISIBLE + (s.DEV_SITE, s.TEST_SITE, 3):
        raise ValueError("Hidden location reused")
    if replay:
        pin = json.loads((DEST/"manifest.json").read_bytes())["pin"]
    else:
        if run.git("status", "--porcelain", "--untracked-files=all"):
            raise ValueError("Requires clean checkout")
        pin = run.git("rev-parse", "HEAD")
        DEST.mkdir(exist_ok=False)

    def seal(name, data):
        if replay:
            if (DEST/name).read_bytes() != data:
                raise ValueError(name+" replay mismatch")
        else:
            run.write_file(DEST/name, data)
        print("matched" if replay else "sealed", name, run.sha(data), flush=True)

    seal("manifest.json",encode(dict(tier="PRELIMINARY / EXPLORATORY", pin=pin,
        pre_run_bundle_sha256=run.sha(digest), dev=list(DEV), hidden=list(HIDDEN),
        dev_site=s.DEV_SITE, forecast_site=SITE, abstentions=0, budgets=[27,75])))
    settings, selection = choose(replay)
    seal("selection.json", encode(selection))
    evidence, device = s.listen(HIDDEN)
    run.split_check(previous_rows()+selection["rows"], device.rows)
    pred, diag = forecasts(evidence, settings, replay)
    seal("forecasts.npz", run.array_bytes(pred))
    truth = s.decay(device, SITE)
    seal("traces.npz", run.array_bytes(dict(torque=evidence.torque, sensors=evidence.observed,
                                           truth=truth)))
    scores = {n:loss(v,truth) for n,v in pred.items()}
    seal("rows.json", encode(dict(rows=device.rows, physics=diag,
                                  losses={n:v.tolist() for n,v in scores.items()})))
    strong = np.array([row["amplitude"] == .48 for row in device.rows])
    summary = {n:dict(mean=float(v.mean()), weak=float(v[~strong].mean()),
                      strong=float(v[strong].mean())) for n,v in scores.items()}
    seal("means.json", encode(summary))
    if not replay:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        seal("runtime.json", encode(dict(seconds=perf_counter()-start,
            peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024)))
    names = ["manifest.json","selection.json","forecasts.npz","traces.npz","rows.json",
             "means.json","runtime.json"]
    seal("receipts.sha256", run.sidecar(DEST,names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run","replay"])
    study(parser.parse_args().mode == "replay")
