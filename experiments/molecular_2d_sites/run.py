"""M2D-I2. Select a native site, validate it, then conditionally project 2D donors."""
from importlib.metadata import version
import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np

from experiments.molecular_2d_intervention.recipient import Recipient, padded
from experiments.molecular_2d_intervention.run import archive, likelihood
from . import maps
from .analysis import panel, stages, tasks, choices, summarize
from .panel import (HERE, RESULTS, ORDER, MODELS, TIER, clean, completion, cut,
                    digest, inputs, layout, prompt, save, span)


def replace(h, lo, hi, values):
    if values.shape != (h.shape[0], hi-lo, h.shape[2]):
        raise ValueError("Wrong patch dimensions")
    return mx.concatenate([h[:, :lo], values.astype(h.dtype), h[:, hi:]], axis=1)


def extract(model, seqs, ids, lo, hi):
    """Named prompts end at the last colon. No candidate tokens here."""
    states = []
    for i in range(0, len(ids), 64):
        tokens = mx.array([seqs[j] for j in ids[i:i+64]])
        z, _ = model.lower(tokens)
        states.append(np.asarray(z[:, lo:hi].astype(mx.float32)))
    return np.concatenate(states)


def patches(model, tag, stage, specs, seqs, start, length, pairs, refs, dest):
    projections = {}
    depths = sorted(set(key.split("_")[1] for key in specs))
    for depth in depths:
        model.cut = cut(tag, depth)
        if stage == "transfer":
            site = specs[0].split("_")[0]
            lo, hi = span(start, length, site)
            ids = np.r_[refs, pairs.ravel()]
            values = extract(model, seqs, ids, lo, hi)
            states = np.zeros((len(seqs), *values.shape[1:]), dtype=np.float32)
            states[ids] = values
            archive(dest, ids=ids, values=values)
            for arm, data in maps.project(refs, pairs, states).items():
                projections[arm] = (model.cut, lo, hi, data)
        else:
            v = extract(model, seqs, pairs.ravel(), start, length)
            for spec in specs:
                site, layer = spec.split("_")
                if layer != depth:
                    continue
                lo, hi = span(start, length, site)
                data = v[:, lo-start:hi-start]
                projections[spec] = (model.cut, lo, hi, data.reshape(*pairs.shape, *data.shape[1:]))
    # Both donors receive the same pair mean, at the same site as the first arm.
    key = "native" if stage == "transfer" else specs[0]
    k, lo, hi, data = projections[key]
    projections["shared"] = (k, lo, hi, np.repeat(data.mean(1, keepdims=True), 2, axis=1))
    return projections


def evaluate(model, host, named, answers, patches, pairs):
    n = len(pairs)
    arms = [*patches, "unpatched", "named"]
    lengths = np.array(list(map(len, answers))).reshape(n, 2)
    width = int(lengths.max())
    tokens = np.full((2*n, width), -1, np.int32)
    for dst, a in zip(tokens, answers):
        dst[:len(a)] = a
    lp = np.zeros((len(arms), n, 2, 2, width), np.float32)
    first = np.empty((len(arms), n, 2, 2), np.int32)
    order = np.argsort(lengths.max(1), kind="stable")
    for step in range(0, n, 10):
        ix = order[step:step+10]
        donors = (ix[:, None]*2 + [0, 0, 1, 1]).ravel()
        targets = (ix[:, None]*2 + [0, 1, 0, 1]).ravel()
        a = [answers[i] for i in targets]
        ids, _ = padded([host + ans[:-1] for ans in a])
        positions = np.full(len(a), len(host))
        cache = {}
        for k, arm in enumerate(arms):
            if arm == "named":
                full, _ = padded([named[i] + ans[:-1] for i, ans in zip(donors, a)])
                h = model.upper(*model.lower(full))
            elif arm == "unpatched":
                h = model.upper(*cache[model.cut])
            else:
                depth, lo, hi, values = patches[arm]
                model.cut = depth
                if depth not in cache:
                    cache[depth] = model.lower(ids)
                    mx.eval(cache[depth][0])
                z, mask = cache[depth]
                data = np.repeat(values[ix].reshape(len(ix)*2, *values.shape[2:]), 2, axis=0)
                h = model.upper(replace(z, lo, hi, mx.array(data)), mask)
            row, col, logp, best = likelihood(model, h, positions, a)
            lp[k, ix[row//4], (row%4)//2, row%2, col] = logp
            first[k, ix] = best.reshape(-1, 2, 2)
    if not np.array_equal(first[..., 0], first[..., 1]):
        raise ValueError("Future token dependence")
    for arm in ("shared", "unpatched", "centroid"):
        if arm in arms:
            block = lp[arms.index(arm)]
            if not np.array_equal(block[:, 0], block[:, 1]):
                raise ValueError("Identical patches disagree")
    return dict(arms=np.asarray(arms), pairs=pairs, ids=tokens.reshape(n, 2, width),
                lengths=lengths, token_logp=lp, greedy_first=first[..., 0])


def run_task(model, tag, stage, specs, task, folder, cohort):
    names = [x["subject"] for x in inputs()[0]]
    phrases = inputs()[1]
    host, seqs, lengths, start = layout(model.encode, names, task)
    if not np.array_equal(lengths, np.array(cohort["lengths"])[:, ORDER.index(tag)]):
        raise ValueError("Changed token layout")
    pairs = np.array(cohort["stages"][stage])
    refs = np.array(cohort["train"])
    named = [seqs[i] for i in pairs.ravel()]
    if not all(len(s) == len(host) for s in named):
        raise ValueError("Misaligned positions")
    answers = [completion(model.encode, prompt("unknown", task),
                          phrases[i][0] if task == "mechanism" else names[i])
               for i in pairs.ravel()]
    dest = folder / (tag+"_"+task)
    prepared = patches(model, tag, stage, specs, seqs, start, len(host), pairs, refs,
                       dest.with_name(dest.name+"_states.npz"))
    result = evaluate(model, host, named, answers, prepared, pairs)
    archive(dest.with_suffix(".npz"), host=np.array(host), named=np.array(named),
            start=np.array(start), **result)
    mx.clear_cache()


def main(out, paths):
    stamp = clean()
    cohort = panel()
    out.mkdir()
    models = {}
    checks = {}
    for tag, path in zip(ORDER, paths, strict=True):
        print("loading", tag, flush=True)
        model = Recipient(path, tag)
        models[tag] = model
        checks[tag] = {}
        for depth in ("early", "middle", "late"):
            model.cut = cut(tag, depth)
            checks[tag][depth] = model.check()
    save(out/"lock.json", dict(tier=TIER, commit=stamp, models=MODELS, parity=checks,
         protocol=digest(HERE/"PROTOCOL.md"), panel=digest(RESULTS/"panel/panel.json"),
         versions={k:version(k) for k in ("numpy","scipy","mlx","mlx-lm","tokenizers")}))
    cal = None
    previous = out/"lock.json"
    for stage in stages():
        folder = out/stage
        folder.mkdir()
        specs = choices(stage, cal)
        save(folder/"lock.json", dict(tier=TIER, specs=specs, previous=digest(previous),
                                     pre_run_bundle_sha256=digest(out/"lock.json")))
        if stage == "transfer":
            archive(folder/"controls.npz", **maps.controls(cohort["train"], cohort["stages"][stage]))
        for tag in ORDER:
            for task in tasks(stage):
                print(stage, tag, task, flush=True)
                run_task(models[tag], tag, stage, specs, task, folder, cohort)
        summary = summarize(folder, stage, cal)
        save(folder/"scores.json", summary)
        previous = folder/"manifest.json"
        save(previous, {p.name:digest(p) for p in sorted(folder.iterdir())})
        main_score = summary["mechanism"]
        if stage == "calibration":
            cal = main_score
            print("locked", cal["winner"], flush=True)
        elif stage == "validation":
            print("site passed", main_score["site_pass"], flush=True)
            if not main_score["site_pass"]:
                break
        else:
            print("transfer passed", main_score["direct_pass"], flush=True)
    save(out/"complete.json", dict(tier=TIER, last=stage, manifest=digest(previous)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
