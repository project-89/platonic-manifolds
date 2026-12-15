"""Freeze the I2 panel without loading decoders or observing I2 outcomes."""
import json
from itertools import combinations
from pathlib import Path
import sys

import networkx as nx
import numpy as np

from experiments.molecular_2d_intervention.prepare import (
    MODELS, ORDER, RESULTS as PRIOR, ROOT, TARGETS, TIER, clean, completion, digest,
    inputs, prompt, save, tokenizer,
)

HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results/molecular_2d_sites"
SEED = 891382
WIDTH = 6
SITES = ("subject", "colon", "span")
DEPTHS = ("early", "middle", "late")


def cut(tag, depth):
    n = 2 * MODELS[tag]["blocks"]
    return (n * (1 + DEPTHS.index(depth)) + 2) // 4


def span(start, length, site):
    return {"subject": (start + WIDTH - 1, start + WIDTH),
            "colon": (length - 1, length),
            "span": (start, start + WIDTH)}[site]


def layout(enc, names, task):
    """Build at token level. Keep the right end of the subject at one position."""
    prefix = enc("Drug:")
    space = enc("Drug: ")[len(prefix):]
    if len(space) != 1 or enc("Drug: ") != prefix + space:
        raise ValueError("Expected one space token")
    suffix = enc(prompt("unknown", task))[len(enc("Drug: unknown")):]
    seqs, lengths = [], []
    for name in [*names, "unknown"]:
        ids = enc("Drug: " + name)[len(prefix):]
        if not ids or enc(prompt(name, task)) != prefix + ids + suffix:
            raise ValueError("Subject crosses a token boundary")
        lengths.append(len(ids))
        seqs.append(prefix + space * (WIDTH-len(ids)) + ids + suffix if len(ids) <= WIDTH else None)
    host = seqs.pop()
    if lengths.pop() != 1:
        raise ValueError("Unexpected neutral placeholder")
    return host, seqs, np.asarray(lengths), len(prefix)


def split(old, phrases):
    # Allocate whole connected components of the answer-sharing graph.
    graph = nx.Graph()
    for i, pair in enumerate(old):
        for k in ("i", "j"):
            graph.add_edge(i, phrases[pair[k]][0].casefold())
    blocks = [sorted(x for x in cc if isinstance(x, int)) for cc in nx.connected_components(graph)]
    rng = np.random.default_rng(SEED)
    rng.shuffle(blocks)
    subsets = {0: []}
    for ids in blocks:
        for size, prev in list(subsets.items()):
            subsets.setdefault(size + len(ids), prev + ids)
    cal = set(subsets[len(old)//2])
    return {name: [[p["i"], p["j"]] for i, p in enumerate(old) if (i in cal) == selected]
            for name, selected in (("calibration", True), ("validation", False))}


def select(encoders):
    prior = PRIOR / "panel/selection.json"
    if digest(prior) != "bb820a9db8c5984b769addb1fe1a8f5b9b1074512c535f353c5c508a007e8d8c":
        raise ValueError("I1 matching changed")
    panel = json.loads(prior.read_bytes())
    rows, phrases = inputs()
    names = [r["subject"] for r in rows]
    groups = np.asarray([r["cluster_id"] for r in rows])
    stages = split(panel["pairs"], phrases)
    old = np.concatenate(list(stages.values())).ravel()
    excluded = set(groups[old])
    lengths = np.stack([layout(enc, names, "mechanism")[2] for enc in encoders], axis=1)
    fit = lengths.max(1) <= WIDTH
    if not fit[old].all():
        raise ValueError("I1 subject longer than slot")
    pool = [i for i, g in enumerate(groups) if g not in excluded and fit[i]
            and panel["row_status"][i] == "eligible"]
    codes = {i: [completion(enc, prompt("unknown", task), answer)
                 for enc in encoders for task, answer in zip(TARGETS, (phrases[i][0], names[i]))]
             for i in pool}
    edges = {}
    for i, j in combinations(pool, 2):
        if (groups[i] == groups[j] or rows[i]["object"] != rows[j]["object"]
                or phrases[i][0].casefold() == phrases[j][0].casefold()
                or np.max(np.abs(lengths[i]-lengths[j])) > 1
                or any(a == b for a,b in zip(codes[i], codes[j]))):
            continue
        key = tuple(sorted((int(groups[i]), int(groups[j]))))
        cost = sum((1 + k%2) * abs(len(a)-len(b))
                   for k,(a,b) in enumerate(zip(codes[i], codes[j])))
        cost += abs(len(names[i])-len(names[j]))
        edges[key] = min(edges.get(key, (np.inf,)), (cost, i, j))
    graph = nx.Graph()
    for key, (cost, i, j) in sorted(edges.items()):
        graph.add_edge(*key, weight=-cost)
    chosen = nx.max_weight_matching(graph, maxcardinality=True)
    stages["transfer"] = sorted([list(edges[tuple(sorted(key))][1:]) for key in chosen])
    test = np.array(stages["transfer"]).ravel()
    all_ids = np.r_[old, test]
    if len(set(groups[all_ids])) != len(all_ids):
        raise ValueError("Shared structure group")
    if set(phrases[i][0].casefold() for i in np.ravel(stages["calibration"])) & set(
            phrases[i][0].casefold() for i in np.ravel(stages["validation"])):
        raise ValueError("Shared calibration phrase")
    permitted = np.flatnonzero(fit & ~np.isin(groups, groups[test]))
    train = np.random.default_rng(SEED+1).permutation(permitted)[:768]
    if len(train) != 768 or set(rows[i]["object"] for i in test) - set(rows[i]["object"] for i in train):
        raise ValueError("Missing reference rows or classes")
    return dict(tier=TIER, stages=stages, train=train.tolist(), lengths=lengths.tolist(),
                classes={k: [rows[i]["object"] for i,j in v] for k,v in stages.items()},
                inputs=dict(selection=digest(prior), cohort=json.loads(
                    (PRIOR/"panel/lock.json").read_text())["cohort"]))


def main(out, paths):
    stamp = clean()
    encoders = [tokenizer(path, tag) for path, tag in zip(paths, ORDER, strict=True)]
    panel = select(encoders)
    out.mkdir()
    save(out/"panel.json", panel)
    save(out/"lock.json", dict(tier=TIER, commit=stamp, panel=digest(out/"panel.json")))
    print({k: (len(v), len(set(panel["classes"][k]))) for k,v in panel["stages"].items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
