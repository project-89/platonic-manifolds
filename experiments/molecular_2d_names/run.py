"""Run the I2 early-span intervention on the new I3 panel, without tuning."""
from importlib.metadata import version
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np

from experiments.molecular_2d_intervention.recipient import Recipient
from experiments.molecular_2d_intervention.run import archive
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_sites.panel import MODELS, cut, span
from experiments.molecular_2d_sites.run import evaluate, extract
from .analysis import directions, load_panel, subset, summarize
from .maps import controls, project
from .panel import (ORDER, TIER, HERE, RESULTS, clean, completion, digest,
                    layout, prompt, save)


def run_model(model, tag, panel, features, out):
    names = [r["subject"] for r in panel["rows"]]
    ids = np.arange(len(names))
    host, seqs, lengths, start = layout(model.encode, names, "name")
    if not np.array_equal(lengths,[r["lengths"][ORDER.index(tag)] for r in panel["rows"]]):
        raise ValueError("Changed name lengths")
    lo,hi = span(start,len(host),"span")
    # All six slots precede the question. The two tasks share one set of states.
    states = extract(model, seqs, ids, lo, hi)
    patches = project(tag, panel, features, states)
    pairs = ids.reshape(-1,2)
    archive(out/(tag+"_state.npz"), pairs=pairs, states=states, arms=np.array(list(patches)),
            cosines=directions(patches))
    for task in ("name","mechanism"):
        print(tag,task,flush=True)
        ix = subset(panel,task)
        host, contexts, _, start2 = layout(model.encode,names,task)
        if start2 != start or [x[:hi] for x in contexts] != [x[:hi] for x in seqs]:
            raise ValueError("Subject prefix changed across questions")
        flat = pairs[ix].ravel()
        named = [contexts[i] for i in flat]
        answers = [completion(model.encode, prompt("unknown",task),
                              names[i] if task=="name" else panel["rows"][i]["mechanism"])
                   for i in flat]
        if any(a==b for a,b in zip(answers[::2],answers[1::2])):
            raise ValueError("Nondistinct completions")
        selected = {k:(model.cut,lo,hi,v[ix]) for k,v in patches.items()}
        # I2 evaluates donor-major quartets in local order and records the
        # original I3 pair IDs for both responses, including the sparse subset.
        data = evaluate(model, host, named, answers, selected, pairs[ix])
        archive(out/(tag+"_"+task+".npz"), **data, host=np.array(host),
                named=np.array(named), start=np.array(start))
        mx.clear_cache()


def main(out, paths):
    stamp = clean()
    panel = load_panel()
    folder = RESULTS/"features"
    verify(folder)
    import json
    if json.loads((folder/"lock.json").read_text())["panel"] != digest(RESULTS/"panel/panel.json"):
        raise ValueError("Wrong donor features")
    out.mkdir()
    save(out/"lock.json", dict(tier=TIER,commit=stamp,models=MODELS,
         panel=digest(RESULTS/"panel/panel.json"), features=digest(folder/"manifest.json"),
         protocol=digest(HERE/"PROTOCOL.md"),
         versions={k:version(k) for k in ("numpy","scipy","mlx","mlx-lm","tokenizers")}))
    archive(out/"controls.npz",**controls(len(panel["pairs"])))
    features = dict(np.load(folder/"features.npz"))
    for tag,path in zip(ORDER,paths,strict=True):
        print("load",tag,flush=True)
        model = Recipient(path,tag)
        model.cut = cut(tag,"early")
        save(out/(tag+"_parity.json"),model.check())
        run_model(model, tag, panel, features, out)
        del model
        mx.clear_cache()
    save(out/"summary.json", summarize(out))
    save(out/"manifest.json", {p.name:digest(p) for p in sorted(out.iterdir())})
    print("complete",flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(Path,sys.argv[2:])))
