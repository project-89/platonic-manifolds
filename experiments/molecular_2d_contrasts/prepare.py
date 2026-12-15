"""Build the frozen 2D molecular features, ZeroNN candidates and block-7 prompt rows."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_anchors.bundle import ROOT, TIER, clean, original
from experiments.molecular_2d_anchors.measure import checked, panel
from experiments.molecular_2d_anchors.projection import PATHS, select
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_names.features import main as features
from experiments.molecular_2d_intervention.maps import _chart
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_sites.maps import _sources
from experiments.molecular_2d_sites.panel import inputs
from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool
from experiments.molecular_2d_triples.maps import spelling
from experiments.molecular_2d_sites.panel import layout, tokenizer
from .lock import PANEL

COVERAGE = ROOT / "results/molecular_2d_coverage"
SELECTION = "79c61942bb1dba6a8ed1956c7bff6551b17a3171c0f81bf6a1105ee19da83c3f"


def reference_sets():
    plan = json.loads(checked(COVERAGE/"selection.json", SELECTION))
    ix = np.stack([plan["indices"]["exchange_96"], *[select(j,96)[0] for j in range(PATHS)]])
    if ix.shape != (25,96) or any(len(set(r)) != 96 for r in ix):
        raise ValueError("Expected the selected fit and all 24 random sets")
    with np.load(COVERAGE/"random_96.npz") as a:
        np.testing.assert_array_equal(a["index"],ix[1:])
    return ix


def charts(base, fresh, z):
    """Match I5 marginal charts without requiring a three-role partition of the new rows."""
    tr = np.asarray(fresh["train"])
    old = [r["subject"] for r in inputs()[0]]
    new = [r["subject"] for r in fresh["rows"]]
    names = [old[i] for i in tr] + new
    phys, _ = _sources()
    data = {}
    def add(key, train, test):
        data[key+"_x"], center, axes = _chart(train)
        data[key+"_q"] = unit((test-center) @ axes)
    for key in ("live","fixed","fp"):
        add(key,phys[key][tr],z[key])
    codes = spelling(names,len(tr))
    add("spelling",codes[:len(tr)],codes[len(tr):])
    counts,lens,vocab,p,vectors = count_table(base,old+new)
    np.testing.assert_array_equal(lens[len(old):],[v["atlas_length"] for v in fresh["rows"]])
    for code,dictionary in dictionaries(vocab,p,vectors):
        if code == "atlas" or code.startswith("gaussian"):
            key = "zeronn" if code == "atlas" else code
            table = pool(counts[-len(old)-len(new):],dictionary)
            add(key, table[tr], table[len(old):])
            if code == "atlas":
                np.testing.assert_array_equal(table[len(old):],z["atlas"])
    return data,names


def prepare(base, tok, dest):
    commit = clean()
    panel_path = ROOT/"results/molecular_2d_contrasts/panel/panel.json"
    fresh = json.loads(checked(panel_path,PANEL))
    fresh["train"] = panel()["train"]
    dest.mkdir()
    sets = reference_sets()
    save(dest/"lock.json",dict(tier=TIER,commit=commit,selection=SELECTION,panel=PANEL,indices=sets.tolist()))
    features(base,panel_path,dest/"features")
    with np.load(dest/"features/features.npz") as z:
        data,names = charts(base,fresh,z)
    enc = tokenizer(tok,"qwen")
    _,seq,lengths,start = layout(enc,names,"name")
    np.testing.assert_array_equal(lengths[768:],[r["length"] for r in fresh["rows"]])
    with np.load(BytesIO(original()["inputs.npz"])) as old:
        for k in data:
            if k.endswith("_x"):
                np.testing.assert_array_equal(data[k],old[k])
        np.testing.assert_array_equal(seq[:768],old["prompts"][:768])
        if int(old["start"]) != start:
            raise ValueError("Subject span changed")
    np.savez_compressed(dest/"prompts.npz",prompts=np.asarray(seq,dtype=np.int64),start=start)
    np.savez_compressed(dest/"charts.npz",**data)
    save(dest/"inputs.json",dict(tier=TIER,files={k:digest(dest/k) for k in
        ("lock.json","features/manifest.json","charts.npz","prompts.npz")}))
    print(len(names),"prompt rows",digest(dest/"inputs.json"))


if __name__ == "__main__":
    prepare(*map(Path,sys.argv[1:]))
