"""Rebuild the unchanged marginal charts with the I5E queries."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_anchors.bundle import ROOT, TIER, clean
from experiments.molecular_2d_anchors.measure import checked, panel
from experiments.molecular_2d_contrasts.prepare import charts
from experiments.molecular_2d_differences.prepare import HERE as I5D, SELECTION
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_names.features import main as features
from experiments.molecular_2d_sites.panel import layout, tokenizer

HERE = ROOT/"results/molecular_2d_orientation"
PANEL = "028abc375e617d7cf57a87ee5a84275db1edca05f5eb641ce39a62f2003cd8e1"


def design():
    p = json.loads(checked(HERE/"panel/panel.json", PANEL))
    policy = json.loads(checked(I5D/"selection.json", SELECTION))
    ix = np.array(policy["indices"][:2])
    if policy["policies"][:2] != ["local5","individual"] or ix.shape != (2,96):
        raise ValueError("Changed anchor sets")
    return p, ix


def prepare(base, tok, dest):
    commit = clean()
    fresh, _ = design()
    fresh["train"] = panel()["train"]
    dest.mkdir()
    save(dest/"pre.json", dict(tier=TIER, commit=commit, selection=SELECTION, panel=PANEL))
    features(base, HERE/"panel/panel.json", dest/"features")
    with np.load(dest/"features/features.npz") as z:
        data, names = charts(base, fresh, z)
    _, seq, lengths, start = layout(tokenizer(tok,"qwen"), names, "name")
    np.testing.assert_array_equal(lengths[768:], [r["length"] for r in fresh["rows"]])
    with np.load(I5D/"charts.npz") as old:
        for k in data:
            if k.endswith("_x"):
                np.testing.assert_array_equal(data[k], old[k])
    with np.load(I5D/"prompts.npz") as old:
        np.testing.assert_array_equal(seq[:768], old["prompts"][:768])
        if int(old["start"]) != start:
            raise ValueError("Subject span changed")
    np.savez_compressed(dest/"prompts.npz", prompts=np.asarray(seq,dtype=np.int64), start=start)
    np.savez_compressed(dest/"charts.npz", **data)
    save(dest/"inputs.json", dict(tier=TIER, files={k:digest(dest/k) for k in
         ("pre.json","features/manifest.json","charts.npz","prompts.npz")}))
    print(len(names), "prompt rows", digest(dest/"inputs.json"))


if __name__ == "__main__":
    prepare(*map(Path,sys.argv[1:]))
