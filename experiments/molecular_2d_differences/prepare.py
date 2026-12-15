"""Build held-out molecules, unaligned marginal charts and the six-slot prompts."""
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_anchors.bundle import ROOT, TIER, clean, original
from experiments.molecular_2d_anchors.measure import checked, panel
from experiments.molecular_2d_contrasts.prepare import charts, reference_sets
from experiments.molecular_2d_matrix.prepare import digest, save
from experiments.molecular_2d_names.features import main as features
from experiments.molecular_2d_sites.panel import layout, tokenizer
from .selection import POLICIES

HERE = ROOT/"results/molecular_2d_differences"
PANEL = "a3ed89805dbe91700a0bcdf64b57464be2480983b4dad2657a8b2ffbd4633465"
SELECTION = "0b42b78dae79d749181f114feff10f3eb0a3dadc2ca5851df4c1d12f369c3ca1"


def design():
    fresh = json.loads(checked(HERE/"panel/panel.json",PANEL))
    spec = json.loads(checked(HERE/"selection.json",SELECTION))
    ix = np.array(spec["indices"])
    comp = reference_sets()
    if tuple(spec["policies"])!=POLICIES or ix.shape!=(len(POLICIES)+24,96):
        raise ValueError("Wrong design")
    np.testing.assert_array_equal(ix[1],comp[0])
    np.testing.assert_array_equal(ix[len(POLICIES):],comp[1:])
    return fresh,ix


def prepare(base, tok, dest):
    commit = clean()
    fresh,_ = design()
    fresh["train"] = panel()["train"]
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,commit=commit,selection=SELECTION,panel=PANEL))
    features(base,HERE/"panel/panel.json",dest/"features")
    with np.load(dest/"features/features.npz") as z:
        data,names = charts(base,fresh,z)
    _,seq,lens,start = layout(tokenizer(tok,"qwen"),names,"name")
    np.testing.assert_array_equal(lens[768:],[r["length"] for r in fresh["rows"]])
    with np.load(BytesIO(original()["inputs.npz"])) as old:
        for k in data:
            if k.endswith("_x"):
                np.testing.assert_array_equal(data[k],old[k])
        np.testing.assert_array_equal(seq[:768],old["prompts"][:768])
        if int(old["start"])!=start:
            raise ValueError("Subject span changed")
    np.savez_compressed(dest/"prompts.npz",prompts=np.asarray(seq,dtype=np.int64),start=start)
    np.savez_compressed(dest/"charts.npz",**data)
    save(dest/"inputs.json",dict(tier=TIER,files={k:digest(dest/k) for k in
         ("pre.json","features/manifest.json","charts.npz","prompts.npz")}))
    print(len(names),"prompt rows",digest(dest/"inputs.json"))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
