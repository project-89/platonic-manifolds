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
from experiments.molecular_2d_replication_gpu.prepare import source_arrays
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
        data,names = source_arrays(base,fresh,z)
    # Keep only the unaligned inputs. The I5 helper's cached full fits are excluded.
    data = {k:v for k,v in data.items() if k.endswith("_x") or
            k in ("live_q","fp_q","fixed_q","spelling_q","name_q")}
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
