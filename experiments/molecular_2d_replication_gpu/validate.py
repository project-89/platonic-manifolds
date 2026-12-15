"""Reproduce pilot states with I5 code on old prompts. No fresh recipient outcomes."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_gpu.prepare import RESULTS, load_panel, _reference, source_arrays
from .panel import save


def validate(bundle):
    sys.path.insert(0,str(bundle))
    import ladder
    new = dict(np.load(bundle/"inputs.npz"))
    old,_ = source_arrays()
    panel = load_panel()
    ref = _reference("qwen",np.array(panel["train"]))
    for k in ("live","fp","fixed","zeronn","spelling"):
        np.testing.assert_array_equal(new[k+"_x"],old[k+"_x"])
    np.testing.assert_array_equal(new["gaussian0_x"],old["random_x"])
    np.testing.assert_array_equal(new["shuffles"][0],old["shuffle"])
    for i in range(8):
        key = f"gaussian{i}"
        old[key+"_x"] = new[key+"_x"]
        old[key+"_q"] = new[key+"_q"][:63]
    old["gaussian0_q"] = old["random_q"]
    old["shuffles"] = new["shuffles"]
    with np.load(RESULTS/"raw/qwen_state.npz") as pilot:
        patches,mu = ladder.project(old,ref,pilot["states"])
        geo = ladder.geometry(patches,mu)
        checked = []
        for j,k in enumerate(pilot["arms"].tolist()):
            alias = k.replace("random","gaussian0")
            if k.endswith("_shuffle"):
                alias += "0"
            if alias in patches:
                np.testing.assert_array_equal(geo["scores"][list(patches).index(alias)],pilot["scores"][j])
                checked.append(k)
        if len(checked)!=13:
            raise ValueError(checked)
        moved = dict(old,name_q=old["name_q"][::-1],spelling_q=old["spelling_q"][::-1])
        again,_ = ladder.project(moved,ref,pilot["states"][::-1])
        for k in set(patches)-{"spelling","native","shared","name"}:
            np.testing.assert_array_equal(again[k],patches[k])
    return dict(tier="PRELIMINARY / EXPLORATORY",exact_pilot_state_tables=checked,
                molecular_arms_invariant=len(patches)-4,fit_count=len(ref),
                fresh_prompts=len(new["prompts"])-len(ref))


if __name__=="__main__":
    result = validate(Path(sys.argv[1]))
    print(json.dumps(result))
    if len(sys.argv)>2:
        save(Path(sys.argv[2]),result)
