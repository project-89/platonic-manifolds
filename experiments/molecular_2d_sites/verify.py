"""Reconstruct selection, stage transitions and summary tables without a decoder."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from .analysis import choices, panel, stages, summarize, tasks
from .panel import HERE, RESULTS, ORDER, MODELS, TIER, digest
from . import maps


def projected(folder, cohort):
    refs = np.array(cohort["train"])
    pairs = np.array(cohort["stages"]["transfer"])
    with np.load(folder/"controls.npz") as archive:
        for k, v in maps.controls(refs, pairs).items():
            np.testing.assert_array_equal(archive[k], v)
    for tag in ORDER:
        for task in tasks("transfer"):
            path = folder/(tag+"_"+task+"_states.npz")
            with np.load(path) as archive:
                ids, values = archive["ids"], archive["values"]
            np.testing.assert_array_equal(ids, np.r_[refs, pairs.ravel()])
            states = np.zeros((1011, *values.shape[1:]), dtype=values.dtype)
            states[ids] = values
            patches = maps.project(refs, pairs, states)
            np.testing.assert_array_equal(patches["native"], states[pairs])
            np.testing.assert_array_equal(patches["centroid"][:, 0], patches["centroid"][:, 1])
            # Perturb all held-out decoder states. No learned projection may
            # depend on them except the oracle and raw native controls.
            states[pairs] = states[pairs[:, ::-1]]
            perturbed = maps.project(refs, pairs, states)
            for k in patches:
                if np.array_equal(patches[k], perturbed[k]) == (k in ("native", "oracle")):
                    raise ValueError(f"Held-out dependence mismatch: {tag} {task} {k}")
            print(tag, task, "held-out state check passed")


def validate(raw, check_maps=False):
    cohort = panel()
    root = raw/"lock.json"
    lock = json.loads(root.read_text())
    if (lock["models"] != MODELS or lock["protocol"] != digest(HERE/"PROTOCOL.md")
            or lock["panel"] != digest(RESULTS/"panel/panel.json")):
        raise ValueError("Changed inputs")
    previous, cal, reports = root, None, {}
    for stage in stages():
        folder = raw/stage
        verify(folder)
        expected = dict(tier=TIER, specs=choices(stage, cal), previous=digest(previous),
                        pre_run_bundle_sha256=digest(root))
        if json.loads((folder/"lock.json").read_text()) != expected:
            raise ValueError("Incorrect stage lock")
        summary = summarize(folder, stage, cal)
        if summary != json.loads((folder/"scores.json").read_text()):
            raise ValueError("Changed scores")
        reports[stage] = summary
        previous = folder/"manifest.json"
        primary = summary["mechanism"]
        if stage == "calibration":
            cal = primary
            print("winner", cal["winner"])
        if stage == "validation" and not primary["site_pass"]:
            if (raw/"transfer").exists():
                raise ValueError("Transfer after failed validation")
            break
        if stage == "transfer" and check_maps:
            projected(folder, cohort)
    if json.loads((raw/"complete.json").read_text()) != dict(
            tier=TIER, last=stage, manifest=digest(previous)):
        raise ValueError("Incomplete stage chain")
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=RESULTS/"raw")
    p.add_argument("--check-maps", action="store_true")
    opts = p.parse_args()
    reports = validate(opts.raw, opts.check_maps)
    for stage, summary in reports.items():
        for task, result in summary.items():
            print(stage, task, result.get("site_pass"), result.get("direct_pass"))
            for arm, r in result["arms"].items():
                print(arm, *(round(r[k]*100, 2) for k in ("mean","low","high")),
                      r["correct"], r["reverse"])
