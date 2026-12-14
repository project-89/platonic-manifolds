"""Post-run sensitivity checks on the locked predictions. No selection or refits."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from .study import TASKS
from .align import BRIDGE, LLM
from experiments.molecular_2d_scaling.cohort import DRAWS, ROOT, SEED

LARGE = "live/768/256/768/256"
BASE = "live/768/256/128/64"


def contrasts():
    for t in (*LLM, BRIDGE, "cc512", "random"):
        for name, a, b in [
            ("joint", LARGE, "live/128/16/128/16"),
            ("structures_128_768", BASE, "live/128/256/128/64"),
            ("dimension_16_256", "live/768/256/768/16", "live/768/16/768/16"),
            ("dimension_64_256", "live/768/256/768/64", "live/768/64/768/64"),
            ("paired_128_768", "live/768/256/768/64", BASE),
            ("rotation_16_256", LARGE, "live/768/256/768/16"),
            ("structures_768_1280", "live/1280/256/768/256", LARGE),
            ("live_minus_fixed", LARGE, "fixed/768/256/768/256"),
            ("live_minus_lohe", LARGE, "lohe/768/256/768/256"),
            ("live_minus_nystrom", LARGE, "nystrom/768/256/768/256"),
            ("live_minus_dense", LARGE, "dense/768/768/768/256"),
            ("live_minus_spelling", LARGE, "spelling/768/768/768/256")
        ]:
            yield name + "/" + t, a + "/" + t, b + "/" + t
        yield "shuffle/" + t, LARGE + "/" + t, LARGE + "/shuffle_" + t
    for t in LLM:
        yield "via_minus_direct/" + t, LARGE + "/via_" + t, LARGE + "/" + t
        yield "atlas_minus_random/" + t, "text/1b_768/768/256/" + t, "text/random/768/256/" + t
        yield "atlas_rotation_16_256/" + t, "text/1b_768/768/256/" + t, "text/1b_768/768/16/" + t


def check(raw):
    meta = json.loads((raw / "cohort.json").read_bytes())
    _, g = np.unique(meta["groups"], return_inverse=True)
    layout = list(contrasts())
    keys = sorted({k for _, a, b in layout for k in (a, b)})
    hits = {k: np.full((DRAWS, len(g)), np.nan) for k in keys}
    shared = decisions = converged = fits = 0
    for f, d in TASKS:
        item = json.loads(gzip.decompress((raw / f"f{f}d{d}.json.gz").read_bytes()))
        old = ROOT / f"results/molecular_2d_scaling/raw/fold{f}_draw{d}.json"
        previous = json.loads(old.read_bytes())
        if item["test"] != previous["test"] or item["train"] != previous["train"]:
            raise ValueError("M2D-01 splits changed")
        for k, v in item["diagnostics"].items():
            if k.startswith("lohe/"):
                continue
            fits += 1
            converged += v["converged"]
            n, dim = k.split("/")
            a = item["records"][f"live/{n}/{dim}/128/16/bio"]["swaps"]
            b = previous["sizes"][n]["fits"][dim]["arms"]["live"]["bare"]
            if a != b:
                raise ValueError(f"M2D-01 decision mismatch {k}")
            shared += 1
            decisions += len(a)
        for k in keys:
            v = item["records"][k]
            hits[k][d, item["test"]] = np.clip((10 - np.array(v["ahead"])) / v["tied"], 0, 1)
    diff = np.stack([hits[a] - hits[b] for _, a, b in layout], axis=-1)
    if not np.isfinite(diff).all():
        raise ValueError("Incomplete retrieval outcomes")
    sums = np.zeros((g.max() + 1, len(layout)))
    np.add.at(sums, g, diff.mean(0))
    boot = np.random.default_rng(SEED).multinomial(len(sums), np.full(len(sums), 1/len(sums)), size=4000)
    means = (boot @ sums) / (boot @ np.bincount(g))[:, None]
    bands = np.percentile(means, [2.5, 97.5], axis=0)
    return dict(tier="PRELIMINARY / EXPLORATORY", note="Post hoc, conditional on fitted maps",
                replicated_cells=shared, replicated_pair_decisions=decisions,
                converged=converged, capital_fits=fits,
                top10={name: dict(a=a, b=b, diff=diff[:, :, i].mean(),
                                  draws=diff[:, :, i].mean(1).tolist(), band=bands[:, i].tolist())
                       for i, (name, a, b) in enumerate(layout)})


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=1, sort_keys=True, allow_nan=False))
