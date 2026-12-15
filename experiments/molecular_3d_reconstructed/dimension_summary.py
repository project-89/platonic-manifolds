"""M3D-07. Paired spectral and prediction contrasts from locked observations."""

from collections import Counter
from statistics import median

import numpy as np

from .adapter import require
from .dimension_spectra import geometry
from .native_atlas import affinity
from .native_summary import FAMILIES
from .transition_summary import ARMS, LIVE, MARGIN, TARGETS, summarize as score

CELLS = (("d16_half", 16, .5), ("d16_one", 16, 1.),
         ("d32_half", 32, .5), ("d32_one", 32, 1.))


def _solver(rows):
    return dict(fits=len(rows), converged=sum(r["converged"] for r in rows),
                stops=dict(Counter(r["stop"] for r in rows)),
                median_steps=median(r["steps"] for r in rows),
                median_gradient=median(r["gradient"] for r in rows),
                max_gradient=max(r["gradient"] for r in rows))


def _cell(parent, record):
    folds, dim, p = record["folds"], record["dim"], record["p"]
    raw = dict(parent, folds=folds, pre_run_bundle_sha256=record["pre_run_bundle_sha256"])
    scores = score(raw)
    spectra, crossed_folds = {}, []
    for f, cross in zip(folds, record["crossed"], strict=True):
        family = f["family"]
        require(cross["family"] == family and cross["q"] == 1.5 - p, "Wrong insertion control")
        # Substitute just the held-out live forecasts to reuse identical labels,
        # split checks and loss denominators. Only the standard arms receive verdicts.
        predictions = dict(f["predictions"])
        votes = dict(f["votes"])
        predictions[LIVE], votes[LIVE] = cross["predictions"], cross
        crossed_folds.append(dict(f, predictions=predictions, votes=votes))

        ref = np.concatenate([parent["states"][rid]["live"] for rid in f["train"]]).reshape(-1, 2, 12)
        kernel = affinity(ref, ref[:0])[0]
        live = f["diagnostics"]["live"]
        require(np.shape(live["anchors"]) == (len(ref), dim), "Wrong reference dimensions")
        g = geometry(kernel, live["anchors"])
        capital = g["capital_half" if p == .5 else "capital_one"]
        require(np.isclose(g["pr"], live["pr"], rtol=1e-10, atol=1e-10)
                and np.isclose(capital, live["capital"][-1], rtol=1e-10, atol=1e-10),
                "Spectral replay differs from live solve")
        spectra[family] = g

    alt = score(dict(raw, folds=crossed_folds))
    crossed = {key: alt["endpoints"][key]["methods"][LIVE] for key in TARGETS}
    medians = {key: median(g[key] for g in spectra.values())
               for key, value in spectra["R1"].items() if np.isscalar(value)}
    solver = dict(all=_solver([f["diagnostics"][a] for f in folds for a in ARMS]),
                  live=_solver([f["diagnostics"]["live"] for f in folds]))
    return dict(dim=dim, p=p, scores=scores, crossed=crossed, crossed_caps=alt["caps"][LIVE],
                geometry=spectra, medians=medians, solver=solver)


def _forecasts(cell, target):
    native = cell["scores"]["endpoints"][target]["methods"][LIVE]
    fixed = native if cell["p"] == .5 else cell["crossed"][target]
    return native, fixed


def contrast(before, after):
    """Positive changes denote more spectral spread or less prediction error."""
    def delta(a, b):
        return {k: b[k] - a[k] for k in before["medians"]}

    changes = {f: delta(before["geometry"][f], after["geometry"][f]) for f in FAMILIES}
    # Count native votes once. Only p=1 has a separate q=1/2 intervention.
    capped = sum(c["scores"]["counts"]["capped"] + (c["crossed_caps"] if c["p"] == 1. else 0)
                 for c in (before, after))
    result = dict(delta_medians=delta(before["medians"], after["medians"]),
                  delta_geometry=changes, capped=capped)
    for target in TARGETS:
        a, aq = _forecasts(before, target)
        b, bq = _forecasts(after, target)
        families = {f: dict(pr_change=changes[f]["pr"],
                            native_gain=a["families"][f] - b["families"][f],
                            fixed_gain=aq["families"][f] - bq["families"][f]) for f in FAMILIES}
        result[target] = dict(native_gain=a["loss"] - b["loss"], fixed_gain=aq["loss"] - bq["loss"],
                              families=families, joint_wins=sum(min(v.values()) > MARGIN
                                                                for v in families.values()))
    return result


def decision(primary_contrast):
    force = primary_contrast["force"]
    passed = (primary_contrast["delta_medians"]["pr"] > MARGIN
              and min(force["native_gain"], force["fixed_gain"]) > MARGIN
              and force["joint_wins"] >= 4 and primary_contrast["capped"] == 0)
    return "PASS" if passed else "HONEST NULL"


def summarize(parent, records):
    require(tuple((r["name"], r["dim"], r["p"]) for r in records) == CELLS,
            "Incomplete or reordered dimension grid")
    bundle = records[0]["pre_run_bundle_sha256"]
    require(all(r["pre_run_bundle_sha256"] == bundle for r in records), "Mixed dimension bundles")
    cells = {r["name"]: _cell(parent, r) for r in records}
    contrasts = dict(exponent_16=contrast(cells["d16_half"], cells["d16_one"]),
                     exponent_32=contrast(cells["d32_half"], cells["d32_one"]),
                     width_half=contrast(cells["d16_half"], cells["d32_half"]),
                     width_one=contrast(cells["d16_one"], cells["d32_one"]))
    # Interaction is the exponent effect at 32D minus its effect at 16D.
    a, b = contrasts["exponent_16"], contrasts["exponent_32"]
    interaction = {target: {k: b[target][k] - a[target][k] for k in ("native_gain", "fixed_gain")}
                   for target in TARGETS}
    interaction["delta_medians"] = {k: b["delta_medians"][k] - a["delta_medians"][k]
                                    for k in a["delta_medians"]}
    return dict(tier=parent["tier"], pre_run_bundle_sha256=bundle, cells=cells, contrasts=contrasts,
                interaction=interaction, primary=decision(a))
