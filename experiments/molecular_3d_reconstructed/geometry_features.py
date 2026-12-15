"""M3D-02. Matched graph and spatial Debye blocks in sealed cohort order."""

import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.spatial.distance import cdist

from .adapter import (INPUTS, K_GRID, RESULTS, ROOT, FormFactors, debye_density,
                      digest, max_error, require)
from .coverage import _conformer, _splits, v1
from .pilot import check_legacy

SPACE_ARMS = {"space": "living", "frozen": "frozen", "wk95_free": "wk95_free",
              "permuted": "permuted"}


def molecular_blocks(table, z, xyz, q, hops, graph):
    """Return 49-vectors, floored graph bins with raw powers, and WK95 error."""
    distances = cdist(xyz, xyz)
    spatial = v1.compute_debye_blocks_v1(distances, z, q, topo_hops=hops, free_atom_h=True)
    topological = v1.compute_debye_blocks_v1(graph, z, q, topo_hops=hops, free_atom_h=True)
    # A shortest-path metric need not admit the 3D embedding assumed by Debye.
    # Retain the pilot log floor on this arm and record every affected bin.
    density = debye_density(graph, *table.atomic_form_factors(z, arm="living"))
    power = density["P_rho_raw"]
    bins = np.flatnonzero(power <= 1e-12)
    clip = dict(bins=bins.tolist(), power=power[bins].tolist())
    blocks = {"graph": np.r_[density["D1_log"], topological["D2"]]}
    require(not spatial["clipped_neg_P_rho"], "Clipped legacy Euclidean density")
    for name, arm in SPACE_ARMS.items():
        density = debye_density(distances, *table.atomic_form_factors(z, arm=arm))
        require(not density["clipped_neg_P_rho"], f"Clipped Euclidean density {arm}")
        blocks[name] = np.r_[density["D1_log"], spatial["D2"]]
        if arm == "wk95_free":
            wk95_error = max(max_error(density[key], spatial[key])
                             for key in ("P_rho_raw", "D1_log"))
            require(wk95_error < 1e-10, "Euclidean WK95 mismatch")
    require(all(v.shape == (49,) and np.isfinite(v).all() for v in blocks.values()),
            "Invalid D1 + D2")
    return blocks, clip, wk95_error


def _pilot_error(blocks, row):
    expected = {"graph": np.r_[row["graph_log_power"]["living"], row["graph_D2"]]}
    for name, arm in SPACE_ARMS.items():
        expected[name] = np.r_[row["log_power"][arm], row["D2"]]
    return max(max_error(blocks[name], ref) for name, ref in expected.items())


def extract():
    """Join every archived conformer once, without labels or replacement geometries."""
    pilot = json.loads((RESULTS / "pilot01/raw.json").read_bytes())
    coverage = pilot["coverage"]
    cohort = ROOT / "experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json"
    archive = INPUTS / "r3d_v1_1_best_conformers.json"
    require(coverage["passed"] and digest(cohort) == coverage["cohort_sha256"]
            and digest(archive) == coverage["conformers_sha256"], "M3D-01 inputs changed")
    items = json.loads(cohort.read_bytes())["items"]
    records = json.loads(archive.read_bytes())
    saved = {x["idx"]: x for x in records}
    rows = coverage["rows"]
    n = len(items)
    require(n == len(rows) == len(records) == 1011 and set(saved) == set(range(n)),
            "Missing or duplicate archived rows")
    splits, _, _ = _splits(items)
    require(splits == coverage["splits"], "M3D-01 splits changed")
    panel = {row["id"]: row for row in pilot["spectra"]}
    require(len(panel) == len(pilot["spectra"]) == 10 and list(panel) == coverage["panel"]
            and set(panel) <= set(saved), "M3D-01 panel mismatch")

    table = FormFactors()
    legacy = check_legacy(table)
    features = {name: np.empty((n, 49)) for name in ("graph", *SPACE_ARMS)}
    nuisance = np.empty((n, 9))
    clips = []
    max_wk95_error = max_pilot_error = 0.
    for i, (item, row) in enumerate(zip(items, rows)):
        require(i == item["id"] == row["id"] and row["status"] == "ok"
                and item["chembl_id"] == row["chembl_id"] and item["ik14"] == row["ik14"],
                f"M3D-01 identity mismatch at row {i}")
        # _conformer checks the signed parent IK14 and restores explicit H in archive order.
        z, xyz, q, mh = _conformer(item, saved[i], dict(row))
        blocks, clip, error = molecular_blocks(table, z, xyz, q, *v1.build_bond_length_graph_matrix(mh))
        max_wk95_error = max(max_wk95_error, error)
        if clip["bins"]:
            clips.append(dict(id=i, **clip))
        if i in panel:
            error = _pilot_error(blocks, panel[i])
            require(error < 1e-10, f"M3D-01 spectrum mismatch at row {i}")
            max_pilot_error = max(max_pilot_error, error)
        for name, block in blocks.items():
            features[name][i] = block
        formal = [a.GetFormalCharge() for a in mh.GetAtoms()]
        nuisance[i] = (Descriptors.MolWt(mh), mh.GetNumHeavyAtoms(), mh.GetNumAtoms(),
                       Descriptors.RingCount(mh), Chem.GetFormalCharge(mh),
                       sum(c > 0 for c in formal), sum(c < 0 for c in formal),
                       np.sqrt(np.mean(q * q)), np.ptp(q))
    require(np.isfinite(nuisance).all(), "Nonfinite size or charge covariates")
    diagnostics = dict(n_matched=n, split_count=len(splits), panel=list(panel),
                       by_element=coverage["by_element"], graph_clips=clips, k_grid=K_GRID.tolist(),
                       max_pilot_error=max_pilot_error, max_wk95_error=max_wk95_error, legacy=legacy)
    return features, nuisance, diagnostics
