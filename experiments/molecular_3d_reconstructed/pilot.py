"""M3D-01. Same conformer, same readout. Only the density channel varies."""

import numpy as np
from scipy.spatial.distance import cdist

from .adapter import (BOHR_A, ELEMENTS, K_GRID, PERTURBATIONS, SOLVES,
                      debye_density, max_error, require)
from .coverage import v1

TIER = "PRELIMINARY / EXPLORATORY"


def check_legacy(table):
    """Replay the real v1 function, including the non-integer WK95 f(0) values."""
    require(v1.BOHR_A == BOHR_A and np.array_equal(v1.K_GRID, K_GRID), "Legacy grid or Bohr mismatch")
    Z = np.array(list(ELEMENTS))
    checks = {}
    for arm in ("wk95_free", "wk95_bonded"):
        fk, f0 = table.atomic_form_factors(Z, arm=arm)
        legacy, zero = v1.atomic_form_factors(Z, free_atom_h=arm == "wk95_free")
        errs = dict(heavy_fk=max_error(fk[1:], legacy[1:]), heavy_f0=max_error(f0[1:], zero[1:]),
                    H_fk=max_error(fk[0], legacy[0]), H_f0=abs(float(f0[0] - zero[0])))
        require(max(errs.values()) < 1e-12, f"Legacy parity {arm}")
        checks[arm] = errs
    return checks


def measure_row(table, idx, geometry):
    Z, xyz, charges, hops, graph = geometry
    distances = cdist(xyz, xyz)
    # D2 depends only on the geometry, topology and partial charges. Store it once.
    row = dict(id=idx, log_power={}, graph_log_power={}, parity={}, clipped=[])
    for kind, matrix, arms in (("log_power", distances, table.arms),
                               ("graph_log_power", graph, ("living", "wk95_free"))):
        for arm in arms:
            values = table.atomic_form_factors(Z, arm=arm)
            result = debye_density(matrix, *values)
            row[kind][arm] = result["D1_log"].tolist()
            if result["clipped_neg_P_rho"]:
                row["clipped"].append([kind, arm])
            if arm in ("wk95_free", "wk95_bonded"):
                baseline = v1.compute_debye_blocks_v1(matrix, Z, charges, topo_hops=hops,
                                                       free_atom_h=arm == "wk95_free")
                row["parity"][kind + "_" + arm] = {
                    key: max_error(result[key], baseline[key]) for key in ("P_rho_raw", "D1_log")
                }
                d2 = baseline["D2"]
                key = "D2" if kind == "log_power" else "graph_D2"
                require(np.isfinite(d2).all() and np.array_equal(row.setdefault(key, d2.tolist()), d2),
                        "Unexpected charge channel change")
    return row


def rms(a, b):
    return float(np.sqrt(np.mean(np.subtract(a, b)**2)))


def contrasts(row):
    p, graph = row["log_power"], row["graph_log_power"]
    shifts = {arm + "_" + perturb: rms(p[arm], p[arm + "_" + perturb])
              for arm in SOLVES for perturb in PERTURBATIONS}
    delta = rms(p["living"], p["frozen"])
    envelope = max(shifts.values())
    values = dict(living_frozen=delta, sensitivity=envelope, margin=delta - envelope, **shifts)
    for arm in ("wk95_free", "wk95_hiso", "wk95_bonded", "living_free_h", "permuted"):
        values["living_vs_" + arm] = rms(p["living"], p[arm])
    for arm in ("wk95_hiso", "wk95_bonded"):
        values["wk95_free_vs_" + arm] = rms(p["wk95_free"], p[arm])
    for arm in graph:
        values[arm + "_geometry"] = rms(p[arm], graph[arm])
    return values


def summarize(raw):
    """Recompute the decision and diagnostic medians from the paired rows."""
    coverage = raw["coverage"]
    rows = coverage["rows"]
    checks = [r for r in rows if r["status"] == "ok"]
    atomic = raw["atomic"]["rows"]
    solves = [r[arm] for r in atomic for arm in SOLVES]
    result = dict(tier=TIER, bridge="FAIL", resolution="NOT EVALUATED",
                  population=len(rows), matched=len(checks), by_element=coverage["by_element"],
                  split_count=len(coverage["splits"]), panel=coverage["panel"],
                  max_atomic_abs={key: max(abs(r[key]) for r in solves) for key in (
                      "bohr_max_abs", "angstrom_max_abs", "f0_minus_Z", "fine_vs_ultrafine_quad_err",
                      "degree6_max_abs_per_Z", "radius42_max_abs_per_Z", "seed1_max_abs_per_Z",
                      "wk95_replay_max_abs")},
                  max_living_frozen_atomic=max(r["living_frozen_max_abs"] for r in atomic))
    if checks:
        result.update(min_bond_A=min(r["min_bond_A"] for r in checks),
                      max_bond_A=max(r["max_bond_A"] for r in checks),
                      max_charge_error_e=max(r["max_charge_error_e"] for r in checks),
                      nonzero_formal_charge=sum(r["formal_charge"] != 0 for r in checks))
    if not coverage["passed"]:
        return result
    panel = raw["spectra"]
    require([row["id"] for row in panel] == coverage["panel"] and len(panel) == 10, "Panel mismatch")
    result["max_parity_error"] = max(v for row in panel for d in row["parity"].values() for v in d.values())
    result["clipped"] = [row["id"] for row in panel if row["clipped"]]
    if result["max_parity_error"] >= 1e-11 or result["clipped"]:
        return result
    pairs = [contrasts(row) for row in panel]
    medians = {key: float(np.median([v[key] for v in pairs])) for key in pairs[0]}
    positive = sum(v["margin"] > 0 for v in pairs)
    result.update(bridge="PASS", resolution="RESOLVED" if positive >= 6 and medians["margin"] > 0
                  else "HONEST NULL", positive_margins=positive, medians=medians,
                  paired=[dict(id=r["id"], **v) for r, v in zip(panel, pairs)])
    return result
