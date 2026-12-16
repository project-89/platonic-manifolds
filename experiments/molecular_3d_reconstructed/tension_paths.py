"""M3D-12. Independent fixed-length bends and the axial center motion."""

import numpy as np

from .adapter import require
from .response_force import LARGE, SMALL, transverse
from .response_observations import audit_log, check_force, slope

BEND_STEPS = (.006, .003)
AXIAL_STEPS = (.002, .001)


def fixed_point(xyz, m, q):
    """Hold both adjacent lengths and put the middle atom q above the terminal line."""
    lengths = np.diff(xyz[:, 0])
    require(np.all(lengths > abs(q)) and np.all(xyz[:, 1:] == 0.), "Expected ordered straight frame")
    dx = lengths - np.sqrt(lengths**2 - q**2)
    shift = np.array([[dx[0], 0., 0.], [0., q, 0.], [-dx[1], 0., 0.]])
    point = xyz + (shift - (m @ shift)/m.sum())
    gaps = np.linalg.norm(np.diff(point, axis=0), axis=1)
    require(np.max(abs(gaps-lengths)) < 1e-12 and np.linalg.norm(m @ (point-xyz)) < 1e-12,
            "Bend changed length or center of mass")
    return point


def fixed(inst, case):
    """All five energy samples start independently from the solver's cold guess."""
    lp = inst.lp
    z, xyz = np.array(case["Z"], float), np.array(case["xyz"], float)
    m = np.array([lp.ATOMIC_MASSES[int(i)] for i in z])
    basis = lp.build_basis(inst.lib, inst.data, z, LARGE)
    samples = []
    for q in (0., *[s*h for h in BEND_STEPS for s in (-1, 1)]):
        point = fixed_point(xyz, m, q)
        inst.context = dict(id=case["id"], stage="fixed-length", basis=LARGE, step=q)
        inst.calls += 1
        r = lp.solve_scf(inst.lib, point, z, basis, charge=case["charge"], mult=1,
                         uhf=False, tol=1e-10, need_grad=False, init_P=None)
        require(r["converged"] and r["S2"] == 0 and r["err"] < 1e-9
                and np.isfinite([r["E"], r["E_nuc"], r["E_elec"]]).all()
                and r["n_a"] == r["n_b"] and r["n_a"] + r["n_b"] == sum(z)-case["charge"],
                "Invalid fixed-length singlet")
        obs = {k: r[k] for k in ("E", "E_elec", "E_nuc", "S2", "iters", "err", "converged")}
        samples.append(dict(**obs, xyz=point.tolist(), q=q))
    return dict(case=case, basis=LARGE, masses=m.tolist(), points=samples)


def fixed_value(row, center):
    points = row["points"]
    require(row["basis"] == LARGE and points[0]["xyz"] == center["xyz"], "Bend center drift")
    energies = {x["q"]: x["E"] for x in points}
    gap = abs(energies[0.]-center["E"])
    coarse, fine = [(energies[h]+energies[-h]-2*energies[0.])/h**2 for h in BEND_STEPS]
    require(gap < 1e-7 and abs(fine-coarse) < 1e-4, "Fixed-length resolution failure")
    return dict(b=float(fine), halving=float(abs(fine-coarse)), center_error=float(gap))


def axial_mode(inst, case):
    """Displace the center along the line relative to both ends, with no net translation."""
    row, probe = inst.center(case, SMALL)
    v = transverse(np.array(row["masses"]), (1., 0., 0.))
    row["along"] = [probe(v, h) for h in AXIAL_STEPS]
    return row


def axial_value(row, center):
    require(row["basis"] == SMALL and row["center"] == center, "Axial center drift")
    audit = audit_log()
    check_force(center, audit)
    return slope(center, row["along"], audit)
