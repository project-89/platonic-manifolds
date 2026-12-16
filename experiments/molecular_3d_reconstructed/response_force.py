"""M3D-11. Analytic LP096 forces on straight triatomics and controlled displacements."""

import importlib.util
from itertools import combinations

import numpy as np

from .adapter import ROOT, require
from .native_run import encode
from hashlib import sha256

UPSTREAM = ROOT.parent.parent / "coherence-worktrees/wt-foundation-rung25/experiments/lattice_physics"
SOURCE = UPSTREAM / "exp_lp096_living_covalent_bonding_and_cgc.py"
BASIS = UPSTREAM / "data/bse_pople_basis_v1.json"
PAIRS = tuple(combinations(range(3), 2))
SMALL, LARGE = "6-31G", "6-31+G(d,p)"
SPECIES = {
    "CO2": ((8, 6, 8), 0, 2.20, 2.20),
    "N2O": ((7, 7, 8), 0, 2.13, 2.24),
    "HCN": ((1, 6, 7), 0, 2.01, 2.19),
    "HNC": ((1, 7, 6), 0, 1.88, 2.21),
    "FHF": ((9, 1, 9), -1, 2.15, 2.15),
}
DEV = ((1, 8, 1), 0, 1.80, 2.10)


def frame(name, spec, scale=1.0):
    z, charge, a, b = spec
    return dict(id=f"{name}-{round(scale*100)}", group="HCN" if name == "HNC" else name,
                Z=list(z), charge=charge, xyz=[[-a*scale, 0., 0.], [0., 0., 0.], [b*scale, 0., 0.]])


def cases():
    rows, groups, seen = [], {}, set()
    for name, spec in SPECIES.items():
        for scale in (.92, .96, 1., 1.04, 1.08):
            row = frame(name, spec, scale)
            z, xyz = row["Z"], np.array(row["xyz"])
            composition = sha256(encode([sorted(z), row["charge"]])).hexdigest()
            pairs = sorted([*sorted([z[i], z[j]]), float(np.linalg.norm(xyz[i]-xyz[j]))]
                           for i, j in PAIRS)
            geometry = sha256(encode([composition, pairs])).hexdigest()
            require(groups.setdefault(composition, row["group"]) == row["group"]
                    and geometry not in seen, "Composition or geometry overlap")
            seen.add(geometry)
            rows.append(dict(**row, geometry=geometry, composition=composition))
    return rows


def axial(xyz, m, i, j):
    delta = xyz[j]-xyz[i]
    distance = np.linalg.norm(delta)
    require(distance > 0, "Coincident centers")
    u = np.zeros((3, 3))
    e = delta/distance
    u[i], u[j] = -m[j]*e/(m[i]+m[j]), m[i]*e/(m[i]+m[j])
    require(abs((u[j]-u[i]) @ e - 1) < 1e-12, "Wrong distance increment")
    return u


def transverse(m, axis):
    v = np.zeros((3, 3))
    v[1] = axis
    return v - m @ v / sum(m)


def nuclear_force(xyz, z):
    force = np.zeros_like(xyz, dtype=float)
    for i, j in PAIRS:
        delta = xyz[i]-xyz[j]
        f = z[i]*z[j]*delta / np.linalg.norm(delta)**3
        force[i] += f
        force[j] -= f
    return force


class Instrument:
    def __init__(self, work):
        spec = importlib.util.spec_from_file_location("lp096_response", SOURCE)
        lp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lp)
        lib, self.kernel = lp.compile_c99_kernel(work)
        self.lp, self.lib, self.data = lp, lp.get_c99_lib(lib), lp.load_bse_bases(BASIS)
        self.calls = 0
        self.context = {}

    def center(self, case, basis=SMALL):
        z = np.array(case["Z"], dtype=float)
        xyz = np.array(case["xyz"], dtype=float)
        self.context = dict(id=case["id"], basis=basis, stage="center")
        basis_data = self.lp.build_basis(self.lib, self.data, z, basis)
        masses = np.array([self.lp.ATOMIC_MASSES[int(i)] for i in z])

        def evaluate(point, initial=None, grad=True):
            self.calls += 1
            res = self.lp.solve_scf(self.lib, point, z, basis_data, charge=case["charge"],
                                    mult=1, uhf=False, tol=1e-10, need_grad=grad, init_P=initial)
            obs = {k: res[k] for k in ("E", "E_elec", "E_nuc", "S2", "iters", "err", "converged")}
            require(res["converged"] and res["S2"] == 0 and res["err"] < 1e-9, "Singlet SCF failure")
            obs["xyz"] = point.tolist()
            if grad:
                force = -res["grad"]
                nuclear = nuclear_force(point, z)
                obs.update(force=force.tolist(), nuclear=nuclear.tolist(),
                           electronic=(force-nuclear).tolist())
            return obs, res

        obs, result = evaluate(xyz)
        density = (result["Pa"], result["Pb"])
        meta = [self.lp.pair_coherence_metrics(self.lib, result["D_low"], result["S"],
                                               basis_data, i, j) for i, j in PAIRS]
        row = dict(case=case, basis=basis, masses=masses.tolist(), center=obs, pairs=meta)

        def probe(u, h, cold=False):
            require(np.linalg.norm(masses @ u) < 1e-12, "Center of mass changed")
            steps = (-h, 0., h) if cold else (-h, h)
            records = []
            for step in steps:
                self.context.update(stage="cold" if cold else "displaced", u=u.tolist(), step=step)
                records.append(evaluate(xyz+step*u, None if cold else density, not cold)[0])
            return dict(u=u.tolist(), h=h, points=records)

        return row, probe

    def stretch(self, case):
        row, probe = self.center(case)
        xyz, masses = np.array(case["xyz"]), np.array(row["masses"])
        row["axial"] = [[probe(axial(xyz, masses, i, j), h) for h in (.002, .001)]
                        for i, j in PAIRS]
        return row

    def bend(self, case, axis=(0., 1., 0.), large=False):
        row, probe = self.center(case, LARGE if large else SMALL)
        masses, xyz = np.array(row["masses"]), np.array(case["xyz"])
        v = transverse(masses, axis)
        require(abs(np.linalg.norm(v[1]-v[0])-1) < 1e-12 and
                all(abs(np.sum(v*axial(xyz, masses, *p))) < 1e-12 for p in PAIRS),
                "Held-out direction not transverse")
        row["side"] = [probe(v, .002)] if large else [probe(v, h) for h in (.004, .002)]
        if not large:
            row["cold"] = probe(v, .003, True)
        return row
