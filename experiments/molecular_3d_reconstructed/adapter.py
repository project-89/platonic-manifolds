"""Read the immutable LP096 export as neutral-atom R3D form factors (float64)."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results" / HERE.name
INPUTS = RESULTS / "inputs"
EXPORT = INPUTS / "exp_lp096_r3d_10elem_form_factors.json"
EXPORT_SHA = "070adb72b410e7263fd62a9b30aa28003ca1f4481d3859a3066191fffc24c8eb"
WK95_SHA = "e1bc4474bed6d0e7684e805feaf12243ec0940f8e589e26d3c2c176a5347bd10"
ELEMENTS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
BOHR_A = 0.529177210903
K_GRID = np.geomspace(0.3, 6.0, 24)
K_GRID.flags.writeable = False
SOLVES = ("living", "frozen")
PERTURBATIONS = {"seed1": (8, 60, 1), "degree6": (6, 60, 0), "radius42": (8, 42, 0)}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def max_error(a, b):
    return float(np.max(np.abs(np.subtract(a, b))))


def _wk95(row):
    # WK95 uses s = sin(theta)/lambda, whereas Debye uses k = 4*pi*s.
    a, b = np.asarray(row["a"]), np.asarray(row["b"])
    fk = row["c"] + np.sum(a[:, None] * np.exp(-b[:, None] * (K_GRID / (4*np.pi))**2), axis=0)
    return fk, float(row["c"] + a.sum())


def _quadrature(block, z):
    """Two routes to electron number and scattering, including the k=0 limit."""
    rb, wb, radial, ra, wa, density = (
        np.asarray(block[key], dtype=float) for key in
        ("r_q_bohr", "w_q_bohr", "rho_rad_per_bohr",
         "r_q_angstrom", "w_q_angstrom", "rho_3d_per_angstrom3")
    )
    require(rb.ndim == 1 and rb.size > 0 and
            all(a.shape == rb.shape and np.isfinite(a).all() for a in (rb, wb, radial, ra, wa, density))
            and np.all(rb > 0) and np.all(wb > 0) and radial.min() >= -1e-13, f"Bad radial grid Z={z}")
    conversion = max(max_error(ra, rb * BOHR_A), max_error(wa, wb * BOHR_A),
                     max_error(radial, 4 * np.pi * ra**2 * BOHR_A * density))
    require(conversion < 1e-12, f"Unit conversion Z={z}")
    k = np.r_[0., K_GRID]
    expected = np.r_[block["f_0"], block["f_k"]]
    require(expected.shape == k.shape and np.isfinite(expected).all(), f"Bad form factors Z={z}")
    # np.sinc(t) = sin(pi*t)/(pi*t). Both quadratures already include dr.
    bohr = np.sinc(np.outer(k * BOHR_A, rb) / np.pi) @ (wb * radial)
    angstrom = np.sinc(np.outer(k, ra) / np.pi) @ (wa * 4 * np.pi * ra**2 * density)
    err_b, err_a = max_error(bohr, expected), max_error(angstrom, expected)
    require(max(err_b, err_a) < 1e-12 and abs(expected[0] - z) < 1e-9, f"Quadrature Z={z}")
    return dict(nodes=len(rb), conversion_max_abs=conversion, bohr_max_abs=err_b,
                angstrom_max_abs=err_a, f0_minus_Z=float(expected[0] - z),
                bohr_electrons=float(bohr[0]), angstrom_electrons=float(angstrom[0]))


def _solve(block, z, arm):
    require(block["status"] == "PASS_CONVERGED" and block["fine_vs_ultrafine_quad_err"] < 1e-8,
            f"Unconverged {arm} Z={z}")
    audit = _quadrature(block, z)
    grid = {}
    for r in block["refinement_rows"] + block["replicate_rows"]:
        require((r["Z"], r["living"], r["n_outer"], r["l_max"], r["rel_mode"]) ==
                (z, arm == "living", 10, 3, "x2c"), f"Solver provenance {arm} Z={z}")
        grid[r["deg"], r["R_max"], r["seed"]] = np.asarray(r["f_k"]), r["f0"]
    base = np.asarray(block["f_k"]), block["f_0"]
    require(np.array_equal(base[0], grid[8, 60, 0][0]) and base[1] == grid[8, 60, 0][1],
            f"Unexpected primary solve {arm} Z={z}")
    variants = {arm: base}
    for suffix, key in PERTURBATIONS.items():
        alt = grid[key]
        drift = max_error(alt[0], base[0]) / z
        require(drift < (1e-4 if suffix == "degree6" else 1e-5) and abs(alt[1] - z) < 1e-9,
                f"Refinement {suffix} {arm} Z={z}")
        audit[suffix + "_max_abs_per_Z"] = drift
        variants[arm + "_" + suffix] = alt
    for name in ("electronic_residual", "clr_residual", "fine_vs_ultrafine_quad_err", "plateau_dE"):
        audit[name] = block[name]
    return variants, audit


class FormFactors:
    """Reusable table. Each call returns fresh arrays in the caller's atom order."""

    def __init__(self, export=EXPORT, wk95=INPUTS / "waasmaier_kirfel_1995_v2.json"):
        export, wk95 = Path(export), Path(wk95)
        sidecar = export.with_suffix(".json.sha256")
        raw = export.read_bytes()
        require(sha256(raw).hexdigest() == EXPORT_SHA and
                sidecar.read_text().split() == [EXPORT_SHA, export.name], "Export or sidecar mismatch")
        data = json.loads(raw)
        unit = data["convention"]
        require(data["schema"] == "exp_lp096_r3d_atomic_ff_v1" and
                set(data["elements"]) == set(map(str, ELEMENTS)), "Wrong LP096 schema or elements")
        require((unit["charge"], unit["bohr_A"], unit["momentum"], unit["k_unit"], unit["sinc"])
                == (0, BOHR_A, "4pi_sin_theta_over_lambda", "angstrom^-1", "sin(x)/x")
                and np.array_equal(data["k_grid"], K_GRID), "Wrong units or momentum grid")
        require(digest(wk95) == WK95_SHA == data["provenance"]["wk95_table_sha256"], "WK95 mismatch")
        coeffs = json.loads(wk95.read_bytes())["elements"]
        self._tables = {}
        self.audit = {"export_sha256": EXPORT_SHA, "sidecar_sha256": digest(sidecar),
                      "provenance": data["provenance"], "convention": unit,
                      "k_grid": K_GRID.tolist(), "rows": []}
        for z, symbol in ELEMENTS.items():
            element = data["elements"][str(z)]
            require((element["Z"], element["N"], element["symbol"]) == (z, z, symbol), "Nonneutral atom")
            wk = _wk95(coeffs[symbol])
            row = dict(Z=z, symbol=symbol, wk95_f0_minus_Z=wk[1] - z)
            variants = {}
            for arm in SOLVES:
                block = element[arm]
                models, checks = _solve(block, z, arm)
                variants.update(models)
                checks["wk95_replay_max_abs"] = max_error(wk[0], block["wk95_f_k"])
                require(checks["wk95_replay_max_abs"] < 1e-12 and
                        block["wk95_label"] == ("Hiso" if z == 1 else symbol), "WK95 replay")
                checks["vs_wk95_max_abs"] = max_error(models[arm][0], wk[0])
                row[arm] = checks
            row["living_frozen_max_abs"] = max_error(variants["living"][0], variants["frozen"][0])
            variants.update(wk95_hiso=wk, wk95_free=wk, wk95_bonded=wk, living_free_h=variants["living"])
            if z == 1:
                free = 16 / (4 + (K_GRID * BOHR_A)**2)**2, 1.
                bonded = _wk95(coeffs["H_ITC2006_SDS"])
                variants.update(wk95_free=free, wk95_bonded=bonded, living_free_h=free)
                for name, (fk, f0), ref in (("free", free, "free_H_analytic_f_k"),
                                           ("bonded", bonded, "itc2006_sds_bonded_H_f_k")):
                    err = max_error(fk, element[ref])
                    require(err < 1e-12, f"Hydrogen reference {name}")
                    row[name] = dict(f0=f0, replay_max_abs=err,
                                     living_max_abs=max_error(fk, variants["living"][0]),
                                     vs_hiso_max_abs=max_error(fk, wk[0]))
            for name, model in variants.items():
                self._tables.setdefault(name, {})[z] = model
            self.audit["rows"].append(row)

        numbers = list(ELEMENTS)
        self.donors = dict(zip(numbers, numbers[1:] + numbers[:1]))
        self._tables["permuted"] = {}
        for z, donor in self.donors.items():
            fk, f0 = self._tables["living"][donor]
            self._tables["permuted"][z] = (fk * (z / f0), float(z))

    @property
    def arms(self):
        return tuple(self._tables)

    def atomic_form_factors(self, Z, k_grid=K_GRID, *, arm="living"):
        """Like v1, return (N, 24) and (N,). Hydrogen choice is explicit in arm."""
        zs = np.asarray(Z)
        require(zs.ndim == 1 and zs.size and zs.dtype.kind in "iu", "Expected atomic numbers")
        require(np.array_equal(k_grid, K_GRID), "Only the fixed R3D density grid is supported")
        require(arm in self._tables, f"Unknown density arm {arm}")
        rows = self._tables[arm]
        require(all(z in rows for z in zs), "Element outside the ten-element export")
        fk, f0 = zip(*(rows[z] for z in zs))
        return np.stack(fk), np.asarray(f0, dtype=float)


def debye_density(distances, fk, f0):
    """Normalized ordered-pair Debye power and D1. No partial charges enter D1."""
    distances = np.asarray(distances, dtype=float)
    n = len(f0)
    require(distances.shape == (n, n) and fk.shape == (n, len(K_GRID))
            and np.isfinite(distances).all() and np.all(distances >= 0), "Invalid Debye inputs")
    sinc = np.sinc(K_GRID[:, None, None] * distances / np.pi)
    power = np.einsum("ik,kij,jk->k", fk, sinc, fk) / np.sum(f0)**2
    require(np.isfinite(power).all(), "Nonfinite power")
    return {"P_rho_raw": power, "D1_log": np.log(np.maximum(power, 1e-12)),
            "clipped_neg_P_rho": bool(np.any(power <= 1e-12))}
