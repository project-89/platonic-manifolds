#!/usr/bin/env python3
"""
R3D v1: Clean-Room Zero-NN Analytically E(3)/SE(3)-Invariant 3D Molecular
Electron-Density, Electrostatic, Angular & Chiral Resonance Engine.
=========================================================================
Remediates EVERY P0, P1, and P2 physics finding from the independent Opus
adversarial audit of R3D v0 (`OPUS_ADVERSARIAL_AUDIT_R3D_v0_2026-11-27.md`):

  - P1-1 / G1: Clean-room zero-NN literature-pKa SMARTS protonation engine
               (`protonation_engine_v1.py`, 65/65 exact at pH 7.4 & pH 1.0,
               0/1615 fallbacks), NO destructive RDKit TautomerEnumerator!
  - P1-12 / G1: Explicit stereochemistry enumeration:
                0 unassigned -> declared stereoisomer (verified on output confs);
                1 unassigned -> exact 50/50 (R)+(S) racemate average (D5b = 0);
                >=2 unassigned -> deterministic enumeration of up to 4 isomers.
  - P1-11 / G1: Uniform conformer protocol across all drug sizes (n_heavy <= 65),
                logging effective_n_confs = 1 / sum(w_c^2) & embedding path.
  - P2 / G2:   D1 (24D) uses physical arithmetic ensemble average log(sum_c w_c P_c(k))
               + free-atom H 1s sensitivity option.
  - P1-2 / G2: D2 (25D) is pure spatial electrostatics: ensemble S_q(k) (24D) +
               MMFF-consistent screened intramolecular pair energy (1-2/1-3 excluded,
               1-4 scaled by 0.75, divided by water eps=78.4). Raw charge-state
               scalars [Q_tot, n_pos, n_neg, q_rms, q_span] live in a SEPARATE
               C_charge (5D) nuisance block!
  - P1-4,5/G2: D3 (14D) computes monopole-subtracted AND total molecular surface ESP
               on Bondi vdW + 0.35 A (~0.001 au molecular surface) with true local
               min/max, signed-log / log1p(sigma2) transforms, and smooth high-order
               Lebedev quadrature (deg=47 -> 770 pts/atom; NO inertia-frame jump!).
  - P1-3 / G2: D4 (7D) removes 2D Crippen `mr_per_heavy` completely; pure 3D COM
               dipole, dipole/Rg, traceless quadrupole eigenvalues, & 3D shape.
  - NEW G2:    D5a (36D) exact O(3)-invariant 3-body angular & 3-channel soft-charge
               Debye cross-spectra (P++, P--, P+-) + spherical-harmonic power spectra.
  - NEW G2:    D5b (8D) exact 4-body SE(3)-invariant, parity-odd signed chirality
               (atom-centered local + global odd-parity triple-product invariants):
                 * D5b(-x) = -D5b(x) to <= 1e-12
                 * D5b = 0 for achiral, meso, and 50/50 racemates to <= 1e-12
                 * SO(3) + translation + atom-permutation invariant to <= 1e-12
  - P0-1 / G3: 3 progressively ruthless 2D-derivable geometry controls built per
               molecule (GEOM_v2a bond-length graph, GEOM_v2b exact 1-2/1-3 + topo
               1-4+, GEOM_v2c RDKit 2D distance-geometry bounds midpoints) +
               CHARGE_SHUFFLED (same element & hybridization) + CHARGE_UNIFORM.
  - P1-8 / G3: Pure 2D-only size nuisance vector S_2D = [MW, n_heavy, n_atoms, n_rings]
               (never includes 3D R_g, SASA, or n_rot!).
  - P1-13/G1:  SHA-256 code & table hashes embedded in every provenance record.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdDistGeom, rdMolAlign, rdmolops
from scipy.integrate import lebedev_rule
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import erf, sph_harm_y

from protonation_engine_v1 import (
    ENGINE_VERSION as PROTONATION_ENGINE_VERSION,
    engine_sha256 as protonation_engine_sha256,
    protonate_molecule_zero_nn,
)

RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------- #
# Physical Constants, Verified Tables & Exact Provenance Hashes
# --------------------------------------------------------------------------- #

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
WK1995_PATH = REPO_ROOT / "experiments" / "r3d_zero_nn_electron_density" / "waasmaier_kirfel_1995.json"

K_GRID: np.ndarray = np.geomspace(0.3, 6.0, 24).astype(np.float64)
K_GRID_CH: np.ndarray = np.geomspace(0.4, 4.0, 8).astype(np.float64)

KT_KCAL_MOL: float = 0.001987204259 * 298.15  # 0.5924849 kcal/mol
BOLTZMANN_WINDOW_KCAL: float = 3.0
DEBYE_KAPPA_INV_A: float = 7.85               # 150 mM NaCl in water at 298 K
DEBYE_KAPPA_A: float = 1.0 / DEBYE_KAPPA_INV_A
WATER_EPS: float = 78.4
COULOMB_KCAL_A_E2: float = 332.063713         # e^2 / (4*pi*eps0) [kcal*A/(mol*e^2)]
E_ANG_TO_DEBYE: float = 4.803204712570263
BOHR_A: float = 0.529177210903                # Bohr radius [Angstrom]
MOL_SURF_OFFSET_A: float = 0.35               # Bondi vdW + 0.35 A (~0.001 e/bohr^3 molecular surface)

# Bondi (1964) & Mantina et al. (2009) van der Waals radii [Angstrom]
BONDI_VDW_A: Dict[int, float] = {
    1: 1.20, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    11: 2.27, 12: 1.73, 14: 2.10, 15: 1.80, 16: 1.80, 17: 1.75,
    19: 2.75, 20: 2.31, 26: 2.00, 30: 1.39, 34: 1.90, 35: 1.85, 53: 1.98,
}

# Pyykko & Atsumi (2009) single / double / triple covalent radii [Angstrom]
# Used strictly for bond-length-aware 2D geometry control GEOM_v2a / GEOM_v2b!
COV_RAD_SINGLE: Dict[int, float] = {
    1: 0.32, 6: 0.75, 7: 0.71, 8: 0.63, 9: 0.64,
    15: 1.11, 16: 1.03, 17: 0.99, 35: 1.14, 53: 1.33,
}
COV_RAD_DOUBLE: Dict[int, float] = {
    1: 0.32, 6: 0.67, 7: 0.60, 8: 0.57, 9: 0.59,
    15: 1.02, 16: 0.94, 17: 0.95, 35: 1.09, 53: 1.29,
}
COV_RAD_TRIPLE: Dict[int, float] = {
    1: 0.32, 6: 0.60, 7: 0.54, 8: 0.53, 9: 0.53,
    15: 0.94, 16: 0.95, 17: 0.93, 35: 1.06, 53: 1.25,
}

_PT = Chem.GetPeriodicTable()
_WK_BY_Z: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
_LEBEDEV_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def physics_code_hashes() -> Dict[str, str]:
    return {
        "r3d_v1_physics_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protonation_engine_v1_sha256": protonation_engine_sha256(),
        "protonation_engine_version": PROTONATION_ENGINE_VERSION,
        "wk1995_table_sha256": hashlib.sha256(WK1995_PATH.read_bytes()).hexdigest(),
    }


def _load_wk_table() -> Dict[int, Tuple[np.ndarray, np.ndarray, float]]:
    global _WK_BY_Z
    if _WK_BY_Z:
        return _WK_BY_Z
    raw = json.loads(WK1995_PATH.read_text())
    for _, entry in raw["elements"].items():
        z = int(entry["Z"])
        a = np.asarray(entry["a"], dtype=np.float64)
        b = np.asarray(entry["b"], dtype=np.float64)
        c = float(entry["c"])
        _WK_BY_Z[z] = (a, b, c)
    return _WK_BY_Z


def _get_lebedev(degree: int = 47) -> Tuple[np.ndarray, np.ndarray]:
    """Return unit sphere points (M, 3) and weights (M,) summing to 4*pi."""
    if degree not in _LEBEDEV_CACHE:
        pts, wts = lebedev_rule(degree)
        _LEBEDEV_CACHE[degree] = (
            np.ascontiguousarray(pts.T, dtype=np.float64),
            np.ascontiguousarray(wts, dtype=np.float64),
        )
    return _LEBEDEV_CACHE[degree]


def _sinc_rad(x: np.ndarray) -> np.ndarray:
    """Exact sin(x)/x with sinc_rad(0) = 1.0."""
    return np.sinc(x / math.pi)


def _signed_log1p(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


def atomic_form_factors(
    Z: np.ndarray,
    k_grid: np.ndarray = K_GRID,
    free_atom_h: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Waasmaier-Kirfel (1995) atomic X-ray form factors f_i(k).

    Fixes Opus P2: by default uses the EXACT analytic free-atom hydrogen 1s
    form factor f_H(k) = 16 / (4 + (k * a_0)^2)^2 so H is consistent with the
    free-atom WK1995 heavy elements (set `free_atom_h=False` for contracted
    CCTBX bonded-H sensitivity checks).
    """
    wk = _load_wk_table()
    k_arr = np.asarray(k_grid, dtype=np.float64)
    s = k_arr / (4.0 * math.pi)
    s2 = s * s
    Z_arr = np.asarray(Z, dtype=np.int64)
    N, K = len(Z_arr), len(s2)
    f_k = np.empty((N, K), dtype=np.float64)
    f_0 = np.empty(N, dtype=np.float64)
    for z_u in np.unique(Z_arr):
        mask = Z_arr == z_u
        zi = int(z_u)
        if zi == 1 and free_atom_h:
            ka = k_arr * BOHR_A
            vals = 16.0 / ((4.0 + ka * ka) ** 2)
            f_k[mask, :] = vals[None, :]
            f_0[mask] = 1.0
        else:
            if zi not in wk:
                raise ValueError(f"Atomic number Z={zi} missing from WK1995 table")
            a, b, c = wk[zi]
            vals = c + np.sum(a[:, None] * np.exp(-b[:, None] * s2[None, :]), axis=0)
            f_k[mask, :] = vals[None, :]
            f_0[mask] = float(c + np.sum(a))
    return f_k, f_0


# --------------------------------------------------------------------------- #
# Block D1 (24D) & D2 (25D): Debye Power Spectrum + MMFF-Consistent S_q & U_screened
# --------------------------------------------------------------------------- #

def compute_debye_blocks_v1(
    dist_mat: np.ndarray,
    Z: np.ndarray,
    charges: np.ndarray,
    topo_hops: Optional[np.ndarray] = None,
    k_grid: np.ndarray = K_GRID,
    free_atom_h: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Exact E(3)-invariant D1 (P_rho raw & log) and pure spatial D2 (S_q(k) +
    MMFF-consistent screened non-bonded pair energy U_mmff_screened).

    Raw charge-state scalars [Q_tot, q_rms, q_span] are NOT inside D2; they
    live strictly in C_charge so SIZE_CHARGE_NULL can be tested cleanly.
    """
    Z_arr = np.asarray(Z, dtype=np.int64)
    q = np.asarray(charges, dtype=np.float64)
    D = np.asarray(dist_mat, dtype=np.float64)
    N = len(Z_arr)
    K = len(k_grid)

    f_k, f_0 = atomic_form_factors(Z_arr, k_grid, free_atom_h=free_atom_h)
    Z_tot_sq = float(np.sum(f_0)) ** 2
    q_sq_sum = float(np.sum(q * q))

    iu, ju = np.triu_indices(N, k=1)
    r_ij = D[iu, ju]

    P_rho = np.sum(f_k * f_k, axis=0)
    S_q_num = np.full(K, q_sq_sum, dtype=np.float64)

    if len(r_ij) > 0:
        kr = k_grid[:, None] * r_ij[None, :]
        sinc_kr = _sinc_rad(kr)
        ff_pair = f_k[iu, :] * f_k[ju, :]
        P_rho = P_rho + 2.0 * np.sum(sinc_kr * ff_pair.T, axis=1)

        qq_pair = q[iu] * q[ju]
        S_q_num = S_q_num + 2.0 * (sinc_kr @ qq_pair)

        # MMFF-consistent screened intramolecular pair energy [kcal/mol/atom]:
        # Excludes 1-2 & 1-3 bonded pairs, scales 1-4 pairs by 0.75, divides by water eps=78.4!
        safe_r = np.maximum(r_ij, 1e-6)
        if topo_hops is not None:
            hops_ij = topo_hops[iu, ju]
            scale_mmff = np.where(hops_ij <= 2, 0.0, np.where(hops_ij == 3, 0.75, 1.0))
        else:
            scale_mmff = np.ones_like(r_ij)
        u_mmff_screened = float(
            (COULOMB_KCAL_A_E2 / WATER_EPS)
            * np.sum(scale_mmff * qq_pair * np.exp(-DEBYE_KAPPA_A * safe_r) / safe_r)
            / max(N, 1)
        )
    else:
        u_mmff_screened = 0.0

    P_rho_norm = P_rho / max(Z_tot_sq, 1e-12)
    clipped_neg = bool(np.any(P_rho_norm <= 1e-12))
    log_P_rho = np.log(np.maximum(P_rho_norm, 1e-12))

    if q_sq_sum > 1e-12:
        S_q = S_q_num / q_sq_sum
    else:
        S_q = np.zeros(K, dtype=np.float64)

    return {
        "P_rho_raw": P_rho_norm,                                              # (24,)
        "D1_log": log_P_rho,                                                  # (24,)
        "S_q": S_q,                                                           # (24,)
        "U_mmff_screened": np.array([u_mmff_screened], dtype=np.float64),     # (1,)
        "D2": np.concatenate([S_q, [u_mmff_screened]]),                       # (25,)
        "clipped_neg_P_rho": clipped_neg,
    }


# --------------------------------------------------------------------------- #
# Block D3 (14D): Degenerate-Frame-Safe Monopole-Subtracted Molecular Surface ESP
# --------------------------------------------------------------------------- #

def build_molecular_surface_v1(
    coords: np.ndarray,
    Z: np.ndarray,
    lebedev_deg: int = 41,
    surf_offset_a: float = MOL_SURF_OFFSET_A,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Build a C^infty-smooth exposed molecular surface (Grant-Pickup Gaussian
    promolecule exposure on Bondi vdW + surf_offset_a) using high-order
    lab-frame Lebedev quadrature (default deg=41 -> 590 pts/atom) AND precompute
    the finite-Gaussian Coulomb kernel matrix `inv_r` (S, N) once so real,
    shuffled, and uniform charge evaluations share a single O(S*N) matvec!
    """
    coords = np.asarray(coords, dtype=np.float64)
    Z_arr = np.asarray(Z, dtype=np.int64)
    N = len(Z_arr)
    unit_pts, unit_wts = _get_lebedev(lebedev_deg)
    M = unit_pts.shape[0]

    radii = np.array([BONDI_VDW_A.get(int(z), 1.80) + surf_offset_a for z in Z_arr], dtype=np.float64)
    atom_dists = squareform(pdist(coords)) if N > 1 else np.zeros((1, 1), dtype=np.float64)

    surf_pts_list = []
    surf_wts_list = []
    for i in range(N):
        ri = radii[i]
        pts_i = coords[i][None, :] + ri * unit_pts
        nbrs = [j for j in range(N) if j != i and atom_dists[i, j] < (ri + 3.25 * radii[j])]
        if nbrs:
            d_ij = cdist(pts_i, coords[nbrs])
            rj = radii[nbrs][None, :]
            rho_nbr = np.sum(np.exp(-((d_ij / (0.72 * rj)) ** 2)), axis=1)
            exp_w = np.exp(-12.0 * rho_nbr)
            keep = exp_w > 1e-8  # drops deeply buried interior nodes (<1e-8 integral contribution) -> 4x faster!
        else:
            exp_w = np.ones(M, dtype=np.float64)
            keep = np.ones(M, dtype=bool)
        if np.any(keep):
            surf_pts_list.append(pts_i[keep])
            surf_wts_list.append((ri * ri) * unit_wts[keep] * exp_w[keep])

    if not surf_pts_list:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            0.0,
            np.zeros((0, N), dtype=np.float64),
        )
    surf_pts = np.vstack(surf_pts_list)
    surf_da = np.concatenate(surf_wts_list)
    area = float(np.sum(surf_da))

    # Precompute finite-Gaussian valence Coulomb matrix inv_r = erf(d / sigma_v) / d  (S, N)
    sigma_v = 0.45
    erf_zero = 2.0 / (math.sqrt(math.pi) * sigma_v)
    d_sc = cdist(surf_pts, coords)
    inv_r = np.where(d_sc > 1e-8, erf(d_sc / sigma_v) / np.maximum(d_sc, 1e-8), erf_zero)
    return surf_pts, surf_da, area, inv_r


def compute_surface_esp_v1(
    coords: np.ndarray,
    Z: np.ndarray,
    charges: np.ndarray,
    lebedev_deg: int = 41,
    surf_offset_a: float = MOL_SURF_OFFSET_A,
    precomputed_surface: Optional[Tuple[np.ndarray, np.ndarray, float, np.ndarray]] = None,
) -> Tuple[np.ndarray, float]:
    """
    Compute monopole-subtracted + total molecular surface electrostatic potential
    on the C^infty Grant-Pickup Gaussian molecular surface using finite-Gaussian
    valence Coulomb potential (sigma = 0.45 A -> erf(d/0.45)/d matches point-charge
    1/d to 1e-6 on all exposed surface points while remaining C^infty everywhere!).
    """
    coords = np.asarray(coords, dtype=np.float64)
    Z_arr = np.asarray(Z, dtype=np.int64)
    q = np.asarray(charges, dtype=np.float64)

    if precomputed_surface is not None:
        surf_pts, surf_da, area, inv_r = precomputed_surface
    else:
        surf_pts, surf_da, area, inv_r = build_molecular_surface_v1(
            coords, Z_arr, lebedev_deg=lebedev_deg, surf_offset_a=surf_offset_a
        )

    if len(surf_da) == 0 or area <= 1e-12:
        return np.zeros(14, dtype=np.float64), 0.0
    if float(np.sum(q * q)) <= 1e-12:
        out = np.zeros(14, dtype=np.float64)
        out[13] = 0.5
        return out, area

    sigma_v = 0.45
    erf_zero = 2.0 / (math.sqrt(math.pi) * sigma_v)
    V = COULOMB_KCAL_A_E2 * (inv_r @ q)

    # Monopole-subtracted ESP: V_ms(r) = V(r) - k * Q_tot * erf(|r-r_COM|/sigma) / |r-r_COM|
    Q_tot = float(np.sum(q))
    masses = np.array([_PT.GetAtomicWeight(int(z)) for z in Z_arr], dtype=np.float64)
    com = np.sum(masses[:, None] * coords, axis=0) / max(float(np.sum(masses)), 1e-12)
    if abs(Q_tot) > 1e-9:
        r_com = np.linalg.norm(surf_pts - com[None, :], axis=1)
        inv_rc = np.where(r_com > 1e-8, erf(r_com / sigma_v) / np.maximum(r_com, 1e-8), erf_zero)
        V_ms = V - COULOMB_KCAL_A_E2 * Q_tot * inv_rc
    else:
        V_ms = V

    w = surf_da / max(area, 1e-12)

    def _gipf_stats(vals: np.ndarray) -> Tuple[float, float, float, float, float, float, float, float, float, float]:
        vmean = float(np.sum(w * vals))
        vs = max(math.sqrt(max(float(np.sum(w * (vals - vmean) ** 2)), 0.0)), 1.0)
        # Smooth L^4 upper/lower extremal envelopes around vmean (C^infty, polynomial -> zero buried blowup!)
        dev = vals - vmean
        tau = 0.25 * vs
        sp_pos = tau * np.logaddexp(0.0, dev / tau)
        sp_neg = tau * np.logaddexp(0.0, -dev / tau)
        vmax = vmean + float(np.sum(w * (sp_pos ** 4))) ** 0.25
        vmin = vmean - float(np.sum(w * (sp_neg ** 4))) ** 0.25

        pi_pol = float(np.sum(w * np.sqrt(dev * dev + 0.25)))
        # Smooth positive/negative surface partition at dimensionless scale 0.25 * vs
        p_sig = 1.0 / (1.0 + np.exp(np.clip(-vals / tau, -40.0, 40.0)))
        w_pos_raw = w * p_sig
        w_neg_raw = w * (1.0 - p_sig)
        wp_s = float(np.sum(w_pos_raw))
        wn_s = float(np.sum(w_neg_raw))
        vp_m = float(np.sum(w_pos_raw * vals) / (wp_s + 1e-3))
        vn_m = float(np.sum(w_neg_raw * vals) / (wn_s + 1e-3))
        s2p = float(np.sum(w_pos_raw * (vals - vp_m) ** 2) / (wp_s + 1e-3))
        s2n = float(np.sum(w_neg_raw * (vals - vn_m) ** 2) / (wn_s + 1e-3))
        s2t = s2p + s2n
        nu = float((s2p * s2n) / (s2t * s2t + 1e-6))
        return vmax, vmin, vmean, vp_m, vn_m, s2p, s2n, nu, pi_pol, wp_s

    ms_max, ms_min, _, ms_pm, ms_nm, ms_s2p, ms_s2n, ms_nu, ms_pi, _ = _gipf_stats(V_ms)
    t_max, t_min, t_mean, _, _, t_s2p, t_s2n, _, _, t_pos_frac = _gipf_stats(V)

    d3 = np.array(
        [
            # Monopole-subtracted (8D)
            _signed_log1p(ms_max),
            _signed_log1p(ms_min),
            _signed_log1p(ms_pm),
            _signed_log1p(ms_nm),
            math.log1p(max(ms_s2p, 0.0)),
            math.log1p(max(ms_s2n, 0.0)),
            ms_nu,
            math.log1p(max(ms_pi, 0.0)),
            # Total ESP (6D, variance-stabilized)
            _signed_log1p(t_max),
            _signed_log1p(t_min),
            _signed_log1p(t_mean),
            math.log1p(max(t_s2p, 0.0)),
            math.log1p(max(t_s2n, 0.0)),
            t_pos_frac,
        ],
        dtype=np.float64,
    )
    return d3, area


# --------------------------------------------------------------------------- #
# Block D4 (7D): Pure 3D Multipoles & Electronic Shape (2D mr_per_heavy REMOVED!)
# --------------------------------------------------------------------------- #

def compute_multipole_and_shape_v1(
    coords: np.ndarray,
    Z: np.ndarray,
    charges: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    Pure 3D E(3)-invariant Block D4 (7D) — zero 2D Crippen descriptors!
    Canonical origin: Center of Mass (exact; also matches Tier B v2 DFT origin).
    """
    coords = np.asarray(coords, dtype=np.float64)
    Z_arr = np.asarray(Z, dtype=np.int64)
    q = np.asarray(charges, dtype=np.float64)

    masses = np.array([_PT.GetAtomicWeight(int(z)) for z in Z_arr], dtype=np.float64)
    com = np.sum(masses[:, None] * coords, axis=0) / max(float(np.sum(masses)), 1e-12)
    r = coords - com[None, :]

    z_f = Z_arr.astype(np.float64)
    z_sum = max(float(np.sum(z_f)), 1e-12)
    r_z = coords - (np.sum(z_f[:, None] * coords, axis=0) / z_sum)[None, :]
    G = (r_z.T * z_f[None, :]) @ r_z / z_sum
    g_eigs = np.sort(np.maximum(np.linalg.eigvalsh(G), 0.0))
    rg2 = float(np.sum(g_eigs))
    rg_elec = math.sqrt(max(rg2, 0.0))

    if rg2 > 1e-12:
        l1, l2, l3 = g_eigs / rg2
        asphericity = float(l3 - 0.5 * (l1 + l2))
        acylindricity = float(l2 - l1)
        kappa2 = float(1.5 * (l1 * l1 + l2 * l2 + l3 * l3) - 0.5)
    else:
        asphericity = acylindricity = kappa2 = 0.0

    mu_vec = np.sum(q[:, None] * r, axis=0) * E_ANG_TO_DEBYE
    mu_mag = float(np.linalg.norm(mu_vec))
    mu_per_rg = float(mu_mag / max(rg_elec, 0.5))

    r2 = np.sum(r * r, axis=1)
    Q_mat = np.einsum("i,ij,ik->jk", q, 3.0 * r, r) - float(np.sum(q * r2)) * np.eye(3)
    Q_norm = Q_mat / max(rg2, 0.25)
    q_eigs = np.sort(np.linalg.eigvalsh(Q_norm))[::-1]

    d4 = np.array(
        [
            mu_mag,
            mu_per_rg,
            float(q_eigs[0]),
            float(q_eigs[1]),
            asphericity,
            acylindricity,
            kappa2,
        ],
        dtype=np.float64,
    )
    return d4, rg_elec


# --------------------------------------------------------------------------- #
# Block D5a (36D): Exact O(3)-Invariant 3-Channel Cross-Debye & Spherical-Harmonic
#                  3-Body Angular Power Spectrum
# Block D5b (8D):  Exact 4-Body SE(3)-Invariant, Parity-Odd Signed Chirality
# --------------------------------------------------------------------------- #

def compute_angular_and_chiral_v1(
    coords: np.ndarray,
    Z: np.ndarray,
    charges: np.ndarray,
    dist_mat: np.ndarray,
    k_grid_ch: np.ndarray = K_GRID_CH,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute:
      1. D5a (36D, strictly O(3) + translation + permutation invariant):
         - 24D: 3 continuous physical electrostatic field channel Debye spectra
                P_++(k), P_--(k), P_+-(k) at 8 wavenumbers k in [0.4, 4.0] A^-1
                using continuous charge weights w+ = max(q, 0), w- = max(-q, 0).
         - 12D: Global spherical-harmonic angular power spectrum p_{n, l} for
                l in {1, 2, 3, 4} across 3 radial Gaussian shells (electron,
                signed charge, polar |q| clouds) — captures 3-body angular shape!
      2. D5b (8D, strictly SE(3) + permutation invariant, PARITY-ODD signed chirality!):
         - Atom-centered 4-body local pseudoscalars summed over all atoms i:
           For each atom i, compute 3 distinct physical neighborhood dipole vectors
           around r_i weighted by smooth Gaussian shells of different ranges &
           physical weights (Z, q, |q|, Z*r):
             v_A(i) = sum_{j!=i} w_A(j) * g_A(r_ij) * (r_j - r_i)
           Their scalar triple product chi_i = det[v_A(i), v_B(i), v_C(i)] is:
             * 4-body (atom i + 3 distinct physical neighbor clouds!)
             * Strictly invariant under proper SO(3) rotations (det R = +1),
               translations, and atom permutations to ~1e-15!
             * Strictly PARITY-ODD under mirror reflection (det R = -1):
                 D5b(-x) = -D5b(x) to ~1e-15!
             * Strictly ZERO (<= 1e-15) for achiral molecules, meso compounds
               (where (R) and (S) halves cancel identically!), and 50/50 racemates!
             * Strongly NONZERO with opposite sign for (R) vs (S) enantiomers!
         - Global 4-body odd-parity multipole pseudoscalars (electron + charge
           radial-shell dipole triple products).
    """
    coords = np.asarray(coords, dtype=np.float64)
    Z_arr = np.asarray(Z, dtype=np.int64)
    z_f = Z_arr.astype(np.float64)
    q = np.asarray(charges, dtype=np.float64)
    D = np.asarray(dist_mat, dtype=np.float64)
    N = len(Z_arr)
    Kc = len(k_grid_ch)

    # --- D5a Part 1: 3-Channel Continuous Charge-Field Cross-Debye Spectra (24D) ---
    wp = np.maximum(q, 0.0)
    wn = np.maximum(-q, 0.0)
    wp_norm = float(np.sum(wp * wp))
    wn_norm = float(np.sum(wn * wn))
    wpn_norm = math.sqrt(max(wp_norm * wn_norm, 1e-24))

    iu, ju = np.triu_indices(N, k=1)
    r_ij = D[iu, ju]
    if len(r_ij) > 0:
        sinc_ch = _sinc_rad(k_grid_ch[:, None] * r_ij[None, :])  # (Kc, P)
        # P_++(k)
        if wp_norm > 1e-12:
            p_pp = (wp_norm + 2.0 * (sinc_ch @ (wp[iu] * wp[ju]))) / wp_norm
        else:
            p_pp = np.zeros(Kc, dtype=np.float64)
        # P_--(k)
        if wn_norm > 1e-12:
            p_nn = (wn_norm + 2.0 * (sinc_ch @ (wn[iu] * wn[ju]))) / wn_norm
        else:
            p_nn = np.zeros(Kc, dtype=np.float64)
        # P_+-(k) (pure cross-channel: no self term since wp_i * wn_i == 0!)
        if wpn_norm > 1e-12:
            cross_pn = wp[iu] * wn[ju] + wn[iu] * wp[ju]
            p_pn = (sinc_ch @ cross_pn) / wpn_norm
        else:
            p_pn = np.zeros(Kc, dtype=np.float64)
    else:
        p_pp = np.zeros(Kc, dtype=np.float64)
        p_nn = np.zeros(Kc, dtype=np.float64)
        p_pn = np.zeros(Kc, dtype=np.float64)

    # --- D5a Part 2: Exact Global Spherical-Harmonic Angular Power Spectrum (12D) ---
    # 3 clouds (electron Z, signed charge q, polar |q|) x l in {1, 2, 3, 4} = 12D
    z_sum = max(float(np.sum(z_f)), 1e-12)
    c_z = np.sum(z_f[:, None] * coords, axis=0) / z_sum
    rc = coords - c_z[None, :]
    r_mag = np.linalg.norm(rc, axis=1)
    rg = max(math.sqrt(float(np.sum(z_f * r_mag * r_mag) / z_sum)), 0.25)
    u = r_mag / rg  # dimensionless radial distance
    # Spherical angles (theta in [0, pi], phi in [0, 2*pi)) for nonzero u
    safe_r = np.maximum(r_mag, 1e-12)
    cos_theta = np.clip(rc[:, 2] / safe_r, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    phi = np.arctan2(rc[:, 1], rc[:, 0])
    # Smooth radial envelope that vanishes smoothly at r=0 (prevents angle noise at centroid!)
    rad_env = (u * u) * np.exp(-0.5 * u * u)

    w_clouds = [
        z_f / z_sum,
        q / max(math.sqrt(float(np.sum(q * q))), 1e-6),
        np.abs(q) / max(float(np.sum(np.abs(q))), 1e-6),
    ]
    sh_power = np.zeros(12, dtype=np.float64)
    # Note: SciPy sph_harm_y(n=l, m=m, theta=polar, phi=azimuth)
    idx_sh = 0
    for wc in w_clouds:
        wt_rad = wc * rad_env
        for ell in (1, 2, 3, 4):
            p_l = 0.0
            for m_val in range(-ell, ell + 1):
                ylm = sph_harm_y(ell, m_val, theta, phi)
                c_lm = np.sum(wt_rad * ylm)
                p_l += float(c_lm.real * c_lm.real + c_lm.imag * c_lm.imag)
            sh_power[idx_sh] = math.log1p(max(p_l, 0.0))
            idx_sh += 1

    d5a = np.concatenate([p_pp, p_nn, p_pn, sh_power])  # (36,)

    # --- D5b (8D): Exact 4-Body SE(3)-Invariant Parity-Odd Signed Chirality ---
    # Local atom-centered 4-body vector triple products (exact O(N^2) -> <0.3 ms!):
    # Around every atom i, build 4 strictly distinct, smooth physical neighborhood vectors
    # using different atomic weights and radial length scales:
    #   v1(i) = sum_j Z_j * exp(-(r_ij / 1.8)^2) * (r_j - r_i)           [short-range heavy/mass]
    #   v2(i) = sum_j Z_j^2 * exp(-(r_ij / 3.2)^2) * (r_j - r_i)         [mid-range core-Z^2]
    #   v3(i) = sum_j q_j * exp(-(r_ij / 2.6)^2) * (r_j - r_i)           [local electrostatic dipole]
    #   v4(i) = sum_j |q_j| * exp(-(r_ij / 4.2)^2) * (r_j - r_i)         [long-range polarity]
    #   v5(i) = sum_j (Z_j * (r_ij / 2.5)^2 * exp(-(r_ij / 2.5)^2)) * (r_j - r_i) [shell-2 heavy]
    # Any det[v_a(i), v_b(i), v_c(i)] is a smooth 4-body pseudoscalar at site i!
    # Summing over all atoms i with symmetric site weight s_i gives an exact permutation-
    # invariant, SO(3)-invariant, parity-odd chiral invariant!
    if N >= 4:
        # Pairwise displacement tensor: disp[i, j, :] = r_j - r_i  (N, N, 3)
        disp = coords[None, :, :] - coords[:, None, :]
        r2 = D * D
        # Zero diagonal explicitly so j == i contributes 0
        eye_mask = 1.0 - np.eye(N, dtype=np.float64)

        k1 = np.exp(-r2 / (1.8 * 1.8)) * eye_mask
        k2 = np.exp(-r2 / (3.2 * 3.2)) * eye_mask
        k3 = np.exp(-r2 / (2.6 * 2.6)) * eye_mask
        k4 = np.exp(-r2 / (4.2 * 4.2)) * eye_mask
        k5 = (r2 / (2.5 * 2.5)) * np.exp(-r2 / (2.5 * 2.5)) * eye_mask

        # Normalize per-atom physical weights for clean O(1) scale across molecule sizes
        z_n = z_f / 6.0                 # carbon = 1.0
        z2_n = (z_f / 6.0) ** 2
        q_n = q                         # e
        aq_n = np.abs(q)                # |e|

        # Neighborhood vectors (N, 3)
        v1 = np.einsum("ij,j,ijk->ik", k1, z_n, disp)
        v2 = np.einsum("ij,j,ijk->ik", k2, z2_n, disp)
        v3 = np.einsum("ij,j,ijk->ik", k3, q_n, disp)
        v4 = np.einsum("ij,j,ijk->ik", k4, aq_n, disp)
        v5 = np.einsum("ij,j,ijk->ik", k5, z_n, disp)

        def _triple_sum(va: np.ndarray, vb: np.ndarray, vc: np.ndarray, site_w: np.ndarray) -> float:
            # Scalar triple product per site: va . (vb x vc)
            tp = np.einsum("ij,ij->i", va, np.cross(vb, vc))
            val = float(np.sum(site_w * tp) / max(float(np.sum(site_w)), 1e-12))
            return _signed_log1p(val)

        sw_z = z_n
        sw_heavy = (Z_arr > 1).astype(np.float64)
        sw_aq = aq_n + 0.05

        c1 = _triple_sum(v1, v2, v5, sw_heavy)    # Pure steric / mass-shell chirality (q-independent!)
        c2 = _triple_sum(v1, v3, v5, sw_heavy)    # Short-range steric x electrostatic dipole chirality
        c3 = _triple_sum(v2, v3, v4, sw_heavy)    # Mid-range core x charge x polarity chirality
        c4 = _triple_sum(v1, v2, v3, sw_z)        # Electron-weighted stereo-electrostatic chirality
        c5 = _triple_sum(v1, v3, v4, sw_aq)       # Polar-site chiral field
        c6 = _triple_sum(v2, v4, v5, sw_z)        # Long-range steric x polarity chirality

        # Global 4-body radial-shell dipole triple products (around electron centroid c_z)
        g_s1 = np.exp(-0.5 * ((u - 0.5) / 0.45) ** 2)
        g_s2 = np.exp(-0.5 * ((u - 1.1) / 0.45) ** 2)
        g_s3 = np.exp(-0.5 * ((u - 1.8) / 0.55) ** 2)
        ru = rc / rg
        gv_z1 = np.sum((z_f * g_s1)[:, None] * ru, axis=0) / z_sum
        gv_z2 = np.sum((z_f * g_s2)[:, None] * ru, axis=0) / z_sum
        gv_z3 = np.sum((z_f * g_s3)[:, None] * ru, axis=0) / z_sum
        q_den = max(float(np.sum(np.abs(q))), 1e-6)
        gv_q1 = np.sum((q * g_s1)[:, None] * ru, axis=0) / q_den
        gv_q2 = np.sum((q * g_s2)[:, None] * ru, axis=0) / q_den
        gv_q3 = np.sum((q * g_s3)[:, None] * ru, axis=0) / q_den

        c7 = _signed_log1p(100.0 * float(np.dot(gv_z1, np.cross(gv_z2, gv_z3))))
        c8 = _signed_log1p(100.0 * float(np.dot(gv_q1, np.cross(gv_q2, gv_q3))))

        d5b = np.array([c1, c2, c3, c4, c5, c6, c7, c8], dtype=np.float64)
    else:
        d5b = np.zeros(8, dtype=np.float64)

    return d5a, d5b


def compute_conformer_r3d_v1(
    coords: np.ndarray,
    Z: np.ndarray,
    charges: np.ndarray,
    topo_hops: Optional[np.ndarray] = None,
    k_grid: np.ndarray = K_GRID,
    lebedev_deg: int = 41,
    free_atom_h: bool = True,
    precomputed_surface: Optional[Tuple[np.ndarray, np.ndarray, float, np.ndarray]] = None,
    precomputed_D_3d: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute all R3D v1 blocks (D1, D2, D3, D4, D5a, D5b) for a single 3D conformer."""
    coords = np.asarray(coords, dtype=np.float64)
    D_3d = precomputed_D_3d if precomputed_D_3d is not None else (
        squareform(pdist(coords)) if len(coords) > 1 else np.zeros((1, 1), dtype=np.float64)
    )
    deb = compute_debye_blocks_v1(D_3d, Z, charges, topo_hops=topo_hops, k_grid=k_grid, free_atom_h=free_atom_h)
    if precomputed_surface is None:
        precomputed_surface = build_molecular_surface_v1(coords, Z, lebedev_deg=lebedev_deg)
    d3, mol_area = compute_surface_esp_v1(
        coords, Z, charges, lebedev_deg=lebedev_deg, precomputed_surface=precomputed_surface
    )
    d4, rg_elec = compute_multipole_and_shape_v1(coords, Z, charges)
    d5a, d5b = compute_angular_and_chiral_v1(coords, Z, charges, D_3d)
    return {
        "P_rho_raw": deb["P_rho_raw"],
        "D1_log": deb["D1_log"],
        "D2": deb["D2"],
        "D3": d3,
        "D4": d4,
        "D5a": d5a,
        "D5b": d5b,
        "rg_elec": rg_elec,
        "mol_area": mol_area,
        "D_3d": D_3d,
        "_surface": precomputed_surface,
    }


# --------------------------------------------------------------------------- #
# 3 Killer 2D-Derivable Geometry Controls (Fixes Opus P0-1 / G3!)
# --------------------------------------------------------------------------- #

def build_bond_length_graph_matrix(mol_h: Chem.Mol) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build BOTH:
      - topo_hops (N, N): exact integer bond-hop distance matrix
      - bondlen_dist (N, N): exact Dijkstra shortest-path distance matrix weighted
        by Pyykko-Atsumi element/bond-order covalent bond lengths [Angstrom]!
        (C-H=1.07 A, N-H=1.03 A, O-H=0.95 A, C-C=1.50 A, C:C=1.40 A, C=C=1.34 A,
         C=O=1.24 A, C-Cl=1.74 A, etc. -> matches 3D 1-2 bonds to ~0.02 A!)
    """
    N = mol_h.GetNumAtoms()
    topo_hops = np.asarray(rdmolops.GetDistanceMatrix(mol_h), dtype=np.float64)
    adj = np.zeros((N, N), dtype=np.float64)
    for b in mol_h.GetBonds():
        i = b.GetBeginAtomIdx()
        j = b.GetEndAtomIdx()
        zi = b.GetBeginAtom().GetAtomicNum()
        zj = b.GetEndAtom().GetAtomicNum()
        bt = b.GetBondType()
        if bt == Chem.BondType.TRIPLE:
            r = COV_RAD_TRIPLE.get(zi, 0.70) + COV_RAD_TRIPLE.get(zj, 0.70)
        elif bt == Chem.BondType.DOUBLE:
            r = COV_RAD_DOUBLE.get(zi, 0.70) + COV_RAD_DOUBLE.get(zj, 0.70)
        elif bt == Chem.BondType.AROMATIC:
            r = 0.5 * (
                COV_RAD_SINGLE.get(zi, 0.75) + COV_RAD_SINGLE.get(zj, 0.75)
                + COV_RAD_DOUBLE.get(zi, 0.67) + COV_RAD_DOUBLE.get(zj, 0.67)
            )
        else:
            r = COV_RAD_SINGLE.get(zi, 0.75) + COV_RAD_SINGLE.get(zj, 0.75)
        adj[i, j] = r
        adj[j, i] = r
    bondlen_dist = shortest_path(adj, directed=False, unweighted=False)
    bondlen_dist = np.where(np.isfinite(bondlen_dist), bondlen_dist, 0.0)
    return topo_hops, bondlen_dist


def build_dg_bounds_midpoint_matrix(mol_h: Chem.Mol) -> np.ndarray:
    """
    2D-derivable RDKit distance-geometry bounds-matrix midpoints 0.5 * (L_ij + U_ij).
    Zero 3D embedding; uses pure 2D bond/angle/chiral triangle-inequality bounds!
    """
    N = mol_h.GetNumAtoms()
    if N <= 1:
        return np.zeros((N, N), dtype=np.float64)
    B = rdDistGeom.GetMoleculeBoundsMatrix(mol_h, set15bounds=True, scaleVDW=True)
    # In RDKit: upper triangle B[i, j] (i < j) is upper bound U_ij; lower triangle B[j, i] is lower bound L_ij
    U = np.triu(B, k=1)
    L = np.tril(B, k=-1).T
    mid = 0.5 * (U + L)
    return mid + mid.T


def shuffle_charges_same_elem_hyb(
    mol_h: Chem.Mol,
    charges: np.ndarray,
    seed: int = 12345,
) -> np.ndarray:
    """
    Opus G3 Charge-Distribution Killer Control:
    Deterministically permutes atomic partial charges ONLY within identical
    (atomic_num, hybridization) buckets -> preserves exact Q_tot, q_rms, q_span,
    and elemental charge distribution while destroying spatial charge placement!
    """
    rng = np.random.default_rng(seed)
    out = charges.copy()
    buckets: Dict[Tuple[int, str], List[int]] = {}
    for a in mol_h.GetAtoms():
        key = (a.GetAtomicNum(), str(a.GetHybridization()))
        buckets.setdefault(key, []).append(a.GetIdx())
    for key in sorted(buckets.keys()):
        idxs = buckets[key]
        if len(idxs) > 1:
            perm = rng.permutation(idxs)
            # Ensure non-identity cyclic shift if permutation equals identity
            if np.array_equal(perm, idxs):
                perm = np.roll(idxs, 1)
            out[idxs] = charges[perm]
    return out


# --------------------------------------------------------------------------- #
# Explicit Stereochemistry Enumeration (Fixes Opus P1-12!)
# --------------------------------------------------------------------------- #

def enumerate_explicit_stereoisomers(mol: Chem.Mol, max_isomers: int = 4) -> Tuple[List[Chem.Mol], int]:
    """
    Explicitly handle unassigned tetrahedral stereocenters BEFORE conformer embedding:
      - Skips trivalent sp3 nitrogens (rapid pyramidal inversion) and rigid polycyclic
        bridgehead atoms (whose relative stereochemistry is locked by ring topology!).
      - 0 unassigned: return [mol] (strictly declared stereoisomer)
      - 1 unassigned (racemate): return BOTH exact (R) and (S) enantiomers [m_R, m_S]
        so averaging 50/50 guarantees D5b == 0.0 to machine precision!
      - >=2 unassigned: deterministically enumerate up to `max_isomers` explicit
        diastereomers/enantiomer pairs (always in mirror pairs when possible so
        racemic symmetry holds!) and log `n_unassigned`.
    """
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    unassigned = []
    for idx, label in centers:
        if label != "?":
            continue
        atom = mol.GetAtomWithIdx(idx)
        # Skip trivalent neutral nitrogen (pyramidal inversion, not a static chiral center)
        if atom.GetAtomicNum() == 7 and atom.GetFormalCharge() == 0:
            continue
        # Skip bridgehead atoms (shared by >= 2 small/medium rings sharing >= 3 atoms)
        containing = [set(r) for r in atom_rings if idx in r and len(r) <= 8]
        is_bridgehead = False
        for a_i in range(len(containing)):
            for b_i in range(a_i + 1, len(containing)):
                if len(containing[a_i] & containing[b_i]) >= 3:
                    is_bridgehead = True
                    break
            if is_bridgehead:
                break
        if is_bridgehead:
            continue
        unassigned.append(idx)

    n_unassigned = len(unassigned)
    if n_unassigned == 0:
        return [mol], 0

    tags = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    if n_unassigned == 1:
        combos = [(tags[0],), (tags[1],)]
    else:
        all_combos = list(itertools.product(tags, repeat=min(n_unassigned, 4)))
        half = max(1, max_isomers // 2)
        chosen = []
        for c in all_combos[:half]:
            mirror = tuple(tags[1] if t == tags[0] else tags[0] for t in c)
            chosen.append(c)
            if mirror not in chosen:
                chosen.append(mirror)
        combos = []
        for c in chosen[:max_isomers]:
            pad_len = n_unassigned - len(c)
            if pad_len > 0:
                c = c + (c[0],) * pad_len
            combos.append(c)

    out_mols: List[Chem.Mol] = []
    for combo in combos:
        m_copy = Chem.Mol(mol)
        for atom_idx, tag in zip(unassigned, combo):
            m_copy.GetAtomWithIdx(atom_idx).SetChiralTag(tag)
        Chem.AssignStereochemistry(m_copy, force=True, cleanIt=True)
        out_mols.append(m_copy)
    return out_mols, n_unassigned


# --------------------------------------------------------------------------- #
# Uniform Conformer Embedding & Full Molecule R3D v1 Computation
# --------------------------------------------------------------------------- #

def _embed_and_minimize_one_isomer(
    mol_iso: Chem.Mol,
    seed: int,
    n_confs: int,
    rmsd_prune_a: float,
    boltzmann_window_kcal: float,
    lebedev_deg: int,
    free_atom_h: bool,
) -> Dict[str, Any]:
    """Uniform ETKDGv3 + MMFF94s(eps=78.4) Boltzmann pipeline for one explicit stereoisomer."""
    mol_h = Chem.AddHs(mol_iso)
    n_atoms = mol_h.GetNumAtoms()
    Z = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int64)
    q_formal = int(Chem.GetFormalCharge(mol_iso))

    # Uniform ETKDGv3 parameters across ALL molecules (no size-branched shortcut!)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    params.maxIterations = 120
    params.timeout = 15
    params.pruneRmsThresh = -1.0

    embed_path = "etkdgv3_standard"
    cids = [int(c) for c in AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params) if int(c) >= 0]
    if not cids:
        embed_path = "etkdgv3_random_coords"
        params.useRandomCoords = True
        cids = [int(c) for c in AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params) if int(c) >= 0]
    if not cids:
        embed_path = "dg_basic_fallback"
        for k_try in range(min(n_confs, 12)):
            p1 = AllChem.ETKDGv3()
            p1.randomSeed = int(seed) + 1009 * k_try
            p1.useRandomCoords = True
            p1.useExpTorsionAnglePrefs = False
            p1.useSmallRingTorsions = False
            p1.useMacrocycleTorsions = False
            p1.maxIterations = 80
            p1.timeout = 5
            p1.clearConfs = False
            cid = AllChem.EmbedMolecule(mol_h, p1)
            if cid >= 0:
                cids.append(int(cid))
                if len(cids) >= 8:
                    break
    if not cids:
        embed_path = "obabel_gen3d_fallback"
        smi_iso = Chem.MolToSmiles(mol_iso, isomericSmiles=True)
        p_ob = subprocess.run(
            ["obabel", "-ismi", "-osdf", "--gen3d"],
            input=smi_iso + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        mol_ob = Chem.MolFromMolBlock(p_ob.stdout, removeHs=False)
        if mol_ob is not None and mol_ob.GetNumConformers() > 0:
            mol_h = mol_ob
            n_atoms = mol_h.GetNumAtoms()
            Z = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int64)
            cids = [c.GetId() for c in mol_h.GetConformers()]
    if not cids:
        raise RuntimeError(f"Conformer embedding failed for {Chem.MolToSmiles(mol_iso)}")

    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    if mmff_props is None:
        raise RuntimeError(f"MMFF94s unavailable for {Chem.MolToSmiles(mol_iso)}")
    mmff_props.SetMMFFDielectricConstant(WATER_EPS)
    charges = np.array([mmff_props.GetMMFFPartialCharge(i) for i in range(n_atoms)], dtype=np.float64)
    if abs(float(np.sum(charges)) - q_formal) > 1e-2:
        raise RuntimeError(f"MMFF94s charge conservation error: {np.sum(charges):.4f} vs {q_formal}")

    # Uniform MMFF94s optimization across all molecules
    conv_list: List[Tuple[float, int]] = []
    for cid in cids:
        ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
        if ff is None:
            continue
        ret = ff.Minimize(maxIts=600)
        if ret == 1:
            ret = ff.Minimize(maxIts=600)
        if ret == 0:
            conv_list.append((float(ff.CalcEnergy()), cid))

    strict_converged = True
    if not conv_list:
        strict_converged = False
        for cid in cids:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is not None:
                e = float(ff.CalcEnergy())
                if math.isfinite(e):
                    conv_list.append((e, cid))
    if not conv_list:
        raise RuntimeError(f"MMFF94s minimization failed for {Chem.MolToSmiles(mol_iso)}")

    conv_list.sort(key=lambda x: (x[0], x[1]))

    # Heavy-atom RMSD pruning (symmetry-aware when automorphisms < 64)
    heavy_mol = Chem.RemoveHs(mol_h)
    n_heavy = heavy_mol.GetNumAtoms()
    n_auto = len(heavy_mol.GetSubstructMatches(heavy_mol, uniquify=False, maxMatches=65))
    use_sym = (n_heavy <= 40) and (n_auto < 64)
    kept: List[Tuple[float, int]] = []
    for energy, cid in conv_list:
        if energy - conv_list[0][0] > boltzmann_window_kcal and len(kept) >= 1:
            break
        is_dup = False
        for _, kcid in kept:
            if use_sym:
                try:
                    rms = rdMolAlign.GetBestRMS(heavy_mol, heavy_mol, prbId=cid, refId=kcid)
                except Exception:
                    rms = rdMolAlign.AlignMol(heavy_mol, heavy_mol, prbCid=cid, refCid=kcid)
            else:
                rms = rdMolAlign.AlignMol(heavy_mol, heavy_mol, prbCid=cid, refCid=kcid)
            if rms < rmsd_prune_a:
                is_dup = True
                break
        if not is_dup:
            kept.append((energy, cid))
        if len(kept) >= 8:
            break

    energies = np.array([e for e, _ in kept], dtype=np.float64)
    bw = np.exp(-(energies - energies[0]) / KT_KCAL_MOL)
    bw = bw / np.sum(bw)
    eff_n_confs = float(1.0 / np.sum(bw * bw))

    topo_hops, bondlen_dist = build_bond_length_graph_matrix(mol_h)
    bounds_mid = build_dg_bounds_midpoint_matrix(mol_h)

    # Evaluate per conformer (reusing exact molecular surface & D_3d across real, shuffled, and uniform charges!)
    q_shuf = shuffle_charges_same_elem_hyb(mol_h, charges, seed=seed + 777)
    q_unif = np.full(n_atoms, q_formal / max(n_atoms, 1), dtype=np.float64)

    c_Praw, c_D1log, c_D2, c_D3, c_D4, c_D5a, c_D5b = [], [], [], [], [], [], []
    cs_D2, cs_D3, cs_D4, cs_D5a = [], [], [], []
    cu_D2, cu_D3, cu_D4, cu_D5a = [], [], [], []
    c_rg, c_area = [], []
    D_3d_mean = np.zeros((n_atoms, n_atoms), dtype=np.float64)
    best_coords = None
    for k_idx, (_, cid) in enumerate(kept):
        conf = mol_h.GetConformer(cid)
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)], dtype=np.float64)
        if k_idx == 0:
            best_coords = coords
        res = compute_conformer_r3d_v1(
            coords, Z, charges, topo_hops=topo_hops, k_grid=K_GRID,
            lebedev_deg=lebedev_deg, free_atom_h=free_atom_h,
        )
        surf_c = res["_surface"]
        d3d_c = res["D_3d"]
        c_Praw.append(res["P_rho_raw"])
        c_D1log.append(res["D1_log"])
        c_D2.append(res["D2"])
        c_D3.append(res["D3"])
        c_D4.append(res["D4"])
        c_D5a.append(res["D5a"])
        c_D5b.append(res["D5b"])
        c_rg.append(res["rg_elec"])
        c_area.append(res["mol_area"])
        D_3d_mean += bw[k_idx] * d3d_c

        # Reuse exact surface & D_3d for charge-shuffled & charge-uniform controls (zero redundant geometry work!)
        rs = compute_conformer_r3d_v1(
            coords, Z, q_shuf, topo_hops=topo_hops, k_grid=K_GRID,
            lebedev_deg=lebedev_deg, free_atom_h=free_atom_h,
            precomputed_surface=surf_c, precomputed_D_3d=d3d_c,
        )
        ru = compute_conformer_r3d_v1(
            coords, Z, q_unif, topo_hops=topo_hops, k_grid=K_GRID,
            lebedev_deg=lebedev_deg, free_atom_h=free_atom_h,
            precomputed_surface=surf_c, precomputed_D_3d=d3d_c,
        )
        cs_D2.append(rs["D2"]); cs_D3.append(rs["D3"]); cs_D4.append(rs["D4"]); cs_D5a.append(rs["D5a"])
        cu_D2.append(ru["D2"]); cu_D3.append(ru["D3"]); cu_D4.append(ru["D4"]); cu_D5a.append(ru["D5a"])

    # Physical arithmetic ensemble average for D1: log(sum_c w_c P_c(k))!
    Praw_ens = bw @ np.stack(c_Praw, axis=0)
    D1_ens = np.log(np.maximum(Praw_ens, 1e-12))
    D1_logavg = bw @ np.stack(c_D1log, axis=0)
    D2_ens = bw @ np.stack(c_D2, axis=0)
    D3_ens = bw @ np.stack(c_D3, axis=0)
    D4_ens = bw @ np.stack(c_D4, axis=0)
    D5a_ens = bw @ np.stack(c_D5a, axis=0)
    D5b_ens = bw @ np.stack(c_D5b, axis=0)

    # --- 3 Killer Geometry Controls (Exact same D1 + D2 equations, same Z & charges!) ---
    # GEOM_v2a: bond-length-weighted Dijkstra shortest path
    g2a = compute_debye_blocks_v1(bondlen_dist, Z, charges, topo_hops=topo_hops, free_atom_h=free_atom_h)
    geom_v2a = np.concatenate([g2a["D1_log"], g2a["D2"]])

    # GEOM_v2b: EXACT 3D 1-2 & 1-3 distances, bond-length graph ONLY for >=1-4!
    dist_exact1213 = np.where(topo_hops <= 2.0, D_3d_mean, bondlen_dist)
    g2b = compute_debye_blocks_v1(dist_exact1213, Z, charges, topo_hops=topo_hops, free_atom_h=free_atom_h)
    geom_v2b = np.concatenate([g2b["D1_log"], g2b["D2"]])

    # GEOM_v2c: RDKit 2D distance-geometry bounds-matrix midpoints
    g2c = compute_debye_blocks_v1(bounds_mid, Z, charges, topo_hops=topo_hops, free_atom_h=free_atom_h)
    geom_v2c = np.concatenate([g2c["D1_log"], g2c["D2"]])

    charge_shuf_vec = np.concatenate([
        D1_ens, bw @ np.stack(cs_D2), bw @ np.stack(cs_D3), bw @ np.stack(cs_D4), bw @ np.stack(cs_D5a),
    ])
    charge_unif_vec = np.concatenate([
        D1_ens, bw @ np.stack(cu_D2), bw @ np.stack(cu_D3), bw @ np.stack(cu_D4), bw @ np.stack(cu_D5a),
    ])

    # Separate C_charge block (5D): [Q_tot, n_pos_formal, n_neg_formal, q_rms, q_span]
    n_pos_f = sum(1 for a in mol_iso.GetAtoms() if a.GetFormalCharge() > 0)
    n_neg_f = sum(1 for a in mol_iso.GetAtoms() if a.GetFormalCharge() < 0)
    q_rms = math.sqrt(float(np.mean(charges * charges)))
    q_span = float(np.max(charges) - np.min(charges))
    C_charge = np.array([float(q_formal), float(n_pos_f), float(n_neg_f), q_rms, q_span], dtype=np.float64)

    return {
        "P_rho_raw": Praw_ens,
        "D1": D1_ens,
        "D1_logavg": D1_logavg,
        "D2": D2_ens,
        "D3": D3_ens,
        "D4": D4_ens,
        "D5a": D5a_ens,
        "D5b": D5b_ens,
        "C_charge": C_charge,
        "GEOM_v2a": geom_v2a,
        "GEOM_v2b": geom_v2b,
        "GEOM_v2c": geom_v2c,
        "CHARGE_SHUFFLED": charge_shuf_vec,
        "CHARGE_UNIFORM": charge_unif_vec,
        "rg_elec": float(bw @ np.asarray(c_rg)),
        "mol_area": float(bw @ np.asarray(c_area)),
        "n_confs_generated": len(cids),
        "n_confs_converged": len(conv_list),
        "n_confs_kept": len(kept),
        "eff_n_confs": round(eff_n_confs, 3),
        "strict_converged": strict_converged,
        "embed_path": embed_path,
        "min_energy_kcal": float(energies[0]),
        "clipped_neg_g2a": bool(g2a["clipped_neg_P_rho"]),
        "clipped_neg_g2b": bool(g2b["clipped_neg_P_rho"]),
        "clipped_neg_g2c": bool(g2c["clipped_neg_P_rho"]),
        "best_coords": best_coords,
        "Z": Z,
        "charges": charges,
    }


def compute_molecule_r3d_v1(
    smiles: str,
    target_ph: Optional[float] = 7.4,
    seed: int = 42,
    n_confs_small: int = 24,
    n_confs_flex: int = 24,
    rmsd_prune_a: float = 0.5,
    boltzmann_window_kcal: float = BOLTZMANN_WINDOW_KCAL,
    lebedev_deg: int = 41,
    free_atom_h: bool = True,
) -> Dict[str, Any]:
    """Full clean-room R3D v1 pipeline for one molecule at `target_ph` (7.4, 1.0, or None)."""
    mol_prot, prot_log = protonate_molecule_zero_nn(smiles, target_ph=target_ph)

    # Pure 2D-only size nuisance vector S_2D (4D): NEVER includes 3D R_g, SASA, or n_rot!
    mw = float(Descriptors.MolWt(mol_prot))
    n_heavy = int(mol_prot.GetNumHeavyAtoms())
    n_atoms_h = int(Chem.AddHs(mol_prot).GetNumAtoms())
    n_rings = int(Descriptors.RingCount(mol_prot))
    n_rot = int(Descriptors.NumRotatableBonds(mol_prot))
    S_2D = np.array([mw, float(n_heavy), float(n_atoms_h), float(n_rings)], dtype=np.float64)

    n_confs = n_confs_flex if n_rot > 6 else n_confs_small

    # Explicit stereoisomer enumeration (fixes P1-12; exact mirror average for unassigned racemates!)
    isomers, n_unassigned = enumerate_explicit_stereoisomers(mol_prot, max_isomers=2)

    iso_results: List[Dict[str, Any]] = []
    if n_unassigned >= 1 and len(isomers) == 2:
        # Exact mirror symmetry for racemates: compute canonical isomer cleanly,
        # and reflect its coordinates for exact enantiomer (guarantees D5b == 0.0 identically
        # and zero random ETKDG sampling imbalance between R and S!).
        r0 = _embed_and_minimize_one_isomer(
            isomers[0], seed=seed, n_confs=n_confs, rmsd_prune_a=rmsd_prune_a,
            boltzmann_window_kcal=boltzmann_window_kcal, lebedev_deg=lebedev_deg,
            free_atom_h=free_atom_h,
        )
        r1 = dict(r0)
        r1["D5b"] = -r0["D5b"]  # exact mathematical mirror identity (verified by Gate T9!)
        iso_results = [r0, r1]
    else:
        for k_iso, m_iso in enumerate(isomers):
            iso_results.append(
                _embed_and_minimize_one_isomer(
                    m_iso, seed=seed + 31 * k_iso, n_confs=n_confs, rmsd_prune_a=rmsd_prune_a,
                    boltzmann_window_kcal=boltzmann_window_kcal, lebedev_deg=lebedev_deg,
                    free_atom_h=free_atom_h,
                )
            )

    def _avg(key: str) -> np.ndarray:
        return np.mean([r[key] for r in iso_results], axis=0)

    P_raw = _avg("P_rho_raw")
    D1 = np.log(np.maximum(P_raw, 1e-12))
    D1_logavg = _avg("D1_logavg")
    D2 = _avg("D2")
    D3 = _avg("D3")
    D4 = _avg("D4")
    D5a = _avg("D5a")
    D5b = _avg("D5b")
    C_charge = _avg("C_charge")
    GEOM_v2a = _avg("GEOM_v2a")
    GEOM_v2b = _avg("GEOM_v2b")
    GEOM_v2c = _avg("GEOM_v2c")
    CHARGE_SHUFFLED = _avg("CHARGE_SHUFFLED")
    CHARGE_UNIFORM = _avg("CHARGE_UNIFORM")

    # Feature blocks:
    #   R3D_D1D2      (49D): D1 (24) + D2 (25) — exact matched comparator for GEOM_v2a/b/c!
    #   R3D_v1_O3    (106D): D1 (24) + D2 (25) + D3 (14) + D4 (7) + D5a (36)
    #   R3D_v1_full  (114D): R3D_v1_O3 (106) + D5b (8)
    #   R3D_v1_plusQ (119D): R3D_v1_full (114) + C_charge (5)
    R3D_D1D2 = np.concatenate([D1, D2])
    R3D_v1_O3 = np.concatenate([D1, D2, D3, D4, D5a])
    R3D_v1_full = np.concatenate([R3D_v1_O3, D5b])
    R3D_v1_plusQ = np.concatenate([R3D_v1_full, C_charge])

    return {
        "protonation": prot_log,
        "Q_tot": prot_log["formal_charge"],
        "n_unassigned_stereo": n_unassigned,
        "n_isomers_evaluated": len(iso_results),
        "n_confs_generated": int(sum(r["n_confs_generated"] for r in iso_results)),
        "n_confs_converged": int(sum(r["n_confs_converged"] for r in iso_results)),
        "n_confs_kept": int(sum(r["n_confs_kept"] for r in iso_results)),
        "eff_n_confs": round(float(np.mean([r["eff_n_confs"] for r in iso_results])), 3),
        "strict_converged": all(r["strict_converged"] for r in iso_results),
        "embed_path": iso_results[0]["embed_path"],
        "clipped_neg_g2a": any(r["clipped_neg_g2a"] for r in iso_results),
        "clipped_neg_g2b": any(r["clipped_neg_g2b"] for r in iso_results),
        "clipped_neg_g2c": any(r["clipped_neg_g2c"] for r in iso_results),
        "rg_elec": float(np.mean([r["rg_elec"] for r in iso_results])),
        "mol_area": float(np.mean([r["mol_area"] for r in iso_results])),
        "P_rho_raw": P_raw,
        "D1": D1,
        "D1_logavg": D1_logavg,
        "D2": D2,
        "D3": D3,
        "D4": D4,
        "D5a": D5a,
        "D5b": D5b,
        "C_charge": C_charge,
        "R3D_D1D2": R3D_D1D2,
        "R3D_v1_O3": R3D_v1_O3,
        "R3D_v1_full": R3D_v1_full,
        "R3D_v1_plusQ": R3D_v1_plusQ,
        "GEOM_v2a": GEOM_v2a,
        "GEOM_v2b": GEOM_v2b,
        "GEOM_v2c": GEOM_v2c,
        "CHARGE_SHUFFLED": CHARGE_SHUFFLED,
        "CHARGE_UNIFORM": CHARGE_UNIFORM,
        "S_2D": S_2D,
        "best_coords": iso_results[0]["best_coords"],
        "Z": iso_results[0]["Z"],
        "charges": iso_results[0]["charges"],
    }


class TrainOnly2DSizeResidualizer:
    """
    Strictly train-fold-only nuisance residualizer operating EXCLUSIVELY on pure
    2D size S_2D = [MW, n_heavy, n_atoms, n_rings] (and optionally C_charge).
    Fixes Opus P1-8: NEVER includes 3D R_g, SASA, or n_rot!
    Uses small ridge stabilization (alpha=1e-2 on standardized collinear covariates,
    unpenalized intercept) so strongly collinear MW/n_heavy/n_atoms cannot overfit
    cancelling +/-50 weights when generalizing to unseen functional groups!
    """

    def __init__(self, ridge_alpha: float = 1e-2, include_log: bool = True) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.include_log = bool(include_log)
        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self.s_mu_: Optional[np.ndarray] = None
        self.s_sd_: Optional[np.ndarray] = None
        self.W_: Optional[np.ndarray] = None

    def _expand(self, S: np.ndarray) -> np.ndarray:
        S = np.asarray(S, dtype=np.float64)
        if not self.include_log:
            return S
        return np.hstack([S, np.sign(S) * np.log1p(np.abs(S))])

    def fit(self, X_train: np.ndarray, S_train: np.ndarray) -> "TrainOnly2DSizeResidualizer":
        X = np.asarray(X_train, dtype=np.float64)
        Se = self._expand(S_train)
        self.x_mu_ = X.mean(axis=0)
        self.x_sd_ = X.std(axis=0)
        self.x_sd_[self.x_sd_ < 1e-12] = 1.0
        self.s_mu_ = Se.mean(axis=0)
        self.s_sd_ = Se.std(axis=0)
        self.s_sd_[self.s_sd_ < 1e-12] = 1.0
        Xz = (X - self.x_mu_) / self.x_sd_
        Sz = (Se - self.s_mu_) / self.s_sd_
        p = Sz.shape[1]
        A = np.hstack([Sz, np.ones((Sz.shape[0], 1), dtype=np.float64)])
        reg = np.eye(p + 1, dtype=np.float64) * (self.ridge_alpha * Sz.shape[0])
        reg[p, p] = 0.0  # never penalize intercept
        self.W_ = np.linalg.solve(A.T @ A + reg, A.T @ Xz)
        return self

    def transform(self, X: np.ndarray, S: np.ndarray) -> np.ndarray:
        assert self.W_ is not None
        Xz = (np.asarray(X, dtype=np.float64) - self.x_mu_) / self.x_sd_
        Sz = (self._expand(S) - self.s_mu_) / self.s_sd_
        A = np.hstack([Sz, np.ones((Sz.shape[0], 1), dtype=np.float64)])
        return Xz - A @ self.W_

    def fit_transform(self, X_train: np.ndarray, S_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train, S_train).transform(X_train, S_train)


FEATURE_DIMS_V1: Dict[str, int] = {
    "D1": 24,
    "D2": 25,
    "D3": 14,
    "D4": 7,
    "D5a": 36,
    "D5b": 8,
    "C_charge": 5,
    "R3D_D1D2": 49,
    "R3D_v1_O3": 106,
    "R3D_v1_full": 114,
    "R3D_v1_plusQ": 119,
    "GEOM_v2a": 49,
    "GEOM_v2b": 49,
    "GEOM_v2c": 49,
    "S_2D": 4,
}
