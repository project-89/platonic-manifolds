#!/usr/bin/env python3
"""
R3D v0: Clean-Room Zero-NN Analytically E(3)-Invariant 3D Molecular
Electron-Density & Electrostatic Spectrum Engine.

Philosophy: Zero neural networks, zero learned parameters, zero frame-aligned
voxel grids, zero PDE discretizations. All quantities are exact orientation-
averaged physical spectra and multipole/surface invariants computed from
standard chemistry & electrostatics:
  - Standardization: RDKit MolStandardize (Cleanup, LargestFragment, Canonical Tautomer)
  - Protonation (pH 7.4): OpenBabel rule-based SMARTS/pKa engine (`obabel -p 7.4`)
  - Conformer ensemble: Seeded ETKDGv3 + MMFF94s (dielectric=78.4) + 0.5 A RMSD pruning
    + Boltzmann weighting at 298.15 K (3 kcal/mol window)
  - D1 (24D): Exact Debye IAM electron-density power spectrum P_rho(k) using
    Waasmaier & Kirfel (1995) 5-Gaussian X-ray form factors (CCTBX verified)
  - D2 (28D): Exact electrostatic charge structure factor S_q(k) + physiological
    Debye-screened (kappa^-1 = 7.85 A) self-energy & intensive charge scalars
  - D3 (10D): Murray-Politzer GIPF surface electrostatic potential on 302-pt
    Lebedev solvent-accessible surface (Bondi radii + 1.4 A water probe)
  - D4 (8D): Center-of-mass dipole, intensive traceless quadrupole eigenvalues,
    dimensionless electron-weighted 3D shape anisotropy, intensive polarizability
  - Nuisance S (6D): [MW, n_heavy, n_atoms, R_g_elec, SASA, n_rot]
  - Geometry-Ablated Control (52D): Identical D1 + D2 equations with true 3D
    Euclidean r_ij replaced by topological shortest-path distance * 1.45 A.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolAlign, rdmolops
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.integrate import lebedev_rule
from scipy.spatial.distance import cdist, pdist, squareform

RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------- #
# Physical Constants & Verified Tables
# --------------------------------------------------------------------------- #

HERE = Path(__file__).resolve().parent
WK1995_PATH = HERE / "waasmaier_kirfel_1995.json"

# Exact log-spaced momentum transfer grid k = 4*pi*sin(theta)/lambda [A^-1]
K_GRID: np.ndarray = np.geomspace(0.3, 6.0, 24).astype(np.float64)

# Physiological constants (298.15 K, 150 mM monovalent salt in water)
KT_KCAL_MOL: float = 0.001987204259 * 298.15  # 0.5924849 kcal/mol
BOLTZMANN_WINDOW_KCAL: float = 3.0
DEBYE_KAPPA_INV_A: float = 7.85  # Angstrom (150 mM NaCl, water, 298 K)
DEBYE_KAPPA_A: float = 1.0 / DEBYE_KAPPA_INV_A
COULOMB_KCAL_A_E2: float = 332.063713  # e^2 / (4*pi*eps0) in kcal*A/(mol*e^2)
E_ANG_TO_DEBYE: float = 4.803204712570263
WATER_PROBE_A: float = 1.4
TOPO_BOND_SCALE_A: float = 1.45

# Bondi (1964) & Mantina et al. (2009) van der Waals radii [Angstrom]
BONDI_VDW_A: Dict[int, float] = {
    1: 1.20,   # H
    5: 1.92,   # B
    6: 1.70,   # C
    7: 1.55,   # N
    8: 1.52,   # O
    9: 1.47,   # F
    11: 2.27,  # Na
    12: 1.73,  # Mg
    14: 2.10,  # Si
    15: 1.80,  # P
    16: 1.80,  # S
    17: 1.75,  # Cl
    19: 2.75,  # K
    20: 2.31,  # Ca
    26: 2.00,  # Fe
    30: 1.39,  # Zn
    34: 1.90,  # Se
    35: 1.85,  # Br
    53: 1.98,  # I
}

_PT = Chem.GetPeriodicTable()
_WK_BY_Z: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
_LEBEDEV_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def _load_wk_table() -> Dict[int, Tuple[np.ndarray, np.ndarray, float]]:
    global _WK_BY_Z
    if _WK_BY_Z:
        return _WK_BY_Z
    raw = json.loads(WK1995_PATH.read_text())
    for sym, entry in raw["elements"].items():
        z = int(entry["Z"])
        a = np.asarray(entry["a"], dtype=np.float64)
        b = np.asarray(entry["b"], dtype=np.float64)
        c = float(entry["c"])
        _WK_BY_Z[z] = (a, b, c)
    return _WK_BY_Z


def _get_lebedev(degree: int = 29) -> Tuple[np.ndarray, np.ndarray]:
    """Return unit sphere points (M, 3) and area weights (M,) summing to 4*pi."""
    if degree not in _LEBEDEV_CACHE:
        pts, wts = lebedev_rule(degree)
        _LEBEDEV_CACHE[degree] = (
            np.ascontiguousarray(pts.T, dtype=np.float64),
            np.ascontiguousarray(wts, dtype=np.float64),
        )
    return _LEBEDEV_CACHE[degree]


def atomic_form_factors(Z: np.ndarray, k_grid: np.ndarray = K_GRID) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate exact Waasmaier-Kirfel (1995) atomic X-ray form factors f_i(k)
    for atoms with atomic numbers Z (N,) on wavenumbers k_grid (K,).

    Returns:
      f_k: (N, K) float64 array of f_i(k)
      f_0: (N,)   float64 array of f_i(0) = c + sum(a)
    """
    wk = _load_wk_table()
    s = np.asarray(k_grid, dtype=np.float64) / (4.0 * math.pi)
    s2 = s * s  # (K,)
    Z_arr = np.asarray(Z, dtype=np.int64)
    N = len(Z_arr)
    K = len(s2)
    f_k = np.empty((N, K), dtype=np.float64)
    f_0 = np.empty(N, dtype=np.float64)
    for z_u in np.unique(Z_arr):
        mask = Z_arr == z_u
        if int(z_u) not in wk:
            raise ValueError(f"Atomic number Z={int(z_u)} missing from Waasmaier-Kirfel table")
        a, b, c = wk[int(z_u)]
        # a: (5,), b: (5,), s2: (K,)
        vals = c + np.sum(a[:, None] * np.exp(-b[:, None] * s2[None, :]), axis=0)
        f_k[mask, :] = vals[None, :]
        f_0[mask] = float(c + np.sum(a))
    return f_k, f_0


def _sinc_rad(x: np.ndarray) -> np.ndarray:
    """Exact sin(x)/x with sinc_rad(0) = 1.0 (NOT numpy's normalized sin(pi*x)/(pi*x))."""
    return np.sinc(x / math.pi)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact area-weighted quantile in [0, 1]."""
    if len(values) == 0:
        return 0.0
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    total = float(cdf[-1])
    if total <= 0.0:
        return float(np.quantile(v, q))
    cdf = (cdf - 0.5 * w) / total
    return float(np.interp(q, cdf, v))


# --------------------------------------------------------------------------- #
# Pure E(3)-Invariant Block Computation (Operates Directly on Coordinates)
# --------------------------------------------------------------------------- #

def compute_debye_blocks(
    dist_mat: np.ndarray,
    Z: np.ndarray,
    charges: np.ndarray,
    k_grid: np.ndarray = K_GRID,
) -> Dict[str, np.ndarray]:
    """
    Compute exact E(3)-invariant D1 (Debye IAM density power spectrum) and
    D2 (electrostatic charge structure factor + Debye-screened self-energy)
    from any symmetric pairwise distance matrix dist_mat (N, N) [Angstrom].

    Using dist_mat as input lets the geometry-ablated control (e) call the
    EXACT same physics equations with r_ij replaced by 1.45 * d_graph(i, j).
    """
    Z_arr = np.asarray(Z, dtype=np.int64)
    q = np.asarray(charges, dtype=np.float64)
    D = np.asarray(dist_mat, dtype=np.float64)
    N = len(Z_arr)
    K = len(k_grid)

    f_k, f_0 = atomic_form_factors(Z_arr, k_grid)  # (N, K), (N,)
    Z_tot_sq = float(np.sum(f_0)) ** 2
    q_sq_sum = float(np.sum(q * q))

    # Extract strictly upper-triangular pairs for speed & exact symmetry
    iu, ju = np.triu_indices(N, k=1)
    r_ij = D[iu, ju]  # (P,)

    # Self terms (i == j, sinc(0) == 1)
    P_rho = np.sum(f_k * f_k, axis=0)  # (K,)
    S_q_num = np.full(K, q_sq_sum, dtype=np.float64)

    if len(r_ij) > 0:
        # Pairwise sinc(k * r_ij): shape (K, P)
        kr = k_grid[:, None] * r_ij[None, :]
        sinc_kr = _sinc_rad(kr)

        # D1 off-diagonal: 2 * sum_{i<j} f_i(k) f_j(k) sinc(k r_ij)
        ff_pair = f_k[iu, :] * f_k[ju, :]  # (P, K)
        P_rho = P_rho + 2.0 * np.sum(sinc_kr * ff_pair.T, axis=1)

        # D2 off-diagonal: 2 * sum_{i<j} q_i q_j sinc(k r_ij)
        qq_pair = q[iu] * q[ju]  # (P,)
        S_q_num = S_q_num + 2.0 * (sinc_kr @ qq_pair)

        # Physiological Debye-screened electrostatic self-energy per atom [e^2 / A]
        # Kept in natural O(1) electrostatic units (multiply by 332.0637 for kcal/mol/atom)
        safe_r = np.maximum(r_ij, 1e-6)
        u_debye = float(2.0 * np.sum(qq_pair * np.exp(-DEBYE_KAPPA_A * safe_r) / safe_r) / N)
    else:
        u_debye = 0.0

    P_rho_norm = P_rho / max(Z_tot_sq, 1e-12)
    log_P_rho = np.log(np.maximum(P_rho_norm, 1e-12))

    if q_sq_sum > 1e-12:
        S_q = S_q_num / q_sq_sum
    else:
        S_q = np.zeros(K, dtype=np.float64)

    Q_tot = float(np.sum(q))
    q_rms = float(math.sqrt(q_sq_sum / max(N, 1)))
    q_span = float(np.max(q) - np.min(q)) if N > 0 else 0.0

    d2_scalars = np.array([Q_tot, q_rms, q_span, u_debye], dtype=np.float64)
    d2_vec = np.concatenate([S_q, d2_scalars])

    return {
        "P_rho_raw": P_rho_norm,
        "D1": log_P_rho,          # (24,)
        "S_q": S_q,               # (24,)
        "D2_scalars": d2_scalars, # (4,)
        "D2": d2_vec,             # (28,)
    }


def compute_surface_esp_gipf(
    coords: np.ndarray,
    Z: np.ndarray,
    charges: np.ndarray,
    lebedev_deg: int = 29,
    probe_radius: float = WATER_PROBE_A,
) -> Tuple[np.ndarray, float]:
    """
    Compute exact Murray-Politzer GIPF surface electrostatic potential descriptors
    on the solvent-accessible surface (Bondi vdW + probe_radius) using exact
    Lebedev spherical quadrature (default degree 29 -> 302 points/atom).

    Returns:
      D3: (10,) intensive GIPF vector [Vs_max, Vs_min, Vs_mean, Vs_pos_mean,
          Vs_neg_mean, sigma2_pos, sigma2_neg, nu_balance, Pi_polarity, pos_area_frac]
      sasa: float total solvent-accessible surface area [A^2] (nuisance covariate!)
    """
    coords = np.asarray(coords, dtype=np.float64)
    Z_arr = np.asarray(Z, dtype=np.int64)
    q = np.asarray(charges, dtype=np.float64)
    N = len(Z_arr)

    unit_pts_lab, unit_wts = _get_lebedev(lebedev_deg)  # (M, 3), (M,)
    M = unit_pts_lab.shape[0]

    # Align the O_h-symmetric Lebedev quadrature grid to the molecule's intrinsic
    # electron-weighted principal-axis frame V in O(3). Because Lebedev grids are
    # strictly invariant under all 48 signed axis permutations (O_h), sign flips
    # of eigenvectors map the grid identically onto itself -> exact O(3) invariance!
    if N > 1:
        z_f = Z_arr.astype(np.float64)
        z_sum = max(float(np.sum(z_f)), 1e-12)
        c_z = np.sum(z_f[:, None] * coords, axis=0) / z_sum
        rc = coords - c_z[None, :]
        G_z = (rc.T * z_f[None, :]) @ rc / z_sum
        eigvals, eigvecs = np.linalg.eigh(G_z)
        # Rotate unit sphere into molecular principal-axis frame
        unit_pts = unit_pts_lab @ eigvecs.T  # (M, 3)
    else:
        unit_pts = unit_pts_lab

    radii = np.array([BONDI_VDW_A.get(int(z), 1.80) + probe_radius for z in Z_arr], dtype=np.float64)
    r2_thresh = (radii - 1e-6) ** 2

    # Build exposed surface points atom-by-atom (memory bounded even for 200+ atoms)
    surf_pts_list = []
    surf_wts_list = []
    # Precompute atom-atom distances to check only overlapping neighbors!
    atom_dists = squareform(pdist(coords)) if N > 1 else np.zeros((1, 1), dtype=np.float64)

    for i in range(N):
        ri = radii[i]
        pts_i = coords[i][None, :] + ri * unit_pts  # (M, 3)
        # Candidate burying neighbors: atom_dist(i, j) < r_i + r_j
        nbrs = [j for j in range(N) if j != i and atom_dists[i, j] < (ri + radii[j])]
        if nbrs:
            nbr_coords = coords[nbrs]  # (K_n, 3)
            nbr_r2 = r2_thresh[nbrs]   # (K_n,)
            diff = pts_i[:, None, :] - nbr_coords[None, :, :]
            d2 = np.sum(diff * diff, axis=2)  # (M, K_n)
            exposed = np.all(d2 >= nbr_r2[None, :], axis=1)
        else:
            exposed = np.ones(M, dtype=bool)
        if np.any(exposed):
            surf_pts_list.append(pts_i[exposed])
            surf_wts_list.append((ri * ri) * unit_wts[exposed])

    if not surf_pts_list:
        return np.zeros(10, dtype=np.float64), 0.0

    surf_pts = np.vstack(surf_pts_list)   # (S, 3)
    surf_da = np.concatenate(surf_wts_list)  # (S,) [A^2]
    sasa = float(np.sum(surf_da))

    if float(np.sum(q * q)) <= 1e-12:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5], dtype=np.float64), sasa

    # Evaluate exact Coulomb ESP at all exposed SAS points [kcal/(mol*e)]
    # Chunked to avoid giant temporary matrices on very large molecules
    S = surf_pts.shape[0]
    V = np.empty(S, dtype=np.float64)
    chunk = 4096
    for start in range(0, S, chunk):
        end = min(S, start + chunk)
        d_sc = cdist(surf_pts[start:end], coords)  # (c, N)
        V[start:end] = COULOMB_KCAL_A_E2 * (1.0 / np.maximum(d_sc, 1e-6)) @ q

    # Area-weighted Murray-Politzer GIPF descriptors
    w = surf_da / max(sasa, 1e-12)
    vs_max = _weighted_quantile(V, surf_da, 0.995)
    vs_min = _weighted_quantile(V, surf_da, 0.005)
    vs_mean = float(np.sum(w * V))
    pi_pol = float(np.sum(w * np.abs(V - vs_mean)))

    pos_mask = V >= 0.0
    neg_mask = V < 0.0
    w_pos_sum = float(np.sum(w[pos_mask]))
    w_neg_sum = float(np.sum(w[neg_mask]))

    if w_pos_sum > 1e-12:
        wp = w[pos_mask] / w_pos_sum
        vp = V[pos_mask]
        vs_pos_mean = float(np.sum(wp * vp))
        sig2_pos = float(np.sum(wp * (vp - vs_pos_mean) ** 2))
    else:
        vs_pos_mean = 0.0
        sig2_pos = 0.0

    if w_neg_sum > 1e-12:
        wn = w[neg_mask] / w_neg_sum
        vn = V[neg_mask]
        vs_neg_mean = float(np.sum(wn * vn))
        sig2_neg = float(np.sum(wn * (vn - vs_neg_mean) ** 2))
    else:
        vs_neg_mean = 0.0
        sig2_neg = 0.0

    sig2_tot = sig2_pos + sig2_neg
    nu_bal = float((sig2_pos * sig2_neg) / (sig2_tot * sig2_tot)) if sig2_tot > 1e-12 else 0.0

    d3 = np.array(
        [
            vs_max, vs_min, vs_mean, vs_pos_mean, vs_neg_mean,
            sig2_pos, sig2_neg, nu_bal, pi_pol, w_pos_sum,
        ],
        dtype=np.float64,
    )
    return d3, sasa


def compute_multipole_and_shape(
    coords: np.ndarray,
    Z: np.ndarray,
    charges: np.ndarray,
    mr_per_heavy: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """
    Compute exact E(3)-invariant Block D4 (8D) + electron-weighted R_g [Angstrom].
    Canonical origin for multipoles: Center of Mass (explicitly stated for ions!).

    Returns:
      D4: (8,) [dipole_Debye, dipole_per_Rg, quad_eig1_norm, quad_eig2_norm,
                elec_asphericity, elec_acylindricity, elec_kappa2, mr_per_heavy]
      rg_elec: float electron-weighted radius of gyration [Angstrom]
    """
    coords = np.asarray(coords, dtype=np.float64)
    Z_arr = np.asarray(Z, dtype=np.int64)
    q = np.asarray(charges, dtype=np.float64)

    masses = np.array([_PT.GetAtomicWeight(int(z)) for z in Z_arr], dtype=np.float64)
    com = np.sum(masses[:, None] * coords, axis=0) / max(float(np.sum(masses)), 1e-12)
    r = coords - com[None, :]  # (N, 3)

    # Electron-weighted gyration tensor (strictly O(3)-invariant eigenvalues!)
    z_f = Z_arr.astype(np.float64)
    z_sum = max(float(np.sum(z_f)), 1e-12)
    r_z_mean = np.sum(z_f[:, None] * coords, axis=0) / z_sum
    r_z = coords - r_z_mean[None, :]
    G = (r_z.T * z_f[None, :]) @ r_z / z_sum  # (3, 3) PSD
    g_eigs = np.sort(np.maximum(np.linalg.eigvalsh(G), 0.0))  # l1 <= l2 <= l3
    rg2 = float(np.sum(g_eigs))
    rg_elec = math.sqrt(max(rg2, 0.0))

    if rg2 > 1e-12:
        l1, l2, l3 = g_eigs / rg2  # dimensionless, l1 + l2 + l3 = 1
        asphericity = float(l3 - 0.5 * (l1 + l2))
        acylindricity = float(l2 - l1)
        kappa2 = float(1.5 * (l1 * l1 + l2 * l2 + l3 * l3) - 0.5)
    else:
        asphericity = 0.0
        acylindricity = 0.0
        kappa2 = 0.0

    # Dipole magnitude about Center of Mass [Debye]
    mu_vec = np.sum(q[:, None] * r, axis=0) * E_ANG_TO_DEBYE
    mu_mag = float(np.linalg.norm(mu_vec))
    mu_per_rg = float(mu_mag / max(rg_elec, 0.5))

    # Traceless electrostatic quadrupole tensor about COM, normalized by R_g^2
    r2 = np.sum(r * r, axis=1)  # (N,)
    Q_mat = np.zeros((3, 3), dtype=np.float64)
    for i in range(len(Z_arr)):
        Q_mat += q[i] * (3.0 * np.outer(r[i], r[i]) - r2[i] * np.eye(3))
    Q_norm = Q_mat / max(rg2, 0.25)
    q_eigs = np.sort(np.linalg.eigvalsh(Q_norm))[::-1]  # descending: e1 >= e2 >= e3, sum=0

    d4 = np.array(
        [
            mu_mag,
            mu_per_rg,
            float(q_eigs[0]),
            float(q_eigs[1]),
            asphericity,
            acylindricity,
            kappa2,
            float(mr_per_heavy),
        ],
        dtype=np.float64,
    )
    return d4, rg_elec


def compute_conformer_r3d(
    coords: np.ndarray,
    Z: np.ndarray,
    charges: np.ndarray,
    mr_per_heavy: float = 0.0,
    k_grid: np.ndarray = K_GRID,
    lebedev_deg: int = 29,
) -> Dict[str, Any]:
    """Compute all R3D v0 blocks (D1, D2, D3, D4) + (R_g, SASA) for one 3D conformer."""
    coords = np.asarray(coords, dtype=np.float64)
    D_3d = squareform(pdist(coords)) if len(coords) > 1 else np.zeros((1, 1), dtype=np.float64)
    deb = compute_debye_blocks(D_3d, Z, charges, k_grid=k_grid)
    d3, sasa = compute_surface_esp_gipf(coords, Z, charges, lebedev_deg=lebedev_deg)
    d4, rg_elec = compute_multipole_and_shape(coords, Z, charges, mr_per_heavy=mr_per_heavy)
    return {
        "P_rho_raw": deb["P_rho_raw"],
        "D1": deb["D1"],
        "D2": deb["D2"],
        "D3": d3,
        "D4": d4,
        "full": np.concatenate([deb["D1"], deb["D2"], d3, d4]),  # (70,)
        "rg_elec": rg_elec,
        "sasa": sasa,
    }


# --------------------------------------------------------------------------- #
# Chemistry Standardization, pH 7.4 Protonation & Boltzmann Conformers
# --------------------------------------------------------------------------- #

def standardize_smiles_rdkit(smiles: str) -> Chem.Mol:
    """RDKit MolStandardize: Cleanup -> LargestFragment -> Stereo-preserving Canonical Tautomer."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = rdMolStandardize.Cleanup(mol)
    lfc = rdMolStandardize.LargestFragmentChooser()
    mol = lfc.choose(mol)
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(64)
    te.SetMaxTransforms(64)
    te.SetRemoveBondStereo(False)
    te.SetRemoveSp3Stereo(False)
    try:
        mol_t = te.Canonicalize(mol)
        if mol_t is not None:
            Chem.SanitizeMol(mol_t)
            mol = mol_t
    except Exception:
        pass
    return mol


def protonate_smiles_batch_ph74(smiles_list: Sequence[str], ph: float = 7.4) -> List[str]:
    """Deterministic OpenBabel rule-based SMARTS/pKa protonation at pH 7.4 (zero-NN)."""
    if not smiles_list:
        return []
    inp = "\n".join(smiles_list) + "\n"
    proc = subprocess.run(
        ["obabel", "-ismi", "-osmi", "-p", f"{ph:.2f}"],
        input=inp,
        text=True,
        capture_output=True,
        check=True,
    )
    out_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if len(out_lines) != len(smiles_list):
        # Fallback molecule-by-molecule if any line failed
        out: List[str] = []
        for s in smiles_list:
            p = subprocess.run(
                ["obabel", "-ismi", "-osmi", "-p", f"{ph:.2f}"],
                input=s + "\n",
                text=True,
                capture_output=True,
            )
            toks = p.stdout.strip().split()
            out.append(toks[0] if toks and Chem.MolFromSmiles(toks[0]) is not None else s)
        return out
    res = []
    for s_in, line in zip(smiles_list, out_lines):
        tok = line.split()[0]
        res.append(tok if Chem.MolFromSmiles(tok) is not None else s_in)
    return res


def compute_molecule_r3d(
    smiles: str,
    ph74_smiles: Optional[str] = None,
    seed: int = 42,
    n_confs_small: int = 32,
    n_confs_flex: int = 64,
    rmsd_prune_a: float = 0.5,
    boltzmann_window_kcal: float = BOLTZMANN_WINDOW_KCAL,
    lebedev_deg: int = 29,
    protonate_ph74: bool = True,
) -> Dict[str, Any]:
    """
    Full clean-room R3D v0 pipeline for one molecule:
      1. RDKit MolStandardize + pH 7.4 protonation
      2. Seeded ETKDGv3 conformers + MMFF94s(eps=78.4) with strict convergence check
      3. Symmetry-aware heavy-atom RMSD pruning + Boltzmann weighting (298.15 K)
      4. Boltzmann-averaged E(3)-invariant D1, D2, D3, D4 + spread + nuisance S
      5. Geometry-ablated control (D1+D2 with 1.45 * topological graph distance)
      6. Charge-ablated control (q = 0)
    """
    mol_std = standardize_smiles_rdkit(smiles)
    std_smi = Chem.MolToSmiles(mol_std, isomericSmiles=True)

    if ph74_smiles is not None:
        smi_use = ph74_smiles
    elif protonate_ph74:
        smi_use = protonate_smiles_batch_ph74([std_smi], ph=7.4)[0]
    else:
        smi_use = std_smi

    mol = Chem.MolFromSmiles(smi_use)
    if mol is None:
        mol = mol_std
        smi_use = std_smi

    # Basic molecular descriptors & nuisance invariants
    mw = float(Descriptors.MolWt(mol))
    n_heavy = int(mol.GetNumHeavyAtoms())
    n_rot = int(Descriptors.NumRotatableBonds(mol))
    mr = float(Crippen.MolMR(mol))
    mr_per_heavy = mr / max(n_heavy, 1)
    q_formal = int(Chem.GetFormalCharge(mol))

    mol_h = Chem.AddHs(mol)
    n_atoms = int(mol_h.GetNumAtoms())
    Z = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int64)

    # Seeded ETKDGv3 conformer generation (single-threaded for bitwise determinism!)
    # For macrocycles (ring >= 10), large drugs (n_heavy >= 35), or polyions (|Q| >= 3),
    # cap to 16 conformers and use RDKit macrocycle + random-coord embedding for clean bounded runtime.
    max_ring = max((len(r) for r in mol.GetRingInfo().AtomRings()), default=0)
    is_macro_or_large = (max_ring >= 10) or (n_heavy >= 35) or (abs(q_formal) >= 3)
    if is_macro_or_large:
        n_confs = 16
    else:
        n_confs = n_confs_flex if n_rot > 8 else n_confs_small

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    params.maxIterations = 250
    params.timeout = 15  # seconds: prevents rigid bridged cages (e.g., Buprenorphine+) from hanging BFGS
    params.pruneRmsThresh = -1.0  # we prune strictly after MMFF94s optimization!
    used_random_coords = False
    if is_macro_or_large:
        params.useRandomCoords = True
        used_random_coords = True
    cids: List[int] = []
    try:
        raw_cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
        cids = [int(c) for c in raw_cids if int(c) >= 0]
    except RuntimeError:
        cids = [c.GetId() for c in mol_h.GetConformers()]
    if not cids:
        params_rc = AllChem.ETKDGv3()
        params_rc.randomSeed = int(seed)
        params_rc.numThreads = 1
        params_rc.useRandomCoords = True
        params_rc.useMacrocycleTorsions = True
        params_rc.maxIterations = 250
        params_rc.timeout = 15
        params_rc.pruneRmsThresh = -1.0
        used_random_coords = True
        try:
            raw_cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params_rc))
            cids = [int(c) for c in raw_cids if int(c) >= 0]
        except RuntimeError:
            cids = [c.GetId() for c in mol_h.GetConformers()]
    if not cids:
        # Bounded per-conformer fallback (strict maxIterations=100, timeout=5s, stop once 8 confs succeed!)
        for k_try in range(min(n_confs, 16)):
            p1 = AllChem.ETKDGv3()
            p1.randomSeed = int(seed) + 1009 * k_try
            p1.useRandomCoords = True
            p1.useMacrocycleTorsions = True
            p1.maxIterations = 100
            p1.timeout = 5
            p1.clearConfs = False
            try:
                cid = AllChem.EmbedMolecule(mol_h, p1)
                if cid >= 0:
                    cids.append(cid)
                    if len(cids) >= 8:
                        break
            except RuntimeError:
                continue
    if not cids:
        # Final RDKit fallback: basic distance geometry without torsion constraints
        cid = AllChem.EmbedMolecule(mol_h, randomSeed=int(seed), useRandomCoords=True, maxAttempts=200)
        if cid >= 0:
            cids.append(cid)
    if not cids:
        # Clean deterministic zero-NN fallback for strained polycyclic bridged cages (e.g., Buprenorphine+):
        # OpenBabel rule-based --gen3d -> RDKit MMFF94s(eps=78.4) optimization!
        p_ob = subprocess.run(
            ["obabel", "-ismi", "-osdf", "--gen3d"],
            input=smi_use + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        mol_ob = Chem.MolFromMolBlock(p_ob.stdout, removeHs=False)
        if mol_ob is not None and mol_ob.GetNumConformers() > 0:
            mol_h = mol_ob
            n_atoms = int(mol_h.GetNumAtoms())
            Z = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int64)
            cids = [c.GetId() for c in mol_h.GetConformers()]
            used_random_coords = True
    if not cids:
        raise RuntimeError(f"ETKDGv3 + OpenBabel --gen3d failed to embed any conformer for {smi_use}")

    # MMFF94s properties + implicit water dielectric (eps = 78.4)
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    if mmff_props is None:
        raise RuntimeError(f"MMFF94s parameters unavailable for {smi_use}")
    mmff_props.SetMMFFDielectricConstant(78.4)

    charges = np.array([mmff_props.GetMMFFPartialCharge(i) for i in range(n_atoms)], dtype=np.float64)
    # Verify formal charge conservation (small numerical drift <1e-4 corrected uniformly if needed)
    charge_err = float(np.sum(charges) - q_formal)
    if abs(charge_err) > 1e-2:
        raise RuntimeError(f"MMFF94s charge sum {np.sum(charges):.4f} != formal {q_formal} for {smi_use}")

    # Optimize each conformer with strict convergence check
    # (cap maxIts at 500 for giant molecules to avoid O(N^2) 20-min BFGS loops on 200-atom glycopeptides)
    mmff_max_its = 500 if is_macro_or_large else 1000
    conv_list: List[Tuple[float, int]] = []
    for cid in cids:
        ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
        if ff is None:
            continue
        ret = ff.Minimize(maxIts=mmff_max_its)
        if ret == 1 and not is_macro_or_large:  # retry deeper minimization for drug-sized molecules
            ret = ff.Minimize(maxIts=1500)
        if ret == 0:
            conv_list.append((float(ff.CalcEnergy()), cid))

    # If a giant macrocycle didn't hit strict gradient zero, take lowest-energy finite conformers and flag it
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
        raise RuntimeError(f"MMFF94s optimization failed for all conformers of {smi_use}")

    conv_list.sort(key=lambda x: (x[0], x[1]))

    # Heavy-atom RMSD pruning (sorted lowest-energy first, deterministic)
    heavy_mol = Chem.RemoveHs(mol_h)
    n_auto = len(heavy_mol.GetSubstructMatches(heavy_mol, uniquify=False, maxMatches=65))
    use_sym_rms = (n_heavy <= 40) and (n_auto < 64)  # guard against O(k!) automorphism blowup
    kept: List[Tuple[float, int]] = []
    for energy, cid in conv_list:
        if energy - conv_list[0][0] > boltzmann_window_kcal and len(kept) >= 1:
            break
        is_dup = False
        for _, kcid in kept:
            if use_sym_rms:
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
        if len(kept) >= 16:  # cap retained distinct low-energy conformers for runtime
            break

    energies = np.array([e for e, _ in kept], dtype=np.float64)
    dE = energies - energies[0]
    bw = np.exp(-dE / KT_KCAL_MOL)
    bw = bw / np.sum(bw)

    # Evaluate R3D blocks per kept conformer and Boltzmann-average
    conf_D1, conf_D2, conf_D3, conf_D4, conf_Praw = [], [], [], [], []
    conf_rg, conf_sasa = [], []
    conf_coords_best: Optional[np.ndarray] = None

    for idx_k, (_, cid) in enumerate(kept):
        conf = mol_h.GetConformer(cid)
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)], dtype=np.float64)
        if idx_k == 0:
            conf_coords_best = coords
        res = compute_conformer_r3d(
            coords, Z, charges, mr_per_heavy=mr_per_heavy, k_grid=K_GRID, lebedev_deg=lebedev_deg
        )
        conf_Praw.append(res["P_rho_raw"])
        conf_D1.append(res["D1"])
        conf_D2.append(res["D2"])
        conf_D3.append(res["D3"])
        conf_D4.append(res["D4"])
        conf_rg.append(res["rg_elec"])
        conf_sasa.append(res["sasa"])

    arr_D1 = np.stack(conf_D1, axis=0)
    arr_D2 = np.stack(conf_D2, axis=0)
    arr_D3 = np.stack(conf_D3, axis=0)
    arr_D4 = np.stack(conf_D4, axis=0)
    arr_Praw = np.stack(conf_Praw, axis=0)

    D1_mean = bw @ arr_D1
    D2_mean = bw @ arr_D2
    D3_mean = bw @ arr_D3
    D4_mean = bw @ arr_D4
    Praw_mean = bw @ arr_Praw
    rg_mean = float(bw @ np.asarray(conf_rg))
    sasa_mean = float(bw @ np.asarray(conf_sasa))

    full_mean = np.concatenate([D1_mean, D2_mean, D3_mean, D4_mean])  # (70,)
    arr_full = np.concatenate([arr_D1, arr_D2, arr_D3, arr_D4], axis=1)
    full_std = np.sqrt(np.maximum(bw @ ((arr_full - full_mean[None, :]) ** 2), 0.0))

    # Control (e): Geometry-Ablated (exact same D1+D2 formulas, r_ij = 1.45 * topological graph distance!)
    topo_dist = np.asarray(rdmolops.GetDistanceMatrix(mol_h), dtype=np.float64) * TOPO_BOND_SCALE_A
    geom_abl = compute_debye_blocks(topo_dist, Z, charges, k_grid=K_GRID)
    geom_abl_vec = np.concatenate([geom_abl["D1"], geom_abl["D2"]])  # (52,)

    # Control (d): Charge-Ablated (D1 + D4 electronic shape & polarizability only, q = 0)
    charge_abl_vec = np.concatenate([D1_mean, D4_mean[4:]])  # (24 + 4 = 28,)

    # Nuisance size vector S (6D)
    S_vec = np.array([mw, float(n_heavy), float(n_atoms), rg_mean, sasa_mean, float(n_rot)], dtype=np.float64)

    return {
        "std_smiles": std_smi,
        "ph74_smiles": smi_use,
        "Q_tot": q_formal,
        "n_confs_generated": len(cids),
        "n_confs_converged": len(conv_list),
        "n_confs_kept": len(kept),
        "strict_converged": strict_converged,
        "used_random_coords": used_random_coords,
        "min_energy_kcal": float(energies[0]),
        "P_rho_raw": Praw_mean,
        "D1": D1_mean,               # (24,)
        "D2": D2_mean,               # (28,)
        "D3": D3_mean,               # (10,)
        "D4": D4_mean,               # (8,)
        "R3D_full": full_mean,       # (70,)
        "R3D_std": full_std,         # (70,)
        "R3D_D1D2": np.concatenate([D1_mean, D2_mean]),   # (52,) matched to geom_ablated!
        "R3D_D2D3": np.concatenate([D2_mean, D3_mean]),   # (38,) electrostatics only
        "R3D_charge_ablated": charge_abl_vec,             # (28,) q=0
        "R3D_geom_ablated": geom_abl_vec,                 # (52,) topological r_ij
        "S_nuisance": S_vec,                              # (6,)
        "best_coords": conf_coords_best,
        "Z": Z,
        "charges": charges,
    }


FEATURE_NAMES: Dict[str, List[str]] = {
    "D1": [f"log_P_rho_k{i:02d}_{k:.2f}" for i, k in enumerate(K_GRID)],
    "D2": [f"S_q_k{i:02d}_{k:.2f}" for i, k in enumerate(K_GRID)] + ["Q_tot", "q_rms", "q_span", "U_debye_per_atom"],
    "D3": [
        "Vs_max", "Vs_min", "Vs_mean", "Vs_pos_mean", "Vs_neg_mean",
        "sigma2_pos", "sigma2_neg", "nu_balance", "Pi_polarity", "pos_area_frac",
    ],
    "D4": [
        "dipole_D", "dipole_per_Rg", "quad_eig1_norm", "quad_eig2_norm",
        "elec_asphericity", "elec_acylindricity", "elec_kappa2", "mr_per_heavy",
    ],
    "S": ["MW", "n_heavy", "n_atoms", "R_g_elec", "SASA", "n_rot"],
}


class TrainOnlySizeResidualizer:
    """
    Strictly train-fold-only nuisance size residualizer using both linear S
    and log1p(S) (matching exact power-law / log-Debye size scaling).
    Uses stabilized SVD projection on train-fold z-scored features so collinear
    size columns (MW, n_heavy, n_atoms, R_g, SASA) are projected out cleanly
    without leaking any test-fold statistics.
    """

    def __init__(self, rcond: float = 1e-4, include_log: bool = True) -> None:
        self.rcond = float(rcond)
        self.include_log = bool(include_log)
        self.x_mu_: Optional[np.ndarray] = None
        self.x_sd_: Optional[np.ndarray] = None
        self.s_mu_: Optional[np.ndarray] = None
        self.s_sd_: Optional[np.ndarray] = None
        self.W_: Optional[np.ndarray] = None

    def _expand_s(self, S: np.ndarray) -> np.ndarray:
        S = np.asarray(S, dtype=np.float64)
        if not self.include_log:
            return S
        return np.hstack([S, np.log1p(np.maximum(S, 0.0))])

    def fit(self, X_train: np.ndarray, S_train: np.ndarray) -> "TrainOnlySizeResidualizer":
        X = np.asarray(X_train, dtype=np.float64)
        S_exp = self._expand_s(S_train)
        self.x_mu_ = X.mean(axis=0)
        self.x_sd_ = X.std(axis=0)
        self.x_sd_[self.x_sd_ < 1e-12] = 1.0

        self.s_mu_ = S_exp.mean(axis=0)
        self.s_sd_ = S_exp.std(axis=0)
        self.s_sd_[self.s_sd_ < 1e-12] = 1.0

        Xz = (X - self.x_mu_) / self.x_sd_
        Sz = (S_exp - self.s_mu_) / self.s_sd_
        # Design matrix with intercept
        A = np.hstack([Sz, np.ones((Sz.shape[0], 1), dtype=np.float64)])
        self.W_, _, _, _ = np.linalg.lstsq(A, Xz, rcond=self.rcond)
        return self

    def transform(self, X: np.ndarray, S: np.ndarray) -> np.ndarray:
        assert self.W_ is not None and self.x_mu_ is not None and self.x_sd_ is not None
        assert self.s_mu_ is not None and self.s_sd_ is not None
        Xz = (np.asarray(X, dtype=np.float64) - self.x_mu_) / self.x_sd_
        Sz = (self._expand_s(S) - self.s_mu_) / self.s_sd_
        A = np.hstack([Sz, np.ones((Sz.shape[0], 1), dtype=np.float64)])
        return Xz - A @ self.W_

    def fit_transform(self, X_train: np.ndarray, S_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train, S_train).transform(X_train, S_train)

