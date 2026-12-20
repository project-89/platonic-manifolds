"""Pure-physics 3D spectral & Clifford features, exact conditional zero-drift Burg insertion,
Coherence Capital / static spectral arms, grouped deleted-component PRESS + Burg channel richness,
and balanced midpoint-penalized binary ridge calibration for M3D-22 (stereo3d01).

Zero neural networks. Zero stereo flags or CIP calls inside feature extraction.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdmolops
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.special import i0e, i1e

BURG_ALPHA = 3.0
LAM_RIDGE = 0.05
STATIC_WIDTH = 256
DOSE_GRID_N = 257
DOSE_MIN = -2.0
DOSE_MAX = 2.0
DOSE_STEP = 1.0 / 64.0
DOSE_GRID = np.linspace(DOSE_MIN, DOSE_MAX, DOSE_GRID_N, dtype=np.float64)

DEBYE_QS = np.linspace(0.5, 8.0, 16, dtype=np.float64)
SIGMAS_3D = (2.0, 3.5, 6.0)
HEAT_BETAS = (0.2, 0.5, 1.5)
CHIRAL_TAU_SHIFTS = (8.0, 16.0, 30.0, 60.0)
CHIRAL_TAU_Z2_SHIFTS = (16.0, 30.0)

CHANNEL_NAMES = (
    "Blind_2D",
    "R3D_EffRes",
    "Spec3D_BurgHeat",
    "Shape3D_Fold",
    "Chiral3D_Clifford",
)
EVEN3_CHANNELS = ("R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold")

# Living richness ODE certification constants
ODE_STEPS = 256
ODE_DT = 0.5
REFINE_DX_TOL = 1e-4
REFINE_DE_TOL = 1e-7
SIMPLEX_TOL = 1e-12
LOCAL_STEP_TOL = 3e-5
LOCAL_REL_TOL = 2e-3
MAX_BISECT = 14
ASCENT_TOL = 1e-11


def _strip_stereo_copy(mol: Chem.Mol) -> Chem.Mol:
    """Return a copy of `mol` with all stereochemistry flags stripped while preserving atom order."""
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    return m


def extract_blind_2d(mol_nh: Chem.Mol) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Element-agnostic stereo-stripped 2D topology (AtomPair, Torsion, 2D path hist, 2D L^+ moments)."""
    m = _strip_stereo_copy(mol_nh)
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048, includeChirality=False)
    tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048, includeChirality=False)
    ap = ap_gen.GetFingerprintAsNumPy(m).astype(np.float32)
    tt = tt_gen.GetFingerprintAsNumPy(m).astype(np.float32)

    n = m.GetNumAtoms()
    D2 = rdmolops.GetDistanceMatrix(m).astype(np.float64)
    A = rdmolops.GetAdjacencyMatrix(m).astype(np.float64)
    L = np.diag(A.sum(axis=1)) - A
    Lp = np.linalg.pinv(L)
    dLp = np.diag(Lp)
    R2 = dLp[:, None] + dLp[None, :] - 2.0 * Lp

    bins = np.arange(1, 14)
    triu = np.triu_indices(n, 1)
    d_all = D2[triu]
    r_all = R2[triu]
    h_all, _ = np.histogram(d_all, bins=bins)

    z = np.array([a.GetAtomicNum() for a in m.GetAtoms()], dtype=np.int32)
    deg = np.array([a.GetDegree() for a in m.GetAtoms()], dtype=np.int32)
    het_mask = (z != 6) & (z != 1)
    d_het = D2[het_mask].ravel() if het_mask.any() else np.array([], dtype=np.float64)
    h_het, _ = np.histogram(d_het, bins=bins) if len(d_het) else (np.zeros(12), None)
    r_het = R2[het_mask].ravel() if het_mask.any() else np.array([], dtype=np.float64)
    d1_mask = deg == 1
    d_deg1 = D2[d1_mask].ravel() if d1_mask.any() else np.array([], dtype=np.float64)
    r_deg1 = R2[d1_mask].ravel() if d1_mask.any() else np.array([], dtype=np.float64)

    def _stats6(arr: np.ndarray) -> List[float]:
        if len(arr) == 0:
            return [0.0] * 6
        return [
            float(arr.mean()),
            float(arr.std()),
            float(np.percentile(arr, 25)),
            float(np.percentile(arr, 50)),
            float(np.percentile(arr, 75)),
            float(arr.max()),
        ]

    path_hist = np.concatenate([h_all.astype(np.float64), h_het.astype(np.float64)]) / max(float(n), 1.0)
    moments = np.array(
        _stats6(d_all)
        + _stats6(r_all)
        + [
            float(d_deg1.mean()) if len(d_deg1) else 0.0,
            float(r_deg1.mean()) if len(r_deg1) else 0.0,
            float(d_het.mean()) if len(d_het) else 0.0,
            float(r_het.mean()) if len(r_het) else 0.0,
        ],
        dtype=np.float64,
    )
    return ap, tt, path_hist, moments


def extract_desc_15d(mol_nh: Chem.Mol) -> np.ndarray:
    """15D stereo-stripped physicochemical descriptors (negative control)."""
    m = _strip_stereo_copy(mol_nh)
    return np.array(
        [
            Descriptors.MolWt(m),
            Descriptors.MolLogP(m),
            Descriptors.TPSA(m),
            Descriptors.NumHDonors(m),
            Descriptors.NumHAcceptors(m),
            Descriptors.NumRotatableBonds(m),
            Descriptors.RingCount(m),
            Descriptors.NumAromaticRings(m),
            Descriptors.FractionCSP3(m),
            Descriptors.HeavyAtomCount(m),
            Descriptors.MolMR(m),
            Descriptors.LabuteASA(m),
            Descriptors.BalabanJ(m),
            Descriptors.BertzCT(m),
            Descriptors.HallKierAlpha(m),
        ],
        dtype=np.float64,
    )


def _shell_stats(mat: np.ndarray, mask: np.ndarray) -> List[float]:
    if not mask.any():
        return [0.0, 0.0, 0.0, 0.0]
    vals = mat[mask]
    return [float(vals.mean()), float(vals.min()), float(vals.max()), float(vals.std())]


def extract_conformer_3d_features(
    mol_h: Chem.Mol,
    conf_id: int,
) -> Dict[str, np.ndarray]:
    """Compute strictly stereo-flag-blind 3D spectral + shape + Clifford chiral features from one conformer.

    Uses ONLY 3D atomic positions, atomic numbers Z, and stereo-stripped bond orders.
    """
    m_h = _strip_stereo_copy(mol_h)
    conf_h = m_h.GetConformer(conf_id)
    n_h = m_h.GetNumAtoms()
    pos_h = np.array([list(conf_h.GetAtomPosition(i)) for i in range(n_h)], dtype=np.float64)
    Z_h = np.array([a.GetAtomicNum() for a in m_h.GetAtoms()], dtype=np.float64)

    # Heavy-atom subset (preserving exact original heavy-atom order)
    heavy_idx = [i for i in range(n_h) if m_h.GetAtomWithIdx(i).GetAtomicNum() > 1]
    pos = pos_h[heavy_idx]
    Z = Z_h[heavy_idx]
    n = len(heavy_idx)

    # Stereo-stripped heavy-atom 2D bond distance matrix
    m_nh = Chem.RemoveHs(m_h)
    if m_nh.GetNumAtoms() != n or [a.GetAtomicNum() for a in m_nh.GetAtoms()] != [int(z) for z in Z]:
        raise RuntimeError("Heavy-atom index alignment mismatch after RemoveHs")
    D2 = rdmolops.GetDistanceMatrix(m_nh).astype(np.float64)
    D3 = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    triu = np.triu_indices(n, 1)

    m_d2_2 = (D2 == 2) & (np.triu(np.ones((n, n), dtype=bool), 1))
    m_d2_3 = (D2 == 3) & (np.triu(np.ones((n, n), dtype=bool), 1))
    m_d2_4 = (D2 == 4) & (np.triu(np.ones((n, n), dtype=bool), 1))
    m_d2_5 = (D2 >= 5) & (np.triu(np.ones((n, n), dtype=bool), 1))

    r3d_feats: List[float] = []
    spec3d_feats: List[float] = []
    r3_shell3_val = 0.0

    for sig in SIGMAS_3D:
        W = np.exp(-(D3 * D3) / (2.0 * sig * sig))
        np.fill_diagonal(W, 0.0)
        deg = W.sum(axis=1)
        L = np.diag(deg) - W
        evals_L = np.linalg.eigvalsh(L)
        Lp = np.linalg.pinv(L)
        dLp = np.diag(Lp)
        R3 = dLp[:, None] + dLp[None, :] - 2.0 * Lp
        r3_triu = R3[triu]

        if sig == 2.0 and m_d2_3.any():
            r3_shell3_val = float(R3[m_d2_3].mean())

        r3d_feats.extend(
            [
                float(r3_triu.mean()),
                float(r3_triu.std()),
                float(np.percentile(r3_triu, 25)),
                float(np.percentile(r3_triu, 75)),
                float(r3_triu.max()),
            ]
        )
        for mask in (m_d2_2, m_d2_3, m_d2_4, m_d2_5):
            r3d_feats.extend(_shell_stats(R3, mask))

        # 3D Burg Graph Resolvent G_res = ((lam_max(W) + 1) I - W)^-1
        lam_w = float(np.linalg.eigvalsh(W).max())
        G_res = np.linalg.inv((lam_w + 1.0) * np.eye(n) - W)
        spec3d_feats.extend(
            [
                float(evals_L[1]) if n > 1 else 0.0,
                float(evals_L.mean()),
                float(evals_L.max()),
                float(np.diag(G_res).mean()),
                float(np.diag(G_res).std()),
            ]
        )
        for beta in HEAT_BETAS:
            spec3d_feats.append(float(np.exp(-beta * np.maximum(evals_L, 0.0)).mean()))
        for mask in (m_d2_3, m_d2_4, m_d2_5):
            spec3d_feats.extend(_shell_stats(G_res, mask))

    # 16-bin Debye scattering S(q) = sum_{i,j} Z_i Z_j sinc(q d_ij / pi) / (sum Z_i)^2
    Z_outer = np.outer(Z, Z)
    Z_sum2 = max(float(Z.sum()) ** 2, 1e-12)
    for q in DEBYE_QS:
        qr = q * D3
        sinc_mat = np.where(qr > 1e-12, np.sin(qr) / np.where(qr > 1e-12, qr, 1.0), 1.0)
        spec3d_feats.append(float(np.sum(Z_outer * sinc_mat) / Z_sum2))

    # Shape3D_Fold: inertia + Rg + 2D-shell 3D distances & contraction ratios
    pos_c = pos - pos.mean(axis=0, keepdims=True)
    cov = (pos_c.T @ pos_c) / float(n)
    ev = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))
    rg2 = float(ev.sum())
    rg = math.sqrt(max(rg2, 0.0))
    asph = float((ev[2] - 0.5 * (ev[0] + ev[1])) / max(rg2, 1e-12))
    acyl = float((ev[1] - ev[0]) / max(rg2, 1e-12))
    shape_feats: List[float] = [
        rg,
        float(math.sqrt(ev[0])),
        float(math.sqrt(ev[1])),
        float(math.sqrt(ev[2])),
        float(ev[2] / max(rg2, 1e-12)),
        asph,
        acyl,
    ]
    ratio = np.where(D2 > 0.0, D3 / np.where(D2 > 0.0, D2, 1.0), 0.0)
    for mask in (m_d2_3, m_d2_4, m_d2_5):
        shape_feats.extend(_shell_stats(D3, mask))
        shape_feats.extend(_shell_stats(ratio, mask))

    # Chiral3D_Clifford: 2D-bond Burg resolvent potential x 3D Clifford grade-3 oriented determinant
    # Strictly signed, S_4 permutation-invariant, SE(3)-invariant, reflection-odd, zero on achiral centers!
    A_bond = np.zeros((n_h, n_h), dtype=np.float64)
    for b in m_h.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bo = float(b.GetBondTypeAsDouble())
        A_bond[i, j] = bo
        A_bond[j, i] = bo
    lam_max_A = float(np.linalg.eigvalsh(A_bond).max())
    tet_atoms = []
    for a in m_h.GetAtoms():
        nbrs = [nb.GetIdx() for nb in a.GetNeighbors()]
        if len(nbrs) == 4:
            i = a.GetIdx()
            u = pos_h[nbrs] - pos_h[i]
            u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
            # Explicit 3x3 scalar triple product for bit-exact reflection oddness under (x,y,z)->(-x,y,z)
            e0 = u[0] - u[3]
            e1 = u[1] - u[3]
            e2 = u[2] - u[3]
            vol = float(np.dot(e0, np.cross(e1, e2)))
            tet_atoms.append((nbrs, vol))

    chiral_feats: List[float] = []
    pot_specs = [(ts, Z_h) for ts in CHIRAL_TAU_SHIFTS] + [(ts, Z_h * Z_h) for ts in CHIRAL_TAU_Z2_SHIFTS]
    for ts, z_vec in pot_specs:
        tau = lam_max_A + ts
        phi = np.linalg.solve(tau * np.eye(n_h) - A_bond, z_vec)
        s_log4 = 0.0
        s_log6 = 0.0
        s_sign = 0.0
        for nbrs, vol in tet_atoms:
            p0, p1, p2, p3 = phi[nbrs[0]], phi[nbrs[1]], phi[nbrs[2]], phi[nbrs[3]]
            p_scale = max(abs(p0), abs(p1), abs(p2), abs(p3), 1e-12)
            min_gap = min(
                abs(p0 - p1), abs(p0 - p2), abs(p0 - p3),
                abs(p1 - p2), abs(p1 - p3), abs(p2 - p3),
            )
            if min_gap <= 1e-12 * p_scale:
                continue
            vand = (p0 - p1) * (p0 - p2) * (p0 - p3) * (p1 - p2) * (p1 - p3) * (p2 - p3)
            val = vand * vol
            sgn = 1.0 if val > 0.0 else (-1.0 if val < 0.0 else 0.0)
            s_log4 += sgn * math.log1p(abs(val) * 1e4)
            s_log6 += sgn * math.log1p(abs(val) * 1e6)
            s_sign += sgn
        chiral_feats.extend([s_log4, s_log6, s_sign])

    # Local projected substituent-angle ceiling for alkenes (strictly stereo-flag-blind!)
    # Identifies unique acyclic CH=CH double bond from stereo-stripped graph and projects heavy
    # substituents perpendicular to the C=C axis: cos(theta) = -1 (trans) vs +1 (cis); return -cos
    # so trans > cis. Returns 0.0 for non-alkene molecules (e.g., Cohort B rings, Cohort C).
    local_angle = 0.0
    ch_ch_bonds = []
    for b in m_h.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 6:
                h1 = sum(1 for nb in a1.GetNeighbors() if nb.GetAtomicNum() == 1)
                h2 = sum(1 for nb in a2.GetNeighbors() if nb.GetAtomicNum() == 1)
                hv1 = [nb.GetIdx() for nb in a1.GetNeighbors() if nb.GetAtomicNum() > 1 and nb.GetIdx() != a2.GetIdx()]
                hv2 = [nb.GetIdx() for nb in a2.GetNeighbors() if nb.GetAtomicNum() > 1 and nb.GetIdx() != a1.GetIdx()]
                if h1 == 1 and h2 == 1 and len(hv1) == 1 and len(hv2) == 1:
                    ch_ch_bonds.append((a1.GetIdx(), a2.GetIdx(), hv1[0], hv2[0]))
    if len(ch_ch_bonds) == 1:
        i1, i2, s1, s2 = ch_ch_bonds[0]
        axis = pos_h[i2] - pos_h[i1]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        v1 = pos_h[s1] - pos_h[i1]
        v2 = pos_h[s2] - pos_h[i2]
        v1p = v1 - float(np.dot(v1, axis)) * axis
        v2p = v2 - float(np.dot(v2, axis)) * axis
        n1, n2 = float(np.linalg.norm(v1p)), float(np.linalg.norm(v2p))
        if n1 > 1e-8 and n2 > 1e-8:
            local_angle = -float(np.dot(v1p, v2p) / (n1 * n2))  # +1 for trans, -1 for cis

    return {
        "R3D_EffRes": np.array(r3d_feats, dtype=np.float64),
        "Spec3D_BurgHeat": np.array(spec3d_feats, dtype=np.float64),
        "Shape3D_Fold": np.array(shape_feats, dtype=np.float64),
        "Chiral3D_Clifford": np.array(chiral_feats, dtype=np.float64),
        "Rg_only": np.array([rg], dtype=np.float64),
        "R3_shell3_only": np.array([r3_shell3_val], dtype=np.float64),
        "local_angle_ceiling": np.array([local_angle], dtype=np.float64),
    }


def extract_molecule_averaged_features(
    mol_h: Chem.Mol,
    conf_ids: Sequence[int],
) -> Dict[str, np.ndarray]:
    """Arithmetic average of stereo-flag-blind features across converged conformers + 2D blind controls."""
    if not conf_ids:
        raise ValueError("conf_ids must be non-empty")
    per_conf = [extract_conformer_3d_features(mol_h, cid) for cid in conf_ids]
    out: Dict[str, np.ndarray] = {}
    for k in per_conf[0]:
        out[k] = np.mean([d[k] for d in per_conf], axis=0)
    m_nh = Chem.RemoveHs(mol_h)
    ap, tt, ph, mo = extract_blind_2d(m_nh)
    out["Blind_2D_ap"] = ap
    out["Blind_2D_tt"] = tt
    out["Blind_2D_ph"] = ph
    out["Blind_2D_mo"] = mo
    out["desc_15d"] = extract_desc_15d(m_nh)
    return out


# ---------------------------------------------------------------------------
# Inter-molecular kernels (anchor-standardized, unit-diagonal, PSD-preserving)
# ---------------------------------------------------------------------------

def _tanimoto_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    dot = (A.astype(np.float64) @ B.astype(np.float64).T)
    na = A.astype(np.float64).sum(axis=1, keepdims=True)
    nb = B.astype(np.float64).sum(axis=1, keepdims=True).T
    denom = na + nb - dot
    return np.where(denom > 1e-12, dot / np.where(denom > 1e-12, denom, 1.0), 1.0)


def _rbf_kernel(X: np.ndarray, Y: np.ndarray, scale: float) -> np.ndarray:
    x2 = np.sum(X * X, axis=1, keepdims=True)
    y2 = np.sum(Y * Y, axis=1, keepdims=True).T
    d2 = np.maximum(x2 + y2 - 2.0 * (X @ Y.T), 0.0)
    return np.exp(-d2 / max(scale, 1e-12))


def standardize_channel_from_anchors(
    anchor_X: np.ndarray,
    *other_Xs: np.ndarray,
    signed_zero_center: bool = False,
) -> Tuple[np.ndarray, ...]:
    """Fit channel mean/std strictly on anchors (for signed chiral channels, preserve 0 origin!)."""
    if signed_zero_center:
        mu = np.zeros((1, anchor_X.shape[1]), dtype=np.float64)
        rms = np.sqrt(np.mean(anchor_X * anchor_X, axis=0, keepdims=True))
        sd = np.where(rms > 1e-12, rms, 1.0)
    else:
        mu = anchor_X.mean(axis=0, keepdims=True)
        sd = anchor_X.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
    res = [(anchor_X - mu) / sd]
    for X in other_Xs:
        res.append((X - mu) / sd)
    return tuple(res)


def build_channel_kernels(
    anchor: Dict[str, np.ndarray],
    query: Dict[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build exact 5 unit-diagonal PSD channel kernels (K_AA, K_QA) standardized strictly on anchors."""
    K_aa = build_cross_channel_kernels(anchor, anchor, anchor, symmetrize=True)
    K_qa = build_cross_channel_kernels(anchor, query, anchor, symmetrize=False)
    return K_aa, K_qa


def build_cross_channel_kernels(
    anchor_ref: Dict[str, np.ndarray],
    left: Dict[str, np.ndarray],
    right: Dict[str, np.ndarray],
    symmetrize: bool = False,
) -> Dict[str, np.ndarray]:
    """Build all 5 unit-diagonal PSD channel kernels K(left, right) standardized strictly on anchor_ref."""
    _, ph_l, ph_r = standardize_channel_from_anchors(
        anchor_ref["Blind_2D_ph"], left["Blind_2D_ph"], right["Blind_2D_ph"]
    )
    _, mo_l, mo_r = standardize_channel_from_anchors(
        anchor_ref["Blind_2D_mo"], left["Blind_2D_mo"], right["Blind_2D_mo"]
    )
    s_ph = 2.0 * ph_l.shape[1]
    s_mo = 2.0 * mo_l.shape[1]
    out: Dict[str, np.ndarray] = {}
    out["Blind_2D"] = (
        0.40 * _tanimoto_matrix(left["Blind_2D_ap"], right["Blind_2D_ap"])
        + 0.20 * _tanimoto_matrix(left["Blind_2D_tt"], right["Blind_2D_tt"])
        + 0.20 * _rbf_kernel(ph_l, ph_r, s_ph)
        + 0.20 * _rbf_kernel(mo_l, mo_r, s_mo)
    )
    for cname in ("R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold"):
        _, Xl, Xr = standardize_channel_from_anchors(
            anchor_ref[cname], left[cname], right[cname], signed_zero_center=False
        )
        sc = 2.0 * Xl.shape[1]
        out[cname] = _rbf_kernel(Xl, Xr, sc)

    _, Xl_c, Xr_c = standardize_channel_from_anchors(
        anchor_ref["Chiral3D_Clifford"],
        left["Chiral3D_Clifford"],
        right["Chiral3D_Clifford"],
        signed_zero_center=True,
    )
    sc_c = 2.0 * Xl_c.shape[1]

    def _lift_sphere(X: np.ndarray) -> np.ndarray:
        D = float(X.shape[1])
        Xs = X / math.sqrt(max(D, 1.0))
        ones = np.ones((X.shape[0], 1), dtype=np.float64)
        U = np.hstack([Xs, ones])
        U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        return U

    Ul_c, Ur_c = _lift_sphere(Xl_c), _lift_sphere(Xr_c)
    out["Chiral3D_Clifford"] = 0.5 * _rbf_kernel(Xl_c, Xr_c, sc_c) + 0.5 * (Ul_c @ Ur_c.T)
    if symmetrize:
        for cname in CHANNEL_NAMES:
            out[cname] = 0.5 * (out[cname] + out[cname].T)
    return out


def combine_channel_kernels(
    K_dict: Dict[str, np.ndarray],
    weights: Dict[str, float],
) -> np.ndarray:
    out = None
    for cname, w in weights.items():
        if w == 0.0:
            continue
        term = float(w) * K_dict[cname]
        out = term if out is None else out + term
    assert out is not None
    return out


# ---------------------------------------------------------------------------
# Exact Spectral Theory <-> Coherence Capital Embeddings (Zero Anchor Drift)
# ---------------------------------------------------------------------------

def solve_burg_tau(evals: np.ndarray, alpha: float = BURG_ALPHA) -> float:
    """Solve sum_j alpha / (tau - lam_j) = N uniquely for tau > max(evals)."""
    n = float(len(evals))
    lam_max = float(evals.max())
    lo = lam_max + alpha / n
    hi = lam_max + alpha
    while float(np.sum(alpha / (hi - evals))) > n:
        hi = lam_max + 2.0 * (hi - lam_max)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(np.sum(alpha / (mid - evals))) > n:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_burg_resolvent_anchors(
    K_AA: np.ndarray,
    alpha: float = BURG_ALPHA,
) -> Dict[str, np.ndarray | float]:
    """Exact full-rank Burg Log-Det anchor Gram G_A = alpha * (tau I - K_A)^-1 = X X^T.

    Operates on symmetric normalized anchor coupling K_norm = D^{-1/2} K_AA D^{-1/2}
    (matching SpectralLoheNystromDuality.lean Thms 3.6-3.8 & M2D spectral controls).
    """
    n = K_AA.shape[0]
    K_sym = 0.5 * (K_AA + K_AA.T)
    d = np.maximum(K_sym.sum(axis=1), 1e-12)
    inv_sqrt_d = 1.0 / np.sqrt(d)
    K_norm = (K_sym * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    K_norm = 0.5 * (K_norm + K_norm.T)

    evals, evecs = eigh(K_norm)
    tau = solve_burg_tau(evals, alpha=alpha)
    sigma = alpha / (tau - evals)  # strictly positive! sum(sigma) = n
    # Exact factorization G_A = X X^T where X = evecs * sqrt(sigma)
    X = evecs * np.sqrt(sigma)[None, :]
    # Exact participation ratio PR(G_A) = (sum sigma)^2 / sum(sigma^2)
    pr = float((n * n) / max(float(np.sum(sigma * sigma)), 1e-12))
    return {
        "X": X,
        "evals": evals,
        "evecs": evecs,
        "sigma": sigma,
        "tau": float(tau),
        "alpha": float(alpha),
        "inv_sqrt_d": inv_sqrt_d,
        "n_anchor": int(n),
        "pr": pr,
        "min_sigma": float(sigma.min()),
        "cond2": float(sigma.max() / max(float(sigma.min()), 1e-30)),
    }


def insert_queries_conditional_burg(
    K_QA: np.ndarray,
    anchor_state: Dict[str, np.ndarray | float],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact derived conditional zero-drift Burg insertion (Stereo3DSpectral.lean Thm 3.1).

    For each query coupling vector k = d_q^{-1/2} K_{q,A} D_A^{-1/2}:
      a = k^T G_A k = ||X^T k||^2,
      t = 2 / (alpha + sqrt(alpha^2 + 4 a)),
      z_q = t X^T k,   1 - ||z_q||^2 = alpha * t > 0.
    Returns ONLY shared anchor-span coordinates z_q (zero anchor drift!).
    """
    X = anchor_state["X"]  # (N_A, N_A)
    inv_sqrt_d = anchor_state["inv_sqrt_d"]
    alpha = float(anchor_state["alpha"])
    dq = np.maximum(K_QA.sum(axis=1, keepdims=True), 1e-12)
    k_mat = (K_QA / np.sqrt(dq)) * inv_sqrt_d[None, :]  # (N_Q, N_A)
    # X^T k for all queries: (N_Q, N_A)
    Xt_k = k_mat @ X
    a = np.sum(Xt_k * Xt_k, axis=1)
    t = 2.0 / (alpha + np.sqrt(alpha * alpha + 4.0 * a))
    Z_q = Xt_k * t[:, None]
    schur = 1.0 - np.sum(Z_q * Z_q, axis=1)
    max_schur_err = float(np.max(np.abs(schur - alpha * t)))
    diag = {
        "min_schur": float(schur.min()),
        "max_schur_err": max_schur_err,
        "mean_z_norm": float(np.mean(np.linalg.norm(Z_q, axis=1))),
    }
    return Z_q, diag


def fit_cc_phalf_and_insert(
    K_AA: np.ndarray,
    K_QA: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact positive-spectral p=1/2 Coherence Capital fixed point G_{1/2} = (N / Tr(K_+)) K_+."""
    n = K_AA.shape[0]
    K_sym = 0.5 * (K_AA + K_AA.T)
    d = np.maximum(K_sym.sum(axis=1), 1e-12)
    inv_sqrt_d = 1.0 / np.sqrt(d)
    K_norm = (K_sym * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    K_norm = 0.5 * (K_norm + K_norm.T)

    evals, evecs = eigh(K_norm)
    pos = evals > 1e-12
    lam_pos = evals[pos]
    V_pos = evecs[:, pos]
    tr_pos = max(float(lam_pos.sum()), 1e-12)
    scale = math.sqrt(float(n) / tr_pos)
    # Exact Nyström extension of G_{1/2} = (N / tr_pos) V_pos diag(lam_pos) V_pos^T:
    # For anchor i: z_i = scale * sqrt(lam_pos) * V_pos[i]; for query k: z_q = scale * (k @ V_pos) / sqrt(lam_pos)
    dq = np.maximum(K_QA.sum(axis=1, keepdims=True), 1e-12)
    k_mat = (K_QA / np.sqrt(dq)) * inv_sqrt_d[None, :]
    Z_q = (k_mat @ V_pos) * (scale / np.sqrt(lam_pos))[None, :]
    pr = float((tr_pos * tr_pos) / max(float(np.sum(lam_pos * lam_pos)), 1e-12))

    # Finite-width (D = STATIC_WIDTH) spherical Coherence Capital diagnostic
    d_fin = min(STATIC_WIDTH, int(pos.sum()))
    lam_top = lam_pos[-d_fin:]
    V_top = V_pos[:, -d_fin:]
    Z_fin = V_top * np.sqrt(lam_top)[None, :]
    Z_fin_sph = Z_fin / np.maximum(np.linalg.norm(Z_fin, axis=1, keepdims=True), 1e-12)
    svals_fin = np.linalg.svd(Z_fin_sph, compute_uv=False)
    fin_rank = int(np.sum(svals_fin > 1e-10))
    G_fin_small = Z_fin_sph.T @ Z_fin_sph
    fin_pr = float((n * n) / max(float(np.sum(G_fin_small * G_fin_small)), 1e-12))
    fin_energy_ret = float(np.sum(lam_top) / tr_pos)
    # Correlation between exact G_{1/2} and finite-width spherical Gram on deterministic anchor subset (<= 400)
    sub_n = min(n, 400)
    idx_sub = np.linspace(0, n - 1, sub_n, dtype=np.int64)
    Z_exact_sub = (V_pos[idx_sub] * (scale * np.sqrt(lam_pos))[None, :])
    G_ex_sub = Z_exact_sub @ Z_exact_sub.T
    G_sp_sub = Z_fin_sph[idx_sub] @ Z_fin_sph[idx_sub].T
    tri = np.triu_indices(sub_n, 1)
    gx, gs = G_ex_sub[tri], G_sp_sub[tri]
    fin_gram_corr = float(np.corrcoef(gx, gs)[0, 1]) if float(np.std(gx)) > 1e-12 and float(np.std(gs)) > 1e-12 else 0.0

    return Z_q, {
        "n_pos_modes": int(pos.sum()),
        "tr_pos": tr_pos,
        "pr": pr,
        "finite256_width": int(d_fin),
        "finite256_rank": fin_rank,
        "finite256_pr": fin_pr,
        "finite256_energy_retained": fin_energy_ret,
        "finite256_gram_corr": fin_gram_corr,
    }


def fit_static_eigh_and_insert(
    K_AA: np.ndarray,
    K_QA: np.ndarray,
    width: int = STATIC_WIDTH,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """True end-to-end static (dK/dt = 0) top-D spectral coordinates + zero-CLR insertion."""
    n = K_AA.shape[0]
    w_eff = min(width, n)
    K_sym = 0.5 * (K_AA + K_AA.T)
    d = np.maximum(K_sym.sum(axis=1), 1e-12)
    inv_sqrt_d = 1.0 / np.sqrt(d)
    K_norm = (K_sym * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    K_norm = 0.5 * (K_norm + K_norm.T)

    evals, evecs = eigh(K_norm, subset_by_index=[n - w_eff, n - 1])
    Z_a = evecs[:, ::-1].copy()
    Z_a /= np.maximum(np.linalg.norm(Z_a, axis=1, keepdims=True), 1e-12)

    # Pure static zero-CLR query insertion (weighted anchor average normalized to S^{D-1})
    dq = np.maximum(K_QA.sum(axis=1, keepdims=True), 1e-12)
    k_mat = (K_QA / np.sqrt(dq)) * inv_sqrt_d[None, :]
    Z_q = k_mat @ Z_a
    Z_q /= np.maximum(np.linalg.norm(Z_q, axis=1, keepdims=True), 1e-12)
    G_a = Z_a.T @ Z_a
    pr = float((n * n) / max(float(np.sum(G_a * G_a)), 1e-12))
    return Z_q, {"width": int(w_eff), "pr": pr, "min_top_eval": float(evals.min())}


# ---------------------------------------------------------------------------
# Balanced Midpoint-Penalized Binary Calibration (Astra Stage-1 Sec. 1)
# ---------------------------------------------------------------------------

def _normalize_feature_scale(Z_cal: np.ndarray, *Z_others: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Common mean-square feature normalization across arms, fitted strictly on calibration."""
    mu = Z_cal.mean(axis=0, keepdims=True)
    Zc = Z_cal - mu
    ms = float(np.mean(np.sum(Zc * Zc, axis=1)))
    scale = math.sqrt(max(ms, 1e-12))
    return tuple(Z / scale for Z in (Z_cal, *Z_others))


def fit_balanced_binary_ridge(
    Z_pos_cal: np.ndarray,
    Z_neg_cal: np.ndarray,
    lam: float = LAM_RIDGE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact balanced midpoint-penalized ridge:
        min_w (1/n) sum_i [(w^T d_i - 1)^2 + (w^T (m_i - mu))^2] + lam ||w||^2
    Equivalent to balanced individual-molecule ridge with calibrated intercept mu!
    Returns (w, mu). If calibration signal is identically zero, returns zeros.
    """
    n = Z_pos_cal.shape[0]
    D = Z_pos_cal.shape[1]
    d = 0.5 * (Z_pos_cal - Z_neg_cal)
    m = 0.5 * (Z_pos_cal + Z_neg_cal)
    mu = m.mean(axis=0)
    mc = m - mu[None, :]

    if float(np.max(np.abs(d))) < 1e-14:
        return np.zeros(D, dtype=np.float64), mu

    # Dual Woodbury / primal switch for exact O(min(n, D)^3) speed and accuracy
    X = np.vstack([d, mc])  # (2n, D)
    y = np.concatenate([np.ones(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
    # Objective: (1/n) ||X w - y||^2 + lam ||w||^2  =>  (X^T X + n*lam I) w = X^T y
    reg = float(n) * float(lam)
    if D <= 2 * n:
        A = X.T @ X + reg * np.eye(D)
        c_fac = cho_factor(A)
        w = cho_solve(c_fac, X.T @ y)
    else:
        K = X @ X.T + reg * np.eye(2 * n)
        c_fac = cho_factor(K)
        alpha = cho_solve(c_fac, y)
        w = X.T @ alpha
    return w, mu


def calibrate_and_score_binary(
    Z_pos_cal: np.ndarray,
    Z_neg_cal: np.ndarray,
    cal_groups: Sequence[int],
    query_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    lam: float = LAM_RIDGE,
    n_perm: int = 0,
    perm_seed: int = 20261222,
    perm_signs: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Fit balanced midpoint-penalized ridge + calibration-only grouped OOF RMS scale c,
    then independently score all query sets (ZERO test centering or test partner leakage!).

    Optionally evaluates `n_perm` calibration-pair Rademacher sign-flip permutations cleanly.
    """
    # Common mean-square scale strictly from calibration
    Z_cal_all = np.vstack([Z_pos_cal, Z_neg_cal])
    mu_raw = Z_cal_all.mean(axis=0, keepdims=True)
    ms_raw = float(np.mean(np.sum((Z_cal_all - mu_raw) ** 2, axis=1)))
    feat_scale = math.sqrt(max(ms_raw, 1e-12))

    Zp = Z_pos_cal / feat_scale
    Zn = Z_neg_cal / feat_scale
    n = Zp.shape[0]
    d_cal = 0.5 * (Zp - Zn)

    # Exact zero-signal short-circuit (e.g. Blind_2D on stereoisomers!)
    if float(np.max(np.abs(d_cal))) < 1e-12:
        out_q = {}
        for qname, (Qp, Qn) in query_sets.items():
            nq = Qp.shape[0]
            out_q[qname] = {
                "s_pos": np.zeros(nq, dtype=np.float64),
                "s_neg": np.zeros(nq, dtype=np.float64),
                "a_pos": np.zeros(nq, dtype=np.float64),
                "a_neg": np.zeros(nq, dtype=np.float64),
                "idx_pos": np.full(nq, DOSE_GRID_N // 2, dtype=np.int32),
                "idx_neg": np.full(nq, DOSE_GRID_N // 2, dtype=np.int32),
            }
        res = {
            "zero_signal": True,
            "oof_rms_c": 0.0,
            "feat_scale": feat_scale,
            "queries": out_q,
        }
        if n_perm > 0 or perm_signs is not None:
            m_p = perm_signs.shape[0] if perm_signs is not None else n_perm
            res["perm_idx"] = {
                qname: (
                    np.full((m_p, Qp.shape[0]), DOSE_GRID_N // 2, dtype=np.int32),
                    np.full((m_p, Qp.shape[0]), DOSE_GRID_N // 2, dtype=np.int32),
                )
                for qname, (Qp, Qn) in query_sets.items()
            }
        return res

    # Strictly fold-isolated grouped 5-fold OOF RMS scale c (recomputing feat_scale inside each training fold!)
    uniq_g = sorted(set(cal_groups))
    n_folds = min(5, len(uniq_g))
    g_to_fold = {g: idx % n_folds for idx, g in enumerate(uniq_g)}
    folds = np.array([g_to_fold[g] for g in cal_groups], dtype=np.int32)
    oof_scores = np.empty(2 * n, dtype=np.float64)
    fold_scales = np.empty(n_folds, dtype=np.float64)
    for f in range(n_folds):
        va = folds == f
        tr = ~va
        Z_tr_raw = np.vstack([Z_pos_cal[tr], Z_neg_cal[tr]])
        mu_tr_raw = Z_tr_raw.mean(axis=0, keepdims=True)
        ms_tr_raw = float(np.mean(np.sum((Z_tr_raw - mu_tr_raw) ** 2, axis=1)))
        sc_f = math.sqrt(max(ms_tr_raw, 1e-12))
        fold_scales[f] = sc_f
        Zp_tr_f = Z_pos_cal[tr] / sc_f
        Zn_tr_f = Z_neg_cal[tr] / sc_f
        wf, muf = fit_balanced_binary_ridge(Zp_tr_f, Zn_tr_f, lam=lam)
        oof_scores[np.where(va)[0]] = (Z_pos_cal[va] / sc_f - muf[None, :]) @ wf
        oof_scores[n + np.where(va)[0]] = (Z_neg_cal[va] / sc_f - muf[None, :]) @ wf
    c_rms = float(np.sqrt(np.mean(oof_scores * oof_scores)))
    if c_rms < 1e-12:
        c_rms = 1.0

    w, mu = fit_balanced_binary_ridge(Zp, Zn, lam=lam)

    def _quantize(a: np.ndarray) -> np.ndarray:
        clipped = np.clip(a, DOSE_MIN, DOSE_MAX)
        idx = np.rint((clipped - DOSE_MIN) / DOSE_STEP).astype(np.int32)
        return np.clip(idx, 0, DOSE_GRID_N - 1)

    out_q = {}
    for qname, (Qp_raw, Qn_raw) in query_sets.items():
        Qp = Qp_raw / feat_scale
        Qn = Qn_raw / feat_scale
        sp = (Qp - mu[None, :]) @ w
        sn = (Qn - mu[None, :]) @ w
        ap = np.clip(sp / c_rms, DOSE_MIN, DOSE_MAX)
        an = np.clip(sn / c_rms, DOSE_MIN, DOSE_MAX)
        out_q[qname] = {
            "s_pos": sp,
            "s_neg": sn,
            "a_pos": ap,
            "a_neg": an,
            "idx_pos": _quantize(ap),
            "idx_neg": _quantize(an),
        }

    res: Dict[str, object] = {
        "zero_signal": False,
        "oof_rms_c": c_rms,
        "feat_scale": feat_scale,
        "w_norm": float(np.linalg.norm(w)),
        "queries": out_q,
    }

    # Exact fast 9,999 calibration-pair Rademacher sign-flip permutations!
    # Notice: flipping pair i swaps (Z_pos_i, Z_neg_i) -> d_i flips to s_i d_i while m_i is INVARIANT!
    # Therefore X^T X = sum(d_i d_i^T + mc_i mc_i^T) is 100% INVARIANT across ALL permutations!!
    # Only the right-hand side b(pi) = sum_i pi_i d_i changes linearly in pi!!
    # And the OOF RMS scale c(pi) uses the exact same invariant 5-fold Gram matrices!!
    if perm_signs is not None or n_perm > 0:
        if perm_signs is None:
            rng = np.random.default_rng(perm_seed)
            perm_signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
        S_perm = perm_signs.astype(np.float64)  # (P, n)
        P_cnt = S_perm.shape[0]
        m_cal = 0.5 * (Zp + Zn)
        mc_cal = m_cal - mu[None, :]
        X_full = np.vstack([d_cal, mc_cal])
        reg = float(n) * float(lam)
        D = Zp.shape[1]

        # Precompute exact projection matrix M_full such that w(pi) = M_full @ pi (D x n)!
        if D <= 2 * n:
            A_full = X_full.T @ X_full + reg * np.eye(D)
            M_full = cho_solve(cho_factor(A_full), d_cal.T)  # (D, n)
        else:
            K_full = X_full @ X_full.T + reg * np.eye(2 * n)
            alpha_basis = cho_solve(cho_factor(K_full), np.vstack([np.eye(n), np.zeros((n, n))]))
            M_full = X_full.T @ alpha_basis  # (D, n)

        # Precompute exact fold-isolated 5-fold OOF score maps (fold_scales[f] is invariant to pair sign flips!)
        oof_pos_mat = np.zeros((n, n), dtype=np.float64)
        oof_neg_mat = np.zeros((n, n), dtype=np.float64)
        for f in range(n_folds):
            va = folds == f
            tr = ~va
            tr_idx = np.where(tr)[0]
            va_idx = np.where(va)[0]
            ntr = len(tr_idx)
            sc_f = fold_scales[f]
            Zp_f = Z_pos_cal / sc_f
            Zn_f = Z_neg_cal / sc_f
            m_f = 0.5 * (Zp_f + Zn_f)
            d_f = 0.5 * (Zp_f - Zn_f)
            mu_f = m_f[tr].mean(axis=0)
            mc_tr = m_f[tr] - mu_f[None, :]
            d_tr = d_f[tr]
            Xf = np.vstack([d_tr, mc_tr])
            reg_f = float(ntr) * float(lam)
            if D <= 2 * ntr:
                Mf = cho_solve(cho_factor(Xf.T @ Xf + reg_f * np.eye(D)), d_tr.T)  # (D, ntr)
            else:
                Kf = Xf @ Xf.T + reg_f * np.eye(2 * ntr)
                af = cho_solve(cho_factor(Kf), np.vstack([np.eye(ntr), np.zeros((ntr, ntr))]))
                Mf = Xf.T @ af
            oof_pos_mat[np.ix_(va_idx, tr_idx)] = (Zp_f[va] - mu_f[None, :]) @ Mf
            oof_neg_mat[np.ix_(va_idx, tr_idx)] = (Zn_f[va] - mu_f[None, :]) @ Mf

        # Vectorized across all P permutations: (P, n)
        oof_p = S_perm @ oof_pos_mat.T
        oof_n = S_perm @ oof_neg_mat.T
        c_perm = np.sqrt(0.5 * (np.mean(oof_p * oof_p, axis=1) + np.mean(oof_n * oof_n, axis=1)))
        c_perm = np.where(c_perm > 1e-12, c_perm, 1.0)  # (P,)

        perm_idx = {}
        perm_scores_mol = {}
        perm_scores_mol_raw = {}
        for qname, (Qp_raw, Qn_raw) in query_sets.items():
            Qp = Qp_raw / feat_scale
            Qn = Qn_raw / feat_scale
            # Query map: (nq, n) = (Q - mu) @ M_full
            Qp_M = (Qp - mu[None, :]) @ M_full
            Qn_M = (Qn - mu[None, :]) @ M_full
            sp_raw = S_perm @ Qp_M.T
            sn_raw = S_perm @ Qn_M.T
            sp_perm = sp_raw / c_perm[:, None]
            sn_perm = sn_raw / c_perm[:, None]
            perm_idx[qname] = (_quantize(sp_perm), _quantize(sn_perm))
            perm_scores_mol[qname] = (sp_perm, sn_perm)
            perm_scores_mol_raw[qname] = (sp_raw, sn_raw)
        res["perm_idx"] = perm_idx
        res["perm_scores_mol"] = perm_scores_mol
        res["perm_scores_mol_raw"] = perm_scores_mol_raw
    return res


# ---------------------------------------------------------------------------
# Grouped Deleted-Component PRESS + Burg Richness Living Cavity (G6, Thms 4.1-4.2)
# ---------------------------------------------------------------------------

def _group_index_list(groups: Sequence[int]) -> List[np.ndarray]:
    uniq = sorted(set(groups))
    g_arr = np.asarray(groups)
    return [np.where(g_arr == g)[0] for g in uniq]


def grouped_press_and_grad(
    K_list: Sequence[np.ndarray],
    p: np.ndarray,
    y: np.ndarray,
    group_indices: Sequence[np.ndarray],
    lam: float = LAM_RIDGE,
    eta_richness: Optional[float] = None,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Compute exact normalized equal-component grouped deleted PRESS and gradient wrt p:

        M(p) = sum_c p_c K_c + lam I
        P = M^{-1} - (1^T M^{-1} 1)^{-1} (M^{-1} 1)(M^{-1} 1)^T
        e_C = P_{CC}^{-1} (P y)_C     (exact refitted-intercept deleted-component residual!)
        PRESS_group(p) = (1 / G) sum_C (1 / |C|) ||e_C||^2 / Var(y)
        E_reg(p) = -0.5 * PRESS_group(p) + eta * sum_c log(C * p_c)

    Returns (E_reg, press_norm, grad_E_wrt_p, P).
    """
    C_dim = len(K_list)
    n = y.shape[0]
    G = len(group_indices)
    if eta_richness is None:
        eta_richness = 1.0 / float(G)

    M = lam * np.eye(n, dtype=np.float64)
    for c in range(C_dim):
        M = M + float(p[c]) * K_list[c]
    M = 0.5 * (M + M.T)
    cf = cho_factor(M)
    Q = cho_solve(cf, np.eye(n, dtype=np.float64))
    q1 = Q.sum(axis=1)
    s1 = float(q1.sum())
    P = Q - np.outer(q1, q1) / s1
    P = 0.5 * (P + P.T)

    Py = P @ y
    y_var = max(float(np.mean((y - y.mean()) ** 2)), 1e-12)

    # Exact adjoint matrix A_adj such that d(PRESS_group)/dM = -P A_adj P  (via dP = -P dM P)!
    # Let f(P) = (1 / (G * y_var)) sum_C (1 / |C|) ||P_{CC}^{-1} (P y)_C||^2.
    # For each component C, let e_C = P_{CC}^{-1} (Py)_C, u_C = P_{CC}^{-1} e_C.
    # Then df_C = (2 / (G * y_var * |C|)) [ e_C^T d(Py)_C - e_C^T (dP_{CC}) e_C ... wait:
    # d(e_C) = P_{CC}^{-1} (dP y)_C - P_{CC}^{-1} (dP_{CC}) e_C
    # => e_C^T d(e_C) = u_C^T (dP y)_C - u_C^T (dP_{CC}) e_C
    # Embed u_C, e_C as n-vectors (zero outside C):
    # e_C^T d(e_C) = Tr(dP * (y u_C^T - e_C u_C^T))  [symmetrized!]
    # Since dP = -P dM P, d(PRESS)/dM_c = (2 / (G * y_var)) sum_C (1/|C|) *
    #   Tr( (-P K_c P) * (0.5*(y u_C^T + u_C y^T) - 0.5*(e_C u_C^T + u_C e_C^T)) )
    # Notice: let r_C = y - e_C (supported: y is full vector, e_C is embedded on C!):
    # Wait: Tr(dP * (y u_C^T - e_C u_C^T)) = u_C^T dP (y - e_C)!!
    # So d(PRESS_group)/dp_c = -(2 / (G * y_var)) sum_C (1/|C|) * (P u_C)^T K_c (P (y - e_C)) !!
    # Let's verify: (P u_C) and (P (y - e_C)) make this O(G * n^2) and 100% EXACT!!
    press_sum = 0.0
    grad_press = np.zeros(C_dim, dtype=np.float64)
    # Accumulate symmetric matrix S_adj = sum_C (1/|C|) * 0.5 * ((P u_C)(P (y - e_C))^T + sym)
    S_adj = np.zeros((n, n), dtype=np.float64)
    for idx in group_indices:
        k_sz = len(idx)
        P_cc = P[np.ix_(idx, idx)]
        # Regularize tiny numerical floor only if singular; in practice P_cc is strictly PD for G >= 2
        e_c = np.linalg.solve(P_cc, Py[idx])
        u_c = np.linalg.solve(P_cc, e_c)
        press_sum += float(np.dot(e_c, e_c)) / float(k_sz)

        u_full = np.zeros(n, dtype=np.float64)
        e_full = np.zeros(n, dtype=np.float64)
        u_full[idx] = u_c
        e_full[idx] = e_c
        Pu = P @ u_full
        Pr = Py - P @ e_full
        w_c = 1.0 / float(k_sz)
        S_adj += (0.5 * w_c) * (np.outer(Pu, Pr) + np.outer(Pr, Pu))

    scale = 1.0 / (float(G) * y_var)
    press_norm = press_sum * scale
    for c in range(C_dim):
        grad_press[c] = -2.0 * scale * float(np.sum(S_adj * K_list[c]))

    if float(eta_richness) > 0.0:
        p_safe = np.maximum(p, 1e-300)
        richness = float(eta_richness) * float(np.sum(np.log(float(C_dim) * p_safe)))
        grad_rich = float(eta_richness) / p_safe
    else:
        richness = 0.0
        grad_rich = np.zeros(C_dim, dtype=np.float64)
    E_reg = -0.5 * press_norm + richness
    grad_E = -0.5 * grad_press + grad_rich
    return E_reg, press_norm, grad_E, P


def _clr_mobility(p: np.ndarray) -> np.ndarray:
    x = float(len(p)) * np.maximum(p, 0.0)
    return np.asarray(i1e(x) / np.maximum(i0e(x), 1e-30), dtype=np.float64)


def _clr_rhs(
    K_list: Sequence[np.ndarray],
    p: np.ndarray,
    y: np.ndarray,
    group_indices: Sequence[np.ndarray],
    lam: float,
    eta_richness: float,
    frozen_grad: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float]:
    if frozen_grad is not None:
        g = frozen_grad
        E_reg = float(np.dot(frozen_grad, p))
        press = float("nan")
    else:
        E_reg, press, g, _ = grouped_press_and_grad(
            K_list, p, y, group_indices, lam=lam, eta_richness=eta_richness
        )
    M = _clr_mobility(p)
    g_bar = float(np.dot(M, g) / max(float(np.sum(M)), 1e-30))
    dp = M * (g - g_bar)
    return dp, E_reg, press


def integrate_living_richness_clr(
    K_list: Sequence[np.ndarray],
    y: np.ndarray,
    cal_groups: Sequence[int],
    lam: float = LAM_RIDGE,
    steps: int = ODE_STEPS,
    dt: float = ODE_DT,
    shadow_mode: bool = False,
    refine: bool = True,
) -> Dict[str, object]:
    """Integrate richness-regularized projected CLR flow with midpoint bisection & 2x refinement.

    Enforces exact matched integration horizon (T = steps * dt) and simplex conservation
    (<= 1e-12) on BOTH coarse and 2x-refined trajectories for both living and shadow modes.
    """
    C_dim = len(K_list)
    group_indices = _group_index_list(cal_groups)
    eta = 1.0 / float(len(group_indices))
    p0 = np.full(C_dim, 1.0 / float(C_dim), dtype=np.float64)

    E0_reg, press0, g0, _ = grouped_press_and_grad(K_list, p0, y, group_indices, lam=lam, eta_richness=eta)
    frozen_g = g0.copy() if shadow_mode else None
    E0 = float(np.dot(frozen_g, p0)) if shadow_mode else float(E0_reg)
    p_floor = 0.0 if shadow_mode else 1e-12

    def _run(n_steps: int, h_nom: float) -> Tuple[np.ndarray, float, float, bool, int, float, float, float]:
        p = p0.copy()
        E_cur = E0
        press_cur = press0
        bisects = 0
        min_p = float(p.min())
        max_cons_err = 0.0
        t_done = 0.0
        for _ in range(n_steps):
            rem = h_nom
            while rem > 1e-12:
                h = rem
                accepted = False
                for _b in range(MAX_BISECT + 1):
                    dp1, E_a, _ = _clr_rhs(K_list, p, y, group_indices, lam, eta, frozen_g)
                    p_mid = p + 0.5 * h * dp1
                    if float(p_mid.min()) < p_floor or (not shadow_mode and float(p_mid.min()) <= 0.0):
                        h *= 0.5
                        bisects += 1
                        continue
                    dp_mid, _, _ = _clr_rhs(K_list, p_mid, y, group_indices, lam, eta, frozen_g)
                    p_new = p + h * dp_mid
                    if float(p_new.min()) < p_floor or (not shadow_mode and float(p_new.min()) <= 0.0):
                        h *= 0.5
                        bisects += 1
                        continue
                    # Compare midpoint vs 2 half-steps for local truncation guard
                    p_h1 = p + 0.25 * h * dp1
                    if float(p_h1.min()) < p_floor or (not shadow_mode and float(p_h1.min()) <= 0.0):
                        h *= 0.5
                        bisects += 1
                        continue
                    dp_h1, _, _ = _clr_rhs(K_list, p_h1, y, group_indices, lam, eta, frozen_g)
                    p_half = p + 0.5 * h * dp_h1
                    if float(p_half.min()) < p_floor or (not shadow_mode and float(p_half.min()) <= 0.0):
                        h *= 0.5
                        bisects += 1
                        continue
                    dp_h2a, _, _ = _clr_rhs(K_list, p_half, y, group_indices, lam, eta, frozen_g)
                    p_h2m = p_half + 0.25 * h * dp_h2a
                    if float(p_h2m.min()) < p_floor or (not shadow_mode and float(p_h2m.min()) <= 0.0):
                        h *= 0.5
                        bisects += 1
                        continue
                    dp_h2m, _, _ = _clr_rhs(K_list, p_h2m, y, group_indices, lam, eta, frozen_g)
                    p_2 = p_half + 0.5 * h * dp_h2m
                    if float(p_2.min()) < p_floor or (not shadow_mode and float(p_2.min()) <= 0.0):
                        h *= 0.5
                        bisects += 1
                        continue
                    err = float(np.max(np.abs(p_new - p_2)))
                    if err > LOCAL_STEP_TOL and err > LOCAL_REL_TOL * max(float(np.max(np.abs(p_new - p))), 1e-12):
                        h *= 0.5
                        bisects += 1
                        continue
                    if shadow_mode:
                        E_new = float(np.dot(frozen_g, p_new))
                        if E_new < E_a - ASCENT_TOL:
                            h *= 0.5
                            bisects += 1
                            continue
                        press_new = press_cur
                    else:
                        E_new, press_new, _, _ = grouped_press_and_grad(K_list, p_new, y, group_indices, lam, eta)
                        if E_new < E_a - ASCENT_TOL:
                            h *= 0.5
                            bisects += 1
                            continue
                    p = p_new
                    E_cur = E_new
                    press_cur = press_new
                    min_p = min(min_p, float(p.min()))
                    max_cons_err = max(max_cons_err, abs(float(p.sum()) - 1.0))
                    rem -= h
                    t_done += h
                    accepted = True
                    break
                if not accepted:
                    return p, E_cur, press_cur, False, bisects, min_p, max_cons_err, t_done
        if shadow_mode:
            _, press_cur, _, _ = grouped_press_and_grad(K_list, p, y, group_indices, lam, eta_richness=0.0)
        return p, E_cur, press_cur, True, bisects, min_p, max_cons_err, t_done

    target_horizon = float(steps) * float(dt)
    p_end, E_end, press_end, ok1, bis1, min_p, max_cons, t_done = _run(steps, dt)
    ref_dx = float("nan")
    ref_dE = float("nan")
    max_cons_ref = float("nan")
    t_done_ref = float("nan")
    horizon_ok = ok1 and (abs(t_done - target_horizon) <= 1e-9)
    pos_ok = (min_p >= 0.0) if shadow_mode else (min_p > 0.0)
    certified = horizon_ok and (max_cons <= SIMPLEX_TOL) and pos_ok and (E_end >= E0 - ASCENT_TOL)
    if refine and ok1:
        p_ref, E_ref, _, ok2, _, min_p_ref, max_cons_ref, t_done_ref = _run(steps * 2, dt * 0.5)
        ref_dx = float(np.max(np.abs(p_end - p_ref)))
        ref_dE = abs(E_end - E_ref)
        pos_ref_ok = (min_p_ref >= 0.0) if shadow_mode else (min_p_ref > 0.0)
        certified = (
            certified
            and ok2
            and (abs(t_done_ref - target_horizon) <= 1e-9)
            and (max_cons_ref <= SIMPLEX_TOL)
            and pos_ref_ok
            and (ref_dx <= REFINE_DX_TOL)
            and (ref_dE <= REFINE_DE_TOL)
        )

    return {
        "p_start": p0.tolist(),
        "p_end": p_end.tolist(),
        "E_start": float(E0),
        "E_end": float(E_end),
        "press_start": float(press0),
        "press_end": float(press_end),
        "eta_richness": float(eta),
        "horizon_target": float(target_horizon),
        "horizon_completed": float(t_done),
        "horizon_completed_refine": float(t_done_ref) if math.isfinite(t_done_ref) else None,
        "certified": bool(certified),
        "refine_checked": bool(refine and ok1),
        "refine_dx_inf": float(ref_dx) if math.isfinite(ref_dx) else None,
        "refine_dE": float(ref_dE) if math.isfinite(ref_dE) else None,
        "min_p": float(min_p),
        "max_simplex_err": float(max_cons),
        "max_simplex_err_refine": float(max_cons_ref) if math.isfinite(max_cons_ref) else None,
        "bisections": int(bis1),
        "shadow_mode": bool(shadow_mode),
    }


def fit_gamma_matched_static(
    K_unif_cal: np.ndarray,
    y_cal: np.ndarray,
    cal_groups: Sequence[int],
    lam_grid: Sequence[float] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 5e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0),
) -> float:
    """Select optimal static ridge lambda minimizing exact grouped deleted-component PRESS on uniform K."""
    group_indices = _group_index_list(cal_groups)
    best_lam, best_press = float(lam_grid[0]), float("inf")
    p_one = np.array([1.0], dtype=np.float64)
    for lam in lam_grid:
        _, press, _, _ = grouped_press_and_grad([K_unif_cal], p_one, y_cal, group_indices, lam=float(lam), eta_richness=0.0)
        if press < best_press:
            best_press, best_lam = press, float(lam)
    return best_lam


def predict_kernel_ridge_with_intercept(
    K_cal_list: Sequence[np.ndarray],
    K_query_cal_list: Sequence[np.ndarray],
    p: Sequence[float],
    y_cal: np.ndarray,
    lam: float = LAM_RIDGE,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Exact kernel ridge predictor with refitted intercept matching `grouped_press_and_grad`.

    Solves:
      (K(p) + lam I) alpha + b 1 = y_cal,   1^T alpha = 0
      y_hat(query) = b + K_query_cal(p) @ alpha
    """
    n = y_cal.shape[0]
    K_cal = np.zeros((n, n), dtype=np.float64)
    K_qc = np.zeros((K_query_cal_list[0].shape[0], n), dtype=np.float64)
    for c, w in enumerate(p):
        wf = float(w)
        if wf != 0.0:
            K_cal += wf * K_cal_list[c]
            K_qc += wf * K_query_cal_list[c]
    M = 0.5 * (K_cal + K_cal.T) + float(lam) * np.eye(n, dtype=np.float64)
    cf = cho_factor(M)
    q1 = cho_solve(cf, np.ones(n, dtype=np.float64))
    qy = cho_solve(cf, y_cal.astype(np.float64))
    s1 = float(np.sum(q1))
    b = float(np.sum(qy) / s1)
    alpha = qy - b * q1
    y_hat = b + K_qc @ alpha
    return y_hat, b, alpha
