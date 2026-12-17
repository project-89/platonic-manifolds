"""M3D-16 Scale 1. Deterministic living 3D intra-molecular free-capital lattice."""

import json
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.spatial.distance import cdist
from scipy.special import i0e, i1e

from .adapter import (INPUTS, K_GRID, RESULTS, ROOT, FormFactors, debye_density,
                      digest, max_error, require)
from .coverage import _conformer, _splits, v1
from .pilot import check_legacy

# Locked physical integration constants (see LIVING3D_PROTOCOL.md §1)
R_MOL = 8.0
LAM = 0.25
ETA = 1.0
HORIZON = 8.0
STEPS = 48
REFINE_STEPS = 96
BOLTZ_CLIP = 3.0
QSHUF_SEED = 20261217

ARMS = (
    "live_3d",
    "frozen_3d",
    "gain_3d",
    "static_k0_3d",
    "live_2d_topo",
    "live_3d_noq_init",
    "live_3d_qshuf",
    "uniform_3d",
)

# 16-point Gauss-Legendre quadrature on [0, 1] for exact free-capital cost V_r(k)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_GL_X = 0.5 * (_GL_X + 1.0)
_GL_W = 0.5 * _GL_W


def bond_order_matrix(mh):
    """Symmetric covalent bond-order matrix b_ij in {0, 1, 1.5, 2, 3}."""
    n = mh.GetNumAtoms()
    bo = np.zeros((n, n), dtype=np.float64)
    for bond in mh.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        val = float(bond.GetBondTypeAsDouble())
        bo[i, j] = bo[j, i] = val
    return bo


def nonbonded_scale(hops):
    """MMFF94s-consistent nonbonded scaling: 0 for 1-2/1-3, 0.75 for 1-4, 1.0 for >=1-5."""
    s = np.where(hops >= 4, 1.0, np.where(hops == 3, 0.75, 0.0)).astype(np.float64)
    np.fill_diagonal(s, 0.0)
    return s


def screened_energy_matrix(dist, q, s_mask):
    """Water-screened Coulomb pair energy E_scr_ij in kcal/mol (exact v1 constants)."""
    d_safe = np.where(dist > 1e-12, dist, 1.0)
    pref = v1.COULOMB_KCAL_A_E2 / v1.WATER_EPS
    e_scr = pref * np.outer(q, q) * np.exp(-v1.DEBYE_KAPPA_A * d_safe) / d_safe
    return np.where(s_mask > 0, e_scr, 0.0)


def build_k0(z, dist, q, hops, bo, *, use_charge=True):
    """Symmetric zero-diagonal initial coupling matrix K^0_ij >= 0."""
    n = len(z)
    require(dist.shape == (n, n) and hops.shape == (n, n) and bo.shape == (n, n)
            and q.shape == (n,), "Inconsistent molecular shapes")
    s_mask = nonbonded_scale(hops)
    rad = np.array([v1.BONDI_VDW_A[int(zi)] for zi in z], dtype=np.float64)
    r_sum = rad[:, None] + rad[None, :]
    d_safe = np.where(dist > 1e-12, dist, 1.0)
    w = np.where(s_mask > 0, np.exp(-0.5 * (d_safe / r_sum) ** 2), 0.0)
    e_scr = screened_energy_matrix(dist, q, s_mask)
    if use_charge:
        boltz = np.where(s_mask > 0,
                         np.exp(np.clip(-e_scr / v1.KT_KCAL_MOL, -BOLTZ_CLIP, BOLTZ_CLIP)),
                         1.0)
    else:
        boltz = 1.0
    k0 = bo + s_mask * w * boltz
    np.fill_diagonal(k0, 0.0)
    k0 = 0.5 * (k0 + k0.T)
    e_int = 0.5 * float(np.sum(s_mask * e_scr))
    require(np.isfinite(k0).all() and k0.min() >= 0.0 and np.isfinite(e_int),
            "Invalid initial coupling K^0")
    return k0, e_int


def free_capital(u, k, mask_upper, *, r_mol=R_MOL, lam=LAM):
    """Exact vector free coherence capital F_lam(U, K) matching LivingMolecule.lean."""
    g = u @ u.T
    km = k[mask_upper]
    gm = g[mask_upper]
    align = float(np.sum(km * gm))
    s = km[:, None] * _GL_X[None, :]
    r_val = np.where(s < 1e-8, 0.5 * s, i1e(s) / i0e(s))
    integrand = np.where(s < 1e-8, 4.0 / r_mol, 2.0 * s / (r_mol * r_val))
    cost = float(np.sum(km * (integrand @ _GL_W)))
    crowd = 0.25 * lam * float(np.sum(g * g))
    return align - cost - crowd


def evolve_molecule(k0, *, mode="live", r_mol=R_MOL, lam=LAM, eta=ETA,
                    horizon=HORIZON, steps=STEPS, gain_ratios=None, track_capital=False):
    """Deterministic U(0)=I_n coupled vector free-capital evolution (midpoint integrator)."""
    n = len(k0)
    u = np.eye(n, dtype=np.float64)
    k = k0.copy()
    mask = k0 > 0.0
    require(np.any(mask), "Disconnected molecule with zero couplings")
    if mode == "static":
        g = np.eye(n, dtype=np.float64)
        return dict(U=u, K=k, G=g, pr=float(n), ratios=None, min_k_pos=float(k[mask].min()),
                    capital_trace=[])

    k0_norm = float(np.linalg.norm(k0, ord="fro"))
    mu = 1.0 / max(float(np.max(k0.sum(axis=1))), 1e-12)
    dt = horizon / steps
    mask_u = np.triu(mask, 1)
    cap_trace = [free_capital(u, k, mask_u, r_mol=r_mol, lam=lam)] if track_capital else []
    ratios = [] if mode == "live" else None
    min_k_pos = float(k[mask].min())

    if mode == "gain":
        require(gain_ratios is not None and len(gain_ratios) == steps, "Missing gain ratios")

    def rhs_u(u_cur, k_cur):
        g_cur = u_cur @ u_cur.T
        raw = k_cur @ u_cur - lam * (g_cur @ u_cur)
        proj = raw - np.sum(raw * u_cur, axis=1, keepdims=True) * u_cur
        return mu * proj, g_cur

    def rhs_k(g_cur, k_cur):
        dk = np.zeros_like(k_cur)
        km = k_cur[mask]
        dk[mask] = eta * (g_cur[mask] * (i1e(km) / i0e(km)) - 2.0 * km / r_mol)
        return dk

    for step in range(steps):
        if mode == "gain":
            r_mid, r_end = gain_ratios[step]
            k_cur = k if step == 0 else (gain_ratios[step - 1][1] * k0)
            du1, _ = rhs_u(u, k_cur)
            u_mid = u + 0.5 * dt * du1
            u_mid /= np.linalg.norm(u_mid, axis=1, keepdims=True)
            k_mid = r_mid * k0
            du2, _ = rhs_u(u_mid, k_mid)
            u = u + dt * du2
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            k = r_end * k0
        elif mode == "frozen":
            du1, _ = rhs_u(u, k0)
            u_mid = u + 0.5 * dt * du1
            u_mid /= np.linalg.norm(u_mid, axis=1, keepdims=True)
            du2, _ = rhs_u(u_mid, k0)
            u = u + dt * du2
            u /= np.linalg.norm(u, axis=1, keepdims=True)
        elif mode == "live":
            du1, g1 = rhs_u(u, k)
            dk1 = rhs_k(g1, k)
            u_mid = u + 0.5 * dt * du1
            u_mid /= np.linalg.norm(u_mid, axis=1, keepdims=True)
            k_mid = k + 0.5 * dt * dk1
            require(k_mid[mask].min() > 0.0, "Nonpositive midpoint coupling in live CLR")
            du2, g2 = rhs_u(u_mid, k_mid)
            dk2 = rhs_k(g2, k_mid)
            u = u + dt * du2
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            k = k + dt * dk2
            k = 0.5 * (k + k.T)
            cur_min = float(k[mask].min())
            require(cur_min > 0.0 and np.isfinite(k).all() and np.isfinite(u).all(),
                    "Nonpositive or nonfinite live CLR state")
            min_k_pos = min(min_k_pos, cur_min)
            ratios.append((float(np.linalg.norm(k_mid, ord="fro")) / k0_norm,
                           float(np.linalg.norm(k, ord="fro")) / k0_norm))
        else:
            raise ValueError(f"Unknown evolution mode: {mode}")
        if track_capital:
            cap_trace.append(free_capital(u, k, mask_u, r_mol=r_mol, lam=lam))

    g = u @ u.T
    pr = float((n * n) / np.sum(g * g))
    return dict(U=u, K=k, G=g, pr=pr, ratios=ratios, min_k_pos=min_k_pos,
                capital_trace=cap_trace)


def sinc_tensor(dist):
    """Precompute sinc(k * d_ij) = sin(k d_ij)/(k d_ij) of shape (24, n, n)."""
    n = len(dist)
    # np.sinc(t) = sin(pi * t) / (pi * t)
    return np.sinc(np.outer(K_GRID, dist.ravel()) / np.pi).reshape(len(K_GRID), n, n)


def interaction_block(k_final, g_final, fk, f0, q, sinc_mat, e_int):
    """Graph-safe 49D signed living interaction spectrum [L_f(24), L_q(24), E_int(1)]."""
    w = 0.5 * k_final * (1.0 + g_final)
    np.fill_diagonal(w, 0.0)
    require(w.min() >= -1e-12, "Negative resonant pair weight")
    w = np.maximum(w, 0.0)
    ws = w[None, :, :] * sinc_mat
    f0_sq = float(np.sum(f0 * f0))
    q_sq = float(np.sum(q * q))
    require(f0_sq > 1e-12 and q_sq > 1e-12, "Degenerate normalization in interaction_block")
    # fk has shape (n, 24); transpose to (24, n) for contraction
    fkt = fk.T
    lf = np.einsum("ki,kij,kj->k", fkt, ws, fkt) / f0_sq
    lq = np.einsum("i,kij,j->k", q, ws, q) / q_sq
    vec = np.r_[lf, lq, e_int]
    require(vec.shape == (49,) and np.isfinite(vec).all(), "Invalid 49D interaction block")
    return vec


def molecule_arms(table, z, xyz, q, hops, graph, bo, mol_id, *, is_pilot=False):
    """Compute all 8 matched 49D blocks and physical diagnostics for one molecule."""
    dist = cdist(xyz, xyz)
    fk, f0 = table.atomic_form_factors(z, arm="living")
    sinc_3d = sinc_tensor(dist)
    sinc_2d = sinc_tensor(graph)

    # Spatial initial coupling & evolution arms
    k0_3d, e_int_3d = build_k0(z, dist, q, hops, bo, use_charge=True)
    live_3d = evolve_molecule(k0_3d, mode="live", track_capital=is_pilot)
    frozen_3d = evolve_molecule(k0_3d, mode="frozen")
    gain_3d = evolve_molecule(k0_3d, mode="gain", gain_ratios=live_3d["ratios"])
    static_3d = evolve_molecule(k0_3d, mode="static")

    # Matched 2D bond-path topological living arm (same bonds, charges, and CLR law)
    k0_2d, e_int_2d = build_k0(z, graph, q, hops, bo, use_charge=True)
    live_2d = evolve_molecule(k0_2d, mode="live")

    # Charge initialization ablation (beta=1 in K^0, true q preserved in 49D readout)
    k0_noq, _ = build_k0(z, dist, q, hops, bo, use_charge=False)
    live_noq = evolve_molecule(k0_noq, mode="live")

    # Within-molecule deterministic charge permutation null (K^0 and readout)
    q_perm = q[np.random.default_rng([QSHUF_SEED, int(mol_id)]).permutation(len(q))]
    k0_qshuf, e_int_qshuf = build_k0(z, dist, q_perm, hops, bo, use_charge=True)
    live_qshuf = evolve_molecule(k0_qshuf, mode="live")

    # Legacy M3D-02 uniform spatial Debye (D1_log + D2, 49D)
    density = debye_density(dist, fk, f0)
    require(not density["clipped_neg_P_rho"], "Clipped uniform Euclidean density")
    spatial_v1 = v1.compute_debye_blocks_v1(dist, z, q, topo_hops=hops, free_atom_h=True)
    uniform_vec = np.r_[density["D1_log"], spatial_v1["D2"]]

    blocks = {
        "live_3d": interaction_block(live_3d["K"], live_3d["G"], fk, f0, q, sinc_3d, e_int_3d),
        "frozen_3d": interaction_block(frozen_3d["K"], frozen_3d["G"], fk, f0, q, sinc_3d, e_int_3d),
        "gain_3d": interaction_block(gain_3d["K"], gain_3d["G"], fk, f0, q, sinc_3d, e_int_3d),
        "static_k0_3d": interaction_block(static_3d["K"], static_3d["G"], fk, f0, q, sinc_3d, e_int_3d),
        "live_2d_topo": interaction_block(live_2d["K"], live_2d["G"], fk, f0, q, sinc_2d, e_int_2d),
        "live_3d_noq_init": interaction_block(live_noq["K"], live_noq["G"], fk, f0, q, sinc_3d, e_int_3d),
        "live_3d_qshuf": interaction_block(live_qshuf["K"], live_qshuf["G"], fk, f0, q_perm, sinc_3d, e_int_qshuf),
        "uniform_3d": uniform_vec,
    }

    # Physical diagnostics
    n = len(z)
    mask = k0_3d > 0.0
    cov_m = bo > 0.0
    nb_m = mask & (~cov_m)
    k_fin = live_3d["K"]
    ratio = k_fin[mask] / k0_3d[mask]
    km_cov = k_fin[cov_m]
    nonlin = float(np.mean(1.0 - (i1e(km_cov) / i0e(km_cov)) / (0.5 * km_cov)))
    diag = dict(
        pr_live_3d=live_3d["pr"] / n,
        pr_frozen_3d=frozen_3d["pr"] / n,
        pr_live_2d=live_2d["pr"] / n,
        cov_grow=float(np.mean(k_fin[cov_m] > k0_3d[cov_m])),
        nb_grow=float(np.mean(k_fin[nb_m] > k0_3d[nb_m])) if np.any(nb_m) else 0.0,
        atten_half=float(np.mean(ratio < 0.5)),
        nonlin_cov=nonlin,
        min_k_pos=live_3d["min_k_pos"],
        rel_k_motion=float(np.linalg.norm(k_fin - k0_3d) / np.linalg.norm(k0_3d)),
    )
    if is_pilot:
        cap = np.asarray(live_3d["capital_trace"])
        dfs = np.diff(cap)
        refined = evolve_molecule(k0_3d, mode="live", steps=REFINE_STEPS)
        diag["pilot_min_dF"] = float(dfs.min())
        diag["pilot_monotone"] = bool(np.all(dfs >= -1e-12))
        diag["pilot_dK_48v96"] = max_error(k_fin, refined["K"])
        diag["pilot_dG_48v96"] = max_error(live_3d["G"], refined["G"])
        require(diag["pilot_monotone"], f"Free-capital non-monotone on pilot mol {mol_id}")
    return blocks, diag


def extract():
    """Extract all 8 matched 49D living/control blocks across the locked 1,011-drug cohort."""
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
    panel = set(coverage["panel"])
    require(len(panel) == 10 and panel <= set(saved), "M3D-01 pilot panel mismatch")

    table = FormFactors()
    legacy = check_legacy(table)
    features = {arm: np.empty((n, 49), dtype=np.float64) for arm in ARMS}
    nuisance = np.empty((n, 9), dtype=np.float64)
    per_mol_diags = []
    pilot_diags = {}

    for i, (item, row) in enumerate(zip(items, rows)):
        require(i == item["id"] == row["id"] and row["status"] == "ok"
                and item["chembl_id"] == row["chembl_id"] and item["ik14"] == row["ik14"],
                f"M3D-01 identity mismatch at row {i}")
        z, xyz, q, mh = _conformer(item, saved[i], dict(row))
        hops, graph = v1.build_bond_length_graph_matrix(mh)
        bo = bond_order_matrix(mh)
        blocks, diag = molecule_arms(table, z, xyz, q, hops, graph, bo, i, is_pilot=(i in panel))
        for arm in ARMS:
            features[arm][i] = blocks[arm]
        per_mol_diags.append(diag)
        if i in panel:
            pilot_diags[str(i)] = {k: diag[k] for k in
                                   ("pilot_min_dF", "pilot_monotone", "pilot_dK_48v96", "pilot_dG_48v96")}
        formal = [a.GetFormalCharge() for a in mh.GetAtoms()]
        nuisance[i] = (Descriptors.MolWt(mh), mh.GetNumHeavyAtoms(), mh.GetNumAtoms(),
                       Descriptors.RingCount(mh), Chem.GetFormalCharge(mh),
                       sum(c > 0 for c in formal), sum(c < 0 for c in formal),
                       np.sqrt(np.mean(q * q)), np.ptp(q))

    require(np.isfinite(nuisance).all(), "Nonfinite nuisance covariates")
    summary_diag = {}
    for key in ("pr_live_3d", "pr_frozen_3d", "pr_live_2d", "cov_grow", "nb_grow",
                "atten_half", "nonlin_cov", "min_k_pos", "rel_k_motion"):
        vals = np.array([d[key] for d in per_mol_diags], dtype=np.float64)
        summary_diag[key] = dict(min=float(vals.min()), median=float(np.median(vals)),
                                 mean=float(vals.mean()), max=float(vals.max()))
    diagnostics = dict(
        n_matched=n,
        split_count=len(splits),
        params=dict(r_mol=R_MOL, lam=LAM, eta=ETA, horizon=HORIZON, steps=STEPS,
                    refine_steps=REFINE_STEPS, boltz_clip=BOLTZ_CLIP),
        legacy=legacy,
        scale1=summary_diag,
        pilot_checks=pilot_diags,
        pilot_all_monotone=all(v["pilot_monotone"] for v in pilot_diags.values()),
        pilot_max_dK_48v96=max(v["pilot_dK_48v96"] for v in pilot_diags.values()),
        pilot_max_dG_48v96=max(v["pilot_dG_48v96"] for v in pilot_diags.values()),
    )
    require(diagnostics["pilot_all_monotone"], "Pilot free-capital monotonicity failed")
    return features, nuisance, diagnostics
