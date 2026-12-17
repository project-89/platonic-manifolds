"""M3D-17 Physics. Graph-safe signed log-Debye spectra & distance-preserving coherence readouts."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.spatial.distance import cdist

from .adapter import (INPUTS, K_GRID, RESULTS, ROOT, FormFactors, debye_density,
                      digest, max_error, require)
from .coverage import _conformer, _splits, v1
from .living3d_physics import (BOLTZ_CLIP, ETA, HORIZON, LAM, R_MOL, REFINE_STEPS,
                               STEPS, bond_order_matrix, build_k0, evolve_molecule,
                               nonbonded_scale, screened_energy_matrix, sinc_tensor)
from .pilot import check_legacy

# Secondary long-range Yukawa probe constants (see SCHUR3D_PROTOCOL.md §2)
YUKAWA_R_MOL = 16.0
YUKAWA_LAM = 1.0
TIE_TOL = 1e-12
EXTRACT_WORKERS = 2

# Gate A + Gate B + Secondary Yukawa molecular feature arms
GATE_A_ARMS = (
    "safe_3d",
    "safe_graph",
    "legacy_3d",
    "legacy_graph",
    "linear_3d",
    "linear_graph",
    "d1_3d",
    "d1_graph",
    "d2_3d",
    "d2_graph",
)
GATE_B_ARMS = (
    "coh_live_3d",
    "coh_frozen_3d",
    "coh_gain_3d",
    "coh_static_3d",
    "coh_mean_3d",
    "coh_frozrank_3d",
    "coh_live_graph",
)
YUKAWA_ARMS = (
    "yukawa_live_3d",
    "yukawa_frozen_3d",
    "yukawa_gain_3d",
    "yukawa_live_graph",
)
ALL_ARMS = (*GATE_A_ARMS, *GATE_B_ARMS, *YUKAWA_ARMS)


def signed_log(power, z_tot):
    """Smooth zero-clipping continuation T_s(P) = log s + arcsinh(P/(2s)), s = Z^-2."""
    s = 1.0 / (float(z_tot) ** 2)
    return np.log(s) + np.arcsinh(np.asarray(power, dtype=np.float64) / (2.0 * s))


def per_atom_screened_energy(dist, q, hops):
    """Exact archived r3d_v1_physics.py per-atom screened electrostatic energy U_mmff."""
    n = len(q)
    s_mask = nonbonded_scale(hops)
    e_scr = screened_energy_matrix(dist, q, s_mask)
    return 0.5 * float(np.sum(s_mask * e_scr)) / max(n, 1)


def weighted_debye_components(w_mat, fk, f0, q, sinc_mat, u_scr):
    """Unified full-matrix Debye & charge spectra matching v1 exactly when W = J."""
    n = len(f0)
    require(w_mat.shape == (n, n) and np.allclose(np.diag(w_mat), 1.0, atol=1e-12),
            "Coherence weight matrix must have unit diagonal")
    z_tot = float(np.sum(f0))
    z_tot_sq = z_tot * z_tot
    q_sq = float(np.sum(q * q))
    require(z_tot_sq > 1e-12 and q_sq > 1e-12, "Degenerate normalization")
    ws = w_mat[None, :, :] * sinc_mat
    fkt = fk.T  # (24, n)
    p_raw = np.einsum("ki,kij,kj->k", fkt, ws, fkt) / z_tot_sq
    s_q = np.einsum("i,kij,j->k", q, ws, q) / q_sq
    t_s = signed_log(p_raw, z_tot)
    d2 = np.r_[s_q, u_scr]
    safe = np.r_[t_s, d2]
    linear = np.r_[p_raw, d2]
    require(np.isfinite(safe).all() and np.isfinite(linear).all(), "Nonfinite Debye block")
    return dict(p_raw=p_raw, d1_safe=t_s, d2=d2, safe=safe, linear=linear)


def coherence_matrix(g):
    """Exact PSD full coherence matrix W = (J + G) / 2 with unit diagonal."""
    w = 0.5 * (1.0 + g)
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 1.0)
    return w


def mean_coherence_matrix(g_live):
    """Consensus-matched matrix setting every off-diagonal weight to (1 + mean(G_off)) / 2."""
    n = len(g_live)
    iu, ju = np.triu_indices(n, k=1)
    m_val = float(np.mean(g_live[iu, ju]))
    w = np.full((n, n), 0.5 * (1.0 + m_val), dtype=np.float64)
    np.fill_diagonal(w, 1.0)
    return w, m_val


def frozen_rank_weight_matrix(g_live, g_froz):
    """Assign live off-diagonal weight multiset by frozen alignment order with tie-group averaging."""
    n = len(g_live)
    iu, ju = np.triu_indices(n, k=1)
    w_live_u = 0.5 * (1.0 + g_live[iu, ju])
    g_froz_u = g_froz[iu, ju]
    w_sorted = np.sort(w_live_u)
    order = np.argsort(g_froz_u, kind="mergesort")
    g_ord = g_froz_u[order]
    assigned = np.empty_like(w_sorted)
    m = len(order)
    tied_pairs = 0
    start = 0
    while start < m:
        stop = start + 1
        while stop < m and abs(g_ord[stop] - g_ord[stop - 1]) <= TIE_TOL:
            stop += 1
        if stop - start > 1:
            tied_pairs += (stop - start)
            assigned[order[start:stop]] = float(np.mean(w_sorted[start:stop]))
        else:
            assigned[order[start]] = w_sorted[start]
        start = stop
    w = np.ones((n, n), dtype=np.float64)
    w[iu, ju] = assigned
    w[ju, iu] = assigned
    return w, float(tied_pairs / max(m, 1))


def build_k0_yukawa(z, dist, q, hops, bo):
    """Long-range Yukawa physical coupling matrix for secondary mechanistic probe."""
    s_mask = nonbonded_scale(hops)
    rad = np.array([v1.BONDI_VDW_A[int(zi)] for zi in z], dtype=np.float64)
    r_sum = rad[:, None] + rad[None, :]
    d_safe = np.where(dist > 1e-12, dist, 1.0)
    w = np.where(s_mask > 0,
                 np.minimum(1.0, r_sum / d_safe) * np.exp(-v1.DEBYE_KAPPA_A * d_safe),
                 0.0)
    e_scr = screened_energy_matrix(dist, q, s_mask)
    boltz = np.where(s_mask > 0,
                     np.exp(np.clip(-e_scr / v1.KT_KCAL_MOL, -BOLTZ_CLIP, BOLTZ_CLIP)),
                     1.0)
    k0 = bo + s_mask * w * boltz
    np.fill_diagonal(k0, 0.0)
    k0 = 0.5 * (k0 + k0.T)
    require(np.isfinite(k0).all() and k0.min() >= 0.0, "Invalid Yukawa K^0")
    return k0


def attenuation_bins(k_final, k0, bo, dist):
    """Distance-stratified fraction of supported edges attenuated below half initial strength."""
    n = len(k0)
    iu, ju = np.triu_indices(n, k=1)
    k0_u = k0[iu, ju]
    kf_u = k_final[iu, ju]
    bo_u = bo[iu, ju]
    d_u = dist[iu, ju]
    sup = k0_u > 0.0
    nb = sup & (bo_u == 0.0)
    masks = dict(
        cov=sup & (bo_u > 0.0),
        lt4=nb & (d_u < 4.0),
        b4to6=nb & (d_u >= 4.0) & (d_u <= 6.0),
        gt6=nb & (d_u > 6.0),
    )
    out = {}
    for name, mask in masks.items():
        if np.any(mask):
            out[name] = float(np.mean((kf_u[mask] / k0_u[mask]) < 0.5))
        else:
            out[name] = None
    return out


def pair_diagnostics(w_live, w_froz, fk, q, sinc_mat, dist):
    """Record >6A weight share and exact consensus-vs-pair-covariance decomposition."""
    n = len(q)
    iu, ju = np.triu_indices(n, k=1)
    wl = w_live[iu, ju]
    wf = w_froz[iu, ju]
    d_u = dist[iu, ju]
    gt6 = d_u > 6.0
    far_l = float(wl[gt6].sum() / wl.sum()) if np.any(gt6) else 0.0
    far_f = float(wf[gt6].sum() / wf.sum()) if np.any(gt6) else 0.0
    w_bar = float(wl.mean())
    w_dev = wl - w_bar
    # Pair contributions a_ij(k) summed across frequencies for diagnostic decomposition
    sinc_u = sinc_mat[:, iu, ju]  # (24, E)
    a_f = (fk[iu, :] * fk[ju, :]).T * sinc_u
    a_q = (q[iu] * q[ju])[None, :] * sinc_u
    cov_f = float(np.mean(np.abs((a_f - a_f.mean(axis=1, keepdims=True)) @ w_dev)))
    mean_f = float(np.mean(np.abs(w_bar * a_f.sum(axis=1))))
    cov_q = float(np.mean(np.abs((a_q - a_q.mean(axis=1, keepdims=True)) @ w_dev)))
    mean_q = float(np.mean(np.abs(w_bar * a_q.sum(axis=1))))
    return dict(
        far_wt_gt6_live=far_l,
        far_wt_gt6_froz=far_f,
        w_std_live=float(np.std(wl)),
        cov_ratio_f=cov_f / max(mean_f + cov_f, 1e-12),
        cov_ratio_q=cov_q / max(mean_q + cov_q, 1e-12),
    )


def _process_molecule(args):
    """Compute all Gate A, Gate B, and Yukawa blocks + diagnostics for one molecule."""
    idx, z, xyz, q, hops, graph, bo, fk, f0, leg_3d, leg_gr, is_pilot = args
    n = len(z)
    dist = cdist(xyz, xyz)
    sinc_3d = sinc_tensor(dist)
    sinc_2d = sinc_tensor(graph)
    u_3d = per_atom_screened_energy(dist, q, hops)
    u_2d = per_atom_screened_energy(graph, q, hops)

    # Gate A uniform full-matrix blocks (W = J)
    ones = np.ones((n, n), dtype=np.float64)
    u_blocks_3d = weighted_debye_components(ones, fk, f0, q, sinc_3d, u_3d)
    u_blocks_2d = weighted_debye_components(ones, fk, f0, q, sinc_2d, u_2d)

    # Exact parity check against adapter raw power (<1e-13) and archived M3D-02 legacy blocks
    raw_err_3d = max_error(u_blocks_3d["p_raw"], debye_density(dist, fk, f0)["P_rho_raw"])
    raw_err_2d = max_error(u_blocks_2d["p_raw"], debye_density(graph, fk, f0)["P_rho_raw"])
    log_err_3d = max_error(np.log(np.maximum(u_blocks_3d["p_raw"], 1e-12)), leg_3d[:24])
    d2_err_3d = max_error(u_blocks_3d["d2"], leg_3d[24:])
    log_err_2d = max_error(np.log(np.maximum(u_blocks_2d["p_raw"], 1e-12)), leg_gr[:24])
    d2_err_2d = max_error(u_blocks_2d["d2"], leg_gr[24:])
    require(max(raw_err_3d, raw_err_2d, d2_err_3d, d2_err_2d) < 1e-13
            and max(log_err_3d, log_err_2d) < 1e-12,
            f"Legacy Debye parity mismatch at row {idx}")

    # Gate B primary Gaussian dynamics (exact M3D-16 r=8, lam=0.25, T=8, 48 steps)
    k0_3d, _ = build_k0(z, dist, q, hops, bo, use_charge=True)
    k0_2d, _ = build_k0(z, graph, q, hops, bo, use_charge=True)
    live_3d = evolve_molecule(k0_3d, mode="live", track_capital=is_pilot)
    froz_3d = evolve_molecule(k0_3d, mode="frozen")
    gain_3d = evolve_molecule(k0_3d, mode="gain", gain_ratios=live_3d["ratios"])
    live_2d = evolve_molecule(k0_2d, mode="live")

    w_live_3d = coherence_matrix(live_3d["G"])
    w_froz_3d = coherence_matrix(froz_3d["G"])
    w_gain_3d = coherence_matrix(gain_3d["G"])
    w_stat_3d = coherence_matrix(np.eye(n, dtype=np.float64))
    w_mean_3d, m_live = mean_coherence_matrix(live_3d["G"])
    w_frank_3d, tie_frac = frozen_rank_weight_matrix(live_3d["G"], froz_3d["G"])
    w_live_2d = coherence_matrix(live_2d["G"])

    # Secondary Yukawa long-range probe (r=16, lam=1.0, T=8, 48 steps)
    yk0_3d = build_k0_yukawa(z, dist, q, hops, bo)
    yk0_2d = build_k0_yukawa(z, graph, q, hops, bo)
    ylive_3d = evolve_molecule(yk0_3d, mode="live", r_mol=YUKAWA_R_MOL, lam=YUKAWA_LAM,
                               track_capital=is_pilot)
    yfroz_3d = evolve_molecule(yk0_3d, mode="frozen", r_mol=YUKAWA_R_MOL, lam=YUKAWA_LAM)
    ygain_3d = evolve_molecule(yk0_3d, mode="gain", r_mol=YUKAWA_R_MOL, lam=YUKAWA_LAM,
                               gain_ratios=ylive_3d["ratios"])
    ylive_2d = evolve_molecule(yk0_2d, mode="live", r_mol=YUKAWA_R_MOL, lam=YUKAWA_LAM)

    blocks = {
        "safe_3d": u_blocks_3d["safe"],
        "safe_graph": u_blocks_2d["safe"],
        "legacy_3d": leg_3d.copy(),
        "legacy_graph": leg_gr.copy(),
        "linear_3d": u_blocks_3d["linear"],
        "linear_graph": u_blocks_2d["linear"],
        "d1_3d": u_blocks_3d["d1_safe"],
        "d1_graph": u_blocks_2d["d1_safe"],
        "d2_3d": u_blocks_3d["d2"],
        "d2_graph": u_blocks_2d["d2"],
        "coh_live_3d": weighted_debye_components(w_live_3d, fk, f0, q, sinc_3d, u_3d)["safe"],
        "coh_frozen_3d": weighted_debye_components(w_froz_3d, fk, f0, q, sinc_3d, u_3d)["safe"],
        "coh_gain_3d": weighted_debye_components(w_gain_3d, fk, f0, q, sinc_3d, u_3d)["safe"],
        "coh_static_3d": weighted_debye_components(w_stat_3d, fk, f0, q, sinc_3d, u_3d)["safe"],
        "coh_mean_3d": weighted_debye_components(w_mean_3d, fk, f0, q, sinc_3d, u_3d)["safe"],
        "coh_frozrank_3d": weighted_debye_components(w_frank_3d, fk, f0, q, sinc_3d, u_3d)["safe"],
        "coh_live_graph": weighted_debye_components(w_live_2d, fk, f0, q, sinc_2d, u_2d)["safe"],
        "yukawa_live_3d": weighted_debye_components(
            coherence_matrix(ylive_3d["G"]), fk, f0, q, sinc_3d, u_3d)["safe"],
        "yukawa_frozen_3d": weighted_debye_components(
            coherence_matrix(yfroz_3d["G"]), fk, f0, q, sinc_3d, u_3d)["safe"],
        "yukawa_gain_3d": weighted_debye_components(
            coherence_matrix(ygain_3d["G"]), fk, f0, q, sinc_3d, u_3d)["safe"],
        "yukawa_live_graph": weighted_debye_components(
            coherence_matrix(ylive_2d["G"]), fk, f0, q, sinc_2d, u_2d)["safe"],
    }

    pdiag = pair_diagnostics(w_live_3d, w_froz_3d, fk, q, sinc_3d, dist)
    ydiag = pair_diagnostics(coherence_matrix(ylive_3d["G"]),
                             coherence_matrix(yfroz_3d["G"]), fk, q, sinc_3d, dist)
    gatt = attenuation_bins(live_3d["K"], k0_3d, bo, dist)
    yatt = attenuation_bins(ylive_3d["K"], yk0_3d, bo, dist)
    diag = dict(
        safe_log_dev_3d=max_error(u_blocks_3d["d1_safe"], leg_3d[:24]),
        min_raw_p_3d=float(u_blocks_3d["p_raw"].min()),
        min_raw_p_graph=float(u_blocks_2d["p_raw"].min()),
        m_live_3d=m_live,
        frozrank_tie_frac=tie_frac,
        pr_gauss_3d=live_3d["pr"] / n,
        pr_yukawa_3d=ylive_3d["pr"] / n,
        gauss_att_cov=gatt["cov"],
        gauss_att_lt4=gatt["lt4"],
        gauss_att_4to6=gatt["b4to6"],
        gauss_att_gt6=gatt["gt6"],
        yukawa_att_cov=yatt["cov"],
        yukawa_att_lt4=yatt["lt4"],
        yukawa_att_4to6=yatt["b4to6"],
        yukawa_att_gt6=yatt["gt6"],
        gauss_far_wt_live=pdiag["far_wt_gt6_live"],
        gauss_far_wt_froz=pdiag["far_wt_gt6_froz"],
        gauss_cov_ratio_f=pdiag["cov_ratio_f"],
        gauss_cov_ratio_q=pdiag["cov_ratio_q"],
        yukawa_far_wt_live=ydiag["far_wt_gt6_live"],
        yukawa_far_wt_froz=ydiag["far_wt_gt6_froz"],
        yukawa_cov_ratio_f=ydiag["cov_ratio_f"],
        yukawa_cov_ratio_q=ydiag["cov_ratio_q"],
        max_legacy_parity_err=max(log_err_3d, d2_err_3d, log_err_2d, d2_err_2d),
    )
    if is_pilot:
        dfs_g = np.diff(np.asarray(live_3d["capital_trace"]))
        dfs_y = np.diff(np.asarray(ylive_3d["capital_trace"]))
        ref_g = evolve_molecule(k0_3d, mode="live", steps=REFINE_STEPS)
        ref_y = evolve_molecule(yk0_3d, mode="live", r_mol=YUKAWA_R_MOL, lam=YUKAWA_LAM,
                                steps=REFINE_STEPS)
        diag["pilot"] = dict(
            gauss_min_dF=float(dfs_g.min()),
            gauss_monotone=bool(np.all(dfs_g >= -1e-12)),
            gauss_dK_48v96=max_error(live_3d["K"], ref_g["K"]),
            gauss_dG_48v96=max_error(live_3d["G"], ref_g["G"]),
            yukawa_min_dF=float(dfs_y.min()),
            yukawa_monotone=bool(np.all(dfs_y >= -1e-12)),
            yukawa_dK_48v96=max_error(ylive_3d["K"], ref_y["K"]),
            yukawa_dG_48v96=max_error(ylive_3d["G"], ref_y["G"]),
        )
        require(diag["pilot"]["gauss_monotone"] and diag["pilot"]["yukawa_monotone"],
                f"Pilot free-capital monotonicity failed at row {idx}")
    return idx, blocks, diag


def extract():
    """Extract all Gate A, Gate B, and Yukawa molecular feature blocks across 1,011 drugs."""
    pilot = json.loads((RESULTS / "pilot01/raw.json").read_bytes())
    coverage = pilot["coverage"]
    cohort = ROOT / "experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json"
    archive = INPUTS / "r3d_v1_1_best_conformers.json"
    geom_feat_path = RESULTS / "geometry01/features.json.gz"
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

    geom = json.loads(gzip.decompress(geom_feat_path.read_bytes()))
    leg_space = np.asarray(geom["features"]["space"], dtype=np.float64)
    leg_graph = np.asarray(geom["features"]["graph"], dtype=np.float64)
    arch_nuisance = np.asarray(geom["nuisance"], dtype=np.float64)
    require(leg_space.shape == (n, 49) and leg_graph.shape == (n, 49)
            and arch_nuisance.shape == (n, 9), "Archived geometry01 shapes changed")

    table = FormFactors()
    legacy = check_legacy(table)
    nuisance = np.empty((n, 9), dtype=np.float64)
    jobs = []
    for i, (item, row) in enumerate(zip(items, rows)):
        require(i == item["id"] == row["id"] and row["status"] == "ok"
                and item["chembl_id"] == row["chembl_id"] and item["ik14"] == row["ik14"],
                f"Identity mismatch at row {i}")
        z, xyz, q, mh = _conformer(item, saved[i], dict(row))
        hops, graph = v1.build_bond_length_graph_matrix(mh)
        bo = bond_order_matrix(mh)
        fk, f0 = table.atomic_form_factors(z, arm="living")
        formal = [a.GetFormalCharge() for a in mh.GetAtoms()]
        nuisance[i] = (Descriptors.MolWt(mh), mh.GetNumHeavyAtoms(), mh.GetNumAtoms(),
                       Descriptors.RingCount(mh), Chem.GetFormalCharge(mh),
                       sum(c > 0 for c in formal), sum(c < 0 for c in formal),
                       np.sqrt(np.mean(q * q)), np.ptp(q))
        jobs.append((i, z, xyz, q, hops, graph, bo, fk, f0, leg_space[i], leg_graph[i], i in panel))

    require(np.max(np.abs(nuisance - arch_nuisance)) < 1e-12, "Nuisance parity mismatch")

    dims = {arm: (24 if arm.startswith("d1_") else 25 if arm.startswith("d2_") else 49)
            for arm in ALL_ARMS}
    features = {arm: np.empty((n, dims[arm]), dtype=np.float64) for arm in ALL_ARMS}
    per_mol = [None] * n
    pilot_checks = {}

    with ThreadPoolExecutor(max_workers=EXTRACT_WORKERS) as pool:
        for idx, blocks, diag in pool.map(_process_molecule, jobs):
            for arm in ALL_ARMS:
                features[arm][idx] = blocks[arm]
            per_mol[idx] = diag
            if "pilot" in diag:
                pilot_checks[str(idx)] = diag["pilot"]

    agg = {}
    for key in ("safe_log_dev_3d", "min_raw_p_3d", "min_raw_p_graph", "m_live_3d",
                "frozrank_tie_frac", "pr_gauss_3d", "pr_yukawa_3d",
                "gauss_att_cov", "gauss_att_lt4", "gauss_att_4to6", "gauss_att_gt6",
                "yukawa_att_cov", "yukawa_att_lt4", "yukawa_att_4to6", "yukawa_att_gt6",
                "gauss_far_wt_live", "gauss_far_wt_froz", "gauss_cov_ratio_f",
                "gauss_cov_ratio_q", "yukawa_far_wt_live", "yukawa_far_wt_froz",
                "yukawa_cov_ratio_f", "yukawa_cov_ratio_q", "max_legacy_parity_err"):
        vals = np.array([d[key] for d in per_mol if d[key] is not None], dtype=np.float64)
        agg[key] = dict(n=int(len(vals)), min=float(vals.min()), median=float(np.median(vals)),
                        mean=float(vals.mean()), max=float(vals.max()))

    # Leverage diagnostics for known extreme graph rows (row 917 Buprenorphine, row 795)
    leverage_rows = {
        str(r): dict(min_raw_p_graph=per_mol[r]["min_raw_p_graph"],
                     safe_bin20=float(features["safe_graph"][r, 20]),
                     legacy_bin20=float(features["legacy_graph"][r, 20]))
        for r in (795, 917)
    }

    diagnostics = dict(
        n_matched=n,
        split_count=len(splits),
        params=dict(r_mol=R_MOL, lam=LAM, eta=ETA, horizon=HORIZON, steps=STEPS,
                    refine_steps=REFINE_STEPS, yukawa_r_mol=YUKAWA_R_MOL, yukawa_lam=YUKAWA_LAM,
                    tie_tol=TIE_TOL),
        legacy=legacy,
        summary=agg,
        leverage_rows=leverage_rows,
        pilot_checks=pilot_checks,
        pilot_all_monotone=all(v["gauss_monotone"] and v["yukawa_monotone"]
                               for v in pilot_checks.values()),
        pilot_max_dK_gauss=max(v["gauss_dK_48v96"] for v in pilot_checks.values()),
        pilot_max_dG_gauss=max(v["gauss_dG_48v96"] for v in pilot_checks.values()),
        pilot_max_dK_yukawa=max(v["yukawa_dK_48v96"] for v in pilot_checks.values()),
        pilot_max_dG_yukawa=max(v["yukawa_dG_48v96"] for v in pilot_checks.values()),
    )
    require(diagnostics["pilot_all_monotone"], "Pilot monotonicity failed")
    return features, nuisance, diagnostics
