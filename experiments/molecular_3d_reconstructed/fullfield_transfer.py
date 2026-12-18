"""M3D-19 Transfer. Sparse vs dense full-field living coherence, pure 3D D1 Schur & static controls."""

import gzip
import json
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from experiments.molecular_2d_alignment.align import frame, project, rotate, score
from experiments.molecular_2d_alignment.language import unit
from experiments.molecular_2d_geometry import representations
from experiments.molecular_2d_scaling import sweep
from zero_nn.coherence_capital import (insert_online_coherence_capital as insert,
                                       solve_coherence_capital_lohe)

from .adapter import RESULTS, require
from .coverage import v1
from .fullfield_physics import (AMP_INIT, D_BATH, INIT_STEPS, REFINE_STEPS,
                                STEPS, build_dense_gain_schedule,
                                build_dense_rank_schedule, center_dense_cross,
                                dense_bond_diagnostics, evolve_full_field,
                                extract_dense_support, full_degree_blocks,
                                insert_dense_into_bath, merge_time_meshes,
                                solve_dense_equilibrium)
from .geometry_summary import POOLS
from .geometry_transfer import BASE, N as N_A, WIDTH, candidate_axes, check_parity
from .living3d_transfer import kpca_frame, schur_kernels
from .reciprocal_physics import (evolve_two_sheet, extract_support,
                                 initial_crowding, insert_into_bath,
                                 make_edge_marks)
from .reciprocal_transfer import (RIDGE_GRID, _class_argmax_from_scores,
                                  _prepare_ridge_solvers, _ridge_predict,
                                  safe_unit)

CORE_ARMS = (
    # Historical sparse
    "sparse_live_2d",
    "sparse_fixed_2d",
    # Sparse autonomous CLR
    "sparse_autonomous",
    "sparse_autonomous_frozen_k",
    # Dense construction
    "full_degree_fixed",
    "full_centered_equilibrium",
    # Dense living CLR + frozen continuation
    "full_coherence_live",
    "full_coherence_frozen",
    # Dense trajectory causal controls
    "full_coherence_gain",
    "full_coherence_rank0",
    "full_coherence_frozrank",
    "full_coherence_frozrank_tieavg",
    # Sparse pure D1 3D Schur
    "sparse_d1_3d",
    "sparse_d1_graph",
    "sparse_d1_sham",
    # Dense pure D1 3D Schur
    "full_d1_3d",
    "full_d1_graph",
    "full_d1_sham",
    # Direct full-field static
    "static_nw_full",
    "static_profile_full",
    # Full-kernel ridge (4-pt grid)
    *(f"static_kridge_full_{tag}" for tag, _ in RIDGE_GRID),
    # Same-coordinate ridge on full_coherence_live coords (4-pt grid)
    *(f"static_ridge_bath_{tag}" for tag, _ in RIDGE_GRID),
)

PART_A_EXTRA_ARMS = (
    "full_centered_diag0_eq",
    *(f"static_kridge_b_{tag}" for tag, _ in RIDGE_GRID),
)

ALL_ARMS_A = (*CORE_ARMS, *PART_A_EXTRA_ARMS)
ALL_ARMS_B1 = CORE_ARMS
ALL_ARMS_B2 = CORE_ARMS


def load_part_a_d1_blocks():
    """Load hash-verified archived M3D-17 d1_3d, d1_graph, and nuisance arrays for Part A."""
    raw = json.loads(gzip.decompress((RESULTS / "schur3d01/features.json.gz").read_bytes()))
    d1_3d = np.asarray(raw["features"]["d1_3d"], dtype=np.float64)
    d1_graph = np.asarray(raw["features"]["d1_graph"], dtype=np.float64)
    nuisance = np.asarray(raw["nuisance"], dtype=np.float64)
    require(d1_3d.shape == (1011, 24) and d1_graph.shape == (1011, 24) and nuisance.shape == (1011, 9),
            "Archived M3D-17 D1/nuisance shape mismatch")
    return d1_3d, d1_graph, nuisance


def dense_e7c_blocks(inputs, tr, te):
    """Exact E7c similarity matrices with genuine diagonal-1 S_tt and query cross-block S_qt."""
    rows = np.r_[tr, te]
    idx = np.ix_(rows, tr)
    s_raw = inputs["e7c"][idx] + 0.10 * representations.rbf(inputs["desc"][rows], len(tr))
    require(np.isfinite(s_raw).all() and s_raw.min() >= 0.0, "Invalid dense E7c similarities")
    n = len(tr)
    s_tt = 0.5 * (s_raw[:n] + s_raw[:n].T)
    np.fill_diagonal(s_tt, 1.0)
    s_qt = s_raw[n:].copy()
    s_diag0 = s_raw.copy()
    np.fill_diagonal(s_diag0[:n], 0.0)
    return s_tt, s_qt, s_diag0


def fit_dual_target_chart(y_tr, y_te, dim=WIDTH, post_proj_unit=False):
    """Exact reference-only 256D PCA via dual N x N Gram (handles 21,504D Qwen2.5-7B rapidly)."""
    n, p = y_tr.shape
    mu = y_tr.mean(axis=0, keepdims=True)
    xc_tr = y_tr - mu
    xc_te = y_te - mu
    if n <= p:
        g_mat = xc_tr @ xc_tr.T
        g_mat = 0.5 * (g_mat + g_mat.T)
        evals, evecs = eigh(g_mat)
        evals = evals[::-1]
        evecs = evecs[:, ::-1]
        tol = 1e-12 * max(float(evals[0]), 1.0)
        rank = int(np.sum(evals > tol))
        require(rank >= dim, f"Dual target chart rank {rank} < {dim}")
        svals = np.sqrt(evals[:dim])
        u_left = evecs[:, :dim]
        basis = (xc_tr.T @ u_left) / svals[None, :]
        tr_proj = u_left * svals[None, :]
    else:
        g_mat = xc_tr.T @ xc_tr
        g_mat = 0.5 * (g_mat + g_mat.T)
        evals, evecs = eigh(g_mat)
        evals = evals[::-1]
        evecs = evecs[:, ::-1]
        tol = 1e-12 * max(float(evals[0]), 1.0)
        rank = int(np.sum(evals > tol))
        require(rank >= dim, f"Primal target chart rank {rank} < {dim}")
        basis = evecs[:, :dim]
        tr_proj = xc_tr @ basis

    c_tr = safe_unit(tr_proj)
    if post_proj_unit:
        # Orientation ZeroNN convention: project then normalize
        q_target = safe_unit(xc_te @ basis)
    else:
        # Native-radius convention: normalize centered candidates in native space before projection
        q_target = safe_unit(xc_te) @ basis
    return dict(c_tr=c_tr, q_target=q_target, mu=mu, basis=basis, rank=rank, xc_tr=xc_tr, xc_te=xc_te)


def spelling_codes(names, n):
    """Exact I5D/I5E binary 1-3 char grams with word boundaries, vocabulary from fit rows only."""
    def grams(word):
        text = "^" + word.casefold() + "$"
        return {text[i:i + k] for k in (1, 2, 3) for i in range(len(text) - k + 1)}
    codes = [grams(w) for w in names]
    vocab = sorted(set().union(*codes[:n]))
    return safe_unit(np.array([[g in row for g in vocab] for row in codes], dtype=np.float64))


def fit_b2_spelling_adjusted_qwen(names_tr, names_te, chart_qwen):
    """Reference-only boundary-aware 1-3 char-gram spelling subtraction in native Qwen space."""
    n_tr = len(names_tr)
    codes = spelling_codes(list(names_tr) + list(names_te), n_tr)
    dim_q = chart_qwen["c_tr"].shape[1]
    sp_fit = fit_dual_target_chart(codes[:n_tr], codes[n_tr:], dim=min(dim_q, codes.shape[1]),
                                   post_proj_unit=True)
    sp_tr = sp_fit["c_tr"]
    sp_te = sp_fit["q_target"]
    c_tr = chart_qwen["c_tr"]
    require(sp_tr.shape == c_tr.shape, f"Spelling chart shape {sp_tr.shape} != Qwen chart shape {c_tr.shape}")
    r_sp = rotate(sp_tr, c_tr)
    spell_pred = safe_unit(sp_te @ r_sp)
    radius = float(np.linalg.norm(chart_qwen["xc_tr"], axis=1).mean())
    offset_native = radius * (spell_pred @ chart_qwen["basis"].T)
    xc_te_res = chart_qwen["xc_te"] - offset_native
    q_target_spell = safe_unit(xc_te_res) @ chart_qwen["basis"]
    return q_target_spell, spell_pred


def score_language_predictions(pred_q, target_q, pair_ij=None, tol=1e-12):
    """Exact fractional tied-rank Top-1/Top-10 & cosine scoring (plus optional class swap string)."""
    p_u = safe_unit(pred_q)
    sim = p_u @ target_q.T
    diag = np.diag(sim)
    ahead = np.sum(sim > diag[:, None] + tol, axis=1).astype(int)
    tied = np.sum(np.abs(sim - diag[:, None]) <= tol, axis=1).astype(int)
    if pair_ij is not None and len(pair_ij[0]) > 0:
        i0, j0 = pair_ij
        margin = (sim[i0, i0] + sim[j0, j0]) - (sim[i0, j0] + sim[j0, i0])
        swaps = "".join("2" if m > tol else ("0" if m < -tol else "1") for m in margin)
    else:
        swaps = ""
    return dict(ahead=ahead.tolist(), tied=tied.tolist(), cos=diag.tolist(), swaps=swaps)


def residualize_d1(d1_all, nuisance_all, tr, te, seed):
    """Reference-only 9-covariate residualization + row-L2-normalization + reference cyclic sham."""
    res = v1.TrainOnly2DSizeResidualizer()
    res.fit(d1_all[tr], nuisance_all[tr])
    b_tr = safe_unit(res.transform(d1_all[tr], nuisance_all[tr]))
    b_te = safe_unit(res.transform(d1_all[te], nuisance_all[te]))
    n = len(tr)
    cycle = np.random.default_rng([int(seed), 302]).permutation(n)
    perm = np.empty(n, dtype=int)
    perm[cycle] = np.roll(cycle, 1)
    require(not np.any(perm == np.arange(n)), "D1 sham permutation has fixed point")
    return b_tr, b_te, b_tr[perm].copy()


def _build_all_arms_for_split(
    inputs, d1_3d, d1_graph, nuisance, tr, te, seed, *,
    is_pilot=False, include_part_a_extras=False, need_kpca=True
):
    """Construct all 28 core arms (+ 5 Part-A extras) using strictly reference-only structure."""
    n_tr = len(tr)
    s_tt, s_qt, s_diag0 = dense_e7c_blocks(inputs, tr, te)
    full_min_eig = float(np.linalg.eigvalsh(s_tt).min())
    require(full_min_eig >= -1e-10, f"Full E7c kernel not PSD: {full_min_eig}")
    init = np.random.default_rng(int(seed)).standard_normal((n_tr, WIDTH))

    # 1. Historical sparse top-25 bath & autonomous CLR (M3D-18 parity)
    kt_sp, _, cross_sp = representations.blocks(s_diag0)
    cross_sp_tr, cross_sp_te = cross_sp[:n_tr], cross_sp[n_tr:]
    _, bath_sp = solve_coherence_capital_lohe(kt_sp, dim=WIDTH, p=0.5, steps=INIT_STEPS,
                                              seed=int(seed), Z_init=init)
    require(bath_sp.monotone_legal, "Sparse 2D bath failed legality")
    u0_sp = bath_sp.Z_anchors.copy()
    lam_sp, iphi_sp = initial_crowding(kt_sp, u0_sp)
    sup_sp = extract_support(kt_sp)

    z_sp_tr = insert(cross_sp_tr, bath_sp)
    live_sp_edges = sweep.query_edges(cross_sp_te, bath_sp, 8)
    z_sp_live_te = insert(live_sp_edges, bath_sp)
    z_sp_fixed_te = insert(cross_sp_te, bath_sp)

    dummy_v = np.ones((n_tr, 1), dtype=np.float64)
    dummy_sup = extract_support(np.zeros((n_tr, n_tr), dtype=np.float64))
    sp_auto_live = evolve_two_sheet(sup_sp, u0_sp, lam_sp, dummy_sup, dummy_v, 1.0, 0.0, mode="autonomous")
    sp_auto_froz = evolve_two_sheet(sup_sp, u0_sp, lam_sp, dummy_sup, dummy_v, 1.0, 0.0, mode="autonomous_frozen_k")
    require(sp_auto_live["diag"]["certified"] and sp_auto_froz["diag"]["certified"],
            "Sparse autonomous failed certification")

    # 2. Dense construction: diagonal-zero degree-normalized vs centered diagonal-1 equilibrium
    kt_deg, ctr_deg, cte_deg = full_degree_blocks(s_tt, s_qt)
    _, bath_deg = solve_coherence_capital_lohe(kt_deg, dim=WIDTH, p=0.5, steps=INIT_STEPS,
                                               seed=int(seed), Z_init=init, center_K=False)
    require(bath_deg.monotone_legal, "Dense degree-normalized bath failed legality")
    z_deg_tr, z_deg_te = insert(ctr_deg, bath_deg), insert(cte_deg, bath_deg)

    u0_d, c_tt, col_m, grand_m, scale_d, lam_d, iphi_d, eq_meta = solve_dense_equilibrium(
        s_tt, seed=int(seed), dim=WIDTH, steps=INIT_STEPS, center_k=True
    )
    k_tr_cent, k_te_cent = center_dense_cross(s_tt, s_qt, c_tt, col_m, grand_m, scale_d)
    z_eq_tr, z_eq_te = insert_dense_into_bath(k_tr_cent, k_te_cent, u0_d, lam_d, iphi_d)

    # 3. Dense centered-alignment living CLR + synchronized mesh controls
    sup_d = extract_dense_support(s_tt, scale_d)
    live_d = evolve_full_field(sup_d, u0_d, lam_d, mode="live", record_schedule=True)
    froz_d = evolve_full_field(sup_d, u0_d, lam_d, mode="frozen", track_shadow=True)
    mesh_synced = False
    if live_d["mesh"] != froz_d["mesh"]:
        common_mesh = merge_time_meshes(live_d["mesh"], froz_d["mesh"])
        live_d = evolve_full_field(sup_d, u0_d, lam_d, mode="live", dt_mesh=common_mesh, record_schedule=True)
        froz_d = evolve_full_field(sup_d, u0_d, lam_d, mode="frozen", dt_mesh=common_mesh, track_shadow=True)
        mesh_synced = True
    require(live_d["certified"] and froz_d["certified"], "Dense living/frozen failed certification")
    require(len(live_d["mesh"]) == len(froz_d["mesh"])
            and np.allclose(live_d["mesh"], froz_d["mesh"], atol=1e-13, rtol=0.0),
            "Synchronized dense mesh mismatch between live and frozen trajectories")
    require(len(live_d["schedule"]) == len(froz_d["shadow_schedule"]), "Dense schedule length mismatch")

    pilot_refine = None
    if is_pilot:
        ref_d = evolve_full_field(sup_d, u0_d, lam_d, mode="live", steps=REFINE_STEPS)
        require(ref_d["certified"], "Pilot 64-step refinement failed certification")
        g_32 = live_d["U"] @ live_d["U"].T
        g_64 = ref_d["U"] @ ref_d["U"].T
        pilot_refine = dict(
            dU_32v64=float(np.max(np.abs(live_d["U"] - ref_d["U"]))),
            dx_32v64=float(np.max(np.abs(live_d["x"] - ref_d["x"]))),
            dG_32v64=float(np.max(np.abs(g_32 - g_64))),
            dF_32v64=float(abs(live_d["F_final"] - ref_d["F_final"])),
            ref_min_D_lower=float(ref_d["min_D_lower"]),
            ref_bisections=int(ref_d["n_bisections"]),
        )

    live_sched = live_d["schedule"]
    shad_scores = [(s[1], s[2], s[3]) for s in froz_d["shadow_schedule"]]
    w0_vec = sup_d.env * AMP_INIT
    marks_r0 = make_edge_marks(len(w0_vec), int(seed), 601)
    marks_fr = make_edge_marks(len(w0_vec), int(seed), 602)

    gain_sched = build_dense_gain_schedule(sup_d, live_sched)
    rank0_sched, _ = build_dense_rank_schedule(live_sched, [(w0_vec, w0_vec, w0_vec)] * len(live_sched),
                                               marks_r0, tie_avg=False)
    frozrank_sched, _ = build_dense_rank_schedule(live_sched, shad_scores, marks_fr, tie_avg=False)
    tieavg_sched, tieavg_sq_disc = build_dense_rank_schedule(live_sched, shad_scores, marks_fr, tie_avg=True)

    gain_d = evolve_full_field(sup_d, u0_d, lam_d, mode="prescribed", k_schedule=gain_sched)
    rank0_d = evolve_full_field(sup_d, u0_d, lam_d, mode="prescribed", k_schedule=rank0_sched)
    frozrank_d = evolve_full_field(sup_d, u0_d, lam_d, mode="prescribed", k_schedule=frozrank_sched)
    tieavg_d = evolve_full_field(sup_d, u0_d, lam_d, mode="prescribed", k_schedule=tieavg_sched)

    # Free dense trajectory schedules immediately to keep peak RAM minimal
    del live_sched, shad_scores, gain_sched, rank0_sched, frozrank_sched, tieavg_sched
    live_d.pop("schedule", None)
    froz_d.pop("shadow_schedule", None)

    z_live_tr, z_live_te = insert_dense_into_bath(k_tr_cent, k_te_cent, live_d["U"], lam_d, iphi_d)
    z_froz_tr, z_froz_te = insert_dense_into_bath(k_tr_cent, k_te_cent, froz_d["U"], lam_d, iphi_d)
    z_gain_tr, z_gain_te = insert_dense_into_bath(k_tr_cent, k_te_cent, gain_d["U"], lam_d, iphi_d)
    z_r0_tr, z_r0_te = insert_dense_into_bath(k_tr_cent, k_te_cent, rank0_d["U"], lam_d, iphi_d)
    z_fr_tr, z_fr_te = insert_dense_into_bath(k_tr_cent, k_te_cent, frozrank_d["U"], lam_d, iphi_d)
    z_ta_tr, z_ta_te = insert_dense_into_bath(k_tr_cent, k_te_cent, tieavg_d["U"], lam_d, iphi_d)

    # Coordinate arms (evaluated by 256D PCA+Procrustes for language and 10-NN on Z_te @ Z_tr^T for classes)
    coord_arms = {
        "sparse_live_2d": (z_sp_tr, z_sp_live_te),
        "sparse_fixed_2d": (z_sp_tr, z_sp_fixed_te),
        "sparse_autonomous": insert_into_bath(cross_sp_tr, cross_sp_te, sp_auto_live["U"], lam_sp, iphi_sp),
        "sparse_autonomous_frozen_k": insert_into_bath(cross_sp_tr, cross_sp_te, sp_auto_froz["U"], lam_sp, iphi_sp),
        "full_degree_fixed": (z_deg_tr, z_deg_te),
        "full_centered_equilibrium": (z_eq_tr, z_eq_te),
        "full_coherence_live": (z_live_tr, z_live_te),
        "full_coherence_frozen": (z_froz_tr, z_froz_te),
        "full_coherence_gain": (z_gain_tr, z_gain_te),
        "full_coherence_rank0": (z_r0_tr, z_r0_te),
        "full_coherence_frozrank": (z_fr_tr, z_fr_te),
        "full_coherence_frozrank_tieavg": (z_ta_tr, z_ta_te),
        "static_profile_full": (safe_unit(k_tr_cent), safe_unit(k_te_cent)),
    }

    diag0_meta = None
    if include_part_a_extras:
        s_tt_d0 = s_tt.copy()
        np.fill_diagonal(s_tt_d0, 0.0)
        u0_d0, c_d0, col_d0, grand_d0, sc_d0, lam_d0, iphi_d0, diag0_meta = solve_dense_equilibrium(
            s_tt_d0, seed=int(seed), dim=WIDTH, steps=INIT_STEPS, center_k=True
        )
        ktr_d0, kte_d0 = center_dense_cross(s_tt_d0, s_qt, c_d0, col_d0, grand_d0, sc_d0)
        coord_arms["full_centered_diag0_eq"] = insert_dense_into_bath(ktr_d0, kte_d0, u0_d0, lam_d0, iphi_d0)

    # 4. Pure 24D D1 Schur-product fusion arms (sparse & dense bases)
    b3_tr, b3_te, b3_sham_tr = residualize_d1(d1_3d, nuisance, tr, te, seed)
    bg_tr, bg_te, _ = residualize_d1(d1_graph, nuisance, tr, te, seed)

    schur_arms = {}
    for prefix, (zb_tr, zb_te) in (
        ("sparse_d1", (z_sp_tr, z_sp_live_te)),
        ("full_d1", (z_live_tr, z_live_te)),
    ):
        for tag, (bt, bq) in (("3d", (b3_tr, b3_te)), ("graph", (bg_tr, bg_te)), ("sham", (b3_sham_tr, b3_te))):
            b_all = np.vstack([bt, bq])
            k_tt_s, k_qt_s = schur_kernels(zb_tr, zb_te, b_all)
            if need_kpca:
                a_tr_s, a_te_s, rk_s = kpca_frame(k_tt_s, k_qt_s, width=WIDTH)
                require(rk_s >= WIDTH, f"Short Schur KPCA rank {rk_s} on {prefix}_{tag}")
            else:
                a_tr_s, a_te_s = None, None
            schur_arms[f"{prefix}_{tag}"] = (a_tr_s, a_te_s, k_qt_s)

    # 5. Direct full-field static solvers
    w_nw_qt = s_qt / np.maximum(s_qt.sum(axis=1, keepdims=True), 1e-30)
    kridge_full_solvers = _prepare_ridge_solvers(s_tt, s_qt)
    bath_gram_tt = z_live_tr @ z_live_tr.T
    bath_gram_qt = z_live_te @ z_live_tr.T
    ridge_bath_solvers = _prepare_ridge_solvers(bath_gram_tt, bath_gram_qt)
    kridge_b_solvers = None
    if include_part_a_extras:
        kridge_b_solvers = _prepare_ridge_solvers(kt_sp @ kt_sp.T, cross_sp_te @ kt_sp.T)

    # 6. Physical diagnostics (outcome-blind)
    bdiag = dense_bond_diagnostics(sup_d, s_tt, u0_d, live_d, froz_d, z_live_tr, z_froz_tr)
    ctrl_frob_ratios = {
        name: float(run["centered_w_frob"] / max(live_d["centered_w_frob"], 1e-30))
        for name, run in (("frozen", froz_d), ("gain", gain_d), ("rank0", rank0_d),
                          ("frozrank", frozrank_d), ("tieavg", tieavg_d))
    }
    ctrl_ext_work = {
        name: dict(
            align=float(run["ext_work_align"]),
            maint_delta=float(run["ext_maint_delta"]),
            net_F=float(run["ext_work_net_F"]),
            x_min=float(run["x_min"]),
            x_max=float(run["x_max"]),
        )
        for name, run in (("gain", gain_d), ("rank0", rank0_d),
                          ("frozrank", frozrank_d), ("tieavg", tieavg_d))
    }
    diagnostics = dict(
        full_e7c_min_eig=full_min_eig,
        eq_meta=eq_meta,
        diag0_meta=diag0_meta,
        mesh_synced=mesh_synced,
        live_certified=bool(live_d["certified"]),
        froz_certified=bool(froz_d["certified"]),
        live_min_D_lower=float(live_d["min_D_lower"]),
        froz_min_D_lower=float(froz_d["min_D_lower"]),
        live_dF_total=float(live_d["dF_total"]),
        froz_dF_total=float(froz_d["dF_total"]),
        live_bisections=int(live_d["n_bisections"]),
        froz_bisections=int(froz_d["n_bisections"]),
        live_pr_raw=float(live_d["pr_raw"]),
        live_pr_centered=float(live_d["pr_centered"]),
        live_u_mean_sq=float(live_d["u_mean_sq"]),
        froz_pr_raw=float(froz_d["pr_raw"]),
        froz_pr_centered=float(froz_d["pr_centered"]),
        centered_w_frob_live=float(live_d["centered_w_frob"]),
        ctrl_centered_frob_ratios=ctrl_frob_ratios,
        ctrl_ext_work=ctrl_ext_work,
        tieavg_max_sq_disc=float(tieavg_sq_disc),
        pilot_refine=pilot_refine,
        bond=bdiag,
        sparse_auto_certified=bool(sp_auto_live["diag"]["certified"] and sp_auto_froz["diag"]["certified"]),
    )

    return dict(
        coord_arms=coord_arms,
        schur_arms=schur_arms,
        w_nw_qt=w_nw_qt,
        kridge_full_solvers=kridge_full_solvers,
        ridge_bath_solvers=ridge_bath_solvers,
        kridge_b_solvers=kridge_b_solvers,
        diagnostics=diagnostics,
    )


def _score_classes_for_split(built, y_tr, n_classes, pools_dict):
    """Evaluate 10-NN, NW smoothing, and kernel/coordinate ridge class predictions across pools."""
    classes_out = {}
    for arm, (z_tr, z_te) in built["coord_arms"].items():
        sim = z_te @ z_tr.T
        classes_out[arm] = {p: sweep.predict(sim[:, :sz], y_tr[:sz]).tolist() for p, sz in pools_dict.items()}
    for arm, (_, _, k_qt) in built["schur_arms"].items():
        classes_out[arm] = {p: sweep.predict(k_qt[:, :sz], y_tr[:sz]).tolist() for p, sz in pools_dict.items()}

    # Static NW & ridge predictions (on full available pool; for subpools fit on prefix if requested)
    full_n = len(y_tr)
    y_oh = np.zeros((full_n, n_classes), dtype=np.float64)
    y_oh[np.arange(full_n), y_tr] = 1.0
    valid_full = np.unique(y_tr)

    # NW smoothing
    nw_preds = {}
    for p, sz in pools_dict.items():
        w_sub = built["w_nw_qt"][:, :sz]
        w_sub = w_sub / np.maximum(w_sub.sum(axis=1, keepdims=True), 1e-30)
        nw_preds[p] = _class_argmax_from_scores(w_sub @ y_oh[:sz], np.unique(y_tr[:sz]))
    classes_out["static_nw_full"] = nw_preds

    # Kernel ridge & bath-coordinate ridge (use full available pool for available; prefix for fixed_labels)
    def eval_solvers(prefix, solvers, raw_tt_qt_fn=None):
        for tag, solver in solvers.items():
            arm = f"{prefix}_{tag}"
            preds = {}
            for p, sz in pools_dict.items():
                if sz == full_n:
                    scores_q = _ridge_predict(solver, y_oh)
                    preds[p] = _class_argmax_from_scores(scores_q, valid_full)
                else:
                    # Refit prefix ridge solver cleanly without leakage
                    k_tt_sub, k_qt_sub = raw_tt_qt_fn(sz)
                    sub_sol = _prepare_ridge_solvers(k_tt_sub, k_qt_sub)[tag]
                    scores_q = _ridge_predict(sub_sol, y_oh[:sz])
                    preds[p] = _class_argmax_from_scores(scores_q, np.unique(y_tr[:sz]))
            classes_out[arm] = preds

    return classes_out, eval_solvers, y_oh


def trial_part_a(data, fold, draw):
    """Execute one locked Part-A split (1,011 FDA cohort) with exact M3D-17/M3D-18 parity."""
    meta, matrices, names, targets, d1_3d, d1_graph, nuisance = data
    old = json.loads((BASE / f"fold{fold}_draw{draw}.json").read_bytes())
    tr, te, seed = np.array(old["train"][:N_A]), np.array(old["test"]), int(old["seed"])
    y, g = np.asarray(meta["labels"]), np.asarray(meta["groups"])
    ij = sweep.pairs(y[te], g[te])
    require(np.column_stack((te[ij[0]], te[ij[1]])).tolist() == old["pairs"], "Part-A pair order mismatch")

    built = _build_all_arms_for_split(
        matrices, d1_3d, d1_graph, nuisance, tr, te, seed,
        is_pilot=(fold == 0 and draw == 0), include_part_a_extras=True,
    )
    # Exact Part-A sparse_live_2d parity check against archived M2D-01/M3D-02/M3D-18
    z_sp_tr, z_sp_live_te = built["coord_arms"]["sparse_live_2d"]
    s_tt, s_qt, s_diag0 = dense_e7c_blocks(matrices, tr, te)
    kt_sp, _, cross_sp = representations.blocks(s_diag0)
    cross_sp_te = cross_sp[N_A:]

    classes_out, eval_solvers, _ = _score_classes_for_split(built, y[tr], len(meta["classes"]), POOLS)
    eval_solvers("static_kridge_full", built["kridge_full_solvers"],
                 lambda sz: (s_tt[:sz, :sz], s_qt[:, :sz]))
    z_live_tr, z_live_te = built["coord_arms"]["full_coherence_live"]
    eval_solvers("static_ridge_bath", built["ridge_bath_solvers"],
                 lambda sz: (z_live_tr[:sz] @ z_live_tr[:sz].T, z_live_te @ z_live_tr[:sz].T))
    eval_solvers("static_kridge_b", built["kridge_b_solvers"],
                 lambda sz: (kt_sp[:sz] @ kt_sp[:sz].T, cross_sp_te @ kt_sp[:sz].T))

    # Language readouts using exact historical native-radius candidate_axes parity (M3D-02/17/18)
    target_fits = {}
    for tname, y_mat in targets.items():
        x_tr = y_mat[tr]
        fit = project(x_tr, y_mat[te])
        require(fit[2] >= WIDTH, f"Part-A short {tname} chart rank {fit[2]}")
        c_full = frame(fit, WIDTH)[0]
        centered = y_mat[te] - x_tr.mean(axis=0)
        q_full = candidate_axes(centered, fit[1][:, :WIDTH])
        target_fits[tname] = (c_full, q_full)

    scores_out = {}
    for arm, (z_tr, z_te) in built["coord_arms"].items():
        fit_src = project(z_tr, z_te)
        require(fit_src[2] >= WIDTH, f"Part-A short source chart rank for {arm}: {fit_src[2]}")
        a_tr, a_te = frame(fit_src, WIDTH)
        scores_out[arm] = {}
        for tname, (c_full, q_full) in target_fits.items():
            scores_out[arm][tname] = score(a_te @ rotate(a_tr, c_full), q_full, ij)

    for arm, (a_tr, a_te, _) in built["schur_arms"].items():
        scores_out[arm] = {}
        for tname, (c_full, q_full) in target_fits.items():
            scores_out[arm][tname] = score(a_te @ rotate(a_tr, c_full), q_full, ij)

    # Static NW & ridge language readouts
    scores_out["static_nw_full"] = {}
    for tname, (c_full, q_full) in target_fits.items():
        pred = safe_unit(built["w_nw_qt"] @ c_full)
        scores_out["static_nw_full"][tname] = score(pred, q_full, ij)

    for prefix, solvers in (
        ("static_kridge_full", built["kridge_full_solvers"]),
        ("static_ridge_bath", built["ridge_bath_solvers"]),
        ("static_kridge_b", built["kridge_b_solvers"]),
    ):
        for tag, solver in solvers.items():
            arm = f"{prefix}_{tag}"
            scores_out[arm] = {}
            for tname, (c_full, q_full) in target_fits.items():
                pred = safe_unit(_ridge_predict(solver, c_full))
                scores_out[arm][tname] = score(pred, q_full, ij)

    # Exact historical spelling-only reference control (matching reciprocal_transfer.py)
    spell_mat = names[np.ix_(np.r_[tr, te], tr)]
    sp_fit = project(spell_mat[:N_A], spell_mat[N_A:])
    require(sp_fit[2] >= WIDTH, f"Part-A short spelling chart rank {sp_fit[2]}")
    sp_a, sp_b = frame(sp_fit, WIDTH)
    scores_out["spelling"] = {
        tname: score(sp_b @ rotate(sp_a, c_full), q_full, ij)
        for tname, (c_full, q_full) in target_fits.items()
    }

    return dict(
        cohort="A",
        fold=int(fold),
        draw=int(draw),
        seed=int(seed),
        train=tr.tolist(),
        test=te.tolist(),
        pairs=old["pairs"],
        classes=classes_out,
        scores=scores_out,
        diagnostics=built["diagnostics"],
    )


def trial_part_b1(data, fold, draw):
    """Execute one locked Part-B1 split (fresh ChEMBL single-ATC2 pharmacology, all available refs)."""
    cohort, matrices = data
    y = np.asarray(cohort["labels"], dtype=int)
    g = np.asarray(cohort["groups"], dtype=int)
    folds = np.asarray(cohort["folds"], dtype=int)
    d1_3d = np.asarray(cohort["d1_3d"], dtype=np.float64)
    d1_graph = np.asarray(cohort["d1_graph"], dtype=np.float64)
    nuisance = np.asarray(cohort["nuisance"], dtype=np.float64)

    te = np.flatnonzero(folds == fold)
    pool = np.flatnonzero(folds != fold)
    seed = 20261214 + 5 * draw + fold
    tr = np.random.default_rng(seed).permutation(pool)  # all available references per fold
    require(len(tr) == len(pool) and not np.intersect1d(g[te], g[tr]).size, "B1 split leakage")
    ij = sweep.pairs(y[te], g[te])
    pairs = np.column_stack((te[ij[0]], te[ij[1]])).tolist()

    built = _build_all_arms_for_split(
        matrices, d1_3d, d1_graph, nuisance, tr, te, seed,
        is_pilot=(fold == 0 and draw == 0), include_part_a_extras=False, need_kpca=False,
    )
    pools_b1 = {"available": len(tr)}
    classes_out, eval_solvers, _ = _score_classes_for_split(built, y[tr], len(cohort["classes"]), pools_b1)
    eval_solvers("static_kridge_full", built["kridge_full_solvers"])
    eval_solvers("static_ridge_bath", built["ridge_bath_solvers"])

    # Secondary diagnostic: per-query 10-NN true-class vote fraction
    n_cls = len(cohort["classes"])
    sec_out = {}
    for arm, (z_tr, z_te) in built["coord_arms"].items():
        sim = z_te @ z_tr.T
        top10 = np.argpartition(-sim, 10, axis=1)[:, :10]
        votes = np.zeros((len(te), n_cls), dtype=np.float64)
        for qi in range(len(te)):
            for idx_k in top10[qi]:
                votes[qi, y[tr[idx_k]]] += 1.0
        sec_out[arm] = dict(true_vote_frac=(votes[np.arange(len(te)), y[te]] / 10.0).tolist())

    for arm, (_, _, k_qt) in built["schur_arms"].items():
        top10 = np.argpartition(-k_qt, 10, axis=1)[:, :10]
        votes = np.zeros((len(te), n_cls), dtype=np.float64)
        for qi in range(len(te)):
            for idx_k in top10[qi]:
                votes[qi, y[tr[idx_k]]] += 1.0
        sec_out[arm] = dict(true_vote_frac=(votes[np.arange(len(te)), y[te]] / 10.0).tolist())

    return dict(
        cohort="B1",
        fold=int(fold),
        draw=int(draw),
        seed=int(seed),
        train=tr.tolist(),
        test=te.tolist(),
        pairs=pairs,
        classes=classes_out,
        secondary=sec_out,
        diagnostics=built["diagnostics"],
    )


def trial_part_b2(data, fold, draw):
    """Execute one locked Part-B2 split (fresh orientation Qwen2.5-7B + ZeroNN, N=768 refs)."""
    cohort, matrices, targets = data
    g = np.asarray(cohort["groups"], dtype=int)
    folds = np.asarray(cohort["folds"], dtype=int)
    d1_3d = np.asarray(cohort["d1_3d"], dtype=np.float64)
    d1_graph = np.asarray(cohort["d1_graph"], dtype=np.float64)
    nuisance = np.asarray(cohort["nuisance"], dtype=np.float64)
    names = [r["subject"] for r in cohort["rows"]]

    te = np.flatnonzero(folds == fold)
    pool = np.flatnonzero(folds != fold)
    seed = 20261214 + 5 * draw + fold
    tr = np.random.default_rng(seed).permutation(pool)[:cohort["n_refs_drawn"]]
    require(len(tr) == cohort["n_refs_drawn"] and not np.intersect1d(g[te], g[tr]).size, "B2 split leakage")

    built = _build_all_arms_for_split(
        matrices, d1_3d, d1_graph, nuisance, tr, te, seed,
        is_pilot=(fold == 0 and draw == 0), include_part_a_extras=False,
    )

    # Fresh reference-only 256D target charts (Qwen2.5-7B native-radius, ZeroNN post-projection)
    chart_qwen = fit_dual_target_chart(targets["qwen"][tr], targets["qwen"][te], dim=WIDTH, post_proj_unit=False)
    chart_zero = fit_dual_target_chart(targets["zeronn"][tr], targets["zeronn"][te], dim=WIDTH, post_proj_unit=True)
    q_target_spell, spell_pred_qwen = fit_b2_spelling_adjusted_qwen(
        [names[i] for i in tr], [names[i] for i in te], chart_qwen
    )

    c_q, q_q = chart_qwen["c_tr"], chart_qwen["q_target"]
    c_z, q_z = chart_zero["c_tr"], chart_zero["q_target"]

    scores_out = {}

    def _eval_pred_all(arm, pred_q, pred_z):
        scores_out[arm] = dict(
            qwen=score_language_predictions(pred_q, q_q),
            qwen_spell=score_language_predictions(pred_q, q_target_spell),
            zeronn=score_language_predictions(pred_z, q_z),
        )

    for arm, (z_tr, z_te) in built["coord_arms"].items():
        src = fit_dual_target_chart(z_tr, z_te, dim=WIDTH, post_proj_unit=True)
        a_tr, a_te = src["c_tr"], src["q_target"]
        _eval_pred_all(arm, a_te @ rotate(a_tr, c_q), a_te @ rotate(a_tr, c_z))

    for arm, (a_tr, a_te, _) in built["schur_arms"].items():
        _eval_pred_all(arm, a_te @ rotate(a_tr, c_q), a_te @ rotate(a_tr, c_z))

    # Static NW & ridge language readouts
    _eval_pred_all("static_nw_full", built["w_nw_qt"] @ c_q, built["w_nw_qt"] @ c_z)
    for prefix, solvers in (
        ("static_kridge_full", built["kridge_full_solvers"]),
        ("static_ridge_bath", built["ridge_bath_solvers"]),
    ):
        for tag, solver in solvers.items():
            arm = f"{prefix}_{tag}"
            _eval_pred_all(arm, _ridge_predict(solver, c_q), _ridge_predict(solver, c_z))

    # Spelling-only control (for both Qwen and ZeroNN)
    sp_codes = spelling_codes([names[i] for i in np.r_[tr, te]], len(tr))
    sp_chart = fit_dual_target_chart(sp_codes[:len(tr)], sp_codes[len(tr):],
                                     dim=WIDTH, post_proj_unit=True)
    sp_pred_z = sp_chart["q_target"] @ rotate(sp_chart["c_tr"], c_z)
    _eval_pred_all("spelling", spell_pred_qwen, sp_pred_z)

    built["diagnostics"]["qwen_chart_rank"] = int(chart_qwen["rank"])
    built["diagnostics"]["zeronn_chart_rank"] = int(chart_zero["rank"])

    return dict(
        cohort="B2",
        fold=int(fold),
        draw=int(draw),
        seed=int(seed),
        train=tr.tolist(),
        test=te.tolist(),
        scores=scores_out,
        diagnostics=built["diagnostics"],
    )
