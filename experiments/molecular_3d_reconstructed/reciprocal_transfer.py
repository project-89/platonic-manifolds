"""M3D-18 Transfer. Reciprocal cross-modal two-sheet dynamics, causal controls & S1-S5 static suite."""

import gzip
import json
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from experiments.molecular_2d_alignment.align import frame, project, rotate, score
from experiments.molecular_2d_alignment.language import unit
from experiments.molecular_2d_geometry import representations
from experiments.molecular_2d_scaling import sweep
from zero_nn.coherence_capital import (insert_online_coherence_capital as insert,
                                       solve_coherence_capital_lohe)

from .adapter import RESULTS, require
from .coverage import v1
from .geometry_summary import POOLS
from .geometry_transfer import BASE, N, WIDTH, candidate_axes, check_parity
from .living3d_transfer import kpca_frame, schur_kernels
from .reciprocal_physics import (AMP_INIT, D_ATC, REFINE_STEPS, RHO, STEPS,
                                 build_env_p, build_env_q, build_gain_schedule,
                                 build_rank_schedule, evolve_two_sheet,
                                 extract_support, initial_crowding,
                                 insert_into_bath, make_edge_marks, sham_env)

RIDGE_GRID = (("g001", 0.01), ("g01", 0.1), ("g1", 1.0), ("g10", 10.0))

ENV_EVOL_SUFFIXES = (
    "recip_live",
    "oneway_clamped",
    "oneway_evolving",
    "recip_frozen_k",
    "recip_frozen_l",
    "recip_frozen_both",
    "recip_gain_k",
    "recip_rank0_k",
    "recip_frozrank_k",
    "recip_frozrank_tieavg_k",
    "recip_sham",
)

STATIC_SHARED_ARMS = (
    "static_nw",
    "static_profile",
    *(f"static_ridge_{tag}" for tag, _ in RIDGE_GRID),
    *(f"static_kridge_b_{tag}" for tag, _ in RIDGE_GRID),
    *(f"static_kridge_full_{tag}" for tag, _ in RIDGE_GRID),
)


def env_static_arms(env):
    return (
        f"{env}_static_env_smooth",
        *(f"{env}_static_env_ridge_{tag}" for tag, _ in RIDGE_GRID),
    )


def env_mandatory_comparators(env):
    return (
        "live_2d",
        "fixed_2d",
        "autonomous",
        f"{env}_oneway_clamped",
        f"{env}_oneway_evolving",
        f"{env}_recip_frozen_k",
        f"{env}_recip_frozen_l",
        f"{env}_recip_frozen_both",
        f"{env}_recip_gain_k",
        f"{env}_recip_rank0_k",
        f"{env}_recip_frozrank_k",
        f"{env}_recip_sham",
        *STATIC_SHARED_ARMS,
        *env_static_arms(env),
    )


SCHUR_SENS_ARMS = (
    "schur_live_2d_3d",
    "schur_live_2d_graph",
    "schur_autonomous_3d",
    "schur_autonomous_graph",
    "schur_q_recip_live_3d",
    "schur_q_recip_live_graph",
    "schur_p_recip_live_3d",
    "schur_p_recip_live_graph",
)

SHUFFLE_ARMS = ("live_2d", "autonomous", "q_recip_live", "p_recip_live")


def safe_unit(x):
    """Row-L2-normalize with safe zero-row handling (never returns NaN)."""
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(norms > 1e-12, x / np.maximum(norms, 1e-12), 0.0)


def load_archived_3d_blocks():
    """Load hash-verified archived M3D-17 safe_3d, safe_graph, and nuisance arrays."""
    raw = json.loads(gzip.decompress((RESULTS / "schur3d01/features.json.gz").read_bytes()))
    feats = {
        "safe_3d": np.asarray(raw["features"]["safe_3d"], dtype=np.float64),
        "safe_graph": np.asarray(raw["features"]["safe_graph"], dtype=np.float64),
    }
    nuisance = np.asarray(raw["nuisance"], dtype=np.float64)
    require(feats["safe_3d"].shape == (1011, 49) and feats["safe_graph"].shape == (1011, 49)
            and nuisance.shape == (1011, 9), "Archived M3D-17 block shape mismatch")
    return feats, nuisance


def _center_kernel(k_tt, k_qt):
    """Reference-only double centering of a PSD Gram matrix and query cross-block."""
    col_mean = k_tt.mean(axis=0, keepdims=True)
    grand = float(k_tt.mean())
    kc_tt = k_tt - col_mean - col_mean.T + grand
    kc_tt = 0.5 * (kc_tt + kc_tt.T)
    kc_qt = k_qt - k_qt.mean(axis=1, keepdims=True) - col_mean + grand
    return kc_tt, kc_qt


def _prepare_ridge_solvers(k_tt, k_qt):
    """Pre-factor (Kc_tt + gamma I) across the 4-point scale-normalized ridge grid."""
    kc_tt, kc_qt = _center_kernel(k_tt, k_qt)
    n = len(kc_tt)
    tr_scale = float(np.trace(kc_tt)) / max(n, 1)
    require(tr_scale > 1e-12 and np.isfinite(tr_scale), "Degenerate ridge kernel trace")
    solvers = {}
    eye = np.eye(n, dtype=np.float64)
    for tag, mult in RIDGE_GRID:
        gamma = mult * tr_scale
        cf = cho_factor(kc_tt + gamma * eye, lower=True, check_finite=False)
        solvers[tag] = (cf, kc_qt)
    return solvers


def _ridge_predict(solver, y_tr):
    cf, kc_qt = solver
    y_mean = y_tr.mean(axis=0, keepdims=True)
    alpha = cho_solve(cf, y_tr - y_mean, check_finite=False)
    return y_mean + kc_qt @ alpha


def _class_argmax_from_scores(scores_q, valid_classes):
    """Predict class IDs via argmax restricted to classes present in the labeled pool."""
    mask = np.full(scores_q.shape[1], -np.inf, dtype=np.float64)
    mask[valid_classes] = 0.0
    return np.argmax(scores_q + mask[None, :], axis=1).tolist()


def trial(data, fold, draw):
    """Execute one locked split: shared 2D init, Env Q & Env P reciprocal dynamics, controls & S1-S5."""
    meta, matrices, names, targets, feats3d, nuisance = data
    old = json.loads((BASE / f"fold{fold}_draw{draw}.json").read_bytes())
    tr, te, seed = np.array(old["train"][:N]), np.array(old["test"]), old["seed"]
    y, g = np.asarray(meta["labels"]), np.asarray(meta["groups"])
    ij = sweep.pairs(y[te], g[te])
    require(np.column_stack((te[ij[0]], te[ij[1]])).tolist() == old["pairs"], "Pair order mismatch")

    # 1. Exact historical E7c kernel and 400-step 2D Coherence Capital bath initialization
    dense = representations.kernel(matrices, "e7c", tr, te)
    kt, _, cross = representations.blocks(dense)
    cross_tr, cross_te = cross[:N], cross[N:]
    init = np.random.default_rng(seed).standard_normal((N, WIDTH))
    _, bath0 = solve_coherence_capital_lohe(kt, dim=WIDTH, p=0.5, steps=400, seed=seed, Z_init=init)
    require(bath0.monotone_legal, "Historical 2D bath failed legality")
    u0 = bath0.Z_anchors.copy()
    lam_u, i_phi_0 = initial_crowding(kt, u0)
    sup_u = extract_support(kt)

    # Exact historical live_2d and zero-time fixed_2d coordinates
    z2d_tr = insert(cross_tr, bath0)
    live_edges = sweep.query_edges(cross_te, bath0, 8)
    z2d_live_te = insert(live_edges, bath0)
    z2d_fixed_te = insert(cross_te, bath0)
    z0_check_tr, z0_check_te = insert_into_bath(cross_tr, cross_te, u0, lam_u, i_phi_0)
    zero_time_parity_err = max(
        float(np.max(np.abs(z0_check_tr - z2d_tr))),
        float(np.max(np.abs(z0_check_te - z2d_fixed_te))),
    )
    require(zero_time_parity_err < 1e-13, f"Zero-time fixed_2d parity error: {zero_time_parity_err}")

    # 2. Shared autonomous molecular evolution (beta = 0)
    dummy_v = np.ones((N, 1), dtype=np.float64)
    dummy_sup = extract_support(np.zeros((N, N), dtype=np.float64))
    auto_live = evolve_two_sheet(sup_u, u0, lam_u, dummy_sup, dummy_v, 1.0, 0.0, mode="autonomous")
    auto_froz = evolve_two_sheet(sup_u, u0, lam_u, dummy_sup, dummy_v, 1.0, 0.0, mode="autonomous_frozen_k")
    g_u0 = u0 @ u0.T
    g_af = auto_froz["U"] @ auto_froz["U"].T
    auto_frozen_drift = float(np.linalg.norm(g_af - g_u0) / max(np.linalg.norm(g_u0), 1e-12))

    # Store (z_tr, z_te) for every bath-based arm
    bath_coords = {
        "live_2d": (z2d_tr, z2d_live_te),
        "fixed_2d": (z2d_tr, z2d_fixed_te),
        "autonomous": insert_into_bath(cross_tr, cross_te, auto_live["U"], lam_u, i_phi_0),
        "autonomous_frozen_k": insert_into_bath(cross_tr, cross_te, auto_froz["U"], lam_u, i_phi_0),
    }

    # 3. Environment Q (reference Qwen L14 only) and Environment P (reference 27D ATC-2 only)
    env_specs = {
        "q": build_env_q(targets["qwen"][tr]),
        "p": build_env_p(y[tr]),
    }
    env_diags = {}
    env_v0 = {}
    w0_vec = sup_u.env * AMP_INIT
    is_pilot_split = (fold == 0 and draw == 0)

    for env_name, (v0, l0, env_meta) in env_specs.items():
        env_v0[env_name] = v0
        sup_v = extract_support(l0)
        lam_v, _ = initial_crowding(l0, v0)
        beta = RHO * float(np.sqrt(lam_u * lam_v))

        # Exact beta=0 decoupling check on pilot split
        if is_pilot_split:
            dec_chk = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, 0.0, mode="recip_live")
            require(float(np.max(np.abs(dec_chk["U"] - auto_live["U"]))) < 1e-13
                    and float(np.max(np.abs(dec_chk["x"] - auto_live["x"]))) < 1e-13,
                    f"beta=0 decoupling failed on {env_name}")

        live_r = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta,
                                  mode="recip_live", record_schedule=True)
        ow_cl = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta, mode="oneway_clamped")
        ow_ev = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta, mode="oneway_evolving")
        fr_k = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta,
                                mode="recip_frozen_k", track_shadow=True)
        fr_l = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta, mode="recip_frozen_l")
        fr_b = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta, mode="recip_frozen_both")

        # Trajectory-level prescribed-K causal controls
        live_sched = live_r["schedule"]
        gain_sched = build_gain_schedule(sup_u, live_sched)
        marks_r0 = make_edge_marks(len(w0_vec), seed, 501 if env_name == "q" else 502)
        marks_fr = make_edge_marks(len(w0_vec), seed, 503 if env_name == "q" else 504)
        rank0_sched, _ = build_rank_schedule(live_sched, [(w0_vec, w0_vec, w0_vec)] * len(live_sched),
                                             marks_r0, tie_avg=False)
        shad_scores = [(s[1], s[2], s[3]) for s in fr_k["shadow_schedule"]]
        require(len(shad_scores) == len(live_sched), "Schedule length mismatch for frozrank")
        frozrank_sched, _ = build_rank_schedule(live_sched, shad_scores, marks_fr, tie_avg=False)
        tieavg_sched, tieavg_sq_disc = build_rank_schedule(live_sched, shad_scores, marks_fr, tie_avg=True)

        gain_k = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta,
                                  mode="prescribed_k", k_schedule=gain_sched)
        rank0_k = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta,
                                   mode="prescribed_k", k_schedule=rank0_sched)
        frozrank_k = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta,
                                      mode="prescribed_k", k_schedule=frozrank_sched)
        tieavg_k = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta,
                                    mode="prescribed_k", k_schedule=tieavg_sched)

        v0_sh, l0_sh = sham_env(v0, l0, seed)
        sup_v_sh = extract_support(l0_sh)
        lam_v_sh, _ = initial_crowding(l0_sh, v0_sh)
        require(abs(lam_v_sh - lam_v) < 1e-12, "Sham changed environmental crowding scale")
        sham_r = evolve_two_sheet(sup_u, u0, lam_u, sup_v_sh, v0_sh, lam_v_sh, beta, mode="recip_live")

        runs = dict(
            recip_live=live_r,
            oneway_clamped=ow_cl,
            oneway_evolving=ow_ev,
            recip_frozen_k=fr_k,
            recip_frozen_l=fr_l,
            recip_frozen_both=fr_b,
            recip_gain_k=gain_k,
            recip_rank0_k=rank0_k,
            recip_frozrank_k=frozrank_k,
            recip_frozrank_tieavg_k=tieavg_k,
            recip_sham=sham_r,
        )
        for suffix, res in runs.items():
            bath_coords[f"{env_name}_{suffix}"] = insert_into_bath(
                cross_tr, cross_te, res["U"], lam_u, i_phi_0
            )

        # Reference-insertion Gram Frobenius difference: live vs frozen_k and live vs frozrank_k
        g_live_ins = bath_coords[f"{env_name}_recip_live"][0] @ bath_coords[f"{env_name}_recip_live"][0].T
        g_froz_ins = bath_coords[f"{env_name}_recip_frozen_k"][0] @ bath_coords[f"{env_name}_recip_frozen_k"][0].T
        g_frk_ins = bath_coords[f"{env_name}_recip_frozrank_k"][0] @ bath_coords[f"{env_name}_recip_frozrank_k"][0].T
        norm_g = max(float(np.linalg.norm(g_live_ins)), 1e-12)
        diag_entry = dict(
            env_meta=env_meta,
            n_edges_u=int(sup_u.i.size),
            n_edges_v=int(sup_v.i.size),
            **{suffix: res["diag"] for suffix, res in runs.items()},
            tieavg_max_sq_disc=float(tieavg_sq_disc),
            gram_diff_live_vs_frozen_k=float(np.linalg.norm(g_live_ins - g_froz_ins) / norm_g),
            gram_diff_live_vs_frozrank_k=float(np.linalg.norm(g_live_ins - g_frk_ins) / norm_g),
        )
        if is_pilot_split:
            ref64 = evolve_two_sheet(sup_u, u0, lam_u, sup_v, v0, lam_v, beta,
                                     mode="recip_live", steps=REFINE_STEPS)
            diag_entry["refine_32v64"] = dict(
                max_dU=float(np.max(np.abs(live_r["U"] - ref64["U"]))),
                max_dV=float(np.max(np.abs(live_r["V"] - ref64["V"]))),
                max_dx=float(np.max(np.abs(live_r["x"] - ref64["x"]))),
                max_dy=float(np.max(np.abs(live_r["y"] - ref64["y"]))),
            )
        env_diags[env_name] = diag_entry

    # 4. Build linear/KPCA charts & 10-NN class votes for all bath arms, S2, S5a, and 3D/graph Schur
    charts, ranks, classes = {}, {}, {}

    def add_linear(name, mat_tr, mat_te, width=WIDTH):
        fit = project(mat_tr, mat_te)
        ranks[name] = fit[2]
        require(fit[2] >= width, f"Short chart rank {name}: {fit[2]}")
        charts[name] = frame(fit, width)

    def add_classes(name, sim_qt):
        classes[name] = {key: sweep.predict(sim_qt[:, :m], y[tr[:m]]).tolist()
                         for key, m in POOLS.items()}

    for name, (z_tr, z_te) in bath_coords.items():
        add_linear(name, z_tr, z_te)
        add_classes(name, z_te @ z_tr.T)

    # Privileged spelling control
    spell = names[np.ix_(np.r_[tr, te], tr)]
    add_linear("spelling", spell[:N], spell[N:])

    # Secondary 3D safe_3d vs 2D safe_graph Schur sensitivity on live_2d, autonomous, q/p recip_live
    rows_all = np.r_[tr, te]
    blocks_3d = {}
    for key in ("safe_3d", "safe_graph"):
        mod = v1.TrainOnly2DSizeResidualizer().fit(feats3d[key][tr], nuisance[tr])
        blocks_3d[key] = unit(mod.transform(feats3d[key][rows_all], nuisance[rows_all]))
    for base_arm in ("live_2d", "autonomous", "q_recip_live", "p_recip_live"):
        z_tr, z_te = bath_coords[base_arm]
        for tag, blk_key in (("3d", "safe_3d"), ("graph", "safe_graph")):
            k_tt, k_qt = schur_kernels(z_tr, z_te, blocks_3d[blk_key])
            a_f, b_f, r_f = kpca_frame(k_tt, k_qt, width=WIDTH)
            arm = f"schur_{base_arm}_{tag}"
            charts[arm] = (a_f, b_f)
            ranks[arm] = r_f
            add_classes(arm, k_qt)

    # 5. Matched Static Estimator Family S1-S5 (zero living dynamics)
    x_tr = safe_unit(cross_tr)
    x_te = safe_unit(cross_te)
    w_tr = cross_tr / np.maximum(cross_tr.sum(1, keepdims=True), 1e-12)
    w_te = cross_te / np.maximum(cross_te.sum(1, keepdims=True), 1e-12)

    # S2: static_profile
    add_linear("static_profile", x_tr, x_te)
    add_classes("static_profile", x_te @ x_tr.T)

    # S5a: static environment-informed smooth representations Phi = [X, unit(W E)] / sqrt(2)
    env_phi = {}
    for env_name in ("q", "p"):
        e_mat = env_v0[env_name] - env_v0[env_name].mean(axis=0, keepdims=True)
        phi_tr = np.hstack([x_tr, safe_unit(w_tr @ e_mat)]) / np.sqrt(2.0)
        phi_te = np.hstack([x_te, safe_unit(w_te @ e_mat)]) / np.sqrt(2.0)
        env_phi[env_name] = (phi_tr, phi_te)
        arm = f"{env_name}_static_env_smooth"
        add_linear(arm, phi_tr, phi_te)
        add_classes(arm, phi_te @ phi_tr.T)

    # Pre-factor ridge kernels for S3, S4a (K^0 K^0^T), S4b (full unsparsified E7c diag=1), and S5b
    full_k_tt = dense[:N].copy()
    np.fill_diagonal(full_k_tt, 1.0)
    full_k_tt = 0.5 * (full_k_tt + full_k_tt.T)
    full_k_qt = dense[N:].copy()
    full_min_eig = float(np.linalg.eigvalsh(full_k_tt).min())
    require(full_min_eig >= -1e-10, f"Full E7c kernel not PSD: {full_min_eig}")

    b_k_tt = kt @ kt.T
    b_k_qt = cross_te @ kt.T

    ridge_families = {
        "static_ridge": _prepare_ridge_solvers(x_tr @ x_tr.T, x_te @ x_tr.T),
        "static_kridge_b": _prepare_ridge_solvers(b_k_tt, b_k_qt),
        "static_kridge_full": _prepare_ridge_solvers(full_k_tt, full_k_qt),
        "q_static_env_ridge": _prepare_ridge_solvers(env_phi["q"][0] @ env_phi["q"][0].T,
                                                     env_phi["q"][1] @ env_phi["q"][0].T),
        "p_static_env_ridge": _prepare_ridge_solvers(env_phi["p"][0] @ env_phi["p"][0].T,
                                                     env_phi["p"][1] @ env_phi["p"][0].T),
    }

    # Class predictions for S1 (static_nw) and S3/S4/S5b ridge families across both pools (128 & 768)
    y_oh = np.zeros((N, D_ATC), dtype=np.float64)
    y_oh[np.arange(N), y[tr]] = 1.0
    classes["static_nw"] = {}
    for pool_name, m in POOLS.items():
        valid_c = np.unique(y[tr[:m]])
        w_sub = cross_te[:, :m]
        w_sum = w_sub.sum(1, keepdims=True)
        w_norm = np.where(w_sum > 1e-12, w_sub / np.maximum(w_sum, 1e-12), 1.0 / m)
        classes["static_nw"][pool_name] = _class_argmax_from_scores(w_norm @ y_oh[:m], valid_c)

    # For ridge class prediction on fixed_labels (m=128) we fit strictly on tr[:128]; on available on tr[:768]
    ridge_128_kernels = {
        "static_ridge": (x_tr[:128] @ x_tr[:128].T, x_te @ x_tr[:128].T),
        "static_kridge_b": (kt[:128] @ kt[:128].T, cross_te @ kt[:128].T),
        "static_kridge_full": (full_k_tt[:128, :128], full_k_qt[:, :128]),
        "q_static_env_ridge": (env_phi["q"][0][:128] @ env_phi["q"][0][:128].T,
                               env_phi["q"][1] @ env_phi["q"][0][:128].T),
        "p_static_env_ridge": (env_phi["p"][0][:128] @ env_phi["p"][0][:128].T,
                               env_phi["p"][1] @ env_phi["p"][0][:128].T),
    }
    valid_768 = np.unique(y[tr])
    valid_128 = np.unique(y[tr[:128]])
    for fam, solvers in ridge_families.items():
        solvers_128 = _prepare_ridge_solvers(*ridge_128_kernels[fam])
        for tag, _ in RIDGE_GRID:
            arm = f"{fam}_{tag}"
            pred_768 = _ridge_predict(solvers[tag], y_oh)
            pred_128 = _ridge_predict(solvers_128[tag], y_oh[:128])
            classes[arm] = dict(
                fixed_labels=_class_argmax_from_scores(pred_128, valid_128),
                available=_class_argmax_from_scores(pred_768, valid_768),
            )

    # 6. Language alignment scoring (Qwen L14 & ZeroNN, strictly reference-only fits)
    all_score_arms = list(charts) + ["static_nw"] + [
        f"{fam}_{tag}" for fam in ridge_families for tag, _ in RIDGE_GRID
    ]
    scores = {name: {} for name in all_score_arms}
    perm = np.random.default_rng([seed, 303]).permutation(N)

    for target_name, matrix in targets.items():
        t_tr = matrix[tr]
        t_fit = project(t_tr, matrix[te])
        ranks[target_name] = t_fit[2]
        require(t_fit[2] >= WIDTH, f"Short target chart {target_name}")
        centered = matrix[te] - t_tr.mean(0)
        centered_unit = safe_unit(centered)
        radius = np.linalg.norm(t_tr - t_tr.mean(0), axis=1).mean()
        coeffs = t_fit[1][:, :WIDTH]
        c_full = frame(t_fit, WIDTH)[0]
        a_sp, b_sp = charts["spelling"]
        correction = radius * (b_sp @ rotate(a_sp, c_full))
        full_axes = candidate_axes(centered, coeffs)
        resid_axes = candidate_axes(centered, coeffs, correction)

        for name, (a_src, b_src) in charts.items():
            pred = b_src @ rotate(a_src, c_full)
            scores[name][target_name] = score(pred, full_axes, ij)
            if name in SHUFFLE_ARMS:
                scores[name][target_name + "_shuffle"] = score(
                    b_src @ rotate(a_src, c_full[perm]), full_axes, ij
                )
                scores[name][target_name + "_residual"] = score(pred, resid_axes, ij)

        # S1 direct neighborhood smoothing (256D chart & unrestricted native 1024D)
        scores["static_nw"][target_name] = score(safe_unit(w_te @ c_full), full_axes, ij)
        scores["static_nw"][target_name + "_native"] = score(
            safe_unit(w_te @ (t_tr - t_tr.mean(0))), centered_unit, ij
        )

        # S3, S4, S5b static ridge estimators (256D chart & unrestricted native 1024D)
        for fam, solvers in ridge_families.items():
            for tag, _ in RIDGE_GRID:
                arm = f"{fam}_{tag}"
                pred_256 = safe_unit(_ridge_predict(solvers[tag], c_full))
                pred_nat = safe_unit(_ridge_predict(solvers[tag], t_tr - t_tr.mean(0)))
                scores[arm][target_name] = score(pred_256, full_axes, ij)
                scores[arm][target_name + "_native"] = score(pred_nat, centered_unit, ij)

    # Exact archived parity check for live_2d
    check_parity(old, scores, classes)
    return dict(
        fold=fold,
        draw=draw,
        seed=seed,
        train=tr.tolist(),
        test=te.tolist(),
        pairs=old["pairs"],
        diagnostics=dict(
            bath0=dict(pr=float(bath0.pr), steps=int(bath0.n_accepted_steps),
                       converged=bool(bath0.converged), stop=bath0.stop_reason,
                       relative_gradient=float(bath0.final_rel_grad)),
            zero_time_parity_err=zero_time_parity_err,
            full_e7c_min_eig=full_min_eig,
            auto_frozen_drift=auto_frozen_drift,
            autonomous=auto_live["diag"],
            env=env_diags,
        ),
        ranks=ranks,
        scores=scores,
        classes=classes,
        parity=dict(class_pools=True, qwen_top10=True, zeronn_top10=True, fixed_zero_time=True),
    )
