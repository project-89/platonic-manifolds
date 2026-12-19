"""M3D-20 Transfer. Pauli-Screened Coherence Capital, Living Pauli-CLR & baselines across C1, C2, C3, and Part A."""

import json
import numpy as np
from scipy.linalg import eigh

from experiments.molecular_2d_alignment.align import rotate
from experiments.molecular_2d_geometry import representations
from experiments.molecular_2d_scaling import sweep
from zero_nn.coherence_capital import (insert_online_coherence_capital as insert,
                                       solve_coherence_capital_lohe)

from .adapter import RESULTS, require
from .fullfield_physics import (INIT_STEPS, center_dense_cross,
                                insert_dense_into_bath,
                                solve_dense_equilibrium)
from .fullfield_transfer import (fit_b2_spelling_adjusted_qwen,
                                 fit_dual_target_chart,
                                 score_language_predictions)
from .geometry_transfer import BASE, N as N_A, WIDTH as WIDTH_A
from .pauli_physics import (build_e7c_split_blocks,
                            build_pauli_living_and_controls,
                            evolve_pauli_subkernel_clr,
                            pauli_charge_centered_solve, pauli_charge_solve,
                            pauli_sparse_solve, pauli_whitened_centered_solve,
                            pauli_whitened_solve, verify_charge_ode)
from .reciprocal_transfer import (RIDGE_GRID, _class_argmax_from_scores,
                                  _prepare_ridge_solvers, _ridge_predict,
                                  safe_unit)

WIDTH_C3_PRIMARY = 128
WIDTH_C3_SENS = 256
KNN_K = 10
TIE_KNN_TOL = 1e-12

COORD_ARMS = (
    "pauli_charge_g1",
    "pauli_charge_centered",
    "pauli_whitened",
    "pauli_whitened_centered",
    "pauli_sparse_g1",
    "pauli_live_clr",
    "pauli_frozen",
    "pauli_shadow_clr",
    "pauli_gain_ctrl",
    "pauli_rank0_ctrl",
    "pauli_frozrank_ctrl",
    "pauli_frozrank_tieavg",
    "pauli_subkernel_live",
    "unscreened_profile",
    "sparse_live_2d",
    "sparse_fixed_2d",
    "full_centered_equilibrium",
)

LINEAR_PROBE_ARMS = (
    "pauli_charge_g1",
    "pauli_charge_centered",
    "pauli_live_clr",
    "pauli_frozen",
    "pauli_shadow_clr",
    "pauli_gain_ctrl",
    "pauli_rank0_ctrl",
    "pauli_frozrank_ctrl",
    "pauli_frozrank_tieavg",
    "pauli_subkernel_live",
)

ALL_ARMS = (
    *COORD_ARMS,
    "raw_sim_10nn",
    "static_nw_full",
    *(f"static_kridge_full_{tag}" for tag, _ in RIDGE_GRID),
)


def knn_regression_mean(sim_qt, y_ref, k=KNN_K, weighted=False):
    """Deterministic tie-aware k-NN regression mean (unweighted or positive-cosine weighted)."""
    n_te, n_tr = sim_qt.shape
    require(n_tr >= k, f"k-NN requires n_tr >= {k}, got {n_tr}")
    preds = np.empty(n_te, dtype=np.float64)
    for i in range(n_te):
        row = sim_qt[i]
        order = np.argsort(-row, kind="mergesort")
        s_ord = row[order]
        thresh = s_ord[k - 1]
        strictly_above = np.flatnonzero(s_ord > thresh + TIE_KNN_TOL)
        tied_at = np.flatnonzero(np.abs(s_ord - thresh) <= TIE_KNN_TOL)
        rem = k - len(strictly_above)
        if not weighted:
            acc = float(np.sum(y_ref[order[strictly_above]])) if len(strictly_above) else 0.0
            if rem > 0 and len(tied_at) > 0:
                acc += float(rem) * float(np.mean(y_ref[order[tied_at]]))
            preds[i] = acc / float(k)
        else:
            # Positive-clipped similarity weights over the tie-averaged top-k set
            w_num = 0.0
            w_den = 0.0
            if len(strictly_above):
                wa = np.maximum(s_ord[strictly_above], 0.0)
                w_num += float(np.sum(wa * y_ref[order[strictly_above]]))
                w_den += float(np.sum(wa))
            if rem > 0 and len(tied_at) > 0:
                wt = max(float(thresh), 0.0)
                w_num += float(rem) * wt * float(np.mean(y_ref[order[tied_at]]))
                w_den += float(rem) * wt
            if w_den > 1e-12:
                preds[i] = w_num / w_den
            else:
                acc = float(np.sum(y_ref[order[strictly_above]])) if len(strictly_above) else 0.0
                if rem > 0 and len(tied_at) > 0:
                    acc += float(rem) * float(np.mean(y_ref[order[tied_at]]))
                preds[i] = acc / float(k)
    return preds


def dual_pca_align(x_tr, x_te, width, *, strict_rank=True):
    """Exact reference-only PCA chart via dual N x N Gram, row-L2-normalized on S^{width-1}."""
    n = x_tr.shape[0]
    mu = x_tr.mean(axis=0, keepdims=True)
    xc_tr = x_tr - mu
    xc_te = x_te - mu
    g = xc_tr @ xc_tr.T
    g = 0.5 * (g + g.T)
    ev, vec = eigh(g)
    ev = ev[::-1]
    vec = vec[:, ::-1]
    tol = 1e-12 * max(float(ev[0]), 1.0)
    rank = int(np.sum(ev > tol))
    if rank < width:
        if strict_rank:
            require(False, f"Source chart rank {rank} < width {width}")
        return None, None, rank
    s = np.sqrt(ev[:width])
    u = vec[:, :width]
    a_tr = safe_unit(u * s[None, :])
    cross = xc_te @ xc_tr.T
    a_te = safe_unit(cross @ (u / s[None, :]))
    return a_tr, a_te, rank


def _build_split_arms(channels, tr, te, seed, bath_dim, *, is_pilot=False):
    """Construct all locked Pauli-Screened, Living Pauli-CLR, control, and baseline arms for one split."""
    n_tr = len(tr)
    s_tt, s_qt, s_diag0, sub_tt, sub_qt = build_e7c_split_blocks(channels, tr, te)

    # 1. Primary & secondary Pauli-Screened operators
    u_ch_tr, u_ch_te, ch_meta = pauli_charge_solve(s_tt, s_qt)
    ode_check = verify_charge_ode(s_tt, s_qt, u_ch_te, ch_meta["gamma"]) if is_pilot else None
    u_chc_tr, u_chc_te, chc_meta = pauli_charge_centered_solve(s_tt, s_qt)
    z_wh_tr, z_wh_te, wh_meta = pauli_whitened_solve(s_tt, s_qt, gamma=ch_meta["gamma"])
    z_whc_tr, z_whc_te, whc_meta = pauli_whitened_centered_solve(s_tt, s_qt)
    u_sp_tr, u_sp_te, psp_meta = pauli_sparse_solve(s_diag0, n_tr)

    # 2. Living Pauli-CLR + all 5 synchronized causal controls (fixed-drive external probe)
    probes, live_diag = build_pauli_living_and_controls(s_tt, s_qt, seed=int(seed), is_pilot=is_pilot)
    # Verify exact t=0 static recovery: pauli_frozen matches pauli_charge_g1 to float64 tolerance
    frozen_rec_err_tr = float(np.max(np.abs(probes["pauli_frozen"][0] - u_ch_tr)))
    frozen_rec_err_te = float(np.max(np.abs(probes["pauli_frozen"][1] - u_ch_te)))
    require(frozen_rec_err_tr < 1e-10 and frozen_rec_err_te < 1e-10,
            f"pauli_frozen failed static parity: tr={frozen_rec_err_tr}, te={frozen_rec_err_te}")

    # 3. Exploratory PSD-preserving sub-kernel mixture living CLR
    (u_sub_tr, u_sub_te), sub_diag = evolve_pauli_subkernel_clr(sub_tt, sub_qt, gamma=ch_meta["gamma"])
    require(sub_diag["certified"], "Exploratory sub-kernel living CLR failed certification")

    # 4. Historical unscreened baselines (sparse_live_2d, sparse_fixed_2d, full_centered_equilibrium)
    init = np.random.default_rng(int(seed)).standard_normal((n_tr, bath_dim))
    kt_sp, _, cross_sp = representations.blocks(s_diag0)
    cross_sp_tr, cross_sp_te = cross_sp[:n_tr], cross_sp[n_tr:]
    _, bath_sp = solve_coherence_capital_lohe(kt_sp, dim=bath_dim, p=0.5, steps=INIT_STEPS,
                                              seed=int(seed), Z_init=init)
    require(bath_sp.monotone_legal, "Historical sparse_live_2d bath failed legality")
    z_sp_tr = insert(cross_sp_tr, bath_sp)
    live_sp_edges = sweep.query_edges(cross_sp_te, bath_sp, 8)
    z_sp_live_te = insert(live_sp_edges, bath_sp)
    z_sp_fixed_te = insert(cross_sp_te, bath_sp)

    u0_d, c_tt, col_m, grand_m, scale_d, lam_d, iphi_d, eq_meta = solve_dense_equilibrium(
        s_tt, seed=int(seed), dim=bath_dim, steps=INIT_STEPS, center_k=True
    )
    k_tr_cent, k_te_cent = center_dense_cross(s_tt, s_qt, c_tt, col_m, grand_m, scale_d)
    z_eq_tr, z_eq_te = insert_dense_into_bath(k_tr_cent, k_te_cent, u0_d, lam_d, iphi_d)

    # 5. Direct full-field static baselines (NW & centered 4-pt kernel ridge)
    w_nw_qt = s_qt / np.maximum(s_qt.sum(axis=1, keepdims=True), 1e-30)
    kridge_solvers = _prepare_ridge_solvers(s_tt, s_qt)

    coord_arms = {
        "pauli_charge_g1": (u_ch_tr, u_ch_te),
        "pauli_charge_centered": (u_chc_tr, u_chc_te),
        "pauli_whitened": (z_wh_tr, z_wh_te),
        "pauli_whitened_centered": (z_whc_tr, z_whc_te),
        "pauli_sparse_g1": (u_sp_tr, u_sp_te),
        "pauli_live_clr": probes["pauli_live_clr"],
        "pauli_frozen": probes["pauli_frozen"],
        "pauli_shadow_clr": probes["pauli_shadow_clr"],
        "pauli_gain_ctrl": probes["pauli_gain_ctrl"],
        "pauli_rank0_ctrl": probes["pauli_rank0_ctrl"],
        "pauli_frozrank_ctrl": probes["pauli_frozrank_ctrl"],
        "pauli_frozrank_tieavg": probes["pauli_frozrank_tieavg"],
        "pauli_subkernel_live": (u_sub_tr, u_sub_te),
        "unscreened_profile": (s_tt, s_qt),
        "sparse_live_2d": (z_sp_tr, z_sp_live_te),
        "sparse_fixed_2d": (z_sp_tr, z_sp_fixed_te),
        "full_centered_equilibrium": (z_eq_tr, z_eq_te),
    }

    diagnostics = dict(
        charge=ch_meta,
        ode_check=ode_check,
        charge_centered=chc_meta,
        whitened=wh_meta,
        whitened_centered=whc_meta,
        pauli_sparse=psp_meta,
        frozen_static_parity=dict(tr=frozen_rec_err_tr, te=frozen_rec_err_te),
        living=live_diag,
        subkernel=sub_diag,
        full_eq_meta=eq_meta,
    )

    return dict(
        coord_arms=coord_arms,
        s_tt=s_tt,
        s_qt=s_qt,
        w_nw_qt=w_nw_qt,
        kridge_solvers=kridge_solvers,
        diagnostics=diagnostics,
    )


def trial_c1_hydration(c1_data, seed=20261214):
    """Run C1 cross-source transfer (338 FreeSolv -> 234 External direct Henry/partition)."""
    tr, te = c1_data["tr"], c1_data["te"]
    y_ref, y_te = c1_data["y_ref"], c1_data["y_te"]
    y_bar = float(np.mean(y_ref))
    y_ref_c = y_ref - y_bar

    built = _build_split_arms(c1_data["channels"], tr, te, seed=seed, bath_dim=WIDTH_C3_SENS, is_pilot=True)

    pred_10nn = {}
    pred_cos10nn = {}
    pred_linear = {}

    for arm, (x_tr, x_te) in built["coord_arms"].items():
        sim = safe_unit(x_te) @ safe_unit(x_tr).T
        pred_10nn[arm] = knn_regression_mean(sim, y_ref, k=KNN_K, weighted=False).tolist()
        pred_cos10nn[arm] = knn_regression_mean(sim, y_ref, k=KNN_K, weighted=True).tolist()
        if arm in LINEAR_PROBE_ARMS:
            # Exact fixed-drive linear readout with training-mean intercept: y_bar + u_q @ (y_ref - y_bar)
            pred_linear[arm] = (y_bar + x_te @ y_ref_c).tolist()

    # Raw similarity 10-NN
    pred_10nn["raw_sim_10nn"] = knn_regression_mean(built["s_qt"], y_ref, k=KNN_K, weighted=False).tolist()
    pred_cos10nn["raw_sim_10nn"] = knn_regression_mean(built["s_qt"], y_ref, k=KNN_K, weighted=True).tolist()

    # Direct static baselines (NW + 4-pt centered kernel ridge)
    nw_pred = (built["w_nw_qt"] @ y_ref).tolist()
    pred_10nn["static_nw_full"] = nw_pred
    pred_linear["static_nw_full"] = nw_pred
    for tag, sol in built["kridge_solvers"].items():
        arm = f"static_kridge_full_{tag}"
        kp = _ridge_predict(sol, y_ref[:, None])[:, 0].tolist()
        pred_10nn[arm] = kp
        pred_linear[arm] = kp

    return dict(
        cohort="c1_hydration",
        n_ref=int(len(tr)),
        n_te=int(len(te)),
        seed=int(seed),
        y_te=y_te.tolist(),
        te_groups=c1_data["te_groups"].tolist(),
        struct_distant=[bool(r["struct_distant"]) for r in c1_data["te_rows"]],
        pred_10nn=pred_10nn,
        pred_cos10nn=pred_cos10nn,
        pred_linear=pred_linear,
        diagnostics=built["diagnostics"],
    )


def _eval_c2_subset(channels, tr, te, y_all, n_classes, seed, bath_dim, is_pilot):
    y_tr = y_all[tr]
    y_oh = np.zeros((len(tr), n_classes), dtype=np.float64)
    y_oh[np.arange(len(tr)), y_tr] = 1.0
    y_oh_bar = y_oh.mean(axis=0, keepdims=True)
    y_oh_c = y_oh - y_oh_bar
    valid_cls = np.unique(y_tr)

    built = _build_split_arms(channels, tr, te, seed=seed, bath_dim=bath_dim, is_pilot=is_pilot)

    classes_10nn = {}
    classes_linear = {}
    for arm, (x_tr, x_te) in built["coord_arms"].items():
        sim = safe_unit(x_te) @ safe_unit(x_tr).T
        classes_10nn[arm] = sweep.predict(sim, y_tr).tolist()
        if arm in LINEAR_PROBE_ARMS:
            sc = y_oh_bar + x_te @ y_oh_c
            classes_linear[arm] = _class_argmax_from_scores(sc, valid_cls)

    classes_10nn["raw_sim_10nn"] = sweep.predict(built["s_qt"], y_tr).tolist()
    nw_cls = _class_argmax_from_scores(built["w_nw_qt"] @ y_oh, valid_cls)
    classes_10nn["static_nw_full"] = nw_cls
    classes_linear["static_nw_full"] = nw_cls
    for tag, sol in built["kridge_solvers"].items():
        arm = f"static_kridge_full_{tag}"
        kc = _class_argmax_from_scores(_ridge_predict(sol, y_oh), valid_cls)
        classes_10nn[arm] = kc
        classes_linear[arm] = kc
    return classes_10nn, classes_linear, built["diagnostics"]


def trial_c2_chembl(c2_data, fold, seed_base=20261214):
    """Run one locked fold of corrected C2 (228 parents) plus clean non-withdrawn sensitivity bath (178 parents)."""
    folds = c2_data["folds"]
    tr = np.flatnonzero(folds != fold)
    te = np.flatnonzero(folds == fold)
    require(len(set(c2_data["groups"][tr]) & set(c2_data["groups"][te])) == 0, "C2 group leak")

    seed = int(seed_base + 100 * fold)
    y_all = c2_data["labels"]
    n_classes = len(c2_data["classes"])
    classes_10nn, classes_linear, diag = _eval_c2_subset(
        c2_data["channels"], tr, te, y_all, n_classes, seed=seed, bath_dim=WIDTH_C3_SENS, is_pilot=(fold == 0)
    )

    # Clean non-withdrawn sensitivity: rebuild reference bath strictly on non-withdrawn parents (zero withdrawn refs)
    nwd_mask = c2_data["non_withdrawn_mask"]
    tr_nwd = tr[nwd_mask[tr]]
    te_nwd = te[nwd_mask[te]]
    require(len(set(c2_data["groups"][tr_nwd]) & set(c2_data["groups"][te_nwd])) == 0, "C2 nwd group leak")
    nwd_bath_dim = min(WIDTH_C3_PRIMARY, len(tr_nwd) - 2)
    classes_10nn_nwd, classes_linear_nwd, diag_nwd = _eval_c2_subset(
        c2_data["channels"], tr_nwd, te_nwd, y_all, n_classes, seed=seed + 50, bath_dim=nwd_bath_dim, is_pilot=False
    )

    return dict(
        cohort="c2_chembl_atc1",
        fold=int(fold),
        seed=seed,
        train=tr.tolist(),
        test=te.tolist(),
        y_te=y_all[te].tolist(),
        groups_te=c2_data["groups"][te].tolist(),
        non_withdrawn_te=nwd_mask[te].tolist(),
        train_nwd=tr_nwd.tolist(),
        test_nwd=te_nwd.tolist(),
        y_te_nwd=y_all[te_nwd].tolist(),
        groups_te_nwd=c2_data["groups"][te_nwd].tolist(),
        classes_10nn=classes_10nn,
        classes_linear=classes_linear,
        classes_10nn_nwd=classes_10nn_nwd,
        classes_linear_nwd=classes_linear_nwd,
        diagnostics=diag,
        diagnostics_nwd=dict(
            n_tr=int(len(tr_nwd)),
            n_te=int(len(te_nwd)),
            live_certified=bool(diag_nwd["living"]["certified"]),
            subkernel_certified=bool(diag_nwd["subkernel"]["certified"]),
        ),
    )


def _score_c3_width(built, names_tr, names_te, q_tr, q_te, z_tr, z_te, width, *, strict_rank=True):
    """Evaluate all coordinate, static, and spelling arms on Qwen2.5-7B, ZeroNN, and spelling-adjusted Qwen."""
    from .fullfield_transfer import spelling_codes

    cq = fit_dual_target_chart(q_tr, q_te, dim=width, post_proj_unit=False)
    cz = fit_dual_target_chart(z_tr, z_te, dim=width, post_proj_unit=True)
    q_target_spell, spell_pred = fit_b2_spelling_adjusted_qwen(names_tr, names_te, cq)

    scores = {arm: {} for arm in (*COORD_ARMS, "static_nw_full",
                                  *(f"static_kridge_full_{t}" for t, _ in RIDGE_GRID), "spelling")}
    ranks = {}
    unavailable = {}

    for arm, (x_tr, x_te) in built["coord_arms"].items():
        a_tr, a_te, rk = dual_pca_align(x_tr, x_te, width=width, strict_rank=strict_rank)
        ranks[arm] = int(rk)
        if a_tr is None:
            unavailable[arm] = dict(rank=int(rk), required=int(width), reason=f"source_rank_lt_{width}")
            scores[arm] = dict(available=False, rank=int(rk), reason=f"source_rank_lt_{width}")
            continue
        pred_q = a_te @ rotate(a_tr, cq["c_tr"])
        pred_z = a_te @ rotate(a_tr, cz["c_tr"])
        scores[arm]["available"] = True
        scores[arm]["qwen"] = score_language_predictions(pred_q, cq["q_target"])
        scores[arm]["qwen_spell"] = score_language_predictions(pred_q, q_target_spell)
        scores[arm]["zeronn"] = score_language_predictions(pred_z, cz["q_target"])

    # Static NW
    nw_q = built["w_nw_qt"] @ cq["c_tr"]
    nw_z = built["w_nw_qt"] @ cz["c_tr"]
    scores["static_nw_full"]["available"] = True
    scores["static_nw_full"]["qwen"] = score_language_predictions(nw_q, cq["q_target"])
    scores["static_nw_full"]["qwen_spell"] = score_language_predictions(nw_q, q_target_spell)
    scores["static_nw_full"]["zeronn"] = score_language_predictions(nw_z, cz["q_target"])

    # Centered 4-pt kernel ridge directly into target chart
    for tag, sol in built["kridge_solvers"].items():
        arm = f"static_kridge_full_{tag}"
        kq = _ridge_predict(sol, cq["c_tr"])
        kz = _ridge_predict(sol, cz["c_tr"])
        scores[arm]["available"] = True
        scores[arm]["qwen"] = score_language_predictions(kq, cq["q_target"])
        scores[arm]["qwen_spell"] = score_language_predictions(kq, q_target_spell)
        scores[arm]["zeronn"] = score_language_predictions(kz, cz["q_target"])

    # Privileged spelling control
    scores["spelling"]["available"] = True
    scores["spelling"]["qwen"] = score_language_predictions(spell_pred, cq["q_target"])
    scores["spelling"]["qwen_spell"] = score_language_predictions(spell_pred, q_target_spell)
    sp_codes = spelling_codes(list(names_tr) + list(names_te), len(names_tr))
    sp_fit = fit_dual_target_chart(sp_codes[:len(names_tr)], sp_codes[len(names_tr):],
                                   dim=min(width, sp_codes.shape[1]), post_proj_unit=True)
    sp_z_pred = safe_unit(sp_fit["q_target"] @ rotate(sp_fit["c_tr"], cz["c_tr"]))
    scores["spelling"]["zeronn"] = score_language_predictions(sp_z_pred, cz["q_target"])

    spell_adj_cos = scores["spelling"]["qwen_spell"]["cos"]
    meta = dict(
        qwen_target_rank=int(cq["rank"]),
        zeronn_target_rank=int(cz["rank"]),
        source_ranks=ranks,
        unavailable_arms=unavailable,
        spell_adj_cos_mean=float(np.mean(spell_adj_cos)),
        spell_adj_cos_neg_count=int(sum(1 for v in spell_adj_cos if v < 0.0)),
    )
    return scores, meta


def trial_c3_contrasts(c3_data, fold, seed_base=20261214):
    """Run one locked fold of C3 (430 M3D-disjoint contrasts rows, width 128 primary + 256 sensitivity)."""
    folds = c3_data["folds"]
    tr = np.flatnonzero(folds != fold)
    te = np.flatnonzero(folds == fold)
    require(len(set(c3_data["groups"][tr]) & set(c3_data["groups"][te])) == 0, "C3 group leak")

    seed = int(seed_base + 200 + 100 * fold)
    # Build historical Lohe baths at canonical width 256 so both primary 128D and sensitivity 256D align cleanly
    built = _build_split_arms(c3_data["channels"], tr, te, seed=seed, bath_dim=WIDTH_C3_SENS, is_pilot=(fold == 0))

    names = c3_data["names"]
    names_tr = [names[i] for i in tr]
    names_te = [names[i] for i in te]
    q_tr, q_te = c3_data["qwen"][tr], c3_data["qwen"][te]
    z_tr, z_te = c3_data["zeronn"][tr], c3_data["zeronn"][te]

    scores_128, meta_128 = _score_c3_width(built, names_tr, names_te, q_tr, q_te, z_tr, z_te,
                                           WIDTH_C3_PRIMARY, strict_rank=True)
    scores_256, meta_256 = _score_c3_width(built, names_tr, names_te, q_tr, q_te, z_tr, z_te,
                                           WIDTH_C3_SENS, strict_rank=False)

    return dict(
        cohort="c3_contrasts",
        fold=int(fold),
        seed=seed,
        train=tr.tolist(),
        test=te.tolist(),
        groups_te=c3_data["groups"][te].tolist(),
        has_stem_te=c3_data["has_stem"][te].tolist(),
        gen_strict_te=c3_data["gen_strict_mask"][te].tolist(),
        scores_128=scores_128,
        scores_256=scores_256,
        width_meta=dict(w128=meta_128, w256=meta_256),
        diagnostics=built["diagnostics"],
    )


def trial_part_a(data_a, fold, draw):
    """Run one historical Part-A split (1,011 FDA cohort) with exact M3D-19 sparse_live_2d parity."""
    meta, channels, names, targets = data_a
    old = json.loads((BASE / f"fold{fold}_draw{draw}.json").read_bytes())
    tr, te, seed = np.array(old["train"][:N_A]), np.array(old["test"]), int(old["seed"])
    y, g = np.asarray(meta["labels"]), np.asarray(meta["groups"])
    ij = sweep.pairs(y[te], g[te])
    require(np.column_stack((te[ij[0]], te[ij[1]])).tolist() == old["pairs"], "Part-A pair order mismatch")

    built = _build_split_arms(channels, tr, te, seed=seed, bath_dim=WIDTH_A, is_pilot=(fold == 0 and draw == 0))

    # Pharmacology 10-NN + linear probes
    y_tr, y_te = y[tr], y[te]
    n_classes = int(y.max()) + 1
    y_oh = np.zeros((len(tr), n_classes), dtype=np.float64)
    y_oh[np.arange(len(tr)), y_tr] = 1.0
    y_oh_bar = y_oh.mean(axis=0, keepdims=True)
    y_oh_c = y_oh - y_oh_bar
    valid_cls = np.unique(y_tr)

    classes_10nn = {}
    classes_linear = {}
    for arm, (x_tr, x_te) in built["coord_arms"].items():
        # Historical unit-sphere baths use direct dot product without redundant second normalization
        # to preserve exact 1-ULP tie-break parity against archived fullfield01/a/.
        if arm in ("sparse_live_2d", "sparse_fixed_2d", "full_centered_equilibrium"):
            sim = x_te @ x_tr.T
        else:
            sim = safe_unit(x_te) @ safe_unit(x_tr).T
        classes_10nn[arm] = sweep.predict(sim, y_tr).tolist()
        if arm in LINEAR_PROBE_ARMS:
            classes_linear[arm] = _class_argmax_from_scores(y_oh_bar + x_te @ y_oh_c, valid_cls)
    classes_10nn["raw_sim_10nn"] = sweep.predict(built["s_qt"], y_tr).tolist()
    nw_cls = _class_argmax_from_scores(built["w_nw_qt"] @ y_oh, valid_cls)
    classes_10nn["static_nw_full"] = nw_cls
    classes_linear["static_nw_full"] = nw_cls
    for tag, sol in built["kridge_solvers"].items():
        arm = f"static_kridge_full_{tag}"
        kc = _class_argmax_from_scores(_ridge_predict(sol, y_oh), valid_cls)
        classes_10nn[arm] = kc
        classes_linear[arm] = kc

    # Language retrieval (width 256, native-radius convention matching M3D-19 Part A)
    cq = fit_dual_target_chart(targets["qwen"][tr], targets["qwen"][te], dim=WIDTH_A, post_proj_unit=False)
    cz = fit_dual_target_chart(targets["zeronn"][tr], targets["zeronn"][te], dim=WIDTH_A, post_proj_unit=False)
    scores = {}
    for arm, (x_tr, x_te) in built["coord_arms"].items():
        a_tr, a_te, _ = dual_pca_align(x_tr, x_te, width=WIDTH_A)
        scores[arm] = dict(
            qwen=score_language_predictions(a_te @ rotate(a_tr, cq["c_tr"]), cq["q_target"], pair_ij=ij),
            zeronn=score_language_predictions(a_te @ rotate(a_tr, cz["c_tr"]), cz["q_target"], pair_ij=ij),
        )
    scores["static_nw_full"] = dict(
        qwen=score_language_predictions(built["w_nw_qt"] @ cq["c_tr"], cq["q_target"], pair_ij=ij),
        zeronn=score_language_predictions(built["w_nw_qt"] @ cz["c_tr"], cz["q_target"], pair_ij=ij),
    )
    for tag, sol in built["kridge_solvers"].items():
        arm = f"static_kridge_full_{tag}"
        scores[arm] = dict(
            qwen=score_language_predictions(_ridge_predict(sol, cq["c_tr"]), cq["q_target"], pair_ij=ij),
            zeronn=score_language_predictions(_ridge_predict(sol, cz["c_tr"]), cz["q_target"], pair_ij=ij),
        )
    # Prescribed reference-only boundary 1-3 char-gram spelling control on Part A
    from .fullfield_transfer import spelling_codes
    names_tr_a = [names[int(i)] for i in tr]
    names_te_a = [names[int(i)] for i in te]
    sp_codes_a = spelling_codes(names_tr_a + names_te_a, len(names_tr_a))
    sp_fit_a = fit_dual_target_chart(sp_codes_a[:len(names_tr_a)], sp_codes_a[len(names_tr_a):],
                                     dim=min(WIDTH_A, sp_codes_a.shape[1]), post_proj_unit=True)
    require(sp_fit_a["c_tr"].shape == cq["c_tr"].shape, "Part-A spelling chart width mismatch")
    scores["spelling"] = dict(
        qwen=score_language_predictions(safe_unit(sp_fit_a["q_target"] @ rotate(sp_fit_a["c_tr"], cq["c_tr"])),
                                        cq["q_target"], pair_ij=ij),
        zeronn=score_language_predictions(safe_unit(sp_fit_a["q_target"] @ rotate(sp_fit_a["c_tr"], cz["c_tr"])),
                                          cz["q_target"], pair_ij=ij),
    )

    # Exact pre-flight parity check of sparse_live_2d against archived fullfield01 Part A
    arch = json.loads((RESULTS / f"fullfield01/a/fold{fold}_draw{draw}.json").read_bytes())
    require(classes_10nn["sparse_live_2d"] == arch["classes"]["sparse_live_2d"]["available"],
            f"Part-A sparse_live_2d class parity mismatch on f{fold}d{draw}")
    for lang in ("qwen", "zeronn"):
        require(scores["sparse_live_2d"][lang]["ahead"] == arch["scores"]["sparse_live_2d"][lang]["ahead"],
                f"Part-A sparse_live_2d {lang} rank parity mismatch on f{fold}d{draw}")

    return dict(
        cohort="part_a_bridge",
        fold=int(fold),
        draw=int(draw),
        seed=seed,
        train=tr.tolist(),
        test=te.tolist(),
        y_te=y_te.tolist(),
        groups_te=g[te].tolist(),
        classes_10nn=classes_10nn,
        classes_linear=classes_linear,
        scores=scores,
        diagnostics=built["diagnostics"],
    )
