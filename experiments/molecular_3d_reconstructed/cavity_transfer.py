"""M3D-21 Transfer. Driven Onsager Cavity CLR, environmental switching, and complete causal control battery on D1, D2, D3."""

import numpy as np

from experiments.molecular_2d_alignment.align import rotate
from experiments.molecular_2d_geometry import representations
from experiments.molecular_2d_scaling import sweep
from zero_nn.coherence_capital import (insert_online_coherence_capital as insert,
                                       solve_coherence_capital_lohe)

from .adapter import require
from .cavity_physics import (AMP_INIT, BUDGET, HORIZON, N_CHANNELS, N_CHEM,
                             N_SHAMS, REFINE_STEPS, STEPS, SWITCH_CHECKPOINTS,
                             WEIGHTS, build_split_10_channels,
                             evolve_cavity_clr, fit_kridge_loocv,
                             fit_kta_static, predict_cavity_readout,
                             predict_single_kernel_readout,
                             run_sham_trajectories, summarize_trajectory)
from .fullfield_cohort import FOLDS
from .fullfield_physics import INIT_STEPS
from .fullfield_transfer import (fit_b2_spelling_adjusted_qwen,
                                 fit_dual_target_chart,
                                 score_language_predictions, spelling_codes)
from .pauli_physics import build_e7c_split_blocks, pauli_charge_solve
from .pauli_transfer import dual_pca_align
from .reciprocal_transfer import (RIDGE_GRID, _prepare_ridge_solvers,
                                  _ridge_predict, safe_unit)

SEED_BASE = 20261214
WIDTH_D2_LANG = 32
WIDTH_D3_PRIMARY = 256
WIDTH_D3_SENS = 128

CORE_COMPARATORS = (
    "frozen_unif",
    "cav_gamma_only",
    "cav_gamma_matched",
    "cav_shadow",
    "cav_sham",
    "kta_static",
    "kridge_loocv",
)

SCALAR_ARMS = ("cav_live", *CORE_COMPARATORS, "cav_mix_only")

SWITCH_COMPARATORS = (
    "wrong_env_frozen",
    "switch_gamma_only",
    "switch_shadow",
    "switch_sham",
)

H4_COMPARATORS = (
    "unscreened_profile",
    "sparse_live_2d",
    *(f"static_kridge_full_{t}" for t, _ in RIDGE_GRID),
)

H5_COMPARATORS = (
    "pauli_e7c_frozen",
    "frozen_unif",
    "cav_gamma_only",
    "cav_gamma_matched",
    "cav_shadow",
    "cav_sham",
    "kridge_loocv_charge",
    "kridge_loocv_direct",
)


def _gamma_matched_state(x_live):
    """Uniform chemical composition p = 1/10 at cav_live's exact terminal x_0 and lambda = x_0 / (2 - x_0)."""
    x0 = float(x_live[0])
    s_chem = BUDGET - x0
    x_m = np.empty(N_CHANNELS, dtype=np.float64)
    x_m[0] = x0
    # a_l * x_l = s_chem / 10 with a_l = 1/10 => x_l = s_chem identically
    x_m[1:] = s_chem
    require(abs(float(np.dot(WEIGHTS, x_m)) - BUDGET) <= 1e-12, "Gamma-matched budget mismatch")
    return x_m


def _run_scalar_suite(b_tt, b_qt, y_tr, seed, *, refine=True, checkpoints=None):
    """Run cav_live, all 7 core comparators, and cav_mix_only on a scalar regression/state field."""
    x_unif = np.full(N_CHANNELS, AMP_INIT, dtype=np.float64)
    k_unif_tt = np.mean(b_tt, axis=0)
    k_unif_qt = np.mean(b_qt, axis=0)

    live = evolve_cavity_clr(b_tt, y_tr, mode="live", refine=refine, checkpoints=checkpoints)
    require(live["certified"], f"cav_live failed certification: {live.get('fail_reason')}")

    gamma_only = evolve_cavity_clr(b_tt, y_tr, mode="gamma_only", refine=refine)
    require(gamma_only["certified"], f"cav_gamma_only failed certification: {gamma_only.get('fail_reason')}")

    mix_only = evolve_cavity_clr(b_tt, y_tr, mode="mix_only", refine=refine)
    require(mix_only["certified"], f"cav_mix_only failed certification: {mix_only.get('fail_reason')}")

    shadow = evolve_cavity_clr(b_tt, y_tr, mode="shadow", refine=refine)

    shams = run_sham_trajectories(b_tt, y_tr, seed=seed, n_shams=N_SHAMS, refine=refine)
    kta = fit_kta_static(b_tt, b_qt, y_tr)
    kridge = fit_kridge_loocv(k_unif_tt, y_tr)

    x_gmatched = _gamma_matched_state(live["x_end"])

    preds = {
        "cav_live": predict_cavity_readout(live["x_end"], b_tt, b_qt, y_tr)[0].tolist(),
        "frozen_unif": predict_cavity_readout(x_unif, b_tt, b_qt, y_tr)[0].tolist(),
        "cav_gamma_only": predict_cavity_readout(gamma_only["x_end"], b_tt, b_qt, y_tr)[0].tolist(),
        "cav_gamma_matched": predict_cavity_readout(x_gmatched, b_tt, b_qt, y_tr)[0].tolist(),
        "cav_mix_only": predict_cavity_readout(mix_only["x_end"], b_tt, b_qt, y_tr)[0].tolist(),
        "cav_shadow": predict_cavity_readout(shadow["x_end"], b_tt, b_qt, y_tr)[0].tolist() if shadow["certified"] else None,
        "kta_static": predict_single_kernel_readout(kta["k_tt"], kta["k_qt"], kta["lam"], y_tr)[0].tolist(),
        "kridge_loocv": predict_single_kernel_readout(k_unif_tt, k_unif_qt, kridge["lam"], y_tr)[0].tolist(),
    }
    pred_shams = [predict_cavity_readout(s["x_end"], b_tt, b_qt, y_tr)[0].tolist() for s in shams]

    ckpt_preds = None
    if checkpoints is not None:
        ckpt_preds = {
            str(t): predict_cavity_readout(live["checkpoints"][t]["x"], b_tt, b_qt, y_tr)[0].tolist()
            for t in checkpoints
        }

    diag = dict(
        cav_live=summarize_trajectory(live),
        cav_gamma_only=summarize_trajectory(gamma_only),
        cav_mix_only=summarize_trajectory(mix_only),
        cav_shadow=summarize_trajectory(shadow),
        cav_sham=dict(
            n_shams=N_SHAMS,
            all_certified=all(s["certified"] for s in shams),
            all_refine_checked=all(s["refine_checked"] for s in shams),
            max_refine_dx_inf=float(max(s["refine_dx_inf"] for s in shams)) if all(s["refine_dx_inf"] is not None for s in shams) else None,
            max_refine_dE=float(max(s["refine_dE"] for s in shams)) if all(s["refine_dE"] is not None for s in shams) else None,
            mean_x0_end=float(np.mean([s["x_end"][0] for s in shams])),
            min_x0_end=float(np.min([s["x_end"][0] for s in shams])),
            max_x0_end=float(np.max([s["x_end"][0] for s in shams])),
            mean_lambda_end=float(np.mean([s["lambda_end"] for s in shams])),
            mean_E_start=float(np.mean([s["E_start"] for s in shams])),
            mean_E_end=float(np.mean([s["E_end"] for s in shams])),
            min_amp=float(np.min([s["min_amp"] for s in shams])),
            max_cond2=float(np.max([s["max_cond2"] for s in shams])),
        ),
        kta_static=dict(
            p=[float(v) for v in kta["p"]],
            kta_scores=[float(v) for v in kta["kta_scores"]],
            lam=float(kta["lam"]),
            log10_lam=float(kta["log10_lam"]),
            E_cav=float(kta["E_cav"]),
        ),
        kridge_loocv=dict(
            lam=float(kridge["lam"]),
            log10_lam=float(kridge["log10_lam"]),
            E_cav=float(kridge["E_cav"]),
        ),
    )
    return preds, pred_shams, ckpt_preds, live, diag


def _run_switch_direction(b_tt, b_qt, y_a_tr, y_b_tr, x_a_end, p_a_end, e_a_end, cold_b_ckpt_preds, seed):
    """Run non-stationary A -> B switch plus A -> B -> A reversibility starting from exact A endpoint."""
    sw_live = evolve_cavity_clr(
        b_tt, y_b_tr, mode="live", x_start=x_a_end, refine=True, checkpoints=SWITCH_CHECKPOINTS
    )
    require(sw_live["certified"], f"switch_live failed certification: {sw_live.get('fail_reason')}")

    sw_gamma = evolve_cavity_clr(
        b_tt,
        y_b_tr,
        mode="gamma_only",
        x_start=x_a_end,
        p_fixed=p_a_end,
        refine=True,
        checkpoints=SWITCH_CHECKPOINTS,
    )
    require(sw_gamma["certified"], f"switch_gamma_only failed certification: {sw_gamma.get('fail_reason')}")

    sw_shadow = evolve_cavity_clr(
        b_tt, y_b_tr, mode="shadow", x_start=x_a_end, refine=True, checkpoints=SWITCH_CHECKPOINTS
    )

    sw_shams = run_sham_trajectories(
        b_tt, y_b_tr, seed=seed, n_shams=N_SHAMS, x_start=x_a_end, refine=True, checkpoints=SWITCH_CHECKPOINTS
    )

    wrong_pred = predict_cavity_readout(x_a_end, b_tt, b_qt, y_b_tr)[0]

    ckpt_preds = {arm: {} for arm in ("switch_live", "wrong_env_frozen", "switch_gamma_only", "switch_shadow", "cold_B")}
    ckpt_shams = {}
    ckpt_states_live = {}
    for t in SWITCH_CHECKPOINTS:
        ts = str(t)
        p_live = predict_cavity_readout(sw_live["checkpoints"][t]["x"], b_tt, b_qt, y_b_tr)[0]
        p_gam = predict_cavity_readout(sw_gamma["checkpoints"][t]["x"], b_tt, b_qt, y_b_tr)[0]
        p_shd = (
            predict_cavity_readout(sw_shadow["checkpoints"][t]["x"], b_tt, b_qt, y_b_tr)[0]
            if sw_shadow["certified"]
            else None
        )
        p_shams_t = [predict_cavity_readout(s["checkpoints"][t]["x"], b_tt, b_qt, y_b_tr)[0] for s in sw_shams]

        if t == 0:
            # Verify exact t = 0 parity across ALL switching trajectories including all 16 shams
            checks = [
                ("switch_live", p_live),
                ("switch_gamma_only", p_gam),
                *((f"switch_sham_{k}", arr) for k, arr in enumerate(p_shams_t)),
            ]
            if p_shd is not None:
                checks.append(("switch_shadow", p_shd))
            for tag, arr in checks:
                diff = float(np.max(np.abs(arr - wrong_pred)))
                require(diff <= 1e-12, f"t=0 switching parity violation for {tag}: {diff}")

        ckpt_preds["switch_live"][ts] = p_live.tolist()
        ckpt_preds["wrong_env_frozen"][ts] = wrong_pred.tolist()
        ckpt_preds["switch_gamma_only"][ts] = p_gam.tolist()
        ckpt_preds["switch_shadow"][ts] = p_shd.tolist() if p_shd is not None else None
        ckpt_preds["cold_B"][ts] = cold_b_ckpt_preds[ts]
        ckpt_shams[ts] = [arr.tolist() for arr in p_shams_t]
        x_t = sw_live["checkpoints"][t]["x"]
        s_t = BUDGET - float(x_t[0])
        ckpt_states_live[ts] = dict(
            x=[float(v) for v in x_t],
            p=[float(v) for v in (WEIGHTS[1:] * x_t[1:]) / s_t],
            lam=float(x_t[0] / s_t),
            E=float(sw_live["checkpoints"][t]["E"]),
        )

    # Instantaneous external work at environmental switch: E_B(x_A) - E_A(x_A)
    external_work = float(sw_live["E_start"] - float(e_a_end))

    # Locked secondary A -> B -> A reversibility
    rev_aba = evolve_cavity_clr(
        b_tt, y_a_tr, mode="live", x_start=sw_live["x_end"], refine=True, checkpoints=SWITCH_CHECKPOINTS
    )
    require(rev_aba["certified"], f"A->B->A reversibility failed certification: {rev_aba.get('fail_reason')}")
    rev_pred_a = predict_cavity_readout(rev_aba["x_end"], b_tt, b_qt, y_a_tr)[0]
    p_aba = rev_aba["p_end"]
    rev_l1 = float(np.sum(np.abs(p_aba - p_a_end)))
    rev_cos = float(np.dot(p_aba, p_a_end) / max(np.linalg.norm(p_aba) * np.linalg.norm(p_a_end), 1e-15))

    return dict(
        checkpoints=list(SWITCH_CHECKPOINTS),
        external_work=external_work,
        E_A_before_switch=float(e_a_end),
        E_B_at_switch=float(sw_live["E_start"]),
        preds=ckpt_preds,
        pred_shams=ckpt_shams,
        live_trajectory=ckpt_states_live,
        reversibility=dict(
            pred_a_end=rev_pred_a.tolist(),
            p_l1_to_A=rev_l1,
            p_cos_to_A=rev_cos,
            x_linf_to_A=float(np.max(np.abs(rev_aba["x_end"] - x_a_end))),
            trajectory=summarize_trajectory(rev_aba),
        ),
        diagnostics=dict(
            switch_live=summarize_trajectory(sw_live),
            switch_gamma_only=summarize_trajectory(sw_gamma),
            switch_shadow=summarize_trajectory(sw_shadow),
            switch_sham=dict(
                n_shams=N_SHAMS,
                all_certified=all(s["certified"] for s in sw_shams),
                all_refine_checked=all(s["refine_checked"] for s in sw_shams),
                max_refine_dx_inf=float(max(s["refine_dx_inf"] for s in sw_shams)) if all(s["refine_dx_inf"] is not None for s in sw_shams) else None,
                max_refine_dE=float(max(s["refine_dE"] for s in sw_shams)) if all(s["refine_dE"] is not None for s in sw_shams) else None,
                mean_x0_end=float(np.mean([s["x_end"][0] for s in sw_shams])),
                mean_E_end=float(np.mean([s["E_end"] for s in sw_shams])),
                min_amp=float(np.min([s["min_amp"] for s in sw_shams])),
                max_cond2=float(np.max([s["max_cond2"] for s in sw_shams])),
            ),
        ),
    )


def trial_d1_fixed(d1_data, seed=SEED_BASE):
    """Run D1 primary fixed-reference transfer (110 -> 224) on dg, mp, and bidirectional switching dg <-> mp."""
    tr, te = d1_data["tr"], d1_data["te"]
    b_tt, b_qt, ch_meta = build_split_10_channels(d1_data["raw_10"], tr, te)

    dg_tr, dg_te = d1_data["dg"][tr], d1_data["dg"][te]
    mp_tr, mp_te = d1_data["mp"][tr], d1_data["mp"][te]

    preds_dg, shams_dg, ckpt_dg, live_dg, diag_dg = _run_scalar_suite(
        b_tt, b_qt, dg_tr, seed=seed + 11, refine=True, checkpoints=SWITCH_CHECKPOINTS
    )
    preds_mp, shams_mp, ckpt_mp, live_mp, diag_mp = _run_scalar_suite(
        b_tt, b_qt, mp_tr, seed=seed + 12, refine=True, checkpoints=SWITCH_CHECKPOINTS
    )

    sw_dg_to_mp = _run_switch_direction(
        b_tt, b_qt, dg_tr, mp_tr, live_dg["x_end"], live_dg["p_end"], live_dg["E_end"], ckpt_mp, seed=seed + 13
    )
    sw_mp_to_dg = _run_switch_direction(
        b_tt, b_qt, mp_tr, dg_tr, live_mp["x_end"], live_mp["p_end"], live_mp["E_end"], ckpt_dg, seed=seed + 14
    )

    p_dg = live_dg["p_end"]
    p_mp = live_mp["p_end"]
    spec_l1 = float(np.sum(np.abs(p_dg - p_mp)))
    spec_cos = float(np.dot(p_dg, p_mp) / max(np.linalg.norm(p_dg) * np.linalg.norm(p_mp), 1e-15))

    return dict(
        cohort="d1_hydration_balance_fixed",
        n_ref=int(len(tr)),
        n_te=int(len(te)),
        seed=int(seed),
        te_groups=d1_data["groups"][te].tolist(),
        te_provenance=[d1_data["provenance"][int(i)] for i in te],
        y_te=dict(dg=dg_te.tolist(), mp=mp_te.tolist()),
        envs=dict(
            dg=dict(preds=preds_dg, pred_shams=shams_dg, diagnostics=diag_dg),
            mp=dict(preds=preds_mp, pred_shams=shams_mp, diagnostics=diag_mp),
        ),
        switching=dict(
            dg_to_mp=sw_dg_to_mp,
            mp_to_dg=sw_mp_to_dg,
        ),
        env_specificity=dict(
            p_l1_dg_vs_mp=spec_l1,
            p_cos_dg_vs_mp=spec_cos,
            x_linf_dg_vs_mp=float(np.max(np.abs(live_dg["x_end"] - live_mp["x_end"]))),
        ),
        channel_meta=ch_meta,
    )


def trial_d1_5fold_and_direct_reserved(d1_data, seed=SEED_BASE):
    """Run D1 locked secondary sensitivities: 5-fold CV (n=334, dg & mp) and 5-fold direct+reserved (n=116, dg)."""
    folds = d1_data["folds"]
    cv_records = []
    for f in range(FOLDS):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        require(len(set(d1_data["groups"][tr]) & set(d1_data["groups"][te])) == 0, "D1 5-fold group leak")
        b_tt, b_qt, _ = build_split_10_channels(d1_data["raw_10"], tr, te)
        preds_dg, shams_dg, _, _, diag_dg = _run_scalar_suite(
            b_tt, b_qt, d1_data["dg"][tr], seed=seed + 100 + 10 * f + 1, refine=True
        )
        preds_mp, shams_mp, _, _, diag_mp = _run_scalar_suite(
            b_tt, b_qt, d1_data["mp"][tr], seed=seed + 100 + 10 * f + 2, refine=True
        )
        cv_records.append(dict(
            fold=int(f),
            n_ref=int(len(tr)),
            n_te=int(len(te)),
            te_groups=d1_data["groups"][te].tolist(),
            te_provenance=[d1_data["provenance"][int(i)] for i in te],
            y_te=dict(dg=d1_data["dg"][te].tolist(), mp=d1_data["mp"][te].tolist()),
            envs=dict(
                dg=dict(preds=preds_dg, pred_shams=shams_dg, diagnostics=diag_dg),
                mp=dict(preds=preds_mp, pred_shams=shams_mp, diagnostics=diag_mp),
            ),
        ))

    dr_idx = d1_data["dr_idx"]
    dr_folds = d1_data["dr_folds"]
    dr_groups = d1_data["dr_groups"]
    dr_records = []
    for f in range(FOLDS):
        tr_sub = np.flatnonzero(dr_folds != f)
        te_sub = np.flatnonzero(dr_folds == f)
        require(len(set(dr_groups[tr_sub]) & set(dr_groups[te_sub])) == 0, "D1 direct+reserved group leak")
        tr = dr_idx[tr_sub]
        te = dr_idx[te_sub]
        b_tt, b_qt, _ = build_split_10_channels(d1_data["raw_10"], tr, te)
        preds_dg, shams_dg, _, _, diag_dg = _run_scalar_suite(
            b_tt, b_qt, d1_data["dg"][tr], seed=seed + 200 + 10 * f + 1, refine=True
        )
        dr_records.append(dict(
            fold=int(f),
            n_ref=int(len(tr)),
            n_te=int(len(te)),
            te_groups=dr_groups[te_sub].tolist(),
            te_provenance=[d1_data["provenance"][int(i)] for i in te],
            y_te=d1_data["dg"][te].tolist(),
            preds=preds_dg,
            pred_shams=shams_dg,
            diagnostics=diag_dg,
        ))

    return dict(
        cohort="d1_hydration_balance_secondaries",
        cv5_folds=cv_records,
        direct_reserved_folds=dr_records,
    )


def _run_language_adaptive_suite(b_tt, b_qt, y_raw_tr, target_chart, width, seed, *, refine=True):
    """Run cav_live + all adaptive comparators on a continuous language field (Qwen or ZeroNN)."""
    x_unif = np.full(N_CHANNELS, AMP_INIT, dtype=np.float64)
    k_unif_tt = np.mean(b_tt, axis=0)
    k_unif_qt = np.mean(b_qt, axis=0)

    live = evolve_cavity_clr(b_tt, y_raw_tr, mode="live", refine=refine)
    require(live["certified"], f"Lang cav_live failed certification: {live.get('fail_reason')}")

    gamma_only = evolve_cavity_clr(b_tt, y_raw_tr, mode="gamma_only", refine=refine)
    require(gamma_only["certified"], f"Lang cav_gamma_only failed certification: {gamma_only.get('fail_reason')}")

    mix_only = evolve_cavity_clr(b_tt, y_raw_tr, mode="mix_only", refine=refine)
    require(mix_only["certified"], f"Lang cav_mix_only failed certification: {mix_only.get('fail_reason')}")

    shadow = evolve_cavity_clr(b_tt, y_raw_tr, mode="shadow", refine=refine)

    shams = run_sham_trajectories(b_tt, y_raw_tr, seed=seed, n_shams=N_SHAMS, refine=refine)
    kta = fit_kta_static(b_tt, b_qt, y_raw_tr)
    kridge_raw = fit_kridge_loocv(k_unif_tt, y_raw_tr)
    kridge_chart = fit_kridge_loocv(k_unif_tt, target_chart["c_tr"])

    x_gmatched = _gamma_matched_state(live["x_end"])

    # Charge coordinates (K_tt P, K_qt P) for rigid Procrustes alignment
    charge_coords = {
        "cav_live": predict_cavity_readout(live["x_end"], b_tt, b_qt, target_chart["c_tr"])[1:],
        "frozen_unif": predict_cavity_readout(x_unif, b_tt, b_qt, target_chart["c_tr"])[1:],
        "cav_gamma_only": predict_cavity_readout(gamma_only["x_end"], b_tt, b_qt, target_chart["c_tr"])[1:],
        "cav_gamma_matched": predict_cavity_readout(x_gmatched, b_tt, b_qt, target_chart["c_tr"])[1:],
        "cav_mix_only": predict_cavity_readout(mix_only["x_end"], b_tt, b_qt, target_chart["c_tr"])[1:],
        "cav_shadow": predict_cavity_readout(shadow["x_end"], b_tt, b_qt, target_chart["c_tr"])[1:] if shadow["certified"] else None,
        "kta_static": predict_single_kernel_readout(kta["k_tt"], kta["k_qt"], kta["lam"], target_chart["c_tr"])[1:],
        "kridge_loocv_charge": predict_single_kernel_readout(k_unif_tt, k_unif_qt, kridge_raw["lam"], target_chart["c_tr"])[1:],
    }
    sham_coords = [
        predict_cavity_readout(s["x_end"], b_tt, b_qt, target_chart["c_tr"])[1:]
        for s in shams
    ]

    # Direct projected ridge predictions into target chart
    direct_preds = {
        "kridge_loocv_direct": predict_single_kernel_readout(k_unif_tt, k_unif_qt, kridge_chart["lam"], target_chart["c_tr"])[0],
        "kta_static_direct": predict_single_kernel_readout(kta["k_tt"], kta["k_qt"], kta["lam"], target_chart["c_tr"])[0],
        "cav_live_direct": predict_cavity_readout(live["x_end"], b_tt, b_qt, target_chart["c_tr"])[0],
    }

    diag = dict(
        cav_live=summarize_trajectory(live),
        cav_gamma_only=summarize_trajectory(gamma_only),
        cav_mix_only=summarize_trajectory(mix_only),
        cav_shadow=summarize_trajectory(shadow),
        cav_sham=dict(
            n_shams=N_SHAMS,
            all_certified=all(s["certified"] for s in shams),
            all_refine_checked=all(s["refine_checked"] for s in shams),
            max_refine_dx_inf=float(max(s["refine_dx_inf"] for s in shams)) if all(s["refine_dx_inf"] is not None for s in shams) else None,
            max_refine_dE=float(max(s["refine_dE"] for s in shams)) if all(s["refine_dE"] is not None for s in shams) else None,
            mean_x0_end=float(np.mean([s["x_end"][0] for s in shams])),
            mean_lambda_end=float(np.mean([s["lambda_end"] for s in shams])),
            mean_E_start=float(np.mean([s["E_start"] for s in shams])),
            mean_E_end=float(np.mean([s["E_end"] for s in shams])),
            min_amp=float(np.min([s["min_amp"] for s in shams])),
            max_cond2=float(np.max([s["max_cond2"] for s in shams])),
        ),
        kta_static=dict(
            p=[float(v) for v in kta["p"]],
            kta_scores=[float(v) for v in kta["kta_scores"]],
            lam=float(kta["lam"]),
            log10_lam=float(kta["log10_lam"]),
            E_cav=float(kta["E_cav"]),
        ),
        kridge_loocv_raw=dict(
            lam=float(kridge_raw["lam"]),
            log10_lam=float(kridge_raw["log10_lam"]),
            E_cav=float(kridge_raw["E_cav"]),
        ),
        kridge_loocv_chart=dict(
            lam=float(kridge_chart["lam"]),
            log10_lam=float(kridge_chart["log10_lam"]),
            E_cav=float(kridge_chart["E_cav"]),
        ),
    )
    return charge_coords, sham_coords, direct_preds, diag


def _align_and_score_coords(coord_map, sham_coords, direct_preds, target_chart, width, *, extra_target=None):
    """Rigid Procrustes align every charge arm (and each independent sham) into target_chart and score."""
    scores = {}
    scores_extra = {} if extra_target is not None else None
    ranks = {}
    for arm, pair in coord_map.items():
        if pair is None:
            ranks[arm] = 0
            scores[arm] = None
            if extra_target is not None:
                scores_extra[arm] = None
            continue
        x_tr, x_te = pair
        a_tr, a_te, rk = dual_pca_align(x_tr, x_te, width=width, strict_rank=False)
        ranks[arm] = int(rk)
        if a_tr is None:
            scores[arm] = None
            if extra_target is not None:
                scores_extra[arm] = None
            continue
        pred = a_te @ rotate(a_tr, target_chart["c_tr"])
        scores[arm] = score_language_predictions(pred, target_chart["q_target"])
        if extra_target is not None:
            scores_extra[arm] = score_language_predictions(pred, extra_target)

    for arm, pred in direct_preds.items():
        scores[arm] = score_language_predictions(pred, target_chart["q_target"])
        if extra_target is not None:
            scores_extra[arm] = score_language_predictions(pred, extra_target)

    sham_scores = []
    sham_scores_extra = [] if extra_target is not None else None
    sham_ranks = []
    for x_tr, x_te in sham_coords:
        a_tr, a_te, rk = dual_pca_align(x_tr, x_te, width=width, strict_rank=True)
        sham_ranks.append(int(rk))
        pred = a_te @ rotate(a_tr, target_chart["c_tr"])
        sham_scores.append(score_language_predictions(pred, target_chart["q_target"]))
        if extra_target is not None:
            sham_scores_extra.append(score_language_predictions(pred, extra_target))

    ranks["cav_sham_min"] = int(min(sham_ranks)) if sham_ranks else 0
    return scores, sham_scores, scores_extra, sham_scores_extra, ranks


def trial_d2_fixed_and_secondaries(d2_data, seed=SEED_BASE):
    """Run D2 primary fixed transfer (91 -> 197, state exclusively), 5-fold CV, 272-organic, and separate language fields."""
    tr, te = d2_data["tr"], d2_data["te"]
    b_tt, b_qt, ch_meta = build_split_10_channels(d2_data["raw_10"], tr, te)

    y_tr, y_te = d2_data["y_state"][tr], d2_data["y_state"][te]
    preds, pred_shams, _, _, diag = _run_scalar_suite(b_tt, b_qt, y_tr, seed=seed + 301, refine=True)

    # Secondary 1: 272-molecule carbon-containing organic fixed transfer (rebuilt strictly on organic references)
    org_mask = d2_data["organic_mask"]
    tr_org = tr[org_mask[tr]]
    te_org = te[org_mask[te]]
    require(len(set(d2_data["groups"][tr_org]) & set(d2_data["groups"][te_org])) == 0, "D2 organic group leak")
    b_tt_org, b_qt_org, _ = build_split_10_channels(d2_data["raw_10"], tr_org, te_org)
    preds_org, shams_org, _, _, diag_org = _run_scalar_suite(
        b_tt_org, b_qt_org, d2_data["y_state"][tr_org], seed=seed + 302, refine=True
    )

    # Secondary 2: D2 grouped 5-fold CV (n=288)
    folds = d2_data["folds"]
    cv_records = []
    for f in range(FOLDS):
        tr_f = np.flatnonzero(folds != f)
        te_f = np.flatnonzero(folds == f)
        require(len(set(d2_data["groups"][tr_f]) & set(d2_data["groups"][te_f])) == 0, "D2 5-fold group leak")
        b_tt_f, b_qt_f, _ = build_split_10_channels(d2_data["raw_10"], tr_f, te_f)
        p_f, sh_f, _, _, d_f = _run_scalar_suite(
            b_tt_f, b_qt_f, d2_data["y_state"][tr_f], seed=seed + 310 + f, refine=True
        )
        cv_records.append(dict(
            fold=int(f),
            n_ref=int(len(tr_f)),
            n_te=int(len(te_f)),
            te_groups=d2_data["groups"][te_f].tolist(),
            y_te=d2_data["y_state"][te_f].tolist(),
            preds=p_f,
            pred_shams=sh_f,
            diagnostics=d_f,
        ))

    # Secondary 3: Separate Qwen & ZeroNN appearance-language field experiments on D2 fixed split (91 -> 197, width 64)
    q_tr, q_te = d2_data["qwen"][tr], d2_data["qwen"][te]
    z_tr, z_te = d2_data["zeronn"][tr], d2_data["zeronn"][te]
    cq = fit_dual_target_chart(q_tr, q_te, dim=WIDTH_D2_LANG, post_proj_unit=False)
    cz = fit_dual_target_chart(z_tr, z_te, dim=WIDTH_D2_LANG, post_proj_unit=True)

    q_coords, q_shams, q_direct, q_diag = _run_language_adaptive_suite(
        b_tt, b_qt, q_tr, cq, width=WIDTH_D2_LANG, seed=seed + 321, refine=True
    )
    q_scores, q_sham_scores, _, _, q_ranks = _align_and_score_coords(
        q_coords, q_shams, q_direct, cq, width=WIDTH_D2_LANG
    )

    z_coords, z_shams, z_direct, z_diag = _run_language_adaptive_suite(
        b_tt, b_qt, z_tr, cz, width=WIDTH_D2_LANG, seed=seed + 322, refine=True
    )
    z_scores, z_sham_scores, _, _, z_ranks = _align_and_score_coords(
        z_coords, z_shams, z_direct, cz, width=WIDTH_D2_LANG
    )

    return dict(
        cohort="d2_properties",
        fixed=dict(
            n_ref=int(len(tr)),
            n_te=int(len(te)),
            seed=int(seed),
            te_groups=d2_data["groups"][te].tolist(),
            y_te=y_te.tolist(),
            preds=preds,
            pred_shams=pred_shams,
            diagnostics=diag,
            channel_meta=ch_meta,
        ),
        organic272=dict(
            n_ref=int(len(tr_org)),
            n_te=int(len(te_org)),
            te_groups=d2_data["groups"][te_org].tolist(),
            y_te=d2_data["y_state"][te_org].tolist(),
            preds=preds_org,
            pred_shams=shams_org,
            diagnostics=diag_org,
        ),
        cv5_folds=cv_records,
        language_secondary=dict(
            width=WIDTH_D2_LANG,
            qwen=dict(
                target_rank=int(cq["rank"]),
                source_ranks=q_ranks,
                scores=q_scores,
                sham_scores=q_sham_scores,
                diagnostics=q_diag,
            ),
            zeronn=dict(
                target_rank=int(cz["rank"]),
                source_ranks=z_ranks,
                scores=z_scores,
                sham_scores=z_sham_scores,
                diagnostics=z_diag,
            ),
        ),
    )


def trial_d3_differences(d3_data, seed=SEED_BASE):
    """Run D3 (499 -> 536) H4 static Pauli replication & H5 driven language adaptation (256-D primary + 128-D + ZeroNN)."""
    tr, te = d3_data["tr"], d3_data["te"]
    n_tr = len(tr)
    b_tt, b_qt, ch_meta = build_split_10_channels(d3_data["raw_10"], tr, te)

    # 1. Exact historical E7c static comparators (for H4 static replication & H5 pauli_e7c_frozen)
    s_tt, s_qt, s_diag0, _, _ = build_e7c_split_blocks(d3_data["e7c_channels"], tr, te)
    u_e7c_tr, u_e7c_te, e7c_ch_meta = pauli_charge_solve(s_tt, s_qt)

    init = np.random.default_rng(int(seed + 400)).standard_normal((n_tr, WIDTH_D3_PRIMARY))
    kt_sp, _, cross_sp = representations.blocks(s_diag0)
    cross_sp_tr, cross_sp_te = cross_sp[:n_tr], cross_sp[n_tr:]
    _, bath_sp = solve_coherence_capital_lohe(
        kt_sp, dim=WIDTH_D3_PRIMARY, p=0.5, steps=INIT_STEPS, seed=int(seed + 400), Z_init=init
    )
    require(bath_sp.monotone_legal, "D3 historical sparse_live_2d bath failed legality")
    z_sp_tr = insert(cross_sp_tr, bath_sp)
    z_sp_live_te = insert(sweep.query_edges(cross_sp_te, bath_sp, 8), bath_sp)
    z_sp_fixed_te = insert(cross_sp_te, bath_sp)

    w_nw_qt = s_qt / np.maximum(s_qt.sum(axis=1, keepdims=True), 1e-30)
    kridge_hist_solvers = _prepare_ridge_solvers(s_tt, s_qt)

    # 2. Target matrices & charts at primary width 256 and sensitivity width 128
    q_tr, q_te = d3_data["qwen"][tr], d3_data["qwen"][te]
    z_tr, z_te = d3_data["zeronn"][tr], d3_data["zeronn"][te]
    names_tr = [d3_data["names"][int(i)] for i in tr]
    names_te = [d3_data["names"][int(i)] for i in te]

    cq_256 = fit_dual_target_chart(q_tr, q_te, dim=WIDTH_D3_PRIMARY, post_proj_unit=False)
    cz_256 = fit_dual_target_chart(z_tr, z_te, dim=WIDTH_D3_PRIMARY, post_proj_unit=True)
    q_spell_256, spell_pred_256 = fit_b2_spelling_adjusted_qwen(names_tr, names_te, cq_256)

    cq_128 = fit_dual_target_chart(q_tr, q_te, dim=WIDTH_D3_SENS, post_proj_unit=False)
    cz_128 = fit_dual_target_chart(z_tr, z_te, dim=WIDTH_D3_SENS, post_proj_unit=True)
    q_spell_128, spell_pred_128 = fit_b2_spelling_adjusted_qwen(names_tr, names_te, cq_128)

    # 3. Driven adaptive suite on raw Qwen (499, 21504) and separately on raw ZeroNN (499, 1024)
    q_coords, q_shams, q_direct_256, q_diag = _run_language_adaptive_suite(
        b_tt, b_qt, q_tr, cq_256, width=WIDTH_D3_PRIMARY, seed=seed + 401, refine=True
    )
    z_coords, z_shams, z_direct_256, z_diag = _run_language_adaptive_suite(
        b_tt, b_qt, z_tr, cz_256, width=WIDTH_D3_PRIMARY, seed=seed + 402, refine=True
    )

    # Additional locked secondary E7c LOO-CV ridge (charge & direct) on Qwen & ZeroNN
    e7c_loocv_q_raw = fit_kridge_loocv(s_tt, q_tr)
    e7c_loocv_q_256 = fit_kridge_loocv(s_tt, cq_256["c_tr"])
    e7c_loocv_q_128 = fit_kridge_loocv(s_tt, cq_128["c_tr"])
    e7c_loocv_z_raw = fit_kridge_loocv(s_tt, z_tr)
    e7c_loocv_z_256 = fit_kridge_loocv(s_tt, cz_256["c_tr"])
    e7c_loocv_z_128 = fit_kridge_loocv(s_tt, cz_128["c_tr"])

    k_unif_tt = np.mean(b_tt, axis=0)
    k_unif_qt = np.mean(b_qt, axis=0)
    kridge_q_128 = fit_kridge_loocv(k_unif_tt, cq_128["c_tr"])
    kridge_z_128 = fit_kridge_loocv(k_unif_tt, cz_128["c_tr"])

    # Combine historical E7c & adaptive charge coordinates for unified scoring
    hist_coords = {
        "pauli_e7c_frozen": (u_e7c_tr, u_e7c_te),
        "unscreened_profile": (s_tt, s_qt),
        "sparse_live_2d": (z_sp_tr, z_sp_live_te),
        "sparse_fixed_2d": (z_sp_tr, z_sp_fixed_te),
    }
    q_all_coords = dict(hist_coords)
    q_all_coords.update(q_coords)
    q_all_coords["e7c_kridge_loocv_charge"] = predict_single_kernel_readout(
        s_tt, s_qt, e7c_loocv_q_raw["lam"], cq_256["c_tr"]
    )[1:]

    z_all_coords = dict(hist_coords)
    z_all_coords.update(z_coords)
    z_all_coords["e7c_kridge_loocv_charge"] = predict_single_kernel_readout(
        s_tt, s_qt, e7c_loocv_z_raw["lam"], cz_256["c_tr"]
    )[1:]

    def build_direct_map(target_chart, kridge_chart_lam, e7c_chart_lam, kta_p, kta_lam, live_x):
        out = {
            "static_nw_full": w_nw_qt @ target_chart["c_tr"],
            "kridge_loocv_direct": predict_single_kernel_readout(
                k_unif_tt, k_unif_qt, kridge_chart_lam, target_chart["c_tr"]
            )[0],
            "e7c_kridge_loocv_direct": predict_single_kernel_readout(
                s_tt, s_qt, e7c_chart_lam, target_chart["c_tr"]
            )[0],
            "kta_static_direct": predict_single_kernel_readout(
                np.tensordot(kta_p, b_tt, axes=(0, 0)),
                np.tensordot(kta_p, b_qt, axes=(0, 0)),
                kta_lam,
                target_chart["c_tr"],
            )[0],
            "cav_live_direct": predict_cavity_readout(live_x, b_tt, b_qt, target_chart["c_tr"])[0],
        }
        for tag, sol in kridge_hist_solvers.items():
            out[f"static_kridge_full_{tag}"] = _ridge_predict(sol, target_chart["c_tr"])
        return out

    q_live_x = np.array(q_diag["cav_live"]["x_end"], dtype=np.float64)
    q_kta_p = np.array(q_diag["kta_static"]["p"], dtype=np.float64)
    q_kta_lam = float(q_diag["kta_static"]["lam"])

    z_live_x = np.array(z_diag["cav_live"]["x_end"], dtype=np.float64)
    z_kta_p = np.array(z_diag["kta_static"]["p"], dtype=np.float64)
    z_kta_lam = float(z_diag["kta_static"]["lam"])

    # Score at primary width 256 and sensitivity width 128
    q_dir_256 = build_direct_map(cq_256, q_diag["kridge_loocv_chart"]["lam"], e7c_loocv_q_256["lam"], q_kta_p, q_kta_lam, q_live_x)
    q_dir_128 = build_direct_map(cq_128, kridge_q_128["lam"], e7c_loocv_q_128["lam"], q_kta_p, q_kta_lam, q_live_x)
    z_dir_256 = build_direct_map(cz_256, z_diag["kridge_loocv_chart"]["lam"], e7c_loocv_z_256["lam"], z_kta_p, z_kta_lam, z_live_x)
    z_dir_128 = build_direct_map(cz_128, kridge_z_128["lam"], e7c_loocv_z_128["lam"], z_kta_p, z_kta_lam, z_live_x)

    q_sc_256, q_sh_256, qs_sc_256, qs_sh_256, q_rk_256 = _align_and_score_coords(
        q_all_coords, q_shams, q_dir_256, cq_256, width=WIDTH_D3_PRIMARY, extra_target=q_spell_256
    )
    q_sc_128, q_sh_128, qs_sc_128, qs_sh_128, q_rk_128 = _align_and_score_coords(
        q_all_coords, q_shams, q_dir_128, cq_128, width=WIDTH_D3_SENS, extra_target=q_spell_128
    )
    z_sc_256, z_sh_256, _, _, z_rk_256 = _align_and_score_coords(
        z_all_coords, z_shams, z_dir_256, cz_256, width=WIDTH_D3_PRIMARY
    )
    z_sc_128, z_sh_128, _, _, z_rk_128 = _align_and_score_coords(
        z_all_coords, z_shams, z_dir_128, cz_128, width=WIDTH_D3_SENS
    )

    # Privileged spelling control
    sp_codes = spelling_codes(list(names_tr) + list(names_te), len(names_tr))
    sp_fit_256 = fit_dual_target_chart(sp_codes[:n_tr], sp_codes[n_tr:], dim=min(WIDTH_D3_PRIMARY, sp_codes.shape[1]), post_proj_unit=True)
    sp_fit_128 = fit_dual_target_chart(sp_codes[:n_tr], sp_codes[n_tr:], dim=min(WIDTH_D3_SENS, sp_codes.shape[1]), post_proj_unit=True)

    q_sc_256["spelling"] = score_language_predictions(spell_pred_256, cq_256["q_target"])
    qs_sc_256["spelling"] = score_language_predictions(spell_pred_256, q_spell_256)
    z_sc_256["spelling"] = score_language_predictions(
        safe_unit(sp_fit_256["q_target"] @ rotate(sp_fit_256["c_tr"], cz_256["c_tr"])), cz_256["q_target"]
    )
    q_sc_128["spelling"] = score_language_predictions(spell_pred_128, cq_128["q_target"])
    qs_sc_128["spelling"] = score_language_predictions(spell_pred_128, q_spell_128)
    z_sc_128["spelling"] = score_language_predictions(
        safe_unit(sp_fit_128["q_target"] @ rotate(sp_fit_128["c_tr"], cz_128["c_tr"])), cz_128["q_target"]
    )

    return dict(
        cohort="d3_differences",
        n_ref=int(len(tr)),
        n_te=int(len(te)),
        seed=int(seed),
        te_groups=d3_data["groups"][te].tolist(),
        gen_disjoint_te=d3_data["gen_disjoint_te"].tolist(),
        w256=dict(
            width=WIDTH_D3_PRIMARY,
            qwen_target_rank=int(cq_256["rank"]),
            zeronn_target_rank=int(cz_256["rank"]),
            qwen_source_ranks=q_rk_256,
            zeronn_source_ranks=z_rk_256,
            qwen=q_sc_256,
            qwen_shams=q_sh_256,
            qwen_spell=qs_sc_256,
            qwen_spell_shams=qs_sh_256,
            zeronn=z_sc_256,
            zeronn_shams=z_sh_256,
        ),
        w128=dict(
            width=WIDTH_D3_SENS,
            qwen_target_rank=int(cq_128["rank"]),
            zeronn_target_rank=int(cz_128["rank"]),
            qwen_source_ranks=q_rk_128,
            zeronn_source_ranks=z_rk_128,
            qwen=q_sc_128,
            qwen_shams=q_sh_128,
            qwen_spell=qs_sc_128,
            qwen_spell_shams=qs_sh_128,
            zeronn=z_sc_128,
            zeronn_shams=z_sh_128,
        ),
        diagnostics=dict(
            e7c_charge=e7c_ch_meta,
            e7c_loocv_q_raw=e7c_loocv_q_raw,
            e7c_loocv_q_256=e7c_loocv_q_256,
            e7c_loocv_z_raw=e7c_loocv_z_raw,
            e7c_loocv_z_256=e7c_loocv_z_256,
            qwen_living=q_diag,
            zeronn_living=z_diag,
            channel_meta=ch_meta,
        ),
    )
