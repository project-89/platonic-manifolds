"""Pure-physics 3D molecular calibration, continuous living scale-invariant CLR environment switching
(dK/dt != 0), Cremer-Pople post-inclusion puckering diagnostics, and exact finite-sample Holm-5
inference for M3D-26 (tare3d01).

Zero neural networks. Zero test-set centering or scaling.
Formal companion: experiments/molecular_3d_reconstructed/lean/Tare3DClosure.lean
(13/13 Lean 4 theorems, 0 sorry, standard axioms only).
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import i0e, i1e
from scipy.stats import binomtest

from .adapter import require
from .ring3d_physics import bernoulli_kl_upper_pvalue
from .speak3d_physics import (
    DOSE_CLIP,
    ETA_RICH,
    FLOW_HORIZON_T,
    FLOW_STEPS_NOM,
    FLOW_STEPS_REF,
    LIVING_CHANNELS_3D,
    LOOCV_LAM_GRID,
    N_BOOT,
    N_PERM,
    ODD_CHANNELS,
    REL_FLOOR_EPS,
    binary_free_gen_pair_scores,
    build_channel_kernel_pair,
    calibrate_linear_ridge,
    calibrate_scalar_zero_intercept,
    component_bootstrap_ci,
    holm_bonferroni,
    make_molecule_reassignments,
    make_sign_only_and_mag_shuf,
    paired_press_capital_and_grad,
    predict_cavity_readout,
)
from .stereo3d_physics import LAM_RIDGE

SWITCH_CHECKPOINTS: Tuple[float, ...] = (0.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
ATTENUATION_EPS_GRID: Tuple[float, ...] = (0.0, 0.01, 0.05, 0.10, 0.25, 1.0)
TARE_PERTURB_OFFSETS: Tuple[float, ...] = (-0.125, -0.0625, 0.0, 0.0625, 0.125)


def _seed_from_tag(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little")


def _clr_mobility(x: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """Bessel-ratio alignment-coupled CLR mobility m(x) = x * I_1(beta*x) / I_0(beta*x) > 0."""
    bx = np.maximum(beta * x, 1e-12)
    return x * (i1e(bx) / np.maximum(i0e(bx), 1e-30))


# ---------------------------------------------------------------------------
# 1. Exact Post-Inclusion Cremer-Pople Ring Puckering Observable (Diagnostic Only)
# ---------------------------------------------------------------------------
def compute_cremer_pople_puckering(coords_ring: np.ndarray) -> Dict[str, float]:
    """Compute exact Cremer-Pople total puckering amplitude Q (Angstrom) for an ordered N-ring (N=5 or 6).

    Strictly a post-inclusion diagnostic observable (Astra Stage-1 Co-Design Sec. 6); NEVER used
    for candidate selection or molecular feature extraction.
    """
    pts = np.asarray(coords_ring, dtype=np.float64)
    N = int(pts.shape[0])
    require(pts.ndim == 2 and pts.shape[1] == 3 and N in (5, 6), f"Expected (5|6, 3) ring coords, got {pts.shape}")
    centered = pts - pts.mean(axis=0, keepdims=True)
    j = np.arange(N, dtype=np.float64)
    ang = 2.0 * math.pi * j / float(N)
    r_prime = np.sum(centered * np.sin(ang)[:, None], axis=0)
    r_dprime = np.sum(centered * np.cos(ang)[:, None], axis=0)
    normal = np.cross(r_prime, r_dprime)
    nrm = float(np.linalg.norm(normal))
    if nrm <= 1e-12:
        return {"Q": 0.0, "abs_cos_theta": float("nan")}
    normal = normal / nrm
    z = centered @ normal
    Q = float(math.sqrt(max(float(np.sum(z * z)), 0.0)))
    if N == 6 and Q > 1e-12:
        q3 = float(np.sum(((-1.0) ** j) * z) / math.sqrt(6.0))
        abs_cos_theta = float(min(1.0, abs(q3) / Q))
    else:
        abs_cos_theta = float("nan")
    return {"Q": Q, "abs_cos_theta": abs_cos_theta}


# ---------------------------------------------------------------------------
# 2. Raw Normalization & Partner-Difference Audit (Astra Sec. 4.2)
# ---------------------------------------------------------------------------
def audit_dose_diagnostics(
    raw_query: np.ndarray,
    norm_query: np.ndarray,
    dose: np.ndarray,
    c_rms: float,
    *,
    include_signed: bool = False,
) -> Dict[str, float]:
    """Full raw vs normalized partner-difference and straddle audit (discloses blind residual scaling).

    When `include_signed=False` (used during outcome-blind `--export-doses`), ONLY orientation-free
    magnitudes (`|x_1 - x_0|`, `x_0 * x_1 < 0`, `c_rms`, `clip_frac`) are emitted so ZERO implicit
    test-label polarity leaks into pre-run locks!
    """
    rq = np.asarray(raw_query, dtype=np.float64).ravel()
    nq = np.asarray(norm_query, dtype=np.float64).ravel()
    dq = np.asarray(dose, dtype=np.float64).ravel()
    require(len(rq) % 2 == 0 and len(nq) == len(rq) and len(dq) == len(rq), "Expected paired 2*N arrays")
    raw_diff = np.abs(rq[1::2] - rq[0::2])
    norm_diff = np.abs(nq[1::2] - nq[0::2])
    dose_diff = np.abs(dq[1::2] - dq[0::2])
    straddle = (dq[0::2] * dq[1::2]) < 0.0
    q_raw = [float(x) for x in np.percentile(raw_diff, [5, 25, 50, 75, 95])]
    q_norm = [float(x) for x in np.percentile(norm_diff, [5, 25, 50, 75, 95])]
    q_dose = [float(x) for x in np.percentile(dose_diff, [5, 25, 50, 75, 95])]
    out = {
        "c_rms": float(c_rms),
        "raw_partner_diff_median": float(np.median(raw_diff)),
        "raw_partner_diff_max": float(np.max(raw_diff)),
        "raw_partner_diff_quantiles_p05_25_50_75_95": q_raw,
        "norm_partner_diff_median": float(np.median(norm_diff)),
        "norm_partner_diff_max": float(np.max(norm_diff)),
        "norm_partner_diff_quantiles_p05_25_50_75_95": q_norm,
        "dose_partner_diff_median": float(np.median(dose_diff)),
        "dose_partner_diff_max": float(np.max(dose_diff)),
        "dose_partner_diff_quantiles_p05_25_50_75_95": q_dose,
        "straddle_zero_frac": float(np.mean(straddle)),
        "clip_frac_all": float(np.mean(np.abs(nq) > DOSE_CLIP)),
    }
    if include_signed:
        signed_margin = 0.5 * (dq[1::2] - dq[0::2])
        both_correct_sign = (dq[0::2] < 0.0) & (dq[1::2] > 0.0)
        both_reversed_sign = (dq[0::2] > 0.0) & (dq[1::2] < 0.0)
        out.update({
            "signed_margin_mean": float(np.mean(signed_margin)),
            "signed_margin_median": float(np.median(signed_margin)),
            "sign_both_correct_frac": float(np.mean(both_correct_sign)),
            "sign_both_reversed_frac": float(np.mean(both_reversed_sign)),
        })
    return out


# ---------------------------------------------------------------------------
# 3. Exact Remainder-Completing Continuous Living CLR Integrator (dK/dt != 0)
# ---------------------------------------------------------------------------
def integrate_living_clr_continuous(
    K_list: Sequence[np.ndarray],
    y_cal: np.ndarray,
    *,
    x_initial: Optional[np.ndarray] = None,
    L_ref_fixed: Optional[float] = None,
    horizon: float = FLOW_HORIZON_T,
    n_steps: int = FLOW_STEPS_NOM,
    eta_rich: float = ETA_RICH,
    eps_rel: float = REL_FLOOR_EPS,
    freeze_initial_pred_grad: bool = False,
    checkpoints: Sequence[float] = SWITCH_CHECKPOINTS,
) -> Dict[str, object]:
    """Conserved-budget remainder-completing midpoint ODE integrator for continuous living CLR.

    Fixes M3D-25's discarded adaptive-halving remainder: whenever a step is halved to stay inside
    the positive orthant, substeps continue until the EXACT physical horizon `T` (and every
    requested checkpoint time) is integrated!

    `L_ref_fixed`: environment-specific reference loss computed independently of `x_initial`
    (defaults to `L_pair(x = ones)` in the current environment).
    """
    M = len(K_list)
    a = np.concatenate([[1.0], np.full(M, 1.0 / float(M), dtype=np.float64)])
    x_ones = np.ones(M + 1, dtype=np.float64)

    if L_ref_fixed is None:
        _, L_env_ref, _, _, _ = paired_press_capital_and_grad(
            K_list, y_cal, x_ones, a, L_ref=None, eps_rel=eps_rel, eta_rich=eta_rich
        )
        L_ref = max(float(L_env_ref), 1e-12)
    else:
        L_ref = max(float(L_ref_fixed), 1e-12)

    x = x_ones.copy() if x_initial is None else np.asarray(x_initial, dtype=np.float64).copy()
    require(len(x) == M + 1 and bool(np.all(x > 0.0)), "x_initial must be strictly positive of length M+1")
    budget0 = float(np.dot(a, x))

    F0, L0, c0, c_pred0, cond0 = paired_press_capital_and_grad(
        K_list, y_cal, x, a, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_rich
    )

    def _velocity(xv: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
        Fv, Lv, c_tot, _, cond = paired_press_capital_and_grad(
            K_list, y_cal, xv, a, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_rich
        )
        c_eff = (c_pred0 + (eta_rich / xv)) if freeze_initial_pred_grad else c_tot
        m = _clr_mobility(xv)
        am = a * m
        mu = float(np.dot(am, c_eff) / np.sum(am))
        v = m * (c_eff - mu)
        return v, Fv, Lv, cond

    base_dt = float(horizon) / float(n_steps)
    ckpts = sorted({float(t) for t in checkpoints if 0.0 <= float(t) <= float(horizon) + 1e-12} | {0.0, float(horizon)})

    def _snapshot(t_now: float, xv: np.ndarray) -> dict:
        Fv, Lv, _, _, cond = paired_press_capital_and_grad(
            K_list, y_cal, xv, a, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_rich
        )
        w_s = (a[1:] * xv[1:]) / float(np.sum(a[1:] * xv[1:]))
        return {
            "t": float(t_now),
            "x": [float(z) for z in xv],
            "weights_simplex": [float(z) for z in w_s],
            "lam_eff": float(xv[0] / np.sum(a[1:] * xv[1:])),
            "F_total": float(Fv),
            "L_pair": float(Lv),
            "cond": float(cond),
        }

    snaps: List[dict] = [_snapshot(0.0, x)]
    max_cond = float(cond0)
    min_amp = float(np.min(x))
    max_budget_err = 0.0
    n_accepted = 0
    n_halvings = 0
    t_curr = 0.0
    F_curr = float(F0)

    for t_target in ckpts[1:]:
        while t_curr < t_target - 1e-12:
            rem = t_target - t_curr
            dt_try = min(base_dt, rem)
            v1, F1, _, c1 = _velocity(x)
            require(math.isfinite(F1), f"Non-finite capital at t={t_curr:.6f}")
            F_curr = F1
            max_cond = max(max_cond, c1)
            x_next = None
            accepted_dt = 0.0
            for _ in range(28):
                x_mid = x + 0.5 * dt_try * v1
                if np.all(x_mid > 1e-10):
                    v_mid, F_mid, _, c2 = _velocity(x_mid)
                    if math.isfinite(F_mid):
                        cand = x + dt_try * v_mid
                        if np.all(cand > 1e-10):
                            F_cand, _, _, _, c3 = paired_press_capital_and_grad(
                                K_list, y_cal, cand, a, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_rich
                            )
                            if math.isfinite(F_cand) and (freeze_initial_pred_grad or F_cand >= F_curr - 1e-8):
                                max_cond = max(max_cond, c2, c3)
                                x_next = cand
                                F_curr = F_cand
                                accepted_dt = dt_try
                                break
                dt_try *= 0.5
                n_halvings += 1
            require(x_next is not None, f"Continuous CLR midpoint failed positivity/ascent at t={t_curr:.6f}")
            x = x_next
            t_curr += accepted_dt
            n_accepted += 1
            min_amp = min(min_amp, float(np.min(x)))
            max_budget_err = max(max_budget_err, abs(float(np.dot(a, x)) - budget0))
            require(n_accepted <= n_steps * 256, "Excessive adaptive substepping in continuous CLR")
        snaps.append(_snapshot(t_curr, x))

    F_end, L_end, _, _, cond_end = paired_press_capital_and_grad(
        K_list, y_cal, x, a, L_ref=L_ref, eps_rel=eps_rel, eta_rich=eta_rich
    )
    max_cond = max(max_cond, cond_end)
    w_ch = (a[1:] * x[1:]) / float(np.sum(a[1:] * x[1:]))
    return {
        "x_initial": x_ones.copy() if x_initial is None else np.asarray(x_initial, dtype=np.float64).copy(),
        "x_final": x,
        "a": a,
        "L_ref": float(L_ref),
        "horizon": float(horizon),
        "t_elapsed": float(t_curr),
        "n_accepted_substeps": int(n_accepted),
        "n_halvings": int(n_halvings),
        "weights_simplex": w_ch,
        "lam_eff": float(x[0] / np.sum(a[1:] * x[1:])),
        "L_init": float(L0),
        "L_final": float(L_end),
        "F_init": float(F0),
        "F_final": float(F_end),
        "delta_F_within": float(F_end - F0),
        "min_amp": float(min_amp),
        "max_budget_err": float(max_budget_err),
        "max_cond": float(max_cond),
        "checkpoints": snaps,
    }


def _trapezoid_mean(ts: Sequence[float], vals: Sequence[float]) -> float:
    t_arr = np.asarray(ts, dtype=np.float64)
    v_arr = np.asarray(vals, dtype=np.float64)
    if len(t_arr) < 2 or t_arr[-1] <= t_arr[0]:
        return float(v_arr[-1])
    area = float(np.trapezoid(v_arr, t_arr))
    return area / float(t_arr[-1] - t_arr[0])


def run_living_switching_suite(
    bundle: Dict[str, np.ndarray],
    *,
    compute_test_metrics: bool = False,
) -> Dict[str, object]:
    """Run continuous 3-phase living CLR environment switching `A1 -> C -> A2` with exact state handoff
    and ALL 9 matched static/frozen/restarted/availability/shadow/shuffled comparators.

    When `compute_test_metrics=False`, held-out labels `B_test__y` and `C_test__y` are NEVER read!
    """
    n_a_mols = len(bundle["A_cal__y"])
    require(n_a_mols % 2 == 0, "Expected even A_cal molecule count")
    n_a_pairs = n_a_mols // 2
    if n_a_pairs >= 120:
        a2_mode = "disjoint_A1_A2"
        sl_a1 = slice(0, 120)     # first 60 pairs (120 mols)
        sl_a2 = slice(120, 240)   # second 60 pairs (120 mols)
    else:
        a2_mode = "return_to_known_A1_diagnostic"
        sl_a1 = slice(0, n_a_mols)
        sl_a2 = slice(0, n_a_mols)

    def _build_env(cal_prefix: str, test_prefix: str, sl: Optional[slice], direct_ch: str) -> dict:
        y_cal = bundle[f"{cal_prefix}__y"][sl].astype(np.float64) if sl is not None else bundle[f"{cal_prefix}__y"].astype(np.float64)
        y_test = bundle[f"{test_prefix}__y"].astype(np.float64) if compute_test_metrics else None
        Kc_list: List[np.ndarray] = []
        Kt_list: List[np.ndarray] = []
        cal_vars: Dict[str, float] = {}
        for ch in LIVING_CHANNELS_3D:
            Xc = bundle[f"{cal_prefix}__{ch}"][sl] if sl is not None else bundle[f"{cal_prefix}__{ch}"]
            Xt = bundle[f"{test_prefix}__{ch}"]
            Kc, Kt, v = build_channel_kernel_pair(Xc, Xt, is_odd=(ch in ODD_CHANNELS))
            Kc_list.append(Kc)
            Kt_list.append(Kt)
            cal_vars[ch] = float(v)
        M = len(LIVING_CHANNELS_3D)
        a = np.concatenate([[1.0], np.full(M, 1.0 / float(M), dtype=np.float64)])
        # Fixed environment-specific L_ref evaluated at canonical x = ones (independent of entering state!)
        _, L_env_ref, _, _, _ = paired_press_capital_and_grad(
            Kc_list, y_cal, np.ones(M + 1, dtype=np.float64), a, L_ref=None, eps_rel=REL_FLOOR_EPS, eta_rich=ETA_RICH
        )
        return {
            "cal_prefix": cal_prefix,
            "test_prefix": test_prefix,
            "direct_channel": direct_ch,
            "y_cal": y_cal,
            "y_test": y_test,
            "K_cal": Kc_list,
            "K_test": Kt_list,
            "cal_vars": cal_vars,
            "a": a,
            "L_ref": max(float(L_env_ref), 1e-12),
        }

    env_A1 = _build_env("A_cal", "B_test", sl_a1, "NormalBundle_Resolvent")
    env_C = _build_env("C_cal", "C_test", None, "Chiral3D_Clifford")
    env_A2 = _build_env("A_cal", "B_test", sl_a2, "NormalBundle_Resolvent")
    phases = [("phase1_A1", env_A1), ("phase2_C", env_C), ("phase3_A2", env_A2)]

    M = len(LIVING_CHANNELS_3D)
    a = env_A1["a"]
    x_unif = np.ones(M + 1, dtype=np.float64)

    # Run continuous nominal (256 steps/phase) & refined (512 steps/phase) handoff chains
    x_nom = x_unif.copy()
    x_ref = x_unif.copy()
    x_shuf_nom = x_unif.copy()
    prev_x_nom = x_unif.copy()
    prev_env_obj: Optional[dict] = None

    phases_out: Dict[str, dict] = {}

    for pname, env in phases:
        Kc = env["K_cal"]
        Kt = env["K_test"]
        yc = env["y_cal"]
        yt = env["y_test"]
        L_ref = env["L_ref"]
        d_ch = env["direct_channel"]

        # Record external environment capital jump at switch entry
        env_jump_F = None
        if prev_env_obj is not None:
            F_old_at_enter, _, _, _, _ = paired_press_capital_and_grad(
                prev_env_obj["K_cal"], prev_env_obj["y_cal"], x_nom, a, L_ref=prev_env_obj["L_ref"]
            )
            F_new_at_enter, _, _, _, _ = paired_press_capital_and_grad(
                Kc, yc, x_nom, a, L_ref=L_ref
            )
            env_jump_F = float(F_new_at_enter - F_old_at_enter)

        # 1. Continuous living CLR (exact state handoff, NO reset!)
        live_nom = integrate_living_clr_continuous(
            Kc, yc, x_initial=x_nom, L_ref_fixed=L_ref, n_steps=FLOW_STEPS_NOM
        )
        live_ref = integrate_living_clr_continuous(
            Kc, yc, x_initial=x_ref, L_ref_fixed=L_ref, n_steps=FLOW_STEPS_REF
        )
        refine_dx = float(np.max(np.abs(live_nom["x_final"] - live_ref["x_final"])))
        refine_dF = abs(float(live_nom["F_final"] - live_ref["F_final"]))

        # 2. Restarted living CLR (starts fresh from x = ones in every phase)
        restarted_nom = integrate_living_clr_continuous(
            Kc, yc, x_initial=x_unif, L_ref_fixed=L_ref, n_steps=FLOW_STEPS_NOM
        )

        # 3. Shadow initial predictive drive (continuous handoff, frozen initial c_pred0)
        shadow_nom = integrate_living_clr_continuous(
            Kc, yc, x_initial=x_nom, L_ref_fixed=L_ref, n_steps=FLOW_STEPS_NOM, freeze_initial_pred_grad=True
        )

        # 4. Shuffled calibration correspondence (continuous handoff under pair-sign-shuffled targets)
        rng_shuf = np.random.default_rng(_seed_from_tag(f"M3D-26:switch_shuf:{pname}"))
        flips = rng_shuf.choice(np.array([-1.0, 1.0]), size=len(yc) // 2)
        y_shuf = yc * np.repeat(flips, 2)
        shuf_nom = integrate_living_clr_continuous(
            Kc, y_shuf, x_initial=x_shuf_nom, L_ref_fixed=L_ref, n_steps=FLOW_STEPS_NOM
        )

        # 5. Previous-environment frozen attractor (freezes entering x_nom, permits current-env readout fit)
        x_prev_frozen = prev_x_nom.copy()

        # 6. Static uniform with live-matched effective regularization
        live_ch_sum = float(np.sum(a[1:] * live_nom["x_final"][1:]))
        x_live_lam = np.concatenate([[live_nom["x_final"][0]], np.full(M, live_ch_sum, dtype=np.float64)])

        # 7. Availability-matched static (equal weight ONLY on nonzero-variance channels, live-matched lam)
        avail_mask = np.array([1.0 if env["cal_vars"][ch] > 1e-12 else 0.0 for ch in LIVING_CHANNELS_3D], dtype=np.float64)
        avail_w = avail_mask / max(float(np.sum(avail_mask)), 1e-12)
        x_avail = np.concatenate([[live_nom["x_final"][0]], (live_ch_sum * avail_w) / a[1:]])
        x_avail = np.maximum(x_avail, 1e-9)

        # 8. Static KTA (nonnegative alignment on current calibration data, live-matched lam)
        yy = np.outer(yc, yc)
        kta_raw = []
        for Kci in Kc:
            num = float(np.sum(Kci * yy))
            den = max(float(np.linalg.norm(Kci, "fro") * np.linalg.norm(yy, "fro")), 1e-12)
            kta_raw.append(max(num / den, 1e-6))
        kta_w = np.array(kta_raw, dtype=np.float64)
        kta_w = kta_w / np.sum(kta_w)
        x_kta = np.concatenate([[live_nom["x_final"][0]], (live_ch_sum * kta_w) / a[1:]])

        # 9. Direct single channel (LOOCV-tuned lambda on phase's target physical channel)
        d_idx = LIVING_CHANNELS_3D.index(d_ch)
        best_dir = None
        for lam in LOOCV_LAM_GRID:
            x_d = np.full(M + 1, 1e-9, dtype=np.float64)
            x_d[0] = 2.0 * lam / (1.0 + lam)
            x_d[d_idx + 1] = (2.0 / (1.0 + lam)) / a[d_idx + 1]
            _, L_d, _, _, _ = paired_press_capital_and_grad(Kc, yc, x_d, a, eta_rich=0.0)
            if best_dir is None or L_d < best_dir[0]:
                best_dir = (L_d, x_d)
        x_direct = best_dir[1]

        arms_x = {
            "living_clr_cont": (live_nom["x_final"], yc),
            "restarted_living_clr": (restarted_nom["x_final"], yc),
            "prev_env_frozen": (x_prev_frozen, yc),
            "static_uniform": (x_unif, yc),
            "static_live_lambda_matched": (x_live_lam, yc),
            "availability_matched_static": (x_avail, yc),
            "kta_static": (x_kta, yc),
            "direct_single_channel": (x_direct, yc),
            "shadow_initial_gradient": (shadow_nom["x_final"], yc),
            "shuffled_cal": (shuf_nom["x_final"], y_shuf),
        }

        arm_outputs: Dict[str, dict] = {}
        for aname, (xv, y_fit) in arms_x.items():
            pr = predict_cavity_readout(Kc, Kt, y_fit, xv, a)
            w_s = (a[1:] * xv[1:]) / float(np.sum(a[1:] * xv[1:]))
            entry: Dict[str, object] = {
                "x_state": [float(v) for v in xv],
                "weights_simplex": [float(v) for v in w_s],
                "lam_eff": float(xv[0] / np.sum(a[1:] * xv[1:])),
                "c_rms": float(pr["c_rms"]),
                "dose": pr["dose"],
                "pred_test": pr["pred_test"],
            }
            if compute_test_metrics and yt is not None:
                p_neg = pr["pred_test"][0::2]
                p_pos = pr["pred_test"][1::2]
                per_mol_sq = (pr["pred_test"] - yt) ** 2
                per_pair_mse = 0.5 * (per_mol_sq[0::2] + per_mol_sq[1::2])
                per_pair_lpair = (1.0 - 0.5 * (p_pos - p_neg)) ** 2
                entry["test_mse"] = float(np.mean(per_pair_mse))
                entry["test_l_pair"] = float(np.mean(per_pair_lpair))
                entry["test_ind_acc"] = float(0.5 * (np.mean(p_neg < 0.0) + np.mean(p_pos > 0.0)))
                entry["test_pair_acc"] = float(np.mean(p_pos > p_neg))
                entry["per_pair_mse"] = per_pair_mse
                entry["per_pair_lpair"] = per_pair_lpair
            arm_outputs[aname] = entry

        # Evaluate transient checkpoint trajectories (integrated regret across t in [0, 128])
        transient_eval: Dict[str, dict] = {}
        for tname, traj in (("living_clr_cont", live_nom), ("restarted_living_clr", restarted_nom)):
            ts = [cp["t"] for cp in traj["checkpoints"]]
            cp_records = []
            for cp in traj["checkpoints"]:
                xv_cp = np.array(cp["x"], dtype=np.float64)
                pr_cp = predict_cavity_readout(Kc, Kt, yc, xv_cp, a)
                rec_cp = {
                    "t": cp["t"],
                    "weights_simplex": cp["weights_simplex"],
                    "F_total": cp["F_total"],
                    "L_pair": cp["L_pair"],
                }
                if compute_test_metrics and yt is not None:
                    per_mol_sq = (pr_cp["pred_test"] - yt) ** 2
                    per_pair_mse = 0.5 * (per_mol_sq[0::2] + per_mol_sq[1::2])
                    p_neg = pr_cp["pred_test"][0::2]
                    p_pos = pr_cp["pred_test"][1::2]
                    rec_cp["test_mse"] = float(np.mean(per_pair_mse))
                    rec_cp["test_l_pair"] = float(np.mean((1.0 - 0.5 * (p_pos - p_neg)) ** 2))
                    rec_cp["test_pair_acc"] = float(np.mean(p_pos > p_neg))
                    rec_cp["per_pair_mse"] = per_pair_mse
                cp_records.append(rec_cp)
            te_entry: Dict[str, object] = {"times": ts, "checkpoints": cp_records}
            if compute_test_metrics and yt is not None:
                te_entry["time_avg_test_mse"] = _trapezoid_mean(ts, [r["test_mse"] for r in cp_records])
                te_entry["time_avg_test_l_pair"] = _trapezoid_mean(ts, [r["test_l_pair"] for r in cp_records])
                # Component-wise integrated MSE for paired hypothesis tests!
                mse_mat = np.stack([r["per_pair_mse"] for r in cp_records], axis=0)  # (T, G)
                te_entry["per_pair_time_avg_mse"] = np.trapezoid(mse_mat, ts, axis=0) / float(ts[-1] - ts[0])
            transient_eval[tname] = te_entry

        phases_out[pname] = {
            "cal_prefix": env["cal_prefix"],
            "test_prefix": env["test_prefix"],
            "direct_channel": d_ch,
            "n_cal_pairs": int(len(yc) // 2),
            "cal_channel_variances": env["cal_vars"],
            "L_ref_fixed": float(L_ref),
            "env_jump_F_at_entry": env_jump_F,
            "live_cert": {
                "x_initial": [float(v) for v in live_nom["x_initial"]],
                "x_final": [float(v) for v in live_nom["x_final"]],
                "weights_initial": [float(v) for v in live_nom["checkpoints"][0]["weights_simplex"]],
                "weights_final": [float(v) for v in live_nom["weights_simplex"]],
                "t_elapsed": live_nom["t_elapsed"],
                "n_accepted_substeps": live_nom["n_accepted_substeps"],
                "n_halvings": live_nom["n_halvings"],
                "L_init": live_nom["L_init"],
                "L_final": live_nom["L_final"],
                "F_init": live_nom["F_init"],
                "F_final": live_nom["F_final"],
                "delta_F_within": live_nom["delta_F_within"],
                "min_amp": live_nom["min_amp"],
                "max_budget_err": live_nom["max_budget_err"],
                "max_cond": live_nom["max_cond"],
                "refine_dx_inf": refine_dx,
                "refine_dF": refine_dF,
            },
            "restarted_cert": {
                "weights_final": [float(v) for v in restarted_nom["weights_simplex"]],
                "L_final": restarted_nom["L_final"],
                "F_final": restarted_nom["F_final"],
                "delta_F_within": restarted_nom["delta_F_within"],
            },
            "arms": arm_outputs,
            "transient": transient_eval,
        }

        # Exact continuous state handoff into next phase (ZERO reset!)
        prev_x_nom = live_nom["x_final"].copy()
        x_nom = live_nom["x_final"].copy()
        x_ref = live_ref["x_final"].copy()
        x_shuf_nom = shuf_nom["x_final"].copy()
        prev_env_obj = env

    return {
        "channels": list(LIVING_CHANNELS_3D),
        "a2_mode": a2_mode,
        "phases": phases_out,
    }


# ---------------------------------------------------------------------------
# 4. Exact Finite-Sample Inference Upgrades (Astra Stage-1 Co-Design Sec. 8)
# ---------------------------------------------------------------------------
def exact_paired_mse_win_pvalue(mse_live: np.ndarray, mse_ctrl: np.ndarray, *, tie_tol: float = 1e-12) -> Dict[str, object]:
    """Exact finite-sample one-sided binomial test on independent structural components testing
    whether `living` achieves strictly lower per-pair MSE than `ctrl` more often than chance:
        H0: P(MSE_live < MSE_ctrl | non-tied) <= 0.50.
    Requires ZERO sign-symmetry or randomization-assignment assumptions — ONLY component independence!
    Also checks deterministic raw mean MSE reduction (`mean(mse_ctrl - mse_live) > 0`).
    """
    ml = np.asarray(mse_live, dtype=np.float64).ravel()
    mc = np.asarray(mse_ctrl, dtype=np.float64).ravel()
    require(len(ml) == len(mc) and len(ml) > 0, "Expected matched non-empty per-pair MSE vectors")
    diff = mc - ml  # positive = living better (lower MSE)
    n_live_win = int(np.sum(diff > tie_tol))
    n_ctrl_win = int(np.sum(diff < -tie_tol))
    n_tie = int(len(diff) - n_live_win - n_ctrl_win)
    n_disc = n_live_win + n_ctrl_win
    mean_red = float(np.mean(diff))
    if n_disc == 0 or mean_red <= 0.0:
        p = 1.0
    else:
        p = float(binomtest(n_live_win, n_disc, p=0.5, alternative="greater").pvalue)
    return {
        "n_pairs": int(len(ml)),
        "mse_live": float(np.mean(ml)),
        "mse_ctrl": float(np.mean(mc)),
        "mse_reduction": mean_red,
        "n_live_win": n_live_win,
        "n_ctrl_win": n_ctrl_win,
        "n_tie": n_tie,
        "win_frac_non_tied": float(n_live_win / max(n_disc, 1)),
        "p_value": p,
    }


def exact_discordant_pair_pvalue(y_a: np.ndarray, y_b: np.ndarray) -> Dict[str, object]:
    """One-sided exact discordant-pair binomial test for binary paired outcomes (H1: P(A=1,B=0) > P(A=0,B=1))."""
    a = np.asarray(y_a, dtype=np.int64).ravel()
    b = np.asarray(y_b, dtype=np.int64).ravel()
    require(len(a) == len(b) and set(np.unique(a)).issubset({0, 1}) and set(np.unique(b)).issubset({0, 1}), "Binary 0/1 required")
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n_disc = n10 + n01
    if n_disc == 0:
        p = 1.0
    else:
        p = float(binomtest(n10, n_disc, p=0.5, alternative="greater").pvalue)
    return {
        "n_pairs": int(len(a)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "diff": float(np.mean(a) - np.mean(b)),
        "n_a_only": n10,
        "n_b_only": n01,
        "p_value": p,
    }


def bounded_mean_kl_diff_pvalue(diffs: np.ndarray, *, lo: float = -1.0, hi: float = 1.0) -> float:
    """Conservative finite-sample Bernoulli-KL one-sided test for bounded component differences Δ_i in [lo, hi] vs 0."""
    d = np.asarray(diffs, dtype=np.float64).ravel()
    require(len(d) > 0, "Empty diffs")
    require(bool(np.all(d >= lo - 1e-12)) and bool(np.all(d <= hi + 1e-12)), f"Diffs out of [{lo}, {hi}]")
    # Rescale linearly to [0, 1] with null mean p0 = (0 - lo) / (hi - lo)
    z = np.clip((d - lo) / (hi - lo), 0.0, 1.0)
    p0 = (0.0 - lo) / (hi - lo)
    return float(bernoulli_kl_upper_pvalue(float(np.mean(z)), p0, len(z)))


def partial_conjunction_3_of_4(pvals_4: Sequence[float]) -> float:
    """Conservative valid partial-conjunction p-value for >= 3 of 4 prompts improving: min(1, 2 * p_(3))."""
    require(len(pvals_4) == 4, f"Expected exactly 4 prompt p-values, got {len(pvals_4)}")
    s = sorted(float(p) for p in pvals_4)
    return float(min(1.0, 2.0 * s[2]))


def stratified_transcript_randomization_pvalue(
    verdicts_2n: Sequence[str],
    *,
    tag: str,
    strata_per_pair: Optional[np.ndarray] = None,
    metric: str = "both_correct",
    n_perm: int = N_PERM,
) -> Dict[str, object]:
    """Exact conditional correspondence randomization test over archived deterministic transcripts (Astra Sec. 8).

    Because deterministic generation depends ONLY on the supplied scalar `u`, permuting molecular
    doses within strata permutes the archived molecule-level transcripts identically.
    """
    n_mols = len(verdicts_2n)
    require(n_mols % 2 == 0, "Expected interleaved 2*N verdicts")
    val_map = {"negative": -1, "positive": 1, "none": 0, "conflict": 0}
    v_arr = np.array([val_map[s] for s in verdicts_2n], dtype=np.int8)

    def _score(arr: np.ndarray) -> float:
        zn = arr[0::2]
        zp = arr[1::2]
        if metric == "both_correct":
            return float(np.mean((zn == -1) & (zp == 1)))
        if metric == "exact_acc":
            return float(0.5 * (np.mean(zn == -1) + np.mean(zp == 1)))
        if metric == "pair_disc":
            return float(np.mean(0.5 + 0.25 * (zp.astype(np.float64) - zn.astype(np.float64))))
        raise ValueError(f"Unknown metric={metric!r}")

    obs = _score(v_arr)
    rng = np.random.default_rng(_seed_from_tag(f"M3D-26:strat_rand:{tag}:{metric}"))

    strata_indices: List[np.ndarray]
    if strata_per_pair is not None:
        mol_strata = np.repeat(np.asarray(strata_per_pair, dtype=np.int32), 2)
        strata_indices = [np.where(mol_strata == sid)[0] for sid in np.unique(mol_strata)]
    else:
        strata_indices = [np.arange(n_mols, dtype=np.int64)]

    null_vals = np.empty(n_perm, dtype=np.float64)
    buf = np.empty_like(v_arr)
    for k in range(n_perm):
        for idx in strata_indices:
            buf[idx] = v_arr[rng.permutation(idx)]
        null_vals[k] = _score(buf)

    ge = int(np.sum(null_vals >= obs - 1e-15))
    return {
        "metric": metric,
        "observed": float(obs),
        "null_mean": float(np.mean(null_vals)),
        "null_sd": float(np.std(null_vals)),
        "null_p95": float(np.percentile(null_vals, 95)),
        "n_perm": int(n_perm),
        "p_value": float((ge + 1) / (n_perm + 1)),
    }


def compute_tare3d_molecular_doses(
    bundle: Dict[str, np.ndarray],
    *,
    compute_test_metrics: bool = False,
) -> Dict[str, object]:
    """Compute ALL M3D-26 calibration-only molecular doses, raw normalization audits, and continuous
    living CLR switching trajectories (`A1 -> C -> A2`) cleanly without ever reading test labels
    when `compute_test_metrics=False`.
    """
    # --- 1. Ring cohort: A_cal -> B_test ---
    y_A = bundle["A_cal__y"].astype(np.float64)
    nb_ring = calibrate_scalar_zero_intercept(
        bundle["A_cal__NormalBundle_Resolvent"], y_A, bundle["B_test__NormalBundle_Resolvent"]
    )
    lp_ring = calibrate_scalar_zero_intercept(
        bundle["A_cal__local_plane_angle_baseline"], y_A, bundle["B_test__local_plane_angle_baseline"]
    )
    mr_ring = calibrate_linear_ridge(bundle["A_cal__Metric3D_2D_Ratio"], y_A, bundle["B_test__Metric3D_2D_Ratio"])
    b2d_ring = calibrate_linear_ridge(bundle["A_cal__Blind_2D"], y_A, bundle["B_test__Blind_2D"])
    b2d_r_diff = float(np.max(np.abs(b2d_ring["dose"][0::2] - b2d_ring["dose"][1::2])))
    require(b2d_r_diff <= 1e-12, f"Ring blind_2d partner diff > 1e-12: {b2d_r_diff}")

    ring_sign, ring_mag_shuf = make_sign_only_and_mag_shuf(nb_ring["dose"], tag="m3d26_ring")
    ring_reassign = make_molecule_reassignments(
        nb_ring["dose"], tag="m3d26_ring", n_replicates=4, cell_ids_per_pair=bundle["B_test__cell_id"]
    )

    # --- 2. Chiral cohort: C_cal -> C_test (indep + exact mirror + second-seed replication subset!) ---
    y_C = bundle["C_cal__y"].astype(np.float64)
    ch_ind = calibrate_linear_ridge(
        bundle["C_cal__Chiral3D_Clifford"], y_C, bundle["C_test__Chiral3D_Clifford"], center=False
    )
    ch_mir = calibrate_linear_ridge(
        bundle["C_cal__Chiral3D_Clifford"], y_C, bundle["C_test_mirror__Chiral3D_Clifford"], center=False
    )
    b2d_ch_ind = calibrate_linear_ridge(bundle["C_cal__Blind_2D"], y_C, bundle["C_test__Blind_2D"])
    b2d_ch_mir = calibrate_linear_ridge(bundle["C_cal__Blind_2D"], y_C, bundle["C_test_mirror__Blind_2D"])
    e3_ch_ind = calibrate_linear_ridge(bundle["C_cal__Global_Spec3D"], y_C, bundle["C_test__Global_Spec3D"])
    e3_ch_mir = calibrate_linear_ridge(bundle["C_cal__Global_Spec3D"], y_C, bundle["C_test_mirror__Global_Spec3D"])

    mir_e3_diff = float(np.max(np.abs(e3_ch_mir["dose"][0::2] - e3_ch_mir["dose"][1::2])))
    mir_b2d_diff = float(np.max(np.abs(b2d_ch_mir["dose"][0::2] - b2d_ch_mir["dose"][1::2])))
    mir_ch_odd = float(np.max(np.abs(ch_mir["dose"][0::2] + ch_mir["dose"][1::2])))
    require(mir_e3_diff <= 1e-12, f"Chiral mirror E(3) dose diff > 1e-12: {mir_e3_diff}")
    require(mir_b2d_diff <= 1e-12, f"Chiral mirror Blind_2D dose diff > 1e-12: {mir_b2d_diff}")
    require(mir_ch_odd <= 1e-12, f"Chiral mirror odd dose residual > 1e-12: {mir_ch_odd}")

    ch_sign, ch_mag_shuf = make_sign_only_and_mag_shuf(ch_ind["dose"], tag="m3d26_chiral")
    ch_reassign = make_molecule_reassignments(ch_ind["dose"], tag="m3d26_chiral", n_replicates=4)

    # Independent conformer second-seed replication subset (if present in bundle)
    ch_rep2_out = None
    if "C_test_rep2__Chiral3D_Clifford" in bundle:
        ch_rep2 = calibrate_linear_ridge(
            bundle["C_cal__Chiral3D_Clifford"], y_C, bundle["C_test_rep2__Chiral3D_Clifford"], center=False
        )
        e3_rep2 = calibrate_linear_ridge(
            bundle["C_cal__Global_Spec3D"], y_C, bundle["C_test_rep2__Global_Spec3D"]
        )
        ch_rep2_out = {
            "chiral_live": ch_rep2["dose"],
            "e3_mirror_blind": e3_rep2["dose"],
            "chiral_live_audit": audit_dose_diagnostics(ch_rep2["raw_query"], ch_rep2["norm_query"], ch_rep2["dose"], ch_rep2["c_rms"], include_signed=compute_test_metrics),
            "e3_audit": audit_dose_diagnostics(e3_rep2["raw_query"], e3_rep2["norm_query"], e3_rep2["dose"], e3_rep2["c_rms"], include_signed=compute_test_metrics),
        }

    # --- 3. Continuous Living Scale-Invariant CLR Environment Switching Suite (A1 -> C -> A2) ---
    switching = run_living_switching_suite(bundle, compute_test_metrics=compute_test_metrics)

    ring_doses = {
        "nb_live": nb_ring["dose"],
        "nb_swap": -nb_ring["dose"],
        "local_plane": lp_ring["dose"],
        "sign_only": ring_sign,
        "mag_shuf": ring_mag_shuf,
        "metric_ratio": mr_ring["dose"],
        "blind_2d": b2d_ring["dose"],
        **{f"reassign_{i}": ring_reassign[i] for i in range(4)},
        # Phase 3 (A2 -> B_test) living switching speech comparators
        "t5_p3_living_clr_cont": switching["phases"]["phase3_A2"]["arms"]["living_clr_cont"]["dose"],
        "t5_p3_prev_env_frozen": switching["phases"]["phase3_A2"]["arms"]["prev_env_frozen"]["dose"],
        "t5_p3_static_uniform": switching["phases"]["phase3_A2"]["arms"]["static_uniform"]["dose"],
        "t5_p3_static_live_lam": switching["phases"]["phase3_A2"]["arms"]["static_live_lambda_matched"]["dose"],
        "t5_p3_avail_static": switching["phases"]["phase3_A2"]["arms"]["availability_matched_static"]["dose"],
        "t5_p3_kta_static": switching["phases"]["phase3_A2"]["arms"]["kta_static"]["dose"],
        "t5_p3_direct_single": switching["phases"]["phase3_A2"]["arms"]["direct_single_channel"]["dose"],
        "t5_p3_restarted_clr": switching["phases"]["phase3_A2"]["arms"]["restarted_living_clr"]["dose"],
        "t5_p3_shadow_grad": switching["phases"]["phase3_A2"]["arms"]["shadow_initial_gradient"]["dose"],
        "t5_p3_shuffled_cal": switching["phases"]["phase3_A2"]["arms"]["shuffled_cal"]["dose"],
    }

    chiral_ind_doses = {
        "chiral_live": ch_ind["dose"],
        "chiral_swap": -ch_ind["dose"],
        "sign_only": ch_sign,
        "mag_shuf": ch_mag_shuf,
        "e3_mirror_blind": e3_ch_ind["dose"],
        "blind_2d": b2d_ch_ind["dose"],
        **{f"reassign_{i}": ch_reassign[i] for i in range(4)},
        # Phase 2 (C -> C_test) living switching speech comparators
        "t5_p2_living_clr_cont": switching["phases"]["phase2_C"]["arms"]["living_clr_cont"]["dose"],
        "t5_p2_prev_env_frozen": switching["phases"]["phase2_C"]["arms"]["prev_env_frozen"]["dose"],
        "t5_p2_static_uniform": switching["phases"]["phase2_C"]["arms"]["static_uniform"]["dose"],
        "t5_p2_static_live_lam": switching["phases"]["phase2_C"]["arms"]["static_live_lambda_matched"]["dose"],
        "t5_p2_avail_static": switching["phases"]["phase2_C"]["arms"]["availability_matched_static"]["dose"],
        "t5_p2_kta_static": switching["phases"]["phase2_C"]["arms"]["kta_static"]["dose"],
        "t5_p2_direct_single": switching["phases"]["phase2_C"]["arms"]["direct_single_channel"]["dose"],
        "t5_p2_restarted_clr": switching["phases"]["phase2_C"]["arms"]["restarted_living_clr"]["dose"],
        "t5_p2_shadow_grad": switching["phases"]["phase2_C"]["arms"]["shadow_initial_gradient"]["dose"],
        "t5_p2_shuffled_cal": switching["phases"]["phase2_C"]["arms"]["shuffled_cal"]["dose"],
    }

    chiral_mir_doses = {
        "chiral_live": ch_mir["dose"],
        "e3_mirror_blind": e3_ch_mir["dose"],
        "blind_2d": b2d_ch_mir["dose"],
    }

    normalization_audits = {
        "ring_nb_live": audit_dose_diagnostics(nb_ring["raw_query"], nb_ring["norm_query"], nb_ring["dose"], nb_ring["c_rms"], include_signed=compute_test_metrics),
        "ring_local_plane": audit_dose_diagnostics(lp_ring["raw_query"], lp_ring["norm_query"], lp_ring["dose"], lp_ring["c_rms"], include_signed=compute_test_metrics),
        "ring_metric_ratio": audit_dose_diagnostics(mr_ring["raw_query"], mr_ring["norm_query"], mr_ring["dose"], mr_ring["c_rms"], include_signed=compute_test_metrics),
        "ring_blind_2d": audit_dose_diagnostics(b2d_ring["raw_query"], b2d_ring["norm_query"], b2d_ring["dose"], b2d_ring["c_rms"], include_signed=compute_test_metrics),
        "chiral_ind_live": audit_dose_diagnostics(ch_ind["raw_query"], ch_ind["norm_query"], ch_ind["dose"], ch_ind["c_rms"], include_signed=compute_test_metrics),
        "chiral_ind_e3": audit_dose_diagnostics(e3_ch_ind["raw_query"], e3_ch_ind["norm_query"], e3_ch_ind["dose"], e3_ch_ind["c_rms"], include_signed=compute_test_metrics),
        "chiral_ind_blind_2d": audit_dose_diagnostics(b2d_ch_ind["raw_query"], b2d_ch_ind["norm_query"], b2d_ch_ind["dose"], b2d_ch_ind["c_rms"], include_signed=compute_test_metrics),
        "chiral_mir_live": audit_dose_diagnostics(ch_mir["raw_query"], ch_mir["norm_query"], ch_mir["dose"], ch_mir["c_rms"], include_signed=compute_test_metrics),
        "chiral_mir_e3": audit_dose_diagnostics(e3_ch_mir["raw_query"], e3_ch_mir["norm_query"], e3_ch_mir["dose"], e3_ch_mir["c_rms"], include_signed=compute_test_metrics),
        "chiral_mir_blind_2d": audit_dose_diagnostics(b2d_ch_mir["raw_query"], b2d_ch_mir["norm_query"], b2d_ch_mir["dose"], b2d_ch_mir["c_rms"], include_signed=compute_test_metrics),
    }

    return {
        "ring_doses": ring_doses,
        "chiral_ind_doses": chiral_ind_doses,
        "chiral_mir_doses": chiral_mir_doses,
        "chiral_rep2": ch_rep2_out,
        "normalization_audits": normalization_audits,
        "switching": switching,
        "symmetry_checks": {
            "ring_b2d_partner_diff": b2d_r_diff,
            "chiral_mir_e3_diff": mir_e3_diff,
            "chiral_mir_b2d_diff": mir_b2d_diff,
            "chiral_mir_odd_resid": mir_ch_odd,
        },
    }
