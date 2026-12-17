"""Independent metric computation and pre-registered gate evaluator for R-X8.

Recomputes every summary, paired difference, deterministic stratified studentized
null-centered paired bootstrap p-value, Holm-Bonferroni family-wise adjustment,
stratified studentized bootstrap-t and percentile 95% CIs, encounter-level alignment
diagnostic, and gate verdict directly from saved raw arrays.
"""
import numpy as np
from scipy.stats import wilcoxon

from .world import N, RING_COS, WARMUP, require

NON_OSC_BASELINES = (
    "uniform",
    "cum_counts",
    "ewma_counts",
    "sliding_counts",
    "diffusion_kernel",
    "spectral_counts",
)

CAUSAL_ABLATIONS = (
    "frozen_k",
    "frozen_q",
    "mean_matched_k",
    "scrambled_k",
)

COHERENCE_GATE_CONTROLS = (
    "ungated_clr",
    "hebbian",
    "ewma_hebbian",
)


def episode_kl_series(pred_P, true_P):
    """Exact expected KL divergence D_KL(true_P || pred_P) at every (episode, step)."""
    require(pred_P.shape == true_P.shape, "Prediction shape mismatch")
    require(np.isfinite(pred_P).all() and pred_P.min() >= 0.0, "Invalid probabilities")
    row_sums = pred_P.sum(axis=-1)
    require(np.allclose(row_sums, 1.0, atol=1e-9), "Probabilities must sum to 1")
    mask = true_P > 0.0
    ratio = np.where(mask, np.clip(true_P, 1e-15, 1.0) / np.clip(pred_P, 1e-15, 1.0), 1.0)
    return np.sum(np.where(mask, true_P * np.log(ratio), 0.0), axis=-1)


def episode_realized_loss(pred_P, walks):
    """Realized online cross-entropy -log pred_P[e, t, v_t] at every (episode, step)."""
    n, horizon, _ = pred_P.shape
    ar = np.arange(n)[:, None]
    ts = np.arange(horizon)[None, :]
    v = walks[:, 1:]
    probs = np.clip(pred_P[ar, ts, v], 1e-15, 1.0)
    return -np.log(probs)


def window_vectors(series, answers):
    """Extract independent episode-level mean scores for each pre-registered window."""
    modes = answers["modes"]
    sw_times = answers["sw_times"]
    reverse = bool(answers["reverse"])
    if not reverse:
        sw_idx = np.where(modes == 1)[0]
        sw_vec = np.array([series[i, int(sw_times[i]) + 5:].mean() for i in sw_idx], dtype=np.float64)
        return dict(
            all=series[:, WARMUP:].mean(axis=1),
            geo_all=series[modes < 3, WARMUP:].mean(axis=1),
            steady_near=series[modes == 0, WARMUP:].mean(axis=1),
            switch_post=sw_vec,
            flood_mid=series[modes == 2, 50:85].mean(axis=1),
            return_immediate=series[modes == 2, 85:90].mean(axis=1),
            return_post=series[modes == 2, 90:].mean(axis=1),
            steady_uniform=series[modes == 3, WARMUP:].mean(axis=1),
        )
    return dict(
        all=series[:, WARMUP:].mean(axis=1),
        steady_far=series[modes == 0, WARMUP:].mean(axis=1),
        far_mid_near=series[modes == 1, 50:85].mean(axis=1),
        far_return=series[modes == 1, 90:].mean(axis=1),
    )


def window_strata(answers, win):
    """Return mode labels aligned with `window_vectors(..., win)` for stratified resampling."""
    modes = answers["modes"]
    if win == "all":
        return modes
    if win == "geo_all":
        return modes[modes < 3]
    return None


def ring_correlations(Q, answers, target_mode=2):
    """Per-episode Pearson correlation between spin Gram matrix and true ring cosines."""
    modes = answers["modes"]
    perms = answers["perms"]
    tri = np.triu_indices(N, 1)
    ref = RING_COS[tri]
    idx = np.where(modes == target_mode)[0]
    vals = []
    for i in idx:
        qr = Q[i, perms[i]]
        G = qr @ qr.T
        g_vec = G[tri]
        if np.std(g_vec) < 1e-12:
            vals.append(0.0)
        else:
            vals.append(float(np.corrcoef(g_vec, ref)[0, 1]))
    return np.array(vals, dtype=np.float64)


def paired_test(diff, tag_seed, strata=None, n_boot=100000):
    """Deterministic stratified studentized null-centered paired bootstrap test of the
    composite mean null H0: sum_g w_g E[diff_g] = 0 with fixed registered weights w_g = n_g / n.

    Resampling centered within-stratum residuals z_{g,i} = d_{g,i} - mean(d_g) yields the
    pivotal studentized statistic T* = (mu* - mu_hat) / SE*, which is algebraically invariant
    to any stratum mean decomposition satisfying sum_g w_g mu_g = 0 and requires neither
    sign-flip symmetry nor equal stratum means. Secondary descriptive Wilcoxon signed-rank
    p-values are also recorded.
    """
    d = np.asarray(diff, dtype=np.float64)
    n = len(d)
    require(n >= 2 and np.isfinite(d).all(), "Invalid paired diff vector")
    if strata is None:
        st = np.zeros(n, dtype=np.int64)
        stratified = False
    else:
        st = np.asarray(strata)
        require(len(st) == n, "Strata length mismatch")
        stratified = True

    groups = []
    var_obs = 0.0
    mean_d = 0.0
    for grp in np.unique(st):
        g_vals = d[st == grp]
        gn = len(g_vals)
        require(gn >= 2, f"Stratum {grp} requires >= 2 episodes for variance estimate")
        w = gn / n
        gm = float(g_vals.mean())
        gv = float(g_vals.var(ddof=1))
        mean_d += w * gm
        var_obs += (w * w / gn) * gv
        groups.append((g_vals - gm, gn, w))

    se_obs = float(np.sqrt(max(var_obs, 0.0)))

    if np.all(d == 0.0):
        return dict(
            n=int(n),
            mean_diff=0.0,
            se_stratified=0.0,
            t_stat=0.0,
            ci95=[0.0, 0.0],
            ci95_percentile=[0.0, 0.0],
            stratified=stratified,
            n_pos=0,
            n_neg=0,
            p_raw=1.0,
            p_wilcoxon=1.0,
        )

    _, pw = wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
    p_wilcoxon = float(pw)

    if se_obs <= 1e-15:
        # Degenerate zero within-stratum variance with nonzero observed mean
        return dict(
            n=int(n),
            mean_diff=float(mean_d),
            se_stratified=0.0,
            t_stat=None,
            ci95=[float(mean_d), float(mean_d)],
            ci95_percentile=[float(mean_d), float(mean_d)],
            stratified=stratified,
            n_pos=int((d > 0.0).sum()),
            n_neg=int((d < 0.0).sum()),
            p_raw=float(1.0 / (n_boot + 1)),
            p_wilcoxon=p_wilcoxon,
        )

    t_obs = float(mean_d / se_obs)
    abs_t_obs = abs(t_obs)

    rng = np.random.default_rng([9881, int(tag_seed), 3])
    chunk = 10000
    all_t = np.empty(n_boot, dtype=np.float64)
    all_centered = np.empty(n_boot, dtype=np.float64)
    exceed = 0
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        centered = np.zeros(b, dtype=np.float64)
        var_star = np.zeros(b, dtype=np.float64)
        for z_g, gn, w in groups:
            idx = rng.integers(0, gn, size=(b, gn))
            samp = z_g[idx]
            centered += w * samp.mean(axis=1)
            var_star += (w * w / gn) * samp.var(axis=1, ddof=1)
        se_star = np.sqrt(np.maximum(var_star, 0.0))
        t_star = np.empty(b, dtype=np.float64)
        pos_se = se_star > 1e-15
        t_star[pos_se] = centered[pos_se] / se_star[pos_se]
        if not np.all(pos_se):
            zero_se = ~pos_se
            tiny_c = np.abs(centered[zero_se]) <= 1e-15
            t_star[zero_se] = np.where(tiny_c, 0.0, np.copysign(np.inf, centered[zero_se]))
        exceed += int((np.abs(t_star) >= abs_t_obs - 1e-12).sum())
        all_t[done:done + b] = t_star
        all_centered[done:done + b] = centered
        done += b

    p_boot = float((1 + exceed) / (n_boot + 1))
    p_lo, p_hi = np.percentile(mean_d + all_centered, [2.5, 97.5])
    qt_lo, qt_hi = np.percentile(all_t, [2.5, 97.5])
    if np.isfinite(qt_lo) and np.isfinite(qt_hi):
        ci_stud = [float(mean_d - qt_hi * se_obs), float(mean_d - qt_lo * se_obs)]
    else:
        ci_stud = [float(p_lo), float(p_hi)]

    return dict(
        n=int(n),
        mean_diff=float(mean_d),
        se_stratified=se_obs,
        t_stat=t_obs,
        ci95=ci_stud,
        ci95_percentile=[float(p_lo), float(p_hi)],
        stratified=stratified,
        n_pos=int((d > 0.0).sum()),
        n_neg=int((d < 0.0).sum()),
        p_raw=p_boot,
        p_wilcoxon=p_wilcoxon,
    )


def holm_bonferroni(records):
    """Apply exact step-down Holm-Bonferroni family-wise adjustment in place."""
    m = len(records)
    order = sorted(range(m), key=lambda k: records[k]["p_raw"])
    running = 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, (m - rank) * records[k]["p_raw"])
        running = max(running, adj)
        records[k]["p_holm"] = float(running)
    return records


def encounter_flood_diagnostics(live_st, answers):
    """Microscopic encounter-level diagnostics on flood transitions t in [45, 84] of mode 2 (P1.4)."""
    modes = answers["modes"]
    m2 = modes == 2
    c1 = live_st["enc_c_pre_s1"][m2, 45:85]
    c2 = live_st["enc_c_pre_s2"][m2, 45:85]
    kb = live_st["enc_k_before"][m2, 45:85]
    ka = live_st["enc_k_after"][m2, 45:85]

    neg_s1 = c1 <= 0.0
    neg_s2 = c2 <= 0.0
    virgin = kb == 0.0
    virgin_neg_s1 = virgin & neg_s1
    virgin_neg_s2 = virgin & neg_s2
    stayed_zero = ka == 0.0

    def rate(num_mask, den_mask):
        den = int(den_mask.sum())
        return float(num_mask.sum() / den) if den > 0 else 0.0

    return dict(
        total_flood_encounters=int(c1.size),
        frac_c_pre_s1_nonpos=float(neg_s1.mean()),
        frac_c_pre_s2_nonpos=float(neg_s2.mean()),
        frac_reversed_by_stage1_given_neg_s1=rate(neg_s1 & (~neg_s2), neg_s1),
        virgin_neg_s1_count=int(virgin_neg_s1.sum()),
        virgin_neg_s1_stayed_zero_rate=rate(virgin_neg_s1 & stayed_zero, virgin_neg_s1),
        virgin_neg_s2_count=int(virgin_neg_s2.sum()),
        virgin_neg_s2_stayed_zero_rate=rate(virgin_neg_s2 & stayed_zero, virgin_neg_s2),
        mean_k_after_virgin_neg_s1=float(ka[virgin_neg_s1].mean()) if int(virgin_neg_s1.sum()) > 0 else 0.0,
    )


def summarize_eval(arm_preds, living_states, answers, refine_summary):
    """Recompute all metrics and evaluate pre-registered Gates 1-5 on the confirmatory split."""
    true_P = answers["true_P"]
    walks = answers["walks"]

    kl_vecs = {}
    ce_vecs = {}
    arm_means = {}
    for name, pred in arm_preds.items():
        kl = episode_kl_series(pred, true_P)
        ce = episode_realized_loss(pred, walks)
        kv = window_vectors(kl, answers)
        cv = window_vectors(ce, answers)
        kl_vecs[name] = kv
        ce_vecs[name] = cv
        arm_means[name] = dict(
            kl={w: float(v.mean()) for w, v in kv.items()},
            realized_ce={w: float(v.mean()) for w, v in cv.items()},
        )

    # Structural landmark correlations (mode 2: river_flood_return, after completing t=44 and t=84)
    ring_pre = {}
    ring_post = {}
    for name, st in living_states.items():
        if "Q_pre" in st and "Q_post" in st:
            rp = ring_correlations(st["Q_pre"], answers, target_mode=2)
            rq = ring_correlations(st["Q_post"], answers, target_mode=2)
            ring_pre[name] = rp
            ring_post[name] = rq
            arm_means[name]["ring_m2_pre"] = float(rp.mean())
            arm_means[name]["ring_m2_post"] = float(rq.mean())

    # Gate 1: Physics, Capital Conservation, Restoration, & Numerical Refinement
    live_st = living_states["live"]
    min_dF_stages = [float(x) for x in live_st["min_dF_stages"]]
    min_dF_posture = float(live_st["min_dF_posture"])
    man_bal_err = float(live_st["man_balance_err"])
    post_bal_err = float(live_st["post_balance_err"])
    restore_max_diff = float(np.max(np.abs(arm_preds["live"] - arm_preds["restored_k"])))
    gate1_checks = dict(
        manifold_capital_monotone=all(x >= -1e-7 for x in min_dF_stages),
        posture_capital_monotone=min_dF_posture >= -1e-12,
        manifold_balance_exact=man_bal_err < 1e-10,
        posture_balance_exact=post_bal_err < 1e-12,
        restoration_bit_exact=restore_max_diff == 0.0,
        refinement_coarse_exact=float(refine_summary["coarse_vs_eval_max_diff"]) == 0.0,
        refinement_prob_bound=float(refine_summary["max_prob_diff"]) < 2e-3,
        refinement_kl_bound=float(refine_summary["max_kl_diff"]) < 5e-4,
    )
    gate1 = dict(
        passed=all(gate1_checks.values()),
        checks=gate1_checks,
        min_dF_stages=min_dF_stages,
        min_dF_posture=min_dF_posture,
        man_balance_err=man_bal_err,
        post_balance_err=post_bal_err,
        mean_man_auto_gain=float(live_st["total_man_auto_gain"].mean()),
        mean_man_ext_work=float(live_st["total_man_ext_work"].mean()),
        mean_post_auto_gain=float(live_st["total_post_auto_gain"].mean()),
        mean_post_ext_work=float(live_st["total_post_ext_work"].mean()),
        restore_max_diff=restore_max_diff,
        refinement=refine_summary,
    )

    # Gate 2: Advantage Over ALL Non-Oscillator Baselines
    g2_tests = []
    seed_i = 100
    for b in NON_OSC_BASELINES:
        for win, margin in (("all", 0.03), ("switch_post", 0.02), ("flood_mid", 0.02), ("return_post", 0.02)):
            seed_i += 1
            rec = paired_test(kl_vecs[b][win] - kl_vecs["live"][win], seed_i, strata=window_strata(answers, win))
            rec.update(kind="kl", comparator=b, window=win, required_margin=margin)
            g2_tests.append(rec)
        seed_i += 1
        rec_ce = paired_test(ce_vecs[b]["all"] - ce_vecs["live"]["all"], seed_i, strata=window_strata(answers, "all"))
        rec_ce.update(kind="realized_ce", comparator=b, window="all", required_margin=0.0)
        g2_tests.append(rec_ce)
    holm_bonferroni(g2_tests)
    for rec in g2_tests:
        rec["passed"] = bool(rec["mean_diff"] >= rec["required_margin"] and rec["mean_diff"] > 0.0 and rec["p_holm"] < 0.01)
    gate2 = dict(passed=all(r["passed"] for r in g2_tests), tests=g2_tests)

    # Gate 3: Causal Necessity of Coupled Living Dynamics & Bond Identity
    g3_tests = []
    seed_i = 300
    for abl in CAUSAL_ABLATIONS:
        for win in ("geo_all", "switch_post", "flood_mid", "return_post"):
            seed_i += 1
            rec = paired_test(kl_vecs[abl][win] - kl_vecs["live"][win], seed_i, strata=window_strata(answers, win))
            rec.update(kind="kl", comparator=abl, window=win, required_margin=0.05)
            g3_tests.append(rec)
    holm_bonferroni(g3_tests)
    for rec in g3_tests:
        rec["passed"] = bool(rec["mean_diff"] >= rec["required_margin"] and rec["p_holm"] < 0.01)
    gate3 = dict(passed=all(r["passed"] for r in g3_tests), tests=g3_tests)

    # Gate 4: Coherence-Gated Flood Survival vs Matched Ungated CLR, Hebbian, & Forgetting Hebbian
    g4_tests = []
    seed_i = 500
    for hc in COHERENCE_GATE_CONTROLS:
        for win in ("switch_post", "flood_mid", "return_post"):
            seed_i += 1
            rec = paired_test(kl_vecs[hc][win] - kl_vecs["live"][win], seed_i)
            rec.update(kind="kl", comparator=hc, window=win, required_margin=0.04)
            g4_tests.append(rec)
        seed_i += 1
        rec_r = paired_test(ring_post["live"] - ring_post[hc], seed_i)
        rec_r.update(kind="ring_m2_post", comparator=hc, window="after_t=84", required_margin=0.15)
        g4_tests.append(rec_r)
    holm_bonferroni(g4_tests)
    for rec in g4_tests:
        rec["passed"] = bool(rec["mean_diff"] >= rec["required_margin"] and rec["p_holm"] < 0.01)
    gate4 = dict(passed=all(r["passed"] for r in g4_tests), tests=g4_tests)

    # Gate 5: Null Safety on Uniform Walks
    g5_tests = []
    seed_i = 700
    for b in ("cum_counts", "ewma_counts", "sliding_counts", "diffusion_kernel"):
        seed_i += 1
        rec = paired_test(kl_vecs[b]["steady_uniform"] - kl_vecs["live"]["steady_uniform"], seed_i)
        rec.update(kind="kl", comparator=b, window="steady_uniform", required_margin=0.0)
        g5_tests.append(rec)
    holm_bonferroni(g5_tests)
    for rec in g5_tests:
        rec["passed"] = bool(rec["mean_diff"] > 0.0 and rec["p_holm"] < 0.01)
    live_unif_mean = float(kl_vecs["live"]["steady_uniform"].mean())
    gate5 = dict(
        passed=bool(live_unif_mean <= 0.10 and all(r["passed"] for r in g5_tests)),
        live_uniform_kl=live_unif_mean,
        tests=g5_tests,
    )

    gates = dict(
        gate1_physics_and_refinement=gate1,
        gate2_beat_all_non_oscillator_baselines=gate2,
        gate3_causal_necessity_ablations=gate3,
        gate4_coherence_gated_flood_survival=gate4,
        gate5_null_safety_uniform=gate5,
    )
    all_passed = all(g["passed"] for g in gates.values())
    return dict(
        verdict="PASS" if all_passed else "FAIL",
        all_gates_passed=all_passed,
        arm_means=arm_means,
        flood_encounter_diagnostics=encounter_flood_diagnostics(live_st, answers),
        gates=gates,
    )


def summarize_reverse(arm_preds, living_states, answers):
    """Secondary exploratory summary on reverse-start (steady_far & far->near->far) walks."""
    true_P = answers["true_P"]
    walks = answers["walks"]
    out = {}
    for name, pred in arm_preds.items():
        kl = episode_kl_series(pred, true_P)
        ce = episode_realized_loss(pred, walks)
        kv = window_vectors(kl, answers)
        cv = window_vectors(ce, answers)
        entry = dict(
            kl={w: float(v.mean()) for w, v in kv.items()},
            realized_ce={w: float(v.mean()) for w, v in cv.items()},
        )
        if name in living_states and "Q_pre" in living_states[name]:
            entry["ring_m1_pre"] = float(ring_correlations(living_states[name]["Q_pre"], answers, target_mode=1).mean())
            entry["ring_m1_post"] = float(ring_correlations(living_states[name]["Q_post"], answers, target_mode=1).mean())
        out[name] = entry
    return out
