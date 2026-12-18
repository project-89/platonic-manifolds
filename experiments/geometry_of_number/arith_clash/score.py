"""Independent metric recomputation, statistical inference, and pre-registered gate evaluator for R-X9.

Recomputes every per-world metric, paired/two-sample deterministic 100,000-draw studentized
null-centered bootstrap p-value, gate-wise Holm-Bonferroni adjustment, 95% confidence intervals,
and all 6 pre-registered gate verdicts directly from archived raw arrays.
"""
import math

import numpy as np
from scipy.stats import binomtest, mannwhitneyu, wilcoxon

from .world import require

CLASSICAL_BASELINES = (
    "transition_table",
    "spectral_procrustes",
    "fixed_alt_procrustes",
    "huber_irls_procrustes",
    "tukey_irls_procrustes",
)

ABLATED_LATTICE_CONTROLS = (
    "frozen_k",
    "ungated_clr",
    "flat_living",
    "abelian_so2",
    "frozen_r",
    "frozen_q",
)

MEMORYLESS_FLOW_RIVALS = (
    "huber_flow",
    "tukey_flow",
)

INTERVENTION_ARMS = (
    "live_fork",
    "preserved_k_held",
    "scrambled_k_held",
    "restored_k",
)


def auroc(scores, labels):
    """Exact rank-based AUROC (with 0.5 tie credit); returns 0.5 if degenerate."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    require(len(pos) > 0 and len(neg) > 0, "AUROC requires both positive and negative edges")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean(diff > 0.0) + 0.5 * np.mean(diff == 0.0))


def crt_residue_contrast(Q, perm, mod_k):
    """Mean cosine similarity of same-residue-mod-k pairs minus different-residue-mod-k pairs."""
    N = len(perm)
    inv = np.empty(N, dtype=np.int64)
    inv[perm] = np.arange(N, dtype=np.int64)
    G = Q @ Q.T
    same = []
    diff = []
    for i in range(N):
        for j in range(i + 1, N):
            if (int(inv[i]) - int(inv[j])) % mod_k == 0:
                same.append(float(G[i, j]))
            else:
                diff.append(float(G[i, j]))
    require(len(same) > 0 and len(diff) > 0, f"Invalid CRT contrast mod {mod_k} for N={N}")
    return float(np.mean(same) - np.mean(diff))


def score_transition_table(res, public_obs, answers):
    """Score classical empirical frequency-table baseline (no continuous geometry)."""
    P = res["P"]  # (W, n_ops, N, N)
    N = int(public_obs["N"])
    W, n_ops, _, _ = P.shape
    held_edges = answers["held_edges"]
    zshot_mr = answers["zshot_mr"]
    zshot_rm = answers["zshot_rm"]
    gs = answers["gs"]
    n_mul = gs.shape[1]

    held_add = np.empty(W, dtype=np.float64)
    held_mul = np.empty(W, dtype=np.float64)
    zshot = np.empty(W, dtype=np.float64)
    g_exact = np.empty(W, dtype=np.float64)
    inferred_g = np.empty((W, n_mul), dtype=np.int64)

    for w in range(W):
        he_add = held_edges[w, 0]
        held_add[w] = float(np.mean(np.argmax(P[w, 0, he_add[:, 0]], axis=1) == he_add[:, 1]))
        mul_accs = []
        for op in range(1, n_ops):
            he = held_edges[w, op]
            mul_accs.append(float(np.mean(np.argmax(P[w, op, he[:, 0]], axis=1) == he[:, 1])))
        held_mul[w] = float(np.mean(mul_accs))

        Pp = P[w, 0]
        z_accs = []
        for m in range(n_mul):
            Pm = P[w, 1 + m]
            # Composing x -> x+1 then x+1 -> g(x+1) uses Pp @ Pm (row stochastic: p(v|u))
            P_mr = Pp @ Pm
            P_rm = Pm @ Pp
            e1 = zshot_mr[w, m]
            e2 = zshot_rm[w, m]
            z_accs.append(float(np.mean(np.argmax(P_mr[e1[:, 0]], axis=1) == e1[:, 1])))
            z_accs.append(float(np.mean(np.argmax(P_rm[e2[:, 0]], axis=1) == e2[:, 1])))
            # Infer multiplier k from discrete transition commutator ||Pp @ Pm - Pm @ Pp^k||_F
            errs = []
            Pp_k = np.eye(N, dtype=np.float64)
            for k in range(1, N):
                Pp_k = Pp_k @ Pp
                errs.append(float(np.linalg.norm(P_mr - Pm @ Pp_k, "fro")))
            inferred_g[w, m] = 1 + int(np.argmin(errs))
        zshot[w] = float(np.mean(z_accs))
        g_exact[w] = float(np.array_equal(inferred_g[w], gs[w]))

    arith_acc = (held_add + held_mul + zshot) / 3.0
    return dict(
        held_add=held_add,
        held_mul=held_mul,
        zshot=zshot,
        arith_acc=arith_acc,
        g_exact=g_exact,
        inferred_g=inferred_g,
    )


def score_continuous_batch(res, public_obs, answers, compute_crt_mods=()):
    """Score any continuous (Q, R, W) arm directly from saved arrays (zero label leakage)."""
    Q_all = res["Q"]  # (W, N, D)
    R_all = res["R"]  # (W, n_ops, D, D)
    W_all = res["W"]  # (W, n_ops, M_obs)
    N = int(public_obs["N"])
    obs_edges = public_obs["obs_edges"]
    held_edges = answers["held_edges"]
    is_true = answers["is_true"]
    zshot_mr = answers["zshot_mr"]
    zshot_rm = answers["zshot_rm"]
    gs = answers["gs"]
    perms = answers["perms"]

    W, n_ops, _, _ = R_all.shape
    n_mul = gs.shape[1]
    require(Q_all.shape[0] == W and obs_edges.shape[0] == W, "Batch size mismatch")
    require(np.isfinite(Q_all).all() and np.isfinite(R_all).all() and np.isfinite(W_all).all(),
            "Nonfinite continuous solution arrays")

    held_add = np.empty(W, dtype=np.float64)
    held_mul = np.empty(W, dtype=np.float64)
    held_mul_per_op = np.empty((W, n_mul), dtype=np.float64)
    zshot = np.empty(W, dtype=np.float64)
    obs_align = np.empty(W, dtype=np.float64)
    held_align = np.empty(W, dtype=np.float64)
    comm_err = np.empty(W, dtype=np.float64)
    g_exact = np.empty(W, dtype=np.float64)
    inferred_g = np.empty((W, n_mul), dtype=np.int64)
    pr = np.empty(W, dtype=np.float64)
    has_lies = bool(np.any(is_true == 0))
    auc_W = np.empty(W, dtype=np.float64) if has_lies else None
    auc_c = np.empty(W, dtype=np.float64) if has_lies else None
    lie_weight_ratio = np.empty(W, dtype=np.float64) if has_lies else None
    crt = {int(m): np.empty(W, dtype=np.float64) for m in compute_crt_mods}

    for w in range(W):
        q = Q_all[w]
        Rs = R_all[w]
        Rp = Rs[0]

        he_add = held_edges[w, 0]
        held_add[w] = float(np.mean(np.argmax((q[he_add[:, 0]] @ Rp.T) @ q.T, axis=1) == he_add[:, 1]))

        for m in range(n_mul):
            he = held_edges[w, 1 + m]
            held_mul_per_op[w, m] = float(
                np.mean(np.argmax((q[he[:, 0]] @ Rs[1 + m].T) @ q.T, axis=1) == he[:, 1])
            )
        held_mul[w] = float(np.mean(held_mul_per_op[w]))

        # Zero-shot compositions & blind commutator inference R_m R_+ R_m^T = R_+^{k_m}
        Rp_pows = [np.eye(Rp.shape[0], dtype=np.float64)]
        for _ in range(1, N):
            Rp_pows.append(Rp_pows[-1] @ Rp)

        z_accs = []
        c_errs = []
        for m in range(n_mul):
            Rm = Rs[1 + m]
            e1 = zshot_mr[w, m]
            e2 = zshot_rm[w, m]
            z_accs.append(float(np.mean(np.argmax((q[e1[:, 0]] @ (Rm @ Rp).T) @ q.T, axis=1) == e1[:, 1])))
            z_accs.append(float(np.mean(np.argmax((q[e2[:, 0]] @ (Rp @ Rm).T) @ q.T, axis=1) == e2[:, 1])))

            tgt = Rm @ Rp @ Rm.T
            errs = [float(np.linalg.norm(tgt - Rp_pows[k], "fro")) for k in range(1, N)]
            inferred_g[w, m] = 1 + int(np.argmin(errs))
            true_g = int(gs[w, m])
            c_errs.append(float(np.linalg.norm(tgt - Rp_pows[true_g], "fro")))

        zshot[w] = float(np.mean(z_accs))
        comm_err[w] = float(np.mean(c_errs))
        g_exact[w] = float(np.array_equal(inferred_g[w], gs[w]))

        # Alignments on observed and held-out edges
        obs_c_list = []
        held_c_list = []
        for op in range(n_ops):
            eo = obs_edges[w, op]
            eh = held_edges[w, op]
            co = np.sum(q[eo[:, 1]] * (q[eo[:, 0]] @ Rs[op].T), axis=1)
            ch = np.sum(q[eh[:, 1]] * (q[eh[:, 0]] @ Rs[op].T), axis=1)
            obs_c_list.append(co)
            held_c_list.append(ch)
        all_obs_c = np.concatenate(obs_c_list)
        obs_align[w] = float(np.mean(all_obs_c))
        held_align[w] = float(np.mean(np.concatenate(held_c_list)))

        if has_lies:
            all_y = is_true[w].reshape(-1)
            all_w = W_all[w].reshape(-1)
            auc_W[w] = auroc(all_w, all_y)
            auc_c[w] = auroc(all_obs_c, all_y)
            mean_true = float(np.mean(all_w[all_y == 1]))
            mean_lie = float(np.mean(all_w[all_y == 0]))
            lie_weight_ratio[w] = mean_lie / max(mean_true, 1e-12)

        G = q @ q.T
        pr[w] = float((np.trace(G) ** 2) / max(float(np.sum(G * G)), 1e-15))
        for mod_k in compute_crt_mods:
            crt[int(mod_k)][w] = crt_residue_contrast(q, perms[w], int(mod_k))

    arith_acc = (held_add + held_mul + zshot) / 3.0
    out = dict(
        held_add=held_add,
        held_mul=held_mul,
        held_mul_per_op=held_mul_per_op,
        zshot=zshot,
        arith_acc=arith_acc,
        obs_align=obs_align,
        held_align=held_align,
        comm_err=comm_err,
        g_exact=g_exact,
        inferred_g=inferred_g,
        pr=pr,
    )
    if has_lies:
        out["auc_W"] = auc_W
        out["auc_c"] = auc_c
        out["lie_weight_ratio"] = lie_weight_ratio
    for mod_k, vec in crt.items():
        out[f"crt_mod{mod_k}"] = vec
    return out


def paired_test(diff, tag_seed, strata=None, n_boot=100000):
    """Deterministic stratified studentized null-centered paired bootstrap test of
    H0: sum_g w_g E[diff_g] = 0 with fixed registered weights w_g = n_g / n.

    Also reports equal-tailed studentized bootstrap-t 95% CI, percentile 95% CI, and
    descriptive two-sided Wilcoxon signed-rank p-value.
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
        require(gn >= 2, f"Stratum {grp} requires >= 2 worlds for variance estimate")
        w = gn / n
        gm = float(g_vals.mean())
        gv = float(g_vals.var(ddof=1))
        mean_d += w * gm
        var_obs += (w * w / gn) * gv
        groups.append((g_vals - gm, gn, w))

    se_obs = float(np.sqrt(max(var_obs, 0.0)))

    if np.all(d == 0.0):
        return dict(
            method="complete_tie",
            studentized_available=False,
            n=int(n),
            mean_diff=0.0,
            se_stratified=0.0,
            t_stat=None,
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
        # Degenerate zero within-stratum variance: studentized bootstrap is undefined;
        # fall back to exact finite-sample two-sided sign test (never award 1/(n_boot+1)!).
        n_pos = int((d > 0.0).sum())
        n_neg = int((d < 0.0).sum())
        n_nz = n_pos + n_neg
        p_sign = 1.0 if (n_nz == 0 or abs(mean_d) <= 1e-15) else float(
            binomtest(n_pos, n_nz, 0.5, alternative="two-sided").pvalue
        )
        return dict(
            method="zero_variance_exact_sign_fallback",
            studentized_available=False,
            n=int(n),
            mean_diff=float(mean_d),
            se_stratified=0.0,
            t_stat=None,
            ci95=[float(mean_d), float(mean_d)],
            ci95_percentile=[float(mean_d), float(mean_d)],
            stratified=stratified,
            n_pos=n_pos,
            n_neg=n_neg,
            p_raw=p_sign,
            p_wilcoxon=p_wilcoxon,
        )

    t_obs = float(mean_d / se_obs)
    abs_t_obs = abs(t_obs)

    rng = np.random.default_rng([9981, int(tag_seed), 3])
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

    p_raw = float((exceed + 1) / (n_boot + 1))
    lo_pct, hi_pct = np.percentile(mean_d + all_centered, [2.5, 97.5])
    finite_t = all_t[np.isfinite(all_t)]
    if len(finite_t) >= int(0.95 * n_boot):
        q_lo, q_hi = np.percentile(finite_t, [2.5, 97.5])
        ci_stud = [float(mean_d - q_hi * se_obs), float(mean_d - q_lo * se_obs)]
    else:
        ci_stud = [float(lo_pct), float(hi_pct)]

    return dict(
        method="stratified_studentized_bootstrap",
        studentized_available=True,
        n=int(n),
        mean_diff=float(mean_d),
        se_stratified=se_obs,
        t_stat=t_obs,
        ci95=ci_stud,
        ci95_percentile=[float(lo_pct), float(hi_pct)],
        stratified=stratified,
        n_pos=int((d > 0.0).sum()),
        n_neg=int((d < 0.0).sum()),
        p_raw=p_raw,
        p_wilcoxon=p_wilcoxon,
    )


def paired_bounded_mean_evalue(diff, tag_seed, lam=0.95, n_boot=100000):
    """Exact finite-sample-valid bounded-mean e-value test of H0: E[diff] = 0 for independent
    paired differences d_i in [-1, 1] (used on Gate 6's bounded discrete accuracy endpoints).

    For any fixed pre-registered lam in (0, 1] and independent d_i in [-1, 1] with E[d_i] = 0:
        E = 0.5 * (prod_i (1 + lam * d_i) + prod_i (1 - lam * d_i))
    satisfies E[E] = 1 identically, so p_raw = min(1, 1 / E) is finite-sample valid at every
    significance level by Markov's inequality without symmetry, normality, or asymptotic
    assumptions, and without zero-variance resampled-SE degeneracy.

    Descriptive percentile 95% bootstrap CIs and Wilcoxon signed-rank p-values are reported
    alongside the confirmatory e-value.
    """
    d = np.asarray(diff, dtype=np.float64)
    n = len(d)
    require(n >= 2 and np.isfinite(d).all(), "Invalid paired diff vector")
    require(0.0 < float(lam) <= 1.0, f"Invalid e-value betting parameter lam={lam}")
    require(np.all((d >= -1.0 - 1e-12) & (d <= 1.0 + 1e-12)),
            "paired_bounded_mean_evalue requires d_i in [-1, 1]")
    d_clip = np.clip(d, -1.0, 1.0)

    mean_d = float(d_clip.mean())
    se_obs = float(np.sqrt(max(float(d_clip.var(ddof=1)) / n, 0.0)))
    n_pos = int((d_clip > 0.0).sum())
    n_neg = int((d_clip < 0.0).sum())

    if np.all(d_clip == 0.0):
        return dict(
            method="complete_tie",
            studentized_available=False,
            t_stat=None,
            lam=float(lam),
            e_value=1.0,
            n=int(n),
            mean_diff=0.0,
            se=0.0,
            ci95_percentile=[0.0, 0.0],
            n_pos=0,
            n_neg=0,
            p_raw=1.0,
            p_wilcoxon=1.0,
        )

    _, pw = wilcoxon(d_clip, zero_method="wilcox", alternative="two-sided", method="auto")
    p_wilcoxon = float(pw)

    # Exact finite-sample e-value (computed in log-space for overflow safety when lam < 1)
    f_pos = 1.0 + float(lam) * d_clip
    f_neg = 1.0 - float(lam) * d_clip
    e_pos = 0.0 if np.any(f_pos <= 0.0) else float(np.exp(np.sum(np.log(f_pos))))
    e_neg = 0.0 if np.any(f_neg <= 0.0) else float(np.exp(np.sum(np.log(f_neg))))
    e_val = 0.5 * (e_pos + e_neg)
    p_raw = 1.0 if e_val <= 1.0 else float(min(1.0, 1.0 / e_val))

    if se_obs <= 1e-15:
        ci_pct = [mean_d, mean_d]
    else:
        z = d_clip - mean_d
        rng = np.random.default_rng([9983, int(tag_seed), 3])
        chunk = 10000
        all_centered = np.empty(n_boot, dtype=np.float64)
        done = 0
        while done < n_boot:
            b = min(chunk, n_boot - done)
            samp = z[rng.integers(0, n, size=(b, n))]
            all_centered[done:done + b] = samp.mean(axis=1)
            done += b
        lo_pct, hi_pct = np.percentile(mean_d + all_centered, [2.5, 97.5])
        ci_pct = [float(lo_pct), float(hi_pct)]

    return dict(
        method="exact_bounded_mean_evalue",
        studentized_available=False,
        t_stat=None,
        lam=float(lam),
        e_value=float(e_val),
        n=int(n),
        mean_diff=mean_d,
        se=se_obs,
        ci95_percentile=ci_pct,
        n_pos=n_pos,
        n_neg=n_neg,
        p_raw=p_raw,
        p_wilcoxon=p_wilcoxon,
    )


def paired_binary_mcnemar(x, y):
    """Exact finite-sample two-sided McNemar test for paired binary indicators x, y in {0, 1}.

    Avoids the discrete zero-variance breakdown of studentized bootstrap on binary recovery rates.
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    require(len(a) == len(b) and len(a) >= 2, "Invalid paired binary vectors")
    require(np.all((a == 0.0) | (a == 1.0)) and np.all((b == 0.0) | (b == 1.0)),
            "paired_binary_mcnemar requires binary {0, 1} inputs")
    d = a - b
    n_pos = int((d > 0.0).sum())
    n_neg = int((d < 0.0).sum())
    n_disc = n_pos + n_neg
    p_exact = 1.0 if n_disc == 0 else float(binomtest(n_pos, n_disc, 0.5, alternative="two-sided").pvalue)
    return dict(
        method="exact_two_sided_mcnemar",
        n=int(len(a)),
        mean_x=float(np.mean(a)),
        mean_y=float(np.mean(b)),
        mean_diff=float(np.mean(d)),
        n_pos=n_pos,
        n_neg=n_neg,
        n_discordant=n_disc,
        p_raw=p_exact,
    )


def unpaired_test(x, y, tag_seed, n_boot=100000):
    """Deterministic two-sample Welch-studentized null-centered bootstrap test of H0: E[X] = E[Y],
    requiring neither equal variances nor identical shapes, plus secondary Mann-Whitney U p-value.
    """
    a = np.asarray(x, dtype=np.float64)
    b_arr = np.asarray(y, dtype=np.float64)
    na, nb = len(a), len(b_arr)
    require(na >= 2 and nb >= 2 and np.isfinite(a).all() and np.isfinite(b_arr).all(),
            "Invalid unpaired vectors")

    ma, mb = float(a.mean()), float(b_arr.mean())
    va, vb = float(a.var(ddof=1)), float(b_arr.var(ddof=1))
    diff = ma - mb
    se_obs = float(np.sqrt(max(va / na + vb / nb, 0.0)))
    _, pmwu = mannwhitneyu(a, b_arr, alternative="two-sided")
    p_mwu = float(pmwu)

    if diff == 0.0 and se_obs <= 1e-15:
        return dict(
            method="complete_tie",
            studentized_available=False,
            n_x=int(na), n_y=int(nb), mean_x=ma, mean_y=mb, mean_diff=0.0,
            se_welch=0.0, t_stat=None, ci95=[0.0, 0.0], ci95_percentile=[0.0, 0.0],
            p_raw=1.0, p_mwu=p_mwu,
        )
    if se_obs <= 1e-15:
        # Degenerate zero-variance samples (every x identical, every y identical, x != y):
        # studentized Welch bootstrap is undefined; exact two-sided permutation p-value is
        # min(1, 2 / C(na + nb, na)) (never award artificial 1/(n_boot+1)!).
        p_perm = float(min(1.0, 2.0 / math.comb(na + nb, na)))
        return dict(
            method="zero_variance_exact_perm_fallback",
            studentized_available=False,
            n_x=int(na), n_y=int(nb), mean_x=ma, mean_y=mb, mean_diff=diff,
            se_welch=0.0, t_stat=None, ci95=[diff, diff], ci95_percentile=[diff, diff],
            p_raw=p_perm, p_mwu=p_mwu,
        )

    t_obs = float(diff / se_obs)
    abs_t_obs = abs(t_obs)
    za = a - ma
    zb = b_arr - mb

    rng = np.random.default_rng([9982, int(tag_seed), 3])
    chunk = 10000
    all_t = np.empty(n_boot, dtype=np.float64)
    all_centered = np.empty(n_boot, dtype=np.float64)
    exceed = 0
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        sa = za[rng.integers(0, na, size=(m, na))]
        sb = zb[rng.integers(0, nb, size=(m, nb))]
        c = sa.mean(axis=1) - sb.mean(axis=1)
        se_star = np.sqrt(np.maximum(sa.var(axis=1, ddof=1) / na + sb.var(axis=1, ddof=1) / nb, 0.0))
        t_star = np.empty(m, dtype=np.float64)
        pos_se = se_star > 1e-15
        t_star[pos_se] = c[pos_se] / se_star[pos_se]
        if not np.all(pos_se):
            zero_se = ~pos_se
            tiny_c = np.abs(c[zero_se]) <= 1e-15
            t_star[zero_se] = np.where(tiny_c, 0.0, np.copysign(np.inf, c[zero_se]))
        exceed += int((np.abs(t_star) >= abs_t_obs - 1e-12).sum())
        all_t[done:done + m] = t_star
        all_centered[done:done + m] = c
        done += m

    p_raw = float((exceed + 1) / (n_boot + 1))
    lo_pct, hi_pct = np.percentile(diff + all_centered, [2.5, 97.5])
    finite_t = all_t[np.isfinite(all_t)]
    if len(finite_t) >= int(0.95 * n_boot):
        q_lo, q_hi = np.percentile(finite_t, [2.5, 97.5])
        ci_stud = [float(diff - q_hi * se_obs), float(diff - q_lo * se_obs)]
    else:
        ci_stud = [float(lo_pct), float(hi_pct)]

    return dict(
        method="welch_studentized_bootstrap",
        studentized_available=True,
        n_x=int(na),
        n_y=int(nb),
        mean_x=ma,
        mean_y=mb,
        mean_diff=diff,
        se_welch=se_obs,
        t_stat=t_obs,
        ci95=ci_stud,
        ci95_percentile=[float(lo_pct), float(hi_pct)],
        p_raw=p_raw,
        p_mwu=p_mwu,
    )


def holm_adjust(tests_dict):
    """Exact step-down Holm-Bonferroni adjustment across a gate's family of primary tests."""
    keys = sorted(tests_dict.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: tests_dict[k]["p_raw"])
    running = 0.0
    for rank, k in enumerate(order):
        adj = min(1.0, (m - rank) * tests_dict[k]["p_raw"])
        running = max(running, adj)
        tests_dict[k]["p_holm"] = float(running)
    return tests_dict


def _concat_metric(m_f13, m_f19, key):
    return np.concatenate([m_f13[key], m_f19[key]])


def _summarize_arm_split_a(m13, m19, is_discrete=False):
    out = {}
    keys = ("held_add", "held_mul", "zshot", "arith_acc", "g_exact") if is_discrete else (
        "held_add", "held_mul", "zshot", "arith_acc", "obs_align", "held_align",
        "comm_err", "g_exact", "pr", "auc_W", "auc_c", "lie_weight_ratio",
    )
    for k in keys:
        v13, v19 = m13[k], m19[k]
        v_all = np.concatenate([v13, v19])
        out[k] = dict(
            pooled=float(np.mean(v_all)),
            f13=float(np.mean(v13)),
            f19=float(np.mean(v19)),
        )
    return out


def evaluate_all_gates(
    split_a_metrics,
    split_a_states,
    refine_info,
    split_b_metrics,
    split_b_states,
    split_c_metrics,
    split_c_states,
    split_c_answers,
    n_boot=100000,
):
    """Evaluate all 6 pre-registered gates directly from recomputed per-world metrics and raw states."""
    n13 = len(split_a_metrics["live"]["f13"]["arith_acc"])
    n19 = len(split_a_metrics["live"]["f19"]["arith_acc"])
    strata_a = np.concatenate([np.zeros(n13, dtype=np.int64), np.ones(n19, dtype=np.int64)])

    # ── GATE 1: Living physics, capital ascent, SO(D) orthogonality, restoration & step-halving ──
    monitored_min_dFs = [
        float(split_a_states["live"]["f13"]["min_dF_all"]),
        float(split_a_states["live"]["f19"]["min_dF_all"]),
    ]
    monitored_balances = [
        float(split_a_states["live"]["f13"]["balance_err"]),
        float(split_a_states["live"]["f19"]["balance_err"]),
    ]
    for ring in ("z15", "f17"):
        for d_rec in split_b_states[ring].values():
            monitored_min_dFs.append(float(d_rec["min_dF_all"]))
            monitored_balances.append(float(d_rec["balance_err"]))
    for d_rec in split_c_states.values():
        monitored_min_dFs.append(float(d_rec["min_dF_all"]))
        monitored_balances.append(float(d_rec["balance_err"]))

    live_min_dF = min(monitored_min_dFs)
    live_balance_err = max(monitored_balances)
    all_ortho_errs = []
    all_det_errs = []
    all_norm_errs = []
    for arm, by_field in split_a_states.items():
        if arm in CLASSICAL_BASELINES:
            continue
        for f_rec in by_field.values():
            all_ortho_errs.append(float(f_rec["ortho_err"]))
            all_det_errs.append(float(f_rec["det_err"]))
            all_norm_errs.append(float(f_rec["norm_err"]))
    for ring in ("z15", "f17"):
        for d_rec in split_b_states[ring].values():
            all_ortho_errs.append(float(d_rec["ortho_err"]))
            all_det_errs.append(float(d_rec["det_err"]))
            all_norm_errs.append(float(d_rec["norm_err"]))
    for d_rec in split_c_states.values():
        all_ortho_errs.append(float(d_rec["ortho_err"]))
        all_det_errs.append(float(d_rec["det_err"]))
        all_norm_errs.append(float(d_rec["norm_err"]))

    max_ortho_err = max(all_ortho_errs)
    max_det_err = max(all_det_errs)
    max_norm_err = max(all_norm_errs)

    restored_diff = max(
        float(np.max(np.abs(split_a_states["restored_k"][fld][arr] - split_a_states["live"][fld][arr])))
        for fld in ("f13", "f19")
        for arr in ("Q", "R", "K", "best_restart", "F_end_all")
    )

    # Verify matched pre-intervention fork across `live_fork`, `preserved_k_held`, `scrambled_k_held` (P1.1)
    fork_pre_int_diff = 0.0
    fork_sorted_k_diff = 0.0
    for fld in ("f13", "f19"):
        lf = split_a_states["live_fork"][fld]
        pr_st = split_a_states["preserved_k_held"][fld]
        sc_st = split_a_states["scrambled_k_held"][fld]
        for arr in ("best_restart", "Q_at_int", "R_at_int", "K_at_int", "F_at_int"):
            fork_pre_int_diff = max(
                fork_pre_int_diff,
                float(np.max(np.abs(lf[arr] - pr_st[arr]))),
                float(np.max(np.abs(lf[arr] - sc_st[arr]))),
            )
        fork_sorted_k_diff = max(
            fork_sorted_k_diff,
            float(np.max(np.abs(np.sort(pr_st["K"], axis=-1) - np.sort(sc_st["K"], axis=-1)))),
        )

    gate1_checks = dict(
        capital_monotone=bool(live_min_dF >= -1e-7),
        capital_balance=bool(live_balance_err < 1e-10),
        so_orthogonality=bool(max_ortho_err < 1e-12 and max_det_err < 1e-12),
        unit_sphere_norms=bool(max_norm_err < 1e-12),
        restoration_bit_exact=bool(restored_diff == 0.0),
        causal_fork_pre_int_exact=bool(fork_pre_int_diff == 0.0),
        causal_fork_sorted_k_exact=bool(fork_sorted_k_diff == 0.0),
        refinement_coarse_bit_exact=bool(refine_info["coarse_vs_eval_max_diff"] == 0.0),
        refinement_fine_capital_monotone=bool(refine_info["fine_min_dF_all"] >= -1e-7),
        refinement_mean_arith_conv=bool(refine_info["abs_mean_arith_acc_diff"] <= 0.02),
        refinement_mean_align_conv=bool(refine_info["abs_mean_held_align_diff"] <= 0.01),
        refinement_mean_comm_conv=bool(refine_info["abs_mean_comm_err_diff"] <= 0.05),
    )
    gate1 = dict(
        passed=all(gate1_checks.values()),
        checks=gate1_checks,
        live_min_dF_all=live_min_dF,
        live_balance_err=live_balance_err,
        max_ortho_err=max_ortho_err,
        max_det_err=max_det_err,
        max_norm_err=max_norm_err,
        restored_vs_live_max_diff=restored_diff,
        causal_fork_pre_int_max_diff=fork_pre_int_diff,
        causal_fork_sorted_k_max_diff=fork_sorted_k_diff,
        refinement=refine_info,
    )

    # ── GATE 2: Corrupted prime fields — `live` beats all 5 classical + all 6 ablated controls ──
    live_arith = _concat_metric(split_a_metrics["live"]["f13"], split_a_metrics["live"]["f19"], "arith_acc")
    live_g = _concat_metric(split_a_metrics["live"]["f13"], split_a_metrics["live"]["f19"], "g_exact")

    g2_tests = {}
    rivals_g2 = list(CLASSICAL_BASELINES) + list(ABLATED_LATTICE_CONTROLS)
    for idx, arm in enumerate(rivals_g2):
        arm_arith = _concat_metric(split_a_metrics[arm]["f13"], split_a_metrics[arm]["f19"], "arith_acc")
        g2_tests[f"arith_acc_vs_{arm}"] = paired_test(
            live_arith - arm_arith, tag_seed=200 + idx, strata=strata_a, n_boot=n_boot
        )
    holm_adjust(g2_tests)
    g2_all_sig = all(t["mean_diff"] > 0.0 and t["p_holm"] < 0.01 for t in g2_tests.values())
    live_g_rate = float(np.mean(live_g))
    so2_g_rate = float(np.mean(_concat_metric(
        split_a_metrics["abelian_so2"]["f13"], split_a_metrics["abelian_so2"]["f19"], "g_exact"
    )))
    gate2 = dict(
        passed=bool(g2_all_sig and live_g_rate >= 0.70 and so2_g_rate <= 0.15),
        live_arith_acc=float(np.mean(live_arith)),
        live_g_exact_rate=live_g_rate,
        abelian_so2_g_exact_rate=so2_g_rate,
        tests=g2_tests,
    )

    # ── GATE 3: Living CLR dynamic lie-pruning vs memoryless continuous-time M-estimator flows ──
    live_comm = _concat_metric(split_a_metrics["live"]["f13"], split_a_metrics["live"]["f19"], "comm_err")
    live_auc = _concat_metric(split_a_metrics["live"]["f13"], split_a_metrics["live"]["f19"], "auc_W")
    live_wrat = _concat_metric(split_a_metrics["live"]["f13"], split_a_metrics["live"]["f19"], "lie_weight_ratio")
    live_hal = _concat_metric(split_a_metrics["live"]["f13"], split_a_metrics["live"]["f19"], "held_align")

    hf_arith = _concat_metric(split_a_metrics["huber_flow"]["f13"], split_a_metrics["huber_flow"]["f19"], "arith_acc")
    hf_comm = _concat_metric(split_a_metrics["huber_flow"]["f13"], split_a_metrics["huber_flow"]["f19"], "comm_err")
    hf_auc = _concat_metric(split_a_metrics["huber_flow"]["f13"], split_a_metrics["huber_flow"]["f19"], "auc_W")
    hf_wrat = _concat_metric(split_a_metrics["huber_flow"]["f13"], split_a_metrics["huber_flow"]["f19"], "lie_weight_ratio")
    hf_hal = _concat_metric(split_a_metrics["huber_flow"]["f13"], split_a_metrics["huber_flow"]["f19"], "held_align")
    tf_arith = _concat_metric(split_a_metrics["tukey_flow"]["f13"], split_a_metrics["tukey_flow"]["f19"], "arith_acc")

    g3_primary = dict(
        arith_acc_vs_tukey_flow=paired_test(live_arith - tf_arith, tag_seed=301, strata=strata_a, n_boot=n_boot),
        comm_err_advantage_vs_huber_flow=paired_test(hf_comm - live_comm, tag_seed=302, strata=strata_a, n_boot=n_boot),
        lie_weight_suppression_vs_huber_flow=paired_test(hf_wrat - live_wrat, tag_seed=304, strata=strata_a, n_boot=n_boot),
    )
    holm_adjust(g3_primary)
    g3_secondary = dict(
        arith_acc_vs_huber_flow=paired_test(live_arith - hf_arith, tag_seed=305, strata=strata_a, n_boot=n_boot),
        held_align_vs_huber_flow=paired_test(live_hal - hf_hal, tag_seed=306, strata=strata_a, n_boot=n_boot),
        auc_W_vs_huber_flow=paired_test(live_auc - hf_auc, tag_seed=303, strata=strata_a, n_boot=n_boot),
    )
    gate3 = dict(
        passed=bool(all(t["mean_diff"] > 0.0 and t["p_holm"] < 0.01 for t in g3_primary.values())),
        primary_tests=g3_primary,
        secondary_diagnostics=g3_secondary,
    )

    # ── GATE 4: Matched pre-intervention causal readout of learned CLR bond memory & 4/r death-line ──
    fork_arith = _concat_metric(split_a_metrics["live_fork"]["f13"], split_a_metrics["live_fork"]["f19"], "arith_acc")
    pres_arith = _concat_metric(split_a_metrics["preserved_k_held"]["f13"], split_a_metrics["preserved_k_held"]["f19"], "arith_acc")
    scr_arith = _concat_metric(split_a_metrics["scrambled_k_held"]["f13"], split_a_metrics["scrambled_k_held"]["f19"], "arith_acc")
    pres_comm = _concat_metric(split_a_metrics["preserved_k_held"]["f13"], split_a_metrics["preserved_k_held"]["f19"], "comm_err")
    scr_comm = _concat_metric(split_a_metrics["scrambled_k_held"]["f13"], split_a_metrics["scrambled_k_held"]["f19"], "comm_err")

    g4_tests = dict(
        preserved_vs_scrambled_arith_acc=paired_test(pres_arith - scr_arith, tag_seed=401, strata=strata_a, n_boot=n_boot),
        preserved_vs_scrambled_comm_err=paired_test(scr_comm - pres_comm, tag_seed=402, strata=strata_a, n_boot=n_boot),
        live_fork_vs_scrambled_arith_acc=paired_test(fork_arith - scr_arith, tag_seed=403, strata=strata_a, n_boot=n_boot),
    )
    holm_adjust(g4_tests)
    mean_auc_K = float(np.mean(live_auc))
    mean_wrat = float(np.mean(live_wrat))
    gate4 = dict(
        passed=bool(
            all(t["mean_diff"] > 0.0 and t["p_holm"] < 0.01 for t in g4_tests.values())
            and mean_auc_K >= 0.85
            and mean_wrat <= 0.30
        ),
        live_mean_auc_K=mean_auc_K,
        live_mean_lie_weight_ratio=mean_wrat,
        tests=g4_tests,
    )

    # ── GATE 5: Prime vs Composite Dimensionality Spectroscopy & Emergent CRT (Split B) ──
    z15 = split_b_metrics["z15"]
    f17 = split_b_metrics["f17"]
    g5_tests = dict(
        so3_z15_vs_f17_obs_align=unpaired_test(z15[3]["obs_align"], f17[3]["obs_align"], tag_seed=501, n_boot=n_boot),
        so3_z15_crt_mod3_positive=paired_test(z15[3]["crt_mod3"], tag_seed=502, n_boot=n_boot),
        so6_z15_vs_f17_arith_acc=unpaired_test(z15[6]["arith_acc"], f17[6]["arith_acc"], tag_seed=503, n_boot=n_boot),
        so6_z15_vs_f17_obs_align=unpaired_test(z15[6]["obs_align"], f17[6]["obs_align"], tag_seed=504, n_boot=n_boot),
        so6_z15_vs_f17_comm_err=unpaired_test(f17[6]["comm_err"], z15[6]["comm_err"], tag_seed=505, n_boot=n_boot),
        so6_z15_crt_mod3_positive=paired_test(z15[6]["crt_mod3"], tag_seed=506, n_boot=n_boot),
        so6_z15_crt_mod5_positive=paired_test(z15[6]["crt_mod5"], tag_seed=507, n_boot=n_boot),
        f17_so9_vs_so6_arith_acc=paired_test(f17[9]["arith_acc"] - f17[6]["arith_acc"], tag_seed=508, n_boot=n_boot),
        f17_so9_vs_so6_obs_align=paired_test(f17[9]["obs_align"] - f17[6]["obs_align"], tag_seed=509, n_boot=n_boot),
        f17_so9_vs_so6_comm_err=paired_test(f17[6]["comm_err"] - f17[9]["comm_err"], tag_seed=510, n_boot=n_boot),
    )
    holm_adjust(g5_tests)
    z15_so6_arith = float(np.mean(z15[6]["arith_acc"]))
    f17_so6_arith = float(np.mean(f17[6]["arith_acc"]))
    f17_so9_arith = float(np.mean(f17[9]["arith_acc"]))
    gate5 = dict(
        passed=bool(
            all(t["mean_diff"] > 0.0 and t["p_holm"] < 0.01 for t in g5_tests.values())
            and z15_so6_arith >= 0.80
            and f17_so9_arith >= 0.90
        ),
        z15_so6_arith_acc=z15_so6_arith,
        f17_so6_arith_acc=f17_so6_arith,
        f17_so9_arith_acc=f17_so9_arith,
        tests=g5_tests,
    )

    # ── GATE 6: Emergent Multi-Prime Ordering 2 < 3 < 5 & Determinant Lifting (Split C) ──
    c_gs = split_c_answers["gs"]  # (W_c, 3) random permutation of [2, 3, 5]
    W_c = c_gs.shape[0]
    so6_even_acc = np.empty(W_c, dtype=np.float64)
    so6_odd_acc = np.empty(W_c, dtype=np.float64)
    for w in range(W_c):
        per_op = split_c_metrics[6]["held_mul_per_op"][w]
        is_two = (c_gs[w] == 2)
        so6_even_acc[w] = float(np.mean(per_op[is_two]))
        so6_odd_acc[w] = float(np.mean(per_op[~is_two]))

    g6_tests = dict(
        so6_det_obstruction_even_vs_odd=paired_bounded_mean_evalue(
            so6_even_acc - so6_odd_acc, tag_seed=601, lam=0.95, n_boot=n_boot
        ),
        so7_vs_so6_arith_acc=paired_bounded_mean_evalue(
            split_c_metrics[7]["arith_acc"] - split_c_metrics[6]["arith_acc"], tag_seed=602, lam=0.95, n_boot=n_boot
        ),
        so7_vs_so6_held_mul=paired_bounded_mean_evalue(
            split_c_metrics[7]["held_mul"] - split_c_metrics[6]["held_mul"], tag_seed=603, lam=0.95, n_boot=n_boot
        ),
        so7_vs_so6_comm_err=paired_test(
            split_c_metrics[6]["comm_err"] - split_c_metrics[7]["comm_err"], tag_seed=604, n_boot=n_boot
        ),
        so7_vs_so2_arith_acc=paired_bounded_mean_evalue(
            split_c_metrics[7]["arith_acc"] - split_c_metrics[2]["arith_acc"], tag_seed=605, lam=0.95, n_boot=n_boot
        ),
        so7_vs_so2_exact_prime_order=paired_binary_mcnemar(
            split_c_metrics[7]["g_exact"], split_c_metrics[2]["g_exact"]
        ),
    )
    holm_adjust(g6_tests)
    so7_prime_rate = float(np.mean(split_c_metrics[7]["g_exact"]))
    gate6 = dict(
        passed=bool(
            all(t["mean_diff"] > 0.0 and t["p_holm"] < 0.01 for t in g6_tests.values())
            and so7_prime_rate >= 0.85
        ),
        so6_even_mul2_acc=float(np.mean(so6_even_acc)),
        so6_odd_mul35_acc=float(np.mean(so6_odd_acc)),
        so7_exact_prime_order_rate=so7_prime_rate,
        tests=g6_tests,
    )

    gates = dict(gate1=gate1, gate2=gate2, gate3=gate3, gate4=gate4, gate5=gate5, gate6=gate6)
    n_passed = sum(1 for g in gates.values() if g["passed"])
    all_passed = (n_passed == len(gates))

    # Compact per-arm summary tables
    split_a_table = {
        arm: _summarize_arm_split_a(
            split_a_metrics[arm]["f13"],
            split_a_metrics[arm]["f19"],
            is_discrete=(arm == "transition_table"),
        )
        for arm in split_a_metrics
    }
    split_b_table = {}
    for ring in ("z15", "f17"):
        split_b_table[ring] = {}
        for D, m in split_b_metrics[ring].items():
            entry = {
                k: float(np.mean(m[k]))
                for k in ("held_add", "held_mul", "zshot", "arith_acc", "obs_align", "held_align", "comm_err", "g_exact", "pr")
            }
            if ring == "z15":
                entry["crt_mod3"] = float(np.mean(m["crt_mod3"]))
                entry["crt_mod5"] = float(np.mean(m["crt_mod5"]))
            split_b_table[ring][f"SO({D})"] = entry

    split_c_table = {}
    for D, m in split_c_metrics.items():
        split_c_table[f"SO({D})"] = {
            k: float(np.mean(m[k]))
            for k in ("held_add", "held_mul", "zshot", "arith_acc", "obs_align", "held_align", "comm_err", "g_exact", "pr")
        }

    return dict(
        verdict="PASS" if all_passed else "FAIL",
        gates_passed=int(n_passed),
        gates_total=int(len(gates)),
        all_gates_passed=bool(all_passed),
        gates=gates,
        split_a_arms=split_a_table,
        split_b_spectroscopy=split_b_table,
        split_c_prime_ordering=split_c_table,
    )
