"""Independent metric recomputation, statistical inference, and 6-gate evaluator for R-X10."""
import math

import numpy as np
from scipy.stats import binomtest, wilcoxon

from .world import require

SHADOW_COS_THRESHOLD = 0.90
SHADOW_OBS_ALIGN_THRESHOLD = 0.98


def auroc(scores, labels):
    """Exact rank-based AUROC (with 0.5 tie credit)."""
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
    same, diff = [], []
    for i in range(N):
        for j in range(i + 1, N):
            if (int(inv[i]) - int(inv[j])) % mod_k == 0:
                same.append(float(G[i, j]))
            else:
                diff.append(float(G[i, j]))
    require(len(same) > 0 and len(diff) > 0, f"Invalid CRT contrast mod {mod_k} for N={N}")
    return float(np.mean(same) - np.mean(diff))


def _max_offdiag_cos(Q):
    G = Q @ Q.T
    np.fill_diagonal(G, -2.0)
    return float(np.max(G))


def _zshot_overlap_frac(obs_edges, is_true, z_op1_after_op0, z_op0_after_op1, n_ops=2):
    """Exact fraction of zshot queries (op1(op0(x)) and op0(op1(x))) where both true steps were observed."""
    W = obs_edges.shape[0]
    both_obs = 0
    total = 0
    for w in range(W):
        true_maps = []
        for op in range(n_ops):
            m = {}
            for k in range(obs_edges.shape[2]):
                if int(is_true[w, op, k]) == 1:
                    m[int(obs_edges[w, op, k, 0])] = int(obs_edges[w, op, k, 1])
            true_maps.append(m)
        m0, m1 = true_maps[0], true_maps[1]
        for u, v in z_op1_after_op0[w]:
            total += 1
            u_i = int(u)
            if u_i in m0 and m0[u_i] in m1 and m1[m0[u_i]] == int(v):
                both_obs += 1
        for u, v in z_op0_after_op1[w]:
            total += 1
            u_i = int(u)
            if u_i in m1 and m1[u_i] in m0 and m0[m1[u_i]] == int(v):
                both_obs += 1
    return float(both_obs / max(total, 1)), int(both_obs), int(total)


def score_ring_transition_table(res, public_obs, answers):
    """Score classical empirical frequency-table baseline on modular arithmetic rings."""
    P = res["P"]
    N = int(public_obs["N"])
    W = P.shape[0]
    he = answers["held_edges"]
    zmr = answers["zshot_mr"]
    zrm = answers["zshot_rm"]
    gs = answers["gs"]

    held_add = np.empty(W, dtype=np.float64)
    held_mul = np.empty(W, dtype=np.float64)
    zshot = np.empty(W, dtype=np.float64)
    g_exact = np.empty(W, dtype=np.float64)
    for w in range(W):
        P0, P1 = P[w, 0], P[w, 1]
        held_add[w] = float(np.mean(np.argmax(P0[he[w, 0, :, 0]], axis=1) == he[w, 0, :, 1]))
        held_mul[w] = float(np.mean(np.argmax(P1[he[w, 1, :, 0]], axis=1) == he[w, 1, :, 1]))
        Pmr = P0 @ P1
        Prm = P1 @ P0
        z1 = float(np.mean(np.argmax(Pmr[zmr[w, :, 0]], axis=1) == zmr[w, :, 1]))
        z2 = float(np.mean(np.argmax(Prm[zrm[w, :, 0]], axis=1) == zrm[w, :, 1]))
        zshot[w] = 0.5 * (z1 + z2)
        errs = []
        P0_k = np.eye(N, dtype=np.float64)
        for _ in range(1, N):
            P0_k = P0_k @ P0
            errs.append(float(np.linalg.norm(Pmr - P1 @ P0_k, "fro")))
        g_exact[w] = float((1 + int(np.argmin(errs))) == int(gs[w]))
    return dict(
        held_add=held_add, held_mul=held_mul, zshot=zshot,
        arith_acc=(held_add + held_mul + zshot) / 3.0, g_exact=g_exact,
    )


def score_group_transition_table(res, public_obs, answers):
    """Score classical empirical frequency-table baseline on non-arithmetic 3D symmetry groups."""
    P = res["P"]
    W = P.shape[0]
    he = answers["held_edges"]
    z12 = answers["zshot_12"]
    z21 = answers["zshot_21"]

    held_op0 = np.empty(W, dtype=np.float64)
    held_op1 = np.empty(W, dtype=np.float64)
    zshot = np.empty(W, dtype=np.float64)
    for w in range(W):
        P0, P1 = P[w, 0], P[w, 1]
        held_op0[w] = float(np.mean(np.argmax(P0[he[w, 0, :, 0]], axis=1) == he[w, 0, :, 1]))
        held_op1[w] = float(np.mean(np.argmax(P1[he[w, 1, :, 0]], axis=1) == he[w, 1, :, 1]))
        # zshot_12 is op0(op1(x)) -> row-stochastic P1 @ P0
        z1 = float(np.mean(np.argmax((P1 @ P0)[z12[w, :, 0]], axis=1) == z12[w, :, 1]))
        z2 = float(np.mean(np.argmax((P0 @ P1)[z21[w, :, 0]], axis=1) == z21[w, :, 1]))
        zshot[w] = 0.5 * (z1 + z2)
    return dict(
        held_op0=held_op0, held_op1=held_op1, zshot=zshot,
        group_acc=(held_op0 + held_op1 + zshot) / 3.0,
    )


def score_ring_batch(res, public_obs, answers, compute_crt_mods=(), obs_edges_override=None, betrayed_mask=None):
    """Score any continuous (Q, R, W) arm on modular arithmetic worlds."""
    Q_all = res["Q"]
    R_all = res["R"]
    W_all = res["W"]
    N = int(public_obs["N"])
    obs_edges = public_obs["obs_edges"] if obs_edges_override is None else obs_edges_override
    he = answers["held_edges"]
    is_true = answers["is_true"]
    zmr = answers["zshot_mr"]
    zrm = answers["zshot_rm"]
    gs = answers["gs"]
    perms = answers["perms"]

    W = Q_all.shape[0]
    require(np.isfinite(Q_all).all() and np.isfinite(R_all).all() and np.isfinite(W_all).all(),
            "Nonfinite continuous arrays in ring scoring")

    held_add = np.empty(W, dtype=np.float64)
    held_mul = np.empty(W, dtype=np.float64)
    zshot = np.empty(W, dtype=np.float64)
    obs_align = np.empty(W, dtype=np.float64)
    true_obs_align = np.empty(W, dtype=np.float64)
    held_align = np.empty(W, dtype=np.float64)
    comm_err = np.empty(W, dtype=np.float64)
    g_exact = np.empty(W, dtype=np.float64)
    pr = np.empty(W, dtype=np.float64)
    max_offdiag_cos = np.empty(W, dtype=np.float64)
    is_shadow = np.empty(W, dtype=np.float64)
    is_shadow_all_obs = np.empty(W, dtype=np.float64)

    has_lies = bool(np.any(is_true == 0))
    auc_W = np.empty(W, dtype=np.float64) if has_lies else None
    lie_weight_ratio = np.empty(W, dtype=np.float64) if has_lies else None
    has_betrayed = betrayed_mask is not None
    betrayed_weight_ratio = np.empty(W, dtype=np.float64) if has_betrayed else None
    auc_betrayed = np.empty(W, dtype=np.float64) if has_betrayed else None
    crt = {int(m): np.empty(W, dtype=np.float64) for m in compute_crt_mods}

    for w in range(W):
        q = Q_all[w]
        Rp, Rm = R_all[w, 0], R_all[w, 1]
        held_add[w] = float(np.mean(np.argmax((q[he[w, 0, :, 0]] @ Rp.T) @ q.T, axis=1) == he[w, 0, :, 1]))
        held_mul[w] = float(np.mean(np.argmax((q[he[w, 1, :, 0]] @ Rm.T) @ q.T, axis=1) == he[w, 1, :, 1]))
        z1 = float(np.mean(np.argmax((q[zmr[w, :, 0]] @ (Rm @ Rp).T) @ q.T, axis=1) == zmr[w, :, 1]))
        z2 = float(np.mean(np.argmax((q[zrm[w, :, 0]] @ (Rp @ Rm).T) @ q.T, axis=1) == zrm[w, :, 1]))
        zshot[w] = 0.5 * (z1 + z2)

        Rp_pows = [np.eye(Rp.shape[0], dtype=np.float64)]
        for _ in range(1, N):
            Rp_pows.append(Rp_pows[-1] @ Rp)
        tgt = Rm @ Rp @ Rm.T
        errs = [float(np.linalg.norm(tgt - Rp_pows[k], "fro")) for k in range(1, N)]
        true_g = int(gs[w])
        g_exact[w] = float((1 + int(np.argmin(errs))) == true_g)
        comm_err[w] = float(np.linalg.norm(tgt - Rp_pows[true_g], "fro"))

        obs_cs, true_obs_cs, held_cs = [], [], []
        for op, Rop in enumerate((Rp, Rm)):
            eo = obs_edges[w, op]
            eh = he[w, op]
            c_obs = np.sum(q[eo[:, 1]] * (q[eo[:, 0]] @ Rop.T), axis=1)
            obs_cs.append(c_obs)
            t_mask = (~betrayed_mask[w, op]) if has_betrayed else (is_true[w, op] == 1)
            true_obs_cs.append(c_obs[t_mask])
            held_cs.append(np.sum(q[eh[:, 1]] * (q[eh[:, 0]] @ Rop.T), axis=1))
        obs_align[w] = float(np.mean(np.concatenate(obs_cs)))
        true_obs_align[w] = float(np.mean(np.concatenate(true_obs_cs)))
        held_align[w] = float(np.mean(np.concatenate(held_cs)))

        G = q @ q.T
        pr[w] = float((np.trace(G) ** 2) / max(float(np.sum(G * G)), 1e-15))
        max_offdiag_cos[w] = _max_offdiag_cos(q)
        is_shadow[w] = float((max_offdiag_cos[w] > SHADOW_COS_THRESHOLD) and (true_obs_align[w] > SHADOW_OBS_ALIGN_THRESHOLD))
        is_shadow_all_obs[w] = float((max_offdiag_cos[w] > SHADOW_COS_THRESHOLD) and (obs_align[w] > SHADOW_OBS_ALIGN_THRESHOLD))

        if has_lies:
            y = is_true[w].reshape(-1)
            wt = W_all[w].reshape(-1)
            auc_W[w] = auroc(wt, y)
            lie_weight_ratio[w] = float(np.mean(wt[y == 0])) / max(float(np.mean(wt[y == 1])), 1e-12)
        if has_betrayed:
            bm = betrayed_mask[w].reshape(-1)
            wt = W_all[w].reshape(-1)
            auc_betrayed[w] = auroc(wt, (~bm).astype(np.int64))
            betrayed_weight_ratio[w] = float(np.mean(wt[bm])) / max(float(np.mean(wt[~bm])), 1e-12)
        for mk in compute_crt_mods:
            crt[int(mk)][w] = crt_residue_contrast(q, perms[w], int(mk))

    out = dict(
        held_add=held_add, held_mul=held_mul, zshot=zshot,
        arith_acc=(held_add + held_mul + zshot) / 3.0,
        obs_align=obs_align, true_obs_align=true_obs_align, held_align=held_align, comm_err=comm_err,
        g_exact=g_exact, pr=pr, max_offdiag_cos=max_offdiag_cos,
        is_shadow=is_shadow, is_shadow_all_obs=is_shadow_all_obs,
    )
    if has_lies:
        out["auc_W"] = auc_W
        out["lie_weight_ratio"] = lie_weight_ratio
    if has_betrayed:
        out["auc_betrayed"] = auc_betrayed
        out["betrayed_weight_ratio"] = betrayed_weight_ratio
    for mk, vals in crt.items():
        out[f"crt_mod{mk}"] = vals
    return out


def score_group_batch(res, public_obs, answers):
    """Score any continuous (Q, R, W) arm on non-arithmetic 3D symmetry worlds (A_4, S_4)."""
    Q_all = res["Q"]
    R_all = res["R"]
    W_all = res["W"]
    obs_edges = public_obs["obs_edges"]
    he = answers["held_edges"]
    is_true = answers["is_true"]
    z12 = answers["zshot_12"]
    z21 = answers["zshot_21"]
    p1, p2, p12 = [int(x) for x in answers["rel_orders"]]

    W = Q_all.shape[0]
    require(np.isfinite(Q_all).all() and np.isfinite(R_all).all() and np.isfinite(W_all).all(),
            "Nonfinite continuous arrays in group scoring")

    held_op0 = np.empty(W, dtype=np.float64)
    held_op1 = np.empty(W, dtype=np.float64)
    zshot = np.empty(W, dtype=np.float64)
    obs_align = np.empty(W, dtype=np.float64)
    true_obs_align = np.empty(W, dtype=np.float64)
    held_align = np.empty(W, dtype=np.float64)
    rel_err = np.empty(W, dtype=np.float64)
    nonabelian_comm = np.empty(W, dtype=np.float64)
    pr = np.empty(W, dtype=np.float64)
    max_offdiag_cos = np.empty(W, dtype=np.float64)
    is_shadow = np.empty(W, dtype=np.float64)
    is_shadow_all_obs = np.empty(W, dtype=np.float64)

    has_lies = bool(np.any(is_true == 0))
    auc_W = np.empty(W, dtype=np.float64) if has_lies else None
    lie_weight_ratio = np.empty(W, dtype=np.float64) if has_lies else None

    for w in range(W):
        q = Q_all[w]
        R0, R1 = R_all[w, 0], R_all[w, 1]
        D = R0.shape[0]
        I = np.eye(D, dtype=np.float64)

        held_op0[w] = float(np.mean(np.argmax((q[he[w, 0, :, 0]] @ R0.T) @ q.T, axis=1) == he[w, 0, :, 1]))
        held_op1[w] = float(np.mean(np.argmax((q[he[w, 1, :, 0]] @ R1.T) @ q.T, axis=1) == he[w, 1, :, 1]))
        # zshot_12 is op0(op1(x)) -> R0 @ R1 acting on q_u
        z1 = float(np.mean(np.argmax((q[z12[w, :, 0]] @ (R0 @ R1).T) @ q.T, axis=1) == z12[w, :, 1]))
        z2 = float(np.mean(np.argmax((q[z21[w, :, 0]] @ (R1 @ R0).T) @ q.T, axis=1) == z21[w, :, 1]))
        zshot[w] = 0.5 * (z1 + z2)

        # Partial group-relation fidelity (three necessary defining power relations; not a full S_4 presentation)
        rel_err[w] = (
            float(np.linalg.norm(np.linalg.matrix_power(R0, p1) - I, "fro"))
            + float(np.linalg.norm(np.linalg.matrix_power(R1, p2) - I, "fro"))
            + float(np.linalg.norm(np.linalg.matrix_power(R0 @ R1, p12) - I, "fro"))
        ) / 3.0
        nonabelian_comm[w] = float(np.linalg.norm(R0 @ R1 - R1 @ R0, "fro"))

        obs_cs, true_obs_cs, held_cs = [], [], []
        for op, Rop in enumerate((R0, R1)):
            eo = obs_edges[w, op]
            eh = he[w, op]
            c_obs = np.sum(q[eo[:, 1]] * (q[eo[:, 0]] @ Rop.T), axis=1)
            obs_cs.append(c_obs)
            true_obs_cs.append(c_obs[is_true[w, op] == 1])
            held_cs.append(np.sum(q[eh[:, 1]] * (q[eh[:, 0]] @ Rop.T), axis=1))
        obs_align[w] = float(np.mean(np.concatenate(obs_cs)))
        true_obs_align[w] = float(np.mean(np.concatenate(true_obs_cs)))
        held_align[w] = float(np.mean(np.concatenate(held_cs)))

        G = q @ q.T
        pr[w] = float((np.trace(G) ** 2) / max(float(np.sum(G * G)), 1e-15))
        max_offdiag_cos[w] = _max_offdiag_cos(q)
        is_shadow[w] = float((max_offdiag_cos[w] > SHADOW_COS_THRESHOLD) and (true_obs_align[w] > SHADOW_OBS_ALIGN_THRESHOLD))
        is_shadow_all_obs[w] = float((max_offdiag_cos[w] > SHADOW_COS_THRESHOLD) and (obs_align[w] > SHADOW_OBS_ALIGN_THRESHOLD))

        if has_lies:
            y = is_true[w].reshape(-1)
            wt = W_all[w].reshape(-1)
            auc_W[w] = auroc(wt, y)
            lie_weight_ratio[w] = float(np.mean(wt[y == 0])) / max(float(np.mean(wt[y == 1])), 1e-12)

    out = dict(
        held_op0=held_op0, held_op1=held_op1, zshot=zshot,
        group_acc=(held_op0 + held_op1 + zshot) / 3.0,
        obs_align=obs_align, true_obs_align=true_obs_align, held_align=held_align,
        rel_err=rel_err, nonabelian_comm=nonabelian_comm,
        pr=pr, max_offdiag_cos=max_offdiag_cos,
        is_shadow=is_shadow, is_shadow_all_obs=is_shadow_all_obs,
    )
    if has_lies:
        out["auc_W"] = auc_W
        out["lie_weight_ratio"] = lie_weight_ratio
    return out


# ── Statistical Inference ─────────────────────────────────────────────────────

def paired_bounded_mean_evalue(d, bound=1.0, lam=0.95):
    """Exact two-sided finite-sample bounded-mean e-value for independent differences d_i in [-bound, bound].

    Uses the symmetric mixture E_2s = 0.5 * (E_+ + E_-) where E_+/- = prod_i (1 +/- lam * (d_i / bound)).
    By independence and AM-GM, E[E_2s] <= 1 exactly in finite samples under the pooled mean null
    H_0: (1/n) sum_i E[d_i] = 0, yielding exact p = min(1, 1 / E_2s).
    """
    d = np.asarray(d, dtype=np.float64)
    B = float(bound)
    require(B > 0.0 and np.all(np.abs(d) <= B + 1e-12), f"Bounded-mean e-value requires |d_i| <= {B}")
    z = np.clip(d / B, -1.0, 1.0)
    log_e_pos = float(np.sum(np.log1p(lam * z)))
    log_e_neg = float(np.sum(np.log1p(-lam * z)))
    m_log = max(log_e_pos, log_e_neg)
    log_e_mix = m_log + math.log(0.5 * (math.exp(log_e_pos - m_log) + math.exp(log_e_neg - m_log)))
    e_val = float(math.exp(min(log_e_mix, 700.0)))
    p_raw = float(min(1.0, 1.0 / max(e_val, 1e-300)))
    return dict(
        method="exact_two_sided_bounded_mean_evalue",
        n=int(len(d)),
        bound=B,
        mean_diff=float(np.mean(d)),
        se_stratified=float(np.std(d, ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0,
        n_pos=int(np.sum(d > 1e-12)),
        n_neg=int(np.sum(d < -1e-12)),
        lam=float(lam),
        e_value=e_val,
        p_raw=p_raw,
        t_stat=None,
        studentized_available=False,
    )


def exact_bounded_mean_mixture_evalue(d, bound):
    """Exact two-sided finite-sample mixture betting e-value over a fixed symmetric lambda grid on [-bound, bound]."""
    d = np.asarray(d, dtype=np.float64)
    B = float(bound)
    require(B > 0.0 and np.all(np.abs(d) <= B + 1e-12), f"Mixture e-value requires |d_i| <= {B}")
    z = np.clip(d / B, -1.0, 1.0)
    lams = (0.10, 0.25, 0.50, 0.75, 0.90, -0.10, -0.25, -0.50, -0.75, -0.90)
    logs = [float(np.sum(np.log1p(l * z))) for l in lams]
    m_log = max(logs)
    log_e = m_log + math.log(sum(math.exp(v - m_log) for v in logs) / len(lams))
    e_val = float(math.exp(min(log_e, 700.0)))
    return dict(e_value=e_val, p_raw=float(min(1.0, 1.0 / max(e_val, 1e-300))))


def exact_two_sided_mcnemar(x_bin, y_bin):
    """Exact two-sided McNemar test on paired binary outcomes (positive mean_diff favors x > y)."""
    x = np.asarray(x_bin, dtype=np.float64)
    y = np.asarray(y_bin, dtype=np.float64)
    require(len(x) == len(y) and len(x) > 0, "Invalid binary pair lengths")
    n_pos = int(np.sum((x > 0.5) & (y <= 0.5)))
    n_neg = int(np.sum((x <= 0.5) & (y > 0.5)))
    n_disc = n_pos + n_neg
    p_raw = 1.0 if n_disc == 0 else float(binomtest(n_pos, n_disc, 0.5, alternative="two-sided").pvalue)
    return dict(
        method="exact_two_sided_mcnemar",
        n=int(len(x)),
        mean_x=float(np.mean(x)),
        mean_y=float(np.mean(y)),
        mean_diff=float(np.mean(x - y)),
        n_pos=n_pos,
        n_neg=n_neg,
        n_discordant=n_disc,
        p_raw=p_raw,
    )


def paired_studentized_bootstrap(x, y=None, strata=None, n_boot=100_000, seed=0, bound=None):
    """Deterministic 100,000-draw approximate asymptotic stratified studentized null-centered paired bootstrap.

    Positive `mean_diff` favors x > y (or x > 0 if y is None).
    Maintains a single pooled-mean null estimand H_0: (1/n) sum_i E[d_i] = 0 across all branches:
      - Normal branch (obs_se > 1e-15): approximate asymptotic stratified studentized bootstrap,
        paired with a companion exact finite-sample bounded-mean diagnostic when `bound` is supplied.
      - Zero-variance branch (obs_se <= 1e-15, |obs_mean| > 1e-15): exact two-sided bounded-mean
        e-value when `bound` is supplied, or conservative `p_raw = 1.0` when unbounded (never switches
        to a median/sign estimand or fabricates a t-statistic).
    """
    x = np.asarray(x, dtype=np.float64)
    d = x.copy() if y is None else (x - np.asarray(y, dtype=np.float64))
    n = len(d)
    require(n >= 4, f"Need n >= 4 for bootstrap, got {n}")
    obs_mean = float(np.mean(d))
    n_pos = int(np.sum(d > 1e-12))
    n_neg = int(np.sum(d < -1e-12))

    if strata is None:
        groups = [np.arange(n, dtype=np.int64)]
        stratified = False
    else:
        strata = np.asarray(strata)
        uniq = sorted(set(strata.tolist()))
        groups = [np.where(strata == g)[0] for g in uniq]
        stratified = len(groups) > 1

    # Stratified variance estimate of the pooled mean
    var_sum = 0.0
    for idx in groups:
        m = len(idx)
        require(m >= 2, "Each stratum needs >= 2 worlds")
        w_g = m / float(n)
        var_sum += (w_g * w_g) * float(np.var(d[idx], ddof=1)) / float(m)
    obs_se = math.sqrt(max(var_sum, 0.0))

    # Companion diagnostics
    nz = d[np.abs(d) > 1e-12]
    p_wilcoxon = 1.0 if len(nz) == 0 else float(wilcoxon(nz, alternative="two-sided").pvalue)
    p_exact_mean_diag = (
        exact_bounded_mean_mixture_evalue(d, bound)["p_raw"]
        if (bound is not None and np.all(np.abs(d) <= float(bound) + 1e-12))
        else None
    )

    if obs_se <= 1e-15:
        if abs(obs_mean) <= 1e-15:
            return dict(
                method="approx_stratified_studentized_bootstrap",
                n=n, stratified=stratified, mean_diff=0.0, se_stratified=0.0,
                n_pos=n_pos, n_neg=n_neg, p_raw=1.0, p_wilcoxon=p_wilcoxon,
                p_exact_mean_diag=p_exact_mean_diag,
                t_stat=None, studentized_available=False, ci95=[0.0, 0.0], ci95_percentile=[0.0, 0.0],
            )
        if bound is not None and np.all(np.abs(d) <= float(bound) + 1e-12):
            ev = paired_bounded_mean_evalue(d, bound=bound, lam=0.95)
            ev["method"] = "exact_two_sided_bounded_mean_evalue_zero_var"
            ev["stratified"] = stratified
            ev["se_stratified"] = float(obs_se)
            ev["p_wilcoxon"] = p_wilcoxon
            ev["p_exact_mean_diag"] = p_exact_mean_diag
            ev["ci95"] = [obs_mean, obs_mean]
            ev["ci95_percentile"] = [obs_mean, obs_mean]
            return ev
        return dict(
            method="zero_var_unbounded_inconclusive",
            n=n, stratified=stratified, mean_diff=obs_mean, se_stratified=0.0,
            n_pos=n_pos, n_neg=n_neg, p_raw=1.0, p_wilcoxon=p_wilcoxon,
            p_exact_mean_diag=None,
            t_stat=None, studentized_available=False, ci95=[obs_mean, obs_mean], ci95_percentile=[obs_mean, obs_mean],
        )

    obs_t = obs_mean / obs_se
    rng = np.random.default_rng(int(seed))
    boot_means = np.zeros(n_boot, dtype=np.float64)
    boot_vars = np.zeros(n_boot, dtype=np.float64)
    chunk = 10_000
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        B = end - start
        m_acc = np.zeros(B, dtype=np.float64)
        v_acc = np.zeros(B, dtype=np.float64)
        for idx in groups:
            m = len(idx)
            w_g = m / float(n)
            draw = d[idx][rng.integers(0, m, size=(B, m))]
            gm = np.mean(draw, axis=1)
            gv = np.var(draw, axis=1, ddof=1)
            m_acc += w_g * gm
            v_acc += (w_g * w_g) * gv / float(m)
        boot_means[start:end] = m_acc
        boot_vars[start:end] = v_acc

    boot_se = np.sqrt(np.maximum(boot_vars, 0.0))
    centered = boot_means - obs_mean
    # Degenerate zero-SE resamples with nonzero centered diff count as extreme (conservative!)
    valid = boot_se > 1e-15
    deg_t = np.where(centered > 1e-15, np.inf, np.where(centered < -1e-15, -np.inf, 0.0))
    t_star = np.where(valid, centered / np.where(valid, boot_se, 1.0), deg_t)
    exceed = int(np.sum(np.abs(t_star) >= abs(obs_t) - 1e-15))
    p_raw = float((1 + exceed) / (n_boot + 1))

    finite_t = t_star[np.isfinite(t_star)]
    if len(finite_t) >= 100:
        q_hi = float(np.quantile(finite_t, 0.975))
        q_lo = float(np.quantile(finite_t, 0.025))
        ci95 = [float(obs_mean - q_hi * obs_se), float(obs_mean - q_lo * obs_se)]
    else:
        ci95 = [float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))]
    ci_pct = [float(np.quantile(boot_means, 0.025)), float(np.quantile(boot_means, 0.975))]

    return dict(
        method="approx_stratified_studentized_bootstrap",
        n=n, stratified=stratified, mean_diff=obs_mean, se_stratified=obs_se,
        t_stat=float(obs_t), studentized_available=True,
        n_pos=n_pos, n_neg=n_neg, p_raw=p_raw, p_wilcoxon=p_wilcoxon,
        p_exact_mean_diag=p_exact_mean_diag,
        ci95=ci95, ci95_percentile=ci_pct,
    )


def holm_bonferroni(tests):
    """Apply exact step-down Holm-Bonferroni multiplicity correction across a dict of tests."""
    keys = sorted(tests.keys(), key=lambda k: (tests[k]["p_raw"], k))
    m = len(keys)
    running = 0.0
    out = {}
    for rank, k in enumerate(keys):
        adj = min(1.0, (m - rank) * tests[k]["p_raw"])
        running = max(running, adj)
        item = dict(tests[k])
        item["p_holm"] = float(running)
        out[k] = item
    return out


def _summarize_metrics(metrics_dict, keys):
    out = {}
    for k in keys:
        if k in metrics_dict:
            arr = np.asarray(metrics_dict[k], dtype=np.float64)
            out[k] = dict(mean=float(np.mean(arr)), median=float(np.median(arr)))
    return out


def _pool_dicts(d1, d2, key):
    return np.concatenate([d1[key], d2[key]])


def evaluate_all_gates(
    gate1_info,
    split_a_metrics,
    split_b_corrupt_metrics,
    split_b_shock_metrics,
    split_c_metrics,
    zshot_overlaps,
    shock_pre_betrayed_diag=None,
):
    """Evaluate all 6 pre-registered R-X10 gates strictly from recomputed per-world arrays."""
    alpha = 0.01
    SO6_FROB_BOUND = 2.0 * math.sqrt(6.0)

    # ── Gate 1: Physics, conservation, restoration & refinement ───────────────
    g1_checks = dict(
        capital_monotone=bool(gate1_info["live_min_dF_all"] >= -1e-7),
        capital_balance=bool(gate1_info["live_balance_err"] < 1e-10),
        so_orthogonality=bool(gate1_info["max_ortho_err"] < 1e-12),
        so_determinant=bool(gate1_info["max_det_err"] < 1e-12),
        unit_sphere_norms=bool(gate1_info["max_norm_err"] < 1e-12),
        restoration_split_c_exact=bool(gate1_info["restored_c_max_diff"] == 0.0),
        restoration_shock_exact=bool(gate1_info["restored_shock_max_diff"] == 0.0),
        causal_fork_pre_int_exact=bool(gate1_info["causal_fork_pre_int_max_diff"] == 0.0),
        causal_fork_sorted_k_exact=bool(gate1_info["causal_fork_sorted_k_max_diff"] == 0.0),
        shock_fork_pre_state_exact=bool(gate1_info["shock_fork_pre_state_max_diff"] == 0.0),
        refinement_coarse_bit_exact=bool(gate1_info["refinement"]["coarse_vs_eval_max_diff"] == 0.0),
        refinement_converged=bool(
            all(
                fam["abs_mean_acc_diff"] <= 0.02
                and fam["abs_mean_held_align_diff"] <= 0.01
                and fam["abs_mean_err_diff"] <= 0.05
                and fam["fine_min_dF_all"] >= -1e-7
                for fam in gate1_info["refinement"]["per_family"].values()
            )
        ),
    )
    gate1 = dict(passed=all(g1_checks.values()), checks=g1_checks, **gate1_info)

    # ── Gate 2: Composite Arithmetic Shadow-Collapse Immunity ─────────────────
    strata_a = np.array([0] * len(split_a_metrics["live_infonce"]["z15"]["arith_acc"])
                        + [1] * len(split_a_metrics["live_infonce"]["z21"]["arith_acc"]))
    live_a_acc = _pool_dicts(split_a_metrics["live_infonce"]["z15"], split_a_metrics["live_infonce"]["z21"], "arith_acc")
    live_a_sh = _pool_dicts(split_a_metrics["live_infonce"]["z15"], split_a_metrics["live_infonce"]["z21"], "is_shadow")
    live_a_mc = _pool_dicts(split_a_metrics["live_infonce"]["z15"], split_a_metrics["live_infonce"]["z21"], "max_offdiag_cos")
    nem_a_acc = _pool_dicts(split_a_metrics["live_nematic"]["z15"], split_a_metrics["live_nematic"]["z21"], "arith_acc")
    nem_a_sh = _pool_dicts(split_a_metrics["live_nematic"]["z15"], split_a_metrics["live_nematic"]["z21"], "is_shadow")
    nem_a_mc = _pool_dicts(split_a_metrics["live_nematic"]["z15"], split_a_metrics["live_nematic"]["z21"], "max_offdiag_cos")
    frz_a_acc = _pool_dicts(split_a_metrics["frozen_k_infonce"]["z15"], split_a_metrics["frozen_k_infonce"]["z21"], "arith_acc")
    ab_a_acc = _pool_dicts(split_a_metrics["abelian_so2_infonce"]["z15"], split_a_metrics["abelian_so2_infonce"]["z21"], "arith_acc")

    g2_raw = dict(
        acc_vs_frozen_k=paired_studentized_bootstrap(live_a_acc, frz_a_acc, strata=strata_a, seed=4101, bound=1.0),
        acc_vs_abelian_so2=paired_studentized_bootstrap(live_a_acc, ab_a_acc, strata=strata_a, seed=4102, bound=1.0),
        z15_crt_mod3_pos=paired_studentized_bootstrap(split_a_metrics["live_infonce"]["z15"]["crt_mod3"], None, seed=4103, bound=2.0),
        z15_crt_mod5_pos=paired_studentized_bootstrap(split_a_metrics["live_infonce"]["z15"]["crt_mod5"], None, seed=4104, bound=2.0),
        z21_crt_mod3_pos=paired_studentized_bootstrap(split_a_metrics["live_infonce"]["z21"]["crt_mod3"], None, seed=4105, bound=2.0),
        z21_crt_mod7_pos=paired_studentized_bootstrap(split_a_metrics["live_infonce"]["z21"]["crt_mod7"], None, seed=4106, bound=2.0),
        max_cos_sep_vs_nematic=paired_studentized_bootstrap(nem_a_mc, live_a_mc, strata=strata_a, seed=4107, bound=2.0),
        f17_so9_vs_so6_acc=paired_studentized_bootstrap(
            split_a_metrics["f17_so9"]["arith_acc"], split_a_metrics["f17_so6"]["arith_acc"], seed=4108, bound=1.0
        ),
    )
    g2_tests = holm_bonferroni(g2_raw)
    g2_secondary = dict(
        composite_acc_vs_nematic=paired_studentized_bootstrap(live_a_acc, nem_a_acc, strata=strata_a, seed=4191, bound=1.0),
        composite_shadow_mcnemar_vs_nematic=exact_two_sided_mcnemar(nem_a_sh, live_a_sh),
    )
    f17_so9_acc = float(np.mean(split_a_metrics["f17_so9"]["arith_acc"]))
    f17_so6_acc = float(np.mean(split_a_metrics["f17_so6"]["arith_acc"]))
    g2_pass = (
        float(np.mean(live_a_acc)) >= 0.90
        and float(np.mean(live_a_sh)) <= 0.05
        and f17_so9_acc >= 0.95
        and f17_so6_acc < 0.80
        and all(t["mean_diff"] > 0.0 and t["p_holm"] < alpha for t in g2_tests.values())
    )
    gate2 = dict(
        passed=bool(g2_pass),
        composite_live_arith_acc=float(np.mean(live_a_acc)),
        composite_live_shadow_rate=float(np.mean(live_a_sh)),
        composite_nematic_arith_acc=float(np.mean(nem_a_acc)),
        composite_nematic_shadow_rate=float(np.mean(nem_a_sh)),
        f17_so6_arith_acc=f17_so6_acc,
        f17_so9_arith_acc=f17_so9_acc,
        tests=g2_tests,
        secondary_diagnostics=g2_secondary,
    )

    # ── Gate 3: Corrupted Prime Fields ────────────────────────────────────────
    strata_b = np.array([0] * len(split_b_corrupt_metrics["live_infonce"]["f13"]["arith_acc"])
                        + [1] * len(split_b_corrupt_metrics["live_infonce"]["f19"]["arith_acc"]))
    live_b_acc = _pool_dicts(split_b_corrupt_metrics["live_infonce"]["f13"], split_b_corrupt_metrics["live_infonce"]["f19"], "arith_acc")
    live_b_comm = _pool_dicts(split_b_corrupt_metrics["live_infonce"]["f13"], split_b_corrupt_metrics["live_infonce"]["f19"], "comm_err")
    live_b_wrat = _pool_dicts(split_b_corrupt_metrics["live_infonce"]["f13"], split_b_corrupt_metrics["live_infonce"]["f19"], "lie_weight_ratio")
    live_b_gex = _pool_dicts(split_b_corrupt_metrics["live_infonce"]["f13"], split_b_corrupt_metrics["live_infonce"]["f19"], "g_exact")
    ab_b_gex = _pool_dicts(split_b_corrupt_metrics["abelian_so2_infonce"]["f13"], split_b_corrupt_metrics["abelian_so2_infonce"]["f19"], "g_exact")

    g3_raw = {}
    for idx_r, rival in enumerate((
        "transition_table", "huber_irls_procrustes", "tukey_irls_procrustes",
        "frozen_k_infonce", "ungated_clr_infonce", "abelian_so2_infonce",
    )):
        r_acc = _pool_dicts(split_b_corrupt_metrics[rival]["f13"], split_b_corrupt_metrics[rival]["f19"], "arith_acc")
        g3_raw[f"arith_acc_vs_{rival}"] = paired_studentized_bootstrap(
            live_b_acc, r_acc, strata=strata_b, seed=4201 + idx_r, bound=1.0
        )
    hub_b_comm = _pool_dicts(split_b_corrupt_metrics["huber_flow_infonce"]["f13"], split_b_corrupt_metrics["huber_flow_infonce"]["f19"], "comm_err")
    hub_b_wrat = _pool_dicts(split_b_corrupt_metrics["huber_flow_infonce"]["f13"], split_b_corrupt_metrics["huber_flow_infonce"]["f19"], "lie_weight_ratio")
    g3_raw["comm_err_advantage_vs_huber_flow_infonce"] = paired_studentized_bootstrap(hub_b_comm, live_b_comm, strata=strata_b, seed=4211, bound=SO6_FROB_BOUND)
    g3_raw["lie_suppression_vs_huber_flow_infonce"] = paired_studentized_bootstrap(hub_b_wrat, live_b_wrat, strata=strata_b, seed=4212)
    g3_tests = holm_bonferroni(g3_raw)

    hub_b_acc = _pool_dicts(split_b_corrupt_metrics["huber_flow_infonce"]["f13"], split_b_corrupt_metrics["huber_flow_infonce"]["f19"], "arith_acc")
    tuk_b_acc = _pool_dicts(split_b_corrupt_metrics["tukey_flow_infonce"]["f13"], split_b_corrupt_metrics["tukey_flow_infonce"]["f19"], "arith_acc")
    tuk_b_comm = _pool_dicts(split_b_corrupt_metrics["tukey_flow_infonce"]["f13"], split_b_corrupt_metrics["tukey_flow_infonce"]["f19"], "comm_err")
    tuk_b_wrat = _pool_dicts(split_b_corrupt_metrics["tukey_flow_infonce"]["f13"], split_b_corrupt_metrics["tukey_flow_infonce"]["f19"], "lie_weight_ratio")
    nem_b_acc = _pool_dicts(split_b_corrupt_metrics["live_nematic"]["f13"], split_b_corrupt_metrics["live_nematic"]["f19"], "arith_acc")
    nem_b_comm = _pool_dicts(split_b_corrupt_metrics["live_nematic"]["f13"], split_b_corrupt_metrics["live_nematic"]["f19"], "comm_err")
    live_b_mc = _pool_dicts(split_b_corrupt_metrics["live_infonce"]["f13"], split_b_corrupt_metrics["live_infonce"]["f19"], "max_offdiag_cos")
    nem_b_mc = _pool_dicts(split_b_corrupt_metrics["live_nematic"]["f13"], split_b_corrupt_metrics["live_nematic"]["f19"], "max_offdiag_cos")
    g3_secondary = dict(
        arith_acc_vs_huber_flow_infonce=paired_studentized_bootstrap(live_b_acc, hub_b_acc, strata=strata_b, seed=4291, bound=1.0),
        arith_acc_vs_tukey_flow_infonce=paired_studentized_bootstrap(live_b_acc, tuk_b_acc, strata=strata_b, seed=4292, bound=1.0),
        arith_acc_vs_live_nematic=paired_studentized_bootstrap(live_b_acc, nem_b_acc, strata=strata_b, seed=4293, bound=1.0),
        comm_err_advantage_vs_live_nematic=paired_studentized_bootstrap(nem_b_comm, live_b_comm, strata=strata_b, seed=4294, bound=SO6_FROB_BOUND),
        max_cos_sep_vs_live_nematic=paired_studentized_bootstrap(nem_b_mc, live_b_mc, strata=strata_b, seed=4295, bound=2.0),
        comm_err_advantage_vs_tukey_flow_infonce=paired_studentized_bootstrap(tuk_b_comm, live_b_comm, strata=strata_b, seed=4296, bound=SO6_FROB_BOUND),
        lie_suppression_vs_tukey_flow_infonce=paired_studentized_bootstrap(tuk_b_wrat, live_b_wrat, strata=strata_b, seed=4297),
    )
    g3_pass = (
        float(np.mean(live_b_acc)) >= 0.92
        and float(np.mean(live_b_gex)) >= 0.90
        and float(np.mean(ab_b_gex)) < 0.10
        and all(t["mean_diff"] > 0.0 and t["p_holm"] < alpha for t in g3_tests.values())
    )
    gate3 = dict(
        passed=bool(g3_pass),
        live_arith_acc=float(np.mean(live_b_acc)),
        live_g_exact=float(np.mean(live_b_gex)),
        abelian_so2_g_exact=float(np.mean(ab_b_gex)),
        tests=g3_tests,
        secondary_diagnostics=g3_secondary,
    )

    # ── Gate 4: Online Perturbation Self-Healing & Immune Betrayal Cauterization
    strata_s = np.array([0] * len(split_b_shock_metrics["pre_clean"]["f13"]["arith_acc"])
                        + [1] * len(split_b_shock_metrics["pre_clean"]["f19"]["arith_acc"]))
    pre_acc = _pool_dicts(split_b_shock_metrics["pre_clean"]["f13"], split_b_shock_metrics["pre_clean"]["f19"], "arith_acc")
    pre_comm = _pool_dicts(split_b_shock_metrics["pre_clean"]["f13"], split_b_shock_metrics["pre_clean"]["f19"], "comm_err")
    lk_acc = _pool_dicts(split_b_shock_metrics["live_post_kick"]["f13"], split_b_shock_metrics["live_post_kick"]["f19"], "arith_acc")
    lk_comm = _pool_dicts(split_b_shock_metrics["live_post_kick"]["f13"], split_b_shock_metrics["live_post_kick"]["f19"], "comm_err")
    fk_acc = _pool_dicts(split_b_shock_metrics["frozen_r_post_kick"]["f13"], split_b_shock_metrics["frozen_r_post_kick"]["f19"], "arith_acc")
    fk_comm = _pool_dicts(split_b_shock_metrics["frozen_r_post_kick"]["f13"], split_b_shock_metrics["frozen_r_post_kick"]["f19"], "comm_err")

    ls_acc = _pool_dicts(split_b_shock_metrics["live_post_shock"]["f13"], split_b_shock_metrics["live_post_shock"]["f19"], "arith_acc")
    ls_comm = _pool_dicts(split_b_shock_metrics["live_post_shock"]["f13"], split_b_shock_metrics["live_post_shock"]["f19"], "comm_err")
    ls_brat = _pool_dicts(split_b_shock_metrics["live_post_shock"]["f13"], split_b_shock_metrics["live_post_shock"]["f19"], "betrayed_weight_ratio")
    frzs_acc = _pool_dicts(split_b_shock_metrics["frozen_k_post_shock"]["f13"], split_b_shock_metrics["frozen_k_post_shock"]["f19"], "arith_acc")
    frzs_comm = _pool_dicts(split_b_shock_metrics["frozen_k_post_shock"]["f13"], split_b_shock_metrics["frozen_k_post_shock"]["f19"], "comm_err")
    ungs_acc = _pool_dicts(split_b_shock_metrics["ungated_clr_post_shock"]["f13"], split_b_shock_metrics["ungated_clr_post_shock"]["f19"], "arith_acc")
    ungs_comm = _pool_dicts(split_b_shock_metrics["ungated_clr_post_shock"]["f13"], split_b_shock_metrics["ungated_clr_post_shock"]["f19"], "comm_err")
    hubs_acc = _pool_dicts(split_b_shock_metrics["huber_post_shock"]["f13"], split_b_shock_metrics["huber_post_shock"]["f19"], "arith_acc")
    hubs_comm = _pool_dicts(split_b_shock_metrics["huber_post_shock"]["f13"], split_b_shock_metrics["huber_post_shock"]["f19"], "comm_err")
    hubs_brat = _pool_dicts(split_b_shock_metrics["huber_post_shock"]["f13"], split_b_shock_metrics["huber_post_shock"]["f19"], "betrayed_weight_ratio")

    g4_raw = dict(
        kick_acc_vs_frozen_r=paired_studentized_bootstrap(lk_acc, fk_acc, strata=strata_s, seed=4301, bound=1.0),
        kick_comm_vs_frozen_r=paired_studentized_bootstrap(fk_comm, lk_comm, strata=strata_s, seed=4302, bound=SO6_FROB_BOUND),
        shock_acc_vs_frozen_k=paired_studentized_bootstrap(ls_acc, frzs_acc, strata=strata_s, seed=4303, bound=1.0),
        shock_comm_vs_frozen_k=paired_studentized_bootstrap(frzs_comm, ls_comm, strata=strata_s, seed=4304, bound=SO6_FROB_BOUND),
        shock_acc_vs_ungated_clr=paired_studentized_bootstrap(ls_acc, ungs_acc, strata=strata_s, seed=4305, bound=1.0),
        shock_comm_vs_ungated_clr=paired_studentized_bootstrap(ungs_comm, ls_comm, strata=strata_s, seed=4306, bound=SO6_FROB_BOUND),
        shock_comm_vs_huber=paired_studentized_bootstrap(hubs_comm, ls_comm, strata=strata_s, seed=4307, bound=SO6_FROB_BOUND),
        shock_betrayed_cauterization_vs_huber=paired_studentized_bootstrap(hubs_brat, ls_brat, strata=strata_s, seed=4308),
    )
    g4_tests = holm_bonferroni(g4_raw)
    g4_secondary = dict(
        shock_acc_vs_huber=paired_studentized_bootstrap(ls_acc, hubs_acc, strata=strata_s, seed=4391, bound=1.0),
    )
    g4_pass = (
        float(np.mean(pre_acc)) >= 0.98
        and float(np.mean(pre_comm)) <= 0.05
        and float(np.mean(lk_acc)) >= 0.95
        and float(np.mean(lk_comm)) <= 0.15
        and all(t["mean_diff"] > 0.0 and t["p_holm"] < alpha for t in g4_tests.values())
    )
    gate4 = dict(
        passed=bool(g4_pass),
        pre_clean_arith_acc=float(np.mean(pre_acc)),
        pre_clean_comm_err=float(np.mean(pre_comm)),
        pre_shock_betrayed_bonds=shock_pre_betrayed_diag,
        live_post_kick_arith_acc=float(np.mean(lk_acc)),
        live_post_kick_comm_err=float(np.mean(lk_comm)),
        live_post_shock_arith_acc=float(np.mean(ls_acc)),
        live_post_shock_comm_err=float(np.mean(ls_comm)),
        live_post_shock_betrayed_ratio=float(np.mean(ls_brat)),
        tests=g4_tests,
        secondary_diagnostics=g4_secondary,
    )

    # ── Gate 5: Beyond Arithmetic — Emergent 3D Symmetry Crystals (A_4 + S_4) ──
    strata_c = np.array([0] * len(split_c_metrics["live_infonce"]["a4"]["group_acc"])
                        + [1] * len(split_c_metrics["live_infonce"]["s4"]["group_acc"]))
    live_c_acc = _pool_dicts(split_c_metrics["live_infonce"]["a4"], split_c_metrics["live_infonce"]["s4"], "group_acc")
    live_c_sh = _pool_dicts(split_c_metrics["live_infonce"]["a4"], split_c_metrics["live_infonce"]["s4"], "is_shadow")
    live_c_mc = _pool_dicts(split_c_metrics["live_infonce"]["a4"], split_c_metrics["live_infonce"]["s4"], "max_offdiag_cos")
    live_c_rel = _pool_dicts(split_c_metrics["live_infonce"]["a4"], split_c_metrics["live_infonce"]["s4"], "rel_err")
    live_c_wrat = _pool_dicts(split_c_metrics["live_infonce"]["a4"], split_c_metrics["live_infonce"]["s4"], "lie_weight_ratio")
    nem_c_acc = _pool_dicts(split_c_metrics["live_nematic"]["a4"], split_c_metrics["live_nematic"]["s4"], "group_acc")
    nem_c_sh = _pool_dicts(split_c_metrics["live_nematic"]["a4"], split_c_metrics["live_nematic"]["s4"], "is_shadow")
    nem_c_mc = _pool_dicts(split_c_metrics["live_nematic"]["a4"], split_c_metrics["live_nematic"]["s4"], "max_offdiag_cos")
    hub_c_rel = _pool_dicts(split_c_metrics["huber_flow_infonce"]["a4"], split_c_metrics["huber_flow_infonce"]["s4"], "rel_err")
    hub_c_wrat = _pool_dicts(split_c_metrics["huber_flow_infonce"]["a4"], split_c_metrics["huber_flow_infonce"]["s4"], "lie_weight_ratio")
    hub_c_acc = _pool_dicts(split_c_metrics["huber_flow_infonce"]["a4"], split_c_metrics["huber_flow_infonce"]["s4"], "group_acc")

    live_c_sh_all = _pool_dicts(split_c_metrics["live_infonce"]["a4"], split_c_metrics["live_infonce"]["s4"], "is_shadow_all_obs")
    nem_c_sh_all = _pool_dicts(split_c_metrics["live_nematic"]["a4"], split_c_metrics["live_nematic"]["s4"], "is_shadow_all_obs")
    tuk_c_rel = _pool_dicts(split_c_metrics["tukey_flow_infonce"]["a4"], split_c_metrics["tukey_flow_infonce"]["s4"], "rel_err")
    tuk_c_wrat = _pool_dicts(split_c_metrics["tukey_flow_infonce"]["a4"], split_c_metrics["tukey_flow_infonce"]["s4"], "lie_weight_ratio")

    g5_raw = dict(
        group_acc_vs_live_nematic=paired_studentized_bootstrap(live_c_acc, nem_c_acc, strata=strata_c, seed=4401, bound=1.0),
        shadow_reduction_vs_live_nematic=exact_two_sided_mcnemar(nem_c_sh, live_c_sh),
        max_cos_sep_vs_live_nematic=paired_studentized_bootstrap(nem_c_mc, live_c_mc, strata=strata_c, seed=4402, bound=2.0),
        rel_err_advantage_vs_huber_flow_infonce=paired_studentized_bootstrap(hub_c_rel, live_c_rel, strata=strata_c, seed=4403, bound=SO6_FROB_BOUND),
        lie_suppression_vs_huber_flow_infonce=paired_studentized_bootstrap(hub_c_wrat, live_c_wrat, strata=strata_c, seed=4404),
    )
    for idx_r, rival in enumerate((
        "abelian_so2_infonce", "frozen_k_infonce", "ungated_clr_infonce",
        "transition_table", "huber_irls_procrustes", "tukey_irls_procrustes", "tukey_flow_infonce",
    )):
        r_acc = _pool_dicts(split_c_metrics[rival]["a4"], split_c_metrics[rival]["s4"], "group_acc")
        g5_raw[f"group_acc_vs_{rival}"] = paired_studentized_bootstrap(
            live_c_acc, r_acc, strata=strata_c, seed=4411 + idx_r, bound=1.0
        )
    g5_tests = holm_bonferroni(g5_raw)
    g5_secondary = dict(
        group_acc_vs_huber_flow_infonce=paired_studentized_bootstrap(live_c_acc, hub_c_acc, strata=strata_c, seed=4491, bound=1.0),
        rel_err_advantage_vs_tukey_flow_infonce=paired_studentized_bootstrap(tuk_c_rel, live_c_rel, strata=strata_c, seed=4492, bound=SO6_FROB_BOUND),
        lie_suppression_vs_tukey_flow_infonce=paired_studentized_bootstrap(tuk_c_wrat, live_c_wrat, strata=strata_c, seed=4493),
        shadow_all_obs_mcnemar_vs_live_nematic=exact_two_sided_mcnemar(nem_c_sh_all, live_c_sh_all),
    )
    a4_acc = float(np.mean(split_c_metrics["live_infonce"]["a4"]["group_acc"]))
    s4_acc = float(np.mean(split_c_metrics["live_infonce"]["s4"]["group_acc"]))
    g5_pass = (
        float(np.mean(live_c_acc)) >= 0.92
        and a4_acc >= 0.90
        and s4_acc >= 0.90
        and float(np.mean(live_c_sh)) <= 0.05
        and all(t["mean_diff"] > 0.0 and t["p_holm"] < alpha for t in g5_tests.values())
    )
    gate5 = dict(
        passed=bool(g5_pass),
        pooled_live_group_acc=float(np.mean(live_c_acc)),
        a4_live_group_acc=a4_acc,
        s4_live_group_acc=s4_acc,
        pooled_live_shadow_rate=float(np.mean(live_c_sh)),
        pooled_live_shadow_all_obs_rate=float(np.mean(live_c_sh_all)),
        pooled_nematic_group_acc=float(np.mean(nem_c_acc)),
        pooled_nematic_shadow_rate=float(np.mean(nem_c_sh)),
        pooled_nematic_shadow_all_obs_rate=float(np.mean(nem_c_sh_all)),
        tests=g5_tests,
        secondary_diagnostics=g5_secondary,
    )

    # ── Gate 6: Causal Bond Memory in Emergent 3D Symmetry ────────────────────
    live_c_auc = _pool_dicts(split_c_metrics["live_infonce"]["a4"], split_c_metrics["live_infonce"]["s4"], "auc_W")
    lf_acc = _pool_dicts(split_c_metrics["live_fork"]["a4"], split_c_metrics["live_fork"]["s4"], "group_acc")
    pk_acc = _pool_dicts(split_c_metrics["preserved_k_held"]["a4"], split_c_metrics["preserved_k_held"]["s4"], "group_acc")
    pk_rel = _pool_dicts(split_c_metrics["preserved_k_held"]["a4"], split_c_metrics["preserved_k_held"]["s4"], "rel_err")
    sk_acc = _pool_dicts(split_c_metrics["scrambled_k_held"]["a4"], split_c_metrics["scrambled_k_held"]["s4"], "group_acc")
    sk_rel = _pool_dicts(split_c_metrics["scrambled_k_held"]["a4"], split_c_metrics["scrambled_k_held"]["s4"], "rel_err")

    g6_raw = dict(
        live_fork_vs_scrambled_group_acc=paired_studentized_bootstrap(lf_acc, sk_acc, strata=strata_c, seed=4501, bound=1.0),
        preserved_vs_scrambled_group_acc=paired_studentized_bootstrap(pk_acc, sk_acc, strata=strata_c, seed=4502, bound=1.0),
        preserved_vs_scrambled_rel_err=paired_studentized_bootstrap(sk_rel, pk_rel, strata=strata_c, seed=4503, bound=SO6_FROB_BOUND),
    )
    g6_tests = holm_bonferroni(g6_raw)
    g6_pass = (
        float(np.mean(live_c_auc)) >= 0.90
        and float(np.mean(live_c_wrat)) <= 0.15
        and all(t["mean_diff"] > 0.0 and t["p_holm"] < alpha for t in g6_tests.values())
    )
    gate6 = dict(
        passed=bool(g6_pass),
        live_mean_auc_K=float(np.mean(live_c_auc)),
        live_mean_lie_weight_ratio=float(np.mean(live_c_wrat)),
        live_fork_group_acc=float(np.mean(lf_acc)),
        preserved_k_held_group_acc=float(np.mean(pk_acc)),
        scrambled_k_held_group_acc=float(np.mean(sk_acc)),
        tests=g6_tests,
    )

    gates = dict(gate1=gate1, gate2=gate2, gate3=gate3, gate4=gate4, gate5=gate5, gate6=gate6)
    n_pass = sum(int(g["passed"]) for g in gates.values())

    # Clean per-split arm summaries
    ring_keys = ("arith_acc", "held_add", "held_mul", "zshot", "obs_align", "true_obs_align", "held_align",
                 "comm_err", "g_exact", "pr", "max_offdiag_cos", "is_shadow", "is_shadow_all_obs",
                 "auc_W", "lie_weight_ratio", "betrayed_weight_ratio", "auc_betrayed",
                 "crt_mod3", "crt_mod5", "crt_mod7")
    group_keys = ("group_acc", "held_op0", "held_op1", "zshot", "obs_align", "true_obs_align", "held_align",
                  "rel_err", "nonabelian_comm", "pr", "max_offdiag_cos", "is_shadow", "is_shadow_all_obs",
                  "auc_W", "lie_weight_ratio")

    summary_a = {}
    for arm in ("live_infonce", "live_nematic", "frozen_k_infonce", "abelian_so2_infonce"):
        summary_a[arm] = dict(
            z15=_summarize_metrics(split_a_metrics[arm]["z15"], ring_keys),
            z21=_summarize_metrics(split_a_metrics[arm]["z21"], ring_keys),
            pooled_arith_acc=float(np.mean(_pool_dicts(split_a_metrics[arm]["z15"], split_a_metrics[arm]["z21"], "arith_acc"))),
            pooled_shadow_rate=float(np.mean(_pool_dicts(split_a_metrics[arm]["z15"], split_a_metrics[arm]["z21"], "is_shadow"))),
            pooled_max_offdiag_cos=float(np.mean(_pool_dicts(split_a_metrics[arm]["z15"], split_a_metrics[arm]["z21"], "max_offdiag_cos"))),
        )
    summary_a["f17_so6"] = _summarize_metrics(split_a_metrics["f17_so6"], ring_keys)
    summary_a["f17_so9"] = _summarize_metrics(split_a_metrics["f17_so9"], ring_keys)

    summary_b_corrupt = {}
    for arm, d in split_b_corrupt_metrics.items():
        summary_b_corrupt[arm] = dict(
            f13=_summarize_metrics(d["f13"], ring_keys),
            f19=_summarize_metrics(d["f19"], ring_keys),
            pooled_arith_acc=float(np.mean(_pool_dicts(d["f13"], d["f19"], "arith_acc"))),
            pooled_comm_err=float(np.mean(_pool_dicts(d["f13"], d["f19"], "comm_err"))) if "comm_err" in d["f13"] else None,
            pooled_comm_err_median=float(np.median(_pool_dicts(d["f13"], d["f19"], "comm_err"))) if "comm_err" in d["f13"] else None,
            pooled_lie_weight_ratio=float(np.mean(_pool_dicts(d["f13"], d["f19"], "lie_weight_ratio"))) if "lie_weight_ratio" in d["f13"] else None,
            pooled_lie_weight_ratio_median=float(np.median(_pool_dicts(d["f13"], d["f19"], "lie_weight_ratio"))) if "lie_weight_ratio" in d["f13"] else None,
            pooled_g_exact=float(np.mean(_pool_dicts(d["f13"], d["f19"], "g_exact"))),
        )

    summary_b_shock = {}
    for arm, d in split_b_shock_metrics.items():
        summary_b_shock[arm] = dict(
            f13=_summarize_metrics(d["f13"], ring_keys),
            f19=_summarize_metrics(d["f19"], ring_keys),
            pooled_arith_acc=float(np.mean(_pool_dicts(d["f13"], d["f19"], "arith_acc"))),
            pooled_comm_err=float(np.mean(_pool_dicts(d["f13"], d["f19"], "comm_err"))),
            pooled_comm_err_median=float(np.median(_pool_dicts(d["f13"], d["f19"], "comm_err"))),
            pooled_betrayed_ratio=float(np.mean(_pool_dicts(d["f13"], d["f19"], "betrayed_weight_ratio"))) if "betrayed_weight_ratio" in d["f13"] else None,
        )

    summary_c = {}
    for arm, d in split_c_metrics.items():
        summary_c[arm] = dict(
            a4=_summarize_metrics(d["a4"], group_keys),
            s4=_summarize_metrics(d["s4"], group_keys),
            pooled_group_acc=float(np.mean(_pool_dicts(d["a4"], d["s4"], "group_acc"))),
            pooled_shadow_rate=float(np.mean(_pool_dicts(d["a4"], d["s4"], "is_shadow"))) if "is_shadow" in d["a4"] else None,
            pooled_max_offdiag_cos=float(np.mean(_pool_dicts(d["a4"], d["s4"], "max_offdiag_cos"))) if "max_offdiag_cos" in d["a4"] else None,
            pooled_rel_err=float(np.mean(_pool_dicts(d["a4"], d["s4"], "rel_err"))) if "rel_err" in d["a4"] else None,
            pooled_rel_err_median=float(np.median(_pool_dicts(d["a4"], d["s4"], "rel_err"))) if "rel_err" in d["a4"] else None,
            pooled_lie_weight_ratio=float(np.mean(_pool_dicts(d["a4"], d["s4"], "lie_weight_ratio"))) if "lie_weight_ratio" in d["a4"] else None,
            pooled_auc_W=float(np.mean(_pool_dicts(d["a4"], d["s4"], "auc_W"))) if "auc_W" in d["a4"] else None,
        )

    return dict(
        verdict="PASS" if n_pass == 6 else "FAIL",
        all_gates_passed=(n_pass == 6),
        gates_passed=int(n_pass),
        gates_total=6,
        gates=gates,
        zshot_constituent_overlap=zshot_overlaps,
        split_a_composite=summary_a,
        split_b_corrupt=summary_b_corrupt,
        split_b_shock=summary_b_shock,
        split_c_3d_symmetry=summary_c,
    )
