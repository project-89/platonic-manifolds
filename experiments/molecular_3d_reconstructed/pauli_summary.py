"""M3D-20 Summary. Intersection-union Holm-4 decisions, group bootstrap/sign-flip inference, and complete scoreboards."""

from collections import defaultdict
from hashlib import sha256
import numpy as np
from scipy.stats import pearsonr, spearmanr

from .adapter import require
from .pauli_transfer import ALL_ARMS, COORD_ARMS, LINEAR_PROBE_ARMS
from .reciprocal_transfer import RIDGE_GRID

BOOT = 4000
FLIPS = 10000
ALPHA = 0.05


def _seed_from_tag(tag):
    return int.from_bytes(sha256(tag.encode("utf-8")).digest()[:8], "little") % (2**31 - 1)


def fractional_top_k(ahead, tied, k):
    """Exact deterministic fractional top-k indicator (tie-averaged)."""
    a = np.asarray(ahead, dtype=np.float64)
    t = np.asarray(tied, dtype=np.float64)
    out = np.zeros_like(a)
    out[a + t <= k] = 1.0
    partial = (a < k) & (a + t > k)
    out[partial] = (k - a[partial]) / np.maximum(t[partial], 1.0)
    return out


def _paired_group_diff_stats(grp_diffs, weights=None, tag=""):
    """One-sided paired group sign-flip p-value and 95% group bootstrap CI on positive-improvement diffs."""
    d = np.asarray(grp_diffs, dtype=np.float64)
    n_g = len(d)
    require(n_g >= 2 and np.isfinite(d).all(), f"Invalid group diffs for {tag}")
    w = np.ones(n_g, dtype=np.float64) / float(n_g) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    wd = w * d
    obs = float(np.sum(wd))
    tol = max(1e-12, 1e-12 * float(np.sum(np.abs(wd))))

    # Deterministic paired sign-flip test over intact groups (one-sided: H1 delta > 0)
    rng_f = np.random.default_rng(_seed_from_tag(f"flip:{tag}"))
    signs = rng_f.choice(np.array([-1.0, 1.0]), size=(FLIPS, n_g))
    perm_stats = signs @ wd
    p_one = float((1 + np.sum(perm_stats >= obs - tol)) / (FLIPS + 1))

    # Deterministic group bootstrap 95% CI
    rng_b = np.random.default_rng(_seed_from_tag(f"boot:{tag}"))
    idx = rng_b.integers(0, n_g, size=(BOOT, n_g))
    wb = w[idx]
    wb = wb / np.sum(wb, axis=1, keepdims=True)
    boot_stats = np.sum(wb * d[idx], axis=1)
    ci_lo, ci_hi = np.quantile(boot_stats, [0.025, 0.975])
    return dict(
        delta=obs,
        ci_lo=float(ci_lo),
        ci_hi=float(ci_hi),
        p_one_sided=p_one,
        n_groups=int(n_g),
    )


def _c1_component_errors(abs_err, groups):
    """Equal structure-component-weighted MAE and per-component mean absolute errors."""
    by_g = defaultdict(list)
    for err, g in zip(abs_err, groups):
        by_g[int(g)].append(float(err))
    g_ids = sorted(by_g)
    g_means = np.array([float(np.mean(by_g[g])) for g in g_ids], dtype=np.float64)
    return g_ids, g_means, float(np.mean(g_means))


def _c1_arm_metrics(pred, y_te, groups, distant_mask):
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y_te, dtype=np.float64)
    ae = np.abs(p - y)
    _, g_means, comp_mae = _c1_component_errors(ae, groups)
    mol_mae = float(np.mean(ae))
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    r_p = float(pearsonr(p, y).statistic) if np.std(p) > 1e-12 else 0.0
    r_s = float(spearmanr(p, y).statistic) if np.std(p) > 1e-12 else 0.0
    dm = np.asarray(distant_mask, dtype=bool)
    dist_mae = float(np.mean(ae[dm])) if np.any(dm) else float("nan")
    dist_g_ids, _, dist_comp_mae = _c1_component_errors(ae[dm], np.asarray(groups)[dm]) if np.any(dm) else ([], [], float("nan"))
    dist_r = float(pearsonr(p[dm], y[dm]).statistic) if (np.sum(dm) >= 3 and np.std(p[dm]) > 1e-12) else 0.0
    return dict(
        comp_mae=comp_mae,
        mol_mae=mol_mae,
        rmse=rmse,
        pearson_r=r_p,
        spearman_rho=r_s,
        distant_mol_mae=dist_mae,
        distant_comp_mae=dist_comp_mae,
        distant_n_groups=int(len(dist_g_ids)),
        distant_pearson_r=dist_r,
    ), g_means, ae


def _c1_contrast(pred_primary, pred_comp, y_te, groups, tag):
    """Positive improvement delta = MAE(comp) - MAE(primary) > 0 across intact external components."""
    ae_p = np.abs(np.asarray(pred_primary, dtype=np.float64) - np.asarray(y_te, dtype=np.float64))
    ae_c = np.abs(np.asarray(pred_comp, dtype=np.float64) - np.asarray(y_te, dtype=np.float64))
    _, gm_p, _ = _c1_component_errors(ae_p, groups)
    _, gm_c, _ = _c1_component_errors(ae_c, groups)
    diffs = gm_c - gm_p
    st = _paired_group_diff_stats(diffs, tag=tag)
    w = int(np.sum(ae_p < ae_c - 1e-12))
    l = int(np.sum(ae_p > ae_c + 1e-12))
    t = int(len(ae_p) - w - l)
    st.update(dict(
        mol_delta=float(np.mean(ae_c) - np.mean(ae_p)),
        wins=w,
        losses=l,
        ties=t,
    ))
    return st


def _macro_recall_by_group(preds_all, y_all, groups_all, n_classes):
    """Exact macro recall (%) and per-group linear contribution to macro recall for paired group resampling."""
    p = np.asarray(preds_all, dtype=int)
    y = np.asarray(y_all, dtype=int)
    g = np.asarray(groups_all, dtype=int)
    hit = (p == y).astype(np.float64)
    present_cls = sorted(set(int(c) for c in y))
    cls_counts = {c: int(np.sum(y == c)) for c in present_cls}
    n_c = float(len(present_cls))
    # Molecule weight = 100 / (n_classes * count(y_i)), so sum_i weight_i * hit_i == macro_recall(%) identically!
    mol_w = np.array([100.0 / (n_c * cls_counts[int(c)]) for c in y], dtype=np.float64)
    macro_rec = float(np.sum(mol_w * hit))
    per_cls = {int(c): float(100.0 * np.mean(hit[y == c])) for c in present_cls}

    # Aggregate weighted hit contributions per intact group
    g_ids = sorted(set(int(x) for x in g))
    g_contrib = np.array([float(np.sum(mol_w[g == gid] * hit[g == gid])) for gid in g_ids], dtype=np.float64)
    g_weight = np.array([float(np.sum(mol_w[g == gid])) for gid in g_ids], dtype=np.float64)
    return macro_rec, per_cls, g_ids, g_contrib, g_weight, hit, mol_w


def _macro_recall_contrast(preds_p, preds_c, y_all, groups_all, n_classes, tag):
    """Paired group bootstrap & sign-flip for Macro Recall delta (pp) over intact structure groups."""
    rec_p, _, g_ids, c_p, _, hit_p, mol_w = _macro_recall_by_group(preds_p, y_all, groups_all, n_classes)
    rec_c, _, _, c_c, _, hit_c, _ = _macro_recall_by_group(preds_c, y_all, groups_all, n_classes)
    n_g = len(g_ids)
    # Note: obs = sum_g (c_p[g] - c_c[g]) = rec_p - rec_c
    g_diff = c_p - c_c
    obs = float(np.sum(g_diff))
    require(abs(obs - (rec_p - rec_c)) < 1e-10, "Macro recall group decomposition mismatch")

    # Sign flip over intact groups (exact sum of flipped group contributions, scale-aware tie tolerance)
    tol = max(1e-12, 1e-12 * float(np.sum(np.abs(g_diff))))
    rng_f = np.random.default_rng(_seed_from_tag(f"flip:{tag}"))
    signs = rng_f.choice(np.array([-1.0, 1.0]), size=(FLIPS, n_g))
    perm = signs @ g_diff
    p_one = float((1 + np.sum(perm >= obs - tol)) / (FLIPS + 1))

    # Group bootstrap recalculating macro recall on resampled intact groups (exact class-reweighted bootstrap)
    g_arr = np.asarray(groups_all, dtype=int)
    y_arr = np.asarray(y_all, dtype=int)
    present_cls = sorted(set(int(c) for c in y_arr))
    c_to_idx = {c: idx for idx, c in enumerate(present_cls)}
    nc = len(present_cls)
    g_cls_cnt = np.zeros((n_g, nc), dtype=np.float64)
    g_cls_hp = np.zeros((n_g, nc), dtype=np.float64)
    g_cls_hc = np.zeros((n_g, nc), dtype=np.float64)
    g_map = {gid: idx for idx, gid in enumerate(g_ids)}
    for i in range(len(y_arr)):
        gi = g_map[int(g_arr[i])]
        ci = c_to_idx[int(y_arr[i])]
        g_cls_cnt[gi, ci] += 1.0
        g_cls_hp[gi, ci] += hit_p[i]
        g_cls_hc[gi, ci] += hit_c[i]

    rng_b = np.random.default_rng(_seed_from_tag(f"boot:{tag}"))
    b_idx = rng_b.integers(0, n_g, size=(BOOT, n_g))
    boot_vals = np.empty(BOOT, dtype=np.float64)
    for b in range(BOOT):
        rows = b_idx[b]
        cnt = g_cls_cnt[rows].sum(axis=0)
        mask = cnt > 0
        rp = 100.0 * np.mean(g_cls_hp[rows].sum(axis=0)[mask] / cnt[mask])
        rc = 100.0 * np.mean(g_cls_hc[rows].sum(axis=0)[mask] / cnt[mask])
        boot_vals[b] = rp - rc
    ci_lo, ci_hi = np.quantile(boot_vals, [0.025, 0.975])
    w = int(np.sum((hit_p > hit_c)))
    l = int(np.sum((hit_p < hit_c)))
    t = int(len(hit_p) - w - l)
    return dict(
        delta=obs,
        ci_lo=float(ci_lo),
        ci_hi=float(ci_hi),
        p_one_sided=p_one,
        n_groups=int(n_g),
        wins=w,
        losses=l,
        ties=t,
    )


def _retrieval_contrast(vals_p, vals_c, groups_all, tag):
    """Paired group bootstrap & sign-flip on fractional Top-10 (%) over intact structure groups."""
    vp = 100.0 * np.asarray(vals_p, dtype=np.float64)
    vc = 100.0 * np.asarray(vals_c, dtype=np.float64)
    g = np.asarray(groups_all, dtype=int)
    g_ids = sorted(set(int(x) for x in g))
    g_means = np.array([float(np.mean(vp[g == gid] - vc[g == gid])) for gid in g_ids], dtype=np.float64)
    g_sizes = np.array([float(np.sum(g == gid)) for gid in g_ids], dtype=np.float64)
    st = _paired_group_diff_stats(g_means, weights=g_sizes, tag=tag)
    w = int(np.sum(vp > vc + 1e-12))
    l = int(np.sum(vp < vc - 1e-12))
    t = int(len(vp) - w - l)
    st.update(dict(wins=w, losses=l, ties=t))
    return st


def _holm_adjust(pvals):
    """Exact Holm-Bonferroni step-down adjusted p-values preserving order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[idx] = running
    return adj


def summarize_m3d20(c1_rec, c2_recs, c3_recs, a_recs, cohort_meta, custody_meta):
    """Assemble complete audited M3D-20 summary, Holm-4 decisions, scoreboards, and physics diagnostics."""
    # === 1. Cohort C1 (Hydration Free Energy) ===
    y_c1 = np.asarray(c1_rec["y_te"], dtype=np.float64)
    g_c1 = np.asarray(c1_rec["te_groups"], dtype=int)
    dist_c1 = np.asarray(c1_rec["struct_distant"], dtype=bool)

    c1_scores_10nn = {}
    c1_scores_cos10nn = {}
    c1_scores_linear = {}
    for arm, pred in c1_rec["pred_10nn"].items():
        c1_scores_10nn[arm] = _c1_arm_metrics(pred, y_c1, g_c1, dist_c1)[0]
    for arm, pred in c1_rec["pred_cos10nn"].items():
        c1_scores_cos10nn[arm] = _c1_arm_metrics(pred, y_c1, g_c1, dist_c1)[0]
    for arm, pred in c1_rec["pred_linear"].items():
        c1_scores_linear[arm] = _c1_arm_metrics(pred, y_c1, g_c1, dist_c1)[0]

    # Gate H1 components: pauli_charge_g1 (10-NN) vs raw_sim_10nn, unscreened_profile, sparse_live_2d
    h1_comps = {}
    for comp in ("raw_sim_10nn", "unscreened_profile", "sparse_live_2d"):
        h1_comps[comp] = _c1_contrast(
            c1_rec["pred_10nn"]["pauli_charge_g1"], c1_rec["pred_10nn"][comp],
            y_c1, g_c1, tag=f"H1:{comp}"
        )

    # Gate H4 components: pauli_live_clr (fixed-drive linear) vs 5 matched causal controls
    h4_comps = {}
    for comp in ("pauli_frozen", "pauli_shadow_clr", "pauli_gain_ctrl", "pauli_rank0_ctrl", "pauli_frozrank_ctrl"):
        h4_comps[comp] = _c1_contrast(
            c1_rec["pred_linear"]["pauli_live_clr"], c1_rec["pred_linear"][comp],
            y_c1, g_c1, tag=f"H4:{comp}"
        )

    # C1 locked secondary contrasts
    c1_secondary = {
        "dense_vs_sparse_screened_10nn": _c1_contrast(
            c1_rec["pred_10nn"]["pauli_charge_g1"], c1_rec["pred_10nn"]["pauli_sparse_g1"],
            y_c1, g_c1, tag="C1:dense_vs_sparse_screened"
        ),
        "pauli_charge_vs_full_eq_10nn": _c1_contrast(
            c1_rec["pred_10nn"]["pauli_charge_g1"], c1_rec["pred_10nn"]["full_centered_equilibrium"],
            y_c1, g_c1, tag="C1:charge_vs_full_eq"
        ),
        "pauli_whitened_vs_sparse_10nn": _c1_contrast(
            c1_rec["pred_10nn"]["pauli_whitened"], c1_rec["pred_10nn"]["sparse_live_2d"],
            y_c1, g_c1, tag="C1:whitened_vs_sparse"
        ),
        "pauli_charge_linear_vs_kridge_g01": _c1_contrast(
            c1_rec["pred_linear"]["pauli_charge_g1"], c1_rec["pred_linear"]["static_kridge_full_g01"],
            y_c1, g_c1, tag="C1:charge_lin_vs_kridge_g01"
        ),
        "pauli_live_vs_frozrank_tieavg_linear": _c1_contrast(
            c1_rec["pred_linear"]["pauli_live_clr"], c1_rec["pred_linear"]["pauli_frozrank_tieavg"],
            y_c1, g_c1, tag="C1:live_vs_tieavg"
        ),
        "pauli_subkernel_vs_frozen_linear": _c1_contrast(
            c1_rec["pred_linear"]["pauli_subkernel_live"], c1_rec["pred_linear"]["pauli_frozen"],
            y_c1, g_c1, tag="C1:subkernel_vs_frozen"
        ),
    }

    # === 2. Cohort C2 (ChEMBL ATC-1 Pharmacology, 5 folds + clean non-withdrawn sensitivity bath) ===
    c2_y = np.concatenate([np.asarray(r["y_te"], dtype=int) for r in c2_recs])
    c2_g = np.concatenate([np.asarray(r["groups_te"], dtype=int) for r in c2_recs])
    c2_y_nwd = np.concatenate([np.asarray(r["y_te_nwd"], dtype=int) for r in c2_recs])
    c2_g_nwd = np.concatenate([np.asarray(r["groups_te_nwd"], dtype=int) for r in c2_recs])
    n_c2_cls = int(len(cohort_meta["c2"]["classes"]))

    c2_preds_10nn = {
        arm: np.concatenate([np.asarray(r["classes_10nn"][arm], dtype=int) for r in c2_recs])
        for arm in ALL_ARMS
    }
    c2_preds_10nn_nwd = {
        arm: np.concatenate([np.asarray(r["classes_10nn_nwd"][arm], dtype=int) for r in c2_recs])
        for arm in ALL_ARMS
    }
    c2_preds_linear = {
        arm: np.concatenate([np.asarray(r["classes_linear"][arm], dtype=int) for r in c2_recs])
        for arm in (*LINEAR_PROBE_ARMS, "static_nw_full", *(f"static_kridge_full_{t}" for t, _ in RIDGE_GRID))
    }
    c2_preds_linear_nwd = {
        arm: np.concatenate([np.asarray(r["classes_linear_nwd"][arm], dtype=int) for r in c2_recs])
        for arm in (*LINEAR_PROBE_ARMS, "static_nw_full", *(f"static_kridge_full_{t}" for t, _ in RIDGE_GRID))
    }

    c2_scores_10nn = {}
    c2_scores_non_withdrawn = {}
    for arm, pr in c2_preds_10nn.items():
        mr, pcls, _, _, _, hit, _ = _macro_recall_by_group(pr, c2_y, c2_g, n_c2_cls)
        c2_scores_10nn[arm] = dict(macro_recall=mr, accuracy=float(100.0 * np.mean(hit)), per_class=pcls)
        pr_nwd = c2_preds_10nn_nwd[arm]
        mr_nwd, _, _, _, _, hit_nwd, _ = _macro_recall_by_group(pr_nwd, c2_y_nwd, c2_g_nwd, n_c2_cls)
        c2_scores_non_withdrawn[arm] = dict(
            macro_recall=mr_nwd,
            accuracy=float(100.0 * np.mean(hit_nwd)),
            n_eval=int(len(c2_y_nwd)),
            n_classes=int(len(set(int(c) for c in c2_y_nwd))),
        )

    c2_scores_linear = {}
    c2_scores_non_withdrawn_linear = {}
    for arm, pr in c2_preds_linear.items():
        mr, _, _, _, _, hit, _ = _macro_recall_by_group(pr, c2_y, c2_g, n_c2_cls)
        c2_scores_linear[arm] = dict(macro_recall=mr, accuracy=float(100.0 * np.mean(hit)))
        pr_nwd = c2_preds_linear_nwd[arm]
        mr_nwd, _, _, _, _, hit_nwd, _ = _macro_recall_by_group(pr_nwd, c2_y_nwd, c2_g_nwd, n_c2_cls)
        c2_scores_non_withdrawn_linear[arm] = dict(macro_recall=mr_nwd, accuracy=float(100.0 * np.mean(hit_nwd)))

    # Gate H2 components: pauli_charge_g1 vs raw_sim_10nn, unscreened_profile, sparse_live_2d
    h2_comps = {}
    for comp in ("raw_sim_10nn", "unscreened_profile", "sparse_live_2d"):
        h2_comps[comp] = _macro_recall_contrast(
            c2_preds_10nn["pauli_charge_g1"], c2_preds_10nn[comp],
            c2_y, c2_g, n_c2_cls, tag=f"H2:{comp}"
        )

    c2_secondary = {
        "dense_vs_sparse_screened_10nn": _macro_recall_contrast(
            c2_preds_10nn["pauli_charge_g1"], c2_preds_10nn["pauli_sparse_g1"],
            c2_y, c2_g, n_c2_cls, tag="C2:dense_vs_sparse_screened"
        ),
        "pauli_charge_vs_full_eq_10nn": _macro_recall_contrast(
            c2_preds_10nn["pauli_charge_g1"], c2_preds_10nn["full_centered_equilibrium"],
            c2_y, c2_g, n_c2_cls, tag="C2:charge_vs_full_eq"
        ),
        "pauli_charge_vs_kridge_g001": _macro_recall_contrast(
            c2_preds_10nn["pauli_charge_g1"], c2_preds_10nn["static_kridge_full_g001"],
            c2_y, c2_g, n_c2_cls, tag="C2:charge_vs_kridge_g001"
        ),
        "pauli_live_vs_frozen_10nn": _macro_recall_contrast(
            c2_preds_10nn["pauli_live_clr"], c2_preds_10nn["pauli_frozen"],
            c2_y, c2_g, n_c2_cls, tag="C2:live_vs_frozen_10nn"
        ),
        "pauli_live_vs_frozrank_linear": _macro_recall_contrast(
            c2_preds_linear["pauli_live_clr"], c2_preds_linear["pauli_frozrank_ctrl"],
            c2_y, c2_g, n_c2_cls, tag="C2:live_vs_frozrank_lin"
        ),
    }

    # === 3. Cohort C3 (Contrasts Qwen2.5-7B + ZeroNN, 5 folds) ===
    c3_g = np.concatenate([np.asarray(r["groups_te"], dtype=int) for r in c3_recs])
    c3_stem = np.concatenate([np.asarray(r["has_stem_te"], dtype=bool) for r in c3_recs])
    c3_gstrict = np.concatenate([np.asarray(r["gen_strict_te"], dtype=bool) for r in c3_recs])
    c3_arms = list(c3_recs[0]["scores_128"].keys())

    def collect_c3(width_key, target_key, *, require_all=True):
        top10_map = {}
        top1_map = {}
        cos_map = {}
        unavail = {}
        for arm in c3_arms:
            avail_all = all(bool(r[width_key][arm].get("available", True)) for r in c3_recs)
            if not avail_all:
                require(not require_all, f"Mandatory primary C3 arm {arm} unavailable at {width_key}")
                unavail[arm] = [
                    dict(fold=int(r["fold"]), rank=r[width_key][arm].get("rank"), reason=r[width_key][arm].get("reason"))
                    for r in c3_recs if not bool(r[width_key][arm].get("available", True))
                ]
                top10_map[arm] = None
                top1_map[arm] = None
                cos_map[arm] = None
                continue
            t10 = np.concatenate([
                fractional_top_k(r[width_key][arm][target_key]["ahead"], r[width_key][arm][target_key]["tied"], 10)
                for r in c3_recs
            ])
            t1 = np.concatenate([
                fractional_top_k(r[width_key][arm][target_key]["ahead"], r[width_key][arm][target_key]["tied"], 1)
                for r in c3_recs
            ])
            cs = np.concatenate([np.asarray(r[width_key][arm][target_key]["cos"], dtype=np.float64) for r in c3_recs])
            top10_map[arm] = t10
            top1_map[arm] = t1
            cos_map[arm] = cs
        return top10_map, top1_map, cos_map, unavail

    c3_q128, c3_q128_t1, c3_q128_cos, _ = collect_c3("scores_128", "qwen", require_all=True)
    c3_z128, _, _, _ = collect_c3("scores_128", "zeronn", require_all=True)
    c3_qs128, _, _, _ = collect_c3("scores_128", "qwen_spell", require_all=True)
    c3_q256, _, _, c3_w256_unavail = collect_c3("scores_256", "qwen", require_all=False)
    c3_z256, _, _, _ = collect_c3("scores_256", "zeronn", require_all=False)

    c3_scores = {}
    for arm in c3_arms:
        c3_scores[arm] = dict(
            qwen_128_top10=float(100.0 * np.mean(c3_q128[arm])),
            qwen_128_top1=float(100.0 * np.mean(c3_q128_t1[arm])),
            qwen_128_cos=float(np.mean(c3_q128_cos[arm])),
            qwen_128_has_stem=float(100.0 * np.mean(c3_q128[arm][c3_stem])),
            qwen_128_no_stem=float(100.0 * np.mean(c3_q128[arm][~c3_stem])),
            qwen_128_gen_strict=float(100.0 * np.mean(c3_q128[arm][c3_gstrict])),
            qwen_128_spell_sub=float(100.0 * np.mean(c3_qs128[arm])),
            zeronn_128_top10=float(100.0 * np.mean(c3_z128[arm])),
            qwen_256_top10=None if c3_q256[arm] is None else float(100.0 * np.mean(c3_q256[arm])),
            zeronn_256_top10=None if c3_z256[arm] is None else float(100.0 * np.mean(c3_z256[arm])),
        )

    # Gate H3 components: pauli_charge_g1 (128D) vs unscreened_profile, sparse_live_2d, and all 4 static_kridge_full_*
    h3_comps = {}
    for comp in ("unscreened_profile", "sparse_live_2d",
                 "static_kridge_full_g001", "static_kridge_full_g01",
                 "static_kridge_full_g1", "static_kridge_full_g10"):
        h3_comps[comp] = _retrieval_contrast(c3_q128["pauli_charge_g1"], c3_q128[comp], c3_g, tag=f"H3:{comp}")

    c3_secondary = {
        "dense_vs_sparse_screened_q128": _retrieval_contrast(
            c3_q128["pauli_charge_g1"], c3_q128["pauli_sparse_g1"], c3_g, tag="C3:dense_vs_sparse_q128"
        ),
        "dense_vs_sparse_screened_z128": _retrieval_contrast(
            c3_z128["pauli_charge_g1"], c3_z128["pauli_sparse_g1"], c3_g, tag="C3:dense_vs_sparse_z128"
        ),
        "pauli_charge_vs_sparse_z128": _retrieval_contrast(
            c3_z128["pauli_charge_g1"], c3_z128["sparse_live_2d"], c3_g, tag="C3:charge_vs_sparse_z128"
        ),
        "pauli_charge_vs_kridge_g01_z128": _retrieval_contrast(
            c3_z128["pauli_charge_g1"], c3_z128["static_kridge_full_g01"], c3_g, tag="C3:charge_vs_kridge_z128"
        ),
        "pauli_charge_vs_full_eq_q128": _retrieval_contrast(
            c3_q128["pauli_charge_g1"], c3_q128["full_centered_equilibrium"], c3_g, tag="C3:charge_vs_full_eq_q128"
        ),
        "pauli_charge_vs_kridge_g01_q256": (
            None if (c3_q256["pauli_charge_g1"] is None or c3_q256["static_kridge_full_g01"] is None)
            else _retrieval_contrast(c3_q256["pauli_charge_g1"], c3_q256["static_kridge_full_g01"], c3_g, tag="C3:charge_vs_kridge_q256")
        ),
        "pauli_live_vs_frozrank_q128": _retrieval_contrast(
            c3_q128["pauli_live_clr"], c3_q128["pauli_frozrank_ctrl"], c3_g, tag="C3:live_vs_frozrank_q128"
        ),
    }

    # === 4. Four Preregistered Holm-4 Primary Decisions (H1-H4, IUT) ===
    raw_gates = [
        ("H1", "c1_hydration", "comp_mae (kcal/mol)", "pauli_charge_g1 (10-NN)", h1_comps),
        ("H2", "c2_chembl_atc1", "macro_recall (pp)", "pauli_charge_g1 (10-NN)", h2_comps),
        ("H3", "c3_contrasts", "qwen_128_top10 (pp)", "pauli_charge_g1 (rigid 128D)", h3_comps),
        ("H4", "c1_hydration", "comp_mae (kcal/mol)", "pauli_live_clr (fixed-drive linear)", h4_comps),
    ]
    gate_raw_ps = [max(c["p_one_sided"] for c in comps.values()) for _, _, _, _, comps in raw_gates]
    gate_holm_ps = _holm_adjust(gate_raw_ps)
    decisions = {}
    for idx, (gid, coh, metric, primary_arm, comps) in enumerate(raw_gates):
        min_delta = min(c["delta"] for c in comps.values())
        min_ci_lo = min(c["ci_lo"] for c in comps.values())
        p_raw = float(gate_raw_ps[idx])
        p_holm = float(gate_holm_ps[idx])
        passed = bool((min_delta > 0.0) and (p_holm <= ALPHA))
        decisions[gid] = dict(
            cohort=coh,
            metric=metric,
            primary_arm=primary_arm,
            min_delta=float(min_delta),
            min_ci_lo=float(min_ci_lo),
            p_raw=p_raw,
            p_holm4=p_holm,
            verdict="PASS" if passed else "HONEST NULL",
            components=comps,
        )

    # === 5. Historical Part A Bridge (15 splits, exploratory) ===
    part_a_scores = {}
    part_a_secondary = {}
    if a_recs:
        a_y = np.concatenate([np.asarray(r["y_te"], dtype=int) for r in a_recs])
        a_g = np.concatenate([np.asarray(r["groups_te"], dtype=int) for r in a_recs])
        n_a_cls = int(a_y.max()) + 1
        a_arms = list(a_recs[0]["classes_10nn"].keys()) + [
            arm for arm in a_recs[0]["scores"].keys() if arm not in a_recs[0]["classes_10nn"]
        ]
        for arm in a_arms:
            entry = {}
            if arm in a_recs[0]["classes_10nn"]:
                pr = np.concatenate([np.asarray(r["classes_10nn"][arm], dtype=int) for r in a_recs])
                mr, _, _, _, _, _, _ = _macro_recall_by_group(pr, a_y, a_g, n_a_cls)
                entry["r768_10nn"] = mr
            if arm in a_recs[0]["classes_linear"]:
                pr_l = np.concatenate([np.asarray(r["classes_linear"][arm], dtype=int) for r in a_recs])
                mr_l, _, _, _, _, _, _ = _macro_recall_by_group(pr_l, a_y, a_g, n_a_cls)
                entry["r768_linear"] = mr_l
            if arm in a_recs[0]["scores"]:
                q10 = np.concatenate([
                    fractional_top_k(r["scores"][arm]["qwen"]["ahead"], r["scores"][arm]["qwen"]["tied"], 10)
                    for r in a_recs
                ])
                z10 = np.concatenate([
                    fractional_top_k(r["scores"][arm]["zeronn"]["ahead"], r["scores"][arm]["zeronn"]["tied"], 10)
                    for r in a_recs
                ])
                entry["qwen_top10"] = float(100.0 * np.mean(q10))
                entry["zeronn_top10"] = float(100.0 * np.mean(z10))
            part_a_scores[arm] = entry

        # Locked Part-A dense-vs-sparse screened paired contrast (draws averaged per molecule, intact component inference)
        mol_q_p, mol_q_s = defaultdict(list), defaultdict(list)
        mol_z_p, mol_z_s = defaultdict(list), defaultdict(list)
        mol_h_p, mol_h_s = defaultdict(list), defaultdict(list)
        mol_y, mol_g = {}, {}
        for r in a_recs:
            te_ids = r["test"]
            ys = r["y_te"]
            gs = r["groups_te"]
            qp = fractional_top_k(r["scores"]["pauli_charge_g1"]["qwen"]["ahead"], r["scores"]["pauli_charge_g1"]["qwen"]["tied"], 10)
            qs = fractional_top_k(r["scores"]["pauli_sparse_g1"]["qwen"]["ahead"], r["scores"]["pauli_sparse_g1"]["qwen"]["tied"], 10)
            zp = fractional_top_k(r["scores"]["pauli_charge_g1"]["zeronn"]["ahead"], r["scores"]["pauli_charge_g1"]["zeronn"]["tied"], 10)
            zs = fractional_top_k(r["scores"]["pauli_sparse_g1"]["zeronn"]["ahead"], r["scores"]["pauli_sparse_g1"]["zeronn"]["tied"], 10)
            cp = r["classes_10nn"]["pauli_charge_g1"]
            cs = r["classes_10nn"]["pauli_sparse_g1"]
            for idx_i, mid in enumerate(te_ids):
                mid = int(mid)
                mol_y[mid] = int(ys[idx_i])
                mol_g[mid] = int(gs[idx_i])
                mol_q_p[mid].append(float(qp[idx_i]))
                mol_q_s[mid].append(float(qs[idx_i]))
                mol_z_p[mid].append(float(zp[idx_i]))
                mol_z_s[mid].append(float(zs[idx_i]))
                mol_h_p[mid].append(1.0 if int(cp[idx_i]) == int(ys[idx_i]) else 0.0)
                mol_h_s[mid].append(1.0 if int(cs[idx_i]) == int(ys[idx_i]) else 0.0)
        mids = sorted(mol_y)
        m_g = np.array([mol_g[m] for m in mids], dtype=int)
        m_y = np.array([mol_y[m] for m in mids], dtype=int)
        m_qp = np.array([float(np.mean(mol_q_p[m])) for m in mids], dtype=np.float64)
        m_qs = np.array([float(np.mean(mol_q_s[m])) for m in mids], dtype=np.float64)
        m_zp = np.array([float(np.mean(mol_z_p[m])) for m in mids], dtype=np.float64)
        m_zs = np.array([float(np.mean(mol_z_s[m])) for m in mids], dtype=np.float64)
        # Draw-averaged macro recall contrast over intact historical groups
        m_hp = np.array([float(np.mean(mol_h_p[m])) for m in mids], dtype=np.float64)
        m_hs = np.array([float(np.mean(mol_h_s[m])) for m in mids], dtype=np.float64)
        present_a = sorted(set(int(c) for c in m_y))
        cls_cnt_a = {c: int(np.sum(m_y == c)) for c in present_a}
        mol_w_a = np.array([100.0 / (len(present_a) * cls_cnt_a[int(c)]) for c in m_y], dtype=np.float64)
        g_ids_a = sorted(set(int(x) for x in m_g))
        g_diff_a = np.array([float(np.sum(mol_w_a[m_g == gid] * (m_hp[m_g == gid] - m_hs[m_g == gid]))) for gid in g_ids_a], dtype=np.float64)
        g_diff_obs = float(np.sum(g_diff_a))
        tol_a = max(1e-12, 1e-12 * float(np.sum(np.abs(g_diff_a))))
        rng_fa = np.random.default_rng(_seed_from_tag("flip:PartA:dense_vs_sparse_r768"))
        signs_a = rng_fa.choice(np.array([-1.0, 1.0]), size=(FLIPS, len(g_ids_a)))
        p_a_r768 = float((1 + np.sum((signs_a @ g_diff_a) >= g_diff_obs - tol_a)) / (FLIPS + 1))
        # Component bootstrap for draw-averaged macro recall
        c_to_i = {c: i for i, c in enumerate(present_a)}
        g_to_i = {gid: i for i, gid in enumerate(g_ids_a)}
        g_cnt = np.zeros((len(g_ids_a), len(present_a)), dtype=np.float64)
        g_hp_m = np.zeros_like(g_cnt)
        g_hs_m = np.zeros_like(g_cnt)
        for i in range(len(mids)):
            gi, ci = g_to_i[int(m_g[i])], c_to_i[int(m_y[i])]
            g_cnt[gi, ci] += 1.0
            g_hp_m[gi, ci] += m_hp[i]
            g_hs_m[gi, ci] += m_hs[i]
        rng_ba = np.random.default_rng(_seed_from_tag("boot:PartA:dense_vs_sparse_r768"))
        b_idx_a = rng_ba.integers(0, len(g_ids_a), size=(BOOT, len(g_ids_a)))
        b_vals_a = np.empty(BOOT, dtype=np.float64)
        for b in range(BOOT):
            rows_b = b_idx_a[b]
            cnt_b = g_cnt[rows_b].sum(axis=0)
            msk_b = cnt_b > 0
            b_vals_a[b] = 100.0 * float(np.mean(g_hp_m[rows_b].sum(axis=0)[msk_b] / cnt_b[msk_b]) -
                                        np.mean(g_hs_m[rows_b].sum(axis=0)[msk_b] / cnt_b[msk_b]))
        ci_lo_a, ci_hi_a = np.quantile(b_vals_a, [0.025, 0.975])
        part_a_secondary["dense_vs_sparse_screened"] = dict(
            r768_10nn=dict(delta=g_diff_obs, ci_lo=float(ci_lo_a), ci_hi=float(ci_hi_a),
                           p_one_sided=p_a_r768, n_groups=int(len(g_ids_a)), n_molecules=int(len(mids))),
            qwen_top10=_retrieval_contrast(m_qp, m_qs, m_g, tag="PartA:dense_vs_sparse_qwen"),
            zeronn_top10=_retrieval_contrast(m_zp, m_zs, m_g, tag="PartA:dense_vs_sparse_zeronn"),
        )

    # === 6. Physics & Certification Diagnostics Summary ===
    def agg_phys(recs):
        ch = [r["diagnostics"]["charge"] for r in recs]
        lv = [r["diagnostics"]["living"] for r in recs]
        sk = [r["diagnostics"]["subkernel"] for r in recs]
        ode = [r["diagnostics"]["ode_check"] for r in recs if r["diagnostics"]["ode_check"] is not None]
        ref = [x["pilot_refine"] for x in lv if x["pilot_refine"] is not None]
        return dict(
            n_splits=len(recs),
            certified_live=int(sum(1 for x in lv if x["certified"])),
            certified_subkernel=int(sum(1 for x in sk if x["certified"])),
            total_bisections=int(sum(x["n_bisections"] for x in lv)),
            median_r_clr=float(np.median([x["r_clr"] for x in lv])),
            median_dF=float(np.median([x["dF_total"] for x in lv])),
            min_x_final=float(min(x["x_min"] for x in lv)),
            max_x_final=float(max(x["x_max"] for x in lv)),
            min_x_floor=float(min(x["x_floor"] for x in lv)),
            median_post_gain_disp=float(np.median([x["post_gain_bond_disp"] for x in lv])),
            median_rho_w_shadow=float(np.median([x["rho_w_shadow"] for x in lv])),
            median_rho_x_shadow=float(np.median([x["rho_x_shadow"] for x in lv])),
            median_neg_spec_mass=float(np.median([x["live_neg_spec_mass"] for x in lv])),
            median_pos_proj_disp=float(np.median([x["live_pos_proj_disp"] for x in lv])),
            median_probe_gram_disp=float(np.median([x["probe_gram_disp"] for x in lv])),
            max_abs_offdiag_G0=float(max(x["max_abs_offdiag"] for x in ch)),
            median_lam_max_over_gamma=float(np.median([x["lam_max_over_gamma"] for x in ch])),
            median_tr_G_over_n=float(np.median([x["tr_G_over_n"] for x in ch])),
            median_tr_G2_over_n=float(np.median([x["tr_G2_over_n"] for x in ch])),
            pilot_ode=ode[0] if ode else None,
            pilot_refine=ref[0] if ref else None,
        )

    physics_summary = dict(
        c1=agg_phys([c1_rec]),
        c2=agg_phys(c2_recs),
        c3=agg_phys(c3_recs),
        part_a=agg_phys(a_recs) if a_recs else None,
    )

    c3_spell_diag = dict(
        w128_mean_spell_adj_cos=float(np.mean([r["width_meta"]["w128"]["spell_adj_cos_mean"] for r in c3_recs])),
        w128_neg_count=int(sum(r["width_meta"]["w128"]["spell_adj_cos_neg_count"] for r in c3_recs)),
        w128_min_qwen_rank=int(min(r["width_meta"]["w128"]["qwen_target_rank"] for r in c3_recs)),
        w128_min_zeronn_rank=int(min(r["width_meta"]["w128"]["zeronn_target_rank"] for r in c3_recs)),
        w256_unavailable=c3_w256_unavail,
    )

    return dict(
        study="M3D-20",
        label="pauli01",
        custody=custody_meta,
        cohorts=cohort_meta,
        decisions=decisions,
        n_passed_holm4=int(sum(1 for d in decisions.values() if d["verdict"] == "PASS")),
        c1=dict(
            scores_10nn=c1_scores_10nn,
            scores_cos10nn=c1_scores_cos10nn,
            scores_linear=c1_scores_linear,
            secondary=c1_secondary,
        ),
        c2=dict(
            scores_10nn=c2_scores_10nn,
            scores_non_withdrawn=c2_scores_non_withdrawn,
            scores_non_withdrawn_linear=c2_scores_non_withdrawn_linear,
            scores_linear=c2_scores_linear,
            secondary=c2_secondary,
        ),
        c3=dict(
            scores=c3_scores,
            secondary=c3_secondary,
            diagnostics=c3_spell_diag,
        ),
        part_a_bridge=part_a_scores,
        part_a_secondary=part_a_secondary,
        physics=physics_summary,
    )
