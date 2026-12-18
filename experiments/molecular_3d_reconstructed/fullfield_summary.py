"""M3D-19 Summary. Independent paired inference for Part A, B1, B2 and 4-gate Part-B Holm decisions."""

import numpy as np

from .adapter import require
from .fullfield_cohort import DRAWS, FOLDS, N_B2_REFS
from .fullfield_transfer import ALL_ARMS_A, ALL_ARMS_B1, ALL_ARMS_B2
from .geometry_summary import POOLS, _retrieval
from .living3d_summary import ALPHA, N_BOOT, N_PERM, holm_adjust, paired_stat
from .reciprocal_transfer import RIDGE_GRID

# Independent predeclared cohort inference seed streams (FULLFIELD_PROTOCOL.md §5.2)
SEEDS = {
    "A": (20261215, 20261217),
    "B1": (20261219, 20261221),
    "B2": (20261223, 20261225),
}

G3_COMPARATORS = (
    *(f"static_kridge_full_{tag}" for tag, _ in RIDGE_GRID),
    *(f"static_ridge_bath_{tag}" for tag, _ in RIDGE_GRID),
)

# Four preregistered primary confirmatory decisions (strictly on Part B, Holm-4 family)
PRIMARY_DECISIONS = {
    "G1": ("B1", "available", "full_centered_equilibrium", ("sparse_fixed_2d", "full_degree_fixed")),
    "G2": ("B1", "available", "full_coherence_live",
           ("full_coherence_frozen", "full_coherence_gain", "full_coherence_rank0", "full_coherence_frozrank")),
    "G3": ("B2", "qwen", "full_coherence_live", G3_COMPARATORS),
    "G4": ("B2", "qwen", "sparse_d1_3d", ("sparse_live_2d", "sparse_d1_graph", "sparse_d1_sham")),
}

SECONDARY_PAIRS_COMMON = (
    ("full_centered_equilibrium", "sparse_fixed_2d"),
    ("full_centered_equilibrium", "full_degree_fixed"),
    ("full_degree_fixed", "sparse_fixed_2d"),
    ("full_centered_equilibrium", "sparse_live_2d"),
    ("full_coherence_live", "full_centered_equilibrium"),
    ("full_coherence_live", "full_coherence_frozen"),
    ("full_coherence_live", "full_coherence_gain"),
    ("full_coherence_live", "full_coherence_rank0"),
    ("full_coherence_live", "full_coherence_frozrank"),
    ("full_coherence_live", "full_coherence_frozrank_tieavg"),
    ("full_coherence_live", "sparse_live_2d"),
    ("full_coherence_live", "sparse_autonomous"),
    ("sparse_autonomous", "sparse_autonomous_frozen_k"),
    ("sparse_autonomous", "sparse_live_2d"),
    ("sparse_d1_3d", "sparse_live_2d"),
    ("sparse_d1_3d", "sparse_d1_graph"),
    ("sparse_d1_3d", "sparse_d1_sham"),
    ("full_d1_3d", "full_coherence_live"),
    ("full_d1_3d", "full_d1_graph"),
    ("full_d1_3d", "full_d1_sham"),
    ("full_d1_3d", "sparse_d1_3d"),
    ("full_coherence_live", "static_nw_full"),
    ("full_coherence_live", "static_profile_full"),
    *((("full_coherence_live", f"static_kridge_full_{tag}") for tag, _ in RIDGE_GRID)),
    *((("full_coherence_live", f"static_ridge_bath_{tag}") for tag, _ in RIDGE_GRID)),
)


def _group_resamplers(groups, cohort_key):
    """Build deterministic common group bootstrap & sign-flip matrices for one cohort."""
    boot_seed, perm_seed = SEEDS[cohort_key]
    _, index = np.unique(groups, return_inverse=True)
    n_groups = int(index.max()) + 1
    rng_b = np.random.default_rng(boot_seed)
    mult = rng_b.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=N_BOOT).astype(np.float64)
    rng_p = np.random.default_rng(perm_seed)
    flips = rng_p.choice(np.array([-1.0, 1.0]), size=(N_PERM, n_groups))
    return index, n_groups, mult, flips


def _masked_paired_stat(diff_draws, weights, mask, index, mult, flips):
    """Exact paired bootstrap & sign-flip inference restricted to a boolean subset mask."""
    mask = np.asarray(mask, dtype=bool)
    require(mask.any(), "Empty subset mask in _masked_paired_stat")
    sub_w = np.where(mask, weights, 0.0)
    sub_w = sub_w / sub_w.sum()
    delta = diff_draws.mean(axis=0)
    g_val = np.bincount(index, weights=sub_w * delta, minlength=mult.shape[1])
    g_wt = np.bincount(index, weights=sub_w, minlength=mult.shape[1])
    obs = float(g_val.sum())
    denom = mult @ g_wt
    require(np.all(denom > 0.0), "Degenerate bootstrap denominator on subset")
    spread = (mult @ g_val) / denom
    ci = np.quantile(spread, [0.025, 0.975]).tolist()
    perm_vals = flips @ g_val
    p_one = float((1 + int(np.sum(perm_vals >= obs - 1e-15))) / (1 + len(flips)))
    sub_diff = diff_draws[:, mask]
    return dict(
        delta=obs,
        interval=ci,
        p_1sided=p_one,
        draws=(diff_draws @ sub_w).tolist(),
        wins=int((sub_diff > 0).sum()),
        losses=int((sub_diff < 0).sum()),
        ties=int((sub_diff == 0).sum()),
    )


def _aggregate_dense_physics(records):
    """Aggregate outcome-blind dense equilibrium, living CLR, certification & bond diagnostics."""
    def stats(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return dict(min=float(arr.min()), median=float(np.median(arr)), max=float(arr.max()))

    diags = [r["diagnostics"] for r in records]
    eqs = [d["eq_meta"] for d in diags]
    bonds = [d["bond"] for d in diags]
    out = dict(
        fits=len(records),
        all_live_certified=all(d["live_certified"] for d in diags),
        all_froz_certified=all(d["froz_certified"] for d in diags),
        all_sparse_auto_certified=all(d["sparse_auto_certified"] for d in diags),
        all_x_above_exp_floor=all(b["x_above_exp_floor"] for b in bonds),
        total_live_bisections=int(sum(d["live_bisections"] for d in diags)),
        total_froz_bisections=int(sum(d["froz_bisections"] for d in diags)),
        n_mesh_synced=int(sum(1 for d in diags if d["mesh_synced"])),
        eq_converged_count=int(sum(1 for e in eqs if e["converged"])),
        eq_stop_reasons={s: sum(1 for e in eqs if e["stop_reason"] == s)
                         for s in sorted({e["stop_reason"] for e in eqs})},
        eq_final_rel_grad=stats([e["final_rel_grad"] for e in eqs]),
        eq_scale=stats([e["scale"] for e in eqs]),
        eq_pos_spec_pr=stats([e["pos_spec_pr"] for e in eqs]),
        eq_n_pos_evals=stats([e["n_pos_evals"] for e in eqs]),
        eq_n_neg_evals=stats([e["n_neg_evals"] for e in eqs]),
        eq_pr_raw=stats([e["pr_raw"] for e in eqs]),
        eq_pr_centered=stats([e["pr_centered"] for e in eqs]),
        eq_u_mean_sq=stats([e["u_mean_sq"] for e in eqs]),
        live_min_D_lower=stats([d["live_min_D_lower"] for d in diags]),
        live_dF_total=stats([d["live_dF_total"] for d in diags]),
        froz_dF_total=stats([d["froz_dF_total"] for d in diags]),
        live_pr_raw=stats([d["live_pr_raw"] for d in diags]),
        live_pr_centered=stats([d["live_pr_centered"] for d in diags]),
        live_u_mean_sq=stats([d["live_u_mean_sq"] for d in diags]),
        tieavg_max_sq_disc=stats([d["tieavg_max_sq_disc"] for d in diags]),
        bond={k: stats([b[k] for b in bonds])
              for k in ("x_min", "x_max", "rel_bond_disp", "post_gain_bond_disp",
                        "frac_grow", "frac_lt_half", "frac_above_stat",
                        "eff_deg_init", "eff_deg_final",
                        "share_top25_init", "share_top25_final",
                        "share_26_100_init", "share_26_100_final",
                        "share_101p_init", "share_101p_final",
                        "top25_retention", "centered_gram_disp", "insertion_gram_disp",
                        "live_vs_shadow_spearman", "live_vs_shadow_rel_disp")},
        ctrl_centered_frob_ratios={
            k: stats([d["ctrl_centered_frob_ratios"][k] for d in diags])
            for k in ("frozen", "gain", "rank0", "frozrank", "tieavg")
        },
        ctrl_ext_work={
            k: {
                sub: stats([d["ctrl_ext_work"][k][sub] for d in diags])
                for sub in ("align", "maint_delta", "net_F")
            }
            for k in ("gain", "rank0", "frozrank", "tieavg")
        },
    )
    if diags[0]["diag0_meta"] is not None:
        d0s = [d["diag0_meta"] for d in diags]
        out["diag0_eq"] = dict(
            pos_spec_pr=stats([x["pos_spec_pr"] for x in d0s]),
            n_pos_evals=stats([x["n_pos_evals"] for x in d0s]),
            n_neg_evals=stats([x["n_neg_evals"] for x in d0s]),
            pr_raw=stats([x["pr_raw"] for x in d0s]),
            pr_centered=stats([x["pr_centered"] for x in d0s]),
        )
    for d in diags:
        if d["pilot_refine"] is not None:
            out["pilot_refine_32v64"] = d["pilot_refine"]
    return out


def _score_retrieval_cell(cell, te_len, labels=None):
    ahead = np.asarray(cell["ahead"], dtype=np.float64)
    tied = np.asarray(cell["tied"], dtype=np.float64)
    cos = np.asarray(cell["cos"], dtype=np.float64)
    require(ahead.shape == (te_len,) and tied.shape == (te_len,) and cos.shape == (te_len,)
            and np.isfinite(ahead).all() and np.isfinite(tied).all() and np.isfinite(cos).all()
            and np.all((ahead >= 0) & (tied >= 1) & (ahead + tied <= te_len)),
            "Invalid retrieval cell")
    top1 = np.clip((1.0 - ahead) / tied, 0.0, 1.0)
    top10 = np.clip((10.0 - ahead) / tied, 0.0, 1.0)
    swaps = None
    if labels is not None and len(labels) > 0:
        digits = np.frombuffer(cell["swaps"].encode("ascii"), dtype=np.uint8)
        require(digits.shape == labels.shape and np.all((digits >= 48) & (digits <= 50)), "Invalid swaps")
        swaps = (digits - 48.0) / 2.0
    return top1, top10, cos, swaps


def summarize_part_a(meta, records):
    """Exact summary & paired contrasts for Part A (1,011 FDA mechanistic bridge)."""
    y, groups, folds, strict = (np.asarray(meta[k]) for k in ("labels", "groups", "folds", "strict"))
    n = len(y)
    require(n == 1011 and set(folds.tolist()) == set(range(FOLDS)), "Bad Part-A metadata")
    grid = {(f, d) for f in range(FOLDS) for d in range(DRAWS)}
    require(len(records) == 15 and {(r["fold"], r["draw"]) for r in records} == grid, "Incomplete Part-A splits")

    methods_cls = sorted(records[0]["classes"])
    methods_scr = sorted(records[0]["scores"])
    require(set(ALL_ARMS_A) <= set(methods_cls) and set(ALL_ARMS_A) <= set(methods_scr) and "spelling" in methods_scr,
            "Missing Part-A required arms")

    counts = np.bincount(y)
    w_cls = 1.0 / (len(counts) * counts[y])
    w_uni = np.full(n, 1.0 / n, dtype=np.float64)
    support = np.zeros(len(counts), dtype=int)
    correct = {p: {m: np.full((DRAWS, n), np.nan) for m in methods_cls} for p in POOLS}
    top1 = {(m, t): np.full((DRAWS, n), np.nan) for m in methods_scr for t in ("qwen", "zeronn")}
    top10 = {(m, t): np.full((DRAWS, n), np.nan) for m in methods_scr for t in ("qwen", "zeronn")}
    cos = {(m, t): np.full((DRAWS, n), np.nan) for m in methods_scr for t in ("qwen", "zeronn")}
    swaps = {(m, t): np.zeros(len(counts)) for m in methods_scr for t in ("qwen", "zeronn")}

    for r in records:
        f, d = r["fold"], r["draw"]
        te, pool = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        seed = 20261214 + 5 * d + f
        tr = np.random.default_rng(seed).permutation(pool)[:768]
        require(r["seed"] == seed and r["train"] == tr.tolist() and r["test"] == te.tolist(), "Part-A split mismatch")
        i_p, j_p = (te[x] for x in np.triu_indices(len(te), 1))
        keep = (y[i_p] == y[j_p]) & (groups[i_p] != groups[j_p])
        labels_p = y[i_p[keep]]
        if d == 0:
            support += np.bincount(labels_p, minlength=len(counts))
        for m in methods_cls:
            for p, sz in POOLS.items():
                pred = np.asarray(r["classes"][m][p])
                require(pred.shape == te.shape and np.isin(pred, y[tr[:sz]]).all(), f"Bad Part-A class pred {m}/{p}")
                correct[p][m][d, te] = (pred == y[te]).astype(np.float64)
        for m in methods_scr:
            for t in ("qwen", "zeronn"):
                t1, t10, cs, sw = _score_retrieval_cell(r["scores"][m][t], len(te), labels_p)
                top1[(m, t)][d, te] = t1
                top10[(m, t)][d, te] = t10
                cos[(m, t)][d, te] = cs
                swaps[(m, t)] += np.bincount(labels_p, weights=sw, minlength=len(counts))

    valid = support > 0
    index, n_groups, mult, flips = _group_resamplers(groups, "A")

    class_scores = {
        p: {m: dict(mean=float(correct[p][m].mean(axis=0) @ w_cls),
                    draws=(correct[p][m] @ w_cls).tolist())
            for m in methods_cls}
        for p in POOLS
    }
    retrieval_scores = {}
    for m in methods_scr:
        retrieval_scores[m] = {}
        for t in ("qwen", "zeronn"):
            retrieval_scores[m][t] = dict(
                top1=float(top1[(m, t)].mean()),
                top10=float(top10[(m, t)].mean()),
                top10_draws=(top10[(m, t)] @ w_uni).tolist(),
                cosine=float(cos[(m, t)].mean()),
                swaps=float(np.mean(swaps[(m, t)][valid] / (DRAWS * support[valid]))),
            )
            if t == "qwen":
                w_st = np.where(strict, 1.0, 0.0)
                w_st /= w_st.sum()
                retrieval_scores[m]["strict_qwen"] = dict(
                    top10=float(top10[(m, "qwen")].mean(axis=0) @ w_st),
                    top10_draws=(top10[(m, "qwen")] @ w_st).tolist(),
                )

    part_a_pairs = (*SECONDARY_PAIRS_COMMON, ("full_centered_equilibrium", "full_centered_diag0_eq"),
                    ("full_coherence_live", "static_kridge_b_g001"))
    contrasts = dict(available={}, fixed_labels={}, qwen={}, strict_qwen={}, zeronn={})
    for a, b in part_a_pairs:
        key = f"{a}_minus_{b}"
        contrasts["available"][key] = paired_stat(correct["available"][a] - correct["available"][b],
                                                  w_cls, index, mult, flips)
        contrasts["fixed_labels"][key] = paired_stat(correct["fixed_labels"][a] - correct["fixed_labels"][b],
                                                     w_cls, index, mult, flips)
        contrasts["qwen"][key] = paired_stat(top10[(a, "qwen")] - top10[(b, "qwen")], w_uni, index, mult, flips)
        contrasts["strict_qwen"][key] = _masked_paired_stat(
            top10[(a, "qwen")] - top10[(b, "qwen")], w_uni, strict, index, mult, flips
        )
        contrasts["zeronn"][key] = paired_stat(top10[(a, "zeronn")] - top10[(b, "zeronn")], w_uni, index, mult, flips)

    # Dense x 3D interaction on Part A
    interactions = {}
    for ep, mat_fn in (
        ("available", lambda m: correct["available"][m]),
        ("qwen", lambda m: top10[(m, "qwen")]),
        ("zeronn", lambda m: top10[(m, "zeronn")]),
    ):
        wt = w_cls if ep == "available" else w_uni
        diff = (mat_fn("full_d1_3d") - mat_fn("full_d1_graph")) - (mat_fn("sparse_d1_3d") - mat_fn("sparse_d1_graph"))
        interactions[f"dense_x_3d_{ep}"] = paired_stat(diff, wt, index, mult, flips)

    return dict(
        cohort="A",
        tier="PRELIMINARY / EXPLORATORY",
        n=n,
        n_groups=n_groups,
        n_strict=int(strict.sum()),
        physics=_aggregate_dense_physics(records),
        classes=class_scores,
        retrieval=retrieval_scores,
        contrasts=contrasts,
        interactions=interactions,
    )


def summarize_part_b1(cohort, records):
    """Exact summary, paired contrasts & primary gate inputs for Part B1 (fresh ChEMBL ATC-2)."""
    y = np.asarray(cohort["labels"], dtype=int)
    groups = np.asarray(cohort["groups"], dtype=int)
    folds = np.asarray(cohort["folds"], dtype=int)
    n = len(y)
    n_cls = len(cohort["classes"])
    grid = {(f, d) for f in range(FOLDS) for d in range(DRAWS)}
    require(len(records) == 15 and {(r["fold"], r["draw"]) for r in records} == grid, "Incomplete B1 splits")

    methods_cls = sorted(records[0]["classes"])
    require(set(ALL_ARMS_B1) <= set(methods_cls), "Missing B1 required arms")

    counts = np.bincount(y, minlength=n_cls)
    w_cls = 1.0 / (n_cls * counts[y])
    correct = {m: np.full((DRAWS, n), np.nan) for m in methods_cls}
    vote_frac = {m: np.full((DRAWS, n), np.nan) for m in records[0]["secondary"]}

    for r in records:
        f, d = r["fold"], r["draw"]
        te, pool = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        seed = 20261214 + 5 * d + f
        tr = np.random.default_rng(seed).permutation(pool)
        require(r["seed"] == seed and r["train"] == tr.tolist() and r["test"] == te.tolist()
                and not np.intersect1d(groups[te], groups[tr]).size, "B1 split mismatch or leakage")
        for m in methods_cls:
            pred = np.asarray(r["classes"][m]["available"])
            require(pred.shape == te.shape and np.isin(pred, y[tr]).all(), f"Bad B1 class pred {m}")
            correct[m][d, te] = (pred == y[te]).astype(np.float64)
        for m, vf in vote_frac.items():
            vals = np.asarray(r["secondary"][m]["true_vote_frac"], dtype=np.float64)
            require(vals.shape == te.shape and np.isfinite(vals).all(), f"Bad B1 vote_frac {m}")
            vf[d, te] = vals

    require(all(np.isfinite(x).all() for x in correct.values()), "Nonfinite B1 scores")
    index, n_groups, mult, flips = _group_resamplers(groups, "B1")

    class_scores = {
        m: dict(
            mean=float(correct[m].mean(axis=0) @ w_cls),
            draws=(correct[m] @ w_cls).tolist(),
            per_class={cohort["classes"][c]: float(correct[m][:, y == c].mean()) for c in range(n_cls)},
        )
        for m in methods_cls
    }
    vote_scores = {
        m: float(vote_frac[m].mean(axis=0) @ w_cls)
        for m in sorted(vote_frac)
    }
    contrasts = {}
    for a, b in SECONDARY_PAIRS_COMMON:
        contrasts[f"{a}_minus_{b}"] = paired_stat(correct[a] - correct[b], w_cls, index, mult, flips)

    diff_int = (correct["full_d1_3d"] - correct["full_d1_graph"]) - (correct["sparse_d1_3d"] - correct["sparse_d1_graph"])
    interactions = dict(dense_x_3d_available=paired_stat(diff_int, w_cls, index, mult, flips))

    # Effective sample size diagnostics (independent-weighted and conservative within-group)
    n_eff_indep = float(1.0 / np.sum(w_cls ** 2))
    g_wt = np.bincount(index, weights=w_cls)
    n_eff_group = float(1.0 / np.sum(g_wt ** 2))

    return dict(
        cohort="B1",
        n=n,
        n_classes=n_cls,
        n_groups=n_groups,
        n_eff_indep=n_eff_indep,
        n_eff_group=n_eff_group,
        split_digest=cohort["split_digest"],
        physics=_aggregate_dense_physics(records),
        classes=dict(available=class_scores),
        secondary=dict(
            true_vote_frac=vote_scores,
            balanced_swaps_status="non_estimable_pharmacology_only",
            note="Same-class swap statistics require distinct continuous identity targets and are "
                 "non-estimable on pharmacology-only B1; macro true-class 10-NN vote fraction and "
                 "per-class recall are reported instead.",
        ),
        contrasts=dict(available=contrasts),
        interactions=interactions,
    ), correct, w_cls, index, mult, flips


def summarize_part_b2(cohort, records):
    """Exact summary, paired contrasts & primary gate inputs for Part B2 (fresh Qwen2.5-7B & ZeroNN)."""
    groups = np.asarray(cohort["groups"], dtype=int)
    folds = np.asarray(cohort["folds"], dtype=int)
    strict = np.asarray(cohort["strict_mask"], dtype=bool)
    gen_strict = np.asarray(cohort["gen_strict_mask"], dtype=bool)
    n = len(groups)
    grid = {(f, d) for f in range(FOLDS) for d in range(DRAWS)}
    require(len(records) == 15 and {(r["fold"], r["draw"]) for r in records} == grid, "Incomplete B2 splits")

    methods = sorted(records[0]["scores"])
    require(set(ALL_ARMS_B2) <= set(methods) and "spelling" in methods, "Missing B2 required arms")

    w_uni = np.full(n, 1.0 / n, dtype=np.float64)
    tkeys = ("qwen", "qwen_spell", "zeronn")
    top1 = {(m, t): np.full((DRAWS, n), np.nan) for m in methods for t in tkeys}
    top10 = {(m, t): np.full((DRAWS, n), np.nan) for m in methods for t in tkeys}
    cos = {(m, t): np.full((DRAWS, n), np.nan) for m in methods for t in tkeys}

    for r in records:
        f, d = r["fold"], r["draw"]
        te, pool = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        seed = 20261214 + 5 * d + f
        tr = np.random.default_rng(seed).permutation(pool)[:N_B2_REFS]
        require(r["seed"] == seed and r["train"] == tr.tolist() and r["test"] == te.tolist()
                and not np.intersect1d(groups[te], groups[tr]).size, "B2 split mismatch or leakage")
        for m in methods:
            for t in tkeys:
                t1, t10, cs, _ = _score_retrieval_cell(r["scores"][m][t], len(te))
                top1[(m, t)][d, te] = t1
                top10[(m, t)][d, te] = t10
                cos[(m, t)][d, te] = cs

    require(all(np.isfinite(x).all() for x in top10.values()), "Nonfinite B2 scores")
    index, n_groups, mult, flips = _group_resamplers(groups, "B2")

    w_st = np.where(strict, 1.0, 0.0)
    w_st /= w_st.sum()
    w_gs = np.where(gen_strict, 1.0, 0.0)
    w_gs /= w_gs.sum()

    retrieval = {}
    for m in methods:
        retrieval[m] = dict(
            qwen=dict(
                top1=float(top1[(m, "qwen")].mean()),
                top10=float(top10[(m, "qwen")].mean()),
                top10_draws=(top10[(m, "qwen")] @ w_uni).tolist(),
                cosine=float(cos[(m, "qwen")].mean()),
            ),
            strict_qwen=dict(
                top1=float(top1[(m, "qwen")].mean(axis=0) @ w_st),
                top10=float(top10[(m, "qwen")].mean(axis=0) @ w_st),
                top10_draws=(top10[(m, "qwen")] @ w_st).tolist(),
                cosine=float(cos[(m, "qwen")].mean(axis=0) @ w_st),
            ),
            strict_spell_qwen=dict(
                top1=float(top1[(m, "qwen_spell")].mean(axis=0) @ w_st),
                top10=float(top10[(m, "qwen_spell")].mean(axis=0) @ w_st),
                top10_draws=(top10[(m, "qwen_spell")] @ w_st).tolist(),
                cosine=float(cos[(m, "qwen_spell")].mean(axis=0) @ w_st),
            ),
            gen_strict_qwen=dict(
                top10=float(top10[(m, "qwen")].mean(axis=0) @ w_gs),
            ),
            zeronn=dict(
                top1=float(top1[(m, "zeronn")].mean()),
                top10=float(top10[(m, "zeronn")].mean()),
                top10_draws=(top10[(m, "zeronn")] @ w_uni).tolist(),
                cosine=float(cos[(m, "zeronn")].mean()),
            ),
        )

    contrasts = dict(qwen={}, strict_qwen={}, strict_spell_qwen={}, zeronn={})
    for a, b in SECONDARY_PAIRS_COMMON:
        key = f"{a}_minus_{b}"
        contrasts["qwen"][key] = paired_stat(top10[(a, "qwen")] - top10[(b, "qwen")], w_uni, index, mult, flips)
        contrasts["strict_qwen"][key] = _masked_paired_stat(
            top10[(a, "qwen")] - top10[(b, "qwen")], w_uni, strict, index, mult, flips
        )
        contrasts["strict_spell_qwen"][key] = _masked_paired_stat(
            top10[(a, "qwen_spell")] - top10[(b, "qwen_spell")], w_uni, strict, index, mult, flips
        )
        contrasts["zeronn"][key] = paired_stat(top10[(a, "zeronn")] - top10[(b, "zeronn")], w_uni, index, mult, flips)

    interactions = {}
    for ep, tkey, mask in (
        ("qwen", "qwen", None),
        ("strict_qwen", "qwen", strict),
        ("strict_spell_qwen", "qwen_spell", strict),
        ("zeronn", "zeronn", None),
    ):
        diff = ((top10[("full_d1_3d", tkey)] - top10[("full_d1_graph", tkey)]) -
                (top10[("sparse_d1_3d", tkey)] - top10[("sparse_d1_graph", tkey)]))
        if mask is None:
            interactions[f"dense_x_3d_{ep}"] = paired_stat(diff, w_uni, index, mult, flips)
        else:
            interactions[f"dense_x_3d_{ep}"] = _masked_paired_stat(diff, w_uni, mask, index, mult, flips)

    return dict(
        cohort="B2",
        n=n,
        n_groups=n_groups,
        n_strict_stem=int(strict.sum()),
        n_strict_gen_stem=int(gen_strict.sum()),
        split_digest=cohort["split_digest"],
        physics=_aggregate_dense_physics(records),
        retrieval=retrieval,
        contrasts=contrasts,
        interactions=interactions,
    ), top10, w_uni, index, mult, flips


def summarize_all(meta_a, records_a, cohort_b1, records_b1, cohort_b2, records_b2):
    """Build complete M3D-19 summary across Part A, B1, B2 and evaluate Holm-4 Part-B decisions."""
    sum_a = summarize_part_a(meta_a, records_a)
    sum_b1, corr_b1, w_b1, idx_b1, mult_b1, flips_b1 = summarize_part_b1(cohort_b1, records_b1)
    sum_b2, top10_b2, w_b2, idx_b2, mult_b2, flips_b2 = summarize_part_b2(cohort_b2, records_b2)

    raw_p = {}
    comp_map = {}
    for gate, (coh, ep, prim, comparators) in PRIMARY_DECISIONS.items():
        comps = {}
        for comp in comparators:
            if coh == "B1":
                st = paired_stat(corr_b1[prim] - corr_b1[comp], w_b1, idx_b1, mult_b1, flips_b1)
            else:
                st = paired_stat(top10_b2[(prim, ep)] - top10_b2[(comp, ep)], w_b2, idx_b2, mult_b2, flips_b2)
            comps[comp] = st
        comp_map[gate] = comps
        raw_p[gate] = max(v["p_1sided"] for v in comps.values())

    holm_p = holm_adjust(raw_p)
    decisions = {}
    for gate, (coh, ep, prim, comparators) in PRIMARY_DECISIONS.items():
        comps = comp_map[gate]
        min_delta = min(v["delta"] for v in comps.values())
        min_ci_lo = min(v["interval"][0] for v in comps.values())
        passed = bool((min_delta > 0.0) and (min_ci_lo > 0.0) and (holm_p[gate] < ALPHA))
        decisions[gate] = dict(
            cohort=coh,
            endpoint=ep,
            primary=prim,
            comparators=list(comparators),
            min_delta=float(min_delta),
            min_ci_lo=float(min_ci_lo),
            p_raw=float(raw_p[gate]),
            p_holm4=float(holm_p[gate]),
            verdict="PASS" if passed else "HONEST NULL",
            components=comps,
        )

    return dict(
        experiment="M3D-19",
        decisions=decisions,
        part_b1=sum_b1,
        part_b2=sum_b2,
        part_a=sum_a,
    )
