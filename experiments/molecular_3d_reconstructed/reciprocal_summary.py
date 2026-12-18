"""M3D-18 summary, paired group bootstrap/sign-flip tests, interactions, and 4-way Holm decisions."""

import numpy as np

from .adapter import require
from .geometry_summary import DRAWS, POOLS, TARGETS, _retrieval
from .living3d_summary import ALPHA, BOOT_SEED, N_BOOT, N_PERM, PERM_SEED, holm_adjust, paired_stat
from .reciprocal_transfer import (ENV_EVOL_SUFFIXES, SCHUR_SENS_ARMS,
                                  STATIC_SHARED_ARMS, env_mandatory_comparators,
                                  env_static_arms)

DECISIONS = {
    "A1": ("available", "q_recip_live", env_mandatory_comparators("q")),
    "A2": ("zeronn", "q_recip_live", env_mandatory_comparators("q")),
    "B1": ("qwen", "p_recip_live", env_mandatory_comparators("p")),
    "B2": ("zeronn", "p_recip_live", env_mandatory_comparators("p")),
}

EXTRA_PAIRS = (
    # Within-modality & cross-arm diagnostics
    ("q_recip_live", "q_recip_frozrank_tieavg_k"),
    ("p_recip_live", "p_recip_frozrank_tieavg_k"),
    ("autonomous", "live_2d"),
    ("autonomous", "fixed_2d"),
    ("autonomous", "autonomous_frozen_k"),
    ("q_recip_live", "p_recip_live"),
    ("q_recip_frozen_k", "autonomous_frozen_k"),
    ("p_recip_frozen_k", "autonomous_frozen_k"),
    ("q_oneway_evolving", "q_oneway_clamped"),
    ("p_oneway_evolving", "p_oneway_clamped"),
    ("schur_q_recip_live_3d", "schur_q_recip_live_graph"),
    ("schur_p_recip_live_3d", "schur_p_recip_live_graph"),
    ("schur_q_recip_live_3d", "schur_autonomous_3d"),
    ("schur_p_recip_live_3d", "schur_autonomous_3d"),
    ("schur_autonomous_3d", "schur_autonomous_graph"),
    ("schur_live_2d_3d", "schur_live_2d_graph"),
)

REQUIRED_METHODS = (
    "live_2d",
    "fixed_2d",
    "autonomous",
    "autonomous_frozen_k",
    *(f"q_{s}" for s in ENV_EVOL_SUFFIXES),
    *(f"p_{s}" for s in ENV_EVOL_SUFFIXES),
    *STATIC_SHARED_ARMS,
    *env_static_arms("q"),
    *env_static_arms("p"),
    *SCHUR_SENS_ARMS,
)


def _aggregate_physics(records):
    """Aggregate reference-bath physics, capital certification, and mechanism diagnostics across splits."""
    out = dict(
        fits=len(records),
        max_zero_time_parity_err=max(r["diagnostics"]["zero_time_parity_err"] for r in records),
        min_full_e7c_eig=min(r["diagnostics"]["full_e7c_min_eig"] for r in records),
        auto_frozen_drift_med=float(np.median([r["diagnostics"]["auto_frozen_drift"] for r in records])),
    )
    for env in ("q", "p"):
        rows = [r["diagnostics"]["env"][env] for r in records]
        live = [row["recip_live"] for row in rows]
        def stats(vals):
            arr = np.asarray(vals, dtype=np.float64)
            return dict(min=float(arr.min()), median=float(np.median(arr)), max=float(arr.max()))

        e_out = dict(
            all_certified=all(d["certified"] for d in live),
            all_controls_certified=all(
                row[suffix]["certified"] for row in rows for suffix in ENV_EVOL_SUFFIXES
            ),
            total_bisections=int(sum(
                row[suffix]["bisections"] for row in rows for suffix in ENV_EVOL_SUFFIXES
            )),
            singletons=stats([row["env_meta"]["singletons"] for row in rows]),
            k_motion=stats([d["k_motion"] for d in live]),
            post_gain_res=stats([d["post_gain_res"] for d in live]),
            grow_frac=stats([d["grow_frac"] for d in live]),
            atten_half_frac=stats([d["atten_half_frac"] for d in live]),
            pr_u0=stats([d["pr_u0"] for d in live]),
            pr_u1=stats([d["pr_u1"] for d in live]),
            pr_ratio_u=stats([d["pr_ratio_u"] for d in live]),
            min_rank_u=int(min(d["rank_u"] for d in live)),
            min_dlow=stats([d["min_dlow"] for d in live]),
            dF_U=stats([d["dF_U"] for d in live]),
            dF_V=stats([d["dF_V"] for d in live]),
            dC_cross=stats([d["dC_cross"] for d in live]),
            dF_total=stats([d["dF_total"] for d in live]),
            work_u=stats([d["work_u"] for d in live]),
            work_v=stats([d["work_v"] for d in live]),
            gram_diff_live_vs_frozen_k=stats([row["gram_diff_live_vs_frozen_k"] for row in rows]),
            gram_diff_live_vs_frozrank_k=stats([row["gram_diff_live_vs_frozrank_k"] for row in rows]),
            tieavg_max_sq_disc=stats([row["tieavg_max_sq_disc"] for row in rows]),
        )
        for row in rows:
            if "refine_32v64" in row:
                e_out["pilot_refine_32v64"] = row["refine_32v64"]
        out[f"env_{env}"] = e_out
    return out


def summarize(meta, records):
    """Recompute every M3D-18 score, contrast, interaction, and Holm-4 decision from raw rows."""
    y, groups, folds, strict = (np.asarray(meta[k]) for k in ("labels", "groups", "folds", "strict"))
    require(all(v.shape == (1011,) for v in (y, groups, folds, strict))
            and set(folds) == set(range(5)) and strict.dtype.kind == "b" and strict.any(),
            "Bad cohort metadata")
    grid = {(f, d) for f in range(5) for d in range(DRAWS)}
    require(len(records) == len(grid) and {(r["fold"], r["draw"]) for r in records} == grid,
            "Incomplete 5x3 split grid")
    targets = {m: set(v) for m, v in records[0]["scores"].items()}
    methods = sorted(records[0]["classes"])
    require(set(REQUIRED_METHODS) <= set(methods)
            and set(REQUIRED_METHODS) <= set(targets)
            and "spelling" in targets
            and all(set(TARGETS) <= v for v in targets.values()),
            "Missing required method or target")

    counts = np.bincount(y)
    support = np.zeros(len(counts), dtype=int)
    shape = (DRAWS, len(y))
    ranks = {(m, t): np.full((3, *shape), np.nan) for m, ts in targets.items() for t in sorted(ts)}
    swaps = {key: np.zeros(len(counts)) for key in ranks}
    correct = {p: {m: np.full(shape, np.nan) for m in methods} for p in POOLS}

    for r in records:
        f, d = r["fold"], r["draw"]
        te, pool = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        seed = 20261214 + 5 * d + f
        tr = np.random.default_rng(seed).permutation(pool)[:768]
        require(r["seed"] == seed and len(tr) == 768 and r["train"] == tr.tolist()
                and r["test"] == te.tolist() and not np.intersect1d(groups[te], groups[pool]).size,
                "Split mismatch or group leakage")
        i, j = (te[x] for x in np.triu_indices(len(te), 1))
        keep = (y[i] == y[j]) & (groups[i] != groups[j])
        require(r["pairs"] == np.column_stack((i[keep], j[keep])).tolist(), "Pair mismatch")
        labels = y[i[keep]]
        if d == 0:
            support += np.bincount(labels, minlength=len(counts))
        require({m: set(v) for m, v in r["scores"].items()} == targets
                and sorted(r["classes"]) == methods, "Inconsistent split records")
        for key, (top1, top10, cosine) in ranks.items():
            m, t = key
            top1[d, te], top10[d, te], cosine[d, te], v = _retrieval(r["scores"][m][t], te, labels)
            swaps[key] += np.bincount(labels, weights=v, minlength=len(counts))
        for m, preds in r["classes"].items():
            require(set(preds) == set(POOLS), "Missing label pool")
            for p, size in POOLS.items():
                pred = np.asarray(preds[p])
                require(pred.shape == te.shape and np.isin(pred, y[tr[:size]]).all(),
                        f"Invalid class prediction for {m}/{p}")
                correct[p][m][d, te] = pred == y[te]

    valid = support > 0
    require(valid.any() and all(np.isfinite(x).all() for x in ranks.values())
            and all(np.isfinite(x).all() for hits in correct.values() for x in hits.values()),
            "Incomplete or nonfinite scores")

    scores = {m: {} for m in targets}
    for (m, t), (top1, top10, cos) in ranks.items():
        balanced = (swaps[m, t][valid] / (DRAWS * support[valid])).mean()
        scores[m][t] = dict(
            top1=float(top1.mean()),
            top10=float(top10.mean(0).mean()),
            cosine=float(cos.mean()),
            swaps=float(balanced),
            top10_draws=top10.mean(1).tolist(),
            strict_top10=float(top10[:, strict].mean()),
        )

    macro = 1.0 / counts[y]
    macro /= macro.sum()
    uniform = np.full(len(y), 1.0 / len(y))
    strict_w = strict.astype(np.float64) / float(strict.sum())
    classes = {m: {p: float(correct[p][m].mean(0) @ macro) for p in POOLS} for m in methods}

    group_ids, index = np.unique(groups, return_inverse=True)
    n_groups = len(group_ids)
    mult = np.random.default_rng(BOOT_SEED).multinomial(
        n_groups, np.full(n_groups, 1.0 / n_groups), size=N_BOOT).astype(float)
    flips = np.where(np.random.default_rng(PERM_SEED).integers(0, 2, size=(N_PERM, n_groups)) == 1,
                     1.0, -1.0)
    require(bool(np.all((mult @ np.bincount(index, weights=strict_w)) > 0.0)),
            "Degenerate strict bootstrap resample")

    def masked_stat(diff, wt):
        st = paired_stat(diff, wt, index, mult, flips)
        active = diff[:, wt > 0.0]
        st["wins"] = int((active > 0).sum())
        st["losses"] = int((active < 0).sum())
        st["ties"] = int((active == 0).sum())
        return st

    endpoint_hits = {
        "available": (correct["available"], macro),
        "fixed_labels": (correct["fixed_labels"], macro),
        "qwen": ({m: ranks[m, "qwen"][1] for m in targets}, uniform),
        "strict_qwen": ({m: ranks[m, "qwen"][1] for m in targets}, strict_w),
        "zeronn": ({m: ranks[m, "zeronn"][1] for m in targets}, uniform),
    }

    all_pairs = list(EXTRA_PAIRS)
    for _, primary, comps in DECISIONS.values():
        for comp in comps:
            pair = (primary, comp)
            if pair not in all_pairs:
                all_pairs.append(pair)

    contrasts = {}
    interactions = {}
    for ep, (hits_map, wt) in endpoint_hits.items():
        ep_out = {}
        for a, b in all_pairs:
            if a in hits_map and b in hits_map:
                ep_out[f"{a}_minus_{b}"] = masked_stat(hits_map[a] - hits_map[b], wt)
        contrasts[ep] = ep_out
        interactions[ep] = dict(
            q_plasticity_x_reciprocity=masked_stat(
                (hits_map["q_recip_live"] - hits_map["q_recip_frozen_k"])
                - (hits_map["autonomous"] - hits_map["autonomous_frozen_k"]), wt
            ),
            p_plasticity_x_reciprocity=masked_stat(
                (hits_map["p_recip_live"] - hits_map["p_recip_frozen_k"])
                - (hits_map["autonomous"] - hits_map["autonomous_frozen_k"]), wt
            ),
            q_spatial_x_reciprocity=masked_stat(
                (hits_map["schur_q_recip_live_3d"] - hits_map["schur_autonomous_3d"])
                - (hits_map["schur_q_recip_live_graph"] - hits_map["schur_autonomous_graph"]), wt
            ),
            p_spatial_x_reciprocity=masked_stat(
                (hits_map["schur_p_recip_live_3d"] - hits_map["schur_autonomous_3d"])
                - (hits_map["schur_p_recip_live_graph"] - hits_map["schur_autonomous_graph"]), wt
            ),
        )

    raw_p = {}
    dec_meta = {}
    for dec_id, (ep, primary, comps) in DECISIONS.items():
        comp_stats = {c: contrasts[ep][f"{primary}_minus_{c}"] for c in comps}
        p_comp = max(v["p_1sided"] for v in comp_stats.values())
        min_delta = min(v["delta"] for v in comp_stats.values())
        min_ci_lo = min(v["interval"][0] for v in comp_stats.values())
        raw_p[dec_id] = p_comp
        dec_meta[dec_id] = dict(
            endpoint=ep,
            primary=primary,
            comparators=list(comps),
            min_delta=float(min_delta),
            min_ci_lo=float(min_ci_lo),
            p_raw=float(p_comp),
            worst_delta_comp=min(comp_stats, key=lambda c: comp_stats[c]["delta"]),
            worst_p_comp=max(comp_stats, key=lambda c: comp_stats[c]["p_1sided"]),
            components={c: dict(delta=v["delta"], interval=v["interval"], p_1sided=v["p_1sided"])
                        for c, v in comp_stats.items()},
        )

    p_holm = holm_adjust(raw_p)
    decisions = {}
    for dec_id, info in dec_meta.items():
        passed = (info["min_delta"] > 0.0 and info["min_ci_lo"] > 0.0 and p_holm[dec_id] < ALPHA)
        decisions[dec_id] = dict(**info, p_holm4=p_holm[dec_id],
                                 verdict="PASS" if passed else "HONEST NULL")

    return dict(
        tier="PRELIMINARY / EXPLORATORY",
        molecules=len(y),
        groups=n_groups,
        class_count=len(counts),
        strict_molecules=int(strict.sum()),
        pairs=int(support.sum()),
        pair_classes=int(valid.sum()),
        pairs_per_class=support.tolist(),
        physics=_aggregate_physics(records),
        scores=scores,
        classes=classes,
        contrasts=contrasts,
        interactions=interactions,
        decisions=decisions,
    )
