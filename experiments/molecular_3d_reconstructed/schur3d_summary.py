"""M3D-17 summary, paired group bootstrap/sign-flip tests, and 4-way Holm decisions."""

import numpy as np

from .adapter import require
from .geometry_summary import DRAWS, POOLS, TARGETS, _diagnostics, _retrieval
from .living3d_summary import ALPHA, BOOT_SEED, N_BOOT, N_PERM, PERM_SEED, holm_adjust, paired_stat
from .schur3d_transfer import ONLY_ARMS, SCHUR_ARMS

GATE_A_COMPARATORS = ("live_2d", "schur_safe_graph", "schur_safe_sham")
GATE_B_COMPARATORS = (
    "live_2d",
    "schur_safe_3d",
    "schur_coh_static_3d",
    "schur_coh_frozen_3d",
    "schur_coh_gain_3d",
    "schur_coh_mean_3d",
    "schur_coh_frozrank_3d",
    "schur_coh_live_graph",
)

DECISIONS = {
    "A1": ("available", "schur_safe_3d", GATE_A_COMPARATORS),
    "A2": ("qwen", "schur_safe_3d", GATE_A_COMPARATORS),
    "B1": ("available", "schur_coh_live_3d", GATE_B_COMPARATORS),
    "B2": ("qwen", "schur_coh_live_3d", GATE_B_COMPARATORS),
}

EXTRA_PAIRS = (
    ("schur_legacy_3d", "live_2d"),
    ("schur_legacy_3d", "schur_legacy_graph"),
    ("schur_legacy_3d", "schur_safe_3d"),
    ("schur_safe_graph", "live_2d"),
    ("schur_safe_graph", "schur_safe_sham"),
    ("schur_safe_3d", "schur_linear_3d"),
    ("schur_safe_graph", "schur_linear_graph"),
    ("schur_linear_3d", "schur_linear_graph"),
    ("schur_linear_3d", "live_2d"),
    ("schur_d1_3d", "schur_d1_graph"),
    ("schur_d1_3d", "live_2d"),
    ("schur_d2_3d", "schur_d2_graph"),
    ("schur_d2_3d", "live_2d"),
    ("schur_safe_3d", "schur_d1_3d"),
    ("schur_safe_3d", "schur_d2_3d"),
    ("schur_coh_frozen_3d", "schur_coh_static_3d"),
    ("schur_coh_frozen_3d", "schur_safe_3d"),
    ("schur_coh_mean_3d", "schur_safe_3d"),
    ("schur_coh_frozrank_3d", "schur_coh_frozen_3d"),
    ("schur_coh_live_graph", "schur_safe_graph"),
    ("schur_yukawa_live_3d", "live_2d"),
    ("schur_yukawa_live_3d", "schur_safe_3d"),
    ("schur_yukawa_live_3d", "schur_yukawa_frozen_3d"),
    ("schur_yukawa_live_3d", "schur_yukawa_gain_3d"),
    ("schur_yukawa_live_3d", "schur_yukawa_live_graph"),
    ("schur_yukawa_live_3d", "schur_coh_live_3d"),
    ("only_safe_3d", "only_safe_graph"),
    ("only_coh_live_3d", "only_coh_frozen_3d"),
    ("only_coh_live_3d", "only_coh_live_graph"),
    ("only_coh_live_3d", "only_safe_3d"),
)

REQUIRED_METHODS = ("live_2d", "fixed_2d", "raw_2d", *SCHUR_ARMS, *ONLY_ARMS)


def summarize(meta, records):
    """Recompute every M3D-17 score, contrast, and Holm-4 decision from raw split rows."""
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
    for ep, (hits_map, wt) in endpoint_hits.items():
        pos = wt > 0.0
        ep_out = {}
        for a, b in all_pairs:
            if a in hits_map and b in hits_map:
                diff = hits_map[a] - hits_map[b]
                st = paired_stat(diff, wt, index, mult, flips)
                active = diff[:, pos]
                st["wins"] = int((active > 0).sum())
                st["losses"] = int((active < 0).sum())
                st["ties"] = int((active == 0).sum())
                ep_out[f"{a}_minus_{b}"] = st
        contrasts[ep] = ep_out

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
        bath_2d=_diagnostics(records),
        scores=scores,
        classes=classes,
        contrasts=contrasts,
        decisions=decisions,
    )
