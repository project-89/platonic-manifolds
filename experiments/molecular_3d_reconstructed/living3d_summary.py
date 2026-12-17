"""M3D-16 summary, paired group bootstrap/sign-flip tests, and 4-way Holm decisions."""

import numpy as np

from .adapter import require
from .geometry_summary import DRAWS, POOLS, TARGETS, _retrieval
from .living3d_transfer import (GATE_A_ADD, GATE_A_ONLY, GATE_A_SCHUR,
                                GATE_B_TRACK1, GATE_B_TRACK2)

BOOT_SEED = 20261215
PERM_SEED = 20261217
N_BOOT = 4000
N_PERM = 10000
ALPHA = 0.05

GATE_A_COMPARATORS = ("live_2d", "schur_frozen_3d", "schur_gain_3d", "schur_live_2d_topo")
GATE_B_COMPARATORS = ("nl_frozen", "nl_gain", "nl_saturated", "nl_linear_clr", "nl_rank_matched")

DECISIONS = {
    "A1": ("available", "schur_live_3d", GATE_A_COMPARATORS),
    "A2": ("qwen", "schur_live_3d", GATE_A_COMPARATORS),
    "B1": ("available", "nl_live", GATE_B_COMPARATORS),
    "B2": ("qwen", "nl_live", GATE_B_COMPARATORS),
}

EXTRA_PAIRS = (
    ("schur_live_3d", "schur_static_k0_3d"),
    ("schur_live_3d", "schur_uniform_3d"),
    ("schur_live_3d", "schur_live_3d_noq_init"),
    ("schur_live_3d", "schur_live_3d_qshuf"),
    ("schur_live_3d", "schur_sham"),
    ("schur_live_3d", "add_live_3d"),
    ("schur_live_2d_topo", "live_2d"),
    ("schur_frozen_3d", "schur_static_k0_3d"),
    ("only_live_3d", "only_frozen_3d"),
    ("only_live_3d", "only_live_2d_topo"),
    ("only_live_3d", "only_uniform_3d"),
    ("nl_live", "nl_no_feedback"),
    ("nl_live", "live_2d"),
    ("fused_live3d_nl_live", "fused_live3d_nl_frozen"),
    ("fused_live3d_nl_live", "fused_live3d_nl_gain"),
    ("fused_live3d_nl_live", "fused_live3d_nl_rank_matched"),
    ("fused_live3d_nl_live", "live_2d"),
    ("fused_live3d_nl_live", "fused_topo_nl_live"),
    ("fused_topo_nl_live", "fused_topo_nl_frozen"),
)

REQUIRED_METHODS = (
    "live_2d", "fixed_2d", "raw_2d",
    *GATE_A_SCHUR, *GATE_A_ONLY, *GATE_A_ADD,
    *GATE_B_TRACK1, *GATE_B_TRACK2,
)


def paired_stat(diff_draws, weights, index, mult, flips):
    """Exact paired cluster bootstrap 95% band and 1-sided group sign-flip p-value."""
    delta = diff_draws.mean(axis=0)
    g_val = np.bincount(index, weights=weights * delta)
    g_wt = np.bincount(index, weights=weights)
    obs = float(g_val.sum())
    spread = (mult @ g_val) / (mult @ g_wt)
    ci = np.quantile(spread, [0.025, 0.975]).tolist()
    perm_vals = flips @ g_val
    p_one = float((1 + int(np.sum(perm_vals >= obs - 1e-15))) / (1 + len(flips)))
    return dict(
        delta=obs,
        interval=ci,
        p_1sided=p_one,
        draws=(diff_draws @ weights).tolist(),
        wins=int((diff_draws > 0).sum()),
        losses=int((diff_draws < 0).sum()),
        ties=int((diff_draws == 0).sum()),
    )


def holm_adjust(p_map):
    """Exact step-down Holm-Bonferroni adjustment for a dict of {id: raw_p}."""
    ordered = sorted(p_map.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    out = {}
    running = 0.0
    for rank, (key, raw_p) in enumerate(ordered):
        adj = min(1.0, max(running, raw_p * (m - rank)))
        running = adj
        out[key] = float(adj)
    return out


def _aggregate_diag(records):
    """Summarize bath & Scale-2 nonlinear CLR diagnostics across all 15 splits."""
    b1 = [r["diagnostics"]["track_b1"] for r in records]
    b2_3d = [r["diagnostics"]["track_b2"]["fused_live3d"]["nl"] for r in records]
    b2_2d = [r["diagnostics"]["track_b2"]["fused_topo"]["nl"] for r in records]

    def stats(rows, keys):
        out = {}
        for k in keys:
            vals = np.array([row[k] for row in rows], dtype=float)
            out[k] = dict(min=float(vals.min()), median=float(np.median(vals)), max=float(vals.max()))
        return out

    keys = ("scale_a", "rel_motion", "grow_frac", "atten_half", "x_min", "x_med",
            "x_max", "nonlin_med", "reordered")
    refine = {k: b1[0][k] for k in ("refine_max_dx_16v32", "refine_max_dq_16v32") if k in b1[0]}
    return dict(
        fits=len(records),
        track_b1=stats(b1, keys),
        track_b1_refine=refine,
        track_b2_live3d=stats(b2_3d, keys),
        track_b2_topo=stats(b2_2d, keys),
    )


def summarize(meta, records):
    """Recompute every M3D-16 score, contrast, interaction, and Holm-4 decision from raw rows."""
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
    classes = {m: {p: float(correct[p][m].mean(0) @ macro) for p in POOLS} for m in methods}

    group_ids, index = np.unique(groups, return_inverse=True)
    n_groups = len(group_ids)
    mult = np.random.default_rng(BOOT_SEED).multinomial(
        n_groups, np.full(n_groups, 1.0 / n_groups), size=N_BOOT).astype(float)
    flips = np.where(np.random.default_rng(PERM_SEED).integers(0, 2, size=(N_PERM, n_groups)) == 1,
                     1.0, -1.0)

    endpoint_hits = {
        "available": (correct["available"], macro),
        "fixed_labels": (correct["fixed_labels"], macro),
        "qwen": ({m: ranks[m, "qwen"][1] for m in targets}, uniform),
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
                ep_out[f"{a}_minus_{b}"] = paired_stat(hits_map[a] - hits_map[b], wt, index, mult, flips)
        contrasts[ep] = ep_out
        # Factorial interaction: (fused_live3d_live - fused_live3d_frozen) - (fused_topo_live - fused_topo_frozen)
        diff_int = ((hits_map["fused_live3d_nl_live"] - hits_map["fused_live3d_nl_frozen"])
                    - (hits_map["fused_topo_nl_live"] - hits_map["fused_topo_nl_frozen"]))
        interactions[ep] = paired_stat(diff_int, wt, index, mult, flips)

    # Four preregistered composite decisions with 4-way Holm-Bonferroni adjustment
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
        diagnostics=_aggregate_diag(records),
        scores=scores,
        classes=classes,
        contrasts=contrasts,
        interactions=interactions,
        decisions=decisions,
    )
