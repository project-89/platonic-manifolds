"""Offline deterministic analyzer for M2D-L14 (zero GPU dependency)."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SEED = 20261218
N_BOOT = 9999
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
GROUP_NAMES = ("2-3", "2-4", "3-4")
BONF_SECONDARY_M = 3  # cut18, cut21, ml_14_20


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def credit(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return np.where(x64 > 0.0, 1.0, np.where(x64 == 0.0, 0.5, 0.0))


def same_choice_credit(da: np.ndarray, db: np.ndarray) -> np.ndarray:
    """1.0 if both molecules pick the same continuation (da*db < 0), 0.0 if distinct (da*db > 0), 0.5 on tie."""
    prod = np.asarray(da, dtype=np.float64) * np.asarray(db, dtype=np.float64)
    return np.where(prod < 0.0, 1.0, np.where(prod == 0.0, 0.5, 0.0))


def stratified_boot_weights(strata: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Build exact stratified whole-pair bootstrap weight matrix W of shape (n_boot, n_pairs).

    For any per-pair vector v of shape (n_pairs,), W @ v equals the exact bootstrap draw means
    v[boot_idx].mean(axis=1) via one BLAS dgemv (100x faster than repeated fancy indexing).
    """
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata, dtype=np.int32)
    n_p = len(strata)
    uniq = np.unique(strata)
    parts = []
    for u in uniq:
        idx = np.where(strata == u)[0]
        parts.append(rng.choice(idx, size=(n_boot, len(idx)), replace=True))
    boot_idx = np.concatenate(parts, axis=1)  # (n_boot, n_p)
    W = np.zeros((n_boot, n_p), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot, dtype=np.int32), n_p)
    np.add.at(W, (rows, boot_idx.ravel()), 1.0 / float(n_p))
    return W


def ci_from_draws(vals: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return lo, hi


def score_triplets_per_pair(
    lp_arm: np.ndarray,       # (1800, C)
    lp_base: np.ndarray,      # (C,)
    slices: list[tuple[int, int]],
    l9_group: np.ndarray,     # (900,)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-pair arrays (ind_pair, ass_pair, same_pair) averaged across `slices`, each shape (900,)."""
    n_p = len(l9_group)
    n_s = len(slices)
    cal = (lp_arm.astype(np.float64) - lp_base.astype(np.float64)[None, :]).reshape(n_p, 2, -1)
    a_idx = SITES[l9_group, 0]
    b_idx = SITES[l9_group, 1]
    rows = np.arange(n_p)

    ind_acc = np.zeros(n_p, dtype=np.float64)
    ass_acc = np.zeros(n_p, dtype=np.float64)
    same_acc = np.zeros(n_p, dtype=np.float64)
    for s0, s1 in slices:
        if s1 - s0 != 3:
            raise ValueError(f"Expected 3-continuation slice, got {(s0, s1)}")
        sub = cal[:, :, s0:s1]  # (900, 2, 3)
        da = sub[rows, 0, a_idx] - sub[rows, 0, b_idx]
        db = sub[rows, 1, b_idx] - sub[rows, 1, a_idx]
        ind_acc += 0.5 * (credit(da) + credit(db))
        ass_acc += credit(da + db)
        same_acc += same_choice_credit(da, db)
    return ind_acc / float(n_s), ass_acc / float(n_s), same_acc / float(n_s)


def summarize_pair_scores(
    ind_p: np.ndarray,
    ass_p: np.ndarray,
    same_p: np.ndarray,
    l9_group: np.ndarray,
    boot_w: np.ndarray,
    alpha: float = 0.05,
) -> dict:
    ind_mean = float(ind_p.mean())
    ass_mean = float(ass_p.mean())
    same_mean = float(same_p.mean())
    draws = boot_w @ np.column_stack([ind_p, ass_p, same_p])  # (n_boot, 3)
    ind_ci = ci_from_draws(draws[:, 0], alpha=alpha)
    ass_ci = ci_from_draws(draws[:, 1], alpha=alpha)
    same_ci = ci_from_draws(draws[:, 2], alpha=alpha)
    by_g = {}
    for g_idx, g_name in enumerate(GROUP_NAMES):
        m = l9_group == g_idx
        by_g[g_name] = {
            "ind": float(ind_p[m].mean()),
            "ass": float(ass_p[m].mean()),
            "same_choice": float(same_p[m].mean()),
        }
    return {
        "ind": ind_mean,
        "ind_ci": [ind_ci[0], ind_ci[1]],
        "ass": ass_mean,
        "ass_ci": [ass_ci[0], ass_ci[1]],
        "same_choice": same_mean,
        "same_choice_ci": [same_ci[0], same_ci[1]],
        "alpha": alpha,
        "by_contrast": by_g,
    }


def paired_diff_summary(
    a_p: np.ndarray, b_p: np.ndarray, boot_w: np.ndarray, alpha: float = 0.05
) -> dict:
    d = a_p - b_p
    lo, hi = ci_from_draws(boot_w @ d, alpha=alpha)
    return {"diff": float(d.mean()), "ci": [lo, hi], "alpha": alpha}


def score_oracle_3(
    lp_3: np.ndarray,        # (3, C)
    lp_base: np.ndarray,     # (C,)
    slices: list[tuple[int, int]],
) -> dict:
    """Exact 3-site oracle evaluation across the 3 ring contrasts."""
    cal = lp_3.astype(np.float64) - lp_base.astype(np.float64)[None, :]
    ind_g = np.zeros(3, dtype=np.float64)
    ass_g = np.zeros(3, dtype=np.float64)
    same_g = np.zeros(3, dtype=np.float64)
    for s0, s1 in slices:
        sub = cal[:, s0:s1]
        for g_idx, (a, b) in enumerate(SITES):
            da = float(sub[a, a] - sub[a, b])
            db = float(sub[b, b] - sub[b, a])
            ind_g[g_idx] += 0.5 * (float(credit(da)) + float(credit(db)))
            ass_g[g_idx] += float(credit(da + db))
            same_g[g_idx] += float(same_choice_credit(da, db))
    n_s = float(len(slices))
    ind_g /= n_s
    ass_g /= n_s
    same_g /= n_s
    return {
        "ind": float(ind_g.mean()),
        "ass": float(ass_g.mean()),
        "same_choice": float(same_g.mean()),
        "by_contrast": {
            GROUP_NAMES[g]: {"ind": float(ind_g[g]), "ass": float(ass_g[g]), "same_choice": float(same_g[g])}
            for g in range(3)
        },
    }


def evaluate_gate(
    *,
    live_pair: tuple[np.ndarray, np.ndarray, np.ndarray],
    swap_pair: tuple[np.ndarray, np.ndarray, np.ndarray],
    shuf_pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    desc_pair: tuple[np.ndarray, np.ndarray, np.ndarray],
    replace_pair: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    l9_group: np.ndarray,
    boot_idx: np.ndarray,
    ind_lb_thresh: float,
    ass_lb_thresh: float,
    swap_ind_max: float,
    swap_ass_max: float,
    live_minus_swap_lb: float,
    replace_gain_lb: float | None,
    alpha: float = 0.05,
) -> dict:
    """Evaluate all pre-registered gate conditions with zero omissions."""
    live_s = summarize_pair_scores(*live_pair, l9_group, boot_idx, alpha=alpha)
    swap_s = summarize_pair_scores(*swap_pair, l9_group, boot_idx, alpha=alpha)
    desc_s = summarize_pair_scores(*desc_pair, l9_group, boot_idx, alpha=alpha)
    shuf_inds = np.stack([p[0] for p in shuf_pairs], axis=0)  # (K, 900)
    shuf_asss = np.stack([p[1] for p in shuf_pairs], axis=0)
    shuf_mean_ind_p = shuf_inds.mean(axis=0)
    shuf_max_ind = float(shuf_inds.mean(axis=1).max())
    shuf_max_ass = float(shuf_asss.mean(axis=1).max())

    d_swap = paired_diff_summary(live_pair[0], swap_pair[0], boot_idx, alpha=alpha)
    d_shuf = paired_diff_summary(live_pair[0], shuf_mean_ind_p, boot_idx, alpha=alpha)
    d_desc = paired_diff_summary(live_pair[0], desc_pair[0], boot_idx, alpha=alpha)

    min_contrast_ind = min(live_s["by_contrast"][g]["ind"] for g in GROUP_NAMES)

    checks = {
        "ind_ci_lb": live_s["ind_ci"][0] > ind_lb_thresh,
        "ass_ci_lb": live_s["ass_ci"][0] > ass_lb_thresh,
        "all_contrasts_gt_50": min_contrast_ind > 0.50,
        "same_choice_lt_75": live_s["same_choice"] < 0.75,
        "swap_ind_reversed": swap_s["ind"] < swap_ind_max,
        "swap_ass_reversed": swap_s["ass"] < swap_ass_max,
        "live_minus_swap_ci_lb": d_swap["ci"][0] > live_minus_swap_lb,
        "live_gt_max_shuffle_ind": live_s["ind"] > shuf_max_ind,
        "live_gt_max_shuffle_ass": live_s["ass"] > shuf_max_ass,
        "live_minus_mean_shuffle_ci_lb": d_shuf["ci"][0] > 0.0,
        "live_minus_desc_ci_lb": d_desc["ci"][0] > 0.0,
    }
    diffs = {
        "live_minus_swap_ind": d_swap,
        "live_minus_mean_shuffle_ind": d_shuf,
        "live_minus_desc_ind": d_desc,
        "max_shuffle_ind": shuf_max_ind,
        "max_shuffle_ass": shuf_max_ass,
        "desc_ind": desc_s["ind"],
    }

    if replace_pair is not None and replace_gain_lb is not None:
        rep_s = summarize_pair_scores(*replace_pair, l9_group, boot_idx, alpha=alpha)
        d_rep = paired_diff_summary(live_pair[0], replace_pair[0], boot_idx, alpha=alpha)
        checks["live_minus_replace_ci_lb"] = d_rep["ci"][0] > replace_gain_lb
        checks["same_choice_lt_replace"] = live_s["same_choice"] < rep_s["same_choice"]
        diffs["live_minus_replace_ind"] = d_rep
        diffs["replace_ind"] = rep_s["ind"]
        diffs["replace_same_choice"] = rep_s["same_choice"]

    return {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "live": live_s,
        "swap": swap_s,
        "diffs": diffs,
    }


def analyze_run(raw_dir: Path, mol_path: Path, n_boot: int = N_BOOT) -> dict:
    meta = json.loads((raw_dir / "run_meta.json").read_bytes())
    arrs = dict(np.load(raw_dir / "part_s_steer.npz"))
    for k, v in arrs.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in part_s_steer.npz[{k}]")

    expected_mol_sha = meta.get("bundle_lock", {}).get("molecular_sha256")
    if expected_mol_sha and digest(mol_path) != expected_mol_sha:
        raise ValueError(
            f"Molecular file SHA-256 mismatch: got {digest(mol_path)}, expected {expected_mol_sha}"
        )

    mol = dict(np.load(mol_path))
    l9_group = mol["l9_group"].astype(np.int32)
    l9_cell = mol["l9_cell"].astype(np.int32)
    boot_idx = stratified_boot_weights(l9_cell, n_boot=n_boot, seed=SEED)

    out_formats: dict[str, dict] = {}
    pair_cache: dict[tuple[str, str, str, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for fmt_name in ("format_b", "format_a"):
        fmeta = meta["formats"][fmt_name]
        slices_map = {k: (int(v[0]), int(v[1])) for k, v in fmeta["set_slices"].items()}
        unp_mean = arrs[f"{fmt_name}__unpatched_mean_lp"]
        unp_sum = arrs[f"{fmt_name}__unpatched_sum_lp"]

        if fmt_name == "format_b":
            primary_sets = ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"]
            eval_bundles = {
                "pooled_8_unfamiliar": [slices_map[k] for k in primary_sets],
                "example": [slices_map["example"]],
                "familiar": [slices_map["familiar"]],
            }
            for k in primary_sets:
                eval_bundles[f"set_{k}"] = [slices_map[k]]
        else:
            eval_bundles = {
                "unfamiliar_primary": [slices_map["unfamiliar_primary"]],
                "unfamiliar_alt": [slices_map["unfamiliar_alt"]],
                "familiar_control": [slices_map["familiar_control"]],
            }

        sites_out: dict[str, dict] = {}
        for site_key, smeta in fmeta["sites"].items():
            alpha_site = 0.05 if site_key == "cut14" else (0.05 / float(BONF_SECONDARY_M))
            arms = list(smeta["arms"])
            lp_mean = arrs[f"{fmt_name}__{site_key}__mean_lp"]
            lp_sum = arrs[f"{fmt_name}__{site_key}__sum_lp"]
            has_mu = f"{fmt_name}__{site_key}__mu_origin_mean_lp" in arrs
            mu_mean = arrs[f"{fmt_name}__{site_key}__mu_origin_mean_lp"] if has_mu else None
            mu_sum = arrs[f"{fmt_name}__{site_key}__mu_origin_sum_lp"] if has_mu else None

            # Oracles
            oracles_out: dict[str, dict] = {}
            for bname, b_slices in eval_bundles.items():
                if fmt_name == "format_b" and bname.startswith("set_"):
                    continue
                ob: dict = {}
                ob["oracle_add_exact__prior_cal"] = score_oracle_3(
                    arrs[f"{fmt_name}__{site_key}__oracle_add_exact_mean_lp"], unp_mean, b_slices
                )
                ob["oracle_replace_exact__prior_cal"] = score_oracle_3(
                    arrs[f"{fmt_name}__{site_key}__oracle_replace_exact_mean_lp"], unp_mean, b_slices
                )
                if has_mu:
                    ob["oracle_replace_exact__mu_cal"] = score_oracle_3(
                        arrs[f"{fmt_name}__{site_key}__oracle_replace_exact_mean_lp"], mu_mean, b_slices
                    )
                    ob["oracle_replace_unit__prior_cal"] = score_oracle_3(
                        arrs[f"{fmt_name}__{site_key}__oracle_replace_unit_mean_lp"], unp_mean, b_slices
                    )
                    ob["oracle_replace_unit__mu_cal"] = score_oracle_3(
                        arrs[f"{fmt_name}__{site_key}__oracle_replace_unit_mean_lp"], mu_mean, b_slices
                    )
                dose_arr = arrs[f"{fmt_name}__{site_key}__oracle_add_unit_dose_mean_lp"]
                ob["oracle_add_unit_dose__prior_cal"] = {
                    str(a_val): score_oracle_3(dose_arr[ai], unp_mean, b_slices)
                    for ai, a_val in enumerate(smeta["oracle_alphas"])
                }
                oracles_out[bname] = ob

            # Arms
            arms_out: dict[str, dict] = {}
            for ai, arm_name in enumerate(arms):
                a_dict: dict = {}
                for bname, b_slices in eval_bundles.items():
                    # mean_lp prior_cal
                    p_prior = score_triplets_per_pair(lp_mean[ai], unp_mean, b_slices, l9_group)
                    pair_cache[(fmt_name, site_key, arm_name, bname, "prior_cal")] = p_prior
                    a_dict[f"{bname}__prior_cal"] = summarize_pair_scores(
                        *p_prior, l9_group, boot_idx, alpha=alpha_site
                    )
                    # sum_lp diagnostic for top-level bundles only
                    if not bname.startswith("set_"):
                        p_sum = score_triplets_per_pair(lp_sum[ai], unp_sum, b_slices, l9_group)
                        a_dict[f"{bname}__sum_prior_cal"] = summarize_pair_scores(
                            *p_sum, l9_group, boot_idx, alpha=alpha_site
                        )
                    # mu_cal for replace arms
                    if has_mu and "__replace" in arm_name:
                        p_mu = score_triplets_per_pair(lp_mean[ai], mu_mean, b_slices, l9_group)
                        pair_cache[(fmt_name, site_key, arm_name, bname, "mu_cal")] = p_mu
                        a_dict[f"{bname}__mu_cal"] = summarize_pair_scores(
                            *p_mu, l9_group, boot_idx, alpha=alpha_site
                        )
                        if not bname.startswith("set_"):
                            p_mu_sum = score_triplets_per_pair(lp_sum[ai], mu_sum, b_slices, l9_group)
                            a_dict[f"{bname}__sum_mu_cal"] = summarize_pair_scores(
                                *p_mu_sum, l9_group, boot_idx, alpha=alpha_site
                            )
                arms_out[arm_name] = a_dict

            sites_out[site_key] = {
                "layers": smeta["layers"],
                "alpha": alpha_site,
                "oracles": oracles_out,
                "arms": arms_out,
            }

        out_formats[fmt_name] = {
            "layer_geom": fmeta["layer_geom"],
            "parity": fmeta["parity"],
            "sites": sites_out,
        }

    # Pre-registered Gate Evaluation
    def _p(fmt: str, site: str, arm: str, bname: str, cal: str):
        return pair_cache[(fmt, site, arm, bname, cal)]

    gates: dict[str, dict] = {}

    # Gate S1: Format B, cut14, topo_live__add (prior_cal)
    gates["S1_format_b_cut14_topo_add"] = evaluate_gate(
        live_pair=_p("format_b", "cut14", "topo_live__add", "pooled_8_unfamiliar", "prior_cal"),
        swap_pair=_p("format_b", "cut14", "topo_live__add_swap", "pooled_8_unfamiliar", "prior_cal"),
        shuf_pairs=[_p("format_b", "cut14", f"topo_live__add_shuffle_{i}", "pooled_8_unfamiliar", "prior_cal") for i in range(4)],
        desc_pair=_p("format_b", "cut14", "desc_15d__add", "pooled_8_unfamiliar", "prior_cal"),
        replace_pair=_p("format_b", "cut14", "topo_live__replace", "pooled_8_unfamiliar", "prior_cal"),
        l9_group=l9_group,
        boot_idx=boot_idx,
        ind_lb_thresh=0.52,
        ass_lb_thresh=0.55,
        swap_ind_max=0.48,
        swap_ass_max=0.45,
        live_minus_swap_lb=0.05,
        replace_gain_lb=0.02,
        alpha=0.05,
    )

    # Gate S2: Format B, cut14, morgan_live__add (prior_cal)
    gates["S2_format_b_cut14_morgan_add"] = evaluate_gate(
        live_pair=_p("format_b", "cut14", "morgan_live__add", "pooled_8_unfamiliar", "prior_cal"),
        swap_pair=_p("format_b", "cut14", "morgan_live__add_swap", "pooled_8_unfamiliar", "prior_cal"),
        shuf_pairs=[_p("format_b", "cut14", f"morgan_live__add_shuffle_{i}", "pooled_8_unfamiliar", "prior_cal") for i in range(4)],
        desc_pair=_p("format_b", "cut14", "desc_15d__add", "pooled_8_unfamiliar", "prior_cal"),
        replace_pair=_p("format_b", "cut14", "morgan_live__replace", "pooled_8_unfamiliar", "prior_cal"),
        l9_group=l9_group,
        boot_idx=boot_idx,
        ind_lb_thresh=0.52,
        ass_lb_thresh=0.55,
        swap_ind_max=0.48,
        swap_ass_max=0.45,
        live_minus_swap_lb=0.05,
        replace_gain_lb=0.02,
        alpha=0.05,
    )

    # Gate S3-topo & S3-morgan: Format A unfamiliar_primary, cut14 (exact M2D-L13 1-variable ablation)
    for tag, prefix in (("S3_topo_format_a_cut14_add", "topo_live"), ("S3_morgan_format_a_cut14_add", "morgan_live")):
        gates[tag] = evaluate_gate(
            live_pair=_p("format_a", "cut14", f"{prefix}__add", "unfamiliar_primary", "prior_cal"),
            swap_pair=_p("format_a", "cut14", f"{prefix}__add_swap", "unfamiliar_primary", "prior_cal"),
            shuf_pairs=[_p("format_a", "cut14", f"{prefix}__add_shuffle_{i}", "unfamiliar_primary", "prior_cal") for i in range(4)],
            desc_pair=_p("format_a", "cut14", "desc_15d__add", "unfamiliar_primary", "prior_cal"),
            replace_pair=_p("format_a", "cut14", f"{prefix}__replace", "unfamiliar_primary", "prior_cal"),
            l9_group=l9_group,
            boot_idx=boot_idx,
            ind_lb_thresh=0.55,
            ass_lb_thresh=0.60,
            swap_ind_max=0.45,
            swap_ass_max=0.40,
            live_minus_swap_lb=0.10,
            replace_gain_lb=0.05,
            alpha=0.05,
        )

    # Gate S4-B & S4-A: Calibration-origin ablation (topo_live__replace under mu_cal vs prior_cal)
    gates["S4_B_format_b_cut14_replace_mu_cal"] = evaluate_gate(
        live_pair=_p("format_b", "cut14", "topo_live__replace", "pooled_8_unfamiliar", "mu_cal"),
        swap_pair=_p("format_b", "cut14", "topo_live__replace_swap", "pooled_8_unfamiliar", "mu_cal"),
        shuf_pairs=[_p("format_b", "cut14", f"topo_live__replace_shuffle_{i}", "pooled_8_unfamiliar", "mu_cal") for i in range(4)],
        desc_pair=_p("format_b", "cut14", "desc_15d__replace", "pooled_8_unfamiliar", "mu_cal"),
        replace_pair=_p("format_b", "cut14", "topo_live__replace", "pooled_8_unfamiliar", "prior_cal"),
        l9_group=l9_group,
        boot_idx=boot_idx,
        ind_lb_thresh=0.52,
        ass_lb_thresh=0.55,
        swap_ind_max=0.48,
        swap_ass_max=0.45,
        live_minus_swap_lb=0.05,
        replace_gain_lb=0.02,
        alpha=0.05,
    )
    gates["S4_A_format_a_cut14_replace_mu_cal"] = evaluate_gate(
        live_pair=_p("format_a", "cut14", "topo_live__replace", "unfamiliar_primary", "mu_cal"),
        swap_pair=_p("format_a", "cut14", "topo_live__replace_swap", "unfamiliar_primary", "mu_cal"),
        shuf_pairs=[_p("format_a", "cut14", f"topo_live__replace_shuffle_{i}", "unfamiliar_primary", "mu_cal") for i in range(4)],
        desc_pair=_p("format_a", "cut14", "desc_15d__replace", "unfamiliar_primary", "mu_cal"),
        replace_pair=_p("format_a", "cut14", "topo_live__replace", "unfamiliar_primary", "prior_cal"),
        l9_group=l9_group,
        boot_idx=boot_idx,
        ind_lb_thresh=0.55,
        ass_lb_thresh=0.60,
        swap_ind_max=0.45,
        swap_ass_max=0.40,
        live_minus_swap_lb=0.10,
        replace_gain_lb=0.05,
        alpha=0.05,
    )

    # Gate S5: Secondary depth & multi-layer ladder on Format B (Bonferroni alpha = 0.05 / 3)
    alpha_bonf = 0.05 / float(BONF_SECONDARY_M)
    for sec_site in ("cut18", "cut21", "ml_14_20"):
        gates[f"S5_format_b_{sec_site}_topo_add"] = evaluate_gate(
            live_pair=_p("format_b", sec_site, "topo_live__add", "pooled_8_unfamiliar", "prior_cal"),
            swap_pair=_p("format_b", sec_site, "topo_live__add_swap", "pooled_8_unfamiliar", "prior_cal"),
            shuf_pairs=[_p("format_b", sec_site, f"topo_live__add_shuffle_{i}", "pooled_8_unfamiliar", "prior_cal") for i in range(2)],
            desc_pair=_p("format_b", sec_site, "desc_15d__add", "pooled_8_unfamiliar", "prior_cal"),
            replace_pair=None,
            l9_group=l9_group,
            boot_idx=boot_idx,
            ind_lb_thresh=0.52,
            ass_lb_thresh=0.55,
            swap_ind_max=0.48,
            swap_ass_max=0.45,
            live_minus_swap_lb=0.05,
            replace_gain_lb=None,
            alpha=alpha_bonf,
        )

    return {
        "experiment": "M2D-L14",
        "tier": meta["tier"],
        "repo": meta["repo"],
        "revision": meta["revision"],
        "execution_commit": meta["execution_commit"],
        "run_gpu_sha256": meta["run_gpu_sha256"],
        "bundle_lock": meta["bundle_lock"],
        "elapsed_s": meta["elapsed_s"],
        "gates": gates,
        "formats": out_formats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("mol_npz", type=Path)
    ap.add_argument("out_json", type=Path)
    args = ap.parse_args()

    summary = analyze_run(args.raw_dir.resolve(), args.mol_npz.resolve())
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w") as f:
        json.dump(summary, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")

    print(f"Wrote {args.out_json} (sha256={digest(args.out_json)})")
    for gname, gres in summary["gates"].items():
        lv = gres["live"]
        sw = gres["swap"]
        print(
            f"  {gname:38s} | {'PASS' if gres['pass'] else 'FAIL':4s} | "
            f"ind={lv['ind']*100:5.2f}% [{lv['ind_ci'][0]*100:5.2f},{lv['ind_ci'][1]*100:5.2f}] "
            f"ass={lv['ass']*100:5.2f}% same={lv['same_choice']*100:5.1f}% swap={sw['ind']*100:5.2f}/{sw['ass']*100:5.2f}%"
        )


if __name__ == "__main__":
    main()
