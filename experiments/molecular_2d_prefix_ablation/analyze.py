"""Offline deterministic analyzer for M2D-L15 (zero GPU dependency)."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SEED = 20261219
N_BOOT = 9999
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
GROUP_NAMES = ("2-3", "2-4", "3-4")
BLOCK1_PRIMARY_SETS = ("d_prim", "d_alt", "d_num")
BLOCK1_ALL_SETS = ("d_prim", "d_alt", "d_num", "d_fam")
L9_PRIMARY_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4")
L9_ALL_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar")
K_VALUES = (0, 1, 3, 6, 10)
CUT14_ALPHA = 0.025  # Bonferroni-adjusted for 2 co-primary cut14 checks (P6a, P6b)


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
    prod = np.asarray(da, dtype=np.float64) * np.asarray(db, dtype=np.float64)
    return np.where(prod < 0.0, 1.0, np.where(prod == 0.0, 0.5, 0.0))


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Exact rank-correlation coefficient with average tie ranks (zero scipy dependency)."""
    def _rank(v: np.ndarray) -> np.ndarray:
        v64 = np.asarray(v, dtype=np.float64)
        order = np.argsort(v64, kind="mergesort")
        ranks = np.empty_like(v64)
        n = len(v64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v64[order[j + 1]] == v64[order[i]]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_rank
            i = j + 1
        return ranks

    rx = _rank(x)
    ry = _rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def stratified_boot_weights(strata: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Exact stratified whole-pair bootstrap weight matrix W of shape (n_boot, n_pairs)."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata, dtype=np.int32)
    n_p = len(strata)
    uniq = np.unique(strata)
    parts = []
    for u in uniq:
        idx = np.where(strata == u)[0]
        parts.append(rng.choice(idx, size=(n_boot, len(idx)), replace=True))
    boot_idx = np.concatenate(parts, axis=1)
    W = np.zeros((n_boot, n_p), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot, dtype=np.int32), n_p)
    np.add.at(W, (rows, boot_idx.ravel()), 1.0 / float(n_p))
    return W


def ci_from_draws(vals: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    return float(np.quantile(vals, alpha / 2.0)), float(np.quantile(vals, 1.0 - alpha / 2.0))


def score_triplets_per_pair(
    lp_arm: np.ndarray,       # (1800, C)
    lp_base: np.ndarray,      # (C,)
    slices: list[tuple[int, int]],
    l9_group: np.ndarray,     # (900,)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        sub = cal[:, :, s0:s1]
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
    draws = boot_w @ np.column_stack([ind_p, ass_p, same_p])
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
        "ind": float(ind_p.mean()),
        "ind_ci": [ind_ci[0], ind_ci[1]],
        "ass": float(ass_p.mean()),
        "ass_ci": [ass_ci[0], ass_ci[1]],
        "same_choice": float(same_p.mean()),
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
    lp_3: np.ndarray,
    lp_base: np.ndarray,
    slices: list[tuple[int, int]],
) -> dict:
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


def eval_standard_gate(
    *,
    live_p: tuple[np.ndarray, np.ndarray, np.ndarray],
    swap_p: tuple[np.ndarray, np.ndarray, np.ndarray],
    shuf_ps: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    desc_p: tuple[np.ndarray, np.ndarray, np.ndarray],
    l9_group: np.ndarray,
    boot_w: np.ndarray,
    ind_lb: float,
    ass_lb: float,
    same_max: float,
    swap_ind_max: float,
    swap_ass_max: float,
    live_minus_swap_lb: float,
    baseline_p: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    baseline_gain_lb: float | None = None,
    baseline_label: str = "baseline",
    alpha: float = 0.05,
    extra_checks: dict[str, bool] | None = None,
    extra_meta: dict | None = None,
) -> dict:
    live_s = summarize_pair_scores(*live_p, l9_group, boot_w, alpha=alpha)
    swap_s = summarize_pair_scores(*swap_p, l9_group, boot_w, alpha=alpha)
    desc_s = summarize_pair_scores(*desc_p, l9_group, boot_w, alpha=alpha)

    shuf_inds = np.stack([p[0] for p in shuf_ps], axis=0)
    shuf_asss = np.stack([p[1] for p in shuf_ps], axis=0)
    shuf_mean_ind_p = shuf_inds.mean(axis=0)
    shuf_max_ind = float(shuf_inds.mean(axis=1).max())
    shuf_max_ass = float(shuf_asss.mean(axis=1).max())

    d_swap = paired_diff_summary(live_p[0], swap_p[0], boot_w, alpha=alpha)
    d_shuf = paired_diff_summary(live_p[0], shuf_mean_ind_p, boot_w, alpha=alpha)
    d_desc = paired_diff_summary(live_p[0], desc_p[0], boot_w, alpha=alpha)
    min_c = min(live_s["by_contrast"][g]["ind"] for g in GROUP_NAMES)

    checks = {
        "ind_ci_lb": live_s["ind_ci"][0] > ind_lb,
        "ass_ci_lb": live_s["ass_ci"][0] > ass_lb,
        "all_contrasts_gt_50": min_c > 0.50,
        "same_choice_lt_max": live_s["same_choice"] < same_max,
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

    if baseline_p is not None and baseline_gain_lb is not None:
        base_s = summarize_pair_scores(*baseline_p, l9_group, boot_w, alpha=alpha)
        d_base = paired_diff_summary(live_p[0], baseline_p[0], boot_w, alpha=alpha)
        checks[f"live_minus_{baseline_label}_ci_lb"] = d_base["ci"][0] > baseline_gain_lb
        diffs[f"live_minus_{baseline_label}_ind"] = d_base
        diffs[f"{baseline_label}_ind"] = base_s["ind"]

    if extra_checks:
        checks.update(extra_checks)

    out = {
        "pass": bool(all(checks.values())),
        "checks": checks,
        "live": live_s,
        "swap": swap_s,
        "diffs": diffs,
    }
    if extra_meta:
        out["extra"] = extra_meta
    return out


def analyze_run(raw_dir: Path, mol_path: Path, n_boot: int = N_BOOT) -> dict:
    meta = json.loads((raw_dir / "run_meta.json").read_bytes())
    arrs = dict(np.load(raw_dir / "part_prefix_ablation.npz"))
    for k, v in arrs.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in part_prefix_ablation.npz[{k}]")

    expected_mol_sha = meta.get("bundle_lock", {}).get("molecular_sha256")
    if expected_mol_sha and digest(mol_path) != expected_mol_sha:
        raise ValueError(f"molecular.npz SHA mismatch vs run_meta.json: expected {expected_mol_sha}")

    if float(meta.get("max_tile_copy_spread", 0.0)) > 1e-6:
        raise ValueError(f"Tile copy spread exceeded 1e-6: {meta.get('max_tile_copy_spread')}")

    mol = dict(np.load(mol_path))
    l9_group = mol["l9_group"].astype(np.int32)
    l9_cell = mol["l9_cell"].astype(np.int32)
    boot_w = stratified_boot_weights(l9_cell, n_boot=n_boot, seed=SEED)

    b1_slices_map = {k: tuple(v) for k, v in meta["token_info"]["block1_set_slices"].items()}
    b2_slices_map = {k: tuple(v) for k, v in meta["token_info"]["block2_set_slices"].items()}
    b3_slices_map = {k: tuple(v) for k, v in meta["token_info"]["block3_set_slices"].items()}

    b1_prim_slices = [b1_slices_map[s] for s in BLOCK1_PRIMARY_SETS]
    l9_prim_slices = [b2_slices_map[s] for s in L9_PRIMARY_SETS]

    # Helpers to score any arm by name
    def _pair_scores(block: str, cut: str, arm_name: str, slices: list[tuple[int, int]], metric: str = "tail_mean_lp"):
        arms = meta["arms"][block][cut]
        idx = arms.index(arm_name)
        lp = arrs[f"{block}__{cut}__{metric}"][idx]
        base = arrs[f"{block}__unpatched__{metric}"][0]
        return score_triplets_per_pair(lp, base, slices, l9_group)

    def _oracle_scores(block: str, cut: str, oracle_name: str, slices: list[tuple[int, int]], metric: str = "tail_mean_lp"):
        lp3 = arrs[f"{block}__{cut}__oracle_{oracle_name}__{metric}"]
        base = arrs[f"{block}__unpatched__{metric}"][0]
        return score_oracle_3(lp3, base, slices)

    # ---- Summarize ALL blocks, cuts, arms, oracles ----
    summary_blocks: dict = {"block1": {}, "block2": {}, "block3": {}}

    # Block 1 summary (cut21 and cut14)
    for cut in ("cut21", "cut14"):
        alpha_cut = 0.05 if cut == "cut21" else CUT14_ALPHA
        arms_list = meta["arms"]["block1"][cut]
        arm_res = {}
        for arm in arms_list:
            p_prim = _pair_scores("block1", cut, arm, b1_prim_slices, "tail_mean_lp")
            p_full_m = _pair_scores("block1", cut, arm, b1_prim_slices, "full_mean_lp")
            p_tail_s = _pair_scores("block1", cut, arm, b1_prim_slices, "tail_sum_lp")
            per_set = {}
            for sname in BLOCK1_ALL_SETS:
                ps = _pair_scores("block1", cut, arm, [b1_slices_map[sname]], "tail_mean_lp")
                per_set[sname] = summarize_pair_scores(*ps, l9_group, boot_w, alpha=alpha_cut)
            arm_res[arm] = {
                "pooled_3_unfamiliar": summarize_pair_scores(*p_prim, l9_group, boot_w, alpha=alpha_cut),
                "pooled_3_full_mean_lp": summarize_pair_scores(*p_full_m, l9_group, boot_w, alpha=alpha_cut),
                "pooled_3_tail_sum_lp": summarize_pair_scores(*p_tail_s, l9_group, boot_w, alpha=alpha_cut),
                "by_set": per_set,
            }
        oracle_res = {}
        for oname in meta["oracles"]["block1"][cut]:
            oracle_res[oname] = {
                "pooled_3_unfamiliar": _oracle_scores("block1", cut, oname, b1_prim_slices, "tail_mean_lp"),
                "by_set": {
                    sname: _oracle_scores("block1", cut, oname, [b1_slices_map[sname]], "tail_mean_lp")
                    for sname in BLOCK1_ALL_SETS
                },
            }
        summary_blocks["block1"][cut] = {"arms": arm_res, "oracles": oracle_res}

    # Block 2 & Block 3 summaries (cut21 and cut14)
    for block, slices_map in (("block2", b2_slices_map), ("block3", b3_slices_map)):
        prim_slices = [slices_map[s] for s in L9_PRIMARY_SETS]
        for cut in ("cut21", "cut14"):
            alpha_cut = 0.05 if cut == "cut21" else CUT14_ALPHA
            arms_list = meta["arms"][block][cut]
            arm_res = {}
            for arm in arms_list:
                p_prim = _pair_scores(block, cut, arm, prim_slices, "tail_mean_lp")
                p_full_m = _pair_scores(block, cut, arm, prim_slices, "full_mean_lp")
                p_tail_s = _pair_scores(block, cut, arm, prim_slices, "tail_sum_lp")
                per_set = {}
                for sname in L9_ALL_SETS:
                    ps = _pair_scores(block, cut, arm, [slices_map[sname]], "tail_mean_lp")
                    per_set[sname] = summarize_pair_scores(*ps, l9_group, boot_w, alpha=alpha_cut)
                arm_res[arm] = {
                    "pooled_8_unfamiliar": summarize_pair_scores(*p_prim, l9_group, boot_w, alpha=alpha_cut),
                    "pooled_8_full_mean_lp": summarize_pair_scores(*p_full_m, l9_group, boot_w, alpha=alpha_cut),
                    "pooled_8_tail_sum_lp": summarize_pair_scores(*p_tail_s, l9_group, boot_w, alpha=alpha_cut),
                    "by_set": per_set,
                }
            oracle_res = {}
            for oname in meta["oracles"][block][cut]:
                oracle_res[oname] = {
                    "pooled_8_unfamiliar": _oracle_scores(block, cut, oname, prim_slices, "tail_mean_lp"),
                    "by_set": {
                        sname: _oracle_scores(block, cut, oname, [slices_map[sname]], "tail_mean_lp")
                        for sname in L9_ALL_SETS
                    },
                }
            summary_blocks[block][cut] = {"arms": arm_res, "oracles": oracle_res}

    # ---- Evaluate the 6 Preregistered Gates (exact 1-to-1 match with PROTOCOL.md §4) ----
    gates: dict = {}

    # Gate P1: Block 1 cut21 K=0 topo_live__single
    b1_k0_live = _pair_scores("block1", "cut21", "k0__topo_live__single", b1_prim_slices)
    b1_k0_swap = _pair_scores("block1", "cut21", "k0__topo_live__single_swap", b1_prim_slices)
    b1_k0_shufs = [_pair_scores("block1", "cut21", f"k0__topo_live__single_shuf_{i}", b1_prim_slices) for i in range(4)]
    b1_k0_desc = _pair_scores("block1", "cut21", "k0__desc_15d__single", b1_prim_slices)
    gates["P1"] = eval_standard_gate(
        live_p=b1_k0_live,
        swap_p=b1_k0_swap,
        shuf_ps=b1_k0_shufs,
        desc_p=b1_k0_desc,
        l9_group=l9_group,
        boot_w=boot_w,
        ind_lb=0.60,
        ass_lb=0.65,
        same_max=0.70,
        swap_ind_max=0.45,
        swap_ass_max=0.45,
        live_minus_swap_lb=0.15,
    )

    # Gate P2: Block 1 cut21 single_tok prefix-length decay (K=0 vs K=10 & 5-point Spearman)
    b1_k10_single = _pair_scores("block1", "cut21", "k10__topo_live__single", b1_prim_slices)
    d_k0_k10_ind = paired_diff_summary(b1_k0_live[0], b1_k10_single[0], boot_w, alpha=0.05)
    d_k0_k10_ass = paired_diff_summary(b1_k0_live[1], b1_k10_single[1], boot_w, alpha=0.05)
    curve_ind = np.array(
        [summary_blocks["block1"]["cut21"]["arms"][f"k{k}__topo_live__single"]["pooled_3_unfamiliar"]["ind"] for k in K_VALUES],
        dtype=np.float64,
    )
    curve_ass = np.array(
        [summary_blocks["block1"]["cut21"]["arms"][f"k{k}__topo_live__single"]["pooled_3_unfamiliar"]["ass"] for k in K_VALUES],
        dtype=np.float64,
    )
    rho_ind = spearman_rho(np.array(K_VALUES, dtype=np.float64), curve_ind)
    p2_checks = {
        "gate_p1_pass": gates["P1"]["pass"],
        "ind_k0_minus_k10_ci_lb_gt_05": d_k0_k10_ind["ci"][0] > 0.05,
        "ass_k0_minus_k10_ci_lb_gt_05": d_k0_k10_ass["ci"][0] > 0.05,
        "spearman_rho_lt_0": rho_ind < 0.0,
    }
    gates["P2"] = {
        "pass": bool(all(p2_checks.values())),
        "checks": p2_checks,
        "k_values": list(K_VALUES),
        "curve_ind": [float(v) for v in curve_ind],
        "curve_ass": [float(v) for v in curve_ass],
        "spearman_rho_ind": rho_ind,
        "k0_minus_k10_ind": d_k0_k10_ind,
        "k0_minus_k10_ass": d_k0_k10_ass,
    }

    # Gate P3: Block 1 cut21 K=10 persistent stream rescue (alpha=1.0)
    b1_k10_st = _pair_scores("block1", "cut21", "k10__topo_live__stream_a1.0", b1_prim_slices)
    b1_k10_st_swap = _pair_scores("block1", "cut21", "k10__topo_live__stream_a1.0_swap", b1_prim_slices)
    b1_k10_st_shufs = [_pair_scores("block1", "cut21", f"k10__topo_live__stream_a1.0_shuf_{i}", b1_prim_slices) for i in range(4)]
    b1_k10_st_desc = _pair_scores("block1", "cut21", "k10__desc_15d__stream_a1.0", b1_prim_slices)
    gates["P3"] = eval_standard_gate(
        live_p=b1_k10_st,
        swap_p=b1_k10_st_swap,
        shuf_ps=b1_k10_st_shufs,
        desc_p=b1_k10_st_desc,
        l9_group=l9_group,
        boot_w=boot_w,
        ind_lb=0.55,
        ass_lb=0.60,
        same_max=0.75,
        swap_ind_max=0.45,
        swap_ass_max=0.45,
        live_minus_swap_lb=0.10,
        baseline_p=b1_k10_single,
        baseline_gain_lb=0.03,
        baseline_label="k10_single",
    )

    # Gate P4: Block 2 cut21 exact Format B persistent stream rescue (alpha=1.0, pooled a1..b4)
    b2_single = _pair_scores("block2", "cut21", "topo_live__single", l9_prim_slices)
    b2_st = _pair_scores("block2", "cut21", "topo_live__stream_a1.0", l9_prim_slices)
    b2_st_swap = _pair_scores("block2", "cut21", "topo_live__stream_a1.0_swap", l9_prim_slices)
    b2_st_shufs = [_pair_scores("block2", "cut21", f"topo_live__stream_a1.0_shuf_{i}", l9_prim_slices) for i in range(4)]
    b2_st_desc = _pair_scores("block2", "cut21", "desc_15d__stream_a1.0", l9_prim_slices)
    gates["P4"] = eval_standard_gate(
        live_p=b2_st,
        swap_p=b2_st_swap,
        shuf_ps=b2_st_shufs,
        desc_p=b2_st_desc,
        l9_group=l9_group,
        boot_w=boot_w,
        ind_lb=0.55,
        ass_lb=0.60,
        same_max=0.75,
        swap_ind_max=0.45,
        swap_ass_max=0.45,
        live_minus_swap_lb=0.10,
        baseline_p=b2_single,
        baseline_gain_lb=0.03,
        baseline_label="colon_single",
    )

    # Gate P5: Block 3 cut21 set-level branch-aligned steering on exact locked M2D-L9 a1..b4
    # Absolute performance, controls, and breadth on tail_mean_lp; paired improvement vs Block 2
    # colon_single strictly on MATCHED full_mean_lp window for both arms (fixes scoring-window confound).
    b3_live = _pair_scores("block3", "cut21", "topo_live__branch_single", l9_prim_slices, "tail_mean_lp")
    b3_swap = _pair_scores("block3", "cut21", "topo_live__branch_single_swap", l9_prim_slices, "tail_mean_lp")
    b3_shufs = [_pair_scores("block3", "cut21", f"topo_live__branch_single_shuf_{i}", l9_prim_slices, "tail_mean_lp") for i in range(4)]
    b3_desc = _pair_scores("block3", "cut21", "desc_15d__branch_single", l9_prim_slices, "tail_mean_lp")

    b3_live_full = _pair_scores("block3", "cut21", "topo_live__branch_single", l9_prim_slices, "full_mean_lp")
    b2_single_full = _pair_scores("block2", "cut21", "topo_live__single", l9_prim_slices, "full_mean_lp")
    d_b3_vs_b2_full = paired_diff_summary(b3_live_full[0], b2_single_full[0], boot_w, alpha=0.05)

    b3_live_sets = summary_blocks["block3"]["cut21"]["arms"]["topo_live__branch_single"]["by_set"]
    b3_swap_sets = summary_blocks["block3"]["cut21"]["arms"]["topo_live__branch_single_swap"]["by_set"]
    breadth_passing_sets = [
        s for s in L9_PRIMARY_SETS
        if b3_live_sets[s]["ind"] > 0.55 and b3_swap_sets[s]["ind"] < 0.45
    ]
    gates["P5"] = eval_standard_gate(
        live_p=b3_live,
        swap_p=b3_swap,
        shuf_ps=b3_shufs,
        desc_p=b3_desc,
        l9_group=l9_group,
        boot_w=boot_w,
        ind_lb=0.58,
        ass_lb=0.63,
        same_max=0.75,
        swap_ind_max=0.45,
        swap_ass_max=0.45,
        live_minus_swap_lb=0.12,
        extra_checks={
            "matched_full_branch_minus_colon_single_ci_lb": d_b3_vs_b2_full["ci"][0] > 0.05,
            "breadth_ge_6_of_8": len(breadth_passing_sets) >= 6,
        },
        extra_meta={
            "matched_full_window_branch_minus_colon_single_ind": d_b3_vs_b2_full,
            "matched_full_branch_ind": float(b3_live_full[0].mean()),
            "matched_full_colon_single_ind": float(b2_single_full[0].mean()),
            "breadth_count": len(breadth_passing_sets),
            "breadth_passing_sets": breadth_passing_sets,
        },
    )

    # Gate P6: Historical cut14 continuity (Bonferroni alpha=0.025 -> 97.5% CI; BOTH P6a and P6b required)
    b1_14_k0 = _pair_scores("block1", "cut14", "k0__topo_live__single", b1_prim_slices)
    b1_14_k0_sw = _pair_scores("block1", "cut14", "k0__topo_live__single_swap", b1_prim_slices)
    b1_14_k10 = _pair_scores("block1", "cut14", "k10__topo_live__single", b1_prim_slices)
    b1_14_k0_s = summarize_pair_scores(*b1_14_k0, l9_group, boot_w, alpha=CUT14_ALPHA)
    b1_14_k0_sw_s = summarize_pair_scores(*b1_14_k0_sw, l9_group, boot_w, alpha=CUT14_ALPHA)
    d14_k0_k10 = paired_diff_summary(b1_14_k0[0], b1_14_k10[0], boot_w, alpha=CUT14_ALPHA)
    p6a_checks = {
        "cut14_k0_ind_ci_lb_gt_55": b1_14_k0_s["ind_ci"][0] > 0.55,
        "cut14_k0_swap_lt_45": b1_14_k0_sw_s["ind"] < 0.45,
        "cut14_k0_minus_k10_ci_lb_gt_03": d14_k0_k10["ci"][0] > 0.03,
    }
    p6a = {
        "pass": bool(all(p6a_checks.values())),
        "checks": p6a_checks,
        "k0": b1_14_k0_s,
        "k0_swap": b1_14_k0_sw_s,
        "k0_minus_k10_ind": d14_k0_k10,
    }

    b3_14_live = _pair_scores("block3", "cut14", "topo_live__branch_single", l9_prim_slices)
    b3_14_swap = _pair_scores("block3", "cut14", "topo_live__branch_single_swap", l9_prim_slices)
    b3_14_shufs = [_pair_scores("block3", "cut14", f"topo_live__branch_single_shuf_{i}", l9_prim_slices) for i in range(2)]
    b3_14_desc = _pair_scores("block3", "cut14", "desc_15d__branch_single", l9_prim_slices)
    p6b = eval_standard_gate(
        live_p=b3_14_live,
        swap_p=b3_14_swap,
        shuf_ps=b3_14_shufs,
        desc_p=b3_14_desc,
        l9_group=l9_group,
        boot_w=boot_w,
        ind_lb=0.54,
        ass_lb=0.58,
        same_max=0.75,
        swap_ind_max=0.46,
        swap_ass_max=0.46,
        live_minus_swap_lb=0.08,
        alpha=CUT14_ALPHA,
    )
    gates["P6"] = {
        "pass": bool(p6a["pass"] and p6b["pass"]),
        "alpha": CUT14_ALPHA,
        "P6a": p6a,
        "P6b": p6b,
    }

    # Built-in exact consistency check: Block 3 b4 (stem == "") must match Block 2 b4 single_tok
    b2_idx = meta["arms"]["block2"]["cut21"].index("topo_live__single")
    b3_idx = meta["arms"]["block3"]["cut21"].index("topo_live__branch_single")
    b4_s0, b4_s1 = b2_slices_map["b4"]
    b2_vs_b3_b4_diff = float(
        np.max(
            np.abs(
                arrs["block2__cut21__tail_mean_lp"][b2_idx, :, b4_s0:b4_s1]
                - arrs["block3__cut21__tail_mean_lp"][b3_idx, :, b4_s0:b4_s1]
            )
        )
    )

    n_pass = sum(1 for g in gates.values() if g["pass"])
    return {
        "experiment": "M2D-L15",
        "tier": meta["tier"],
        "seed": SEED,
        "n_boot": n_boot,
        "meta": {
            "revision": meta["revision"],
            "batch_size": meta["batch_size"],
            "lam_diff": meta["lam_diff"],
            "execution_commit": meta["execution_commit"],
            "execution_dirty": meta["execution_dirty"],
            "elapsed_s": meta.get("elapsed_s"),
            "max_tile_copy_spread": meta.get("max_tile_copy_spread"),
            "block2_vs_block3_b4_single_max_diff": b2_vs_b3_b4_diff,
            "bundle_lock": meta["bundle_lock"],
            "parity": meta["parity"],
            "token_info": meta["token_info"],
            "cal_geom": meta["cal_geom"],
        },
        "gates": gates,
        "gate_summary": {
            "passed": n_pass,
            "total": len(gates),
            "verdicts": {k: v["pass"] for k, v in gates.items()},
        },
        "blocks": summary_blocks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("mol_npz", type=Path)
    ap.add_argument("out_json", type=Path)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    res = analyze_run(args.raw_dir.resolve(), args.mol_npz.resolve(), n_boot=args.n_boot)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, sort_keys=True, indent=2, allow_nan=False) + "\n")
    gs = res["gate_summary"]
    print(f"[M2D-L15 analyze] {gs['passed']}/{gs['total']} gates PASS: {gs['verdicts']}", flush=True)


if __name__ == "__main__":
    main()
