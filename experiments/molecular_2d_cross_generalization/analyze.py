"""Offline deterministic analyzer for M2D-L16 (zero GPU dependency)."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SEED = 20261220
N_BOOT = 9999
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
GROUP_NAMES = ("2-3", "2-4", "3-4")
BLOCK1_PRIMARY_SETS = ("d_prim", "d_alt", "d_num")
BLOCK1_ALL_SETS = ("d_prim", "d_alt", "d_num", "d_fam")
L9_PRIMARY_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4")
L9_ALL_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar")
K_VALUES = (0, 1, 3, 6, 10)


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
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return ranks

    rx, ry = _rank(x), _rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return 0.0 if denom <= 1e-15 else float(np.dot(rx, ry) / denom)


def stratified_boot_weights(strata: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata, dtype=np.int32)
    n_p = len(strata)
    parts = [rng.choice(np.where(strata == u)[0], size=(n_boot, int((strata == u).sum())), replace=True) for u in np.unique(strata)]
    boot_idx = np.concatenate(parts, axis=1)
    W = np.zeros((n_boot, n_p), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot, dtype=np.int32), n_p)
    np.add.at(W, (rows, boot_idx.ravel()), 1.0 / float(n_p))
    return W


def ci_from_draws(vals: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    return float(np.quantile(vals, alpha / 2.0)), float(np.quantile(vals, 1.0 - alpha / 2.0))


def score_triplets_per_pair(
    lp_arm: np.ndarray, lp_base: np.ndarray, slices: list[tuple[int, int]], group: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_p = len(group)
    n_s = len(slices)
    cal = (lp_arm.astype(np.float64) - lp_base.astype(np.float64)[None, :]).reshape(n_p, 2, -1)
    a_idx = SITES[group, 0]
    b_idx = SITES[group, 1]
    rows = np.arange(n_p)
    ind_acc = np.zeros(n_p, dtype=np.float64)
    ass_acc = np.zeros(n_p, dtype=np.float64)
    same_acc = np.zeros(n_p, dtype=np.float64)
    for s0, s1 in slices:
        sub = cal[:, :, s0:s1]
        da = sub[rows, 0, a_idx] - sub[rows, 0, b_idx]
        db = sub[rows, 1, b_idx] - sub[rows, 1, a_idx]
        ind_acc += 0.5 * (credit(da) + credit(db))
        ass_acc += credit(da + db)
        same_acc += same_choice_credit(da, db)
    return ind_acc / float(n_s), ass_acc / float(n_s), same_acc / float(n_s)


def summarize_pair_scores(
    ind_p: np.ndarray, ass_p: np.ndarray, same_p: np.ndarray, group: np.ndarray, boot_w: np.ndarray, alpha: float = 0.05
) -> dict:
    draws = boot_w @ np.column_stack([ind_p, ass_p, same_p])
    ind_ci = ci_from_draws(draws[:, 0], alpha=alpha)
    ass_ci = ci_from_draws(draws[:, 1], alpha=alpha)
    same_ci = ci_from_draws(draws[:, 2], alpha=alpha)
    by_g = {}
    for gi, gn in enumerate(GROUP_NAMES):
        m = group == gi
        by_g[gn] = {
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


def paired_diff_summary(a_p: np.ndarray, b_p: np.ndarray, boot_w: np.ndarray, alpha: float = 0.05) -> dict:
    d = a_p - b_p
    lo, hi = ci_from_draws(boot_w @ d, alpha=alpha)
    return {"diff": float(d.mean()), "ci": [lo, hi], "alpha": alpha}


def score_oracle_3(lp_3: np.ndarray, lp_base: np.ndarray, slices: list[tuple[int, int]]) -> dict:
    cal = lp_3.astype(np.float64) - lp_base.astype(np.float64)[None, :]
    ind_g = np.zeros(3, dtype=np.float64)
    ass_g = np.zeros(3, dtype=np.float64)
    same_g = np.zeros(3, dtype=np.float64)
    for s0, s1 in slices:
        sub = cal[:, s0:s1]
        for gi, (a, b) in enumerate(SITES):
            da = float(sub[a, a] - sub[a, b])
            db = float(sub[b, b] - sub[b, a])
            ind_g[gi] += 0.5 * (float(credit(da)) + float(credit(db)))
            ass_g[gi] += float(credit(da + db))
            same_g[gi] += float(same_choice_credit(da, db))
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
    group: np.ndarray,
    boot_w: np.ndarray,
    ind_lb: float,
    ass_lb: float,
    same_max: float,
    swap_ind_max: float,
    swap_ass_max: float,
    live_minus_swap_lb: float,
    extra_checks: dict[str, bool] | None = None,
    extra_meta: dict | None = None,
) -> dict:
    live_s = summarize_pair_scores(*live_p, group, boot_w, alpha=0.05)
    swap_s = summarize_pair_scores(*swap_p, group, boot_w, alpha=0.05)
    desc_s = summarize_pair_scores(*desc_p, group, boot_w, alpha=0.05)

    shuf_inds = np.stack([p[0] for p in shuf_ps], axis=0)
    shuf_asss = np.stack([p[1] for p in shuf_ps], axis=0)
    shuf_mean_ind_p = shuf_inds.mean(axis=0)
    shuf_max_ind = float(shuf_inds.mean(axis=1).max())
    shuf_max_ass = float(shuf_asss.mean(axis=1).max())

    d_swap = paired_diff_summary(live_p[0], swap_p[0], boot_w, alpha=0.05)
    d_shuf = paired_diff_summary(live_p[0], shuf_mean_ind_p, boot_w, alpha=0.05)
    d_desc = paired_diff_summary(live_p[0], desc_p[0], boot_w, alpha=0.05)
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
    if extra_checks:
        checks.update(extra_checks)
    out = {"pass": bool(all(checks.values())), "checks": checks, "live": live_s, "swap": swap_s, "diffs": diffs}
    if extra_meta:
        out["extra"] = extra_meta
    return out


def analyze_run(raw_dir: Path, mol_path: Path, n_boot: int = N_BOOT) -> dict:
    meta = json.loads((raw_dir / "run_meta.json").read_bytes())
    arrs = dict(np.load(raw_dir / "part_cross_gen.npz"))
    for k, v in arrs.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in part_cross_gen.npz[{k}]")

    expected_mol_sha = meta.get("bundle_lock", {}).get("molecular_l16_sha256")
    if expected_mol_sha and digest(mol_path) != expected_mol_sha:
        raise ValueError(f"molecular_l16.npz SHA mismatch vs run_meta.json: expected {expected_mol_sha}")
    if float(meta.get("max_tile_copy_spread", 0.0)) > 1e-6:
        raise ValueError(f"Tile copy spread exceeded 1e-6: {meta.get('max_tile_copy_spread')}")

    mol = dict(np.load(mol_path))
    groups = {"l16": mol["l16_group"].astype(np.int32), "l9": mol["l9_group"].astype(np.int32)}
    boot_ws = {
        "l16": stratified_boot_weights(mol["l16_cell"].astype(np.int32), n_boot=n_boot, seed=SEED),
        "l9": stratified_boot_weights(mol["l9_cell"].astype(np.int32), n_boot=n_boot, seed=SEED),
    }

    def _pair_scores(mkey: str, panel: str, block: str, cut: str, arm: str, slices: list[tuple[int, int]], metric: str = "tail_mean_lp"):
        arms = meta["models"][mkey]["arms"][cut][f"{panel}__{block}"]
        idx = arms.index(arm)
        lp = arrs[f"{mkey}__{panel}__{block}__{cut}__{metric}"][idx]
        base = arrs[f"{mkey}__{block}__unpatched__{metric}"][0]
        return score_triplets_per_pair(lp, base, slices, groups[panel])

    def _oracle_scores(mkey: str, block: str, cut: str, oname: str, slices: list[tuple[int, int]], metric: str = "tail_mean_lp"):
        lp3 = arrs[f"{mkey}__{block}__{cut}__oracle_{oname}__{metric}"]
        base = arrs[f"{mkey}__{block}__unpatched__{metric}"][0]
        return score_oracle_3(lp3, base, slices)

    summary_models: dict = {}
    b2_vs_b3_b4_diffs: dict[str, float] = {}

    for mkey, mmeta in meta["models"].items():
        ti = mmeta["token_info"]
        b1_smap = {k: tuple(v) for k, v in ti["block1_set_slices"].items()}
        b2_smap = {k: tuple(v) for k, v in ti["block2_set_slices"].items()}
        b1_prim = [b1_smap[s] for s in BLOCK1_PRIMARY_SETS]
        l9_prim = [b2_smap[s] for s in L9_PRIMARY_SETS]

        m_out: dict = {"cuts": {}, "plane_angles": mmeta["plane_angles"], "cal_geom": mmeta["cal_geom"], "parity": mmeta["parity"]}
        for cut in [f"cut{L}" for L in mmeta["layers"]]:
            c_out: dict = {"oracles": {"block1": {}, "block2": {}, "block3": {}}, "panels": {}}
            # Oracles
            for oname in mmeta["oracles"][cut]["block1"]:
                c_out["oracles"]["block1"][oname] = {
                    "pooled_3_unfamiliar": _oracle_scores(mkey, "block1", cut, oname, b1_prim),
                    "by_set": {s: _oracle_scores(mkey, "block1", cut, oname, [b1_smap[s]]) for s in BLOCK1_ALL_SETS},
                }
            for blk in ("block2", "block3"):
                for oname in mmeta["oracles"][cut][blk]:
                    c_out["oracles"][blk][oname] = {
                        "pooled_8_unfamiliar": _oracle_scores(mkey, blk, cut, oname, l9_prim),
                        "by_set": {s: _oracle_scores(mkey, blk, cut, oname, [b2_smap[s]]) for s in L9_ALL_SETS},
                    }
            # Molecular arms by panel & block
            for key_pb, arm_list in mmeta["arms"][cut].items():
                pname, blk = key_pb.split("__")
                p_dict = c_out["panels"].setdefault(pname, {})
                b_dict = p_dict.setdefault(blk, {})
                smap = b1_smap if blk == "block1" else b2_smap
                prim_sl = b1_prim if blk == "block1" else l9_prim
                all_sets = BLOCK1_ALL_SETS if blk == "block1" else L9_ALL_SETS
                pool_key = "pooled_3_unfamiliar" if blk == "block1" else "pooled_8_unfamiliar"
                for aname in arm_list:
                    p_t = _pair_scores(mkey, pname, blk, cut, aname, prim_sl, "tail_mean_lp")
                    p_f = _pair_scores(mkey, pname, blk, cut, aname, prim_sl, "full_mean_lp")
                    p_s = _pair_scores(mkey, pname, blk, cut, aname, prim_sl, "tail_sum_lp")
                    b_dict[aname] = {
                        pool_key: summarize_pair_scores(*p_t, groups[pname], boot_ws[pname]),
                        f"{pool_key}_full_mean_lp": summarize_pair_scores(*p_f, groups[pname], boot_ws[pname]),
                        f"{pool_key}_tail_sum_lp": summarize_pair_scores(*p_s, groups[pname], boot_ws[pname]),
                        "by_set": {
                            s: summarize_pair_scores(*_pair_scores(mkey, pname, blk, cut, aname, [smap[s]]), groups[pname], boot_ws[pname])
                            for s in all_sets
                        },
                    }
            # Built-in exact b4 check wherever both block2 single & block3 branch_single ran
            for pname in ("l16", "l9"):
                if f"{pname}__block2" in mmeta["arms"][cut] and f"{pname}__block3" in mmeta["arms"][cut]:
                    b2_a = mmeta["arms"][cut][f"{pname}__block2"]
                    b3_a = mmeta["arms"][cut][f"{pname}__block3"]
                    if "topo_live__single" in b2_a and "topo_live__branch_single" in b3_a:
                        i2 = b2_a.index("topo_live__single")
                        i3 = b3_a.index("topo_live__branch_single")
                        s0, s1 = b2_smap["b4"]
                        diff = float(
                            np.max(
                                np.abs(
                                    arrs[f"{mkey}__{pname}__block2__{cut}__tail_mean_lp"][i2, :, s0:s1]
                                    - arrs[f"{mkey}__{pname}__block3__{cut}__tail_mean_lp"][i3, :, s0:s1]
                                )
                            )
                        )
                        b2_vs_b3_b4_diffs[f"{mkey}__{pname}__{cut}"] = diff
            m_out["cuts"][cut] = c_out
        summary_models[mkey] = m_out

    # ---- Evaluate the 6 Preregistered Gates (exact 1-to-1 match with PROTOCOL.md §4) ----
    gates: dict = {}

    def _smap_for(mkey: str, blk: str):
        ti = meta["models"][mkey]["token_info"]
        raw = ti["block1_set_slices"] if blk == "block1" else ti["block2_set_slices"]
        return {k: tuple(v) for k, v in raw.items()}

    def _eval_branch_gate(mkey: str, panel: str, cut: str, ind_lb: float, ass_lb: float, dswap_lb: float, full_gain_lb: float, min_breadth: int) -> dict:
        smap = _smap_for(mkey, "block3")
        prim = [smap[s] for s in L9_PRIMARY_SETS]
        live_p = _pair_scores(mkey, panel, "block3", cut, "topo_live__branch_single", prim, "tail_mean_lp")
        swap_p = _pair_scores(mkey, panel, "block3", cut, "topo_live__branch_single_swap", prim, "tail_mean_lp")
        shuf_ps = [_pair_scores(mkey, panel, "block3", cut, f"topo_live__branch_single_shuf_{i}", prim, "tail_mean_lp") for i in range(4)]
        desc_p = _pair_scores(mkey, panel, "block3", cut, "desc_15d__branch_single", prim, "tail_mean_lp")

        live_full = _pair_scores(mkey, panel, "block3", cut, "topo_live__branch_single", prim, "full_mean_lp")
        b2_full = _pair_scores(mkey, panel, "block2", cut, "topo_live__single", prim, "full_mean_lp")
        d_full = paired_diff_summary(live_full[0], b2_full[0], boot_ws[panel], alpha=0.05)

        b3_dict = summary_models[mkey]["cuts"][cut]["panels"][panel]["block3"]
        l_sets = b3_dict["topo_live__branch_single"]["by_set"]
        sw_sets = b3_dict["topo_live__branch_single_swap"]["by_set"]
        passing_sets = [s for s in L9_PRIMARY_SETS if l_sets[s]["ind"] > 0.55 and sw_sets[s]["ind"] < 0.45]

        return eval_standard_gate(
            live_p=live_p, swap_p=swap_p, shuf_ps=shuf_ps, desc_p=desc_p,
            group=groups[panel], boot_w=boot_ws[panel],
            ind_lb=ind_lb, ass_lb=ass_lb, same_max=0.75,
            swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=dswap_lb,
            extra_checks={
                "matched_full_branch_minus_colon_single_ci_lb": d_full["ci"][0] > full_gain_lb,
                f"breadth_ge_{min_breadth}_of_8": len(passing_sets) >= min_breadth,
            },
            extra_meta={
                "matched_full_window_branch_minus_colon_single_ind": d_full,
                "matched_full_branch_ind": float(live_full[0].mean()),
                "matched_full_colon_single_ind": float(b2_full[0].mean()),
                "breadth_count": len(passing_sets),
                "breadth_passing_sets": passing_sets,
            },
        )

    # Gate G1: Qwen2.5-7B cut21 L16_FRESH Block 1 K=0
    q_b1_prim = [_smap_for("qwen", "block1")[s] for s in BLOCK1_PRIMARY_SETS]
    gates["G1"] = eval_standard_gate(
        live_p=_pair_scores("qwen", "l16", "block1", "cut21", "k0__topo_live__single", q_b1_prim),
        swap_p=_pair_scores("qwen", "l16", "block1", "cut21", "k0__topo_live__single_swap", q_b1_prim),
        shuf_ps=[_pair_scores("qwen", "l16", "block1", "cut21", f"k0__topo_live__single_shuf_{i}", q_b1_prim) for i in range(4)],
        desc_p=_pair_scores("qwen", "l16", "block1", "cut21", "k0__desc_15d__single", q_b1_prim),
        group=groups["l16"], boot_w=boot_ws["l16"],
        ind_lb=0.60, ass_lb=0.65, same_max=0.70, swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=0.15,
    )

    # Gate G2: Qwen2.5-7B cut21 L16_FRESH Block 3 a1..b4
    gates["G2"] = _eval_branch_gate("qwen", "l16", "cut21", 0.58, 0.63, 0.12, 0.05, 6)

    # Gate G3: OLMo-2-7B cut24 L16_FRESH Block 1 K=0
    o_b1_prim = [_smap_for("olmo2", "block1")[s] for s in BLOCK1_PRIMARY_SETS]
    o_k0 = _pair_scores("olmo2", "l16", "block1", "cut24", "k0__topo_live__single", o_b1_prim)
    gates["G3"] = eval_standard_gate(
        live_p=o_k0,
        swap_p=_pair_scores("olmo2", "l16", "block1", "cut24", "k0__topo_live__single_swap", o_b1_prim),
        shuf_ps=[_pair_scores("olmo2", "l16", "block1", "cut24", f"k0__topo_live__single_shuf_{i}", o_b1_prim) for i in range(4)],
        desc_p=_pair_scores("olmo2", "l16", "block1", "cut24", "k0__desc_15d__single", o_b1_prim),
        group=groups["l16"], boot_w=boot_ws["l16"],
        ind_lb=0.58, ass_lb=0.63, same_max=0.75, swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=0.12,
    )

    # Gate G4: OLMo-2-7B cut24 L16_FRESH Block 1 position-matched K decay
    o_k10 = _pair_scores("olmo2", "l16", "block1", "cut24", "k10__topo_live__single", o_b1_prim)
    d_o_ind = paired_diff_summary(o_k0[0], o_k10[0], boot_ws["l16"], alpha=0.05)
    d_o_ass = paired_diff_summary(o_k0[1], o_k10[1], boot_ws["l16"], alpha=0.05)
    o_b1_arms = summary_models["olmo2"]["cuts"]["cut24"]["panels"]["l16"]["block1"]
    o_curve_ind = np.array([o_b1_arms[f"k{k}__topo_live__single"]["pooled_3_unfamiliar"]["ind"] for k in K_VALUES], dtype=np.float64)
    o_curve_ass = np.array([o_b1_arms[f"k{k}__topo_live__single"]["pooled_3_unfamiliar"]["ass"] for k in K_VALUES], dtype=np.float64)
    rho_o = spearman_rho(np.array(K_VALUES, dtype=np.float64), o_curve_ind)
    g4_checks = {
        "gate_g3_pass": gates["G3"]["pass"],
        "ind_k0_minus_k10_ci_lb_gt_05": d_o_ind["ci"][0] > 0.05,
        "ass_k0_minus_k10_ci_lb_gt_05": d_o_ass["ci"][0] > 0.05,
        "spearman_rho_lt_0": rho_o < 0.0,
    }
    gates["G4"] = {
        "pass": bool(all(g4_checks.values())),
        "checks": g4_checks,
        "k_values": list(K_VALUES),
        "curve_ind": [float(v) for v in o_curve_ind],
        "curve_ass": [float(v) for v in o_curve_ass],
        "spearman_rho_ind": rho_o,
        "k0_minus_k10_ind": d_o_ind,
        "k0_minus_k10_ass": d_o_ass,
    }

    # Gate G5: OLMo-2-7B cut24 L16_FRESH Block 3 a1..b4
    gates["G5"] = _eval_branch_gate("olmo2", "l16", "cut24", 0.56, 0.61, 0.10, 0.04, 5)

    # Gate G6: OLMo-2-7B cut24 Locked L9 Block 3 a1..b4
    gates["G6"] = _eval_branch_gate("olmo2", "l9", "cut24", 0.56, 0.61, 0.10, 0.04, 5)

    n_pass = sum(1 for g in gates.values() if g["pass"])
    return {
        "experiment": "M2D-L16",
        "tier": meta["tier"],
        "seed": SEED,
        "n_boot": n_boot,
        "meta": {
            "batch_size": meta["batch_size"],
            "lam_diff": meta["lam_diff"],
            "execution_commit": meta["execution_commit"],
            "execution_dirty": meta["execution_dirty"],
            "elapsed_s": meta.get("elapsed_s"),
            "max_tile_copy_spread": meta.get("max_tile_copy_spread"),
            "block2_vs_block3_b4_single_max_diffs": b2_vs_b3_b4_diffs,
            "bundle_lock": meta["bundle_lock"],
        },
        "gates": gates,
        "gate_summary": {"passed": n_pass, "total": len(gates), "verdicts": {k: v["pass"] for k, v in gates.items()}},
        "models": summary_models,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("mol_l16_npz", type=Path)
    ap.add_argument("out_json", type=Path)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    res = analyze_run(args.raw_dir.resolve(), args.mol_l16_npz.resolve(), n_boot=args.n_boot)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, sort_keys=True, indent=2, allow_nan=False) + "\n")
    gs = res["gate_summary"]
    print(f"[M2D-L16 analyze] {gs['passed']}/{gs['total']} gates PASS: {gs['verdicts']}", flush=True)


if __name__ == "__main__":
    main()
