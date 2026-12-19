"""Offline deterministic analyzer for M2D-L17 (zero GPU dependency)."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SEED = 20261221
N_BOOT = 9999
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
GROUP_NAMES = ("2-3", "2-4", "3-4")
L9_PRIMARY_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4")
L9_ALL_SETS = ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar")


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


def stratified_boot_weights(strata: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata, dtype=np.int32)
    n_p = len(strata)
    parts = [
        rng.choice(np.where(strata == u)[0], size=(n_boot, int((strata == u).sum())), replace=True)
        for u in np.unique(strata)
    ]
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


def analyze_run(raw_dir: Path, mol_path: Path, n_boot: int = N_BOOT) -> dict:
    meta = json.loads((raw_dir / "run_meta.json").read_bytes())
    arrs = dict(np.load(raw_dir / "part_wording_blind.npz"))
    for k, v in arrs.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in part_wording_blind.npz[{k}]")

    expected_mol_sha = meta.get("bundle_lock", {}).get("molecular_l17_sha256")
    if expected_mol_sha and digest(mol_path) != expected_mol_sha:
        raise ValueError(f"molecular_l17.npz SHA mismatch vs run_meta.json: expected {expected_mol_sha}")
    if float(meta.get("max_tile_copy_spread", 0.0)) > 1e-6:
        raise ValueError(f"Tile copy spread exceeded 1e-6: {meta.get('max_tile_copy_spread')}")

    mol = dict(np.load(mol_path))
    group = mol["l16_group"].astype(np.int32)
    boot_w = stratified_boot_weights(mol["l16_cell"].astype(np.int32), n_boot=n_boot, seed=SEED)

    def _pair_scores(mkey: str, bucket: str, arm: str, slices: list[tuple[int, int]], metric: str = "full_mean_lp"):
        arms = meta["models"][mkey]["arms"][bucket]
        idx = arms.index(arm)
        lp = arrs[f"{mkey}__{bucket}__{metric}"][idx]
        unp_blk = "block2" if bucket == "block2_wording_blind" else "block3"
        base = arrs[f"{mkey}__{unp_blk}__unpatched__{metric}"][0]
        return score_triplets_per_pair(lp, base, slices, group)

    summary_models: dict = {}
    b2_vs_b3_b4_diffs: dict[str, float] = {}

    for mkey, mmeta in meta["models"].items():
        ti = mmeta["token_info"]
        smap = {k: tuple(v) for k, v in ti["block2_set_slices"].items()}
        prim_sl = [smap[s] for s in L9_PRIMARY_SETS]

        oracles_out = {}
        for oname in mmeta["oracles"]:
            unp_blk = "block3" if oname == "block3_branch_single" else "block2"
            met = "tail_mean_lp" if oname == "block3_branch_single" else "full_mean_lp"
            lp3 = arrs[f"{mkey}__oracle__{oname}__{met}"]
            base = arrs[f"{mkey}__{unp_blk}__unpatched__{met}"][0]
            oracles_out[oname] = {
                "metric": met,
                "pooled_8_unfamiliar": score_oracle_3(lp3, base, prim_sl),
                "by_set": {s: score_oracle_3(lp3, base, [smap[s]]) for s in L9_ALL_SETS},
            }

        arms_out: dict = {"block2_wording_blind": {}, "block3_branch_ref": {}}
        for bucket in ("block2_wording_blind", "block3_branch_ref"):
            for aname in mmeta["arms"][bucket]:
                p_f = _pair_scores(mkey, bucket, aname, prim_sl, "full_mean_lp")
                p_t = _pair_scores(mkey, bucket, aname, prim_sl, "tail_mean_lp")
                p_s = _pair_scores(mkey, bucket, aname, prim_sl, "full_sum_lp")
                by_set_met = "full_mean_lp" if bucket == "block2_wording_blind" else "tail_mean_lp"
                arms_out[bucket][aname] = {
                    "pooled_8_unfamiliar_full_mean_lp": summarize_pair_scores(*p_f, group, boot_w),
                    "pooled_8_unfamiliar_tail_mean_lp": summarize_pair_scores(*p_t, group, boot_w),
                    "pooled_8_unfamiliar_full_sum_lp": summarize_pair_scores(*p_s, group, boot_w),
                    "by_set_metric": by_set_met,
                    "by_set": {
                        s: summarize_pair_scores(*_pair_scores(mkey, bucket, aname, [smap[s]], by_set_met), group, boot_w)
                        for s in L9_ALL_SETS
                    },
                }

        # Self-consistency check: b4 colon_single vs Block 3 branch_single must be exact 0.0
        i2 = mmeta["arms"]["block2_wording_blind"].index("colon_single__topo_live")
        i3 = mmeta["arms"]["block3_branch_ref"].index("topo_live__branch_single")
        s0, s1 = smap["b4"]
        b2_vs_b3_b4_diffs[mkey] = float(
            np.max(
                np.abs(
                    arrs[f"{mkey}__block2_wording_blind__full_mean_lp"][i2, :, s0:s1]
                    - arrs[f"{mkey}__block3_branch_ref__full_mean_lp"][i3, :, s0:s1]
                )
            )
        )

        # Diagnostic paired diffs: frame_transport vs generic_mean_stream & vs topo_static_e2e
        ft_p = _pair_scores(mkey, "block2_wording_blind", "frame_transport__topo_live", prim_sl, "full_mean_lp")
        gm_p = _pair_scores(mkey, "block2_wording_blind", "generic_mean_stream__topo_live", prim_sl, "full_mean_lp")
        fe_p = _pair_scores(mkey, "block2_wording_blind", "frame_transport__topo_static_e2e", prim_sl, "full_mean_lp")
        diag_diffs = {
            "frame_transport_minus_generic_mean_ind": paired_diff_summary(ft_p[0], gm_p[0], boot_w),
            "frame_transport_minus_generic_mean_ass": paired_diff_summary(ft_p[1], gm_p[1], boot_w),
            "frame_transport_live_minus_static_e2e_ind": paired_diff_summary(ft_p[0], fe_p[0], boot_w),
        }

        summary_models[mkey] = {
            "primary_cut": mmeta["primary_cut"],
            "diag_cut": mmeta["diag_cut"],
            "cascade_primary": mmeta["cascade_primary"],
            "atlas_stats": mmeta["atlas_stats"],
            "field_norm_diagnostics": mmeta["field_norm_diagnostics"],
            "frame_vs_branch_angles": mmeta["frame_vs_branch_angles"],
            "parity": mmeta["parity"],
            "oracles": oracles_out,
            "arms": arms_out,
            "diagnostic_diffs": diag_diffs,
        }

    # ---- Evaluate the 6 Preregistered Gates (exact 1-to-1 match with PROTOCOL.md §4) ----
    def _eval_wording_blind_gate(mkey: str, prefix: str) -> dict:
        smap = {k: tuple(v) for k, v in meta["models"][mkey]["token_info"]["block2_set_slices"].items()}
        prim_sl = [smap[s] for s in L9_PRIMARY_SETS]
        live_p = _pair_scores(mkey, "block2_wording_blind", f"{prefix}__topo_live", prim_sl, "full_mean_lp")
        swap_p = _pair_scores(mkey, "block2_wording_blind", f"{prefix}__topo_live_swap", prim_sl, "full_mean_lp")
        shuf_ps = [_pair_scores(mkey, "block2_wording_blind", f"{prefix}__topo_live_shuf_{i}", prim_sl, "full_mean_lp") for i in range(4)]
        desc_p = _pair_scores(mkey, "block2_wording_blind", f"{prefix}__desc_15d", prim_sl, "full_mean_lp")
        col_p = _pair_scores(mkey, "block2_wording_blind", "colon_single__topo_live", prim_sl, "full_mean_lp")

        live_s = summarize_pair_scores(*live_p, group, boot_w)
        swap_s = summarize_pair_scores(*swap_p, group, boot_w)
        desc_s = summarize_pair_scores(*desc_p, group, boot_w)

        shuf_inds = np.stack([p[0] for p in shuf_ps], axis=0)
        shuf_asss = np.stack([p[1] for p in shuf_ps], axis=0)
        shuf_mean_ind_p = shuf_inds.mean(axis=0)
        shuf_max_ind = float(shuf_inds.mean(axis=1).max())
        shuf_max_ass = float(shuf_asss.mean(axis=1).max())

        d_swap = paired_diff_summary(live_p[0], swap_p[0], boot_w)
        d_shuf = paired_diff_summary(live_p[0], shuf_mean_ind_p, boot_w)
        d_desc = paired_diff_summary(live_p[0], desc_p[0], boot_w)
        d_col = paired_diff_summary(live_p[0], col_p[0], boot_w)
        min_c = min(live_s["by_contrast"][g]["ind"] for g in GROUP_NAMES)

        l_sets = summary_models[mkey]["arms"]["block2_wording_blind"][f"{prefix}__topo_live"]["by_set"]
        sw_sets = summary_models[mkey]["arms"]["block2_wording_blind"][f"{prefix}__topo_live_swap"]["by_set"]
        passing_sets = [s for s in L9_PRIMARY_SETS if l_sets[s]["ind"] > 0.55 and sw_sets[s]["ind"] < 0.45]

        checks = {
            "ind_ci_lb_gt_56": live_s["ind_ci"][0] > 0.56,
            "ass_ci_lb_gt_60": live_s["ass_ci"][0] > 0.60,
            "all_contrasts_gt_50": min_c > 0.50,
            "same_choice_lt_75": live_s["same_choice"] < 0.75,
            "swap_ind_lt_45": swap_s["ind"] < 0.45,
            "swap_ass_lt_45": swap_s["ass"] < 0.45,
            "live_minus_swap_ci_lb_gt_10": d_swap["ci"][0] > 0.10,
            "live_gt_max_shuffle_ind": live_s["ind"] > shuf_max_ind,
            "live_gt_max_shuffle_ass": live_s["ass"] > shuf_max_ass,
            "live_minus_mean_shuffle_ci_lb_gt_0": d_shuf["ci"][0] > 0.0,
            "live_minus_desc_ci_lb_gt_0": d_desc["ci"][0] > 0.0,
            "matched_full_minus_colon_single_ci_lb_gt_04": d_col["ci"][0] > 0.04,
            "breadth_ge_5_of_8": len(passing_sets) >= 5,
        }
        return {
            "pass": bool(all(checks.values())),
            "checks": checks,
            "live": live_s,
            "swap": swap_s,
            "diffs": {
                "live_minus_swap_ind": d_swap,
                "live_minus_mean_shuffle_ind": d_shuf,
                "live_minus_desc_ind": d_desc,
                "matched_full_minus_colon_single_ind": d_col,
                "colon_single_ind": float(col_p[0].mean()),
                "max_shuffle_ind": shuf_max_ind,
                "max_shuffle_ass": shuf_max_ass,
                "desc_ind": desc_s["ind"],
            },
            "breadth_count": len(passing_sets),
            "breadth_passing_sets": passing_sets,
        }

    def _eval_living_vs_static_e2e_gate(mkey: str) -> dict:
        smap = {k: tuple(v) for k, v in meta["models"][mkey]["token_info"]["block3_set_slices"].items()}
        prim_sl = [smap[s] for s in L9_PRIMARY_SETS]
        live_p = _pair_scores(mkey, "block3_branch_ref", "topo_live__branch_single", prim_sl, "tail_mean_lp")
        e2e_p = _pair_scores(mkey, "block3_branch_ref", "topo_static_e2e__branch_single", prim_sl, "tail_mean_lp")
        fix_p = _pair_scores(mkey, "block3_branch_ref", "topo_static_full__branch_single", prim_sl, "tail_mean_lp")
        live_s = summarize_pair_scores(*live_p, group, boot_w)
        e2e_s = summarize_pair_scores(*e2e_p, group, boot_w)
        fix_s = summarize_pair_scores(*fix_p, group, boot_w)
        d_ind = paired_diff_summary(live_p[0], e2e_p[0], boot_w)
        d_ass = paired_diff_summary(live_p[1], e2e_p[1], boot_w)
        checks = {
            "topo_live_ind_gt_65": live_s["ind"] > 0.65,
            "topo_live_gt_static_e2e_ind": live_s["ind"] > e2e_s["ind"],
            "live_minus_static_e2e_ind_ci_lb_gt_0": d_ind["ci"][0] > 0.0,
            "live_minus_static_e2e_ass_ci_lb_gt_0": d_ass["ci"][0] > 0.0,
        }
        return {
            "pass": bool(all(checks.values())),
            "checks": checks,
            "topo_live": live_s,
            "topo_static_e2e": e2e_s,
            "topo_static_full": fix_s,
            "live_minus_static_e2e_ind": d_ind,
            "live_minus_static_e2e_ass": d_ass,
        }

    gates = {
        "W1": _eval_wording_blind_gate("qwen", "colon_cascade"),
        "W2": _eval_wording_blind_gate("qwen", "frame_transport"),
        "W3": _eval_wording_blind_gate("olmo2", "colon_cascade"),
        "W4": _eval_wording_blind_gate("olmo2", "frame_transport"),
        "W5": _eval_living_vs_static_e2e_gate("qwen"),
        "W6": _eval_living_vs_static_e2e_gate("olmo2"),
    }
    n_pass = sum(1 for g in gates.values() if g["pass"])

    return {
        "experiment": "M2D-L17",
        "tier": meta["tier"],
        "seed": SEED,
        "n_boot": n_boot,
        "meta": {
            "batch_size": meta["batch_size"],
            "lam_diff": meta["lam_diff"],
            "tau_primary": meta["tau_primary"],
            "alpha_cascade": meta["alpha_cascade"],
            "alpha_field_primary": meta["alpha_field_primary"],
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
    ap.add_argument("mol_l17_npz", type=Path)
    ap.add_argument("out_json", type=Path)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    res = analyze_run(args.raw_dir.resolve(), args.mol_l17_npz.resolve(), n_boot=args.n_boot)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, sort_keys=True, indent=2, allow_nan=False) + "\n")
    gs = res["gate_summary"]
    print(f"[M2D-L17 analyze] {gs['passed']}/{gs['total']} gates PASS: {gs['verdicts']}", flush=True)


if __name__ == "__main__":
    main()
