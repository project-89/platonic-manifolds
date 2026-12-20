"""Deterministic offline analyzer for M2D-L19B (Two-Tier Verdict + 2x2 Molecular-vs-Wording Attribution)."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_wording_blind_v2.analyze import (
    BROADER_ALL_SETS,
    BROADER_FAMILY_NAMES,
    BROADER_PRIMARY_SETS,
    GROUP_NAMES,
    paired_diff_summary,
    score_oracle_3,
    score_triplets_per_pair,
    stratified_boot_weights,
    summarize_pair_scores,
)

SEED = 20261224
N_BOOT = 9999


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_run(raw_dir: Path, mol_path: Path, n_boot: int = N_BOOT) -> dict:
    meta = json.loads((raw_dir / "run_meta.json").read_bytes())
    arrs = dict(np.load(raw_dir / "part_broader_scaffolds.npz"))
    for k, v in arrs.items():
        if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in part_broader_scaffolds.npz[{k}]")

    expected_mol_sha = meta.get("bundle_lock", {}).get("molecular_l19b_sha256")
    if expected_mol_sha and digest(mol_path) != expected_mol_sha:
        raise ValueError(f"molecular_l19b.npz SHA mismatch vs run_meta.json: expected {expected_mol_sha}")
    if float(meta.get("max_tile_copy_spread", 0.0)) > 1e-6:
        raise ValueError(f"Tile copy spread exceeded 1e-6: {meta.get('max_tile_copy_spread')}")

    mol = dict(np.load(mol_path))
    panel_meta = {
        "l19_fresh": {
            "group": mol["l19_group"].astype(np.int32),
            "family": mol["l19_family"].astype(np.int32),
            "cell": mol["l19_cell"].astype(np.int32),
            "boot_w": stratified_boot_weights(mol["l19_cell"].astype(np.int32), n_boot=n_boot, seed=SEED),
        },
        "l18_broader": {
            "group": mol["l18_group"].astype(np.int32),
            "family": mol["l18_family"].astype(np.int32),
            "cell": mol["l18_cell"].astype(np.int32),
            "boot_w": stratified_boot_weights(mol["l18_cell"].astype(np.int32), n_boot=n_boot, seed=SEED + 1),
        },
    }

    def _pair_scores(mkey: str, pkey: str, arm: str, slices: list[tuple[int, int]], metric: str = "full_mean_lp"):
        mmeta = meta["models"][mkey]
        arms = mmeta["arms"][pkey]
        idx = arms.index(arm)
        wkey = mmeta["arm_wordings"][pkey][arm]
        lp = arrs[f"{mkey}__{pkey}__{metric}"][idx]
        base = arrs[f"{mkey}__{wkey}__unpatched__{metric}"][0]
        return score_triplets_per_pair(lp, base, slices, panel_meta[pkey]["group"])

    def _restricted_boot_weights(boot_w: np.ndarray, mask: np.ndarray) -> np.ndarray:
        sub = boot_w[:, mask]
        sums = sub.sum(axis=1, keepdims=True)
        if np.any(sums <= 0.0):
            raise ValueError("Zero bootstrap weight sum inside subgroup mask")
        return sub / sums

    def _paired_2x2_diffs(c00_v: np.ndarray, c01_v: np.ndarray, c10_v: np.ndarray, c11_v: np.ndarray, bw: np.ndarray) -> dict:
        syn_v = (c11_v - c10_v) - (c01_v - c00_v)
        zero_v = np.zeros_like(syn_v)
        return {
            "pure_mol_gain_at_old_wording": paired_diff_summary(c01_v, c00_v, bw),
            "pure_mol_gain_at_new_wording": paired_diff_summary(c11_v, c10_v, bw),
            "pure_wording_gain_at_old_kernel": paired_diff_summary(c10_v, c00_v, bw),
            "pure_wording_gain_at_new_kernel": paired_diff_summary(c11_v, c01_v, bw),
            "total_upgrade_gain": paired_diff_summary(c11_v, c00_v, bw),
            "interaction_synergy": paired_diff_summary(syn_v, zero_v, bw),
        }

    def _build_2x2_attribution(mkey: str, pkey: str, prim_sl: list[tuple[int, int]]) -> dict:
        pm = panel_meta[pkey]
        c00 = _pair_scores(mkey, pkey, "old_wording__dyn_post_only__topo_old_gen_live", prim_sl)
        c01 = _pair_scores(mkey, pkey, "old_wording__dyn_post_only__topo_ring_live", prim_sl)
        c10 = _pair_scores(mkey, pkey, "dyn_post_only__topo_old_gen_live", prim_sl)
        c11 = _pair_scores(mkey, pkey, "dyn_post_only__topo_ring_live", prim_sl)

        def _s(p):
            return summarize_pair_scores(*p, pm["group"], pm["boot_w"], family=pm["family"])

        by_family = {}
        for fi, fname in enumerate(BROADER_FAMILY_NAMES):
            m = pm["family"] == fi
            bw_sub = _restricted_boot_weights(pm["boot_w"], m)
            by_family[fname] = {
                "diffs_ind": _paired_2x2_diffs(c00[0][m], c01[0][m], c10[0][m], c11[0][m], bw_sub),
                "diffs_ass": _paired_2x2_diffs(c00[1][m], c01[1][m], c10[1][m], c11[1][m], bw_sub),
            }

        by_contrast = {}
        for gi, gname in enumerate(GROUP_NAMES):
            m = pm["group"] == gi
            bw_sub = _restricted_boot_weights(pm["boot_w"], m)
            by_contrast[gname] = {
                "diffs_ind": _paired_2x2_diffs(c00[0][m], c01[0][m], c10[0][m], c11[0][m], bw_sub),
                "diffs_ass": _paired_2x2_diffs(c00[1][m], c01[1][m], c10[1][m], c11[1][m], bw_sub),
            }

        return {
            "cells": {
                "old_wording__old_kernel": _s(c00),
                "old_wording__new_kernel": _s(c01),
                "new_wording__old_kernel": _s(c10),
                "new_wording__new_kernel": _s(c11),
            },
            "diffs_ind": _paired_2x2_diffs(c00[0], c01[0], c10[0], c11[0], pm["boot_w"]),
            "diffs_ass": _paired_2x2_diffs(c00[1], c01[1], c10[1], c11[1], pm["boot_w"]),
            "by_family": by_family,
            "by_contrast": by_contrast,
        }

    summary_models: dict = {}

    for mkey, mmeta in meta["models"].items():
        # Verify zero gamma clipping and norm matching diagnostics
        for wkey, gd in mmeta["gamma_diagnostics"].items():
            if meta.get("enforce_zero_gamma_clip", True):
                if gd["post_only"]["total_capped"] > 0 or gd["with_colon"]["total_capped"] > 0:
                    raise ValueError(f"Non-zero gamma clipping in {mkey}/{wkey}: {gd}")
        for pkey, nd in mmeta.get("norm_match_diagnostics", {}).items():
            for aname, err in nd.items():
                if float(err) > 1e-5:
                    raise ValueError(f"Norm matching error exceeded 1e-5 in {mkey}/{pkey}/{aname}: {err}")

        oracles_out: dict = {}
        for wkey in ("new_wording", "old_wording"):
            smap = {k: tuple(v) for k, v in mmeta["token_info"][wkey]["set_slices"].items()}
            prim_sl = [smap[s] for s in BROADER_PRIMARY_SETS]
            base = arrs[f"{mkey}__{wkey}__unpatched__full_mean_lp"][0]
            oracles_out[wkey] = {}
            for oname in mmeta["oracles"][wkey]:
                lp3 = arrs[f"{mkey}__{wkey}__oracle__{oname}__full_mean_lp"]
                oracles_out[wkey][oname] = {
                    "pooled_8_unfamiliar": score_oracle_3(lp3, base, prim_sl),
                    "by_set": {s: score_oracle_3(lp3, base, [smap[s]]) for s in BROADER_ALL_SETS},
                }

        smap_new = {k: tuple(v) for k, v in mmeta["token_info"]["new_wording"]["set_slices"].items()}
        prim_sl_new = [smap_new[s] for s in BROADER_PRIMARY_SETS]

        arms_out: dict = {}
        contrasts_out: dict = {}
        attribution_2x2_out: dict = {}

        for pkey, pm in panel_meta.items():
            arms_out[pkey] = {}
            for aname in mmeta["arms"][pkey]:
                wkey = mmeta["arm_wordings"][pkey][aname]
                smap = {k: tuple(v) for k, v in mmeta["token_info"][wkey]["set_slices"].items()}
                prim_sl = [smap[s] for s in BROADER_PRIMARY_SETS]
                p_f = _pair_scores(mkey, pkey, aname, prim_sl, "full_mean_lp")
                p_s = _pair_scores(mkey, pkey, aname, prim_sl, "full_sum_lp")
                arms_out[pkey][aname] = {
                    "wording": wkey,
                    "pooled_8_unfamiliar_full_mean_lp": summarize_pair_scores(*p_f, pm["group"], pm["boot_w"], family=pm["family"]),
                    "pooled_8_unfamiliar_full_sum_lp": summarize_pair_scores(*p_s, pm["group"], pm["boot_w"], family=pm["family"]),
                    "by_set": {
                        s: summarize_pair_scores(
                            *_pair_scores(mkey, pkey, aname, [smap[s]], "full_mean_lp"),
                            pm["group"], pm["boot_w"], family=pm["family"],
                        )
                        for s in BROADER_ALL_SETS
                    },
                }

            live_p = _pair_scores(mkey, pkey, "dyn_post_only__topo_ring_live", prim_sl_new)
            stat_p = _pair_scores(mkey, pkey, "dyn_post_only__topo_ring_static_e2e", prim_sl_new)
            c_dict = {
                "living_minus_static_e2e_ind": paired_diff_summary(live_p[0], stat_p[0], pm["boot_w"]),
                "living_minus_static_e2e_ass": paired_diff_summary(live_p[1], stat_p[1], pm["boot_w"]),
            }
            if pkey == "l19_fresh":
                cpo_p = _pair_scores(mkey, pkey, "const_post_only__topo_ring_live", prim_sl_new)
                dwc_p = _pair_scores(mkey, pkey, "dyn_with_colon__topo_ring_live", prim_sl_new)
                cg_p = _pair_scores(mkey, pkey, "dyn_post_only__topo_count_glob_live", prim_sl_new)
                old_p = _pair_scores(mkey, pkey, "dyn_post_only__topo_old_gen_live", prim_sl_new)
                c_dict["routing_dyn_minus_const_post_only_ind"] = paired_diff_summary(live_p[0], cpo_p[0], pm["boot_w"])
                c_dict["routing_dyn_minus_const_post_only_ass"] = paired_diff_summary(live_p[1], cpo_p[1], pm["boot_w"])
                c_dict["dyn_post_only_minus_dyn_with_colon_ind"] = paired_diff_summary(live_p[0], dwc_p[0], pm["boot_w"])
                c_dict["dyn_post_only_minus_dyn_with_colon_ass"] = paired_diff_summary(live_p[1], dwc_p[1], pm["boot_w"])
                c_dict["ring_spec_minus_count_glob_ind"] = paired_diff_summary(live_p[0], cg_p[0], pm["boot_w"])
                c_dict["ring_spec_minus_count_glob_ass"] = paired_diff_summary(live_p[1], cg_p[1], pm["boot_w"])
                c_dict["count_glob_minus_old_gen_ind"] = paired_diff_summary(cg_p[0], old_p[0], pm["boot_w"])
                c_dict["count_glob_minus_old_gen_ass"] = paired_diff_summary(cg_p[1], old_p[1], pm["boot_w"])
            contrasts_out[pkey] = c_dict
            attribution_2x2_out[pkey] = _build_2x2_attribution(mkey, pkey, prim_sl_new)

        summary_models[mkey] = {
            "primary_cut": mmeta["primary_cut"],
            "atlas_stats": mmeta["atlas_stats"],
            "gamma_diagnostics": mmeta["gamma_diagnostics"],
            "field_norm_diagnostics": mmeta["field_norm_diagnostics"],
            "norm_match_diagnostics": mmeta.get("norm_match_diagnostics", {}),
            "parity": mmeta["parity"],
            "oracles": oracles_out,
            "arms": arms_out,
            "contrasts": contrasts_out,
            "attribution_2x2": attribution_2x2_out,
        }

    # ---- Evaluate Preregistered Two-Tier Verdict Gates on Strictly Fresh L19_BROADER_FRESH ----
    def _eval_model_tiers(mkey: str) -> tuple[dict, dict, dict]:
        pm = panel_meta["l19_fresh"]
        smap = {k: tuple(v) for k, v in meta["models"][mkey]["token_info"]["new_wording"]["set_slices"].items()}
        prim_sl = [smap[s] for s in BROADER_PRIMARY_SETS]

        live_p = _pair_scores(mkey, "l19_fresh", "dyn_post_only__topo_ring_live", prim_sl)
        swap_p = _pair_scores(mkey, "l19_fresh", "dyn_post_only__topo_ring_live_swap", prim_sl)
        shuf_ps = [_pair_scores(mkey, "l19_fresh", f"dyn_post_only__topo_ring_live_shuf_{i}", prim_sl) for i in range(4)]
        desc_p = _pair_scores(mkey, "l19_fresh", "dyn_post_only__desc_15d", prim_sl)
        col_p = _pair_scores(mkey, "l19_fresh", "colon_single__topo_ring_live", prim_sl)

        live_s = summarize_pair_scores(*live_p, pm["group"], pm["boot_w"], family=pm["family"])
        swap_s = summarize_pair_scores(*swap_p, pm["group"], pm["boot_w"], family=pm["family"])
        desc_s = summarize_pair_scores(*desc_p, pm["group"], pm["boot_w"], family=pm["family"])

        shuf_inds = np.stack([p[0] for p in shuf_ps], axis=0)
        shuf_asss = np.stack([p[1] for p in shuf_ps], axis=0)
        shuf_mean_ind_p = shuf_inds.mean(axis=0)
        shuf_max_ind = float(shuf_inds.mean(axis=1).max())
        shuf_max_ass = float(shuf_asss.mean(axis=1).max())

        d_swap = paired_diff_summary(live_p[0], swap_p[0], pm["boot_w"])
        d_shuf = paired_diff_summary(live_p[0], shuf_mean_ind_p, pm["boot_w"])
        d_desc = paired_diff_summary(live_p[0], desc_p[0], pm["boot_w"])
        d_col = paired_diff_summary(live_p[0], col_p[0], pm["boot_w"])
        min_c = min(live_s["by_contrast"][g]["ind"] for g in GROUP_NAMES)
        min_f = min(live_s["by_family"][f]["ind"] for f in BROADER_FAMILY_NAMES)

        l_sets = summary_models[mkey]["arms"]["l19_fresh"]["dyn_post_only__topo_ring_live"]["by_set"]
        sw_sets = summary_models[mkey]["arms"]["l19_fresh"]["dyn_post_only__topo_ring_live_swap"]["by_set"]
        t1_sets = [s for s in BROADER_PRIMARY_SETS if l_sets[s]["ind"] > 0.52 and sw_sets[s]["ind"] < 0.48]
        t2_sets = [s for s in BROADER_PRIMARY_SETS if l_sets[s]["ind"] > 0.55 and sw_sets[s]["ind"] < 0.45]

        t1_checks = {
            "ind_ci_lb_gt_52": live_s["ind_ci"][0] > 0.52,
            "ass_ci_lb_gt_54": live_s["ass_ci"][0] > 0.54,
            "same_choice_lt_80": live_s["same_choice"] < 0.80,
            "swap_ind_lt_48": swap_s["ind"] < 0.48,
            "live_minus_swap_ci_lb_gt_05": d_swap["ci"][0] > 0.05,
            "live_minus_mean_shuffle_ci_lb_gt_0": d_shuf["ci"][0] > 0.0,
            "live_minus_desc_ci_lb_gt_0": d_desc["ci"][0] > 0.0,
            "all_3_families_gt_50": min_f > 0.50,
            "breadth_ge_3_of_8": len(t1_sets) >= 3,
        }
        t2_checks = {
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
            "live_minus_colon_single_ci_lb_gt_04": d_col["ci"][0] > 0.04,
            "breadth_ge_5_of_8": len(t2_sets) >= 5,
            "all_3_families_gt_54": min_f > 0.54,
        }
        shared_diffs = {
            "live_minus_swap_ind": d_swap,
            "live_minus_mean_shuffle_ind": d_shuf,
            "live_minus_desc_ind": d_desc,
            "live_minus_colon_single_ind": d_col,
            "colon_single_ind": float(col_p[0].mean()),
            "max_shuffle_ind": shuf_max_ind,
            "max_shuffle_ass": shuf_max_ass,
            "desc_ind": desc_s["ind"],
        }
        t1 = {
            "pass": bool(all(t1_checks.values())),
            "checks": t1_checks,
            "live": live_s,
            "swap": swap_s,
            "diffs": shared_diffs,
            "breadth_count": len(t1_sets),
            "breadth_passing_sets": t1_sets,
        }
        t2 = {
            "pass": bool(all(t2_checks.values())),
            "checks": t2_checks,
            "live": live_s,
            "swap": swap_s,
            "diffs": shared_diffs,
            "breadth_count": len(t2_sets),
            "breadth_passing_sets": t2_sets,
        }

        cpo_s = summary_models[mkey]["arms"]["l19_fresh"]["const_post_only__topo_ring_live"]["pooled_8_unfamiliar_full_mean_lp"]
        r_ind = summary_models[mkey]["contrasts"]["l19_fresh"]["routing_dyn_minus_const_post_only_ind"]
        r_ass = summary_models[mkey]["contrasts"]["l19_fresh"]["routing_dyn_minus_const_post_only_ass"]
        r_checks = {
            "dyn_post_only_ind_ci_lb_gt_52": live_s["ind_ci"][0] > 0.52,
            "dyn_post_only_swap_ind_lt_48": swap_s["ind"] < 0.48,
            "dyn_minus_const_post_only_ind_ci_lb_gt_0": r_ind["ci"][0] > 0.0,
            "dyn_minus_const_post_only_ass_ci_lb_gt_0": r_ass["ci"][0] > 0.0,
        }
        r_gate = {
            "pass": bool(all(r_checks.values())),
            "checks": r_checks,
            "dyn_post_only": live_s,
            "dyn_post_only_swap": swap_s,
            "const_post_only": cpo_s,
            "dyn_minus_const_ind": r_ind,
            "dyn_minus_const_ass": r_ass,
        }
        return t1, t2, r_gate

    t1_q, t2_q, r1_q = _eval_model_tiers("qwen")
    t1_o, t2_o, r2_o = _eval_model_tiers("olmo2")

    gates = {
        "T1_Qwen": t1_q,
        "T1_OLMo2": t1_o,
        "T2_Qwen": t2_q,
        "T2_OLMo2": t2_o,
        "R1_Qwen": r1_q,
        "R2_OLMo2": r2_o,
    }

    if t2_q["pass"] and t2_o["pass"]:
        overall_verdict = "TIER_2_FULL_MASTERY_BOTH"
    elif (t2_q["pass"] or t2_o["pass"]) and (t1_q["pass"] and t1_o["pass"]):
        overall_verdict = "TIER_2_SINGLE_MODEL_PLUS_TIER_1_BOTH"
    elif t1_q["pass"] and t1_o["pass"]:
        overall_verdict = "TIER_1_CAUSAL_SIGNAL_BOTH"
    elif t1_q["pass"] or t1_o["pass"]:
        overall_verdict = "PARTIAL_SINGLE_MODEL"
    else:
        overall_verdict = "NULL_NO_CAUSAL_SIGNAL"

    return {
        "experiment": "M2D-L19B",
        "tier": meta["tier"],
        "seed": SEED,
        "n_boot": n_boot,
        "overall_two_tier_verdict": overall_verdict,
        "meta": {
            "batch_size": meta["batch_size"],
            "lam_diff": meta["lam_diff"],
            "tau_primary": meta["tau_primary"],
            "alpha_primary": meta["alpha_primary"],
            "gamma_max": meta["gamma_max"],
            "enforce_zero_gamma_clip": meta.get("enforce_zero_gamma_clip", True),
            "execution_commit": meta["execution_commit"],
            "execution_dirty": meta["execution_dirty"],
            "provenance_mode": meta.get("provenance_mode", "unknown"),
            "run_gpu_sha256": meta["run_gpu_sha256"],
            "max_tile_copy_spread": meta["max_tile_copy_spread"],
            "bundle_commit": meta["bundle_lock"]["commit"],
            "bundle_dirty": meta["bundle_lock"]["dirty"],
            "molecular_l19b_sha256": meta["bundle_lock"]["molecular_l19b_sha256"],
            "protocol_sha256": meta["bundle_lock"]["protocol_sha256"],
            "l19_fresh_stats": meta["bundle_lock"]["l19_fresh_stats"],
            "manifold_diagnostics": meta["bundle_lock"]["manifold_diagnostics"],
            "elapsed_s": meta.get("elapsed_s"),
        },
        "gate_summary": {
            "overall_verdict": overall_verdict,
            "passed": sum(1 for g in gates.values() if g["pass"]),
            "total": len(gates),
            "verdicts": {k: ("PASS" if v["pass"] else "FAIL") for k, v in gates.items()},
        },
        "gates": gates,
        "models": summary_models,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("mol_path", type=Path)
    ap.add_argument("out_json", type=Path)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    res = analyze_run(args.raw_dir.resolve(), args.mol_path.resolve(), n_boot=args.n_boot)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(f"[M2D-L19B analyze] OVERALL VERDICT: {res['overall_two_tier_verdict']}", flush=True)
    for gname, g in res["gates"].items():
        n_ok = sum(1 for v in g["checks"].values() if v)
        n_tot = len(g["checks"])
        print(f"  {gname:10s}: {'PASS' if g['pass'] else 'FAIL'} ({n_ok}/{n_tot})", flush=True)
    for mkey in ("qwen", "olmo2"):
        print(f"\n  [{mkey}] 2x2 Molecular-vs-Wording Attribution (ind %):", flush=True)
        for pkey in ("l19_fresh", "l18_broader"):
            a2 = res["models"][mkey]["attribution_2x2"][pkey]
            c = a2["cells"]
            d = a2["diffs_ind"]
            print(
                f"    {pkey:12s} | oldW+oldK={c['old_wording__old_kernel']['ind']*100:5.2f} "
                f"oldW+newK={c['old_wording__new_kernel']['ind']*100:5.2f} "
                f"newW+oldK={c['new_wording__old_kernel']['ind']*100:5.2f} "
                f"newW+newK={c['new_wording__new_kernel']['ind']*100:5.2f} | "
                f"molGain@newW={d['pure_mol_gain_at_new_wording']['diff']*100:+5.2f} "
                f"wordGain@newK={d['pure_wording_gain_at_new_kernel']['diff']*100:+5.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
