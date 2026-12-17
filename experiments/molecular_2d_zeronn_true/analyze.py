"""Recompute all M2D-L12 summaries, stratified bootstrap CIs, Monte Carlo p-values, and gates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_llm_positions.analyze import (
    GROUPS,
    TOL,
    analyze_part_a,
    boot_ci,
    credit,
    stratified_bootstrap_indices,
    summarize_margins,
)


def summarize_m2d_l12(raw_dir: Path, out_json: Path) -> dict:
    meta = json.loads((raw_dir / "run_meta.json").read_bytes())
    lay = dict(np.load(raw_dir / "layout.npz"))
    b1 = dict(np.load(raw_dir / "b1_raw.npz"))
    b2 = dict(np.load(raw_dir / "b2_wording.npz"))
    b3 = dict(np.load(raw_dir / "b3_text.npz"))
    b5 = dict(np.load(raw_dir / "b5_context.npz"))

    ix8 = stratified_bootstrap_indices(lay["l8_test_cell"], seed=892201)
    ix9 = stratified_bootstrap_indices(lay["l9_cell"], seed=892202)
    g8 = lay["l8_test_group"]
    g9 = lay["l9_group"]

    tags = sorted(meta["b1_sanity"].keys())

    # B1 summary: raw same-multiset full sentences (forward + reversed clause orders).
    b1_out = {}
    for tag in tags:
        m_fwd = b1[f"{tag}__margins_fwd_live"].astype(np.float64)[None]
        m_rev = b1[f"{tag}__margins_rev_live"].astype(np.float64)[None]
        m_fix = b1[f"{tag}__margins_fwd_fixed"].astype(np.float64)[None]
        m_shf = b1[f"{tag}__margins_fwd_shuffle"].astype(np.float64)[None]
        b1_out[tag] = {
            "sanity": meta["b1_sanity"][tag],
            "fwd_live": summarize_margins(m_fwd, g8, ix8),
            "rev_live": summarize_margins(m_rev, g8, ix8),
            "fwd_fixed": summarize_margins(m_fix, g8, ix8),
            "fwd_shuffle": summarize_margins(m_shf, g8, ix8),
        }

    # B2 summary: L9 900 fresh pairs familiar + unfamiliar wording (including desc control).
    b2_out = {}
    for tag in tags:
        arms = {}
        for arm in ("live", "fixed", "desc", "shuffle", "swap"):
            m = b2[f"{tag}__margins_{arm}"].astype(np.float64)
            arms[arm] = {
                "l9_unfamiliar": summarize_margins(m[:8], g9, ix9),
                "example": summarize_margins(m[8:9], g9, ix9),
                "familiar": summarize_margins(m[9:10], g9, ix9),
                "l10_unfamiliar": summarize_margins(m[10:25], g9, ix9),
            }
        entry = {
            "arms": arms,
            "text_cos_full_l9_mean": float(b2[f"{tag}__text_cos_full"][:8].mean()),
            "text_cos_proj_l9_mean": float(b2[f"{tag}__text_cos_proj"][:8].mean()),
            **meta["b2_meta"][tag],
        }
        if f"{tag}__null_l9_twice" in b2:
            null_l9 = b2[f"{tag}__null_l9_twice"].sum(axis=1) / (2.0 * 8 * 2 * len(g9))
            obs = arms["live"]["l9_unfamiliar"]["individual"]["mean"]
            entry["perm_l9"] = {
                "p_one_sided": float((1 + np.sum(null_l9 >= obs - TOL)) / (len(null_l9) + 1)),
                "null_mean": float(null_l9.mean()),
                "null_ci95": [float(np.percentile(null_l9, 2.5)), float(np.percentile(null_l9, 97.5))],
            }
        b2_out[tag] = entry

    # Pooled Chemistry A+B comparison for each mode (paired per-pair averaging across A and B).
    modes_chem = sorted({t.split("__", 1)[1] for t in tags if t.startswith("100a_chemistry__")})
    b2_chem_pooled = {}
    b1_chem_pooled = {}
    b3_chem_pooled = {}
    for m in modes_chem:
        ta, tb = f"100a_chemistry__{m}", f"100b_chemistry__{m}"
        # B1 pooled
        f_a = credit(b1[f"{ta}__margins_fwd_live"]).mean(axis=1)
        f_b = credit(b1[f"{tb}__margins_fwd_live"]).mean(axis=1)
        r_a = credit(b1[f"{ta}__margins_rev_live"]).mean(axis=1)
        r_b = credit(b1[f"{tb}__margins_rev_live"]).mean(axis=1)
        fa_a = credit(b1[f"{ta}__margins_fwd_live"].sum(axis=1))
        fa_b = credit(b1[f"{tb}__margins_fwd_live"].sum(axis=1))
        ra_a = credit(b1[f"{ta}__margins_rev_live"].sum(axis=1))
        ra_b = credit(b1[f"{tb}__margins_rev_live"].sum(axis=1))
        b1_chem_pooled[m] = {
            "fwd_ind": boot_ci(0.5 * (f_a + f_b), ix8),
            "fwd_ass": boot_ci(0.5 * (fa_a + fa_b), ix8),
            "rev_ind": boot_ci(0.5 * (r_a + r_b), ix8),
            "rev_ass": boot_ci(0.5 * (ra_a + ra_b), ix8),
            "cos_cat_dog": 0.5 * (meta["b1_sanity"][ta]["cos_cat_dog"] + meta["b1_sanity"][tb]["cos_cat_dog"]),
            "cos_fig1": 0.5 * (meta["b1_sanity"][ta]["cos_fig1_fluorine_chlorine"] + meta["b1_sanity"][tb]["cos_fig1_fluorine_chlorine"]),
        }
        # B2 pooled (including per-group contrasts & desc control)
        l9_ind_a = credit(b2[f"{ta}__margins_live"][:8]).mean(axis=(0, 2))
        l9_ind_b = credit(b2[f"{tb}__margins_live"][:8]).mean(axis=(0, 2))
        l9_ind_pool = 0.5 * (l9_ind_a + l9_ind_b)
        l9_desc_a = credit(b2[f"{ta}__margins_desc"][:8]).mean(axis=(0, 2))
        l9_desc_b = credit(b2[f"{tb}__margins_desc"][:8]).mean(axis=(0, 2))
        l9_desc_pool = 0.5 * (l9_desc_a + l9_desc_b)
        fam_ind_a = credit(b2[f"{ta}__margins_live"][9:10]).mean(axis=(0, 2))
        fam_ind_b = credit(b2[f"{tb}__margins_live"][9:10]).mean(axis=(0, 2))
        fam_ass_a = credit(b2[f"{ta}__margins_live"][9:10].sum(axis=2)).mean(axis=0)
        fam_ass_b = credit(b2[f"{tb}__margins_live"][9:10].sum(axis=2)).mean(axis=0)
        sw_ind_a = credit(b2[f"{ta}__margins_swap"][:8]).mean(axis=(0, 2))
        sw_ind_b = credit(b2[f"{tb}__margins_swap"][:8]).mean(axis=(0, 2))
        b2_chem_pooled[m] = {
            "l9_unfam_ind": boot_ci(l9_ind_pool, ix9),
            "l9_unfam_by_group": {
                g_name: float(l9_ind_pool[g9 == gi].mean()) for gi, g_name in enumerate(GROUPS)
            },
            "l9_desc_ind": boot_ci(l9_desc_pool, ix9),
            "l9_live_minus_desc": boot_ci(l9_ind_pool - l9_desc_pool, ix9),
            "l9_swap_ind": boot_ci(0.5 * (sw_ind_a + sw_ind_b), ix9),
            "fam_ind": boot_ci(0.5 * (fam_ind_a + fam_ind_b), ix9),
            "fam_ass": boot_ci(0.5 * (fam_ass_a + fam_ass_b), ix9),
        }
        if f"{ta}__null_l9_twice" in b2 and f"{tb}__null_l9_twice" in b2:
            # Synchronized pooled permutation null across Chemistry A + B (identical SEED+1 order!).
            null_pool = 0.5 * (
                b2[f"{ta}__null_l9_twice"].sum(axis=1) + b2[f"{tb}__null_l9_twice"].sum(axis=1)
            ) / (2.0 * 8 * 2 * len(g9))
            obs_pool = float(l9_ind_pool.mean())
            b2_chem_pooled[m]["perm_l9_pooled"] = {
                "p_one_sided": float((1 + np.sum(null_pool >= obs_pool - TOL)) / (len(null_pool) + 1)),
                "null_mean": float(null_pool.mean()),
                "null_ci95": [float(np.percentile(null_pool, 2.5)), float(np.percentile(null_pool, 97.5))],
            }
        # B3 pooled (concat 15+15 triplets across draws A and B)
        p_ab = np.concatenate([b3[f"{ta}__primary_sim"], b3[f"{tb}__primary_sim"]], axis=0)
        c_ab = np.concatenate([b3[f"{ta}__centered_sim"], b3[f"{tb}__centered_sim"]], axis=0)
        s_ab = np.concatenate([b3[f"{ta}__supervised_sim"], b3[f"{tb}__supervised_sim"]], axis=0)
        b3_chem_pooled[m] = {
            "primary_raw": analyze_part_a(p_ab),
            "primary_centered": analyze_part_a(c_ab),
            "supervised": analyze_part_a(s_ab),
        }

    # B3 per-tag summary.
    b3_out = {}
    for tag in tags:
        b3_out[tag] = {
            "primary_raw": analyze_part_a(b3[f"{tag}__primary_sim"]),
            "primary_centered": analyze_part_a(b3[f"{tag}__centered_sim"]),
            "bare": analyze_part_a(b3[f"{tag}__bare_sim"]),
            "control": analyze_part_a(b3[f"{tag}__control_sim"]),
            "supervised": analyze_part_a(b3[f"{tag}__supervised_sim"]),
            "l9_raw": analyze_part_a(b3[f"{tag}__l9_sim"]),
            "example_raw": analyze_part_a(b3[f"{tag}__example_sim"]),
            **meta["b3_meta"][tag],
        }
    rand16 = b3["baseline__random16_primary_sim"]
    b3_out["baseline__random16_mean"] = {
        "primary_raw_mean_acc": float(np.mean([analyze_part_a(rand16[s])["individual_acc"] for s in range(len(rand16))]))
    }

    # B5 context-settled disambiguation summary (BOTH frozen-coupling insertion AND living CLR).
    b5_out = {}
    for dk in ("100a_chemistry", "100b_chemistry"):
        if f"{dk}__ring_frozen_sim" in b5:
            ring_f = analyze_part_a(b5[f"{dk}__ring_frozen_sim"])
            ring_c = analyze_part_a(b5[f"{dk}__ring_clr_sim"])
            rs_f = b5[f"{dk}__rand_frozen_sim"]
            rs_c = b5[f"{dk}__rand_clr_sim"]
            rand_f_accs = [analyze_part_a(rs_f[s])["individual_acc"] for s in range(len(rs_f))]
            rand_c_accs = [analyze_part_a(rs_c[s])["individual_acc"] for s in range(len(rs_c))]
            b5_out[dk] = {
                "ring_frozen_insertion": ring_f,
                "ring_living_clr": ring_c,
                "rand_frozen_mean_acc": float(np.mean(rand_f_accs)),
                "rand_frozen_std_acc": float(np.std(rand_f_accs)),
                "rand_clr_mean_acc": float(np.mean(rand_c_accs)),
                "rand_clr_std_acc": float(np.std(rand_c_accs)),
                **meta["b5_meta"][dk],
            }

    # Pre-registered gates!
    fb_b1 = b1_chem_pooled["cc_fiber_bundle"]
    gate_b1 = bool(fb_b1["fwd_ind"]["ci95"][0] > 0.5)

    fb_b2 = b2_chem_pooled["cc_fiber_bundle"]
    cnt_l9 = credit(b2["baseline__weighted_counts__margins_live"][:8]).mean(axis=(0, 2))
    fb_l9_pair = 0.5 * (
        credit(b2["100a_chemistry__cc_fiber_bundle__margins_live"][:8]).mean(axis=(0, 2))
        + credit(b2["100b_chemistry__cc_fiber_bundle__margins_live"][:8]).mean(axis=(0, 2))
    )
    old_l9_pair = 0.5 * (
        credit(b2["100a_chemistry__old_svd_bow__margins_live"][:8]).mean(axis=(0, 2))
        + credit(b2["100b_chemistry__old_svd_bow__margins_live"][:8]).mean(axis=(0, 2))
    )
    diff_fb_vs_old = boot_ci(fb_l9_pair - old_l9_pair, ix9)
    diff_fb_vs_cnt = boot_ci(fb_l9_pair - cnt_l9, ix9)
    p_perm_fb_pooled = fb_b2["perm_l9_pooled"]["p_one_sided"]
    gate_b2 = bool(
        fb_b2["l9_unfam_ind"]["ci95"][0] > 0.5
        and all(fb_b2["l9_unfam_by_group"][g] > 0.5 for g in GROUPS)
        and diff_fb_vs_old["ci95"][0] > 0.0
        and diff_fb_vs_cnt["ci95"][0] > 0.0
        and fb_b2["l9_live_minus_desc"]["ci95"][0] > 0.0
        and p_perm_fb_pooled <= 0.01
        and fb_b2["l9_swap_ind"]["ci95"][1] < 0.5
    )

    cnt_b3 = b3_out["baseline__weighted_counts"]["primary_raw"]["individual_acc"]
    b3_candidates = [
        b3_chem_pooled["cc_fiber_bundle"]["primary_raw"],
        b3_chem_pooled["cc_procrustes_gauge_relax"]["primary_raw"],
        b3_out["1b_cc_ordered_uv_phase"]["primary_raw"],
        b3_out["1b_cc_ordered_causal"]["primary_raw"],
    ]
    gate_b3 = any(
        c["identity_strictly_first"]
        and all(v > 0.5 for v in c["by_label"].values())
        and c["individual_acc"] > cnt_b3 + TOL
        for c in b3_candidates
    )

    result = {
        "tier": meta["tier"],
        "commit": meta["commit"],
        "protocol_sha256": meta["protocol_sha256"],
        "relax_diagnostics": meta["relax_diagnostics"],
        "gates": {"gate_b1_raw_order": gate_b1, "gate_b2_wording": gate_b2, "gate_b3_text": gate_b3},
        "b2_chem_diffs": {"fb_minus_old_svd": diff_fb_vs_old, "fb_minus_counts": diff_fb_vs_cnt},
        "mol_ring_metric": meta["mol_ring_metric"],
        "b1_chem_pooled": b1_chem_pooled,
        "b2_chem_pooled": b2_chem_pooled,
        "b3_chem_pooled": b3_chem_pooled,
        "b1_per_tag": b1_out,
        "b2_per_tag": b2_out,
        "b3_per_tag": b3_out,
        "b5_context": b5_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out_json", type=Path)
    args = ap.parse_args()
    res = summarize_m2d_l12(args.raw_dir, args.out_json)
    print(json.dumps({"gates": res["gates"], "mol_ring_metric": res["mol_ring_metric"]}, indent=2))


if __name__ == "__main__":
    main()
