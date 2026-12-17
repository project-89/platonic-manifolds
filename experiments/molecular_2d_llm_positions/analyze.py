"""Recompute all M2D-L11 summaries, stratified bootstrap CIs, Monte Carlo p-values, and gates from raw arrays."""
from __future__ import annotations

import argparse
from hashlib import file_digest
from itertools import permutations
import json
from pathlib import Path

import numpy as np

TOL = 1e-10
N_BOOT = 9999
BOOT_SEED = 892101
SITES = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
GROUPS = ("2-3", "2-4", "3-4")
TERMS = ("ortho", "meta", "para")
L10_SETS = tuple(f"{w}{i}" for w in "abc" for i in range(1, 6))
FAMILIES = ("a1 a3 b1 b5 c1 c4", "a2 a4 b2 b4 c2 c5", "a5 b3 c3")
FAMILY_MAP = {k: i for i, grp in enumerate(FAMILIES) for k in grp.split()}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def credit(x: np.ndarray) -> np.ndarray:
    return (x > TOL).astype(np.float64) + 0.5 * (np.abs(x) <= TOL)


def stratified_bootstrap_indices(cell: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(cell)
    out = np.empty((n_boot, n), dtype=np.int32)
    pos = 0
    for c in np.unique(cell):
        idx = np.flatnonzero(cell == c)
        k = len(idx)
        draws = rng.integers(0, k, size=(n_boot, k))
        out[:, pos : pos + k] = idx[draws]
        pos += k
    return out


def boot_ci(pair_vals: np.ndarray, ix: np.ndarray) -> dict:
    mean_val = float(pair_vals.mean())
    samples = pair_vals[ix].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": mean_val, "ci95": [float(lo), float(hi)]}


def analyze_part_a(sim_matrix: np.ndarray) -> dict:
    """Analyze exact M2D-L10 similarity tensor (W, 3, 3): rows=queries, cols=candidates."""
    # All 6 global label-to-definition mappings.
    perms = list(permutations(range(3)))
    perm_scores = {}
    for p in perms:
        # Under mapping p, query i expects candidate p[i].
        hits = []
        for i in range(3):
            true_c = p[i]
            for j in range(3):
                if j == true_c:
                    continue
                hits.append(credit(sim_matrix[:, i, true_c] - sim_matrix[:, i, j]))
        arr = np.stack(hits, axis=0)  # (6, W)
        name = " ".join("OMP"[k] for k in p)
        perm_scores[name] = float(arr.mean())

    # Detailed identity mapping O M P breakdown.
    by_label = {}
    all_comp = []
    for i, term in enumerate(TERMS):
        c_list = [credit(sim_matrix[:, i, i] - sim_matrix[:, i, j]) for j in range(3) if j != i]
        mat = np.stack(c_list, axis=0)  # (2, W)
        by_label[term] = float(mat.mean())
        all_comp.append(mat)
    comp_arr = np.concatenate(all_comp, axis=0)  # (6, W)
    id_score = float(comp_arr.mean())

    # Paired assignment over the 3 pairs (2-3, 2-4, 3-4).
    paired = {}
    for g_name, (a, b) in zip(GROUPS, SITES):
        m = sim_matrix[:, a, a] + sim_matrix[:, b, b] - sim_matrix[:, a, b] - sim_matrix[:, b, a]
        paired[g_name] = float(credit(m).mean())

    # Rank of O M P among 6 mappings (1 = strictly best).
    better_or_eq = sum(1 for v in perm_scores.values() if v >= id_score - TOL)
    strictly_best = all(
        id_score > v + TOL for k, v in perm_scores.items() if k != "O M P"
    )
    return {
        "individual_acc": id_score,
        "by_label": by_label,
        "paired_by_group": paired,
        "paired_mean": float(np.mean(list(paired.values()))),
        "all_mappings": perm_scores,
        "identity_rank_inclusive": int(better_or_eq),
        "identity_strictly_first": bool(strictly_best),
    }


def summarize_margins(margins: np.ndarray, group: np.ndarray, ix: np.ndarray) -> dict:
    """Summarize margin array [W, P, 2] into individual, paired, both-right, same-choice + CIs."""
    ind_hit = credit(margins)                        # (W, P, 2)
    pair_ind = ind_hit.mean(axis=(0, 2))             # (P,)
    paired_hit = credit(margins.sum(axis=2))         # (W, P)
    pair_assigned = paired_hit.mean(axis=0)          # (P,)
    both_right = ((margins[:, :, 0] > TOL) & (margins[:, :, 1] > TOL)).mean(axis=0)
    both_wrong = ((margins[:, :, 0] < -TOL) & (margins[:, :, 1] < -TOL)).mean(axis=0)
    same_choice = (
        ((margins[:, :, 0] > TOL) & (margins[:, :, 1] < -TOL))
        | ((margins[:, :, 0] < -TOL) & (margins[:, :, 1] > TOL))
    ).mean(axis=0)
    by_group = {
        g_name: {
            "individual": float(pair_ind[group == gi].mean()),
            "assigned": float(pair_assigned[group == gi].mean()),
        }
        for gi, g_name in enumerate(GROUPS)
    }
    return {
        "individual": boot_ci(pair_ind, ix),
        "assigned": boot_ci(pair_assigned, ix),
        "both_right": float(both_right.mean()),
        "both_wrong": float(both_wrong.mean()),
        "same_choice": float(same_choice.mean()),
        "mean_margin": float(margins.mean()),
        "by_group": by_group,
    }


def steering_margins_from_lp(
    lp_arm: np.ndarray,           # (1800, 9)
    lp_unpatched: np.ndarray,     # (9,)
    group: np.ndarray,            # (900,)
    set_slice: tuple[int, int],
    prior_calibrated: bool,
) -> np.ndarray:
    """Return margins [1, 900, 2] for one 3-continuation set."""
    s0, s1 = set_slice
    vals = lp_arm[:, s0:s1].astype(np.float64)
    if prior_calibrated:
        vals = vals - lp_unpatched[None, s0:s1].astype(np.float64)
    vals = vals.reshape(len(group), 2, 3)
    lo_site = SITES[group, 0]
    hi_site = SITES[group, 1]
    row = np.arange(len(group))
    m0 = vals[row, 0, lo_site] - vals[row, 0, hi_site]
    m1 = vals[row, 1, hi_site] - vals[row, 1, lo_site]
    return np.stack([m0, m1], axis=1)[None, :, :]  # (1, 900, 2)


def analyze_model_dir(bundle_dir: Path, model_dir: Path) -> dict:
    mol = dict(np.load(bundle_dir / "molecular.npz"))
    group = mol["l9_group"]
    cell = mol["l9_cell"]
    ix = stratified_bootstrap_indices(cell)

    meta = json.loads((model_dir / "run_meta.json").read_bytes())
    pa_npz = dict(np.load(model_dir / "part_a.npz"))
    pb_npz = dict(np.load(model_dir / "part_b.npz"))
    pc_npz = dict(np.load(model_dir / "part_c.npz"))

    # Part A summary across all layers & poolings.
    part_a_summary = {}
    for tag in sorted(meta["part_a_meta"].keys()):
        part_a_summary[tag] = {
            "primary_raw": analyze_part_a(pa_npz[f"{tag}__primary_sim"]),
            "primary_centered": analyze_part_a(pa_npz[f"{tag}__centered_sim"]),
            "bare": analyze_part_a(pa_npz[f"{tag}__bare_sim"]),
            "control": analyze_part_a(pa_npz[f"{tag}__control_sim"]),
            "l9_raw": analyze_part_a(pa_npz[f"{tag}__l9_sim"]),
            "l9_centered": analyze_part_a(pa_npz[f"{tag}__l9_centered_sim"]),
            "example_raw": analyze_part_a(pa_npz[f"{tag}__example_sim"]),
            "example_centered": analyze_part_a(pa_npz[f"{tag}__example_centered_sim"]),
            "binary_raw_acc": float(
                0.5
                * (
                    credit(pa_npz[f"{tag}__binary_sim"][0, 0] - pa_npz[f"{tag}__binary_sim"][0, 1])
                    + credit(pa_npz[f"{tag}__binary_sim"][1, 1] - pa_npz[f"{tag}__binary_sim"][1, 0])
                )
            ),
            **meta["part_a_meta"][tag],
        }

    # Part B summary.
    part_b_summary = {}
    for tag in sorted(meta["part_b_meta"].keys()):
        arm_dict = {}
        for arm in ("live", "fixed", "shuffle", "desc", "swap", "orig_order"):
            m_all = pb_npz[f"{tag}__margins_{arm}"].astype(np.float64)  # (25, 900, 2)
            arm_dict[arm] = {
                "l9_unfamiliar": summarize_margins(m_all[:8], group, ix),
                "example": summarize_margins(m_all[8:9], group, ix),
                "familiar": summarize_margins(m_all[9:10], group, ix),
                "l10_unfamiliar": summarize_margins(m_all[10:25], group, ix),
            }
        # Paired differences on L9 unfamiliar primary.
        live_l9 = credit(pb_npz[f"{tag}__margins_live"][:8]).mean(axis=(0, 2))
        diffs = {}
        for other in ("fixed", "shuffle", "desc", "swap", "orig_order"):
            oth_l9 = credit(pb_npz[f"{tag}__margins_{other}"][:8]).mean(axis=(0, 2))
            diffs[f"live_minus_{other}"] = boot_ci(live_l9 - oth_l9, ix)

        entry = {
            "arms": arm_dict,
            "paired_diffs_l9": diffs,
            "text_cos_full_l9_mean": float(pb_npz[f"{tag}__text_cos_full"][:8].mean()),
            "text_cos_proj_l9_mean": float(pb_npz[f"{tag}__text_cos_proj"][:8].mean()),
            "text_cos_full_l10_mean": float(pb_npz[f"{tag}__text_cos_full"][10:25].mean()),
            **meta["part_b_meta"][tag],
        }
        if f"{tag}__null_l9_twice" in pb_npz:
            null_l9 = pb_npz[f"{tag}__null_l9_twice"].sum(axis=1) / (2.0 * 8 * 2 * len(group))
            null_l10 = pb_npz[f"{tag}__null_l10_twice"].sum(axis=1) / (2.0 * 15 * 2 * len(group))
            null_fam = pb_npz[f"{tag}__null_fam_twice"].sum(axis=1) / (2.0 * 1 * 2 * len(group))
            obs_l9 = arm_dict["live"]["l9_unfamiliar"]["individual"]["mean"]
            obs_l10 = arm_dict["live"]["l10_unfamiliar"]["individual"]["mean"]
            obs_fam = arm_dict["live"]["familiar"]["individual"]["mean"]
            entry["perm_l9"] = {
                "p_one_sided": float((1 + np.sum(null_l9 >= obs_l9 - TOL)) / (len(null_l9) + 1)),
                "null_mean": float(null_l9.mean()),
                "null_ci95": [float(np.percentile(null_l9, 2.5)), float(np.percentile(null_l9, 97.5))],
                "null_max": float(null_l9.max()),
            }
            entry["perm_l10"] = {
                "p_one_sided": float((1 + np.sum(null_l10 >= obs_l10 - TOL)) / (len(null_l10) + 1)),
                "null_mean": float(null_l10.mean()),
            }
            entry["perm_fam"] = {
                "p_one_sided": float((1 + np.sum(null_fam >= obs_fam - TOL)) / (len(null_fam) + 1)),
                "null_mean": float(null_fam.mean()),
            }
        part_b_summary[tag] = entry

    # Part C summary (live causal steering).
    part_c_summary = {}
    pair_sites = np.array([SITES[g] for g in group]).reshape(-1)
    for ckey, cmeta in meta["part_c_meta"].items():
        arms = cmeta["arms"]
        set_slices = cmeta["set_slices"]
        lp_unp = pc_npz[f"{ckey}__unpatched_mean_lp"]
        lp_or3 = pc_npz[f"{ckey}__oracle_3_mean_lp"]
        lp_all = pc_npz[f"{ckey}__mean_lp"]  # (A, 1800, 9)

        # Build per-molecule arrays for unpatched & oracle_familiar.
        lp_by_arm = {arm: lp_all[i] for i, arm in enumerate(arms)}
        lp_by_arm["unpatched"] = np.broadcast_to(lp_unp[None, :], (1800, 9))
        lp_by_arm["oracle_familiar"] = lp_or3[pair_sites]

        arm_res = {}
        pair_cal_unfam_by_arm = {}
        pair_ass_unfam_by_arm = {}
        for arm, arr in lp_by_arm.items():
            arm_sets = {}
            unfam_cal_list = []
            unfam_raw_list = []
            for sname in ("unfamiliar_primary", "unfamiliar_alt", "familiar_control"):
                sl = tuple(set_slices[sname])
                m_cal = steering_margins_from_lp(arr, lp_unp, group, sl, prior_calibrated=True)
                m_raw = steering_margins_from_lp(arr, lp_unp, group, sl, prior_calibrated=False)
                arm_sets[sname] = {
                    "prior_calibrated": summarize_margins(m_cal, group, ix),
                    "raw": summarize_margins(m_raw, group, ix),
                }
                if sname.startswith("unfamiliar"):
                    unfam_cal_list.append(m_cal)
                    unfam_raw_list.append(m_raw)
            m_unfam_cal = np.concatenate(unfam_cal_list, axis=0)  # (2, 900, 2)
            m_unfam_raw = np.concatenate(unfam_raw_list, axis=0)
            arm_sets["unfamiliar_pooled"] = {
                "prior_calibrated": summarize_margins(m_unfam_cal, group, ix),
                "raw": summarize_margins(m_unfam_raw, group, ix),
            }
            arm_res[arm] = arm_sets
            pair_cal_unfam_by_arm[arm] = credit(m_unfam_cal).mean(axis=(0, 2))
            pair_ass_unfam_by_arm[arm] = credit(m_unfam_cal.sum(axis=2)).mean(axis=0)

        # Aggregate 4 shuffles per pair.
        shuf_arms = [a for a in arms if a.startswith("shuffle_")]
        shuf_cal_pair = np.mean([pair_cal_unfam_by_arm[a] for a in shuf_arms], axis=0)
        shuf_ass_pair = np.mean([pair_ass_unfam_by_arm[a] for a in shuf_arms], axis=0)
        arm_res["shuffle_mean"] = {
            "unfamiliar_pooled": {
                "prior_calibrated_individual": boot_ci(shuf_cal_pair, ix),
                "assigned": boot_ci(shuf_ass_pair, ix),
            }
        }
        diffs_c = {
            "live_minus_shuffle_mean_ind": boot_ci(pair_cal_unfam_by_arm["live"] - shuf_cal_pair, ix),
            "live_minus_shuffle_mean_ass": boot_ci(pair_ass_unfam_by_arm["live"] - shuf_ass_pair, ix),
            "live_minus_fixed_ind": boot_ci(pair_cal_unfam_by_arm["live"] - pair_cal_unfam_by_arm["fixed"], ix),
            "live_minus_desc_ind": boot_ci(pair_cal_unfam_by_arm["live"] - pair_cal_unfam_by_arm["desc"], ix),
            "live_minus_desc_ass": boot_ci(pair_ass_unfam_by_arm["live"] - pair_ass_unfam_by_arm["desc"], ix),
            "live_minus_swap_ind": boot_ci(pair_cal_unfam_by_arm["live"] - pair_cal_unfam_by_arm["swap"], ix),
            "live_minus_swap_ass": boot_ci(pair_ass_unfam_by_arm["live"] - pair_ass_unfam_by_arm["swap"], ix),
        }
        part_c_summary[ckey] = {
            "cut": cmeta["cut"],
            "r_proj": cmeta["r_proj"],
            "arms": arm_res,
            "paired_diffs_unfamiliar_pooled": diffs_c,
        }

    # Evaluate locked decision gates at primary layer L14 / cut14.
    pa14 = part_a_summary["last_L14"]
    gate_a = bool(
        pa14["primary_centered"]["identity_strictly_first"]
        and all(v > 0.5 for v in pa14["primary_centered"]["by_label"].values())
    )
    pb14 = part_b_summary["last_L14"]
    b_live = pb14["arms"]["live"]["l9_unfamiliar"]
    b_swap = pb14["arms"]["swap"]["l9_unfamiliar"]
    gate_b = bool(
        b_live["individual"]["ci95"][0] > 0.5
        and all(b_live["by_group"][g]["individual"] > 0.5 for g in GROUPS)
        and pb14["perm_l9"]["p_one_sided"] <= 0.01
        and pb14["paired_diffs_l9"]["live_minus_desc"]["ci95"][0] > 0.0
        and b_swap["individual"]["ci95"][1] < 0.5
        and pb14["paired_diffs_l9"]["live_minus_swap"]["ci95"][0] > 0.0
    )
    pc14 = part_c_summary["cut14"]
    c_live = pc14["arms"]["live"]["unfamiliar_pooled"]["prior_calibrated"]
    c_swap = pc14["arms"]["swap"]["unfamiliar_pooled"]["prior_calibrated"]
    c_diffs = pc14["paired_diffs_unfamiliar_pooled"]
    gate_c = bool(
        c_live["individual"]["ci95"][0] > 0.5
        and c_live["assigned"]["ci95"][0] > 0.5
        and all(
            c_live["by_group"][g]["individual"] > 0.5 and c_live["by_group"][g]["assigned"] > 0.5
            for g in GROUPS
        )
        and c_diffs["live_minus_shuffle_mean_ind"]["ci95"][0] > 0.0
        and c_diffs["live_minus_shuffle_mean_ass"]["ci95"][0] > 0.0
        and c_diffs["live_minus_desc_ind"]["ci95"][0] > 0.0
        and c_diffs["live_minus_desc_ass"]["ci95"][0] > 0.0
        and c_swap["individual"]["ci95"][1] < 0.5
        and c_swap["assigned"]["ci95"][1] < 0.5
        and c_diffs["live_minus_swap_ind"]["ci95"][0] > 0.0
        and c_diffs["live_minus_swap_ass"]["ci95"][0] > 0.0
    )

    return {
        "tier": meta["tier"],
        "commit": meta["commit"],
        "pre_run_bundle_sha256": meta["pre_run_bundle_sha256"],
        "size": meta["size"],
        "repo": meta["repo"],
        "revision": meta["revision"],
        "parity_checks": meta["parity_checks"],
        "gates": {"gate_a_ruler": gate_a, "gate_b_alignment": gate_b, "gate_c_steering": gate_c},
        "part_a": part_a_summary,
        "part_b": part_b_summary,
        "part_c": part_c_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle_dir", type=Path)
    ap.add_argument("raw_root", type=Path)
    ap.add_argument("out_json", type=Path)
    ap.add_argument("--sizes", nargs="+", default=["7", "1.5"])
    args = ap.parse_args()
    summary = {
        f"qwen_{s}": analyze_model_dir(args.bundle_dir, args.raw_root / f"qwen_{s}")
        for s in args.sizes
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w") as f:
        json.dump(summary, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: v["gates"] for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
