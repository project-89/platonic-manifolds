"""Replay draft tables from archived hit vectors, 7B scores, isomer steering and language charts.

Python 3.11, NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.9.1. Default checks evidence.json byte
for byte. Use --json to print the same regenerated document without writing.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
E7 = ROOT / "experiments/zero_nn_e7_frontier"
I5 = ROOT / "results/molecular_2d_replication_gpu"
LEAN = ROOT / "experiments/molecular_2d_replication_gpu/lean"
GRID = ROOT / "results/molecular_2d_matrix"
MATH = ROOT / "experiments/molecular_2d_matrix/lean"
L11 = ROOT / "results/molecular_2d_llm_positions"
L13 = ROOT / "results/molecular_2d_composition_cancellation"
L14 = ROOT / "results/molecular_2d_zero_mean_steering"
L9_PAIRS = ROOT / "results/molecular_2d_wording/panel/pairs.json"
PINS = {
    GRID / "receipts.sha256": "d5d8ea43ec243e3115f8e1015c328618c88ab1c7487ca0dbaa3c06bb8a91bb76",
    MATH / "receipt.json": "618c174a439c772beec5f41ac0dd94c510d45f2861a19772f979f8ffb568078f",
    E7 / "E7c.sha256": "2724c3f192e73467168a26571c89ffc5331e9837bb1c83a34ca85b0111f96c79",
    I5 / "receipts.sha256": "a5b69359105fac6c3c516cf5d47d836ea0435ef8bc15d10fb10736c44395ca6b",
    LEAN / "receipt.json": "e88f7b3c4e186b7e46a4f1c4d0998449617c6b08b9cc74c35be95d332cb22585",
    L11 / "receipts.sha256": "82433cea21aeb5b7a570441f1ea632a3a28b7088754068825b711de865e3b86c",
    L13 / "receipts.sha256": "3ffe353d8e2d4b4efabdb772392736b97e339e016cb7fbcf6fadd6c0a94c9678",
    L14 / "receipts.sha256": "6b7dc1aad924b6f060202a546ba4d4111b8af908a7961de9522c89d22550ff12",
    L9_PAIRS: "62d29fba6715039e34d12e41f77cb5e3ad0089171cb61404d7eff428ae3661b7",
}

# The original E7c script imports its GPU harness as a sibling module.
sys.path[:0] = [str(ROOT), str(E7)]
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import reproduce_e7c
from experiments.molecular_2d_replication_gpu import bridge, independent, report
from experiments.molecular_2d_zero_mean_steering import analyze as l14_analyze


def verify_digest(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.relative_to(ROOT)}")


def inputs():
    for path, digest in PINS.items():
        verify_digest(path, digest)
    # E7c's check_archive verifies every entry of the first manifest.
    pins = PINS.copy()
    for line in (GRID / "receipts.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name == "./reference/raw.npz" or (name.startswith("./main/") and
                (name.endswith("d256.npz") or "n100000d512." in name)):
            verify_digest(GRID / name, digest)
            pins[GRID / name] = digest
    for line in (I5 / "receipts.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = I5 / name
        verify_digest(path, digest)
        if path.suffix in {".zip", ".npz", ".json"}:
            pins[path] = digest
    for folder in (L11, L13, L14):
        for line in (folder / "receipts.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            path = folder / name
            if path.suffix == ".npz" and not path.exists():
                continue
            verify_digest(path, digest)
            if path.suffix == ".json":
                pins[path] = digest
    return [{"path": str(path.relative_to(ROOT)), "sha256": digest} for path, digest in pins.items()]


def class_steering():
    run = reproduce_e7c.check_archive()
    primary = reproduce_e7c.replay(run)
    # replay() recomputes and checks these full-pair comparisons against the archive.
    summary = run["e7c_summary"]
    tests = summary["H_E7c_2_tests"]
    controls = {
        "wrong_class": primary,
        "name_only": tests["name_ALL"],
        "class_centroid": summary["secondary_diagnostics"]["primary_vs_classcent_own"],
    }
    per_model = {}
    for name, block in reproduce_e7c.e7.CANON_LAYERS.items():
        arms = reproduce_e7c.read(reproduce_e7c.RESULTS / f"e7_eval_{name}.json")["e7c"]
        a, b, c = [arms[summary["val_selection"][k][0]] for k in ("lohe", "name_own", "classcent_own")]
        per_model[name] = dict(block=block, width=a["best_D_val"], graph=sum(a["hits"]),
                               wrong=sum(a["null_b_hits"]), name=sum(b["hits"]), center=sum(c["hits"]))
    fields = ("mean_b", "diff", "ci95", "p_two_sided", "inconclusive")
    return dict(
        tier="MEASURED (Audited)", scope="Historical E7c class steering with fixed graph couplings.",
        pairs=primary["n_pairs"], recipients=primary["n_recipients"], observations=primary["n_obs"],
        mean_a=primary["mean_a"], per_model=per_model, directional_p01=primary["n_recips_dir_p01"],
        controls={name: {k: row[k] for k in fields} for name, row in controls.items()},
        intervals="A minus B, 10,000 pair-cluster draws across fixed recipients. Seed 42.",
        gates={"H-E7c.1": primary["PASS"], "H-E7c.2": summary["H_E7c_2_PASS"]},
        holm=summary["H_E7c_2_holm"],
        archived_subset_p={k: row["p_two_sided"] for k, row in tests.items() if k != "name_ALL"},
        limitation="Holm uses two archived subset p-values because the run did not save eligibility masks.",
    )


def check_tables(folder, result, filename, arrays):
    if json.loads((folder / "report.json").read_bytes()) != result:
        raise ValueError(f"{folder.name} summary changed")
    with np.load(folder / filename) as saved:
        if set(saved.files) != set(arrays):
            raise ValueError(f"{folder.name} arms changed")
        for key, values in arrays.items():
            np.testing.assert_array_equal(values, saved[key], err_msg=key)


def seven():
    result, rows = report.evaluate(I5, ("7",))
    check_tables(I5 / "seven", result, "triples.npz", rows)
    independent.check(I5, seven=True)  # integer credits and separate clustered Holm calculation
    switches = result.pop("switches")["7"]
    for kind, block in result["strata"].items():
        n = block.pop("n")
        block.update(triples=n, molecules=3 * n)
        # Keep aggregate shuffle and dictionary controls. The NPZ retains each fit.
        for endpoint, arms in block.pop("models")["7"].items():
            block[endpoint] = {k: v for k, v in arms.items() if not k[-1].isdigit()}
        block["switches"] = {arm: switches[kind][arm] for arm in ("live", "zeronn", "fixed", "fp")}
    return result


def language_chart():
    folder = I5 / "bridge"
    with np.load(folder / "targets.npz") as truth:
        result, tables = bridge.evaluate(I5, truth)
    check_tables(folder, result, "scores.npz", tables)
    result["scope"] = "First rotation only. Descriptive paired triple intervals as in I5, no test or gate."
    for kind, arms in result["strata"].items():
        result["strata"][kind] = {k: arms[k] for k in ("live", "fixed", "fp", "shuffle", "gaussian")}
    return result


def scaling():
    """Section 7. Stored rows count strictly better candidates and ties at truth."""
    def credit(table):
        ahead, tied, _ = table
        return np.clip((10 - ahead) / tied, 0, 1)

    def matrix(n, width):
        return np.load(GRID / f"main/n{n}d{width}.npz")

    table = []
    for n in (1280, 5000, 10000, 50000, 100000):
        with matrix(n, 256) as z:
            values = [float(credit(z[f"iupac/{m}/128/live"]).mean()) for m in (768, n)]
            table.append(dict(anchors=n, fixed_budget=values[0], all_pairs=values[1]))
    with matrix(100000, 512) as z:
        top = {k: credit(z["iupac/100000/512/" + k]) for k in ("live", "fixed", "tokens")}
        np.testing.assert_array_equal(top["live"], top["fixed"])
    with np.load(GRID / "reference/raw.npz") as z:
        top["vote"] = credit(z["iupac/100000"])
    geom = json.loads((GRID / "main/n100000d512.json").read_bytes())["tasks"]["iupac"]["geometry"]["real"]
    gap = abs(geom["inner_x"] - geom["inner_y"])
    np.testing.assert_allclose([gap, gap/2], [geom["gap"], geom["worst_error_floor"]])
    pin = json.loads((MATH / "receipt.json").read_bytes())
    verify_digest(MATH / "Isometry.lean", pin["proofs"]["sha256"])
    return dict(tier="PRELIMINARY / EXPLORATORY", table=table,
                top10_512={k: float(v.sum()) for k, v in top.items()},
                scope="Top-ten counts from per-query ranks. The gap uses the two archived cosines.",
                isometry=dict(pair=geom["pair"], molecular=geom["inner_x"], language=geom["inner_y"],
                              gap=gap, floor=gap/2, bound="Molecular2D.pair_similarity_bound"))


def first_triple():
    """First stem triple follows the 27 ATC triples in the frozen file."""
    import io
    import zipfile
    rows = json.loads((I5 / "panel/panel.json").read_bytes())["rows"]
    j = 27
    triple = rows[3*j:3*j+3]
    with zipfile.ZipFile(I5 / "qwen-7.zip") as archive, np.load(io.BytesIO(archive.read("scores.npz"))) as z:
        k = z["arms"].tolist().index
        np.testing.assert_array_equal(z["lengths"][j], [r["length"] for r in triple])
        scores = z["token_logp"][:, j].sum(axis=-1, dtype=float) / z["lengths"][j]
        return dict(tier="PRELIMINARY / EXPLORATORY",
                    ids=[r["chembl_id"] for r in triple], names=[r["subject"] for r in triple],
                    state=z["scores"][k("live"), j].tolist(),
                    patched=scores[k("live")].tolist(), baseline=scores[k("unpatched")].tolist())


def formal():
    receipt = json.loads((LEAN / "receipt.json").read_bytes())
    verify_digest(LEAN / "AllRoles.lean", receipt["proofs"]["sha256"])
    return dict(tier=receipt["tier"], foundation=receipt["foundation"],
                theorem="Molecular2D.tripleWrong_eq",
                scope="Given unit row sums, two cyclic swaps on the same rows average (1-A)/2. "
                      "This replay checks source and receipt hashes only. No model score is proved.")


def verify_l14_raw(summary):
    """When locally archived raw part_s_steer.npz is present, replay all 9 gates and key arms."""
    raw_npz = L14 / "raw/part_s_steer.npz"
    if not raw_npz.exists():
        return False
    meta = json.loads((L14 / "raw/run_meta.json").read_bytes())
    arrs = dict(np.load(raw_npz))
    for k, v in arrs.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in M2D-L14 part_s_steer.npz[{k}]")

    pairs = json.loads(L9_PAIRS.read_bytes())
    groups = ("2-3", "2-4", "3-4")
    cells = [(g, e) for g in groups for e in ("F", "Cl", "Br")]
    l9_group = np.array([groups.index(p["group"]) for p in pairs], dtype=np.int32)
    l9_cell = np.array([cells.index((p["group"], p["element"])) for p in pairs], dtype=np.int32)
    if len(pairs) != 900 or not np.all(np.bincount(l9_cell, minlength=9) == 100):
        raise ValueError("Unexpected L9 panel stratification")
    boot_w = l14_analyze.stratified_boot_weights(l9_cell, n_boot=l14_analyze.N_BOOT, seed=l14_analyze.SEED)

    def pair_scores(fmt, site, arm, bundle, cal="prior_cal"):
        fmeta = meta["formats"][fmt]
        slices_map = {k: (int(v[0]), int(v[1])) for k, v in fmeta["set_slices"].items()}
        if bundle == "pooled_8_unfamiliar":
            b_slices = [slices_map[k] for k in ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4")]
        elif bundle.startswith("set_"):
            b_slices = [slices_map[bundle[4:]]]
        else:
            b_slices = [slices_map[bundle]]
        ai = list(fmeta["sites"][site]["arms"]).index(arm)
        lp = arrs[f"{fmt}__{site}__mean_lp"][ai]
        base = arrs[f"{fmt}__unpatched_mean_lp"] if cal == "prior_cal" else arrs[f"{fmt}__{site}__mu_origin_mean_lp"]
        return l14_analyze.score_triplets_per_pair(lp, base, b_slices, l9_group)

    def check_arm(fmt, site, arm, bundle, cal="prior_cal"):
        alpha = 0.05 if site == "cut14" else (0.05 / float(l14_analyze.BONF_SECONDARY_M))
        got = l14_analyze.summarize_pair_scores(*pair_scores(fmt, site, arm, bundle, cal), l9_group, boot_w, alpha=alpha)
        ref = summary["formats"][fmt]["sites"][site]["arms"][arm][f"{bundle}__{cal}"]
        if got != ref:
            raise ValueError(f"M2D-L14 raw replay mismatch for {fmt}/{site}/{arm}/{bundle}__{cal}")

    # Replay all 9 pre-registered gates directly from raw NPZ arrays.
    gate_specs = [
        ("S1_format_b_cut14_topo_add", "format_b", "cut14", "topo_live__add", "topo_live__add_swap",
         [f"topo_live__add_shuffle_{i}" for i in range(4)], "desc_15d__add", "topo_live__replace",
         "pooled_8_unfamiliar", "prior_cal", "prior_cal", 0.52, 0.55, 0.48, 0.45, 0.05, 0.02, 0.05),
        ("S2_format_b_cut14_morgan_add", "format_b", "cut14", "morgan_live__add", "morgan_live__add_swap",
         [f"morgan_live__add_shuffle_{i}" for i in range(4)], "desc_15d__add", "morgan_live__replace",
         "pooled_8_unfamiliar", "prior_cal", "prior_cal", 0.52, 0.55, 0.48, 0.45, 0.05, 0.02, 0.05),
        ("S3_topo_format_a_cut14_add", "format_a", "cut14", "topo_live__add", "topo_live__add_swap",
         [f"topo_live__add_shuffle_{i}" for i in range(4)], "desc_15d__add", "topo_live__replace",
         "unfamiliar_primary", "prior_cal", "prior_cal", 0.55, 0.60, 0.45, 0.40, 0.10, 0.05, 0.05),
        ("S3_morgan_format_a_cut14_add", "format_a", "cut14", "morgan_live__add", "morgan_live__add_swap",
         [f"morgan_live__add_shuffle_{i}" for i in range(4)], "desc_15d__add", "morgan_live__replace",
         "unfamiliar_primary", "prior_cal", "prior_cal", 0.55, 0.60, 0.45, 0.40, 0.10, 0.05, 0.05),
        ("S4_B_format_b_cut14_replace_mu_cal", "format_b", "cut14", "topo_live__replace", "topo_live__replace_swap",
         [f"topo_live__replace_shuffle_{i}" for i in range(4)], "desc_15d__replace", "topo_live__replace",
         "pooled_8_unfamiliar", "mu_cal", "prior_cal", 0.52, 0.55, 0.48, 0.45, 0.05, 0.02, 0.05),
        ("S4_A_format_a_cut14_replace_mu_cal", "format_a", "cut14", "topo_live__replace", "topo_live__replace_swap",
         [f"topo_live__replace_shuffle_{i}" for i in range(4)], "desc_15d__replace", "topo_live__replace",
         "unfamiliar_primary", "mu_cal", "prior_cal", 0.55, 0.60, 0.45, 0.40, 0.10, 0.05, 0.05),
    ]
    alpha_bonf = 0.05 / float(l14_analyze.BONF_SECONDARY_M)
    for sec in ("cut18", "cut21", "ml_14_20"):
        gate_specs.append((
            f"S5_format_b_{sec}_topo_add", "format_b", sec, "topo_live__add", "topo_live__add_swap",
            [f"topo_live__add_shuffle_{i}" for i in range(2)], "desc_15d__add", None,
            "pooled_8_unfamiliar", "prior_cal", None, 0.52, 0.55, 0.48, 0.45, 0.05, None, alpha_bonf,
        ))
    for (gname, fmt, site, live_a, swap_a, shuf_as, desc_a, rep_a, bundle, cal, rep_cal,
         ind_lb, ass_lb, sw_ind, sw_ass, sw_lb, rep_lb, alpha) in gate_specs:
        got = l14_analyze.evaluate_gate(
            live_pair=pair_scores(fmt, site, live_a, bundle, cal),
            swap_pair=pair_scores(fmt, site, swap_a, bundle, cal),
            shuf_pairs=[pair_scores(fmt, site, s, bundle, cal) for s in shuf_as],
            desc_pair=pair_scores(fmt, site, desc_a, bundle, cal),
            replace_pair=pair_scores(fmt, site, rep_a, bundle, rep_cal) if rep_a else None,
            l9_group=l9_group, boot_idx=boot_w,
            ind_lb_thresh=ind_lb, ass_lb_thresh=ass_lb,
            swap_ind_max=sw_ind, swap_ass_max=sw_ass,
            live_minus_swap_lb=sw_lb, replace_gain_lb=rep_lb, alpha=alpha,
        )
        if got != summary["gates"][gname]:
            raise ValueError(f"M2D-L14 raw gate replay mismatch for {gname}")

    # Replay all cited non-gating Format A controls, depth arms, and Format B wording diagnostics.
    for arm, cal in [
        ("topo_static_full__add", "prior_cal"), ("morgan_static_full__add", "prior_cal"),
        ("topo_live__replace", "prior_cal"), ("morgan_live__replace", "prior_cal"),
        ("morgan_live__replace", "mu_cal"), ("morgan_live__replace_swap", "mu_cal"),
        ("topo_live__add_alpha2", "prior_cal"), ("topo_live__add_linear", "prior_cal"),
    ]:
        check_arm("format_a", "cut14", arm, "unfamiliar_primary", cal)
    for site, arms in [
        ("cut18", ("topo_live__add", "topo_static_full__add", "topo_live__add_swap")),
        ("cut21", ("topo_live__add", "topo_static_full__add", "topo_live__add_swap",
                   "morgan_live__add", "morgan_live__add_swap", "desc_15d__add",
                   "topo_live__add_shuffle_0", "topo_live__add_shuffle_1")),
        ("ml_14_20", ("topo_live__add", "topo_static_full__add", "topo_live__add_swap")),
    ]:
        for arm in arms:
            for bundle in ("unfamiliar_primary", "unfamiliar_alt", "familiar_control"):
                check_arm("format_a", site, arm, bundle, "prior_cal")
    for site, bundle in (("cut18", "set_a3"), ("cut21", "set_b4")):
        for arm in ("topo_live__add", "topo_live__add_swap"):
            check_arm("format_b", site, arm, bundle, "prior_cal")
    return True


def isomer_steering():
    """Positional-isomer causal steering progression (M2D-L11, M2D-L13, M2D-L14) in frozen Qwen2.5-7B."""
    s11 = json.loads((L11 / "summary.json").read_bytes())
    s13 = json.loads((L13 / "summary.json").read_bytes())
    s14 = json.loads((L14 / "summary.json").read_bytes())
    verify_l14_raw(s14)

    def pack_l11(cut, arm, sub):
        entry = s11["qwen_7"]["part_c"][cut]["arms"][arm][sub]
        pc, rw = entry["prior_calibrated"], entry["raw"]
        return dict(
            ind=float(pc["individual"]["mean"]), ind_ci=[float(x) for x in pc["individual"]["ci95"]],
            ass=float(pc["assigned"]["mean"]), ass_ci=[float(x) for x in pc["assigned"]["ci95"]],
            same_choice=float(pc["same_choice"]),
            raw_ind=float(rw["individual"]["mean"]), raw_same_choice=float(rw["same_choice"]),
        )

    def pack_l13(cut, arm, sub="unfamiliar_primary"):
        pc = s13["llm_models"]["qwen_7"]["steering"][cut]["arms"][arm][sub]["prior_calibrated"]
        return dict(
            ind=float(pc["individual"]["mean"]), ind_ci=[float(x) for x in pc["individual"]["ci95"]],
            ass=float(pc["assigned"]["mean"]), ass_ci=[float(x) for x in pc["assigned"]["ci95"]],
            same_choice=float(pc["same_choice"]),
        )

    def pack_l14_arm(entry):
        return dict(
            ind=float(entry["ind"]), ind_ci=[float(x) for x in entry["ind_ci"]],
            ass=float(entry["ass"]), ass_ci=[float(x) for x in entry["ass_ci"]],
            same_choice=float(entry["same_choice"]), alpha=float(entry["alpha"]),
            by_contrast={g: float(entry["by_contrast"][g]["ind"]) for g in ("2-3", "2-4", "3-4")},
        )

    def pack_l14_gate(g):
        df = g["diffs"]
        out = dict(
            passed=bool(g["pass"]),
            checks_passed=int(sum(g["checks"].values())),
            checks_total=int(len(g["checks"])),
            live=pack_l14_arm(g["live"]),
            swap=dict(ind=float(g["swap"]["ind"]), ind_ci=[float(x) for x in g["swap"]["ind_ci"]],
                      ass=float(g["swap"]["ass"]), same_choice=float(g["swap"]["same_choice"])),
            live_minus_swap_ind=dict(diff=float(df["live_minus_swap_ind"]["diff"]),
                                     ci=[float(x) for x in df["live_minus_swap_ind"]["ci"]]),
            live_minus_mean_shuffle_ind=dict(diff=float(df["live_minus_mean_shuffle_ind"]["diff"]),
                                             ci=[float(x) for x in df["live_minus_mean_shuffle_ind"]["ci"]]),
            live_minus_desc_ind=dict(diff=float(df["live_minus_desc_ind"]["diff"]),
                                     ci=[float(x) for x in df["live_minus_desc_ind"]["ci"]]),
            max_shuffle_ind=float(df["max_shuffle_ind"]),
            max_shuffle_ass=float(df["max_shuffle_ass"]),
            desc_ind=float(df["desc_ind"]),
        )
        if "live_minus_replace_ind" in df:
            out["live_minus_replace_ind"] = dict(
                diff=float(df["live_minus_replace_ind"]["diff"]),
                ci=[float(x) for x in df["live_minus_replace_ind"]["ci"]],
            )
            out["replace_ind"] = float(df["replace_ind"])
            out["replace_same_choice"] = float(df["replace_same_choice"])
        return out

    gate_map = {
        "S1": "S1_format_b_cut14_topo_add",
        "S2": "S2_format_b_cut14_morgan_add",
        "S3_topo": "S3_topo_format_a_cut14_add",
        "S3_morgan": "S3_morgan_format_a_cut14_add",
        "S4_A": "S4_A_format_a_cut14_replace_mu_cal",
        "S4_B": "S4_B_format_b_cut14_replace_mu_cal",
        "S5_cut18": "S5_format_b_cut18_topo_add",
        "S5_cut21": "S5_format_b_cut21_topo_add",
        "S5_ml_14_20": "S5_format_b_ml_14_20_topo_add",
    }
    gates_out = {short: pack_l14_gate(s14["gates"][full]) for short, full in gate_map.items()}
    fa = s14["formats"]["format_a"]["sites"]
    fb = s14["formats"]["format_b"]["sites"]

    def pack_tri(site, arm):
        a = fa[site]["arms"][arm]
        return dict(
            primary=pack_l14_arm(a["unfamiliar_primary__prior_cal"]),
            alt=pack_l14_arm(a["unfamiliar_alt__prior_cal"]),
            familiar=pack_l14_arm(a["familiar_control__prior_cal"]),
        )

    return dict(
        tier="PRELIMINARY / EXPLORATORY",
        scope="Positional-isomer causal steering progression (M2D-L11, M2D-L13, M2D-L14) on 900 locked "
              "L9 within-scaffold pairs in frozen Qwen2.5-7B. Replays M2D-L14 gates and key arms directly "
              "from raw/part_s_steer.npz when locally archived, and always verifies tracked JSON receipts.",
        panel=dict(
            l8_refs=int(s14["bundle_lock"]["n_refs"]),
            l8_pairs=int(s14["bundle_lock"]["n_l8_pairs"]),
            l9_pairs=int(s14["bundle_lock"]["n_l9_pairs"]),
            contrasts=["2-3", "2-4", "3-4"],
            reuse_note="M2D-L11, M2D-L13, and M2D-L14 share the same locked 900-pair unseen L9 scaffold panel.",
        ),
        l11=dict(
            commit=s11["qwen_7"]["commit"],
            cut14=dict(
                live_primary=pack_l11("cut14", "live", "unfamiliar_primary"),
                live_pooled=pack_l11("cut14", "live", "unfamiliar_pooled"),
                swap_primary=pack_l11("cut14", "swap", "unfamiliar_primary"),
            ),
            cut7=dict(
                live_primary=pack_l11("cut7", "live", "unfamiliar_primary"),
                live_pooled=pack_l11("cut7", "live", "unfamiliar_pooled"),
                oracle_primary=pack_l11("cut7", "oracle_familiar", "unfamiliar_primary"),
            ),
        ),
        l13=dict(
            bundle_lock_commit=json.loads((L13 / "bundle_lock.json").read_bytes())["commit"],
            cut7=dict(
                pair_diff_l8_960=pack_l13("cut7", "pair_diff_l8_960"),
                gates_passed=int(sum(bool(v["pass"]) for v in s13["llm_models"]["qwen_7"]["steering"]["cut7"]["gates"].values())),
                gates_total=int(len(s13["llm_models"]["qwen_7"]["steering"]["cut7"]["gates"])),
            ),
            cut14=dict(
                baseline_full_prose_32d=pack_l13("cut14", "baseline_full_prose_32d"),
                pair_diff_l8_960=pack_l13("cut14", "pair_diff_l8_960"),
                pair_diff_l8_960_swap=pack_l13("cut14", "pair_diff_l8_960__swap"),
                stripped_pos_only_3=pack_l13("cut14", "stripped_pos_only_3"),
            ),
        ),
        l14=dict(
            bundle_lock_commit=s14["bundle_lock"]["commit"],
            execution_commit=s14["execution_commit"],
            gates_passed=int(sum(g["passed"] for g in gates_out.values())),
            gates_total=int(len(gates_out)),
            parity=dict(
                tokenizer_mismatches_a=int(s14["formats"]["format_a"]["parity"]["tokenizer_boundaries"]["mismatches"]),
                tokenizer_mismatches_b=int(s14["formats"]["format_b"]["parity"]["tokenizer_boundaries"]["mismatches"]),
                unpatched_bs1_vs_tile_a=float(s14["formats"]["format_a"]["parity"]["unpatched_batch_shape"]["bs1_vs_tile_max_abs"]),
                unpatched_bs1_vs_tile_b=float(s14["formats"]["format_b"]["parity"]["unpatched_batch_shape"]["bs1_vs_tile_max_abs"]),
                oracle_caveat="Molecular arms and tiled baselines ran at batch size 60 (0.0 tile spread); text-only oracle passes ran at batch size 3 and serve only as qualitative ceilings.",
            ),
            shuffle_note="Calibration shuffles are independent +/-1 sign flips across the 960 within-scaffold L8 calibration pairs, not full reference permutations.",
            gates=gates_out,
            format_a_cut14_controls=dict(
                topo_static_full_add=pack_l14_arm(fa["cut14"]["arms"]["topo_static_full__add"]["unfamiliar_primary__prior_cal"]),
                morgan_static_full_add=pack_l14_arm(fa["cut14"]["arms"]["morgan_static_full__add"]["unfamiliar_primary__prior_cal"]),
                topo_live_replace_prior=pack_l14_arm(fa["cut14"]["arms"]["topo_live__replace"]["unfamiliar_primary__prior_cal"]),
                morgan_live_replace_prior=pack_l14_arm(fa["cut14"]["arms"]["morgan_live__replace"]["unfamiliar_primary__prior_cal"]),
                morgan_live_replace_mu=pack_l14_arm(fa["cut14"]["arms"]["morgan_live__replace"]["unfamiliar_primary__mu_cal"]),
                morgan_live_replace_swap_mu=pack_l14_arm(fa["cut14"]["arms"]["morgan_live__replace_swap"]["unfamiliar_primary__mu_cal"]),
                desc_15d_add=pack_l14_arm(fa["cut14"]["arms"]["desc_15d__add"]["unfamiliar_primary__prior_cal"]),
                topo_live_add_alpha2=pack_l14_arm(fa["cut14"]["arms"]["topo_live__add_alpha2"]["unfamiliar_primary__prior_cal"]),
                topo_live_add_linear=pack_l14_arm(fa["cut14"]["arms"]["topo_live__add_linear"]["unfamiliar_primary__prior_cal"]),
            ),
            format_a_exploratory_depth=dict(
                cut18=dict(
                    topo_live_add=pack_tri("cut18", "topo_live__add"),
                    topo_static_full_add=pack_tri("cut18", "topo_static_full__add"),
                    topo_live_add_swap=pack_tri("cut18", "topo_live__add_swap"),
                ),
                cut21=dict(
                    topo_live_add=pack_tri("cut21", "topo_live__add"),
                    topo_static_full_add=pack_tri("cut21", "topo_static_full__add"),
                    topo_live_add_swap=pack_tri("cut21", "topo_live__add_swap"),
                    morgan_live_add=pack_tri("cut21", "morgan_live__add"),
                    morgan_live_add_swap=pack_tri("cut21", "morgan_live__add_swap"),
                    desc_15d_add=pack_tri("cut21", "desc_15d__add"),
                    shuffle_0=pack_tri("cut21", "topo_live__add_shuffle_0"),
                    shuffle_1=pack_tri("cut21", "topo_live__add_shuffle_1"),
                ),
                ml_14_20=dict(
                    topo_live_add=pack_tri("ml_14_20", "topo_live__add"),
                    topo_static_full_add=pack_tri("ml_14_20", "topo_static_full__add"),
                    topo_live_add_swap=pack_tri("ml_14_20", "topo_live__add_swap"),
                ),
            ),
            format_b_diagnostics=dict(
                cut18_a3=dict(
                    live=pack_l14_arm(fb["cut18"]["arms"]["topo_live__add"]["set_a3__prior_cal"]),
                    swap=pack_l14_arm(fb["cut18"]["arms"]["topo_live__add_swap"]["set_a3__prior_cal"]),
                ),
                cut21_b4=dict(
                    live=pack_l14_arm(fb["cut21"]["arms"]["topo_live__add"]["set_b4__prior_cal"]),
                    swap=pack_l14_arm(fb["cut21"]["arms"]["topo_live__add_swap"]["set_b4__prior_cal"]),
                ),
            ),
        ),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--json", action="store_true", help="print regenerated JSON instead of comparing")
    args = cli.parse_args()
    data = dict(status="draft", receipts=inputs(), e7c=class_steering(),
                i5=seven(), bridge=language_chart(), formal=formal(), scaling=scaling(),
                example=first_triple(), isomer_steering=isomer_steering())
    encoded = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.json:
        sys.stdout.write(encoded)
    elif (HERE / "evidence.json").read_bytes() != encoded.encode():
        raise SystemExit("Draft evidence differs from the recomputed tables.")
    else:
        print("Draft evidence verified. E7c, I5 7B, first triple, scaling, language chart and M2D-L11/L13/L14 replayed. 14B unmeasured.")


if __name__ == "__main__":
    main()
