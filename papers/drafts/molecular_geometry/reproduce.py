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
L15 = ROOT / "results/molecular_2d_prefix_ablation"
L15_PROTO = ROOT / "experiments/molecular_2d_prefix_ablation/PROTOCOL.md"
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
    L15_PROTO: "af122199ed4354324f26075e99ea1330f2b9dc90222d8a8feecc6301e975c9f6",
    L15 / "receipts.sha256": "828a759f5bc862314048a2b1c8ac4ef2eb016bbe9e46ccda7583b4c58eec009a",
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
from experiments.molecular_2d_prefix_ablation import analyze as l15_analyze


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
    for folder in (L11, L13, L14, L15):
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


def verify_l15_raw(summary):
    """When locally archived raw part_prefix_ablation.npz is present, replay all 6 gates, key arms, and parity."""
    raw_npz = L15 / "raw/part_prefix_ablation.npz"
    if not raw_npz.exists():
        return False

    # Optional full end-to-end replay via M2D_MOL_NPZ environment variable (portable; zero hardcoded paths).
    mol_env = os.environ.get("M2D_MOL_NPZ")
    if mol_env:
        mol_path = Path(mol_env)
        if not mol_path.exists():
            raise ValueError("M2D_MOL_NPZ path does not exist")
        expected_mol_sha = json.loads((L15 / "bundle_lock.json").read_bytes())["molecular_sha256"]
        verify_digest(mol_path, expected_mol_sha)
        full_replay = l15_analyze.analyze_run(L15 / "raw", mol_path, n_boot=l15_analyze.N_BOOT)
        if full_replay != summary:
            raise ValueError("M2D-L15 full analyze_run replay mismatch against summary.json")

    meta = json.loads((L15 / "raw/run_meta.json").read_bytes())
    arrs = dict(np.load(raw_npz))
    for k, v in arrs.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in M2D-L15 part_prefix_ablation.npz[{k}]")
    if float(meta.get("max_tile_copy_spread", 0.0)) != 0.0:
        raise ValueError(f"Unexpected M2D-L15 max_tile_copy_spread: {meta.get('max_tile_copy_spread')}")

    pairs = json.loads(L9_PAIRS.read_bytes())
    groups = ("2-3", "2-4", "3-4")
    cells = [(g, e) for g in groups for e in ("F", "Cl", "Br")]
    l9_group = np.array([groups.index(p["group"]) for p in pairs], dtype=np.int32)
    l9_cell = np.array([cells.index((p["group"], p["element"])) for p in pairs], dtype=np.int32)
    if len(pairs) != 900 or not np.all(np.bincount(l9_cell, minlength=9) == 100):
        raise ValueError("Unexpected L9 panel stratification")
    boot_w = l15_analyze.stratified_boot_weights(l9_cell, n_boot=l15_analyze.N_BOOT, seed=l15_analyze.SEED)

    b1_map = {k: tuple(v) for k, v in meta["token_info"]["block1_set_slices"].items()}
    b2_map = {k: tuple(v) for k, v in meta["token_info"]["block2_set_slices"].items()}
    b3_map = {k: tuple(v) for k, v in meta["token_info"]["block3_set_slices"].items()}
    b1_prim = [b1_map[s] for s in l15_analyze.BLOCK1_PRIMARY_SETS]
    l9_prim = [b2_map[s] for s in l15_analyze.L9_PRIMARY_SETS]

    def pair_scores(block, cut, arm, slices, metric="tail_mean_lp"):
        idx = meta["arms"][block][cut].index(arm)
        return l15_analyze.score_triplets_per_pair(
            arrs[f"{block}__{cut}__{metric}"][idx],
            arrs[f"{block}__unpatched__{metric}"][0],
            slices,
            l9_group,
        )

    def check_arm(block, cut, arm, slices, ref, metric="tail_mean_lp"):
        alpha = 0.05 if cut == "cut21" else l15_analyze.CUT14_ALPHA
        got = l15_analyze.summarize_pair_scores(*pair_scores(block, cut, arm, slices, metric), l9_group, boot_w, alpha=alpha)
        if got != ref:
            raise ValueError(f"M2D-L15 raw arm replay mismatch for {block}/{cut}/{arm}/{metric}")

    def check_oracle(block, cut, oname, slices, ref, metric="tail_mean_lp"):
        got = l15_analyze.score_oracle_3(
            arrs[f"{block}__{cut}__oracle_{oname}__{metric}"],
            arrs[f"{block}__unpatched__{metric}"][0],
            slices,
        )
        if got != ref:
            raise ValueError(f"M2D-L15 raw oracle replay mismatch for {block}/{cut}/{oname}")

    # Replay all 6 pre-registered gates directly from raw NPZ arrays.
    b1_k0 = pair_scores("block1", "cut21", "k0__topo_live__single", b1_prim)
    p1 = l15_analyze.eval_standard_gate(
        live_p=b1_k0,
        swap_p=pair_scores("block1", "cut21", "k0__topo_live__single_swap", b1_prim),
        shuf_ps=[pair_scores("block1", "cut21", f"k0__topo_live__single_shuf_{i}", b1_prim) for i in range(4)],
        desc_p=pair_scores("block1", "cut21", "k0__desc_15d__single", b1_prim),
        l9_group=l9_group, boot_w=boot_w,
        ind_lb=0.60, ass_lb=0.65, same_max=0.70, swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=0.15,
    )
    if p1 != summary["gates"]["P1"]:
        raise ValueError("M2D-L15 raw gate replay mismatch for P1")

    b1_k10_sg = pair_scores("block1", "cut21", "k10__topo_live__single", b1_prim)
    curve_ps = [pair_scores("block1", "cut21", f"k{k}__topo_live__single", b1_prim) for k in l15_analyze.K_VALUES]
    curve_ind = np.array([float(p[0].mean()) for p in curve_ps], dtype=np.float64)
    curve_ass = np.array([float(p[1].mean()) for p in curve_ps], dtype=np.float64)
    d_k0_k10_ind = l15_analyze.paired_diff_summary(b1_k0[0], b1_k10_sg[0], boot_w, alpha=0.05)
    d_k0_k10_ass = l15_analyze.paired_diff_summary(b1_k0[1], b1_k10_sg[1], boot_w, alpha=0.05)
    rho_ind = l15_analyze.spearman_rho(np.array(l15_analyze.K_VALUES, dtype=np.float64), curve_ind)
    p2_checks = {
        "gate_p1_pass": p1["pass"],
        "ind_k0_minus_k10_ci_lb_gt_05": d_k0_k10_ind["ci"][0] > 0.05,
        "ass_k0_minus_k10_ci_lb_gt_05": d_k0_k10_ass["ci"][0] > 0.05,
        "spearman_rho_lt_0": rho_ind < 0.0,
    }
    p2 = {
        "pass": bool(all(p2_checks.values())),
        "checks": p2_checks,
        "k_values": list(l15_analyze.K_VALUES),
        "curve_ind": [float(v) for v in curve_ind],
        "curve_ass": [float(v) for v in curve_ass],
        "spearman_rho_ind": rho_ind,
        "k0_minus_k10_ind": d_k0_k10_ind,
        "k0_minus_k10_ass": d_k0_k10_ass,
    }
    if p2 != summary["gates"]["P2"]:
        raise ValueError("M2D-L15 raw gate replay mismatch for P2")

    p3 = l15_analyze.eval_standard_gate(
        live_p=pair_scores("block1", "cut21", "k10__topo_live__stream_a1.0", b1_prim),
        swap_p=pair_scores("block1", "cut21", "k10__topo_live__stream_a1.0_swap", b1_prim),
        shuf_ps=[pair_scores("block1", "cut21", f"k10__topo_live__stream_a1.0_shuf_{i}", b1_prim) for i in range(4)],
        desc_p=pair_scores("block1", "cut21", "k10__desc_15d__stream_a1.0", b1_prim),
        l9_group=l9_group, boot_w=boot_w,
        ind_lb=0.55, ass_lb=0.60, same_max=0.75, swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=0.10,
        baseline_p=b1_k10_sg, baseline_gain_lb=0.03, baseline_label="k10_single",
    )
    if p3 != summary["gates"]["P3"]:
        raise ValueError("M2D-L15 raw gate replay mismatch for P3")

    b2_sg = pair_scores("block2", "cut21", "topo_live__single", l9_prim)
    p4 = l15_analyze.eval_standard_gate(
        live_p=pair_scores("block2", "cut21", "topo_live__stream_a1.0", l9_prim),
        swap_p=pair_scores("block2", "cut21", "topo_live__stream_a1.0_swap", l9_prim),
        shuf_ps=[pair_scores("block2", "cut21", f"topo_live__stream_a1.0_shuf_{i}", l9_prim) for i in range(4)],
        desc_p=pair_scores("block2", "cut21", "desc_15d__stream_a1.0", l9_prim),
        l9_group=l9_group, boot_w=boot_w,
        ind_lb=0.55, ass_lb=0.60, same_max=0.75, swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=0.10,
        baseline_p=b2_sg, baseline_gain_lb=0.03, baseline_label="colon_single",
    )
    if p4 != summary["gates"]["P4"]:
        raise ValueError("M2D-L15 raw gate replay mismatch for P4")

    b3_live_full = pair_scores("block3", "cut21", "topo_live__branch_single", l9_prim, "full_mean_lp")
    b2_sg_full = pair_scores("block2", "cut21", "topo_live__single", l9_prim, "full_mean_lp")
    d_b3_b2_full = l15_analyze.paired_diff_summary(b3_live_full[0], b2_sg_full[0], boot_w, alpha=0.05)
    breadth_sets = []
    for s in l15_analyze.L9_PRIMARY_SETS:
        lv_s = pair_scores("block3", "cut21", "topo_live__branch_single", [b3_map[s]], "tail_mean_lp")[0].mean()
        sw_s = pair_scores("block3", "cut21", "topo_live__branch_single_swap", [b3_map[s]], "tail_mean_lp")[0].mean()
        if float(lv_s) > 0.55 and float(sw_s) < 0.45:
            breadth_sets.append(s)
    p5 = l15_analyze.eval_standard_gate(
        live_p=pair_scores("block3", "cut21", "topo_live__branch_single", l9_prim, "tail_mean_lp"),
        swap_p=pair_scores("block3", "cut21", "topo_live__branch_single_swap", l9_prim, "tail_mean_lp"),
        shuf_ps=[pair_scores("block3", "cut21", f"topo_live__branch_single_shuf_{i}", l9_prim, "tail_mean_lp") for i in range(4)],
        desc_p=pair_scores("block3", "cut21", "desc_15d__branch_single", l9_prim, "tail_mean_lp"),
        l9_group=l9_group, boot_w=boot_w,
        ind_lb=0.58, ass_lb=0.63, same_max=0.75, swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=0.12,
        extra_checks={
            "matched_full_branch_minus_colon_single_ci_lb": d_b3_b2_full["ci"][0] > 0.05,
            "breadth_ge_6_of_8": len(breadth_sets) >= 6,
        },
        extra_meta={
            "matched_full_window_branch_minus_colon_single_ind": d_b3_b2_full,
            "matched_full_branch_ind": float(b3_live_full[0].mean()),
            "matched_full_colon_single_ind": float(b2_sg_full[0].mean()),
            "breadth_count": len(breadth_sets),
            "breadth_passing_sets": breadth_sets,
        },
    )
    if p5 != summary["gates"]["P5"]:
        raise ValueError("M2D-L15 raw gate replay mismatch for P5")

    b1_14_k0 = pair_scores("block1", "cut14", "k0__topo_live__single", b1_prim)
    b1_14_k0_sw = pair_scores("block1", "cut14", "k0__topo_live__single_swap", b1_prim)
    b1_14_k10 = pair_scores("block1", "cut14", "k10__topo_live__single", b1_prim)
    b1_14_k0_s = l15_analyze.summarize_pair_scores(*b1_14_k0, l9_group, boot_w, alpha=l15_analyze.CUT14_ALPHA)
    b1_14_k0_sw_s = l15_analyze.summarize_pair_scores(*b1_14_k0_sw, l9_group, boot_w, alpha=l15_analyze.CUT14_ALPHA)
    d14_k0_k10 = l15_analyze.paired_diff_summary(b1_14_k0[0], b1_14_k10[0], boot_w, alpha=l15_analyze.CUT14_ALPHA)
    p6a_checks = {
        "cut14_k0_ind_ci_lb_gt_55": b1_14_k0_s["ind_ci"][0] > 0.55,
        "cut14_k0_swap_lt_45": b1_14_k0_sw_s["ind"] < 0.45,
        "cut14_k0_minus_k10_ci_lb_gt_03": d14_k0_k10["ci"][0] > 0.03,
    }
    p6a = {"pass": bool(all(p6a_checks.values())), "checks": p6a_checks, "k0": b1_14_k0_s, "k0_swap": b1_14_k0_sw_s, "k0_minus_k10_ind": d14_k0_k10}
    p6b = l15_analyze.eval_standard_gate(
        live_p=pair_scores("block3", "cut14", "topo_live__branch_single", l9_prim),
        swap_p=pair_scores("block3", "cut14", "topo_live__branch_single_swap", l9_prim),
        shuf_ps=[pair_scores("block3", "cut14", f"topo_live__branch_single_shuf_{i}", l9_prim) for i in range(2)],
        desc_p=pair_scores("block3", "cut14", "desc_15d__branch_single", l9_prim),
        l9_group=l9_group, boot_w=boot_w,
        ind_lb=0.54, ass_lb=0.58, same_max=0.75, swap_ind_max=0.46, swap_ass_max=0.46, live_minus_swap_lb=0.08,
        alpha=l15_analyze.CUT14_ALPHA,
    )
    p6 = {"pass": bool(p6a["pass"] and p6b["pass"]), "alpha": l15_analyze.CUT14_ALPHA, "P6a": p6a, "P6b": p6b}
    if p6 != summary["gates"]["P6"]:
        raise ValueError("M2D-L15 raw gate replay mismatch for P6")

    # Replay cited Block 1 decay-curve, 2x2 factorial, and control arms + batch-60 oracles.
    b1_ref = summary["blocks"]["block1"]["cut21"]
    for arm in (
        "k0__topo_live__single", "k1__topo_live__single", "k3__topo_live__single",
        "k6__topo_live__single", "k10__topo_live__single",
        "fixed_k0_at_k1__topo_live__single", "fixed_k0_at_k3__topo_live__single", "fixed_k0_at_k6__topo_live__single",
        "cross_k10_at_k0__topo_live__single", "cross_k10_at_k0__topo_live__single_swap",
        "cross_k0_at_k10__topo_live__single", "cross_k0_at_k10__topo_live__single_swap",
        "k0__topo_live__stream_a1.0", "k0__topo_live__stream_a1.0_swap",
        "k1__topo_live__stream_a1.0", "k1__topo_live__stream_a1.0_swap",
        "k3__topo_live__stream_a1.0", "k3__topo_live__stream_a1.0_swap",
        "k6__topo_live__stream_a1.0", "k6__topo_live__stream_a1.0_swap",
        "k10__topo_live__stream_a1.0", "k10__topo_live__stream_a0.5",
        "k0__topo_static_full__single", "k0__morgan_live__single", "k0__desc_15d__single",
        "k10__topo_static_full__stream_a1.0", "k10__desc_15d__stream_a1.0",
    ):
        check_arm("block1", "cut21", arm, b1_prim, b1_ref["arms"][arm]["pooled_3_unfamiliar"])
    for arm in ("k0__topo_live__single", "k0__topo_live__stream_a1.0", "k10__topo_live__stream_a1.0"):
        for sname in l15_analyze.BLOCK1_ALL_SETS:
            check_arm("block1", "cut21", arm, [b1_map[sname]], b1_ref["arms"][arm]["by_set"][sname])
    for oname in (
        "k0__single", "k1__single", "k3__single", "k6__single", "k10__single",
        "fixed_k0_at_k1", "fixed_k0_at_k3", "fixed_k0_at_k6",
        "cross_k10_at_k0", "cross_k0_at_k10",
        "k0__stream_a1.0", "k1__stream_a1.0", "k3__stream_a1.0", "k6__stream_a1.0", "k10__stream_a1.0",
    ):
        check_oracle("block1", "cut21", oname, b1_prim, b1_ref["oracles"][oname]["pooled_3_unfamiliar"])

    # Replay cited Block 2 and Block 3 arms, per-set splits, and oracles.
    b2_ref = summary["blocks"]["block2"]["cut21"]
    for arm in ("topo_live__single", "topo_live__stream_a1.0"):
        check_arm("block2", "cut21", arm, l9_prim, b2_ref["arms"][arm]["pooled_8_unfamiliar"])
        for sname in l15_analyze.L9_ALL_SETS:
            check_arm("block2", "cut21", arm, [b2_map[sname]], b2_ref["arms"][arm]["by_set"][sname])
    for oname in ("single", "stream_a1.0"):
        check_oracle("block2", "cut21", oname, l9_prim, b2_ref["oracles"][oname]["pooled_8_unfamiliar"])
    for arm in ("topo_live__stream_a1.0", "topo_live__stream_a1.0_swap"):
        check_arm("block2", "cut14", arm, l9_prim, summary["blocks"]["block2"]["cut14"]["arms"][arm]["pooled_8_unfamiliar"])

    b3_ref = summary["blocks"]["block3"]["cut21"]
    for arm in (
        "topo_live__branch_single", "topo_live__branch_single_swap",
        "topo_static_full__branch_single", "morgan_live__branch_single", "desc_15d__branch_single",
    ):
        check_arm("block3", "cut21", arm, l9_prim, b3_ref["arms"][arm]["pooled_8_unfamiliar"])
    check_arm("block3", "cut21", "topo_live__branch_single", l9_prim,
              b3_ref["arms"]["topo_live__branch_single"]["pooled_8_full_mean_lp"], metric="full_mean_lp")
    for arm in ("topo_live__branch_single", "topo_live__branch_single_swap"):
        for sname in l15_analyze.L9_ALL_SETS:
            check_arm("block3", "cut21", arm, [b3_map[sname]], b3_ref["arms"][arm]["by_set"][sname])
    check_oracle("block3", "cut21", "branch_single", l9_prim, b3_ref["oracles"]["branch_single"]["pooled_8_unfamiliar"])

    # Exact consistency: Block 3 b4 (stem == "") equals Block 2 b4 single_tok bit-for-bit.
    b2_idx = meta["arms"]["block2"]["cut21"].index("topo_live__single")
    b3_idx = meta["arms"]["block3"]["cut21"].index("topo_live__branch_single")
    b4_s0, b4_s1 = b2_map["b4"]
    if not np.array_equal(arrs["block2__cut21__tail_mean_lp"][b2_idx, :, b4_s0:b4_s1],
                          arrs["block3__cut21__tail_mean_lp"][b3_idx, :, b4_s0:b4_s1]):
        raise ValueError("M2D-L15 Block 2 vs Block 3 b4 bit-exact check failed")

    # Cross-experiment bit-exact parity against M2D-L14 Format B cut21 (all 54,000 scores + 30 unpatched).
    l14_raw_npz = L14 / "raw/part_s_steer.npz"
    if l14_raw_npz.exists():
        m14 = json.loads((L14 / "raw/run_meta.json").read_bytes())
        a14 = np.load(l14_raw_npz)
        i14 = list(m14["formats"]["format_b"]["sites"]["cut21"]["arms"]).index("topo_live__add")
        if not np.array_equal(a14["format_b__cut21__mean_lp"][i14], arrs["block2__cut21__full_mean_lp"][b2_idx]):
            raise ValueError("M2D-L15 Block 2 single vs M2D-L14 Format B cut21 mismatch")
        if not np.array_equal(a14["format_b__unpatched_mean_lp"], arrs["block2__unpatched__full_mean_lp"][0]):
            raise ValueError("M2D-L15 Block 2 unpatched vs M2D-L14 Format B unpatched mismatch")
    return True


def isomer_steering():
    """Positional-isomer causal steering progression (M2D-L11, M2D-L13, M2D-L14, M2D-L15) in frozen Qwen2.5-7B."""
    s11 = json.loads((L11 / "summary.json").read_bytes())
    s13 = json.loads((L13 / "summary.json").read_bytes())
    s14 = json.loads((L14 / "summary.json").read_bytes())
    s15 = json.loads((L15 / "summary.json").read_bytes())
    verify_l14_raw(s14)
    verify_l15_raw(s15)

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

    def pack_l15_arm(entry):
        return dict(
            ind=float(entry["ind"]), ind_ci=[float(x) for x in entry["ind_ci"]],
            ass=float(entry["ass"]), ass_ci=[float(x) for x in entry["ass_ci"]],
            same_choice=float(entry["same_choice"]), alpha=float(entry["alpha"]),
            by_contrast={g: float(entry["by_contrast"][g]["ind"]) for g in ("2-3", "2-4", "3-4")},
        )

    def pack_l15_std_gate(g, baseline_key=None):
        df = g["diffs"]
        out = dict(
            passed=bool(g["pass"]),
            checks_passed=int(sum(g["checks"].values())),
            checks_total=int(len(g["checks"])),
            live=pack_l15_arm(g["live"]),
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
        if baseline_key:
            out[f"live_minus_{baseline_key}_ind"] = dict(
                diff=float(df[f"live_minus_{baseline_key}_ind"]["diff"]),
                ci=[float(x) for x in df[f"live_minus_{baseline_key}_ind"]["ci"]],
            )
            out[f"{baseline_key}_ind"] = float(df[f"{baseline_key}_ind"])
        return out

    b1_21 = s15["blocks"]["block1"]["cut21"]
    b2_21 = s15["blocks"]["block2"]["cut21"]
    b2_14 = s15["blocks"]["block2"]["cut14"]
    b3_21 = s15["blocks"]["block3"]["cut21"]
    g15 = s15["gates"]
    p5_extra = g15["P5"]["extra"]
    p5_out = pack_l15_std_gate(g15["P5"])
    p5_out.update(
        matched_full_branch_ind=float(p5_extra["matched_full_branch_ind"]),
        matched_full_colon_single_ind=float(p5_extra["matched_full_colon_single_ind"]),
        matched_full_branch_minus_colon_single_ind=dict(
            diff=float(p5_extra["matched_full_window_branch_minus_colon_single_ind"]["diff"]),
            ci=[float(x) for x in p5_extra["matched_full_window_branch_minus_colon_single_ind"]["ci"]],
        ),
        breadth_count=int(p5_extra["breadth_count"]),
        breadth_passing_sets=list(p5_extra["breadth_passing_sets"]),
    )
    p3_out = pack_l15_std_gate(g15["P3"], baseline_key="k10_single")
    p3_out["by_set_ind"] = {
        sn: float(b1_21["arms"]["k10__topo_live__stream_a1.0"]["by_set"][sn]["ind"])
        for sn in ("d_prim", "d_alt", "d_num", "d_fam")
    }
    p4_out = pack_l15_std_gate(g15["P4"], baseline_key="colon_single")
    p4_out["by_set_ind"] = {
        sn: float(b2_21["arms"]["topo_live__stream_a1.0"]["by_set"][sn]["ind"])
        for sn in ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar")
    }

    p6a_raw, p6b_raw = g15["P6"]["P6a"], g15["P6"]["P6b"]
    p6_out = dict(
        passed=bool(g15["P6"]["pass"]),
        alpha=float(g15["P6"]["alpha"]),
        P6a=dict(
            passed=bool(p6a_raw["pass"]),
            checks_passed=int(sum(p6a_raw["checks"].values())),
            checks_total=int(len(p6a_raw["checks"])),
            k0=pack_l15_arm(p6a_raw["k0"]),
            k0_swap=dict(ind=float(p6a_raw["k0_swap"]["ind"]), ass=float(p6a_raw["k0_swap"]["ass"])),
            k0_minus_k10_ind=dict(diff=float(p6a_raw["k0_minus_k10_ind"]["diff"]),
                                  ci=[float(x) for x in p6a_raw["k0_minus_k10_ind"]["ci"]]),
        ),
        P6b=pack_l15_std_gate(p6b_raw),
    )

    decay_curve = []
    for k in (0, 1, 3, 6, 10):
        fk_arm = "k0__topo_live__single" if k == 0 else (
            "cross_k0_at_k10__topo_live__single" if k == 10 else f"fixed_k0_at_k{k}__topo_live__single"
        )
        fk_orc = "k0__single" if k == 0 else ("cross_k0_at_k10" if k == 10 else f"fixed_k0_at_k{k}")
        decay_curve.append(dict(
            k=k,
            patch_pos=int(s15["meta"]["token_info"]["block1_patch_pos_by_k"][str(k)]),
            cal_rad=float(s15["meta"]["cal_geom"]["cut21"]["block1"][str(k)]["rad"]),
            single=pack_l15_arm(b1_21["arms"][f"k{k}__topo_live__single"]["pooled_3_unfamiliar"]),
            fixed_k0=pack_l15_arm(b1_21["arms"][fk_arm]["pooled_3_unfamiliar"]),
            stream_a1=pack_l15_arm(b1_21["arms"][f"k{k}__topo_live__stream_a1.0"]["pooled_3_unfamiliar"]),
            stream_a1_swap_ind=float(b1_21["arms"][f"k{k}__topo_live__stream_a1.0_swap"]["pooled_3_unfamiliar"]["ind"]),
            oracle_single_ind=float(b1_21["oracles"][f"k{k}__single"]["pooled_3_unfamiliar"]["ind"]),
            oracle_fixed_k0_ind=float(b1_21["oracles"][fk_orc]["pooled_3_unfamiliar"]["ind"]),
            oracle_stream_a1_ind=float(b1_21["oracles"][f"k{k}__stream_a1.0"]["pooled_3_unfamiliar"]["ind"]),
        ))

    def pack_fact(arm, swap_arm, oname):
        return dict(
            live=pack_l15_arm(b1_21["arms"][arm]["pooled_3_unfamiliar"]),
            swap_ind=float(b1_21["arms"][swap_arm]["pooled_3_unfamiliar"]["ind"]),
            oracle_ind=float(b1_21["oracles"][oname]["pooled_3_unfamiliar"]["ind"]),
            oracle_ass=float(b1_21["oracles"][oname]["pooled_3_unfamiliar"]["ass"]),
        )

    b3_by_set = {}
    for sn in ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar"):
        info = s15["meta"]["token_info"]["block3_set_info"][sn]
        lv = b3_21["arms"]["topo_live__branch_single"]["by_set"][sn]
        sw = b3_21["arms"]["topo_live__branch_single_swap"]["by_set"][sn]
        b3_by_set[sn] = dict(
            k_shared=int(info["k_shared"]),
            pair_k_after_stem={g: int(v) for g, v in info["pair_k_after_stem"].items()},
            b2_single_ind=float(b2_21["arms"]["topo_live__single"]["by_set"][sn]["ind"]),
            b2_stream_ind=float(b2_21["arms"]["topo_live__stream_a1.0"]["by_set"][sn]["ind"]),
            b3_live=pack_l15_arm(lv),
            b3_swap_ind=float(sw["ind"]),
            breadth_pass=(sn in p5_extra["breadth_passing_sets"]) if sn in l15_analyze.L9_PRIMARY_SETS else None,
        )

    zero_keys = (
        "before_single", "before_stream", "head", "noop_single", "noop_stream",
        "prefix", "tail_vs_full_noop", "tail_vs_full_single_probe", "tail_vs_full_stream_probe",
    )
    parity_zero_ok = sum(
        int(float(s15["meta"]["parity"][cut][k]) == 0.0)
        for cut in ("cut21", "cut14") for k in zero_keys
    )
    if parity_zero_ok != 18:
        raise ValueError(f"Expected 18 exact 0.0 parity checks in M2D-L15, got {parity_zero_ok}")

    return dict(
        tier="PRELIMINARY / EXPLORATORY",
        scope="Positional-isomer causal steering progression (M2D-L11, M2D-L13, M2D-L14, M2D-L15) on 900 locked "
              "L9 within-scaffold pairs in frozen Qwen2.5-7B. Replays M2D-L14 and M2D-L15 gates and key arms directly "
              "from locally archived raw NPZ arrays when present, and always verifies tracked JSON receipts.",
        panel=dict(
            l8_refs=int(s14["bundle_lock"]["n_refs"]),
            l8_pairs=int(s14["bundle_lock"]["n_l8_pairs"]),
            l9_pairs=int(s14["bundle_lock"]["n_l9_pairs"]),
            contrasts=["2-3", "2-4", "3-4"],
            reuse_note="M2D-L11, M2D-L13, M2D-L14, and M2D-L15 share the same locked 900-pair unseen L9 scaffold panel.",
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
        l15=dict(
            bundle_lock_commit=s15["meta"]["bundle_lock"]["commit"],
            execution_commit=s15["meta"]["execution_commit"],
            revision=s15["meta"]["revision"],
            batch_size=int(s15["meta"]["batch_size"]),
            lam_diff=float(s15["meta"]["lam_diff"]),
            seed=int(s15["seed"]),
            n_boot=int(s15["n_boot"]),
            gates_passed=int(s15["gate_summary"]["passed"]),
            gates_total=int(s15["gate_summary"]["total"]),
            parity=dict(
                zero_checks_exact_zero=parity_zero_ok,
                zero_checks_total=18,
                max_tile_copy_spread=float(s15["meta"]["max_tile_copy_spread"]),
                block2_vs_block3_unpatched_full_diff=float(s15["meta"]["token_info"]["block2_vs_block3_unpatched_full_diff"]),
                block2_vs_block3_b4_single_max_diff=float(s15["meta"]["block2_vs_block3_b4_single_max_diff"]),
                batch_matching_note="All unpatched baselines (1x60 tiled), 3-row text-only exact oracles (3x20 tiled), and 1,800-molecule arms (30x60) ran at exact matched batch_size = 60 with 0.0 tile copy spread.",
            ),
            gates=dict(
                P1=pack_l15_std_gate(g15["P1"]),
                P2=dict(
                    passed=bool(g15["P2"]["pass"]),
                    checks_passed=int(sum(g15["P2"]["checks"].values())),
                    checks_total=int(len(g15["P2"]["checks"])),
                    k_values=list(g15["P2"]["k_values"]),
                    curve_ind=[float(v) for v in g15["P2"]["curve_ind"]],
                    curve_ass=[float(v) for v in g15["P2"]["curve_ass"]],
                    spearman_rho_ind=float(g15["P2"]["spearman_rho_ind"]),
                    k0_minus_k10_ind=dict(diff=float(g15["P2"]["k0_minus_k10_ind"]["diff"]),
                                          ci=[float(x) for x in g15["P2"]["k0_minus_k10_ind"]["ci"]]),
                    k0_minus_k10_ass=dict(diff=float(g15["P2"]["k0_minus_k10_ass"]["diff"]),
                                          ci=[float(x) for x in g15["P2"]["k0_minus_k10_ass"]["ci"]]),
                ),
                P3=p3_out,
                P4=p4_out,
                P5=p5_out,
                P6=p6_out,
            ),
            block1_cut21=dict(
                decay_curve=decay_curve,
                factorial_2x2=dict(
                    cal0_inj0=pack_fact("k0__topo_live__single", "k0__topo_live__single_swap", "k0__single"),
                    cal10_inj0=pack_fact("cross_k10_at_k0__topo_live__single", "cross_k10_at_k0__topo_live__single_swap", "cross_k10_at_k0"),
                    cal0_inj10=pack_fact("cross_k0_at_k10__topo_live__single", "cross_k0_at_k10__topo_live__single_swap", "cross_k0_at_k10"),
                    cal10_inj10=pack_fact("k10__topo_live__single", "k10__topo_live__single_swap", "k10__single"),
                ),
                controls=dict(
                    k0_topo_static_full=pack_l15_arm(b1_21["arms"]["k0__topo_static_full__single"]["pooled_3_unfamiliar"]),
                    k0_morgan_live=pack_l15_arm(b1_21["arms"]["k0__morgan_live__single"]["pooled_3_unfamiliar"]),
                    k0_desc_15d=pack_l15_arm(b1_21["arms"]["k0__desc_15d__single"]["pooled_3_unfamiliar"]),
                    k0_stream_a1=dict(
                        pooled=pack_l15_arm(b1_21["arms"]["k0__topo_live__stream_a1.0"]["pooled_3_unfamiliar"]),
                        swap_ind=float(b1_21["arms"]["k0__topo_live__stream_a1.0_swap"]["pooled_3_unfamiliar"]["ind"]),
                        by_set_ind={
                            sn: float(b1_21["arms"]["k0__topo_live__stream_a1.0"]["by_set"][sn]["ind"])
                            for sn in ("d_prim", "d_alt", "d_num", "d_fam")
                        },
                    ),
                    k10_topo_static_full_stream_a1=pack_l15_arm(b1_21["arms"]["k10__topo_static_full__stream_a1.0"]["pooled_3_unfamiliar"]),
                    k10_desc_15d_stream_a1=pack_l15_arm(b1_21["arms"]["k10__desc_15d__stream_a1.0"]["pooled_3_unfamiliar"]),
                    k10_stream_a05=pack_l15_arm(b1_21["arms"]["k10__topo_live__stream_a0.5"]["pooled_3_unfamiliar"]),
                ),
            ),
            block2=dict(
                cut21_colon_single=pack_l15_arm(b2_21["arms"]["topo_live__single"]["pooled_8_unfamiliar"]),
                cut21_stream_a1=pack_l15_arm(b2_21["arms"]["topo_live__stream_a1.0"]["pooled_8_unfamiliar"]),
                cut21_oracle_single=dict(
                    ind=float(b2_21["oracles"]["single"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(b2_21["oracles"]["single"]["pooled_8_unfamiliar"]["ass"]),
                ),
                cut21_oracle_stream_a1=dict(
                    ind=float(b2_21["oracles"]["stream_a1.0"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(b2_21["oracles"]["stream_a1.0"]["pooled_8_unfamiliar"]["ass"]),
                ),
                cut14_stream_a1=pack_l15_arm(b2_14["arms"]["topo_live__stream_a1.0"]["pooled_8_unfamiliar"]),
                cut14_stream_a1_swap=dict(
                    ind=float(b2_14["arms"]["topo_live__stream_a1.0_swap"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(b2_14["arms"]["topo_live__stream_a1.0_swap"]["pooled_8_unfamiliar"]["ass"]),
                ),
            ),
            block3_cut21=dict(
                branch_single=pack_l15_arm(b3_21["arms"]["topo_live__branch_single"]["pooled_8_unfamiliar"]),
                branch_single_full=pack_l15_arm(b3_21["arms"]["topo_live__branch_single"]["pooled_8_full_mean_lp"]),
                branch_single_swap=pack_l15_arm(b3_21["arms"]["topo_live__branch_single_swap"]["pooled_8_unfamiliar"]),
                topo_static_full=pack_l15_arm(b3_21["arms"]["topo_static_full__branch_single"]["pooled_8_unfamiliar"]),
                morgan_live=pack_l15_arm(b3_21["arms"]["morgan_live__branch_single"]["pooled_8_unfamiliar"]),
                desc_15d=pack_l15_arm(b3_21["arms"]["desc_15d__branch_single"]["pooled_8_unfamiliar"]),
                oracle_branch_single=dict(
                    ind=float(b3_21["oracles"]["branch_single"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(b3_21["oracles"]["branch_single"]["pooled_8_unfamiliar"]["ass"]),
                ),
                by_set=b3_by_set,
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
        print("Draft evidence verified. E7c, I5 7B, first triple, scaling, language chart and M2D-L11/L13/L14/L15 replayed. 14B unmeasured.")


if __name__ == "__main__":
    main()
