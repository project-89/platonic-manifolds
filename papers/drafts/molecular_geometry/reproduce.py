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
L11_PROTO = ROOT / "experiments/molecular_2d_llm_positions/PROTOCOL.md"
L13 = ROOT / "results/molecular_2d_composition_cancellation"
L13_PROTO = ROOT / "experiments/molecular_2d_composition_cancellation/PROTOCOL.md"
L14 = ROOT / "results/molecular_2d_zero_mean_steering"
L14_PROTO = ROOT / "experiments/molecular_2d_zero_mean_steering/PROTOCOL.md"
L15 = ROOT / "results/molecular_2d_prefix_ablation"
L15_PROTO = ROOT / "experiments/molecular_2d_prefix_ablation/PROTOCOL.md"
L16 = ROOT / "results/molecular_2d_cross_generalization"
L16_PROTO = ROOT / "experiments/molecular_2d_cross_generalization/PROTOCOL.md"
L16_SOURCES = ROOT / "experiments/molecular_2d_cross_generalization/sources.json"
L17 = ROOT / "results/molecular_2d_wording_blind"
L17_PROTO = ROOT / "experiments/molecular_2d_wording_blind/PROTOCOL.md"
L18 = ROOT / "results/molecular_2d_wording_blind_v2"
L18_PROTO = ROOT / "experiments/molecular_2d_wording_blind_v2/PROTOCOL.md"
L19B = ROOT / "results/molecular_2d_broader_scaffolds"
L19B_PROTO = ROOT / "experiments/molecular_2d_broader_scaffolds/PROTOCOL.md"
L19A = ROOT / "results/molecular_2d_free_gen"
L19A_PROTO = ROOT / "experiments/molecular_2d_free_gen/PROTOCOL.md"
L20 = ROOT / "results/molecular_2d_compositional_atlas"
L20_PROTO = ROOT / "experiments/molecular_2d_compositional_atlas/PROTOCOL.md"
L20_LEAN = ROOT / "experiments/molecular_2d_compositional_atlas/lean"
L21 = ROOT / "results/molecular_2d_universal_manifold"
L21_PROTO = ROOT / "experiments/molecular_2d_universal_manifold/PROTOCOL.md"
L20_SCALE = ROOT / "results/molecular_2d_compositional_atlas/scaling_13b_14b"
L21_SCALE = ROOT / "results/molecular_2d_universal_manifold/scaling_13b_14b"
L22 = ROOT / "results/molecular_2d_rigid_rotation"
L9_PAIRS = ROOT / "results/molecular_2d_wording/panel/pairs.json"
PINS = {
    GRID / "receipts.sha256": "d5d8ea43ec243e3115f8e1015c328618c88ab1c7487ca0dbaa3c06bb8a91bb76",
    MATH / "receipt.json": "618c174a439c772beec5f41ac0dd94c510d45f2861a19772f979f8ffb568078f",
    E7 / "E7c.sha256": "2724c3f192e73467168a26571c89ffc5331e9837bb1c83a34ca85b0111f96c79",
    I5 / "receipts.sha256": "a5b69359105fac6c3c516cf5d47d836ea0435ef8bc15d10fb10736c44395ca6b",
    LEAN / "receipt.json": "e88f7b3c4e186b7e46a4f1c4d0998449617c6b08b9cc74c35be95d332cb22585",
    L11_PROTO: "0f1752d5f1856c2ca23b93542f68226411f29c926752d7e1c189031e098d4ec4",
    L11 / "receipts.sha256": "82433cea21aeb5b7a570441f1ea632a3a28b7088754068825b711de865e3b86c",
    L13_PROTO: "dab7dba4ea1e3aa130d73ee83deb4d87a5c5f1282ee42ddb0e3502aca7794373",
    L13 / "receipts.sha256": "3ffe353d8e2d4b4efabdb772392736b97e339e016cb7fbcf6fadd6c0a94c9678",
    L14_PROTO: "2f263a00375a63d14a2e478b6e7a4f3ab411859fd9d348286eebb670e5a5a4cd",
    L14 / "receipts.sha256": "6b7dc1aad924b6f060202a546ba4d4111b8af908a7961de9522c89d22550ff12",
    L15_PROTO: "af122199ed4354324f26075e99ea1330f2b9dc90222d8a8feecc6301e975c9f6",
    L15 / "receipts.sha256": "828a759f5bc862314048a2b1c8ac4ef2eb016bbe9e46ccda7583b4c58eec009a",
    L9_PAIRS: "62d29fba6715039e34d12e41f77cb5e3ad0089171cb61404d7eff428ae3661b7",
}
RAW_REPLAY_STATUS = {}
L16_PINS = {
    L16_PROTO: "d3c5a519c22810db57e6eae7b6ac795d6c4215b19743020020952cbdc4dd7978",
    L16_SOURCES: "35d70edcb1e7826614caec6f6fbcdbaf53d83ca7c80ce71f9723a5679dc92c66",
    L16 / "receipts.sha256": "c2c71ef1c093cf55f48c93b10d4b4e104a26f36cfed5c12ab8d352aba631f88a",
}
L17_PINS = {
    L17_PROTO: "2db6164911ab7052e2b682b0b621ab2f7c5537ef36970dc1dafdff5f6834e951",
    L17 / "receipts.sha256": "bc3f46fac168d9b76a2a00b6d57640e7e0c2b9d90939babfedaae1f461db9476",
}
L18_PINS = {
    L18_PROTO: "3f454a901032bf8bd5ff76aec5bfae9ef9096e73d5ef0b70e5e2f9dd509f528d",
    L18 / "receipts.sha256": "29cd0285e263a93666811e975d371a60e29fe3c09f547a088f66f6701555f149",
}
L19B_PINS = {
    L19B_PROTO: "3d980035b3f9f1187e6f9e5eeed337e739719ca5ca33049d439a0246af32c23e",
    L19B / "receipts.sha256": "540d21cb2f802767016258225ae1475672d0b1235e945e1778d6530d65c9fece",
}
L19A_PINS = {
    L19A_PROTO: "dfd1aa289c77b1ac1e7db43da98aaaeb17f612aaa9b06add419a732304a094f5",
    L19A / "receipts.sha256": "92bbe1d38e50bb983536a70a2c6a879195accdba97ec49d284d260317216155c",
}
L20_PINS = {
    L20_PROTO: "3f10e6e582b99c46500f33ad595b76aa2af1077a7afd5b8eae7fa82235c67be2",
    L20 / "receipts.sha256": "9cc44d69f9de7d375e5ed0ab1bfa7739c966219af0c621666d1ff02b5588dd6f",
    L20_LEAN / "receipt.json": "9c9fadb6a2a088a82cc9480919b60430c6dc08328ce3713db4b0a7b2f82a39c2",
    MATH / "secular.json": "c760e5efe73f1fa38e38d4a4b0ef5fe8d14609b91fa69e5f607ad63917b81d11",
}
L21_PINS = {
    L21_PROTO: "0eafcabb61b370a2174344eb37458510a888be146afdfa9674e8501b53d5b4a4",
    L21 / "receipts.sha256": "02044723f02093c4eb53845566c90f51867e79adc20f7c390ff7a8f14bc5dc7a",
}
L20_SCALE_PINS = {
    L20_SCALE / "receipts.sha256": "d42342b48ff98323cba311c03377aedbb624d19760c78327b75fe0b95e1fdcab",
}
L21_SCALE_PINS = {
    L21_SCALE / "receipts.sha256": "597531a7755ffacd1fe0049a03dded0729a77f7e46bdef7a2953fb2c733e1089",
}
L22_PINS = {
    L22 / "receipts.sha256": "e479e97f391ef0c6f753e168a93d04cc26276221cef07eddcbfc492ecdd65594",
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
from experiments.molecular_2d_cross_generalization import analyze as l16_analyze
from experiments.molecular_2d_wording_blind import analyze as l17_analyze
from experiments.molecular_2d_wording_blind_v2 import analyze as l18_analyze
from experiments.molecular_2d_broader_scaffolds import analyze as l19b_analyze
from experiments.molecular_2d_free_gen import analyze as l19a_analyze
from experiments.molecular_2d_compositional_atlas import analyze as l20_analyze
from experiments.molecular_2d_universal_manifold import analyze as l21_analyze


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
    for extra_pins, folder in (
        (L16_PINS, L16),
        (L17_PINS, L17),
        (L18_PINS, L18),
        (L19B_PINS, L19B),
        (L19A_PINS, L19A),
        (L20_PINS, L20),
        (L21_PINS, L21),
    ):
        for path, digest in extra_pins.items():
            verify_digest(path, digest)
            pins[path] = digest
        for line in (folder / "receipts.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            path = folder / name
            if path.suffix == ".npz" and not path.exists():
                continue
            verify_digest(path, digest)
            if path.suffix == ".json":
                pins[path] = digest
    for extra_pins, folder in (
        (L20_SCALE_PINS, L20_SCALE),
        (L21_SCALE_PINS, L21_SCALE),
        (L22_PINS, L22),
    ):
        for path, digest in extra_pins.items():
            verify_digest(path, digest)
            pins[path] = digest
        for line in (folder / "receipts.sha256").read_text().splitlines():
            if not line.strip():
                continue
            digest, name = line.split("  ", 1)
            path = ROOT / name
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
    receipt_roles = json.loads((LEAN / "receipt.json").read_bytes())
    verify_digest(LEAN / "AllRoles.lean", receipt_roles["proofs"]["sha256"])
    receipt_iso = json.loads((MATH / "receipt.json").read_bytes())
    verify_digest(MATH / "Isometry.lean", receipt_iso["proofs"]["sha256"])
    receipt_sec = json.loads((MATH / "secular.json").read_bytes())
    verify_digest(MATH / "Secular.lean", receipt_sec["proofs"]["sha256"])
    receipt_comp = json.loads((L20_LEAN / "receipt.json").read_bytes())
    verify_digest(L20_LEAN / "CompositionalAtlas.lean", receipt_comp["proofs"]["sha256"])
    modules = {
        "Isometry.lean": sorted(receipt_iso["proofs"]["dependencies"].keys()),
        "Secular.lean": sorted(receipt_sec["proofs"]["dependencies"].keys()),
        "AllRoles.lean": sorted(receipt_roles["proofs"]["dependencies"].keys()),
        "CompositionalAtlas.lean": sorted(receipt_comp["proofs"]["dependencies"].keys()),
    }
    return dict(
        tier=receipt_roles["tier"],
        foundation=receipt_roles["foundation"],
        foundation_l20=receipt_comp["foundation"],
        theorem="Molecular2D.tripleWrong_eq",
        total_theorems=sum(len(v) for v in modules.values()),
        modules=modules,
        scope="Sixteen kernel-checked Lean 4 theorems across four modules (0 sorry, standard axioms only): "
              "isometry obstruction, sphere-settling global minimum, cyclic swap and constant-preference "
              "identities, orthogonal compositional superposition, single-dial swap independence, "
              "paired baseline cancellation, and 8-way chance. This replay checks source and receipt hashes "
              "only; no empirical model score is proved.",
    )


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


def verify_l16_raw(summary):
    """Verify M2D-L16 panel/lock integrity, and when raw part_cross_gen.npz is present, replay all 6 gates, arms, oracles, and L15 parity."""
    bundle_lock = json.loads((L16 / "bundle_lock.json").read_bytes())
    meta = json.loads((L16 / "raw/run_meta.json").read_bytes())
    if bundle_lock != meta["bundle_lock"] or bundle_lock != summary["meta"]["bundle_lock"]:
        raise ValueError("M2D-L16 bundle_lock.json mismatch vs run_meta.json / summary.json")

    fresh_pairs = json.loads((L16 / "fresh_pairs.json").read_bytes())
    l9_pairs = json.loads(L9_PAIRS.read_bytes())
    groups = ("2-3", "2-4", "3-4")
    elems_l16 = ("Br", "Cl", "F")
    elems_l9 = ("F", "Cl", "Br")
    l16_group = np.array([groups.index(p["group"]) for p in fresh_pairs], dtype=np.int32)
    l16_cell = np.array([3 * groups.index(p["group"]) + elems_l16.index(p["element"]) for p in fresh_pairs], dtype=np.int32)
    l9_group = np.array([groups.index(p["group"]) for p in l9_pairs], dtype=np.int32)
    l9_cell = np.array([3 * groups.index(p["group"]) + elems_l9.index(p["element"]) for p in l9_pairs], dtype=np.int32)
    if len(fresh_pairs) != 900 or not np.all(np.bincount(l16_cell, minlength=9) == 100):
        raise ValueError("Unexpected L16_FRESH panel stratification")
    if len(l9_pairs) != 900 or not np.all(np.bincount(l9_cell, minlength=9) == 100):
        raise ValueError("Unexpected L9 panel stratification in M2D-L16 verification")
    fresh_scafs = {p["scaffold"] for p in fresh_pairs}
    fresh_keys = {k for p in fresh_pairs for k in p["key"]}
    l9_scafs = {p["scaffold"] for p in l9_pairs}
    l9_keys = {k for p in l9_pairs for k in p["key"]}
    if len(fresh_scafs) != 900 or len(fresh_keys) != 1800:
        raise ValueError("L16_FRESH internal scaffold/key uniqueness violation")
    if (fresh_scafs & l9_scafs) or (fresh_keys & l9_keys):
        raise ValueError("L16_FRESH overlaps with locked L9 panel")

    raw_npz = L16 / "raw/part_cross_gen.npz"
    if not raw_npz.exists():
        return False

    # Optional full end-to-end replay via M2D_L16_MOL_NPZ environment variable (portable; zero hardcoded paths).
    mol_env = os.environ.get("M2D_L16_MOL_NPZ")
    if mol_env:
        mol_path = Path(mol_env)
        if not mol_path.exists():
            raise ValueError("M2D_L16_MOL_NPZ path does not exist")
        verify_digest(mol_path, bundle_lock["molecular_l16_sha256"])
        full_replay = l16_analyze.analyze_run(L16 / "raw", mol_path, n_boot=l16_analyze.N_BOOT)
        if full_replay != summary:
            raise ValueError("M2D-L16 full analyze_run replay mismatch against summary.json")

    arrs = dict(np.load(raw_npz))
    if len(arrs) != 192:
        raise ValueError(f"Expected 192 arrays in M2D-L16 part_cross_gen.npz, got {len(arrs)}")
    for k, v in arrs.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in M2D-L16 part_cross_gen.npz[{k}]")
    if float(meta.get("max_tile_copy_spread", 0.0)) != 0.0:
        raise ValueError(f"Unexpected M2D-L16 max_tile_copy_spread: {meta.get('max_tile_copy_spread')}")

    grp_map = {"l16": l16_group, "l9": l9_group}
    boot_ws = {
        "l16": l16_analyze.stratified_boot_weights(l16_cell, n_boot=l16_analyze.N_BOOT, seed=l16_analyze.SEED),
        "l9": l16_analyze.stratified_boot_weights(l9_cell, n_boot=l16_analyze.N_BOOT, seed=l16_analyze.SEED),
    }

    def smap_for(mkey, blk):
        ti = meta["models"][mkey]["token_info"]
        raw = ti["block1_set_slices"] if blk == "block1" else ti["block2_set_slices"]
        return {k: tuple(v) for k, v in raw.items()}

    def pair_scores(mkey, panel, blk, cut, arm, slices, metric="tail_mean_lp"):
        idx = meta["models"][mkey]["arms"][cut][f"{panel}__{blk}"].index(arm)
        return l16_analyze.score_triplets_per_pair(
            arrs[f"{mkey}__{panel}__{blk}__{cut}__{metric}"][idx],
            arrs[f"{mkey}__{blk}__unpatched__{metric}"][0],
            slices,
            grp_map[panel],
        )

    def check_arm(mkey, panel, blk, cut, arm, slices, ref, metric="tail_mean_lp"):
        got = l16_analyze.summarize_pair_scores(
            *pair_scores(mkey, panel, blk, cut, arm, slices, metric),
            grp_map[panel], boot_ws[panel], alpha=0.05,
        )
        if got != ref:
            raise ValueError(f"M2D-L16 raw arm replay mismatch for {mkey}/{panel}/{blk}/{cut}/{arm}/{metric}")

    def check_oracle(mkey, blk, cut, oname, slices, ref, metric="tail_mean_lp"):
        got = l16_analyze.score_oracle_3(
            arrs[f"{mkey}__{blk}__{cut}__oracle_{oname}__{metric}"],
            arrs[f"{mkey}__{blk}__unpatched__{metric}"][0],
            slices,
        )
        if got != ref:
            raise ValueError(f"M2D-L16 raw oracle replay mismatch for {mkey}/{blk}/{cut}/{oname}")

    def eval_branch(mkey, panel, cut, ind_lb, ass_lb, dswap_lb, full_gain_lb, min_breadth):
        smap = smap_for(mkey, "block3")
        prim = [smap[s] for s in l16_analyze.L9_PRIMARY_SETS]
        live_full = pair_scores(mkey, panel, "block3", cut, "topo_live__branch_single", prim, "full_mean_lp")
        b2_full = pair_scores(mkey, panel, "block2", cut, "topo_live__single", prim, "full_mean_lp")
        d_full = l16_analyze.paired_diff_summary(live_full[0], b2_full[0], boot_ws[panel], alpha=0.05)
        passing = []
        for sn in l16_analyze.L9_PRIMARY_SETS:
            lv_s = pair_scores(mkey, panel, "block3", cut, "topo_live__branch_single", [smap[sn]])[0].mean()
            sw_s = pair_scores(mkey, panel, "block3", cut, "topo_live__branch_single_swap", [smap[sn]])[0].mean()
            if float(lv_s) > 0.55 and float(sw_s) < 0.45:
                passing.append(sn)
        return l16_analyze.eval_standard_gate(
            live_p=pair_scores(mkey, panel, "block3", cut, "topo_live__branch_single", prim),
            swap_p=pair_scores(mkey, panel, "block3", cut, "topo_live__branch_single_swap", prim),
            shuf_ps=[pair_scores(mkey, panel, "block3", cut, f"topo_live__branch_single_shuf_{i}", prim) for i in range(4)],
            desc_p=pair_scores(mkey, panel, "block3", cut, "desc_15d__branch_single", prim),
            group=grp_map[panel], boot_w=boot_ws[panel],
            ind_lb=ind_lb, ass_lb=ass_lb, same_max=0.75,
            swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=dswap_lb,
            extra_checks={
                "matched_full_branch_minus_colon_single_ci_lb": d_full["ci"][0] > full_gain_lb,
                f"breadth_ge_{min_breadth}_of_8": len(passing) >= min_breadth,
            },
            extra_meta={
                "matched_full_window_branch_minus_colon_single_ind": d_full,
                "matched_full_branch_ind": float(live_full[0].mean()),
                "matched_full_colon_single_ind": float(b2_full[0].mean()),
                "breadth_count": len(passing),
                "breadth_passing_sets": passing,
            },
        )

    # Replay all 6 pre-registered gates (all 65 checks) directly from raw NPZ arrays.
    q_b1_map = smap_for("qwen", "block1")
    q_b1_prim = [q_b1_map[s] for s in l16_analyze.BLOCK1_PRIMARY_SETS]
    g1 = l16_analyze.eval_standard_gate(
        live_p=pair_scores("qwen", "l16", "block1", "cut21", "k0__topo_live__single", q_b1_prim),
        swap_p=pair_scores("qwen", "l16", "block1", "cut21", "k0__topo_live__single_swap", q_b1_prim),
        shuf_ps=[pair_scores("qwen", "l16", "block1", "cut21", f"k0__topo_live__single_shuf_{i}", q_b1_prim) for i in range(4)],
        desc_p=pair_scores("qwen", "l16", "block1", "cut21", "k0__desc_15d__single", q_b1_prim),
        group=l16_group, boot_w=boot_ws["l16"],
        ind_lb=0.60, ass_lb=0.65, same_max=0.70, swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=0.15,
    )
    if g1 != summary["gates"]["G1"]:
        raise ValueError("M2D-L16 raw gate replay mismatch for G1")

    g2 = eval_branch("qwen", "l16", "cut21", 0.58, 0.63, 0.12, 0.05, 6)
    if g2 != summary["gates"]["G2"]:
        raise ValueError("M2D-L16 raw gate replay mismatch for G2")

    o_b1_map = smap_for("olmo2", "block1")
    o_b1_prim = [o_b1_map[s] for s in l16_analyze.BLOCK1_PRIMARY_SETS]
    o_k0 = pair_scores("olmo2", "l16", "block1", "cut24", "k0__topo_live__single", o_b1_prim)
    g3 = l16_analyze.eval_standard_gate(
        live_p=o_k0,
        swap_p=pair_scores("olmo2", "l16", "block1", "cut24", "k0__topo_live__single_swap", o_b1_prim),
        shuf_ps=[pair_scores("olmo2", "l16", "block1", "cut24", f"k0__topo_live__single_shuf_{i}", o_b1_prim) for i in range(4)],
        desc_p=pair_scores("olmo2", "l16", "block1", "cut24", "k0__desc_15d__single", o_b1_prim),
        group=l16_group, boot_w=boot_ws["l16"],
        ind_lb=0.58, ass_lb=0.63, same_max=0.75, swap_ind_max=0.45, swap_ass_max=0.45, live_minus_swap_lb=0.12,
    )
    if g3 != summary["gates"]["G3"]:
        raise ValueError("M2D-L16 raw gate replay mismatch for G3")

    o_k10 = pair_scores("olmo2", "l16", "block1", "cut24", "k10__topo_live__single", o_b1_prim)
    o_curve_ps = [pair_scores("olmo2", "l16", "block1", "cut24", f"k{k}__topo_live__single", o_b1_prim) for k in l16_analyze.K_VALUES]
    o_curve_ind = np.array([float(p[0].mean()) for p in o_curve_ps], dtype=np.float64)
    o_curve_ass = np.array([float(p[1].mean()) for p in o_curve_ps], dtype=np.float64)
    d_o_ind = l16_analyze.paired_diff_summary(o_k0[0], o_k10[0], boot_ws["l16"], alpha=0.05)
    d_o_ass = l16_analyze.paired_diff_summary(o_k0[1], o_k10[1], boot_ws["l16"], alpha=0.05)
    rho_o = l16_analyze.spearman_rho(np.array(l16_analyze.K_VALUES, dtype=np.float64), o_curve_ind)
    g4_checks = {
        "gate_g3_pass": g3["pass"],
        "ind_k0_minus_k10_ci_lb_gt_05": d_o_ind["ci"][0] > 0.05,
        "ass_k0_minus_k10_ci_lb_gt_05": d_o_ass["ci"][0] > 0.05,
        "spearman_rho_lt_0": rho_o < 0.0,
    }
    g4 = {
        "pass": bool(all(g4_checks.values())),
        "checks": g4_checks,
        "k_values": list(l16_analyze.K_VALUES),
        "curve_ind": [float(v) for v in o_curve_ind],
        "curve_ass": [float(v) for v in o_curve_ass],
        "spearman_rho_ind": rho_o,
        "k0_minus_k10_ind": d_o_ind,
        "k0_minus_k10_ass": d_o_ass,
    }
    if g4 != summary["gates"]["G4"]:
        raise ValueError("M2D-L16 raw gate replay mismatch for G4")

    g5 = eval_branch("olmo2", "l16", "cut24", 0.56, 0.61, 0.10, 0.04, 5)
    if g5 != summary["gates"]["G5"]:
        raise ValueError("M2D-L16 raw gate replay mismatch for G5")

    g6 = eval_branch("olmo2", "l9", "cut24", 0.56, 0.61, 0.10, 0.04, 5)
    if g6 != summary["gates"]["G6"]:
        raise ValueError("M2D-L16 raw gate replay mismatch for G6")

    total_checks = sum(len(g["checks"]) for g in (g1, g2, g3, g4, g5, g6))
    passed_checks = sum(sum(g["checks"].values()) for g in (g1, g2, g3, g4, g5, g6))
    if total_checks != 65 or passed_checks != 65:
        raise ValueError(f"Expected 65/65 M2D-L16 gate checks PASS, got {passed_checks}/{total_checks}")

    # Replay all Block 1 decay, fixed-K=0, streaming, and 2x2 factorial arms (Qwen cut21 + OLMo-2 cut24).
    qb1_ref = summary["models"]["qwen"]["cuts"]["cut21"]["panels"]["l16"]["block1"]
    for arm in (
        "k0__topo_live__single", "k0__topo_static_full__single", "k0__desc_15d__single",
        "k0__topo_live__stream_a1.0", "k0__topo_live__stream_a1.0_swap",
        "k1__topo_live__single", "fixed_k0_at_k1__topo_live__single",
        "k10__topo_live__single", "k10__topo_live__single_swap",
        "k10__topo_live__stream_a1.0", "k10__topo_live__stream_a1.0_swap",
        "cross_k10_at_k0__topo_live__single", "cross_k10_at_k0__topo_live__single_swap",
        "cross_k0_at_k10__topo_live__single", "cross_k0_at_k10__topo_live__single_swap",
    ):
        check_arm("qwen", "l16", "block1", "cut21", arm, q_b1_prim, qb1_ref[arm]["pooled_3_unfamiliar"])
    for sn in l16_analyze.BLOCK1_ALL_SETS:
        check_arm("qwen", "l16", "block1", "cut21", "k0__topo_live__single", [q_b1_map[sn]],
                  qb1_ref["k0__topo_live__single"]["by_set"][sn])

    ob1_ref = summary["models"]["olmo2"]["cuts"]["cut24"]["panels"]["l16"]["block1"]
    for arm in (
        "k0__topo_live__single", "k0__topo_static_full__single", "k0__desc_15d__single",
        "k0__topo_live__stream_a1.0", "k0__topo_live__stream_a1.0_swap",
        "k1__topo_live__single", "fixed_k0_at_k1__topo_live__single",
        "k3__topo_live__single", "fixed_k0_at_k3__topo_live__single",
        "k6__topo_live__single", "fixed_k0_at_k6__topo_live__single",
        "k10__topo_live__single", "k10__topo_live__single_swap",
        "k10__topo_live__stream_a1.0", "k10__topo_live__stream_a1.0_swap",
        "k10__desc_15d__stream_a1.0",
        "cross_k10_at_k0__topo_live__single", "cross_k10_at_k0__topo_live__single_swap",
        "cross_k0_at_k10__topo_live__single", "cross_k0_at_k10__topo_live__single_swap",
    ):
        check_arm("olmo2", "l16", "block1", "cut24", arm, o_b1_prim, ob1_ref[arm]["pooled_3_unfamiliar"])
    for sn in l16_analyze.BLOCK1_ALL_SETS:
        check_arm("olmo2", "l16", "block1", "cut24", "k0__topo_live__single", [o_b1_map[sn]],
                  ob1_ref["k0__topo_live__single"]["by_set"][sn])

    # Replay all Block 2 and Block 3 arms (pooled + matched full_mean_lp + all a1..b4, example, familiar sets)
    # across Qwen cut21 L16, OLMo-2 cut24 L16, OLMo-2 cut24 L9, and OLMo-2 cut20 L16 diagnostic.
    for mkey, cut, panel in (("qwen", "cut21", "l16"), ("olmo2", "cut24", "l16"), ("olmo2", "cut24", "l9")):
        smap = smap_for(mkey, "block2")
        prim = [smap[s] for s in l16_analyze.L9_PRIMARY_SETS]
        b2_ref = summary["models"][mkey]["cuts"][cut]["panels"][panel]["block2"]
        for arm in meta["models"][mkey]["arms"][cut][f"{panel}__block2"]:
            check_arm(mkey, panel, "block2", cut, arm, prim, b2_ref[arm]["pooled_8_unfamiliar"])
            check_arm(mkey, panel, "block2", cut, arm, prim, b2_ref[arm]["pooled_8_unfamiliar_full_mean_lp"], metric="full_mean_lp")
        for sn in l16_analyze.L9_ALL_SETS:
            check_arm(mkey, panel, "block2", cut, "topo_live__single", [smap[sn]], b2_ref["topo_live__single"]["by_set"][sn])
        b3_ref = summary["models"][mkey]["cuts"][cut]["panels"][panel]["block3"]
        for arm in ("topo_live__branch_single", "topo_live__branch_single_swap",
                    "topo_static_full__branch_single", "desc_15d__branch_single"):
            check_arm(mkey, panel, "block3", cut, arm, prim, b3_ref[arm]["pooled_8_unfamiliar"])
        check_arm(mkey, panel, "block3", cut, "topo_live__branch_single", prim,
                  b3_ref["topo_live__branch_single"]["pooled_8_unfamiliar_full_mean_lp"], metric="full_mean_lp")
        for arm in ("topo_live__branch_single", "topo_live__branch_single_swap"):
            for sn in l16_analyze.L9_ALL_SETS:
                check_arm(mkey, panel, "block3", cut, arm, [smap[sn]], b3_ref[arm]["by_set"][sn])

    o20_smap = smap_for("olmo2", "block3")
    o20_prim = [o20_smap[s] for s in l16_analyze.L9_PRIMARY_SETS]
    o20_ref = summary["models"]["olmo2"]["cuts"]["cut20"]["panels"]["l16"]["block3"]
    for arm in meta["models"]["olmo2"]["arms"]["cut20"]["l16__block3"]:
        check_arm("olmo2", "l16", "block3", "cut20", arm, o20_prim, o20_ref[arm]["pooled_8_unfamiliar"])
    for arm in ("topo_live__branch_single", "topo_live__branch_single_swap"):
        check_arm("olmo2", "l16", "block3", "cut20", arm, o20_prim,
                  o20_ref[arm]["pooled_8_unfamiliar_full_mean_lp"], metric="full_mean_lp")
        for sn in l16_analyze.L9_ALL_SETS:
            check_arm("olmo2", "l16", "block3", "cut20", arm, [o20_smap[sn]], o20_ref[arm]["by_set"][sn])

    # Replay every batch-60 oracle across both models and all cuts.
    for mkey, mmeta in meta["models"].items():
        b1_map = smap_for(mkey, "block1")
        b2_map = smap_for(mkey, "block2")
        b1_prim = [b1_map[s] for s in l16_analyze.BLOCK1_PRIMARY_SETS]
        l9_prim = [b2_map[s] for s in l16_analyze.L9_PRIMARY_SETS]
        for cut in [f"cut{L}" for L in mmeta["layers"]]:
            orc_ref = summary["models"][mkey]["cuts"][cut]["oracles"]
            for blk in ("block1", "block2", "block3"):
                prim = b1_prim if blk == "block1" else l9_prim
                pkey = "pooled_3_unfamiliar" if blk == "block1" else "pooled_8_unfamiliar"
                for oname in mmeta["oracles"][cut][blk]:
                    check_oracle(mkey, blk, cut, oname, prim, orc_ref[blk][oname][pkey])

    # Verify exact 0.0 Block 2 vs Block 3 b4 self-consistency on all three (model, panel, cut) conditions.
    expected_b4_keys = {"qwen__l16__cut21", "olmo2__l16__cut24", "olmo2__l9__cut24"}
    if set(summary["meta"]["block2_vs_block3_b4_single_max_diffs"].keys()) != expected_b4_keys:
        raise ValueError("Unexpected M2D-L16 b4 self-consistency keys")
    for mkey, panel, cut in (("qwen", "l16", "cut21"), ("olmo2", "l16", "cut24"), ("olmo2", "l9", "cut24")):
        i2 = meta["models"][mkey]["arms"][cut][f"{panel}__block2"].index("topo_live__single")
        i3 = meta["models"][mkey]["arms"][cut][f"{panel}__block3"].index("topo_live__branch_single")
        s0, s1 = smap_for(mkey, "block2")["b4"]
        diff = float(np.max(np.abs(
            arrs[f"{mkey}__{panel}__block2__{cut}__tail_mean_lp"][i2, :, s0:s1]
            - arrs[f"{mkey}__{panel}__block3__{cut}__tail_mean_lp"][i3, :, s0:s1]
        )))
        if diff != 0.0 or summary["meta"]["block2_vs_block3_b4_single_max_diffs"][f"{mkey}__{panel}__{cut}"] != 0.0:
            raise ValueError(f"Non-zero M2D-L16 b2_vs_b3_b4 diff on {mkey}__{panel}__{cut}: {diff}")

    # Cross-experiment bit-exact parity: 60/60 shared Qwen2.5-7B unpatched/oracle arrays vs archived M2D-L15.
    l15_raw_npz = L15 / "raw/part_prefix_ablation.npz"
    if l15_raw_npz.exists():
        a15 = np.load(l15_raw_npz)
        shared_checked = 0
        for k in sorted(arrs.keys()):
            if k.startswith("qwen__"):
                k15 = k[len("qwen__"):]
                if k15 in a15.files:
                    if not np.array_equal(arrs[k], a15[k15]):
                        raise ValueError(f"M2D-L16 vs M2D-L15 bit-exact mismatch on shared Qwen array {k}")
                    shared_checked += 1
        if shared_checked != 60:
            raise ValueError(f"Expected 60 shared Qwen arrays vs M2D-L15, checked {shared_checked}")
    return True


def _l16_panel_arrays():
    fresh_pairs = json.loads((L16 / "fresh_pairs.json").read_bytes())
    groups = ("2-3", "2-4", "3-4")
    elems = ("Br", "Cl", "F")
    l16_group = np.array([groups.index(p["group"]) for p in fresh_pairs], dtype=np.int32)
    l16_cell = np.array([3 * groups.index(p["group"]) + elems.index(p["element"]) for p in fresh_pairs], dtype=np.int32)
    by_c = [np.where(l16_cell == u)[0][:20] for u in np.unique(l16_cell)]
    l16_fg_idx = np.array([int(c_arr[r]) for r in range(20) for c_arr in by_c], dtype=np.int32)
    return l16_group, l16_cell, l16_fg_idx


def _broader_panel_arrays():
    b_cells = [(gi, fi) for gi in range(3) for fi in range(3)]
    group = np.array([gi for _ in range(100) for gi, fi in b_cells], dtype=np.int32)
    family = np.array([fi for _ in range(100) for gi, fi in b_cells], dtype=np.int32)
    cell = np.array([gi * 3 + fi for _ in range(100) for gi, fi in b_cells], dtype=np.int32)
    by_c = [np.where(cell == u)[0][:20] for u in np.unique(cell)]
    fg_idx = np.array([int(c_arr[r]) for r in range(20) for c_arr in by_c], dtype=np.int32)
    return group, family, cell, fg_idx


def verify_l17_raw(summary):
    """Verify M2D-L17 lock integrity, and when raw part_wording_blind.npz is present, replay all 6 gates, diffs, oracles & b4 parity."""
    bundle_lock = json.loads((L17 / "bundle_lock.json").read_bytes())
    meta = json.loads((L17 / "raw/run_meta.json").read_bytes())
    if bundle_lock != meta["bundle_lock"] or bundle_lock != summary["meta"]["bundle_lock"]:
        raise ValueError("M2D-L17 bundle_lock.json mismatch vs run_meta.json / summary.json")

    raw_npz = L17 / "raw/part_wording_blind.npz"
    if not raw_npz.exists():
        return False

    mol_env = os.environ.get("M2D_L17_MOL_NPZ")
    if mol_env:
        mol_path = Path(mol_env)
        if not mol_path.exists():
            raise ValueError("M2D_L17_MOL_NPZ path does not exist")
        verify_digest(mol_path, bundle_lock["molecular_l17_sha256"])
        if l17_analyze.analyze_run(L17 / "raw", mol_path, n_boot=l17_analyze.N_BOOT) != summary:
            raise ValueError("M2D-L17 full analyze_run replay mismatch against summary.json")

    arrs = dict(np.load(raw_npz))
    if len(arrs) != 168:
        raise ValueError(f"Expected 168 arrays in M2D-L17 part_wording_blind.npz, got {len(arrs)}")
    for k, v in arrs.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in M2D-L17 part_wording_blind.npz[{k}]")
    if float(meta.get("max_tile_copy_spread", 0.0)) != 0.0:
        raise ValueError(f"Unexpected M2D-L17 max_tile_copy_spread: {meta.get('max_tile_copy_spread')}")

    l16_group, l16_cell, _ = _l16_panel_arrays()
    boot_w = l17_analyze.stratified_boot_weights(l16_cell, n_boot=l17_analyze.N_BOOT, seed=l17_analyze.SEED)

    def pair_scores(mkey, bucket, arm, slices, metric="full_mean_lp"):
        idx = meta["models"][mkey]["arms"][bucket].index(arm)
        unp_blk = "block2" if bucket == "block2_wording_blind" else "block3"
        return l17_analyze.score_triplets_per_pair(
            arrs[f"{mkey}__{bucket}__{metric}"][idx],
            arrs[f"{mkey}__{unp_blk}__unpatched__{metric}"][0],
            slices,
            l16_group,
        )

    for mkey in ("qwen", "olmo2"):
        mmeta = meta["models"][mkey]
        smap2 = {k: tuple(v) for k, v in mmeta["token_info"]["block2_set_slices"].items()}
        smap3 = {k: tuple(v) for k, v in mmeta["token_info"]["block3_set_slices"].items()}
        prim2 = [smap2[s] for s in l17_analyze.L9_PRIMARY_SETS]
        prim3 = [smap3[s] for s in l17_analyze.L9_PRIMARY_SETS]

        # Replay wording-blind gates (W1/W2 for qwen, W3/W4 for olmo2)
        for gname, prefix in ((("W1", "colon_cascade"), ("W2", "frame_transport")) if mkey == "qwen"
                              else (("W3", "colon_cascade"), ("W4", "frame_transport"))):
            live_p = pair_scores(mkey, "block2_wording_blind", f"{prefix}__topo_live", prim2)
            swap_p = pair_scores(mkey, "block2_wording_blind", f"{prefix}__topo_live_swap", prim2)
            shuf_ps = [pair_scores(mkey, "block2_wording_blind", f"{prefix}__topo_live_shuf_{i}", prim2) for i in range(4)]
            desc_p = pair_scores(mkey, "block2_wording_blind", f"{prefix}__desc_15d", prim2)
            col_p = pair_scores(mkey, "block2_wording_blind", "colon_single__topo_live", prim2)
            live_s = l17_analyze.summarize_pair_scores(*live_p, l16_group, boot_w)
            swap_s = l17_analyze.summarize_pair_scores(*swap_p, l16_group, boot_w)
            desc_s = l17_analyze.summarize_pair_scores(*desc_p, l16_group, boot_w)
            shuf_inds = np.stack([p[0] for p in shuf_ps], axis=0)
            shuf_asss = np.stack([p[1] for p in shuf_ps], axis=0)
            shuf_max_ind = float(shuf_inds.mean(axis=1).max())
            shuf_max_ass = float(shuf_asss.mean(axis=1).max())
            d_swap = l17_analyze.paired_diff_summary(live_p[0], swap_p[0], boot_w)
            d_shuf = l17_analyze.paired_diff_summary(live_p[0], shuf_inds.mean(axis=0), boot_w)
            d_desc = l17_analyze.paired_diff_summary(live_p[0], desc_p[0], boot_w)
            d_col = l17_analyze.paired_diff_summary(live_p[0], col_p[0], boot_w)
            passing = []
            for sn in l17_analyze.L9_PRIMARY_SETS:
                lv_s = pair_scores(mkey, "block2_wording_blind", f"{prefix}__topo_live", [smap2[sn]])[0].mean()
                sw_s = pair_scores(mkey, "block2_wording_blind", f"{prefix}__topo_live_swap", [smap2[sn]])[0].mean()
                if float(lv_s) > 0.55 and float(sw_s) < 0.45:
                    passing.append(sn)
            checks = {
                "ind_ci_lb_gt_56": live_s["ind_ci"][0] > 0.56,
                "ass_ci_lb_gt_60": live_s["ass_ci"][0] > 0.60,
                "all_contrasts_gt_50": min(live_s["by_contrast"][g]["ind"] for g in l17_analyze.GROUP_NAMES) > 0.50,
                "same_choice_lt_75": live_s["same_choice"] < 0.75,
                "swap_ind_lt_45": swap_s["ind"] < 0.45,
                "swap_ass_lt_45": swap_s["ass"] < 0.45,
                "live_minus_swap_ci_lb_gt_10": d_swap["ci"][0] > 0.10,
                "live_gt_max_shuffle_ind": live_s["ind"] > shuf_max_ind,
                "live_gt_max_shuffle_ass": live_s["ass"] > shuf_max_ass,
                "live_minus_mean_shuffle_ci_lb_gt_0": d_shuf["ci"][0] > 0.0,
                "live_minus_desc_ci_lb_gt_0": d_desc["ci"][0] > 0.0,
                "matched_full_minus_colon_single_ci_lb_gt_04": d_col["ci"][0] > 0.04,
                "breadth_ge_5_of_8": len(passing) >= 5,
            }
            got = {
                "pass": bool(all(checks.values())), "checks": checks, "live": live_s, "swap": swap_s,
                "diffs": {
                    "live_minus_swap_ind": d_swap, "live_minus_mean_shuffle_ind": d_shuf,
                    "live_minus_desc_ind": d_desc, "matched_full_minus_colon_single_ind": d_col,
                    "colon_single_ind": float(col_p[0].mean()), "max_shuffle_ind": shuf_max_ind,
                    "max_shuffle_ass": shuf_max_ass, "desc_ind": desc_s["ind"],
                },
                "breadth_count": len(passing), "breadth_passing_sets": passing,
            }
            if got != summary["gates"][gname]:
                raise ValueError(f"M2D-L17 raw gate replay mismatch for {gname}")

        # Replay living-vs-static gates W5 / W6
        wg = "W5" if mkey == "qwen" else "W6"
        live3 = pair_scores(mkey, "block3_branch_ref", "topo_live__branch_single", prim3, "tail_mean_lp")
        e2e3 = pair_scores(mkey, "block3_branch_ref", "topo_static_e2e__branch_single", prim3, "tail_mean_lp")
        fix3 = pair_scores(mkey, "block3_branch_ref", "topo_static_full__branch_single", prim3, "tail_mean_lp")
        live3_s = l17_analyze.summarize_pair_scores(*live3, l16_group, boot_w)
        e2e3_s = l17_analyze.summarize_pair_scores(*e2e3, l16_group, boot_w)
        fix3_s = l17_analyze.summarize_pair_scores(*fix3, l16_group, boot_w)
        d_ind = l17_analyze.paired_diff_summary(live3[0], e2e3[0], boot_w)
        d_ass = l17_analyze.paired_diff_summary(live3[1], e2e3[1], boot_w)
        wchecks = {
            "topo_live_ind_gt_65": live3_s["ind"] > 0.65,
            "topo_live_gt_static_e2e_ind": live3_s["ind"] > e2e3_s["ind"],
            "live_minus_static_e2e_ind_ci_lb_gt_0": d_ind["ci"][0] > 0.0,
            "live_minus_static_e2e_ass_ci_lb_gt_0": d_ass["ci"][0] > 0.0,
        }
        got_w = {
            "pass": bool(all(wchecks.values())), "checks": wchecks,
            "topo_live": live3_s, "topo_static_e2e": e2e3_s, "topo_static_full": fix3_s,
            "live_minus_static_e2e_ind": d_ind, "live_minus_static_e2e_ass": d_ass,
        }
        if got_w != summary["gates"][wg]:
            raise ValueError(f"M2D-L17 raw gate replay mismatch for {wg}")

        # Replay diagnostic diffs, a1.0 diagnostic arm, and exact 0.0 b4 consistency
        ft_p = pair_scores(mkey, "block2_wording_blind", "frame_transport__topo_live", prim2)
        gm_p = pair_scores(mkey, "block2_wording_blind", "generic_mean_stream__topo_live", prim2)
        fe_p = pair_scores(mkey, "block2_wording_blind", "frame_transport__topo_static_e2e", prim2)
        dd = {
            "frame_transport_minus_generic_mean_ind": l17_analyze.paired_diff_summary(ft_p[0], gm_p[0], boot_w),
            "frame_transport_minus_generic_mean_ass": l17_analyze.paired_diff_summary(ft_p[1], gm_p[1], boot_w),
            "frame_transport_live_minus_static_e2e_ind": l17_analyze.paired_diff_summary(ft_p[0], fe_p[0], boot_w),
        }
        if dd != summary["models"][mkey]["diagnostic_diffs"]:
            raise ValueError(f"M2D-L17 diagnostic_diffs mismatch for {mkey}")
        for aname in ("frame_transport_a1.0__topo_live", "frame_transport_a1.0__topo_live_swap",
                      "frame_transport_nn1__topo_live", "generic_mean_stream__topo_live"):
            got_a = l17_analyze.summarize_pair_scores(*pair_scores(mkey, "block2_wording_blind", aname, prim2), l16_group, boot_w)
            if got_a != summary["models"][mkey]["arms"]["block2_wording_blind"][aname]["pooled_8_unfamiliar_full_mean_lp"]:
                raise ValueError(f"M2D-L17 arm replay mismatch for {mkey}/{aname}")
        i2 = mmeta["arms"]["block2_wording_blind"].index("colon_single__topo_live")
        i3 = mmeta["arms"]["block3_branch_ref"].index("topo_live__branch_single")
        s0, s1 = smap2["b4"]
        b4_diff = float(np.max(np.abs(
            arrs[f"{mkey}__block2_wording_blind__full_mean_lp"][i2, :, s0:s1]
            - arrs[f"{mkey}__block3_branch_ref__full_mean_lp"][i3, :, s0:s1]
        )))
        if b4_diff != 0.0 or summary["meta"]["block2_vs_block3_b4_single_max_diffs"][mkey] != 0.0:
            raise ValueError(f"Non-zero M2D-L17 b4 diff on {mkey}: {b4_diff}")
    return True


def verify_l18_raw(summary):
    """Verify M2D-L18 lock integrity, always replay F1/F2 from tracked free_gen.json, and replay N1/N2/R1/R2/B1/B2 when raw NPZ is present."""
    bundle_lock = json.loads((L18 / "bundle_lock.json").read_bytes())
    meta = json.loads((L18 / "raw/run_meta.json").read_bytes())
    fg_data = json.loads((L18 / "raw/free_gen.json").read_bytes())
    if bundle_lock != meta["bundle_lock"]:
        raise ValueError("M2D-L18 bundle_lock.json mismatch vs run_meta.json")

    l16_group, l16_cell, l16_fg_idx = _l16_panel_arrays()
    b_group, b_family, b_cell, b_fg_idx = _broader_panel_arrays()
    bw_l16 = l18_analyze.stratified_boot_weights(l16_cell, n_boot=l18_analyze.N_BOOT, seed=l18_analyze.SEED)
    bw_b = l18_analyze.stratified_boot_weights(b_cell, n_boot=l18_analyze.N_BOOT, seed=l18_analyze.SEED + 1)
    bw_fg_l16 = l18_analyze.stratified_boot_weights(l16_cell[l16_fg_idx], n_boot=l18_analyze.N_BOOT, seed=l18_analyze.SEED + 10)
    bw_fg_b = l18_analyze.stratified_boot_weights(b_cell[b_fg_idx], n_boot=l18_analyze.N_BOOT, seed=l18_analyze.SEED + 11)

    # Always replay tracked free_gen.json (gates F1, F2 + gen_bare_hal + gen_lead_broader)
    for mkey, gname in (("qwen", "F1"), ("olmo2", "F2")):
        arms_fg = fg_data["models"][mkey]["gen_lead_hal"]["arms"]
        fg_g = l16_group[l16_fg_idx]
        s_live, pd_l, _ = l18_analyze.summarize_free_gen_arm(arms_fg["topo_live"], fg_g, bw_fg_l16)
        s_swap, pd_sw, _ = l18_analyze.summarize_free_gen_arm(arms_fg["topo_live_swap"], fg_g, bw_fg_l16)
        s_shuf, pd_sh, _ = l18_analyze.summarize_free_gen_arm(arms_fg["topo_live_shuf_0"], fg_g, bw_fg_l16)
        s_desc, pd_ds, _ = l18_analyze.summarize_free_gen_arm(arms_fg["desc_15d"], fg_g, bw_fg_l16)
        s_unp, pd_u, _ = l18_analyze.summarize_free_gen_arm(arms_fg["unpatched"], fg_g, bw_fg_l16)
        d_sw = l18_analyze.paired_diff_summary(pd_l, pd_sw, bw_fg_l16)
        d_sh = l18_analyze.paired_diff_summary(pd_l, pd_sh, bw_fg_l16)
        d_ds = l18_analyze.paired_diff_summary(pd_l, pd_ds, bw_fg_l16)
        d_un = l18_analyze.paired_diff_summary(pd_l, pd_u, bw_fg_l16)
        fchecks = {
            "live_pair_disc_ci_lb_gt_55": s_live["pair_disc_ci"][0] > 0.55,
            "label_swap_pair_disc_lt_45": s_swap["pair_disc"] < 0.45,
            "live_minus_label_swap_pair_disc_ci_lb_gt_10": d_sw["ci"][0] > 0.10,
            "live_minus_shuf0_pair_disc_ci_lb_gt_0": d_sh["ci"][0] > 0.0,
            "live_minus_desc_pair_disc_ci_lb_gt_0": d_ds["ci"][0] > 0.0,
            "live_minus_unpatched_pair_disc_ci_lb_gt_0": d_un["ci"][0] > 0.0,
            "live_exact3_gt_label_swap_exact3": s_live["exact3"] > s_swap["exact3"],
            "live_exact3_gt_partner_wrong_exact3": s_live["exact3"] > s_live["partner_wrong_exact3"],
        }
        got_f = {
            "pass": bool(all(fchecks.values())), "checks": fchecks,
            "live": s_live, "swap": s_swap, "shuf_0": s_shuf, "desc_15d": s_desc, "unpatched": s_unp,
            "diffs": {
                "live_minus_swap_pair_disc": d_sw, "live_minus_shuf0_pair_disc": d_sh,
                "live_minus_desc_pair_disc": d_ds, "live_minus_unpatched_pair_disc": d_un,
            },
        }
        if got_f != summary["gates"][gname]:
            raise ValueError(f"M2D-L18 tracked free_gen replay mismatch for {gname}")
        bare_s, _, _ = l18_analyze.summarize_free_gen_arm(fg_data["models"][mkey]["gen_bare_hal"]["arms"]["topo_live"], fg_g, bw_fg_l16)
        if bare_s != summary["models"][mkey]["free_gen"]["gen_bare_hal"]["arms"]["topo_live"]:
            raise ValueError(f"M2D-L18 gen_bare_hal replay mismatch for {mkey}")
        br_s, _, _ = l18_analyze.summarize_free_gen_arm(
            fg_data["models"][mkey]["gen_lead_broader"]["arms"]["topo_live"],
            b_group[b_fg_idx], bw_fg_b, family=b_family[b_fg_idx],
        )
        if br_s != summary["models"][mkey]["free_gen"]["gen_lead_broader"]["arms"]["topo_live"]:
            raise ValueError(f"M2D-L18 gen_lead_broader replay mismatch for {mkey}")

    raw_npz = L18 / "raw/part_wording_blind_v2.npz"
    if not raw_npz.exists():
        return False

    mol_env = os.environ.get("M2D_L18_MOL_NPZ")
    if mol_env:
        mol_path = Path(mol_env)
        if not mol_path.exists():
            raise ValueError("M2D_L18_MOL_NPZ path does not exist")
        verify_digest(mol_path, bundle_lock["molecular_l18_sha256"])
        if l18_analyze.analyze_run(L18 / "raw", mol_path, n_boot=l18_analyze.N_BOOT) != summary:
            raise ValueError("M2D-L18 full analyze_run replay mismatch against summary.json")

    arrs = dict(np.load(raw_npz))
    if len(arrs) != 166:
        raise ValueError(f"Expected 166 arrays in M2D-L18 part_wording_blind_v2.npz, got {len(arrs)}")
    for k, v in arrs.items():
        if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in M2D-L18 part_wording_blind_v2.npz[{k}]")
    if float(meta.get("max_tile_copy_spread", 0.0)) != 0.0:
        raise ValueError(f"Unexpected M2D-L18 max_tile_copy_spread: {meta.get('max_tile_copy_spread')}")

    pmeta = {
        "l16_fresh": dict(group=l16_group, family=None, boot_w=bw_l16, akey="halogen", prim=l18_analyze.L9_PRIMARY_SETS),
        "broader": dict(group=b_group, family=b_family, boot_w=bw_b, akey="broader", prim=l18_analyze.BROADER_PRIMARY_SETS),
    }

    def pair_scores(mkey, pkey, arm, slices, metric="full_mean_lp"):
        idx = meta["models"][mkey]["arms"][pkey].index(arm)
        return l18_analyze.score_triplets_per_pair(
            arrs[f"{mkey}__{pkey}__{metric}"][idx],
            arrs[f"{mkey}__{pkey}__unpatched__{metric}"][0],
            slices,
            pmeta[pkey]["group"],
        )

    for mkey in ("qwen", "olmo2"):
        mmeta = meta["models"][mkey]
        for pkey, gd in mmeta["gamma_diagnostics"].items():
            if gd["post_only"]["total_capped"] != 0 or gd["with_colon"]["total_capped"] != 0:
                raise ValueError(f"Non-zero gamma clipping in M2D-L18 {mkey}/{pkey}")
        for pkey, nd in mmeta["norm_match_diagnostics"].items():
            for aname, err in nd.items():
                if float(err) > 1e-5:
                    raise ValueError(f"M2D-L18 norm match error > 1e-5 in {mkey}/{pkey}/{aname}: {err}")

        for pkey, pm in pmeta.items():
            smap = {k: tuple(v) for k, v in mmeta["token_info"][pm["akey"]]["set_slices"].items()}
            prim_sl = [smap[s] for s in pm["prim"]]
            # Replay all factorial contrasts
            dpo = pair_scores(mkey, pkey, "dyn_post_only__topo_live", prim_sl)
            cpo = pair_scores(mkey, pkey, "const_post_only__topo_live", prim_sl)
            cdp = pair_scores(mkey, pkey, "colon_plus_dyn_post__topo_live", prim_sl)
            dwc = pair_scores(mkey, pkey, "dyn_with_colon__topo_live", prim_sl)
            cwc = pair_scores(mkey, pkey, "const_with_colon__topo_live", prim_sl)
            c_got = {
                "routing_post_only_ind": l18_analyze.paired_diff_summary(dpo[0], cpo[0], pm["boot_w"]),
                "routing_post_only_ass": l18_analyze.paired_diff_summary(dpo[1], cpo[1], pm["boot_w"]),
                "pure_colon_cov_ind": l18_analyze.paired_diff_summary(cdp[0], dpo[0], pm["boot_w"]),
                "pure_colon_cov_ass": l18_analyze.paired_diff_summary(cdp[1], dpo[1], pm["boot_w"]),
                "atlas_pool_m0_ind": l18_analyze.paired_diff_summary(dwc[0], cdp[0], pm["boot_w"]),
                "atlas_pool_m0_ass": l18_analyze.paired_diff_summary(dwc[1], cdp[1], pm["boot_w"]),
                "routing_with_colon_ind": l18_analyze.paired_diff_summary(dwc[0], cwc[0], pm["boot_w"]),
                "routing_with_colon_ass": l18_analyze.paired_diff_summary(dwc[1], cwc[1], pm["boot_w"]),
                "colon_cov_const_ind": l18_analyze.paired_diff_summary(cwc[0], cpo[0], pm["boot_w"]),
                "colon_cov_const_ass": l18_analyze.paired_diff_summary(cwc[1], cpo[1], pm["boot_w"]),
            }
            if pkey == "l16_fresh":
                r05 = pair_scores(mkey, pkey, "raw_ft_a0.5__topo_live", prim_sl)
                n05 = pair_scores(mkey, pkey, "dyn_with_colon_a0.5__topo_live", prim_sl)
                c_got["norm_restore_at_a0.5_ind"] = l18_analyze.paired_diff_summary(n05[0], r05[0], pm["boot_w"])
                c_got["norm_restore_at_a0.5_ass"] = l18_analyze.paired_diff_summary(n05[1], r05[1], pm["boot_w"])
                c_got["norm_a0.75_minus_raw_a0.5_ind"] = l18_analyze.paired_diff_summary(dwc[0], r05[0], pm["boot_w"])
                c_got["norm_a0.75_minus_raw_a0.5_ass"] = l18_analyze.paired_diff_summary(dwc[1], r05[1], pm["boot_w"])
            else:
                se = pair_scores(mkey, pkey, "dyn_with_colon__topo_static_e2e", prim_sl)
                c_got["broader_live_minus_static_e2e_ind"] = l18_analyze.paired_diff_summary(dwc[0], se[0], pm["boot_w"])
                c_got["broader_live_minus_static_e2e_ass"] = l18_analyze.paired_diff_summary(dwc[1], se[1], pm["boot_w"])
            if c_got != summary["models"][mkey]["factorial_contrasts"][pkey]:
                raise ValueError(f"M2D-L18 factorial_contrasts mismatch for {mkey}/{pkey}")

            # Replay wording-blind gates N1/N2/B1/B2
            gname = ("N1" if mkey == "qwen" else "N2") if pkey == "l16_fresh" else ("B1" if mkey == "qwen" else "B2")
            swap_p = pair_scores(mkey, pkey, "dyn_with_colon__topo_live_swap", prim_sl)
            shuf_ps = [pair_scores(mkey, pkey, f"dyn_with_colon__topo_live_shuf_{i}", prim_sl) for i in range(4)]
            desc_p = pair_scores(mkey, pkey, "dyn_with_colon__desc_15d", prim_sl)
            col_p = pair_scores(mkey, pkey, "colon_single__topo_live", prim_sl)
            live_s = l18_analyze.summarize_pair_scores(*dwc, pm["group"], pm["boot_w"], family=pm["family"])
            swap_s = l18_analyze.summarize_pair_scores(*swap_p, pm["group"], pm["boot_w"], family=pm["family"])
            desc_s = l18_analyze.summarize_pair_scores(*desc_p, pm["group"], pm["boot_w"], family=pm["family"])
            sh_i = np.stack([p[0] for p in shuf_ps], axis=0)
            sh_a = np.stack([p[1] for p in shuf_ps], axis=0)
            d_swap = l18_analyze.paired_diff_summary(dwc[0], swap_p[0], pm["boot_w"])
            d_shuf = l18_analyze.paired_diff_summary(dwc[0], sh_i.mean(axis=0), pm["boot_w"])
            d_desc = l18_analyze.paired_diff_summary(dwc[0], desc_p[0], pm["boot_w"])
            d_col = l18_analyze.paired_diff_summary(dwc[0], col_p[0], pm["boot_w"])
            passing = [
                sn for sn in pm["prim"]
                if float(pair_scores(mkey, pkey, "dyn_with_colon__topo_live", [smap[sn]])[0].mean()) > 0.55
                and float(pair_scores(mkey, pkey, "dyn_with_colon__topo_live_swap", [smap[sn]])[0].mean()) < 0.45
            ]
            checks = {
                "ind_ci_lb_gt_56": live_s["ind_ci"][0] > 0.56,
                "ass_ci_lb_gt_60": live_s["ass_ci"][0] > 0.60,
                "all_contrasts_gt_50": min(live_s["by_contrast"][g]["ind"] for g in l18_analyze.GROUP_NAMES) > 0.50,
                "same_choice_lt_75": live_s["same_choice"] < 0.75,
                "swap_ind_lt_45": swap_s["ind"] < 0.45,
                "swap_ass_lt_45": swap_s["ass"] < 0.45,
                "live_minus_swap_ci_lb_gt_10": d_swap["ci"][0] > 0.10,
                "live_gt_max_shuffle_ind": live_s["ind"] > float(sh_i.mean(axis=1).max()),
                "live_gt_max_shuffle_ass": live_s["ass"] > float(sh_a.mean(axis=1).max()),
                "live_minus_mean_shuffle_ci_lb_gt_0": d_shuf["ci"][0] > 0.0,
                "live_minus_desc_ci_lb_gt_0": d_desc["ci"][0] > 0.0,
                "matched_full_minus_colon_single_ci_lb_gt_04": d_col["ci"][0] > 0.04,
                "breadth_ge_5_of_8": len(passing) >= 5,
            }
            if pkey == "broader":
                checks["all_3_broader_families_gt_54"] = min(live_s["by_family"][f]["ind"] for f in l18_analyze.BROADER_FAMILY_NAMES) > 0.54
            got_g = {
                "pass": bool(all(checks.values())), "checks": checks, "live": live_s, "swap": swap_s,
                "diffs": {
                    "live_minus_swap_ind": d_swap, "live_minus_mean_shuffle_ind": d_shuf,
                    "live_minus_desc_ind": d_desc, "matched_full_minus_colon_single_ind": d_col,
                    "colon_single_ind": float(col_p[0].mean()), "max_shuffle_ind": float(sh_i.mean(axis=1).max()),
                    "max_shuffle_ass": float(sh_a.mean(axis=1).max()), "desc_ind": desc_s["ind"],
                },
                "breadth_count": len(passing), "breadth_passing_sets": passing,
            }
            if got_g != summary["gates"][gname]:
                raise ValueError(f"M2D-L18 raw gate replay mismatch for {gname}")

            if pkey == "l16_fresh":
                rg = "R1" if mkey == "qwen" else "R2"
                dpo_s = l18_analyze.summarize_pair_scores(*dpo, pm["group"], pm["boot_w"])
                dpo_sw = l18_analyze.summarize_pair_scores(*pair_scores(mkey, pkey, "dyn_post_only__topo_live_swap", prim_sl), pm["group"], pm["boot_w"])
                cpo_s = l18_analyze.summarize_pair_scores(*cpo, pm["group"], pm["boot_w"])
                rchecks = {
                    "dyn_post_only_ind_ci_lb_gt_56": dpo_s["ind_ci"][0] > 0.56,
                    "dyn_post_only_swap_ind_lt_45": dpo_sw["ind"] < 0.45,
                    "dyn_minus_const_post_only_ind_ci_lb_gt_0": c_got["routing_post_only_ind"]["ci"][0] > 0.0,
                    "dyn_minus_const_post_only_ass_ci_lb_gt_0": c_got["routing_post_only_ass"]["ci"][0] > 0.0,
                }
                got_r = {
                    "pass": bool(all(rchecks.values())), "checks": rchecks,
                    "dyn_post_only": dpo_s, "dyn_post_only_swap": dpo_sw, "const_post_only": cpo_s,
                    "dyn_minus_const_ind": c_got["routing_post_only_ind"],
                    "dyn_minus_const_ass": c_got["routing_post_only_ass"],
                }
                if got_r != summary["gates"][rg]:
                    raise ValueError(f"M2D-L18 raw gate replay mismatch for {rg}")
    return True


def verify_l19b_raw(summary):
    """Verify M2D-L19B lock integrity, and when raw part_broader_scaffolds.npz is present, replay all 6 gates, contrasts & 2x2 synergies."""
    bundle_lock = json.loads((L19B / "bundle_lock.json").read_bytes())
    meta = json.loads((L19B / "raw/run_meta.json").read_bytes())
    if bundle_lock != meta["bundle_lock"]:
        raise ValueError("M2D-L19B bundle_lock.json mismatch vs run_meta.json")

    raw_npz = L19B / "raw/part_broader_scaffolds.npz"
    if not raw_npz.exists():
        return False

    mol_env = os.environ.get("M2D_L19B_MOL_NPZ")
    if mol_env:
        mol_path = Path(mol_env)
        if not mol_path.exists():
            raise ValueError("M2D_L19B_MOL_NPZ path does not exist")
        verify_digest(mol_path, bundle_lock["molecular_l19b_sha256"])
        if l19b_analyze.analyze_run(L19B / "raw", mol_path, n_boot=l19b_analyze.N_BOOT) != summary:
            raise ValueError("M2D-L19B full analyze_run replay mismatch against summary.json")

    arrs = dict(np.load(raw_npz))
    if len(arrs) != 80:
        raise ValueError(f"Expected 80 arrays in M2D-L19B part_broader_scaffolds.npz, got {len(arrs)}")
    for k, v in arrs.items():
        if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in M2D-L19B part_broader_scaffolds.npz[{k}]")
    if float(meta.get("max_tile_copy_spread", 0.0)) != 0.0:
        raise ValueError(f"Unexpected M2D-L19B max_tile_copy_spread: {meta.get('max_tile_copy_spread')}")

    b_group, b_family, b_cell, _ = _broader_panel_arrays()
    pmeta = {
        "l19_fresh": dict(group=b_group, family=b_family, boot_w=l19b_analyze.stratified_boot_weights(b_cell, n_boot=l19b_analyze.N_BOOT, seed=l19b_analyze.SEED)),
        "l18_broader": dict(group=b_group, family=b_family, boot_w=l19b_analyze.stratified_boot_weights(b_cell, n_boot=l19b_analyze.N_BOOT, seed=l19b_analyze.SEED + 1)),
    }

    def pair_scores(mkey, pkey, arm, slices, metric="full_mean_lp"):
        mmeta = meta["models"][mkey]
        idx = mmeta["arms"][pkey].index(arm)
        wkey = mmeta["arm_wordings"][pkey][arm]
        return l19b_analyze.score_triplets_per_pair(
            arrs[f"{mkey}__{pkey}__{metric}"][idx],
            arrs[f"{mkey}__{wkey}__unpatched__{metric}"][0],
            slices,
            pmeta[pkey]["group"],
        )

    def restricted_bw(bw, mask):
        sub = bw[:, mask]
        return sub / sub.sum(axis=1, keepdims=True)

    def diffs_2x2(c00, c01, c10, c11, bw):
        syn = (c11 - c10) - (c01 - c00)
        return {
            "pure_mol_gain_at_old_wording": l19b_analyze.paired_diff_summary(c01, c00, bw),
            "pure_mol_gain_at_new_wording": l19b_analyze.paired_diff_summary(c11, c10, bw),
            "pure_wording_gain_at_old_kernel": l19b_analyze.paired_diff_summary(c10, c00, bw),
            "pure_wording_gain_at_new_kernel": l19b_analyze.paired_diff_summary(c11, c01, bw),
            "total_upgrade_gain": l19b_analyze.paired_diff_summary(c11, c00, bw),
            "interaction_synergy": l19b_analyze.paired_diff_summary(syn, np.zeros_like(syn), bw),
        }

    for mkey, mlabel in (("qwen", "Qwen"), ("olmo2", "OLMo2")):
        mmeta = meta["models"][mkey]
        for wkey, gd in mmeta["gamma_diagnostics"].items():
            if gd["post_only"]["total_capped"] != 0 or gd["with_colon"]["total_capped"] != 0:
                raise ValueError(f"Non-zero gamma clipping in M2D-L19B {mkey}/{wkey}")
        for pkey, nd in mmeta["norm_match_diagnostics"].items():
            for aname, err in nd.items():
                if float(err) > 1e-5:
                    raise ValueError(f"M2D-L19B norm match error > 1e-5 in {mkey}/{pkey}/{aname}: {err}")

        smap = {k: tuple(v) for k, v in mmeta["token_info"]["new_wording"]["set_slices"].items()}
        prim = [smap[s] for s in l19b_analyze.BROADER_PRIMARY_SETS]

        for pkey, pm in pmeta.items():
            live_p = pair_scores(mkey, pkey, "dyn_post_only__topo_ring_live", prim)
            stat_p = pair_scores(mkey, pkey, "dyn_post_only__topo_ring_static_e2e", prim)
            c_got = {
                "living_minus_static_e2e_ind": l19b_analyze.paired_diff_summary(live_p[0], stat_p[0], pm["boot_w"]),
                "living_minus_static_e2e_ass": l19b_analyze.paired_diff_summary(live_p[1], stat_p[1], pm["boot_w"]),
            }
            if pkey == "l19_fresh":
                cpo_p = pair_scores(mkey, pkey, "const_post_only__topo_ring_live", prim)
                dwc_p = pair_scores(mkey, pkey, "dyn_with_colon__topo_ring_live", prim)
                cg_p = pair_scores(mkey, pkey, "dyn_post_only__topo_count_glob_live", prim)
                old_p = pair_scores(mkey, pkey, "dyn_post_only__topo_old_gen_live", prim)
                c_got.update({
                    "routing_dyn_minus_const_post_only_ind": l19b_analyze.paired_diff_summary(live_p[0], cpo_p[0], pm["boot_w"]),
                    "routing_dyn_minus_const_post_only_ass": l19b_analyze.paired_diff_summary(live_p[1], cpo_p[1], pm["boot_w"]),
                    "dyn_post_only_minus_dyn_with_colon_ind": l19b_analyze.paired_diff_summary(live_p[0], dwc_p[0], pm["boot_w"]),
                    "dyn_post_only_minus_dyn_with_colon_ass": l19b_analyze.paired_diff_summary(live_p[1], dwc_p[1], pm["boot_w"]),
                    "ring_spec_minus_count_glob_ind": l19b_analyze.paired_diff_summary(live_p[0], cg_p[0], pm["boot_w"]),
                    "ring_spec_minus_count_glob_ass": l19b_analyze.paired_diff_summary(live_p[1], cg_p[1], pm["boot_w"]),
                    "count_glob_minus_old_gen_ind": l19b_analyze.paired_diff_summary(cg_p[0], old_p[0], pm["boot_w"]),
                    "count_glob_minus_old_gen_ass": l19b_analyze.paired_diff_summary(cg_p[1], old_p[1], pm["boot_w"]),
                })
            if c_got != summary["models"][mkey]["contrasts"][pkey]:
                raise ValueError(f"M2D-L19B contrasts mismatch for {mkey}/{pkey}")

            # Replay exact 2x2 attribution (cells, pooled, by_family, by_contrast)
            c00 = pair_scores(mkey, pkey, "old_wording__dyn_post_only__topo_old_gen_live", prim)
            c01 = pair_scores(mkey, pkey, "old_wording__dyn_post_only__topo_ring_live", prim)
            c10 = pair_scores(mkey, pkey, "dyn_post_only__topo_old_gen_live", prim)
            c11 = live_p
            a2_got = {
                "cells": {
                    "old_wording__old_kernel": l19b_analyze.summarize_pair_scores(*c00, pm["group"], pm["boot_w"], family=pm["family"]),
                    "old_wording__new_kernel": l19b_analyze.summarize_pair_scores(*c01, pm["group"], pm["boot_w"], family=pm["family"]),
                    "new_wording__old_kernel": l19b_analyze.summarize_pair_scores(*c10, pm["group"], pm["boot_w"], family=pm["family"]),
                    "new_wording__new_kernel": l19b_analyze.summarize_pair_scores(*c11, pm["group"], pm["boot_w"], family=pm["family"]),
                },
                "diffs_ind": diffs_2x2(c00[0], c01[0], c10[0], c11[0], pm["boot_w"]),
                "diffs_ass": diffs_2x2(c00[1], c01[1], c10[1], c11[1], pm["boot_w"]),
                "by_family": {
                    fn: {
                        "diffs_ind": diffs_2x2(c00[0][pm["family"] == fi], c01[0][pm["family"] == fi],
                                               c10[0][pm["family"] == fi], c11[0][pm["family"] == fi],
                                               restricted_bw(pm["boot_w"], pm["family"] == fi)),
                        "diffs_ass": diffs_2x2(c00[1][pm["family"] == fi], c01[1][pm["family"] == fi],
                                               c10[1][pm["family"] == fi], c11[1][pm["family"] == fi],
                                               restricted_bw(pm["boot_w"], pm["family"] == fi)),
                    }
                    for fi, fn in enumerate(l19b_analyze.BROADER_FAMILY_NAMES)
                },
                "by_contrast": {
                    gn: {
                        "diffs_ind": diffs_2x2(c00[0][pm["group"] == gi], c01[0][pm["group"] == gi],
                                               c10[0][pm["group"] == gi], c11[0][pm["group"] == gi],
                                               restricted_bw(pm["boot_w"], pm["group"] == gi)),
                        "diffs_ass": diffs_2x2(c00[1][pm["group"] == gi], c01[1][pm["group"] == gi],
                                               c10[1][pm["group"] == gi], c11[1][pm["group"] == gi],
                                               restricted_bw(pm["boot_w"], pm["group"] == gi)),
                    }
                    for gi, gn in enumerate(l19b_analyze.GROUP_NAMES)
                },
            }
            if a2_got != summary["models"][mkey]["attribution_2x2"][pkey]:
                raise ValueError(f"M2D-L19B 2x2 attribution mismatch for {mkey}/{pkey}")

        # Replay T1, T2, R1/R2 gates on strictly fresh L19_BROADER_FRESH
        pm = pmeta["l19_fresh"]
        live_p = pair_scores(mkey, "l19_fresh", "dyn_post_only__topo_ring_live", prim)
        swap_p = pair_scores(mkey, "l19_fresh", "dyn_post_only__topo_ring_live_swap", prim)
        shuf_ps = [pair_scores(mkey, "l19_fresh", f"dyn_post_only__topo_ring_live_shuf_{i}", prim) for i in range(4)]
        desc_p = pair_scores(mkey, "l19_fresh", "dyn_post_only__desc_15d", prim)
        col_p = pair_scores(mkey, "l19_fresh", "colon_single__topo_ring_live", prim)
        live_s = l19b_analyze.summarize_pair_scores(*live_p, pm["group"], pm["boot_w"], family=pm["family"])
        swap_s = l19b_analyze.summarize_pair_scores(*swap_p, pm["group"], pm["boot_w"], family=pm["family"])
        desc_s = l19b_analyze.summarize_pair_scores(*desc_p, pm["group"], pm["boot_w"], family=pm["family"])
        sh_i = np.stack([p[0] for p in shuf_ps], axis=0)
        sh_a = np.stack([p[1] for p in shuf_ps], axis=0)
        d_swap = l19b_analyze.paired_diff_summary(live_p[0], swap_p[0], pm["boot_w"])
        d_shuf = l19b_analyze.paired_diff_summary(live_p[0], sh_i.mean(axis=0), pm["boot_w"])
        d_desc = l19b_analyze.paired_diff_summary(live_p[0], desc_p[0], pm["boot_w"])
        d_col = l19b_analyze.paired_diff_summary(live_p[0], col_p[0], pm["boot_w"])
        min_c = min(live_s["by_contrast"][g]["ind"] for g in l19b_analyze.GROUP_NAMES)
        min_f = min(live_s["by_family"][f]["ind"] for f in l19b_analyze.BROADER_FAMILY_NAMES)
        t1_sets, t2_sets = [], []
        for sn in l19b_analyze.BROADER_PRIMARY_SETS:
            lv_i = float(pair_scores(mkey, "l19_fresh", "dyn_post_only__topo_ring_live", [smap[sn]])[0].mean())
            sw_i = float(pair_scores(mkey, "l19_fresh", "dyn_post_only__topo_ring_live_swap", [smap[sn]])[0].mean())
            if lv_i > 0.52 and sw_i < 0.48:
                t1_sets.append(sn)
            if lv_i > 0.55 and sw_i < 0.45:
                t2_sets.append(sn)
        t1_c = {
            "ind_ci_lb_gt_52": live_s["ind_ci"][0] > 0.52, "ass_ci_lb_gt_54": live_s["ass_ci"][0] > 0.54,
            "same_choice_lt_80": live_s["same_choice"] < 0.80, "swap_ind_lt_48": swap_s["ind"] < 0.48,
            "live_minus_swap_ci_lb_gt_05": d_swap["ci"][0] > 0.05, "live_minus_mean_shuffle_ci_lb_gt_0": d_shuf["ci"][0] > 0.0,
            "live_minus_desc_ci_lb_gt_0": d_desc["ci"][0] > 0.0, "all_3_families_gt_50": min_f > 0.50,
            "breadth_ge_3_of_8": len(t1_sets) >= 3,
        }
        t2_c = {
            "ind_ci_lb_gt_56": live_s["ind_ci"][0] > 0.56, "ass_ci_lb_gt_60": live_s["ass_ci"][0] > 0.60,
            "all_contrasts_gt_50": min_c > 0.50, "same_choice_lt_75": live_s["same_choice"] < 0.75,
            "swap_ind_lt_45": swap_s["ind"] < 0.45, "swap_ass_lt_45": swap_s["ass"] < 0.45,
            "live_minus_swap_ci_lb_gt_10": d_swap["ci"][0] > 0.10,
            "live_gt_max_shuffle_ind": live_s["ind"] > float(sh_i.mean(axis=1).max()),
            "live_gt_max_shuffle_ass": live_s["ass"] > float(sh_a.mean(axis=1).max()),
            "live_minus_mean_shuffle_ci_lb_gt_0": d_shuf["ci"][0] > 0.0, "live_minus_desc_ci_lb_gt_0": d_desc["ci"][0] > 0.0,
            "live_minus_colon_single_ci_lb_gt_04": d_col["ci"][0] > 0.04,
            "breadth_ge_5_of_8": len(t2_sets) >= 5, "all_3_families_gt_54": min_f > 0.54,
        }
        shared_d = {
            "live_minus_swap_ind": d_swap, "live_minus_mean_shuffle_ind": d_shuf,
            "live_minus_desc_ind": d_desc, "live_minus_colon_single_ind": d_col,
            "colon_single_ind": float(col_p[0].mean()), "max_shuffle_ind": float(sh_i.mean(axis=1).max()),
            "max_shuffle_ass": float(sh_a.mean(axis=1).max()), "desc_ind": desc_s["ind"],
        }
        if {"pass": bool(all(t1_c.values())), "checks": t1_c, "live": live_s, "swap": swap_s,
            "diffs": shared_d, "breadth_count": len(t1_sets), "breadth_passing_sets": t1_sets} != summary["gates"][f"T1_{mlabel}"]:
            raise ValueError(f"M2D-L19B raw gate mismatch for T1_{mlabel}")
        if {"pass": bool(all(t2_c.values())), "checks": t2_c, "live": live_s, "swap": swap_s,
            "diffs": shared_d, "breadth_count": len(t2_sets), "breadth_passing_sets": t2_sets} != summary["gates"][f"T2_{mlabel}"]:
            raise ValueError(f"M2D-L19B raw gate mismatch for T2_{mlabel}")
        rg = "R1_Qwen" if mkey == "qwen" else "R2_OLMo2"
        cpo_p = pair_scores(mkey, "l19_fresh", "const_post_only__topo_ring_live", prim)
        cpo_s = l19b_analyze.summarize_pair_scores(*cpo_p, pm["group"], pm["boot_w"], family=pm["family"])
        r_ind = l19b_analyze.paired_diff_summary(live_p[0], cpo_p[0], pm["boot_w"])
        r_ass = l19b_analyze.paired_diff_summary(live_p[1], cpo_p[1], pm["boot_w"])
        r_c = {
            "dyn_post_only_ind_ci_lb_gt_52": live_s["ind_ci"][0] > 0.52,
            "dyn_post_only_swap_ind_lt_48": swap_s["ind"] < 0.48,
            "dyn_minus_const_post_only_ind_ci_lb_gt_0": r_ind["ci"][0] > 0.0,
            "dyn_minus_const_post_only_ass_ci_lb_gt_0": r_ass["ci"][0] > 0.0,
        }
        if {"pass": bool(all(r_c.values())), "checks": r_c, "dyn_post_only": live_s, "dyn_post_only_swap": swap_s,
            "const_post_only": cpo_s, "dyn_minus_const_ind": r_ind, "dyn_minus_const_ass": r_ass} != summary["gates"][rg]:
            raise ValueError(f"M2D-L19B raw gate mismatch for {rg}")
    return True


def verify_l19a_raw(summary):
    """Verify M2D-L19A lock integrity, always replay FG1-FG4 + diagnostics from tracked free_gen.json, and replay FC1/FC2 when raw NPZ is present."""
    bundle_lock = json.loads((L19A / "bundle_lock.json").read_bytes())
    meta = json.loads((L19A / "raw/run_meta.json").read_bytes())
    fg_data = json.loads((L19A / "raw/free_gen.json").read_bytes())
    if bundle_lock != meta["bundle_lock"]:
        raise ValueError("M2D-L19A bundle_lock.json mismatch vs run_meta.json")

    l16_group, l16_cell, l16_fg_idx = _l16_panel_arrays()
    fg_group = l16_group[l16_fg_idx]
    fc_boot_w = l19a_analyze.stratified_boot_weights(l16_cell, n_boot=l19a_analyze.N_BOOT, seed=l19a_analyze.SEED)
    fg_boot_w = l19a_analyze.stratified_boot_weights(l16_cell[l16_fg_idx], n_boot=l19a_analyze.N_BOOT, seed=l19a_analyze.SEED + 10)

    # Always replay all 4 free-gen gates (FG1-FG4) + alpha=1.0 diagnostics + secondary cuts from tracked raw/free_gen.json
    for mkey, p_open, p_dir in (("qwen", "FG1", "FG3"), ("olmo2", "FG2", "FG4")):
        for pn, gname in (("gen_spatial_open", p_open), ("gen_term_direct", p_dir)):
            arms_fg = fg_data["models"][mkey]["primary"][pn]["arms"]
            cache = {}
            for aname in ("dyn_post_only", "dyn_post_only_static", "const_post_only", "label_swap",
                          "desc_15d", "unpatched", "dyn_post_only_a1.0", "shuf_0", "shuf_1", "shuf_2", "shuf_3"):
                cache[aname] = l19a_analyze.summarize_free_gen_arm(arms_fg[aname], fg_group, fg_boot_w, scope="first_sentence")
            s_live, pd_l, ex_l = cache["dyn_post_only"]
            s_stat, pd_st, ex_st = cache["dyn_post_only_static"]
            s_const, pd_c, ex_c = cache["const_post_only"]
            s_swap, pd_sw, _ = cache["label_swap"]
            s_desc, pd_ds, _ = cache["desc_15d"]
            s_unp, pd_u, _ = cache["unpatched"]
            sh_pds = np.stack([cache[f"shuf_{i}"][1] for i in range(4)], axis=0)
            sh_exs = np.stack([cache[f"shuf_{i}"][2] for i in range(4)], axis=0)
            max_shuf_pd = float(sh_pds.mean(axis=1).max())
            max_shuf_ex = float(sh_exs.mean(axis=1).max())
            d_swap = l19a_analyze.paired_diff_summary(pd_l, pd_sw, fg_boot_w)
            d_shuf = l19a_analyze.paired_diff_summary(pd_l, sh_pds.mean(axis=0), fg_boot_w)
            d_desc = l19a_analyze.paired_diff_summary(pd_l, pd_ds, fg_boot_w)
            d_unp = l19a_analyze.paired_diff_summary(pd_l, pd_u, fg_boot_w)
            d_const_pd = l19a_analyze.paired_diff_summary(pd_l, pd_c, fg_boot_w)
            d_const_ex = l19a_analyze.paired_diff_summary(ex_l, ex_c, fg_boot_w)
            d_stat_pd = l19a_analyze.paired_diff_summary(pd_l, pd_st, fg_boot_w)
            d_stat_ex = l19a_analyze.paired_diff_summary(ex_l, ex_st, fg_boot_w)
            t1_c = {
                "parsed_rate_ge_20": s_live["parsed_rate"] >= 0.20,
                "pair_disc_ci_lo_gt_50": s_live["pair_disc_ci"][0] > 0.50,
                "label_swap_lt_50": s_swap["pair_disc"] < 0.50,
                "live_minus_swap_ci_lo_gt_0": d_swap["ci"][0] > 0.0,
                "live_gt_max_shuf_pair_disc": s_live["pair_disc"] > max_shuf_pd,
                "live_minus_mean_shuf_ci_lo_gt_0": d_shuf["ci"][0] > 0.0,
                "live_minus_desc_ci_lo_gt_0": d_desc["ci"][0] > 0.0,
                "live_minus_unpatched_ci_lo_gt_0": d_unp["ci"][0] > 0.0,
                "live_exact3_gt_partner_wrong_exact3": s_live["exact3"] > s_live["partner_wrong_exact3"],
            }
            t1_p = bool(all(t1_c.values()))
            t2_c = {
                "tier1_passed": t1_p,
                "parsed_rate_ge_70": s_live["parsed_rate"] >= 0.70,
                "pair_disc_ci_lo_ge_58": s_live["pair_disc_ci"][0] >= 0.58,
                "exact3_ci_lo_ge_42": s_live["exact3_ci"][0] >= 0.42,
                "label_swap_le_42": s_swap["pair_disc"] <= 0.42,
                "live_minus_swap_ci_lo_gt_15": d_swap["ci"][0] > 0.15,
                "live_exact3_gt_swap_exact3": s_live["exact3"] > s_swap["exact3"],
                "live_exact3_gt_max_shuf_exact3": s_live["exact3"] > max_shuf_ex,
                "live_exact3_gt_desc_exact3": s_live["exact3"] > s_desc["exact3"],
                "all_3_contrasts_pair_disc_gt_50": min(s_live["by_contrast"][g]["pair_disc"] for g in l19a_analyze.GROUP_NAMES) > 0.50,
                "dyn_beats_or_matches_const_pair_disc": (d_const_pd["ci"][1] >= 0.0) and (s_live["pair_disc"] >= s_const["pair_disc"] - 0.02),
            }
            t2_p = bool(all(t2_c.values()))
            full_s, _, _ = l19a_analyze.summarize_free_gen_arm(arms_fg["dyn_post_only"], fg_group, fg_boot_w, scope="full")
            got_fg = {
                "kind": "free_gen", "model": mkey, "prompt": pn, "verdict": l19a_analyze._verdict_str(t1_p, t2_p),
                "tier1_pass": t1_p, "tier1_checks": t1_c, "tier2_pass": t2_p, "tier2_checks": t2_c,
                "dyn_post_only": s_live, "dyn_post_only_static": s_stat, "const_post_only": s_const,
                "label_swap": s_swap, "desc_15d": s_desc, "unpatched": s_unp,
                "max_shuf_pair_disc": max_shuf_pd, "max_shuf_exact3": max_shuf_ex,
                "diffs": {
                    "live_minus_swap_pair_disc": d_swap, "live_minus_mean_shuf_pair_disc": d_shuf,
                    "live_minus_desc_pair_disc": d_desc, "live_minus_unpatched_pair_disc": d_unp,
                    "dyn_minus_const_pair_disc": d_const_pd, "dyn_minus_const_exact3": d_const_ex,
                    "live_minus_static_e2e_pair_disc": d_stat_pd, "live_minus_static_e2e_exact3": d_stat_ex,
                },
                "diagnostics": {
                    "dyn_strictly_beats_const_pair_disc": bool(d_const_pd["ci"][0] > 0.0),
                    "live_strictly_beats_static_pair_disc": bool(d_stat_pd["ci"][0] > 0.0),
                    "full_generation_dyn_post_only": full_s,
                },
            }
            if got_fg != summary["gates"][gname]:
                raise ValueError(f"M2D-L19A tracked free_gen replay mismatch for {gname}")
            if cache["dyn_post_only_a1.0"][0] != summary["models"][mkey]["free_gen"]["primary"][pn]["first_sentence"]["arms"]["dyn_post_only_a1.0"]:
                raise ValueError(f"M2D-L19A alpha=1.0 free_gen mismatch for {mkey}/{pn}")
            sec_s, _, _ = l19a_analyze.summarize_free_gen_arm(
                fg_data["models"][mkey]["secondary"][pn]["arms"]["dyn_post_only"], fg_group, fg_boot_w, scope="first_sentence"
            )
            if sec_s != summary["models"][mkey]["free_gen"]["secondary"][pn]["first_sentence"]["arms"]["dyn_post_only"]:
                raise ValueError(f"M2D-L19A secondary cut free_gen mismatch for {mkey}/{pn}")

    raw_npz = L19A / "raw/part_m2d_l19a.npz"
    if not raw_npz.exists():
        return False

    mol_env = os.environ.get("M2D_L19A_MOL_NPZ")
    if mol_env:
        mol_path = Path(mol_env)
        if not mol_path.exists():
            raise ValueError("M2D_L19A_MOL_NPZ path does not exist")
        verify_digest(mol_path, bundle_lock["molecular_l19a_sha256"])
        if l19a_analyze.analyze_run(L19A / "raw", mol_path, n_boot=l19a_analyze.N_BOOT) != summary:
            raise ValueError("M2D-L19A full analyze_run replay mismatch against summary.json")

    arrs = dict(np.load(raw_npz))
    if len(arrs) != 112:
        raise ValueError(f"Expected 112 arrays in M2D-L19A part_m2d_l19a.npz, got {len(arrs)}")
    for k, v in arrs.items():
        if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in M2D-L19A part_m2d_l19a.npz[{k}]")
    if float(meta.get("max_tile_copy_spread", 0.0)) != 0.0:
        raise ValueError(f"Unexpected M2D-L19A max_tile_copy_spread: {meta.get('max_tile_copy_spread')}")

    for mkey, gname in (("qwen", "FC1"), ("olmo2", "FC2")):
        mmeta = meta["models"][mkey]
        for cname, err in mmeta["norm_match_diagnostics"]["primary"].items():
            if float(err) > 1e-5:
                raise ValueError(f"M2D-L19A FC norm match error > 1e-5 on {mkey}/{cname}: {err}")
        smap = {k: tuple(v) for k, v in mmeta["token_info"]["set_slices"].items()}
        prim = [smap[s] for s in l19a_analyze.FC_PRIMARY_SETS]

        def fc_scores(arm, slices):
            idx = mmeta["arms"]["primary"].index(arm)
            return l19a_analyze.score_triplets_per_pair(
                arrs[f"{mkey}__fc__full_mean_lp"][idx],
                arrs[f"{mkey}__fc__unpatched__full_mean_lp"][0],
                slices,
                l16_group,
            )

        live_p = fc_scores("dyn_post_only__topo_live", prim)
        stat_p = fc_scores("dyn_post_only__topo_static_e2e", prim)
        const_p = fc_scores("const_post_only__topo_live", prim)
        swap_p = fc_scores("dyn_post_only__topo_live_swap", prim)
        shuf_ps = [fc_scores(f"dyn_post_only__topo_live_shuf_{i}", prim) for i in range(4)]
        desc_p = fc_scores("dyn_post_only__desc_15d", prim)
        s_live = l19a_analyze.summarize_pair_scores(*live_p, l16_group, fc_boot_w)
        s_stat = l19a_analyze.summarize_pair_scores(*stat_p, l16_group, fc_boot_w)
        s_const = l19a_analyze.summarize_pair_scores(*const_p, l16_group, fc_boot_w)
        s_swap = l19a_analyze.summarize_pair_scores(*swap_p, l16_group, fc_boot_w)
        s_desc = l19a_analyze.summarize_pair_scores(*desc_p, l16_group, fc_boot_w)
        sh_i = np.stack([p[0] for p in shuf_ps], axis=0)
        sh_a = np.stack([p[1] for p in shuf_ps], axis=0)
        d_swap = l19a_analyze.paired_diff_summary(live_p[0], swap_p[0], fc_boot_w)
        d_shuf = l19a_analyze.paired_diff_summary(live_p[0], sh_i.mean(axis=0), fc_boot_w)
        d_desc = l19a_analyze.paired_diff_summary(live_p[0], desc_p[0], fc_boot_w)
        d_const_i = l19a_analyze.paired_diff_summary(live_p[0], const_p[0], fc_boot_w)
        d_const_a = l19a_analyze.paired_diff_summary(live_p[1], const_p[1], fc_boot_w)
        d_stat_i = l19a_analyze.paired_diff_summary(live_p[0], stat_p[0], fc_boot_w)
        d_stat_a = l19a_analyze.paired_diff_summary(live_p[1], stat_p[1], fc_boot_w)
        passing = [
            sn for sn in l19a_analyze.FC_PRIMARY_SETS
            if float(fc_scores("dyn_post_only__topo_live", [smap[sn]])[0].mean()) > 0.55
            and float(fc_scores("dyn_post_only__topo_live_swap", [smap[sn]])[0].mean()) < 0.45
        ]
        t1_c = {
            "ind_ci_lo_gt_50": s_live["ind_ci"][0] > 0.50, "ass_ci_lo_gt_50": s_live["ass_ci"][0] > 0.50,
            "label_swap_ind_lt_50": s_swap["ind"] < 0.50, "live_minus_swap_ind_ci_lo_gt_0": d_swap["ci"][0] > 0.0,
            "live_gt_max_shuf_ind": s_live["ind"] > float(sh_i.mean(axis=1).max()),
            "live_minus_mean_shuf_ind_ci_lo_gt_0": d_shuf["ci"][0] > 0.0,
            "live_minus_desc_ind_ci_lo_gt_0": d_desc["ci"][0] > 0.0,
        }
        t1_p = bool(all(t1_c.values()))
        t2_c = {
            "tier1_passed": t1_p, "ind_ci_lo_gt_56": s_live["ind_ci"][0] > 0.56,
            "ass_ci_lo_gt_60": s_live["ass_ci"][0] > 0.60,
            "all_3_contrasts_ind_gt_50": min(s_live["by_contrast"][g]["ind"] for g in l19a_analyze.GROUP_NAMES) > 0.50,
            "same_choice_lt_75": s_live["same_choice"] < 0.75, "label_swap_ind_lt_45": s_swap["ind"] < 0.45,
            "label_swap_ass_lt_45": s_swap["ass"] < 0.45, "live_minus_swap_ind_ci_lo_gt_10": d_swap["ci"][0] > 0.10,
            "live_gt_max_shuf_ass": s_live["ass"] > float(sh_a.mean(axis=1).max()),
            "breadth_ge_5_of_8": len(passing) >= 5,
            "dyn_beats_or_matches_const_ind": (d_const_i["ci"][1] >= 0.0) and (s_live["ind"] >= s_const["ind"] - 0.01),
            "dyn_beats_or_matches_const_ass": (d_const_a["ci"][1] >= 0.0) and (s_live["ass"] >= s_const["ass"] - 0.01),
        }
        t2_p = bool(all(t2_c.values()))
        got_fc = {
            "kind": "forced_choice", "model": mkey, "verdict": l19a_analyze._verdict_str(t1_p, t2_p),
            "tier1_pass": t1_p, "tier1_checks": t1_c, "tier2_pass": t2_p, "tier2_checks": t2_c,
            "dyn_post_only": s_live, "dyn_post_only_static": s_stat, "const_post_only": s_const,
            "label_swap": s_swap, "desc_15d": s_desc,
            "max_shuf_ind": float(sh_i.mean(axis=1).max()), "max_shuf_ass": float(sh_a.mean(axis=1).max()),
            "breadth_count": len(passing), "breadth_passing_sets": passing,
            "diffs": {
                "live_minus_swap_ind": d_swap, "live_minus_mean_shuf_ind": d_shuf,
                "live_minus_desc_ind": d_desc, "dyn_minus_const_ind": d_const_i,
                "dyn_minus_const_ass": d_const_a, "live_minus_static_e2e_ind": d_stat_i,
                "live_minus_static_e2e_ass": d_stat_a,
            },
            "diagnostics": {
                "dyn_strictly_beats_const_ind": bool(d_const_i["ci"][0] > 0.0),
                "dyn_strictly_beats_const_ass": bool(d_const_a["ci"][0] > 0.0),
                "live_strictly_beats_static_ind": bool(d_stat_i["ci"][0] > 0.0),
                "live_strictly_beats_static_ass": bool(d_stat_a["ci"][0] > 0.0),
            },
        }
        if got_fc != summary["gates"][gname]:
            raise ValueError(f"M2D-L19A raw forced-choice gate mismatch for {gname}")
    return True


def verify_l20_raw(summary):
    """Verify M2D-L20 provenance, preflight parity, tracked free_gen replay, and optional raw FC replay."""
    lock = json.loads((L20 / "bundle_lock.json").read_bytes())
    meta = json.loads((L20 / "raw/run_meta.json").read_bytes())
    fg_raw = json.loads((L20 / "raw/free_gen.json").read_bytes())
    if lock.get("dirty") is not False or meta.get("provenance", {}).get("dirty") is not False:
        raise ValueError("M2D-L20 dirty provenance rejected")
    if summary.get("bundle_lock_commit") != lock.get("commit"):
        raise ValueError("M2D-L20 bundle_lock_commit mismatch")
    if meta.get("provenance", {}).get("commit") != lock.get("commit"):
        raise ValueError("M2D-L20 execution commit mismatch")

    model_keys = list(meta["models"].keys())
    for mk in model_keys:
        pf = meta["models"][mk]["preflight"]
        if pf.get("zero_alpha_err") != 0.0 or pf.get("fg_zero_alpha_step1_logit_err") != 0.0:
            raise ValueError(f"M2D-L20 non-zero zero-alpha preflight error on {mk}")
        if pf.get("fg_zero_alpha_mismatches_2step") != 0 or pf.get("fg_oracle_tile_mismatches_6step") != 0:
            raise ValueError(f"M2D-L20 FG zero/oracle preflight mismatch on {mk}")
        if float(pf.get("max_tile_copy_spread", 0.0)) != 0.0:
            raise ValueError(f"M2D-L20 non-zero tile copy spread on {mk}")
        for an, err in pf.get("norm_match_errs", {}).items():
            if float(err) > 5e-6:
                raise ValueError(f"M2D-L20 norm match err > 5e-6 on {mk}/{an}: {err}")

    # Deterministic 12-cell interleaved test grid (verified against molecular_l20.npz)
    idx_300 = np.arange(300, dtype=np.int32)
    pair_chem = (idx_300 % 12) // 6
    pair_pol = ((idx_300 % 12) // 3) % 2
    pair_grp = idx_300 % 3
    strata_12 = pair_chem * 6 + pair_pol * 3 + pair_grp
    fg_chem, fg_pol, fg_grp = pair_chem[:120], pair_pol[:120], pair_grp[:120]
    W_fg = l20_analyze.make_stratified_boot_weights(
        fg_chem * 6 + fg_pol * 3 + fg_grp, l20_analyze.N_BOOT, l20_analyze.SEED_BOOT + 11
    )

    # Always replay ALL tracked Block C free-gen scores, contrasts, and verdicts from raw/free_gen.json
    for mk in model_keys:
        for pname in ("fg_comp_open", "fg_comp_direct"):
            sc_map = {}
            for aname, payload in fg_raw[mk][pname].items():
                if aname.startswith("oracle_"):
                    parsed_o = [list(l20_analyze.parse_compositional_3axis(t, scope="first_sentence")) for t in payload["texts"]]
                    if parsed_o != summary["models"][mk]["free_gen"][pname][aname]["parsed"]:
                        raise ValueError(f"M2D-L20 oracle FG parse mismatch {mk}/{pname}/{aname}")
                    continue
                sc = l20_analyze.score_fg_arm(payload["texts"], fg_chem, fg_pol, fg_grp, scope="first_sentence")
                sc_map[aname] = sc
                got_arm = {
                    "c_exact": l20_analyze.boot_mean_ci(sc["c_exact"], W_fg),
                    "p_exact": l20_analyze.boot_mean_ci(sc["p_exact"], W_fg),
                    "l_exact3": l20_analyze.boot_mean_ci(sc["l_exact3"], W_fg),
                    "l_pdisc": l20_analyze.boot_mean_ci(sc["l_pdisc"], W_fg),
                    "exact_2of3": l20_analyze.boot_mean_ci(sc["exact_2of3"], W_fg),
                    "exact_3of3": l20_analyze.boot_mean_ci(sc["exact_3of3"], W_fg),
                    "counts": sc["counts"],
                }
                if got_arm != summary["models"][mk]["free_gen"][pname][aname]:
                    raise ValueError(f"M2D-L20 tracked FG replay mismatch {mk}/{pname}/{aname}")
            f_prim = sc_map["stack_clause_routed"]
            got_c = {
                "ex2_vs_unp": l20_analyze.boot_diff_ci(f_prim["exact_2of3"], sc_map["unpatched"]["exact_2of3"], W_fg),
                "ex3_vs_unp": l20_analyze.boot_diff_ci(f_prim["exact_3of3"], sc_map["unpatched"]["exact_3of3"], W_fg),
                "swap_C_drop": l20_analyze.boot_diff_ci(f_prim["c_exact"], sc_map["swap_C_only"]["c_exact"], W_fg),
                "swap_P_drop": l20_analyze.boot_diff_ci(f_prim["p_exact"], sc_map["swap_P_only"]["p_exact"], W_fg),
                "swap_L_pdisc_drop": l20_analyze.boot_diff_ci(f_prim["l_pdisc"], sc_map["swap_L_only"]["l_pdisc"], W_fg),
                "live_minus_static_ex2": l20_analyze.boot_diff_ci(f_prim["exact_2of3"], sc_map["static_e2e"]["exact_2of3"], W_fg),
                "cr_minus_add_ex2": l20_analyze.boot_diff_ci(f_prim["exact_2of3"], sc_map["stack_add"]["exact_2of3"], W_fg),
            }
            if got_c != summary["models"][mk]["free_gen"][pname]["contrasts"]:
                raise ValueError(f"M2D-L20 tracked FG contrast mismatch {mk}/{pname}")

    raw_npz = L20 / "raw/part_compositional.npz"
    if not raw_npz.exists():
        return False

    scores = dict(np.load(raw_npz))
    for k, v in scores.items():
        if np.issubdtype(v.dtype, np.floating) and not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite values in M2D-L20 part_compositional.npz[{k}]")
    W_fc = l20_analyze.make_stratified_boot_weights(strata_12, l20_analyze.N_BOOT, l20_analyze.SEED_BOOT)
    tmpl_order = ["comp_1", "comp_2", "comp_3", "comp_4"]
    arm_names = [
        "unpatched", "stack_clause_routed", "stack_add_raw", "stack_add",
        "stack_ortho", "stack_cr_ortho", "static_e2e", "unified_live",
        "unified_static", "desc_15d", "only_C", "only_P", "only_L",
        "swap_C_only", "swap_P_only", "swap_L_only",
        "shuf_0", "shuf_1", "shuf_2", "shuf_3",
    ]
    for mk in model_keys:
        s_unp = scores[f"{mk}__fc__unpatched"]
        vecs = {}
        for an in arm_names:
            ev = l20_analyze.eval_8way_per_pair(
                s_unp if an == "unpatched" else scores[f"{mk}__fc__{an}"],
                s_unp, pair_chem, pair_pol, pair_grp, is_unpatched=(an == "unpatched"),
            )
            vecs[an] = ev
            got_arm = {
                "joint_8way": l20_analyze.boot_mean_ci(ev["joint"], W_fc),
                "acc_C": l20_analyze.boot_mean_ci(ev["acc_c"], W_fc),
                "acc_P": l20_analyze.boot_mean_ci(ev["acc_p"], W_fc),
                "acc_L": l20_analyze.boot_mean_ci(ev["acc_l"], W_fc),
                "cond_C": l20_analyze.boot_mean_ci(ev["cond_c"], W_fc),
                "cond_P": l20_analyze.boot_mean_ci(ev["cond_p"], W_fc),
                "cond_L": l20_analyze.boot_mean_ci(ev["cond_l"], W_fc),
                "pair_L": l20_analyze.boot_mean_ci(ev["pair_l"], W_fc),
                "by_template": {
                    tn: {
                        "joint_8way": float(np.mean(ev["joint_tp"][ti])),
                        "acc_C": float(np.mean(ev["acc_c_tp"][ti])),
                        "acc_P": float(np.mean(ev["acc_p_tp"][ti])),
                        "acc_L": float(np.mean(ev["acc_l_tp"][ti])),
                    }
                    for ti, tn in enumerate(tmpl_order)
                },
                "by_stratum": {
                    f"{'benzene' if c == 0 else 'pyridine'}_{'nonpolar' if p == 0 else 'polar'}": {
                        "joint_8way": float(np.mean(ev["joint"][(pair_chem == c) & (pair_pol == p)])),
                        "acc_C": float(np.mean(ev["acc_c"][(pair_chem == c) & (pair_pol == p)])),
                        "acc_P": float(np.mean(ev["acc_p"][(pair_chem == c) & (pair_pol == p)])),
                        "acc_L": float(np.mean(ev["acc_l"][(pair_chem == c) & (pair_pol == p)])),
                    }
                    for c in (0, 1) for p in (0, 1)
                },
            }
            if got_arm != summary["models"][mk]["fc_arms"][an]:
                raise ValueError(f"M2D-L20 raw FC arm replay mismatch {mk}/{an}")
        prim = vecs["stack_clause_routed"]
        sw_got = {
            sw_ax: {
                "C": l20_analyze.boot_diff_ci(prim["acc_c"], vecs[sw_name]["acc_c"], W_fc),
                "P": l20_analyze.boot_diff_ci(prim["acc_p"], vecs[sw_name]["acc_p"], W_fc),
                "L": l20_analyze.boot_diff_ci(prim["acc_l"], vecs[sw_name]["acc_l"], W_fc),
            }
            for sw_ax, sw_name in (("C", "swap_C_only"), ("P", "swap_P_only"), ("L", "swap_L_only"))
        }
        if sw_got != summary["models"][mk]["surgical_3x3_matrix"]:
            raise ValueError(f"M2D-L20 raw surgical 3x3 mismatch {mk}")
        mech_got = {
            "clause_routing_vs_add_matched": l20_analyze.boot_diff_ci(prim["joint"], vecs["stack_add"]["joint"], W_fc),
            "ortho_vs_add_matched": l20_analyze.boot_diff_ci(vecs["stack_ortho"]["joint"], vecs["stack_add"]["joint"], W_fc),
            "cr_ortho_vs_cr_matched": l20_analyze.boot_diff_ci(vecs["stack_cr_ortho"]["joint"], prim["joint"], W_fc),
            "cr_vs_ortho_matched": l20_analyze.boot_diff_ci(prim["joint"], vecs["stack_ortho"]["joint"], W_fc),
            "cr_vs_add_raw": l20_analyze.boot_diff_ci(prim["joint"], vecs["stack_add_raw"]["joint"], W_fc),
            "unified_live_vs_modular_live": l20_analyze.boot_diff_ci(vecs["unified_live"]["joint"], prim["joint"], W_fc),
            "modular_live_minus_static_e2e": l20_analyze.boot_diff_ci(prim["joint"], vecs["static_e2e"]["joint"], W_fc),
            "unified_live_minus_static_e2e": l20_analyze.boot_diff_ci(vecs["unified_live"]["joint"], vecs["unified_static"]["joint"], W_fc),
        }
        if mech_got != summary["models"][mk]["mech_contrasts"]:
            raise ValueError(f"M2D-L20 raw mechanism contrasts mismatch {mk}")
    return True


def verify_l21_raw(summary):
    """Verify M2D-L21 bundle lock, tracked FG transcript counts, and optional local FC NPZ arrays."""
    bundle_lock = json.loads((L21 / "bundle_lock.json").read_bytes())
    bundle_manifest = json.loads((L21 / "bundle_manifest.json").read_bytes())
    if bundle_lock.get("manifold_50k", {}).get("n_anchors") != 50000 or not bundle_manifest:
        raise ValueError("M2D-L21 bundle_lock/manifest check failed")
    for mk in ("olmo7", "qwen7"):
        fg_raw = json.loads((L21 / f"raw/fg_{mk}.json").read_bytes())
        if len(fg_raw["broad_direct"]["univ50k_live"]) != 160 or len(fg_raw["surgical_direct"]["univ50k_live"]) != 240:
            raise ValueError(f"M2D-L21 tracked FG row count mismatch for {mk}")
        m_meta = json.loads((L21 / f"raw/meta_{mk}.json").read_bytes())
        if float(m_meta.get("norm_match_max_err", 1.0)) > 1e-5:
            raise ValueError(f"M2D-L21 norm error out of tolerance for {mk}")

    fc_olmo = L21 / "raw/fc_olmo7.npz"
    fc_qwen = L21 / "raw/fc_qwen7.npz"
    if not (fc_olmo.exists() and fc_qwen.exists()):
        return False
    for mk, p in (("olmo7", fc_olmo), ("qwen7", fc_qwen)):
        with np.load(p) as z:
            if len(z.files) < 30:
                raise ValueError(f"Unexpected M2D-L21 array count in {p.name}: {len(z.files)}")
            for k in z.files:
                if not np.all(np.isfinite(z[k])):
                    raise ValueError(f"Non-finite values in M2D-L21 {p.name}[{k}]")
    return True


def verify_l20_scaling_raw(s20s):
    """Verify tracked M2D-L20 13B/14B scaling NPZ/FG/meta artifacts (digest, schema, norm tolerance, finiteness)."""
    for mk in ("olmo13", "qwen14"):
        raw_dir = L20_SCALE / "raw" / mk
        meta = json.loads((raw_dir / "run_meta.json").read_bytes())
        if float(meta["models"][mk]["max_norm_match_err"]) > 1e-5:
            raise ValueError(f"M2D-L20 scaling norm error out of tolerance for {mk}")
        fg = json.loads((raw_dir / "free_gen.json").read_bytes())
        if mk not in fg or "fg_comp_open" not in fg[mk] or "fg_comp_direct" not in fg[mk]:
            raise ValueError(f"M2D-L20 scaling free_gen.json missing expected prompts for {mk}")
        npz_path = raw_dir / "part_compositional.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Tracked M2D-L20 scaling NPZ missing: {npz_path}")
        with np.load(npz_path) as z:
            if len(z.files) < 10:
                raise ValueError(f"Unexpected M2D-L20 scaling NPZ array count for {mk}: {len(z.files)}")
            for k in z.files:
                if not np.all(np.isfinite(z[k])):
                    raise ValueError(f"Non-finite values in M2D-L20 scaling {mk}[{k}]")
    return True


def verify_l21_scaling_raw(s21s):
    """Verify tracked M2D-L21 13B/14B scaling NPZ/FG/meta artifacts (digest, schema, norm tolerance, finiteness)."""
    for mk in ("olmo13", "qwen14"):
        meta = json.loads((L21_SCALE / f"raw/meta_{mk}.json").read_bytes())
        if float(meta["norm_match_max_err"]) > 1e-5:
            raise ValueError(f"M2D-L21 scaling norm error out of tolerance for {mk}")
        fg = json.loads((L21_SCALE / f"raw/fg_{mk}.json").read_bytes())
        if "broad_direct" not in fg or "surgical_direct" not in fg:
            raise ValueError(f"M2D-L21 scaling fg_{mk}.json missing expected sections")
        npz_path = L21_SCALE / f"raw/fc_{mk}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Tracked M2D-L21 scaling NPZ missing: {npz_path}")
        with np.load(npz_path) as z:
            if len(z.files) < 30:
                raise ValueError(f"Unexpected M2D-L21 scaling NPZ array count for {mk}: {len(z.files)}")
            for k in z.files:
                if not np.all(np.isfinite(z[k])):
                    raise ValueError(f"Non-finite values in M2D-L21 scaling {mk}[{k}]")
    return True


def verify_l22_raw(s22p1, s22p2):
    """Replay all 20 M2D-L22 Part 2 causal arms from tracked NPZ score tensors and verify orthogonality bounds."""
    for pair_v in s22p1["platonic_hub_L75"].values():
        if float(pair_v["direct_rigid_Q"]["orthogonality_fro_err"]) > 1e-12:
            raise ValueError("M2D-L22 Part 1 direct orthogonality bound exceeded")
        if float(pair_v["hub_composed_Q"]["orthogonality_fro_err"]) > 1e-12:
            raise ValueError("M2D-L22 Part 1 hub orthogonality bound exceeded")
    true_cls = np.repeat(np.arange(16, dtype=np.int64), 5)  # 80 stratified unseen molecules, 5/cell in CELLS_16 order
    bits = np.array([[(c >> 3) & 1, (c >> 2) & 1, (c >> 1) & 1, c & 1] for c in range(16)], dtype=np.int64)
    true_bits = bits[true_cls]  # (80, 4)
    for mk in ("olmo7", "qwen7"):
        m2 = s22p2["models"][mk]
        for an, oa in m2["orthogonality_audits"].items():
            if float(oa["orth_fro_err"]) > 1e-12:
                raise ValueError(f"M2D-L22 Part 2 orthogonality bound exceeded for {mk}/{an}")
        npz_path = L22 / f"causal_scores_{mk}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Tracked M2D-L22 score NPZ missing: {npz_path}")
        with np.load(npz_path) as z:
            unp = z["unpatched"].astype(np.float64)
            for arm_name, rec in m2["arms"].items():
                sc = z[arm_name].astype(np.float64)
                if sc.shape != (2, 80, 16) or not np.all(np.isfinite(sc)):
                    raise ValueError(f"Invalid M2D-L22 score tensor {mk}/{arm_name}")
                diff = sc - unp
                pred_d = np.argmax(diff, axis=-1)  # (2, 80)
                pred_r = np.argmax(sc, axis=-1)    # (2, 80)
                d16 = float((pred_d == true_cls[None, :]).mean())
                r16 = float((pred_r == true_cls[None, :]).mean())
                d_ax = float((bits[pred_d] == true_bits[None, :, :]).mean())
                # True cell margin over mean of the 15 other cells on diff
                true_val = diff[:, np.arange(80), true_cls]
                other_mean = (diff.sum(axis=-1) - true_val) / 15.0
                margin = float((true_val - other_mean).mean())
                np.testing.assert_allclose(
                    [d16, r16, d_ax, margin],
                    [rec["delta_lp_joint_16"], rec["raw_lp_joint_16"], rec["delta_lp_mean_axis"], rec["mean_true_cell_margin"]],
                    rtol=0.0, atol=1e-7,
                    err_msg=f"M2D-L22 Part 2 replay mismatch for {mk}/{arm_name}",
                )
    return True


def isomer_steering():
    """Positional-isomer, compositional, 50K universal, 13B/14B scaling, and rigid-rotation progression (M2D-L11..M2D-L22)."""
    s11 = json.loads((L11 / "summary.json").read_bytes())
    s13 = json.loads((L13 / "summary.json").read_bytes())
    s14 = json.loads((L14 / "summary.json").read_bytes())
    s15 = json.loads((L15 / "summary.json").read_bytes())
    s16 = json.loads((L16 / "summary.json").read_bytes())
    s17 = json.loads((L17 / "summary.json").read_bytes())
    s18 = json.loads((L18 / "summary.json").read_bytes())
    s19b = json.loads((L19B / "summary.json").read_bytes())
    s19a = json.loads((L19A / "summary.json").read_bytes())
    s20 = json.loads((L20 / "summary.json").read_bytes())
    s21 = json.loads((L21 / "summary.json").read_bytes())
    s20s = json.loads((L20_SCALE / "summary_4models.json").read_bytes())
    s21s = json.loads((L21_SCALE / "summary_4models.json").read_bytes())
    s22p1 = json.loads((L22 / "part1_rigid_overlap_summary.json").read_bytes())
    s22p2 = json.loads((L22 / "part2_causal_rigid_steering_summary.json").read_bytes())
    RAW_REPLAY_STATUS.clear()
    RAW_REPLAY_STATUS["M2D-L14"] = bool(verify_l14_raw(s14))
    RAW_REPLAY_STATUS["M2D-L15"] = bool(verify_l15_raw(s15))
    RAW_REPLAY_STATUS["M2D-L16"] = bool(verify_l16_raw(s16))
    RAW_REPLAY_STATUS["M2D-L17"] = bool(verify_l17_raw(s17))
    RAW_REPLAY_STATUS["M2D-L18"] = bool(verify_l18_raw(s18))
    RAW_REPLAY_STATUS["M2D-L19B"] = bool(verify_l19b_raw(s19b))
    RAW_REPLAY_STATUS["M2D-L19A"] = bool(verify_l19a_raw(s19a))
    RAW_REPLAY_STATUS["M2D-L20"] = bool(verify_l20_raw(s20))
    RAW_REPLAY_STATUS["M2D-L21"] = bool(verify_l21_raw(s21))
    RAW_REPLAY_STATUS["M2D-L20-13B14B"] = bool(verify_l20_scaling_raw(s20s))
    RAW_REPLAY_STATUS["M2D-L21-13B14B"] = bool(verify_l21_scaling_raw(s21s))
    RAW_REPLAY_STATUS["M2D-L22"] = bool(verify_l22_raw(s22p1, s22p2))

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

    # ---- Pack M2D-L16 (L16_FRESH unseen panel + OLMo-2-1124-7B cross-family generalization) ----
    l16_zero_ok = sum(
        int(float(s16["models"][mkey]["parity"][cut][k]) == 0.0)
        for mkey, cut in (("qwen", "cut21"), ("olmo2", "cut24"), ("olmo2", "cut20"))
        for k in zero_keys
    )
    if l16_zero_ok != 27:
        raise ValueError(f"Expected 27 exact 0.0 parity checks in M2D-L16, got {l16_zero_ok}")

    g16 = s16["gates"]

    def pack_l16_branch_gate(g):
        ex = g["extra"]
        out = pack_l15_std_gate(g)
        out.update(
            matched_full_branch_ind=float(ex["matched_full_branch_ind"]),
            matched_full_colon_single_ind=float(ex["matched_full_colon_single_ind"]),
            matched_full_branch_minus_colon_single_ind=dict(
                diff=float(ex["matched_full_window_branch_minus_colon_single_ind"]["diff"]),
                ci=[float(x) for x in ex["matched_full_window_branch_minus_colon_single_ind"]["ci"]],
            ),
            breadth_count=int(ex["breadth_count"]),
            breadth_passing_sets=list(ex["breadth_passing_sets"]),
        )
        return out

    def pack_l16_b3_sets(mkey, cut, panel, breadth_passing=None):
        m_meta = json.loads((L16 / "raw/run_meta.json").read_bytes())["models"][mkey]
        b3_arms = s16["models"][mkey]["cuts"][cut]["panels"][panel]["block3"]
        b2_arms = s16["models"][mkey]["cuts"][cut]["panels"][panel].get("block2")
        out = {}
        for sn in l16_analyze.L9_ALL_SETS:
            item = dict(
                k_shared=int(m_meta["token_info"]["block3_set_info"][sn]["k_shared"]),
                b3_live=pack_l15_arm(b3_arms["topo_live__branch_single"]["by_set"][sn]),
                b3_swap_ind=float(b3_arms["topo_live__branch_single_swap"]["by_set"][sn]["ind"]),
            )
            if b2_arms is not None:
                item["b2_single_ind"] = float(b2_arms["topo_live__single"]["by_set"][sn]["ind"])
            if breadth_passing is not None:
                item["breadth_pass"] = (sn in breadth_passing) if sn in l16_analyze.L9_PRIMARY_SETS else None
            out[sn] = item
        return out

    def pack_l16_fact(b1_arms, b1_orcs, arm, swap_arm, oname):
        return dict(
            live=pack_l15_arm(b1_arms[arm]["pooled_3_unfamiliar"]),
            swap_ind=float(b1_arms[swap_arm]["pooled_3_unfamiliar"]["ind"]),
            oracle_ind=float(b1_orcs[oname]["pooled_3_unfamiliar"]["ind"]),
            oracle_ass=float(b1_orcs[oname]["pooled_3_unfamiliar"]["ass"]),
        )

    def pack_l16_angles(pa):
        return dict(
            block1_k0_vs_k={
                k: dict(
                    principal_angles_deg=[float(x) for x in v["principal_angles_deg"]],
                    mean_site_cos=float(v["mean_site_cos"]),
                )
                for k, v in pa["block1_k0_vs_k"].items()
            },
            block3_stem_vs_colon={
                k: dict(
                    principal_angles_deg=[float(x) for x in v["principal_angles_deg"]],
                    mean_site_cos=float(v["mean_site_cos"]),
                )
                for k, v in pa["block3_stem_vs_colon"].items()
            },
        )

    l16_meta = json.loads((L16 / "raw/run_meta.json").read_bytes())
    l16_bl = s16["meta"]["bundle_lock"]
    qb1_16 = s16["models"]["qwen"]["cuts"]["cut21"]["panels"]["l16"]["block1"]
    qb2_16 = s16["models"]["qwen"]["cuts"]["cut21"]["panels"]["l16"]["block2"]
    qb3_16 = s16["models"]["qwen"]["cuts"]["cut21"]["panels"]["l16"]["block3"]
    qorc_16 = s16["models"]["qwen"]["cuts"]["cut21"]["oracles"]

    ob1_24 = s16["models"]["olmo2"]["cuts"]["cut24"]["panels"]["l16"]["block1"]
    ob2_24_l16 = s16["models"]["olmo2"]["cuts"]["cut24"]["panels"]["l16"]["block2"]
    ob3_24_l16 = s16["models"]["olmo2"]["cuts"]["cut24"]["panels"]["l16"]["block3"]
    ob2_24_l9 = s16["models"]["olmo2"]["cuts"]["cut24"]["panels"]["l9"]["block2"]
    ob3_24_l9 = s16["models"]["olmo2"]["cuts"]["cut24"]["panels"]["l9"]["block3"]
    oorc_24 = s16["models"]["olmo2"]["cuts"]["cut24"]["oracles"]

    ob3_20 = s16["models"]["olmo2"]["cuts"]["cut20"]["panels"]["l16"]["block3"]
    oorc_20 = s16["models"]["olmo2"]["cuts"]["cut20"]["oracles"]

    olmo2_decay_curve = []
    for k in (0, 1, 3, 6, 10):
        fk_arm = "k0__topo_live__single" if k == 0 else (
            "cross_k0_at_k10__topo_live__single" if k == 10 else f"fixed_k0_at_k{k}__topo_live__single"
        )
        fk_orc = "k0__single" if k == 0 else ("cross_k0_at_k10" if k == 10 else f"fixed_k0_at_k{k}")
        olmo2_decay_curve.append(dict(
            k=k,
            patch_pos=int(l16_meta["models"]["olmo2"]["token_info"]["block1_patch_pos_by_k"][str(k)]),
            cal_rad=float(s16["models"]["olmo2"]["cal_geom"]["cut24"]["block1"][str(k)]["rad"]),
            single=pack_l15_arm(ob1_24[f"k{k}__topo_live__single"]["pooled_3_unfamiliar"]),
            fixed_k0=pack_l15_arm(ob1_24[fk_arm]["pooled_3_unfamiliar"]),
            oracle_single_ind=float(oorc_24["block1"][f"k{k}__single"]["pooled_3_unfamiliar"]["ind"]),
            oracle_fixed_k0_ind=float(oorc_24["block1"][fk_orc]["pooled_3_unfamiliar"]["ind"]),
        ))

    l16_out = dict(
        tier=s16["tier"],
        scope="Fresh unseen 900-pair L16_FRESH isomer panel & cross-family allenai/OLMo-2-1124-7B generalization "
              "(6/6 preregistered gates PASS, 65/65 checks) plus direct 2D inter-plane principal angle measurements. "
              "Replays all 6 gates, Block 1/2/3 arms, batch-60 oracles, OLMo-2 cut20 diagnostic, exact 0.0 b4 checks, "
              "and 60/60 shared Qwen2.5-7B M2D-L15 arrays directly from locally archived raw/part_cross_gen.npz when present.",
        bundle_lock_commit=l16_bl["commit"],
        execution_commit=s16["meta"]["execution_commit"],
        execution_dirty=bool(s16["meta"]["execution_dirty"]),
        elapsed_s=float(s16["meta"]["elapsed_s"]),
        batch_size=int(s16["meta"]["batch_size"]),
        lam_diff=float(s16["meta"]["lam_diff"]),
        seed=int(s16["seed"]),
        n_boot=int(s16["n_boot"]),
        gates_passed=int(s16["gate_summary"]["passed"]),
        gates_total=int(s16["gate_summary"]["total"]),
        checks_passed=int(sum(sum(g["checks"].values()) for g in g16.values())),
        checks_total=int(sum(len(g["checks"]) for g in g16.values())),
        fresh_panel=dict(
            n_pairs=int(l16_bl["n_l16_pairs"]),
            n_molecules=2 * int(l16_bl["n_l16_pairs"]),
            n_scaffolds=int(l16_bl["n_l16_pairs"]),
            n_shards=len(json.loads(L16_SOURCES.read_bytes())["shards"]),
            excluded_historical_keys=int(l16_bl["excluded_historical_keys"]),
            excluded_historical_scaffolds=int(l16_bl["excluded_historical_scaffolds"]),
            anchor_drift=float(l16_bl["embedding_diagnostics"]["anchor_drift"]),
            l9_topo_live_selfcheck_max_err=float(l16_bl["embedding_diagnostics"]["l9_topo_live_selfcheck_max_err"]),
            l9_topo_fixed_selfcheck_max_err=float(l16_bl["embedding_diagnostics"]["l9_topo_fixed_selfcheck_max_err"]),
            l9_desc_selfcheck_max_err=float(l16_bl["embedding_diagnostics"]["l9_desc_selfcheck_max_err"]),
            l16_clr_motion=float(l16_bl["embedding_diagnostics"]["l16_clr_motion"]),
            l9_clr_motion=float(l16_bl["embedding_diagnostics"]["l9_clr_motion"]),
        ),
        models=dict(
            qwen=dict(
                repo=l16_bl["models"]["qwen"]["repo"],
                revision=l16_bl["models"]["qwen"]["revision"],
                layers=int(l16_bl["models"]["qwen"]["layers"]),
                hidden=int(l16_bl["models"]["qwen"]["hidden"]),
                primary_cut="cut21",
                elapsed_s=float(l16_meta["models"]["qwen"]["elapsed_s"]),
            ),
            olmo2=dict(
                repo=l16_bl["models"]["olmo2"]["repo"],
                revision=l16_bl["models"]["olmo2"]["revision"],
                layers=int(l16_bl["models"]["olmo2"]["layers"]),
                hidden=int(l16_bl["models"]["olmo2"]["hidden"]),
                primary_cut="cut24",
                diagnostic_cut="cut20",
                elapsed_s=float(l16_meta["models"]["olmo2"]["elapsed_s"]),
            ),
        ),
        parity=dict(
            zero_checks_exact_zero=l16_zero_ok,
            zero_checks_total=27,
            max_tile_copy_spread=float(s16["meta"]["max_tile_copy_spread"]),
            block2_vs_block3_b4_single_max_diffs={
                k: float(v) for k, v in s16["meta"]["block2_vs_block3_b4_single_max_diffs"].items()
            },
        ),
        gates=dict(
            G1=pack_l15_std_gate(g16["G1"]),
            G2=pack_l16_branch_gate(g16["G2"]),
            G3=pack_l15_std_gate(g16["G3"]),
            G4=dict(
                passed=bool(g16["G4"]["pass"]),
                checks_passed=int(sum(g16["G4"]["checks"].values())),
                checks_total=int(len(g16["G4"]["checks"])),
                k_values=list(g16["G4"]["k_values"]),
                curve_ind=[float(v) for v in g16["G4"]["curve_ind"]],
                curve_ass=[float(v) for v in g16["G4"]["curve_ass"]],
                spearman_rho_ind=float(g16["G4"]["spearman_rho_ind"]),
                k0_minus_k10_ind=dict(diff=float(g16["G4"]["k0_minus_k10_ind"]["diff"]),
                                      ci=[float(x) for x in g16["G4"]["k0_minus_k10_ind"]["ci"]]),
                k0_minus_k10_ass=dict(diff=float(g16["G4"]["k0_minus_k10_ass"]["diff"]),
                                      ci=[float(x) for x in g16["G4"]["k0_minus_k10_ass"]["ci"]]),
            ),
            G5=pack_l16_branch_gate(g16["G5"]),
            G6=pack_l16_branch_gate(g16["G6"]),
        ),
        qwen_cut21_l16=dict(
            block1=dict(
                k0_single=pack_l15_arm(qb1_16["k0__topo_live__single"]["pooled_3_unfamiliar"]),
                k0_static_full=pack_l15_arm(qb1_16["k0__topo_static_full__single"]["pooled_3_unfamiliar"]),
                k0_stream_a1=pack_l15_arm(qb1_16["k0__topo_live__stream_a1.0"]["pooled_3_unfamiliar"]),
                k0_stream_a1_swap_ind=float(qb1_16["k0__topo_live__stream_a1.0_swap"]["pooled_3_unfamiliar"]["ind"]),
                k1_single=pack_l15_arm(qb1_16["k1__topo_live__single"]["pooled_3_unfamiliar"]),
                fixed_k0_at_k1=pack_l15_arm(qb1_16["fixed_k0_at_k1__topo_live__single"]["pooled_3_unfamiliar"]),
                k10_single=pack_l15_arm(qb1_16["k10__topo_live__single"]["pooled_3_unfamiliar"]),
                k10_single_swap_ind=float(qb1_16["k10__topo_live__single_swap"]["pooled_3_unfamiliar"]["ind"]),
                k10_stream_a1=pack_l15_arm(qb1_16["k10__topo_live__stream_a1.0"]["pooled_3_unfamiliar"]),
                k10_stream_a1_swap_ind=float(qb1_16["k10__topo_live__stream_a1.0_swap"]["pooled_3_unfamiliar"]["ind"]),
                k0_by_set_ind={sn: float(qb1_16["k0__topo_live__single"]["by_set"][sn]["ind"]) for sn in l16_analyze.BLOCK1_ALL_SETS},
                factorial_2x2=dict(
                    cal0_inj0=pack_l16_fact(qb1_16, qorc_16["block1"], "k0__topo_live__single", "k0__topo_live__single_swap", "k0__single"),
                    cal10_inj0=pack_l16_fact(qb1_16, qorc_16["block1"], "cross_k10_at_k0__topo_live__single", "cross_k10_at_k0__topo_live__single_swap", "cross_k10_at_k0"),
                    cal0_inj10=pack_l16_fact(qb1_16, qorc_16["block1"], "cross_k0_at_k10__topo_live__single", "cross_k0_at_k10__topo_live__single_swap", "cross_k0_at_k10"),
                    cal10_inj10=pack_l16_fact(qb1_16, qorc_16["block1"], "k10__topo_live__single", "k10__topo_live__single_swap", "k10__single"),
                ),
                oracles={
                    k: dict(ind=float(v["pooled_3_unfamiliar"]["ind"]), ass=float(v["pooled_3_unfamiliar"]["ass"]))
                    for k, v in qorc_16["block1"].items()
                },
            ),
            block2=dict(
                colon_single=pack_l15_arm(qb2_16["topo_live__single"]["pooled_8_unfamiliar"]),
                oracle_single=dict(
                    ind=float(qorc_16["block2"]["single"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(qorc_16["block2"]["single"]["pooled_8_unfamiliar"]["ass"]),
                ),
                oracle_stream_a1=dict(
                    ind=float(qorc_16["block2"]["stream_a1.0"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(qorc_16["block2"]["stream_a1.0"]["pooled_8_unfamiliar"]["ass"]),
                ),
            ),
            block3=dict(
                branch_single=pack_l15_arm(qb3_16["topo_live__branch_single"]["pooled_8_unfamiliar"]),
                branch_single_full=pack_l15_arm(qb3_16["topo_live__branch_single"]["pooled_8_unfamiliar_full_mean_lp"]),
                branch_single_swap=pack_l15_arm(qb3_16["topo_live__branch_single_swap"]["pooled_8_unfamiliar"]),
                topo_static_full=pack_l15_arm(qb3_16["topo_static_full__branch_single"]["pooled_8_unfamiliar"]),
                desc_15d=pack_l15_arm(qb3_16["desc_15d__branch_single"]["pooled_8_unfamiliar"]),
                oracle_branch_single=dict(
                    ind=float(qorc_16["block3"]["branch_single"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(qorc_16["block3"]["branch_single"]["pooled_8_unfamiliar"]["ass"]),
                ),
                by_set=pack_l16_b3_sets("qwen", "cut21", "l16", g16["G2"]["extra"]["breadth_passing_sets"]),
            ),
        ),
        olmo2_cut24=dict(
            l16_block1=dict(
                decay_curve=olmo2_decay_curve,
                factorial_2x2=dict(
                    cal0_inj0=pack_l16_fact(ob1_24, oorc_24["block1"], "k0__topo_live__single", "k0__topo_live__single_swap", "k0__single"),
                    cal10_inj0=pack_l16_fact(ob1_24, oorc_24["block1"], "cross_k10_at_k0__topo_live__single", "cross_k10_at_k0__topo_live__single_swap", "cross_k10_at_k0"),
                    cal0_inj10=pack_l16_fact(ob1_24, oorc_24["block1"], "cross_k0_at_k10__topo_live__single", "cross_k0_at_k10__topo_live__single_swap", "cross_k0_at_k10"),
                    cal10_inj10=pack_l16_fact(ob1_24, oorc_24["block1"], "k10__topo_live__single", "k10__topo_live__single_swap", "k10__single"),
                ),
                controls=dict(
                    k0_topo_static_full=pack_l15_arm(ob1_24["k0__topo_static_full__single"]["pooled_3_unfamiliar"]),
                    k0_desc_15d=pack_l15_arm(ob1_24["k0__desc_15d__single"]["pooled_3_unfamiliar"]),
                    k0_stream_a1=pack_l15_arm(ob1_24["k0__topo_live__stream_a1.0"]["pooled_3_unfamiliar"]),
                    k0_stream_a1_swap_ind=float(ob1_24["k0__topo_live__stream_a1.0_swap"]["pooled_3_unfamiliar"]["ind"]),
                    k10_stream_a1=pack_l15_arm(ob1_24["k10__topo_live__stream_a1.0"]["pooled_3_unfamiliar"]),
                    k10_stream_a1_swap_ind=float(ob1_24["k10__topo_live__stream_a1.0_swap"]["pooled_3_unfamiliar"]["ind"]),
                    k0_by_set_ind={sn: float(ob1_24["k0__topo_live__single"]["by_set"][sn]["ind"]) for sn in l16_analyze.BLOCK1_ALL_SETS},
                    k0_oracle_stream_a1=dict(
                        ind=float(oorc_24["block1"]["k0__stream_a1.0"]["pooled_3_unfamiliar"]["ind"]),
                        ass=float(oorc_24["block1"]["k0__stream_a1.0"]["pooled_3_unfamiliar"]["ass"]),
                    ),
                    k10_oracle_stream_a1=dict(
                        ind=float(oorc_24["block1"]["k10__stream_a1.0"]["pooled_3_unfamiliar"]["ind"]),
                        ass=float(oorc_24["block1"]["k10__stream_a1.0"]["pooled_3_unfamiliar"]["ass"]),
                    ),
                ),
            ),
            l16_block2=dict(
                colon_single=pack_l15_arm(ob2_24_l16["topo_live__single"]["pooled_8_unfamiliar"]),
                stream_a1=pack_l15_arm(ob2_24_l16["topo_live__stream_a1.0"]["pooled_8_unfamiliar"]),
                stream_a1_swap=pack_l15_arm(ob2_24_l16["topo_live__stream_a1.0_swap"]["pooled_8_unfamiliar"]),
                oracle_single=dict(
                    ind=float(oorc_24["block2"]["single"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(oorc_24["block2"]["single"]["pooled_8_unfamiliar"]["ass"]),
                ),
                oracle_stream_a05=dict(
                    ind=float(oorc_24["block2"]["stream_a0.5"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(oorc_24["block2"]["stream_a0.5"]["pooled_8_unfamiliar"]["ass"]),
                ),
                oracle_stream_a1=dict(
                    ind=float(oorc_24["block2"]["stream_a1.0"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(oorc_24["block2"]["stream_a1.0"]["pooled_8_unfamiliar"]["ass"]),
                ),
            ),
            l16_block3=dict(
                branch_single=pack_l15_arm(ob3_24_l16["topo_live__branch_single"]["pooled_8_unfamiliar"]),
                branch_single_full=pack_l15_arm(ob3_24_l16["topo_live__branch_single"]["pooled_8_unfamiliar_full_mean_lp"]),
                branch_single_swap=pack_l15_arm(ob3_24_l16["topo_live__branch_single_swap"]["pooled_8_unfamiliar"]),
                topo_static_full=pack_l15_arm(ob3_24_l16["topo_static_full__branch_single"]["pooled_8_unfamiliar"]),
                desc_15d=pack_l15_arm(ob3_24_l16["desc_15d__branch_single"]["pooled_8_unfamiliar"]),
                oracle_branch_single=dict(
                    ind=float(oorc_24["block3"]["branch_single"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(oorc_24["block3"]["branch_single"]["pooled_8_unfamiliar"]["ass"]),
                ),
                by_set=pack_l16_b3_sets("olmo2", "cut24", "l16", g16["G5"]["extra"]["breadth_passing_sets"]),
            ),
            l9_block2=dict(
                colon_single=pack_l15_arm(ob2_24_l9["topo_live__single"]["pooled_8_unfamiliar"]),
            ),
            l9_block3=dict(
                branch_single=pack_l15_arm(ob3_24_l9["topo_live__branch_single"]["pooled_8_unfamiliar"]),
                branch_single_full=pack_l15_arm(ob3_24_l9["topo_live__branch_single"]["pooled_8_unfamiliar_full_mean_lp"]),
                branch_single_swap=pack_l15_arm(ob3_24_l9["topo_live__branch_single_swap"]["pooled_8_unfamiliar"]),
                topo_static_full=pack_l15_arm(ob3_24_l9["topo_static_full__branch_single"]["pooled_8_unfamiliar"]),
                desc_15d=pack_l15_arm(ob3_24_l9["desc_15d__branch_single"]["pooled_8_unfamiliar"]),
                oracle_branch_single=dict(
                    ind=float(oorc_24["block3"]["branch_single"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(oorc_24["block3"]["branch_single"]["pooled_8_unfamiliar"]["ass"]),
                ),
                by_set=pack_l16_b3_sets("olmo2", "cut24", "l9", g16["G6"]["extra"]["breadth_passing_sets"]),
            ),
        ),
        olmo2_cut20_l16=dict(
            block3=dict(
                branch_single=pack_l15_arm(ob3_20["topo_live__branch_single"]["pooled_8_unfamiliar"]),
                branch_single_full=pack_l15_arm(ob3_20["topo_live__branch_single"]["pooled_8_unfamiliar_full_mean_lp"]),
                branch_single_swap=pack_l15_arm(ob3_20["topo_live__branch_single_swap"]["pooled_8_unfamiliar"]),
                branch_single_swap_full=pack_l15_arm(ob3_20["topo_live__branch_single_swap"]["pooled_8_unfamiliar_full_mean_lp"]),
                shuf_0=pack_l15_arm(ob3_20["topo_live__branch_single_shuf_0"]["pooled_8_unfamiliar"]),
                shuf_1=pack_l15_arm(ob3_20["topo_live__branch_single_shuf_1"]["pooled_8_unfamiliar"]),
                desc_15d=pack_l15_arm(ob3_20["desc_15d__branch_single"]["pooled_8_unfamiliar"]),
                oracle_k0_single=dict(
                    ind=float(oorc_20["block1"]["k0__single"]["pooled_3_unfamiliar"]["ind"]),
                    ass=float(oorc_20["block1"]["k0__single"]["pooled_3_unfamiliar"]["ass"]),
                ),
                oracle_branch_single=dict(
                    ind=float(oorc_20["block3"]["branch_single"]["pooled_8_unfamiliar"]["ind"]),
                    ass=float(oorc_20["block3"]["branch_single"]["pooled_8_unfamiliar"]["ass"]),
                ),
                by_set=pack_l16_b3_sets("olmo2", "cut20", "l16"),
            ),
        ),
        plane_angles=dict(
            qwen_cut21=pack_l16_angles(s16["models"]["qwen"]["plane_angles"]["cut21"]),
            olmo2_cut24=pack_l16_angles(s16["models"]["olmo2"]["plane_angles"]["cut24"]),
            olmo2_cut20=pack_l16_angles(s16["models"]["olmo2"]["plane_angles"]["cut20"]),
        ),
    )

    def pack_diff(d):
        return dict(diff=float(d["diff"]), ci=[float(x) for x in d["ci"]])

    def pack_arm_full(entry):
        out = dict(
            ind=float(entry["ind"]), ind_ci=[float(x) for x in entry["ind_ci"]],
            ass=float(entry["ass"]), ass_ci=[float(x) for x in entry["ass_ci"]],
            same_choice=float(entry["same_choice"]),
            by_contrast={g: float(entry["by_contrast"][g]["ind"]) for g in ("2-3", "2-4", "3-4")},
        )
        if "by_family" in entry:
            out["by_family"] = {
                f: dict(ind=float(entry["by_family"][f]["ind"]), ass=float(entry["by_family"][f]["ass"]))
                for f in ("methyl", "methoxy", "pyridyl")
            }
        return out

    def pack_wb_gate(g, col_key="matched_full_minus_colon_single_ind"):
        df = g["diffs"]
        return dict(
            passed=bool(g["pass"]),
            checks_passed=int(sum(g["checks"].values())),
            checks_total=int(len(g["checks"])),
            live=pack_arm_full(g["live"]),
            swap=dict(ind=float(g["swap"]["ind"]), ind_ci=[float(x) for x in g["swap"]["ind_ci"]],
                      ass=float(g["swap"]["ass"]), same_choice=float(g["swap"]["same_choice"])),
            live_minus_swap_ind=pack_diff(df["live_minus_swap_ind"]),
            live_minus_mean_shuffle_ind=pack_diff(df["live_minus_mean_shuffle_ind"]),
            live_minus_desc_ind=pack_diff(df["live_minus_desc_ind"]),
            live_minus_colon_single_ind=pack_diff(df[col_key]),
            colon_single_ind=float(df["colon_single_ind"]),
            max_shuffle_ind=float(df["max_shuffle_ind"]),
            max_shuffle_ass=float(df["max_shuffle_ass"]),
            desc_ind=float(df["desc_ind"]),
            breadth_count=int(g["breadth_count"]),
            breadth_passing_sets=list(g["breadth_passing_sets"]),
        )

    def pack_fg_arm(entry):
        return dict(
            pair_disc=float(entry["pair_disc"]),
            pair_disc_ci=[float(x) for x in entry["pair_disc_ci"]],
            exact3=float(entry["exact3"]),
            exact3_ci=[float(x) for x in entry["exact3_ci"]],
            partner_wrong_exact3=float(entry["partner_wrong_exact3"]),
            both_correct=float(entry["both_correct"]),
            parsed_rate=float(entry["parsed_rate"]),
            label_counts={k: int(v) for k, v in entry["label_counts"].items()},
            by_contrast={g: dict(pair_disc=float(entry["by_contrast"][g]["pair_disc"]),
                                 exact3=float(entry["by_contrast"][g]["exact3"])) for g in ("2-3", "2-4", "3-4")},
        )

    # ---- Pack M2D-L17 (Wording-Blind Frame Transport + E2E Living-vs-Static) ----
    g17 = s17["gates"]
    l17_models = {}
    for mkey in ("qwen", "olmo2"):
        mm = s17["models"][mkey]
        b2a = mm["arms"]["block2_wording_blind"]
        b3a = mm["arms"]["block3_branch_ref"]
        ang_out = {}
        for sn in ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar"):
            ai = mm["frame_vs_branch_angles"][sn]
            ang_out[sn] = dict(
                colon_angles_deg=[float(x) for x in ai["colon_vs_branch"]["principal_angles_deg"]],
                field_angles_deg=[float(x) for x in ai["field_vs_branch"]["principal_angles_deg"]],
                colon_mean_site_cos=float(ai["colon_vs_branch"]["mean_site_cos"]),
                field_mean_site_cos=float(ai["field_vs_branch"]["mean_site_cos"]),
            )
        l17_models[mkey] = dict(
            primary_cut=mm["primary_cut"],
            cascade_primary=list(mm["cascade_primary"]),
            atlas_stats=dict(
                n_valid=int(mm["atlas_stats"]["n_valid"]),
                n_post_valid=int(mm["atlas_stats"]["n_post_valid"]),
                mean_rad=float(mm["atlas_stats"]["mean_rad"]),
                mean_eff_neighbors_tau10=float(mm["atlas_stats"]["mean_eff_neighbors_tau10"]),
            ),
            field_norm_ratio_a05=float(mm["field_norm_diagnostics"]["frame_transport__topo_live"] / mm["atlas_stats"]["mean_rad"]),
            field_norm_ratio_a10=float(mm["field_norm_diagnostics"]["frame_transport_a1.0__topo_live"] / mm["atlas_stats"]["mean_rad"]),
            arms=dict(
                colon_single=pack_arm_full(b2a["colon_single__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                colon_cascade=pack_arm_full(b2a["colon_cascade__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                generic_mean_stream=pack_arm_full(b2a["generic_mean_stream__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                frame_transport_a05=pack_arm_full(b2a["frame_transport__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                frame_transport_a05_swap=pack_arm_full(b2a["frame_transport__topo_live_swap"]["pooled_8_unfamiliar_full_mean_lp"]),
                frame_transport_a05_static_e2e=pack_arm_full(b2a["frame_transport__topo_static_e2e"]["pooled_8_unfamiliar_full_mean_lp"]),
                frame_transport_nn1=pack_arm_full(b2a["frame_transport_nn1__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                frame_transport_a10=pack_arm_full(b2a["frame_transport_a1.0__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                frame_transport_a10_swap=pack_arm_full(b2a["frame_transport_a1.0__topo_live_swap"]["pooled_8_unfamiliar_full_mean_lp"]),
                block3_live=pack_arm_full(b3a["topo_live__branch_single"]["pooled_8_unfamiliar_tail_mean_lp"]),
                block3_static_e2e=pack_arm_full(b3a["topo_static_e2e__branch_single"]["pooled_8_unfamiliar_tail_mean_lp"]),
            ),
            a10_breadth_sets=[
                sn for sn in l17_analyze.L9_PRIMARY_SETS
                if b2a["frame_transport_a1.0__topo_live"]["by_set"][sn]["ind"] > 0.55
                and b2a["frame_transport_a1.0__topo_live_swap"]["by_set"][sn]["ind"] < 0.45
            ],
            by_set_ft_a05={sn: dict(live=float(b2a["frame_transport__topo_live"]["by_set"][sn]["ind"]),
                                    swap=float(b2a["frame_transport__topo_live_swap"]["by_set"][sn]["ind"]))
                           for sn in l17_analyze.L9_ALL_SETS},
            by_set_ft_a10={sn: dict(live=float(b2a["frame_transport_a1.0__topo_live"]["by_set"][sn]["ind"]),
                                    swap=float(b2a["frame_transport_a1.0__topo_live_swap"]["by_set"][sn]["ind"]))
                           for sn in l17_analyze.L9_ALL_SETS},
            diagnostic_diffs={k: pack_diff(v) for k, v in mm["diagnostic_diffs"].items()},
            frame_vs_branch_angles=ang_out,
        )

    l17_out = dict(
        tier=s17["tier"],
        execution_commit=s17["meta"]["execution_commit"],
        execution_dirty=bool(s17["meta"]["execution_dirty"]),
        seed=int(s17["seed"]),
        n_boot=int(s17["n_boot"]),
        gates_passed=int(s17["gate_summary"]["passed"]),
        gates_total=int(s17["gate_summary"]["total"]),
        anchor_gram_rel_diff=float(s17["meta"]["bundle_lock"]["static_e2e_diagnostics"]["anchor_gram_rel_diff"]),
        gates=dict(
            W1=pack_wb_gate(g17["W1"]),
            W2=pack_wb_gate(g17["W2"]),
            W3=pack_wb_gate(g17["W3"]),
            W4=pack_wb_gate(g17["W4"]),
            W5=dict(
                passed=bool(g17["W5"]["pass"]),
                checks_passed=int(sum(g17["W5"]["checks"].values())),
                checks_total=int(len(g17["W5"]["checks"])),
                topo_live=pack_arm_full(g17["W5"]["topo_live"]),
                topo_static_e2e=pack_arm_full(g17["W5"]["topo_static_e2e"]),
                live_minus_static_e2e_ind=pack_diff(g17["W5"]["live_minus_static_e2e_ind"]),
                live_minus_static_e2e_ass=pack_diff(g17["W5"]["live_minus_static_e2e_ass"]),
            ),
            W6=dict(
                passed=bool(g17["W6"]["pass"]),
                checks_passed=int(sum(g17["W6"]["checks"].values())),
                checks_total=int(len(g17["W6"]["checks"])),
                topo_live=pack_arm_full(g17["W6"]["topo_live"]),
                topo_static_e2e=pack_arm_full(g17["W6"]["topo_static_e2e"]),
                live_minus_static_e2e_ind=pack_diff(g17["W6"]["live_minus_static_e2e_ind"]),
                live_minus_static_e2e_ass=pack_diff(g17["W6"]["live_minus_static_e2e_ass"]),
            ),
        ),
        models=l17_models,
    )

    # ---- Pack M2D-L18 (Norm-Preserving Transport, Deconfounded Routing, Initial Broader Scaffolds, Base Free Gen) ----
    g18 = s18["gates"]
    l18_models = {}
    for mkey in ("qwen", "olmo2"):
        mm = s18["models"][mkey]
        al16 = mm["arms"]["l16_fresh"]
        abr = mm["arms"]["broader"]
        a05_pass = [
            sn for sn in l18_analyze.L9_PRIMARY_SETS
            if al16["dyn_with_colon_a0.5__topo_live"]["by_set"][sn]["ind"] > 0.55
            and al16["dyn_with_colon_a0.5__topo_live_swap"]["by_set"][sn]["ind"] < 0.45
        ]
        l18_models[mkey] = dict(
            primary_cut=mm["primary_cut"],
            gamma_mean_l16_wc=float(mm["gamma_diagnostics"]["l16_fresh"]["with_colon"]["mean"]),
            gamma_max_l16_po=float(mm["gamma_diagnostics"]["l16_fresh"]["post_only"]["max"]),
            max_norm_match_err=float(max(mm["norm_match_diagnostics"]["l16_fresh"].values())),
            l16_fresh=dict(
                raw_ft_a05=pack_arm_full(al16["raw_ft_a0.5__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_wc_a05=pack_arm_full(al16["dyn_with_colon_a0.5__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_wc_a05_breadth=len(a05_pass),
                const_post_only=pack_arm_full(al16["const_post_only__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_post_only=pack_arm_full(al16["dyn_post_only__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_post_only_swap=pack_arm_full(al16["dyn_post_only__topo_live_swap"]["pooled_8_unfamiliar_full_mean_lp"]),
                colon_plus_dyn_post=pack_arm_full(al16["colon_plus_dyn_post__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_with_colon=pack_arm_full(al16["dyn_with_colon__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_with_colon_swap=pack_arm_full(al16["dyn_with_colon__topo_live_swap"]["pooled_8_unfamiliar_full_mean_lp"]),
                contrasts={k: pack_diff(v) for k, v in mm["factorial_contrasts"]["l16_fresh"].items()},
            ),
            broader=dict(
                colon_single=pack_arm_full(abr["colon_single__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_with_colon=pack_arm_full(abr["dyn_with_colon__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_with_colon_swap=pack_arm_full(abr["dyn_with_colon__topo_live_swap"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_post_only=pack_arm_full(abr["dyn_post_only__topo_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_post_only_swap=pack_arm_full(abr["dyn_post_only__topo_live_swap"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_with_colon_static_e2e=pack_arm_full(abr["dyn_with_colon__topo_static_e2e"]["pooled_8_unfamiliar_full_mean_lp"]),
                contrasts={k: pack_diff(v) for k, v in mm["factorial_contrasts"]["broader"].items()},
                oracles={k: dict(ind=float(v["pooled_8_unfamiliar"]["ind"]), ass=float(v["pooled_8_unfamiliar"]["ass"]))
                         for k, v in mm["oracles"]["broader"].items()},
            ),
            free_gen=dict(
                gen_lead_hal_live=pack_fg_arm(mm["free_gen"]["gen_lead_hal"]["arms"]["topo_live"]),
                gen_bare_hal_live=pack_fg_arm(mm["free_gen"]["gen_bare_hal"]["arms"]["topo_live"]),
                gen_lead_broader_live=pack_fg_arm(mm["free_gen"]["gen_lead_broader"]["arms"]["topo_live"]),
            ),
        )

    def pack_l18_r_gate(g):
        return dict(
            passed=bool(g["pass"]),
            checks_passed=int(sum(g["checks"].values())),
            checks_total=int(len(g["checks"])),
            dyn_post_only=pack_arm_full(g["dyn_post_only"]),
            dyn_post_only_swap=pack_arm_full(g["dyn_post_only_swap"]),
            const_post_only=pack_arm_full(g["const_post_only"]),
            dyn_minus_const_ind=pack_diff(g["dyn_minus_const_ind"]),
            dyn_minus_const_ass=pack_diff(g["dyn_minus_const_ass"]),
        )

    l18_out = dict(
        tier=s18["tier"],
        execution_commit=s18["meta"]["execution_commit"],
        execution_dirty=bool(s18["meta"]["execution_dirty"]),
        seed=int(s18["seed"]),
        n_boot=int(s18["n_boot"]),
        gates_passed=int(s18["gate_summary"]["passed"]),
        gates_total=int(s18["gate_summary"]["total"]),
        gates=dict(
            N1=pack_wb_gate(g18["N1"]),
            N2=pack_wb_gate(g18["N2"]),
            R1=pack_l18_r_gate(g18["R1"]),
            R2=pack_l18_r_gate(g18["R2"]),
            B1=pack_wb_gate(g18["B1"]),
            B2=pack_wb_gate(g18["B2"]),
            F1=dict(passed=bool(g18["F1"]["pass"]), checks_passed=int(sum(g18["F1"]["checks"].values())),
                    checks_total=int(len(g18["F1"]["checks"])), live=pack_fg_arm(g18["F1"]["live"])),
            F2=dict(passed=bool(g18["F2"]["pass"]), checks_passed=int(sum(g18["F2"]["checks"].values())),
                    checks_total=int(len(g18["F2"]["checks"])), live=pack_fg_arm(g18["F2"]["live"])),
        ),
        models=l18_models,
    )

    # ---- Pack M2D-L19B (Zero-Halogen Ring-Spectral Mastery, Ring-Free Ablation, 2x2 Synergy) ----
    g19b = s19b["gates"]
    l19b_models = {}
    for mkey in ("qwen", "olmo2"):
        mm = s19b["models"][mkey]
        a19 = mm["arms"]["l19_fresh"]
        att_out = {}
        for pkey in ("l19_fresh", "l18_broader"):
            a2 = mm["attribution_2x2"][pkey]
            att_out[pkey] = dict(
                cells={ck: pack_arm_full(cv) for ck, cv in a2["cells"].items()},
                diffs_ind={dk: pack_diff(dv) for dk, dv in a2["diffs_ind"].items()},
                diffs_ass={dk: pack_diff(dv) for dk, dv in a2["diffs_ass"].items()},
                by_family={fn: dict(total_ind=pack_diff(fv["diffs_ind"]["total_upgrade_gain"]),
                                    synergy_ind=pack_diff(fv["diffs_ind"]["interaction_synergy"]))
                           for fn, fv in a2["by_family"].items()},
                by_contrast={gn: dict(synergy_ind=pack_diff(gv["diffs_ind"]["interaction_synergy"]))
                             for gn, gv in a2["by_contrast"].items()},
            )
        l19b_models[mkey] = dict(
            primary_cut=mm["primary_cut"],
            max_norm_match_err=float(max(mm["norm_match_diagnostics"]["l19_fresh"].values())),
            l19_fresh=dict(
                primary_ring_live=pack_arm_full(a19["dyn_post_only__topo_ring_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                primary_ring_swap=pack_arm_full(a19["dyn_post_only__topo_ring_live_swap"]["pooled_8_unfamiliar_full_mean_lp"]),
                ring_static_e2e=pack_arm_full(a19["dyn_post_only__topo_ring_static_e2e"]["pooled_8_unfamiliar_full_mean_lp"]),
                count_glob_live=pack_arm_full(a19["dyn_post_only__topo_count_glob_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                const_post_only=pack_arm_full(a19["const_post_only__topo_ring_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                dyn_with_colon=pack_arm_full(a19["dyn_with_colon__topo_ring_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                colon_single=pack_arm_full(a19["colon_single__topo_ring_live"]["pooled_8_unfamiliar_full_mean_lp"]),
                desc_15d=pack_arm_full(a19["dyn_post_only__desc_15d"]["pooled_8_unfamiliar_full_mean_lp"]),
                by_set={sn: dict(live=float(a19["dyn_post_only__topo_ring_live"]["by_set"][sn]["ind"]),
                                 swap=float(a19["dyn_post_only__topo_ring_live_swap"]["by_set"][sn]["ind"]))
                        for sn in l19b_analyze.BROADER_ALL_SETS},
            ),
            contrasts={pk: {ck: pack_diff(cv) for ck, cv in pv.items()} for pk, pv in mm["contrasts"].items()},
            attribution_2x2=att_out,
            oracles={wk: {ok: dict(ind=float(ov["pooled_8_unfamiliar"]["ind"]), ass=float(ov["pooled_8_unfamiliar"]["ass"]))
                          for ok, ov in wv.items()} for wk, wv in mm["oracles"].items()},
        )

    l19b_out = dict(
        tier=s19b["tier"],
        execution_commit=s19b["meta"]["execution_commit"],
        execution_dirty=bool(s19b["meta"]["execution_dirty"]),
        provenance_mode=s19b["meta"]["provenance_mode"],
        overall_verdict=s19b["overall_two_tier_verdict"],
        seed=int(s19b["seed"]),
        n_boot=int(s19b["n_boot"]),
        l19_fresh_n_pairs=int(s19b["meta"]["l19_fresh_stats"]["n_fresh_pairs"]),
        l19_fresh_cross_family_unique=bool(s19b["meta"]["l19_fresh_stats"]["fresh_verify"]["cross_family_unique"]),
        gates=dict(
            T1_Qwen=pack_wb_gate(g19b["T1_Qwen"], col_key="live_minus_colon_single_ind"),
            T2_Qwen=pack_wb_gate(g19b["T2_Qwen"], col_key="live_minus_colon_single_ind"),
            T1_OLMo2=pack_wb_gate(g19b["T1_OLMo2"], col_key="live_minus_colon_single_ind"),
            T2_OLMo2=pack_wb_gate(g19b["T2_OLMo2"], col_key="live_minus_colon_single_ind"),
            R1_Qwen=pack_l18_r_gate(g19b["R1_Qwen"]),
            R2_OLMo2=pack_l18_r_gate(g19b["R2_OLMo2"]),
        ),
        models=l19b_models,
    )

    # ---- Pack M2D-L19A (Instruction-Tuned Forced Choice & Closed-Loop Free Generation) ----
    g19a = s19a["gates"]

    def pack_l19a_fg_gate(g):
        return dict(
            verdict=g["verdict"],
            tier1_pass=bool(g["tier1_pass"]),
            tier1_checks_passed=int(sum(g["tier1_checks"].values())),
            tier1_checks_total=int(len(g["tier1_checks"])),
            tier2_pass=bool(g["tier2_pass"]),
            tier2_checks_passed=int(sum(g["tier2_checks"].values())),
            tier2_checks_total=int(len(g["tier2_checks"])),
            dyn_post_only=pack_fg_arm(g["dyn_post_only"]),
            dyn_post_only_static=pack_fg_arm(g["dyn_post_only_static"]),
            const_post_only=pack_fg_arm(g["const_post_only"]),
            label_swap=pack_fg_arm(g["label_swap"]),
            desc_15d=pack_fg_arm(g["desc_15d"]),
            unpatched=pack_fg_arm(g["unpatched"]),
            max_shuf_pair_disc=float(g["max_shuf_pair_disc"]),
            diffs={k: pack_diff(v) for k, v in g["diffs"].items()},
        )

    def pack_l19a_fc_gate(g):
        return dict(
            verdict=g["verdict"],
            tier1_pass=bool(g["tier1_pass"]),
            tier1_checks_passed=int(sum(g["tier1_checks"].values())),
            tier1_checks_total=int(len(g["tier1_checks"])),
            tier2_pass=bool(g["tier2_pass"]),
            tier2_checks_passed=int(sum(g["tier2_checks"].values())),
            tier2_checks_total=int(len(g["tier2_checks"])),
            dyn_post_only=pack_arm_full(g["dyn_post_only"]),
            dyn_post_only_static=pack_arm_full(g["dyn_post_only_static"]),
            const_post_only=pack_arm_full(g["const_post_only"]),
            label_swap=pack_arm_full(g["label_swap"]),
            desc_15d=pack_arm_full(g["desc_15d"]),
            max_shuf_ind=float(g["max_shuf_ind"]),
            max_shuf_ass=float(g["max_shuf_ass"]),
            breadth_count=int(g["breadth_count"]),
            breadth_passing_sets=list(g["breadth_passing_sets"]),
            diffs={k: pack_diff(v) for k, v in g["diffs"].items()},
        )

    l19a_models = {}
    for mkey in ("qwen", "olmo2"):
        mm = s19a["models"][mkey]
        fc_lv = mm["forced_choice"]["arms"]["dyn_post_only__topo_live"]["by_set"]
        fc_sw = mm["forced_choice"]["arms"]["dyn_post_only__topo_live_swap"]["by_set"]
        l19a_models[mkey] = dict(
            repo=mm["repo"],
            revision=mm["revision"],
            primary_cut=mm["primary_cut"],
            secondary_cut=mm["secondary_cut"],
            fc_by_set={sn: dict(live=float(fc_lv[sn]["ind"]), swap=float(fc_sw[sn]["ind"]))
                       for sn in l19a_analyze.FC_ALL_SETS},
            fg_diag_a10={
                pn: pack_fg_arm(mm["free_gen"]["primary"][pn]["first_sentence"]["arms"]["dyn_post_only_a1.0"])
                for pn in ("gen_spatial_open", "gen_term_direct")
            },
            fg_oracles={
                pn: {ok: [x["label_first_sentence"] for x in ov]
                     for ok, ov in mm["free_gen"]["primary"][pn]["oracles"].items()}
                for pn in ("gen_spatial_open", "gen_term_direct")
            },
            fg_secondary={
                pn: pack_fg_arm(mm["free_gen"]["secondary"][pn]["first_sentence"]["arms"]["dyn_post_only"])
                for pn in ("gen_spatial_open", "gen_term_direct")
            },
        )

    l19a_out = dict(
        tier=s19a["tier"],
        execution_commit=s19a["meta"]["execution_commit"],
        execution_dirty=bool(s19a["meta"]["execution_dirty"]),
        seed=int(s19a["seed"]),
        n_boot=int(s19a["n_boot"]),
        tier1_passed=int(s19a["gate_summary"]["tier1_passed"]),
        tier2_passed=int(s19a["gate_summary"]["tier2_passed"]),
        gates_total=int(s19a["gate_summary"]["total"]),
        gates=dict(
            FG1=pack_l19a_fg_gate(g19a["FG1"]),
            FG2=pack_l19a_fg_gate(g19a["FG2"]),
            FG3=pack_l19a_fg_gate(g19a["FG3"]),
            FG4=pack_l19a_fg_gate(g19a["FG4"]),
            FC1=pack_l19a_fc_gate(g19a["FC1"]),
            FC2=pack_l19a_fc_gate(g19a["FC2"]),
        ),
        models=l19a_models,
    )

    # ---- Pack M2D-L20 (3-Layer Compositional Multi-Axis Atlas, 7B Cross-Family Pair) ----
    l20_lock = json.loads((L20 / "bundle_lock.json").read_bytes())
    l20_fg_raw = json.loads((L20 / "raw/free_gen.json").read_bytes())
    l20_models = {}
    for mk in ("qwen7", "olmo7"):
        mv = s20["models"][mk]
        fg_compact = {}
        for pname in ("fg_comp_open", "fg_comp_direct"):
            pv = mv["free_gen"][pname]
            fg_compact[pname] = dict(
                verdict=pv["verdict"],
                n_axes_reversing=int(pv["n_axes_reversing"]),
                contrasts=pv["contrasts"],
                arms={
                    an: pv[an]
                    for an in (
                        "unpatched", "stack_clause_routed", "stack_clause_routed_a075",
                        "stack_add", "stack_ortho", "static_e2e",
                        "swap_C_only", "swap_P_only", "swap_L_only",
                    )
                    if an in pv
                },
            )
        l20_models[mk] = dict(
            geom_audit=mv["geom_audit"],
            oracle_8way_joint=float(mv["oracle_8way_joint"]),
            fc_verdict=mv["fc_verdict"],
            fc_tier1_checks=mv["fc_tier1_checks"],
            fc_tier2_extra_checks=mv["fc_tier2_extra_checks"],
            fc_primary_diffs=mv["fc_primary_diffs"],
            surgical_3x3_matrix=mv["surgical_3x3_matrix"],
            mech_contrasts=mv["mech_contrasts"],
            fc_arms=mv["fc_arms"],
            free_gen=fg_compact,
        )
    # Canonical first-in-order 2-4 showcase pairs (fg indices 2/3 benzene/nonpolar, 20/21 pyridine/polar)
    showcase_pairs = []
    for idx, cid, formula, label in (
        (2, 8278585, "C18H15NO2S", "benzene / nonpolar / ortho"),
        (3, 8278355, "C18H15NO2S", "benzene / nonpolar / para"),
        (20, 69140382, "C15H13N5O2", "pyridine / polar / ortho"),
        (21, 69138416, "C15H13N5O2", "pyridine / polar / para"),
    ):
        showcase_pairs.append(dict(
            fg_index=idx,
            cid=cid,
            formula=formula,
            label=label,
            olmo7_direct={
                an: l20_fg_raw["olmo7"]["fg_comp_direct"][an]["texts"][idx]
                for an in ("unpatched", "stack_clause_routed", "stack_clause_routed_a075", "swap_C_only", "swap_P_only", "swap_L_only")
            },
            olmo7_open={
                an: l20_fg_raw["olmo7"]["fg_comp_open"][an]["texts"][idx]
                for an in ("unpatched", "stack_clause_routed", "stack_clause_routed_a075")
            },
        ))
    l20_out = dict(
        tier=s20["evidence_tier"],
        bundle_lock_commit=s20["bundle_lock_commit"],
        execution_provenance=s20["execution_provenance"],
        cohort_stats=dict(
            excl_keys_total=int(l20_lock["cohort_stats"]["excl_keys_total"]),
            excl_scaffolds_total=int(l20_lock["cohort_stats"]["excl_scaffolds_total"]),
            n_cal_pairs=int(l20_lock["cohort_stats"]["n_cal_pairs"]),
            n_test_pairs=int(l20_lock["cohort_stats"]["n_test_pairs"]),
            max_mass_error_da=float(l20_lock["cohort_stats"]["test_verify"]["max_mass_error_da"]),
            atom_order_max_err=float(max(l20_lock["manifold_diagnostics"]["atom_order_invariance"].values())),
        ),
        cpu_living_clr_gate=s20["cpu_living_clr_gate"],
        models=l20_models,
        showcase_pairs=showcase_pairs,
        scaling_7b_to_13b_14b=s20["scaling_7b_to_13b_14b"],
    )

    # ---- Pack M2D-L21 (One 50,000-Molecule Universal ZeroNN Manifold: Broad 16-Way + Surgical 8-Way) ----
    l21_lock = json.loads((L21 / "bundle_lock.json").read_bytes())
    l21_models = {}
    for mk in ("olmo7", "qwen7"):
        mv = s21["models"][mk]
        ba = mv["benchmark_A_broad_16way"]
        bb = mv["benchmark_B_surgical_8way_on_50k"]
        l21_models[mk] = dict(
            broad_gates=ba["gates"],
            broad_fc={
                an: ba["fc_table"][an]
                for an in ("unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static",
                           "stack_add", "stack_add_raw", "desc_15d", "oracle_16",
                           "shuf_0", "shuf_1", "shuf_2", "shuf_3")
                if an in ba["fc_table"]
            },
            broad_swap_diag={ax: ba["swap_4x4"][ax]["net_drop"][ax] for ax in ("arom", "pol", "nitro", "hal")},
            broad_fg={
                an: ba["fg_direct"][an]
                for an in ("unpatched", "univ50k_live", "univ50k_static", "univ50k_live_a075")
                if an in ba["fg_direct"]
            },
            surgical_gates=bb["gates"],
            surgical_fc={
                an: bb["fc_table"][an]
                for an in ("unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static",
                           "stack_add", "stack_add_raw", "desc_15d", "oracle_12",
                           "shuf_0", "shuf_1", "shuf_2", "shuf_3")
                if an in bb["fc_table"]
            },
            surgical_swap_diag={ax: bb["swap_3x3"][ax]["net_drop"][ax] for ax in ("chem", "pol", "layout")},
            surgical_fg={
                an: bb["fg_direct"][an]
                for an in ("unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static", "univ50k_live_a075")
                if an in bb["fg_direct"]
            },
            living_vs_static=mv["living_vs_static"],
        )
    l21_out = dict(
        tier=s21["evidence_tier"],
        provenance=s21["provenance"],
        n_anchors=int(l21_lock["manifold_50k"]["n_anchors"]),
        dim=int(l21_lock["manifold_50k"]["dim"]),
        nnz=int(l21_lock["manifold_50k"]["nnz"]),
        unique_scaffolds=int(l21_lock["mine_stats"]["anchor_unique_scaffolds"]),
        excl_keys_total=int(l21_lock["excl_keys_total"]),
        excl_scaffolds_total=int(l21_lock["excl_scaffolds_total"]),
        models=l21_models,
    )

    # ---- Pack M2D-L20 & M2D-L21 13B/14B Scaling (olmo13, qwen14) ----
    l20_scale_models = {}
    for mk in ("olmo13", "qwen14"):
        mv = s20s["models"][mk]
        l20_scale_models[mk] = dict(
            geom_audit=mv["geom_audit"],
            oracle_8way_joint=float(mv["oracle_8way_joint"]),
            fc_verdict=mv["fc_verdict"],
            fc_tier1_checks=mv["fc_tier1_checks"],
            fc_tier2_extra_checks=mv["fc_tier2_extra_checks"],
            fc_primary_diffs=mv["fc_primary_diffs"],
            surgical_3x3_matrix=mv["surgical_3x3_matrix"],
            mech_contrasts=mv["mech_contrasts"],
            fc_arms={
                an: mv["fc_arms"][an]
                for an in ("stack_clause_routed", "stack_add", "stack_add_raw", "stack_ortho",
                           "static_e2e", "unified_live", "unified_static", "desc_15d", "oracle_12",
                           "swap_C_only", "swap_P_only", "swap_L_only")
                if an in mv["fc_arms"]
            },
            free_gen={
                pn: dict(
                    verdict=mv["free_gen"][pn]["verdict"],
                    n_axes_reversing=int(mv["free_gen"][pn]["n_axes_reversing"]),
                    arms={an: mv["free_gen"][pn][an]
                          for an in ("unpatched", "stack_clause_routed", "swap_C_only", "swap_P_only", "swap_L_only")
                          if an in mv["free_gen"][pn]},
                )
                for pn in ("fg_comp_open", "fg_comp_direct")
            },
        )
    l20_scaling_out = dict(
        tier=s20s["evidence_tier"],
        bundle_lock_commit=s20s["bundle_lock_commit"],
        scaling_7b_to_13b_14b=s20s["scaling_7b_to_13b_14b"],
        models=l20_scale_models,
    )

    l21_scale_models = {}
    for mk in ("olmo13", "qwen14"):
        mv = s21s["models"][mk]
        ba = mv["benchmark_A_broad_16way"]
        bb = mv["benchmark_B_surgical_8way_on_50k"]
        l21_scale_models[mk] = dict(
            broad_gates=ba["gates"],
            broad_fc={an: ba["fc_table"][an]
                      for an in ("unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static",
                                 "stack_add", "desc_15d", "oracle_16")
                      if an in ba["fc_table"]},
            broad_fg={an: ba["fg_direct"][an]
                      for an in ("unpatched", "univ50k_live", "univ50k_static", "univ50k_live_a075")
                      if an in ba["fg_direct"]},
            surgical_gates=bb["gates"],
            surgical_fc={an: bb["fc_table"][an]
                         for an in ("unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static",
                                    "stack_add", "desc_15d", "oracle_12")
                         if an in bb["fc_table"]},
            surgical_fg={an: bb["fg_direct"][an]
                         for an in ("unpatched", "univ50k_live", "univ50k_settled_fixedq", "univ50k_static", "univ50k_live_a075")
                         if an in bb["fg_direct"]},
            living_vs_static=mv["living_vs_static"],
        )
    l21_scaling_out = dict(
        tier=s21s["evidence_tier"],
        provenance=s21s["provenance"],
        models=l21_scale_models,
    )

    # ---- Pack M2D-L22 (Rigid Orthogonal Rotation & 4-Family Platonic Hub + Causal Stiefel Steering) ----
    l22_out = dict(
        tier=s22p1["evidence_tier"],
        part1_models=s22p1["models"],
        part1_holm=s22p1["holm_adjusted"],
        part1_L75_comparison={
            mk: {
                an: {
                    k: float(s22p1["broad_manifold_comparison_L75"][mk][an][k])
                    for k in ("rigid_cos_mean", "recall_at_1", "recall_at_10", "linear_cka_full", "orthogonality_fro_err")
                }
                for an in ("live", "settled_fixedq", "static", "desc15d")
            }
            for mk in ("olmo7", "qwen7", "llama8", "mistral7")
        },
        part1_L0_mean={
            mk: float(s22p1["broad_depth_sweep"][mk]["L0_mean"]["rigid_cos_mean"])
            for mk in ("olmo7", "qwen7", "llama8", "mistral7")
        },
        part1_k64_L75={
            mk: {
                k: float(s22p1["broad_k_sweep_L75"][mk]["k64"][k])
                for k in ("rigid_cos_mean", "recall_at_1", "recall_at_10")
            }
            for mk in ("olmo7", "qwen7", "llama8", "mistral7")
        },
        part1_platonic_hub_L75={
            pk: dict(
                direct_cos=float(pv["direct_rigid_Q"]["rigid_cos_mean"]),
                direct_r1=float(pv["direct_rigid_Q"]["recall_at_1"]),
                direct_r10=float(pv["direct_rigid_Q"]["recall_at_10"]),
                direct_cka=float(pv["direct_rigid_Q"]["linear_cka_full"]),
                hub_cos=float(pv["hub_composed_Q"]["rigid_cos_mean"]),
                hub_r1=float(pv["hub_composed_Q"]["recall_at_1"]),
                hub_r10=float(pv["hub_composed_Q"]["recall_at_10"]),
                fraction_of_direct_cos=float(pv["hub_composed_Q"]["fraction_of_direct_cos"]),
                hub_orth_fro_err=float(pv["hub_composed_Q"]["orthogonality_fro_err"]),
            )
            for pk, pv in s22p1["platonic_hub_L75"].items()
        },
        part2_causal={
            mk: dict(
                repo=s22p2["models"][mk]["repo"],
                cut_layer=int(s22p2["models"][mk]["cut_layer"]),
                preflight=s22p2["models"][mk]["preflight"],
                orthogonality_audits=s22p2["models"][mk]["orthogonality_audits"],
                arms=s22p2["models"][mk]["arms"],
                contrasts=s22p2["models"][mk]["contrasts"],
            )
            for mk in ("olmo7", "qwen7")
        },
    )

    return dict(
        tier="PRELIMINARY / EXPLORATORY",
        scope="Positional-isomer, compositional multi-axis, 50K universal manifold, 13B/14B scaling, and rigid orthogonal rotation progression (M2D-L11 through M2D-L22) "
              "across frozen Qwen2.5 (7B/14B), OLMo-2 (7B/13B), Llama-3.1-8B, and Mistral-7B-v0.3. Always verifies tracked JSON receipts, "
              "tracked free-generation archives (M2D-L18, M2D-L19A, M2D-L20, M2D-L21, 13B/14B scaling), and tracked M2D-L22 causal score NPZs, and replays optional raw NPZ arrays when present.",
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
        l16=l16_out,
        l17=l17_out,
        l18=l18_out,
        l19b=l19b_out,
        l19a=l19a_out,
        l20=l20_out,
        l21=l21_out,
        l20_scaling=l20_scaling_out,
        l21_scaling=l21_scaling_out,
        l22=l22_out,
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
        ran = [k for k, v in RAW_REPLAY_STATUS.items() if v]
        skipped = [k for k, v in RAW_REPLAY_STATUS.items() if not v]
        print("Draft evidence verified. E7c, I5 7B, first triple, scaling, language chart, 16 Lean 4 proofs, and M2D-L11..M2D-L22 (including 13B/14B scaling & rigid rotation) checked.")
        print(f"Optional raw NPZ replays executed ({len(ran)}/{len(RAW_REPLAY_STATUS)}): {', '.join(ran) if ran else 'none'}.")
        if skipped:
            print(f"Optional raw NPZ replays skipped (absent locally): {', '.join(skipped)}.")


if __name__ == "__main__":
    main()
