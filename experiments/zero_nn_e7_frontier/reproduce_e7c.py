"""Replay archived E7c scores on CPU. Optionally rebuild 2D inputs from ChEMBL."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "cache"
RESULTS = HERE / "v1_1_results"
E6 = HERE.parent / "zero_nn_platonic_plm" / "cache"

sys.path.insert(0, str(HERE.parent / "platonic_centroid_causal"))
import run_platonic_centroid_causal as study
import eval_e7_frontier_gpu as e7

INPUTS = {
    "e6_dataset": E6 / "v4_unified_dataset.json",
    "e6_manifolds": E6 / "zero_nn_manifolds_v4_frozen.npz",
    "e7a_dataset": CACHE / "e7a_multi_attr_dataset.json",
    "e7a_quantizers": CACHE / "e7a_single_attr_quantizers.npz",
    "e7c_dataset": CACHE / "e7c_molecules_dataset.json",
    "e7c_manifolds": CACHE / "e7c_molecules_manifolds_frozen.npz",
}


def check(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(f"E7c verification failed: {label}")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_archive() -> dict:
    for entry in (HERE / "E7c.sha256").read_text().splitlines():
        digest, path = entry.split("  ", 1)
        check(e7.sha256_file(ROOT / path) == digest, path)
    locked = {k: e7.sha256_file(path) for k, path in INPUTS.items()}
    check(locked == e7.LOCKED_SHA256, "six original input locks")
    signature = {"locked_sha256": locked, "harness_sha256": e7.sha256_file(Path(e7.__file__))}
    run = read(RESULTS / "e7_frontier_gpu_results.json")
    check(run["smoke_test"] is False and run["cache_sig"] == signature, "full run")
    check(run["provenance_e6"] == read(E6 / "v4_frozen_provenance.json"), "E6 provenance")
    check(run["provenance_e7"] == read(CACHE / "e7_frozen_provenance.json"), "E7 provenance")

    data = read(INPUTS["e7c_dataset"])
    items = data["items"]
    counts = run["provenance_e7"]["e7c"]["counts"]
    splits = ["train", "val", "test"]
    labels = [s for s in splits for _ in range(counts["n_" + s])]
    check([row["split"] for row in items] == labels, "ordered split membership")
    check(all(data["n_" + s] == counts["n_" + s] for s in splits), "split sizes")
    check([row["id"] for row in items] == list(range(counts["N"])), "row order")
    check({row["object"] for row in items} == set(e7.PHARMA_SYNONYMS), "class vocabulary")
    for key in ("chembl_id", "ik14"):
        groups = [{row[key] for row in items if row["split"] == s} for s in splits]
        check(sum(map(len, groups)) == len(set.union(*groups)), f"{key} overlap")
    with np.load(INPUTS["e7c_manifolds"], allow_pickle=False) as arrays:
        check(len(arrays.files) == 14, "arm count")
        for name, z in arrays.items():
            check(z.shape == (len(items), 128) and np.isfinite(z).all(), name)
    return run


def replay(run: dict) -> dict:
    summary = run["e7c_summary"]
    arms = {}
    for model, layer in e7.CANON_LAYERS.items():
        result = read(RESULTS / f"e7_eval_{model}.json")
        check(result["cache_sig"] == run["cache_sig"] and result["layer"] == layer, model)
        arms[model] = result["e7c"]

    selected = {}
    for key, prefix in (("lohe", "lohe"), ("name_own", "name"),
                        ("quant_own", "quant"), ("classcent_own", "classcent")):
        candidates = [f"Z_mol_{prefix}_g{g}" for g in (4, 10, 20)]
        means = {a: round(float(np.mean([m[a]["val_acc"] for m in arms.values()])), 5)
                 for a in candidates}
        selected[key] = max(candidates, key=means.get)
        check([selected[key], means] == summary["val_selection"][key], key)

    def hits(arm: str, field: str = "hits") -> dict:
        rows = {m: np.asarray(r[arm][field], dtype=float) for m, r in arms.items()}
        for m, v in rows.items():
            check(v.shape == (summary["counts"]["n_test"],) and np.isin(v, (0, 1)).all(),
                  f"{m} {arm} {field}")
        return rows

    primary = selected["lohe"]
    a, b = hits(primary), hits(primary, "null_b_hits")
    directional = 0
    for m, scores in arms.items():
        p = study.exact_mcnemar_p(a[m], b[m])["p_two_sided"]
        check(math.isclose(p, scores[primary]["mcnemar_p_vs_null_b"], rel_tol=1e-11), m)
        directional += int(p < 0.01 and a[m].mean() > b[m].mean())
    bootstrap = e7.pair_cluster_bootstrap_diff
    h1 = bootstrap(a, b)
    h1["n_recips_dir_p01"] = directional
    h1["PASS"] = h1["ci95"][0] > 0 and h1["diff"] > 0 and directional >= 4
    check(h1 == summary["H_E7c_1"], "H-E7c.1")

    # Pair IDs and eligibility masks were not serialized. Only the all-pair
    # comparison can be bootstrapped again in the three-test family.
    tests = summary["H_E7c_2_tests"]
    names = bootstrap(a, hits(selected["name_own"]))
    check(names == tests["name_ALL"], "name_ALL")
    pvals = {k: v["p_two_sided"] for k, v in tests.items()}
    pvals["name_ALL"] = names["p_two_sided"]
    holm = study.holm_bonferroni(pvals)
    check(holm == summary["H_E7c_2_holm"], "Holm adjustment")
    passed = {k: holm[k] < 0.05 and t["ci95"][0] > 0 and t["diff"] > 0 and t["n_pairs"] > 0
              for k, t in tests.items()}
    check(passed == summary["H_E7c_2_comp_pass"] and
          all(passed.values()) == summary["H_E7c_2_PASS"], "H-E7c.2")

    diagnostics = summary["secondary_diagnostics"]
    for key, arm in {
        "primary_vs_name_MATCHED_GAMMA": primary.replace("lohe", "name"),
        "primary_vs_quant_own": selected["quant_own"],
        "primary_vs_classcent_own": selected["classcent_own"],
        "primary_vs_classcent_MATCHED_GAMMA": primary.replace("lohe", "classcent"),
        "primary_vs_oracle": "ORACLE_class_centroid",
    }.items():
        check(bootstrap(a, hits(arm)) == diagnostics[key], key)
    for key, arm in (("nystrom", "Z_mol_nystrom_t05"), ("haar", "Z_NULL_haar_random")):
        check(bootstrap(hits(arm), hits(arm, "null_b_hits")) ==
              diagnostics[f"{key}_vs_null_b"], key)
    return h1


def rebuild(output: Path, run: dict) -> None:
    import build_e7_frozen_artifacts as builder

    output.mkdir(parents=True, exist_ok=False)
    metadata = builder.build_e7c_molecules(output)
    (output / "e7c_provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for key in ("e7c_dataset", "e7c_manifolds"):
        path = output / INPUTS[key].name
        check(e7.sha256_file(path) == e7.LOCKED_SHA256[key], f"rebuilt {path.name}")
    check(metadata == run["provenance_e7"]["e7c"], "rebuilt metadata")
    print("Rebuilt both frozen inputs byte for byte from the two ChEMBL pages.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-to", type=Path, help="new output directory (requires RDKit)")
    args = parser.parse_args()
    run = check_archive()
    h1 = replay(run)
    print(f"H-E7c.1 PASS={h1['PASS']} on {h1['n_pairs']} pairs and {h1['n_recipients']} recipients "
          f"({h1['mean_a']:.2%} vs {h1['mean_b']:.2%}, {h1['n_recips_dir_p01']} directional).")
    print(f"H-E7c.2 PASS={run['e7c_summary']['H_E7c_2_PASS']}. Replayed all-pair scores. "
          "Holm uses archived stem-free and novel-scaffold p-values. No GPU inference.")
    if args.rebuild_to:
        rebuild(args.rebuild_to, run)
