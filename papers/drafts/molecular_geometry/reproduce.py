"""Replay draft tables from archived hit vectors, 7B scores and language charts.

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
PINS = {
    GRID / "receipts.sha256": "d5d8ea43ec243e3115f8e1015c328618c88ab1c7487ca0dbaa3c06bb8a91bb76",
    MATH / "receipt.json": "618c174a439c772beec5f41ac0dd94c510d45f2861a19772f979f8ffb568078f",
    E7 / "E7c.sha256": "2724c3f192e73467168a26571c89ffc5331e9837bb1c83a34ca85b0111f96c79",
    I5 / "receipts.sha256": "a5b69359105fac6c3c516cf5d47d836ea0435ef8bc15d10fb10736c44395ca6b",
    LEAN / "receipt.json": "e88f7b3c4e186b7e46a4f1c4d0998449617c6b08b9cc74c35be95d332cb22585",
}

# The original E7c script imports its GPU harness as a sibling module.
sys.path[:0] = [str(ROOT), str(E7)]
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import reproduce_e7c
from experiments.molecular_2d_replication_gpu import bridge, independent, report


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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--json", action="store_true", help="print regenerated JSON instead of comparing")
    args = cli.parse_args()
    data = dict(status="draft", receipts=inputs(), e7c=class_steering(),
                i5=seven(), bridge=language_chart(), formal=formal(), scaling=scaling(), example=first_triple())
    encoded = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.json:
        sys.stdout.write(encoded)
    elif (HERE / "evidence.json").read_bytes() != encoded.encode():
        raise SystemExit("Draft evidence differs from the recomputed tables.")
    else:
        print("Draft evidence verified. E7c, I5 7B, first triple, scaling and language chart replayed. 14B unmeasured.")


if __name__ == "__main__":
    main()
