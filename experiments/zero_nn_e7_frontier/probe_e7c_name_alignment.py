"""Development only. Can 2D geometry resolve a same-class swap of two drug names?"""

from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.special import i0e, i1e

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from zero_nn.coherence_capital import insert_online_coherence_capital as insert
from zero_nn.coherence_capital import solve_coherence_capital_lohe
from zero_nn.procrustes import fit_rigid_procrustes

DIM = 128
CHART = 32
SEED = 42
KNN = 25


def query_edges(initial, bath, steps):
    """Update only query-to-anchor edges, re-solving each row at each time step."""
    k = initial.copy()
    for _ in range(steps):
        c = insert(k, bath) @ bath.Z_anchors.T
        # Scalar aligned U(1) CLR with eta=1, r=25 and a unit time horizon.
        k += (c * i1e(k) / i0e(k) - 2 * k / KNN) / steps
    if not np.isfinite(k).all() or np.any(k < 0) or np.any((initial > 0) != (k > 0)):
        raise ValueError("Invalid edge update")
    return k


def assignment_rows(scores, validation):
    """Matched minus swapped similarity. Equal class-only predictions tie exactly."""
    rows = []
    for i, j in combinations(range(len(validation)), 2):
        a, b = validation[i], validation[j]
        if a["object"] != b["object"] or a["ik14"] == b["ik14"]:
            continue
        margins = {}
        for name, s in scores.items():
            diff = (s[i, i] - s[j, i]) - (s[i, j] - s[j, j])
            margins[name] = float(diff)
        rows.append({"ids": [a["id"], b["id"]], "class": a["object"],
                     "both_stem_free": not (a["has_inn_stem_v2"] or b["has_inn_stem_v2"]),
                     "margins": margins})
    return rows


def summarize(rows):
    """Give each class equal weight. Shared molecules make the pair rows dependent."""
    groups = sorted({r["class"] for r in rows})
    out = {}
    for arm in rows[0]["margins"]:
        by_class = {}
        for label in groups:
            d = np.array([r["margins"][arm] for r in rows if r["class"] == label])
            by_class[label] = float(np.mean((d > 0) + 0.5 * (d == 0)))
        out[arm] = {"macro": float(np.mean(list(by_class.values()))), "by_class": by_class}
    return out


def probe():
    from experiments.zero_nn_e7_frontier import build_e7_frozen_artifacts as e7
    from experiments.zero_nn_e7_frontier.eval_e7_frontier_gpu import LOCKED_SHA256

    source = (HERE / "cache/e7c_molecules_dataset.json").read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != LOCKED_SHA256["e7c_dataset"]:
        raise ValueError("E7c dataset lock mismatch")
    data = json.loads(source)
    n = data["n_train"]
    items = data["items"][:n + data["n_val"]]
    train, val = items[:n], items[n:]
    if ([r["split"] for r in items] != ["train"] * n + ["val"] * data["n_val"]
            or {r["ik14"] for r in train} & {r["ik14"] for r in val}):
        raise ValueError("Invalid development split")

    # Only SMILES enters the molecular representation. All statistics fit on train.
    phys = [e7.compute_rdkit_physics(r["smiles"]) for r in items]
    kt, cross, _, _ = e7.build_mol_coupling_blocks_sym_loo(phys, n, knn_k=KNN)
    # The target describes spelling via training-name neighbours, never LLM states.
    grams = [e7.s0.tokenize_subject_name_ngrams(r["subject"]) for r in items]
    _, names, _ = e7.bv4.build_train_only_blocks_sym_loo(grams, n, max_df_frac=0.5, knn_k=KNN)
    if np.any(np.diag(cross[:n])) or np.any(np.diag(names[:n])):
        raise ValueError("Unexpected self-edge")

    def aligned(z):
        chart = fit_rigid_procrustes(z[:n], names[:n], d_proj=CHART)
        return chart.transform_source(z[n:]) @ chart.project_target(names[n:]).T

    lohe, _ = e7.bv4.inductive_lohe_ncm_sym_loo(kt, cross, D=DIM, gamma_nem=10, seed=SEED)
    nys = e7.bv4.inductive_nystrom_sym_loo(kt, cross, D=DIM, diffusion_t=0.5)
    scores = {"input_profile": aligned(cross), "lohe_g10": aligned(lohe), "nystrom": aligned(nys)}

    # One common chart for all Capital arms. Training anchors and fits never move.
    _, bath = solve_coherence_capital_lohe(kt, dim=DIM, p=0.5, seed=SEED)
    chart = fit_rigid_procrustes(insert(cross[:n], bath), names[:n], d_proj=CHART)
    target = chart.project_target(names[n:])
    initial = cross[n:]
    live = query_edges(initial, bath, 8)
    finer = query_edges(initial, bath, 16)
    gain = np.linalg.norm(live, axis=1) / np.linalg.norm(initial, axis=1)
    # Positive fixed-alignment equilibrium at c=1, on the same edge support.
    k_star = brentq(lambda x: i1e(x) / i0e(x) - 2 * x / KNN, 1e-6, KNN / 2)
    for arm, k in {"capital_fixed": initial, "fixed_supercritical": (initial > 0) * k_star,
                   "gain_only": initial * gain[:, None], "clr_8": live, "clr_16": finer}.items():
        scores[arm] = chart.transform_source(insert(k, bath)) @ target.T

    # Give the oracle the true class, with one common name prediction per class.
    y = chart.project_target(names[:n])
    centroids = {c: y[[r["object"] == c for r in train]].mean(axis=0)
                 for c in sorted({r["object"] for r in train})}
    scores["class_only"] = np.stack([centroids[r["object"]] for r in val]) @ target.T
    rows = assignment_rows(scores, val)
    return {
        "tier": "PRELIMINARY / EXPLORATORY", "endpoint": "within-class structure-to-name assignment",
        "dataset_sha256": digest, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "rdkit": e7.rdkit.__version__},
        "config": {"seed": SEED, "k": KNN, "dim": DIM, "projection": CHART, "p": bath.p,
                   "train_ids": [r["id"] for r in train], "val_ids": [r["id"] for r in val]},
        "diagnostics": {"relative_edge_motion": float(np.linalg.norm(live - initial) / np.linalg.norm(initial)),
                        "relative_refinement_gap": float(np.linalg.norm(finer - live) / np.linalg.norm(live)),
                        "capital_stop": bath.stop_reason, "fixed_k": k_star},
        "summary": summarize(rows), "pairs": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new JSON file for all validation pair margins")
    args = parser.parse_args()
    result = probe()
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(encoded)
    print("PRELIMINARY / EXPLORATORY · validation only · name-confounding diagnostic")
    print(len(result["pairs"]), "dependent pairs across", len(result["summary"]["clr_8"]["by_class"]), "classes")
    print(result["diagnostics"])
    for name, arm in result["summary"].items():
        print(f"{name:22s} {arm['macro']:.4f}")
