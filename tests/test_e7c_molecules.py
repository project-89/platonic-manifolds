"""Regression tests for the development-only chemistry probe, without RDKit or a GPU."""

import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.zero_nn_e7_frontier import probe_e7c_name_alignment as probe
from zero_nn.coherence_capital import solve_coherence_capital_lohe


def test_development_receipt_uses_all_and_only_eligible_validation_pairs():
    receipt = json.loads((ROOT / "results/e7c_name_alignment_dev.json").read_text())
    assert hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest() == receipt["script_sha256"]
    raw = (probe.HERE / "cache/e7c_molecules_dataset.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == receipt["dataset_sha256"]
    records = json.loads(raw)["items"]
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"]
    assert [r["id"] for r in train] == receipt["config"]["train_ids"]
    assert [r["id"] for r in val] == receipt["config"]["val_ids"]
    expected = [(a["id"], b["id"], a["object"]) for a, b in combinations(val, 2)
                if a["object"] == b["object"] and a["ik14"] != b["ik14"]]
    rows = receipt["pairs"]
    assert [(r["ids"][0], r["ids"][1], r["class"]) for r in rows] == expected
    assert all(np.isfinite(list(r["margins"].values())).all() for r in rows)
    assert all(r["margins"]["class_only"] == 0 for r in rows)
    assert probe.summarize(rows) == receipt["summary"]


def test_pair_score_flips_under_target_swap_and_cancels_class_shift():
    val = [dict(id=i, ik14=str(i), object="shared", has_inn_stem_v2=False) for i in range(2)]
    s = np.eye(2)
    scores = {"correct": s, "swapped": s[:, ::-1], "shift": s + np.array([4.0, 2.0])}
    row, = probe.assignment_rows(scores, val)
    assert row["margins"] == {"correct": 2, "swapped": -2, "shift": 2}


def test_live_edges_move_without_cross_query_or_anchor_drift():
    rng = np.random.default_rng(17)
    w = rng.random((32, 32))
    _, bath = solve_coherence_capital_lohe((w + w.T) / 2, dim=8, p=0.5, steps=20)
    initial = rng.random((3, 32)) / 25
    initial[:, :7] = 0
    original, anchors = initial.copy(), bath.Z_anchors.copy()
    live = probe.query_edges(initial, bath, 8)
    assert np.linalg.norm(live - initial) > 0
    assert np.array_equal(initial, original)
    assert np.array_equal(bath.Z_anchors, anchors)
    assert np.array_equal(live > 0, initial > 0)
    np.testing.assert_allclose(probe.query_edges(initial[1:2], bath, 8), live[1:2], atol=1e-12)
    np.testing.assert_allclose(probe.query_edges(initial[::-1], bath, 8), live[::-1], atol=1e-12)
