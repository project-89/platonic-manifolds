"""CPU unit & integration tests for M2D-L15 (prefix-length & persistent-stream steering)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_prefix_ablation import analyze, prepare, run_gpu
from experiments.molecular_2d_zero_mean_steering import run_gpu as l14_gpu


def test_texts_and_forbidden_filter():
    l9_prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    payload = prepare.build_texts_payload(l9_prompts)
    assert len(payload["block1_decay"]["k_values"]) == 5
    assert payload["block1_decay"]["k_values"] == [0, 1, 3, 6, 10]
    assert len(payload["block2_format_b"]["primary_sets"]) == 8
    assert len(payload["block3_branch"]["primary_sets"]) == 8

    # Verify forbidden word detector catches all familiar labels
    for bad in ("ortho", "META", "para", "1,2-disubstituted", "1,3", "1,4"):
        try:
            prepare.verify_unfamiliar_text(f"ring at {bad} sites", "test")
        except ValueError:
            pass
        else:
            raise AssertionError(f"Forbidden token {bad!r} was not rejected")

    # Verify Block 3 stems + tails reconstruct exact Block 2 continuations
    for name in payload["block2_format_b"]["set_order"]:
        b2_c = payload["block2_format_b"]["continuations"][name]
        b3_s = payload["block3_branch"]["sets"][name]
        reconstructed = [b3_s["stem"] + t for t in b3_s["tails"]]
        assert reconstructed == b2_c, f"Mismatch on {name}"
    print("PASS: test_texts_and_forbidden_filter")


def test_qwen25_tokenizer_boundaries_if_cached():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-7B",
            revision="d149729398750b98c0af14eb82c78cfe92750796",
            local_files_only=True,
        )
    except Exception as exc:
        print(f"SKIP: test_qwen25_tokenizer_boundaries_if_cached ({exc})")
        return

    l9_prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    texts = prepare.build_texts_payload(l9_prompts)
    info = run_gpu.verify_and_build_token_specs(tok, texts)

    # Check exact K offsets for Block 1
    pp = info["block1"]["patch_pos_by_k"]
    assert pp[0] - pp[1] == 1
    assert pp[0] - pp[3] == 3
    assert pp[0] - pp[6] == 6
    assert pp[0] - pp[10] == 10
    assert pp[10] == info["pb_len"] - 1

    # Check Block 3 exact shared prefix lengths match locked M2D-L9
    expected_k = {"a1": 4, "a2": 7, "a3": 8, "a4": 4, "b1": 9, "b2": 11, "b3": 3, "b4": 0, "example": 3, "familiar": 7}
    for sname, ek in expected_k.items():
        assert info["block3"]["set_info"][sname]["k_shared"] == ek, f"K mismatch on {sname}"

    # Check Block 2 and Block 3 share bit-identical full_ids across all 30 continuations
    b2_specs = info["block2"]["specs"]
    b3_specs = info["block3"]["specs"]
    assert len(b2_specs) == 30 and len(b3_specs) == 30
    for s2, s3 in zip(b2_specs, b3_specs):
        assert s2["full_ids"] == s3["full_ids"]
        assert s2["score_start_full"] == s3["score_start_full"]
    print("PASS: test_qwen25_tokenizer_boundaries_if_cached")


def test_historical_l14_direction_parity():
    rng = np.random.default_rng(1234)
    n_ref, n_l8, n_l9, dx, d_model = 200, 96, 60, 32, 16
    l8_g = np.tile(np.array([0, 1, 2], dtype=np.int32), n_l8 // 3)
    l9_g = np.tile(np.array([0, 1, 2], dtype=np.int32), n_l9 // 3)
    ref_x = rng.normal(size=(n_ref, dx))
    l8p_x = rng.normal(size=(2 * n_l8, dx))
    q_x = rng.normal(size=(2 * n_l9, dx))
    h_fam3 = rng.normal(size=(3, d_model))

    y15, mu15, b15, r15, _ = run_gpu.pca_plane_3(h_fam3)
    y14, mu14, b14, r14 = l14_gpu.pca_plane_3(h_fam3)
    np.testing.assert_array_equal(y15, y14)
    np.testing.assert_array_equal(mu15, mu14)
    np.testing.assert_array_equal(b15, b14)
    assert r15 == r14
    assert run_gpu.LAM_DIFF == l14_gpu.LAM_DIFF == 0.05

    views = {"topo_live": (l8p_x, ref_x.mean(axis=0), q_x, False)}
    sf = run_gpu.make_sign_flips("parity_check", 1, n_pairs=n_l8)[0]

    for swap in (False, True):
        v15 = run_gpu.make_delta_vec(views, "topo_live", l8_g, l9_g, y15, b15, r15, swap=swap, sign_flips=None if swap else sf)
        v14 = l14_gpu.make_delta_vec(views, "topo_live", l8_g, l9_g, y14, b14, r14, swap=swap, sign_flips=None if swap else sf)
        np.testing.assert_array_equal(v15, v14)
    print("PASS: test_historical_l14_direction_parity")


def test_spearman_rho():
    k = np.array([0, 1, 3, 6, 10], dtype=np.float64)
    assert abs(analyze.spearman_rho(k, np.array([0.85, 0.78, 0.65, 0.55, 0.50])) - (-1.0)) < 1e-12
    assert abs(analyze.spearman_rho(k, np.array([0.50, 0.55, 0.65, 0.78, 0.85])) - 1.0) < 1e-12
    assert abs(analyze.spearman_rho(k, np.array([0.50, 0.50, 0.50, 0.50, 0.50]))) < 1e-12
    # Tied values
    rho_tied = analyze.spearman_rho(k, np.array([0.80, 0.80, 0.60, 0.50, 0.50]))
    assert rho_tied < -0.9
    print("PASS: test_spearman_rho")


def test_apply_intervention_single_vs_stream():
    try:
        import torch
    except Exception:
        # Pure numpy-like wrapper check
        print("SKIP: test_apply_intervention_single_vs_stream (torch not installed locally)")
        return

    h = torch.zeros((4, 10, 8), dtype=torch.float32)
    vec = torch.arange(32, dtype=torch.float32).reshape(4, 8) + 1.0
    out_s = run_gpu.apply_intervention_tensor(h, "add_single", 4, vec)
    out_st = run_gpu.apply_intervention_tensor(h, "add_stream", 4, vec)

    # Pre-patch untouched in both
    assert float(out_s[:, :4, :].abs().max()) == 0.0
    assert float(out_st[:, :4, :].abs().max()) == 0.0
    # At patch_pos identical
    assert float((out_s[:, 4, :] - vec).abs().max()) == 0.0
    assert float((out_st[:, 4, :] - vec).abs().max()) == 0.0
    # Post-patch zero in single, equal to vec in stream
    assert float(out_s[:, 5:, :].abs().max()) == 0.0
    assert float((out_st[:, 5:, :] - vec[:, None, :]).abs().max()) == 0.0
    print("PASS: test_apply_intervention_single_vs_stream")


def _make_synthetic_run(
    tmpdir: Path,
    *,
    pass_all: bool = True,
    kill_p2_decay: bool = False,
    kill_p5_breadth: bool = False,
    kill_p5_matched_full: bool = False,
    kill_p6a: bool = False,
    bad_tile_spread: bool = False,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(77)
    n_p = 900
    l9_group = np.repeat(np.array([0, 1, 2], dtype=np.int32), n_p // 3)
    l9_cell = np.tile(np.arange(15, dtype=np.int32), n_p // 15)
    mol_path = tmpdir / "molecular.npz"
    np.savez(mol_path, l9_group=l9_group, l9_cell=l9_cell)
    mol_sha = analyze.digest(mol_path)

    b1_slices = {s: [3 * i, 3 * i + 3] for i, s in enumerate(analyze.BLOCK1_ALL_SETS)}
    l9_slices = {s: [3 * i, 3 * i + 3] for i, s in enumerate(analyze.L9_ALL_SETS)}

    def _mk_lp(n_sets: int, acc_by_set: list[float]) -> np.ndarray:
        """Vectorized (1800, 3*n_sets) log-probs yielding target per-set individual accuracies."""
        out = np.zeros((n_p, 2, n_sets, 3), dtype=np.float32)
        rows = np.arange(n_p)
        a = analyze.SITES[l9_group, 0]
        b = analyze.SITES[l9_group, 1]
        for si, acc in enumerate(acc_by_set):
            hit_a = rng.random(n_p) < acc
            hit_b = rng.random(n_p) < acc
            out[rows, 0, si, a] = np.where(hit_a, 1.0, -1.0)
            out[rows, 0, si, b] = np.where(hit_a, -1.0, 1.0)
            out[rows, 1, si, b] = np.where(hit_b, 1.0, -1.0)
            out[rows, 1, si, a] = np.where(hit_b, -1.0, 1.0)
        return out.reshape(2 * n_p, 3 * n_sets)

    def _mk_oracle(n_sets: int, acc: float) -> np.ndarray:
        out = np.zeros((3, n_sets, 3), dtype=np.float32)
        for si in range(n_sets):
            for c in range(3):
                out[c, si, c] = 1.0 if acc > 0.5 else -1.0
        return out.reshape(3, 3 * n_sets)

    arrs: dict[str, np.ndarray] = {}
    for blk, nc in (("block1", 12), ("block2", 30), ("block3", 30)):
        for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
            arrs[f"{blk}__unpatched__{suf}"] = np.zeros((1, nc), dtype=np.float32)

    arms_meta = {"block1": {}, "block2": {}, "block3": {}}
    oracles_meta = {"block1": {}, "block2": {}, "block3": {}}

    # --- Block 1 cut21 ---
    b1_21_names = [
        "k0__topo_live__single", "k0__topo_live__single_swap",
        "k0__topo_live__single_shuf_0", "k0__topo_live__single_shuf_1",
        "k0__topo_live__single_shuf_2", "k0__topo_live__single_shuf_3",
        "k0__topo_static_full__single", "k0__morgan_live__single", "k0__desc_15d__single",
        "k0__topo_live__stream_a1.0", "k0__topo_live__stream_a1.0_swap",
        "k1__topo_live__single", "k1__topo_live__single_swap",
        "k1__topo_live__stream_a1.0", "k1__topo_live__stream_a1.0_swap",
        "fixed_k0_at_k1__topo_live__single",
        "k3__topo_live__single", "k3__topo_live__single_swap",
        "k3__topo_live__stream_a1.0", "k3__topo_live__stream_a1.0_swap",
        "fixed_k0_at_k3__topo_live__single",
        "k6__topo_live__single", "k6__topo_live__single_swap",
        "k6__topo_live__stream_a1.0", "k6__topo_live__stream_a1.0_swap",
        "fixed_k0_at_k6__topo_live__single",
        "k10__topo_live__single", "k10__topo_live__single_swap",
        "k10__topo_live__single_shuf_0", "k10__topo_live__single_shuf_1",
        "k10__topo_live__stream_a1.0", "k10__topo_live__stream_a1.0_swap",
        "k10__topo_live__stream_a1.0_shuf_0", "k10__topo_live__stream_a1.0_shuf_1",
        "k10__topo_live__stream_a1.0_shuf_2", "k10__topo_live__stream_a1.0_shuf_3",
        "k10__topo_static_full__stream_a1.0", "k10__desc_15d__stream_a1.0",
        "k10__topo_live__stream_a0.5", "k10__topo_live__stream_a0.5_swap",
        "cross_k10_at_k0__topo_live__single", "cross_k10_at_k0__topo_live__single_swap",
        "cross_k0_at_k10__topo_live__single", "cross_k0_at_k10__topo_live__single_swap",
    ]
    b1_21_acc = {
        "k0__topo_live__single": 0.85,
        "k0__topo_live__single_swap": 0.15,
        "k1__topo_live__single": 0.78 if not kill_p2_decay else 0.85,
        "k3__topo_live__single": 0.65 if not kill_p2_decay else 0.85,
        "k6__topo_live__single": 0.56 if not kill_p2_decay else 0.85,
        "k10__topo_live__single": 0.51 if not kill_p2_decay else 0.84,
        "k10__topo_live__stream_a1.0": 0.78 if pass_all else 0.50,
        "k10__topo_live__stream_a1.0_swap": 0.22 if pass_all else 0.50,
        "cross_k10_at_k0__topo_live__single": 0.80,
        "cross_k10_at_k0__topo_live__single_swap": 0.20,
    }
    stk = np.stack([_mk_lp(4, [b1_21_acc.get(n, 0.50)] * 4) for n in b1_21_names], axis=0)
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block1__cut21__{suf}"] = stk
    arms_meta["block1"]["cut21"] = b1_21_names
    oracles_meta["block1"]["cut21"] = ["k0__single"]
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block1__cut21__oracle_k0__single__{suf}"] = _mk_oracle(4, 1.0)

    # --- Block 1 cut14 ---
    b1_14_names = [
        "k0__topo_live__single", "k0__topo_live__single_swap",
        "k3__topo_live__single", "k3__topo_live__single_swap",
        "k10__topo_live__single", "k10__topo_live__single_swap",
        "k10__topo_live__stream_a1.0", "k10__topo_live__stream_a1.0_swap",
        "k10__topo_live__stream_a0.5", "k10__topo_live__stream_a0.5_swap",
        "cross_k10_at_k0__topo_live__single", "cross_k10_at_k0__topo_live__single_swap",
        "cross_k0_at_k10__topo_live__single", "cross_k0_at_k10__topo_live__single_swap",
    ]
    b1_14_acc = {
        "k0__topo_live__single": 0.72 if not kill_p6a else 0.52,
        "k0__topo_live__single_swap": 0.28,
        "k10__topo_live__single": 0.50,
    }
    stk14 = np.stack([_mk_lp(4, [b1_14_acc.get(n, 0.50)] * 4) for n in b1_14_names], axis=0)
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block1__cut14__{suf}"] = stk14
    arms_meta["block1"]["cut14"] = b1_14_names
    oracles_meta["block1"]["cut14"] = ["k0__single"]
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block1__cut14__oracle_k0__single__{suf}"] = _mk_oracle(4, 1.0)

    # --- Block 2 cut21 & cut14 ---
    b2_21_names = [
        "topo_live__single", "topo_live__stream_a1.0", "topo_live__stream_a1.0_swap",
        "topo_live__stream_a1.0_shuf_0", "topo_live__stream_a1.0_shuf_1",
        "topo_live__stream_a1.0_shuf_2", "topo_live__stream_a1.0_shuf_3",
        "topo_static_full__stream_a1.0", "morgan_live__stream_a1.0", "desc_15d__stream_a1.0",
        "topo_live__stream_a0.5", "topo_live__stream_a0.5_swap",
        "topo_live__stream_a0.5_shuf_0", "topo_live__stream_a0.5_shuf_1",
    ]
    b2_21_acc = {
        "topo_live__single": 0.51,
        "topo_live__stream_a1.0": 0.76 if pass_all else 0.51,
        "topo_live__stream_a1.0_swap": 0.24 if pass_all else 0.49,
    }
    stk_b2 = np.stack([_mk_lp(10, [b2_21_acc.get(n, 0.50)] * 10) for n in b2_21_names], axis=0)
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block2__cut21__{suf}"] = stk_b2
    arms_meta["block2"]["cut21"] = b2_21_names
    oracles_meta["block2"]["cut21"] = ["single"]
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block2__cut21__oracle_single__{suf}"] = _mk_oracle(10, 0.5)

    b2_14_names = [
        "topo_live__stream_a1.0", "topo_live__stream_a1.0_swap",
        "topo_live__stream_a0.5", "topo_live__stream_a0.5_swap",
    ]
    stk_b2_14 = np.stack([_mk_lp(10, [0.50] * 10) for _ in b2_14_names], axis=0)
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block2__cut14__{suf}"] = stk_b2_14
    arms_meta["block2"]["cut14"] = b2_14_names
    oracles_meta["block2"]["cut14"] = ["single"]
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block2__cut14__oracle_single__{suf}"] = _mk_oracle(10, 0.5)

    # --- Block 3 cut21 & cut14 ---
    b3_21_names = [
        "topo_live__branch_single", "topo_live__branch_single_swap",
        "topo_live__branch_single_shuf_0", "topo_live__branch_single_shuf_1",
        "topo_live__branch_single_shuf_2", "topo_live__branch_single_shuf_3",
        "topo_static_full__branch_single", "morgan_live__branch_single", "desc_15d__branch_single",
    ]
    if kill_p5_breadth:
        # High pooled mean (~0.70) across 8 sets, but ONLY 5/8 sets > 0.55!
        b3_live_per_set = [0.90, 0.90, 0.90, 0.90, 0.90, 0.52, 0.52, 0.52, 0.70, 0.70]
        b3_swap_per_set = [0.10, 0.10, 0.10, 0.10, 0.10, 0.48, 0.48, 0.48, 0.30, 0.30]
    else:
        b3_live_per_set = [0.80] * 10
        b3_swap_per_set = [0.20] * 10

    b3_list = []
    for n in b3_21_names:
        if n == "topo_live__branch_single":
            b3_list.append(_mk_lp(10, b3_live_per_set))
        elif n == "topo_live__branch_single_swap":
            b3_list.append(_mk_lp(10, b3_swap_per_set))
        else:
            b3_list.append(_mk_lp(10, [0.50] * 10))
    stk_b3 = np.stack(b3_list, axis=0)
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block3__cut21__{suf}"] = stk_b3.copy()
    if kill_p5_matched_full:
        # Leave tail_mean_lp strong (0.80), but make full_mean_lp flat (0.51) to verify P5 enforces matched full_mean_lp gain!
        arrs["block3__cut21__full_mean_lp"][0] = _mk_lp(10, [0.51] * 10)
    arms_meta["block3"]["cut21"] = b3_21_names
    oracles_meta["block3"]["cut21"] = ["branch_single"]
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block3__cut21__oracle_branch_single__{suf}"] = _mk_oracle(10, 1.0)

    b3_14_names = [
        "topo_live__branch_single", "topo_live__branch_single_swap",
        "topo_live__branch_single_shuf_0", "topo_live__branch_single_shuf_1",
        "desc_15d__branch_single",
    ]
    b3_14_acc = {"topo_live__branch_single": 0.70, "topo_live__branch_single_swap": 0.30}
    stk_b3_14 = np.stack([_mk_lp(10, [b3_14_acc.get(n, 0.50)] * 10) for n in b3_14_names], axis=0)
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block3__cut14__{suf}"] = stk_b3_14
    arms_meta["block3"]["cut14"] = b3_14_names
    oracles_meta["block3"]["cut14"] = ["branch_single"]
    for suf in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
        arrs[f"block3__cut14__oracle_branch_single__{suf}"] = _mk_oracle(10, 1.0)

    raw_dir = tmpdir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw_dir / "part_prefix_ablation.npz", **arrs)
    meta = {
        "experiment": "M2D-L15",
        "tier": "PRELIMINARY / EXPLORATORY",
        "revision": "d149729398750b98c0af14eb82c78cfe92750796",
        "batch_size": 60,
        "lam_diff": 0.05,
        "execution_commit": "0" * 40,
        "execution_dirty": False,
        "elapsed_s": 1.0,
        "max_tile_copy_spread": 1e-4 if bad_tile_spread else 0.0,
        "bundle_lock": {"molecular_sha256": mol_sha},
        "parity": {},
        "cal_geom": {},
        "token_info": {
            "block1_set_slices": b1_slices,
            "block2_set_slices": l9_slices,
            "block3_set_slices": l9_slices,
        },
        "arms": arms_meta,
        "oracles": oracles_meta,
    }
    (raw_dir / "run_meta.json").write_text(json.dumps(meta))
    return raw_dir, mol_path


def test_analyze_gates_pass_and_fail_modes():
    # 1. All 6 gates PASS
    with tempfile.TemporaryDirectory() as td:
        raw_dir, mol_path = _make_synthetic_run(Path(td), pass_all=True)
        res = analyze.analyze_run(raw_dir, mol_path, n_boot=300)
        assert res["gate_summary"]["passed"] == 6, res["gate_summary"]

        # Tampered molecular SHA must raise ValueError
        bad_mol = Path(td) / "bad_mol.npz"
        np.savez(bad_mol, l9_group=np.zeros(900, dtype=np.int32), l9_cell=np.zeros(900, dtype=np.int32))
        try:
            analyze.analyze_run(raw_dir, bad_mol, n_boot=50)
        except ValueError:
            pass
        else:
            raise AssertionError("Tampered molecular.npz was not rejected")

    # 2. P2 fails when no K decay
    with tempfile.TemporaryDirectory() as td:
        raw_dir, mol_path = _make_synthetic_run(Path(td), kill_p2_decay=True)
        res = analyze.analyze_run(raw_dir, mol_path, n_boot=300)
        assert res["gates"]["P1"]["pass"] is True
        assert res["gates"]["P2"]["pass"] is False

    # 3. P5 fails when pooled mean passes but breadth is only 5/8
    with tempfile.TemporaryDirectory() as td:
        raw_dir, mol_path = _make_synthetic_run(Path(td), kill_p5_breadth=True)
        res = analyze.analyze_run(raw_dir, mol_path, n_boot=300)
        assert res["gates"]["P5"]["pass"] is False
        assert res["gates"]["P5"]["extra"]["breadth_count"] == 5
        assert res["gates"]["P5"]["checks"]["breadth_ge_6_of_8"] is False

    # 3b. P5 fails when tail_mean_lp is strong (0.80) but matched full_mean_lp does not beat Block 2 colon_single
    with tempfile.TemporaryDirectory() as td:
        raw_dir, mol_path = _make_synthetic_run(Path(td), kill_p5_matched_full=True)
        res = analyze.analyze_run(raw_dir, mol_path, n_boot=300)
        assert res["gates"]["P5"]["pass"] is False
        assert res["gates"]["P5"]["checks"]["matched_full_branch_minus_colon_single_ci_lb"] is False
        assert res["gates"]["P5"]["checks"]["ind_ci_lb"] is True

    # 4. P6 fails when P6a fails even if P6b passes
    with tempfile.TemporaryDirectory() as td:
        raw_dir, mol_path = _make_synthetic_run(Path(td), kill_p6a=True)
        res = analyze.analyze_run(raw_dir, mol_path, n_boot=300)
        assert res["gates"]["P6"]["P6a"]["pass"] is False
        assert res["gates"]["P6"]["P6b"]["pass"] is True
        assert res["gates"]["P6"]["pass"] is False

    # 5. Tile copy spread > 1e-6 must fail provenance check
    with tempfile.TemporaryDirectory() as td:
        raw_dir, mol_path = _make_synthetic_run(Path(td), bad_tile_spread=True)
        try:
            analyze.analyze_run(raw_dir, mol_path, n_boot=50)
        except ValueError:
            pass
        else:
            raise AssertionError("Excessive tile copy spread was not rejected")

    print("PASS: test_analyze_gates_pass_and_fail_modes")


def test_end_to_end_mock_runner_and_analyzer():
    try:
        import torch
        import torch.nn as nn
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-7B",
            revision="d149729398750b98c0af14eb82c78cfe92750796",
            local_files_only=True,
        )
    except Exception as exc:
        print(f"SKIP: test_end_to_end_mock_runner_and_analyzer ({exc})")
        return

    # Minimal 28-layer causal mock Qwen2 model (exact hook & tail-layer interface)
    class _Block(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.w = nn.Linear(d, d, bias=False)
            nn.init.eye_(self.w.weight)
            with torch.no_grad():
                self.w.weight.mul_(0.05)

        def forward(self, hidden_states, attention_mask=None):
            # Strict causal cumulative mixing across positions + linear residual
            csum = torch.cumsum(hidden_states, dim=1)
            denom = torch.arange(1, hidden_states.shape[1] + 1, device=hidden_states.device, dtype=hidden_states.dtype)[None, :, None]
            return (hidden_states + self.w(csum / denom),)

    class _Inner(nn.Module):
        def __init__(self, vocab: int, d: int, n_layers: int = 28):
            super().__init__()
            self.embed = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([_Block(d) for _ in range(n_layers)])
            self.norm = nn.LayerNorm(d)

        def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
            h = self.embed(input_ids % self.embed.num_embeddings)
            for layer in self.layers:
                h = layer(h, attention_mask=attention_mask)[0]
            h = self.norm(h)
            return type("Out", (), {"last_hidden_state": h})()

    class _MockQwen(nn.Module):
        def __init__(self, vocab: int = 256, d: int = 12):
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": d})()
            self.model = _Inner(vocab, d, n_layers=28)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
            h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return type("Out", (), {"logits": self.lm_head(h)})()

    torch.manual_seed(11)
    model = _MockQwen(vocab=256, d=12).eval()
    # Map token IDs modulo 256 cleanly in mock tokenizer? Better: override lm_head vocab to len(tok)?
    # Even cleaner: wrap lm_head / target indexing? No—score_specs indexes target_ids directly in [0, vocab)!
    # Use a tiny deterministic proxy tokenizer with vocab=256 OR give MockQwen a tiny wrapped tok with real text!
    # We already tested the real Qwen2.5-7B tokenizer in test_qwen25_tokenizer_boundaries_if_cached;
    # here wrap real Qwen2.5-7B tokenizer via a 1-to-1 bijection onto compact IDs [0..K-1] so lm_head is tiny!
    class _CompactTok:
        def __init__(self, base):
            self.base = base
            self._id_map: dict[int, int] = {}
            self._rev: dict[int, int] = {}

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            raw = self.base.encode(s, add_special_tokens=add_special_tokens)
            out = []
            for tid in raw:
                if tid not in self._id_map:
                    cid = len(self._id_map)
                    self._id_map[tid] = cid
                    self._rev[cid] = tid
                out.append(self._id_map[tid])
            return out

        def decode(self, ids: list[int]) -> str:
            return self.base.decode([self._rev[i] for i in ids])

    ctok = _CompactTok(tok)
    l9_prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    texts = prepare.build_texts_payload(l9_prompts)
    # Pre-populate compact IDs across all texts so vocab size is known (~160 tokens!)
    _ = run_gpu.verify_and_build_token_specs(ctok, texts)
    _ = ctok.encode(" in this aromatic ring, adjacent carbons on the ring.", add_special_tokens=False)
    _ = ctok.encode(" in this aromatic ring, opposite carbons across the ring.", add_special_tokens=False)
    vocab_n = len(ctok._id_map) + 8
    model = _MockQwen(vocab=vocab_n, d=12).eval()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bdir = td_p / "bundle"
        bdir.mkdir()
        rng = np.random.default_rng(99)
        n_ref, n_l8, n_l9 = 30, 18, 9  # 18 queries -> divisible by batch_size=6 (and 6 % 3 == 0)!
        mol_dict = {
            "ref_live": rng.normal(size=(n_ref, 16)).astype(np.float32),
            "ref_fixed": rng.normal(size=(n_ref, 16)).astype(np.float32),
            "ref_topo_live": rng.normal(size=(n_ref, 12)).astype(np.float32),
            "ref_topo_fixed": rng.normal(size=(n_ref, 12)).astype(np.float32),
            "ref_desc": rng.normal(size=(n_ref, 8)).astype(np.float32),
            "l8p_live": rng.normal(size=(2 * n_l8, 16)).astype(np.float32),
            "l8p_fixed": rng.normal(size=(2 * n_l8, 16)).astype(np.float32),
            "l8p_topo_live": rng.normal(size=(2 * n_l8, 12)).astype(np.float32),
            "l8p_topo_fixed": rng.normal(size=(2 * n_l8, 12)).astype(np.float32),
            "l8p_desc": rng.normal(size=(2 * n_l8, 8)).astype(np.float32),
            "l8p_group": np.tile(np.array([0, 1, 2], dtype=np.int32), n_l8 // 3),
            "l8p_elem": np.zeros(n_l8, dtype=np.int32),
            "q_live": rng.normal(size=(2 * n_l9, 16)).astype(np.float32),
            "q_fixed": rng.normal(size=(2 * n_l9, 16)).astype(np.float32),
            "q_topo_live": rng.normal(size=(2 * n_l9, 12)).astype(np.float32),
            "q_topo_fixed": rng.normal(size=(2 * n_l9, 12)).astype(np.float32),
            "q_desc": rng.normal(size=(2 * n_l9, 8)).astype(np.float32),
            "l9_group": np.tile(np.array([0, 1, 2], dtype=np.int32), n_l9 // 3),
            "l9_elem": np.zeros(n_l9, dtype=np.int32),
            "l9_cell": np.tile(np.array([0, 1, 2], dtype=np.int32), n_l9 // 3),
        }
        np.savez(bdir / "molecular.npz", **mol_dict)
        (bdir / "texts.json").write_text(json.dumps(texts))
        lock = {
            "tier": "PRELIMINARY / EXPLORATORY",
            "experiment": "M2D-L15",
            "molecular_sha256": run_gpu.digest(bdir / "molecular.npz"),
            "model": {"repo": "mock/qwen", "revision": "d149729398750b98c0af14eb82c78cfe92750796"},
        }
        (bdir / "lock.json").write_text(json.dumps(lock))
        manifest = {p.name: run_gpu.digest(p) for p in sorted(bdir.iterdir())}
        (bdir / "manifest.json").write_text(json.dumps(manifest))

        out_dir = td_p / "out"
        # Temporarily patch make_sign_flips n_pairs default? No—pass n_pairs=n_l8 via l8p_group length!
        # WAIT: check run_gpu.make_sign_flips calls! They default to n_pairs=960 -> verify run_gpu passes len(l8p_group)!
        meta = run_gpu.run_experiment(
            bdir, out_dir, device="cpu", batch_size=6, execution_commit="a" * 40, model_tok=(model, ctok)
        )
        assert meta["max_tile_copy_spread"] <= 1e-6
        assert meta["token_info"]["block2_vs_block3_unpatched_full_diff"] <= 1e-6
        summary = analyze.analyze_run(out_dir, bdir / "molecular.npz", n_boot=50)
        assert summary["meta"]["block2_vs_block3_b4_single_max_diff"] <= 1e-6
        assert summary["gate_summary"]["total"] == 6
    print("PASS: test_end_to_end_mock_runner_and_analyzer")


def main():
    test_texts_and_forbidden_filter()
    test_qwen25_tokenizer_boundaries_if_cached()
    test_historical_l14_direction_parity()
    test_spearman_rho()
    test_apply_intervention_single_vs_stream()
    test_analyze_gates_pass_and_fail_modes()
    test_end_to_end_mock_runner_and_analyzer()
    print("ALL M2D-L15 CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
