"""CPU unit & end-to-end tests for M2D-L16 (dual real tokenizers + tiny Qwen2 & Olmo2 models)."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    Olmo2Config,
    Olmo2ForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_cross_generalization import analyze as l16_analyze
from experiments.molecular_2d_cross_generalization import run_gpu as l16_run
from experiments.molecular_2d_prefix_ablation.prepare import build_texts_payload


QWEN_REV = "d149729398750b98c0af14eb82c78cfe92750796"
OLMO2_REV = "7df9a82518afdecae4e8c026b27adccc8c1f0032"


def _load_toks():
    return (
        AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", revision=QWEN_REV, local_files_only=True),
        AutoTokenizer.from_pretrained("allenai/OLMo-2-1124-7B", revision=OLMO2_REV, local_files_only=True),
    )


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def test_dual_real_tokenizers():
    """Verify exact BPE boundary & identical K offsets on BOTH Qwen2.5-7B and OLMo-2-1124-7B."""
    prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    texts = build_texts_payload(prompts)

    tok_q, tok_o = _load_toks()
    info_q = l16_run.verify_and_build_token_specs(tok_q, texts)
    info_o = l16_run.verify_and_build_token_specs(tok_o, texts)

    assert info_q["pb_len"] == 23 and info_o["pb_len"] == 23
    assert info_q["block1"]["patch_pos_by_k"] == info_o["block1"]["patch_pos_by_k"]
    assert info_q["block3"]["set_info"] == info_o["block3"]["set_info"]
    expected_k = {
        "a1": 4, "a2": 7, "a3": 8, "a4": 4,
        "b1": 9, "b2": 11, "b3": 3, "b4": 0,
        "example": 3, "familiar": 7,
    }
    for s, ek in expected_k.items():
        assert info_q["block3"]["set_info"][s]["k_shared"] == ek
    print("  [PASS] test_dual_real_tokenizers (Qwen2.5-7B & OLMo-2-1124-7B exact match)")


def test_principal_angles_exact():
    """Verify exact 0 deg, 45 deg, and 90 deg 2D subspace principal angles + site cosines."""
    d = 16
    b0 = np.zeros((d, 2), dtype=np.float64)
    b0[0, 0] = 1.0
    b0[1, 1] = 1.0
    hc0 = np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2], [-0.5, -np.sqrt(3) / 2]], dtype=np.float64) @ b0.T

    # Identical plane
    res0 = l16_run.principal_angles_between_planes(b0, b0, hc0, hc0)
    assert np.allclose(res0["principal_angles_deg"], [0.0, 0.0], atol=1e-6)
    assert np.allclose(res0["mean_site_cos"], 1.0, atol=1e-12)

    # Completely orthogonal plane
    b90 = np.zeros((d, 2), dtype=np.float64)
    b90[2, 0] = 1.0
    b90[3, 1] = 1.0
    hc90 = np.array([[1.0, 0.0], [-0.5, np.sqrt(3) / 2], [-0.5, -np.sqrt(3) / 2]], dtype=np.float64) @ b90.T
    res90 = l16_run.principal_angles_between_planes(b0, b90, hc0, hc90)
    assert np.allclose(res90["principal_angles_deg"], [90.0, 90.0], atol=1e-6)
    assert abs(res90["mean_site_cos"]) < 1e-12

    # 1D shared (0 deg) + 1D rotated by 45 deg
    b45 = np.zeros((d, 2), dtype=np.float64)
    b45[0, 0] = 1.0
    b45[1, 1] = np.cos(np.pi / 4.0)
    b45[2, 1] = np.sin(np.pi / 4.0)
    res45 = l16_run.principal_angles_between_planes(b0, b45, hc0, hc0)
    assert np.allclose(sorted(res45["principal_angles_deg"]), [0.0, 45.0], atol=1e-6)

    # In-plane 180 deg flip: 0 deg subspace angle, -1.0 site cosine!
    res_flip = l16_run.principal_angles_between_planes(b0, b0, hc0, -hc0)
    assert np.allclose(res_flip["principal_angles_deg"], [0.0, 0.0], atol=1e-6)
    assert np.allclose(res_flip["mean_site_cos"], -1.0, atol=1e-12)
    print("  [PASS] test_principal_angles_exact")


def test_parity_real_tiny_qwen_and_olmo2():
    """Verify exact 0.0 parity on REAL tiny Qwen2ForCausalLM and Olmo2ForCausalLM."""
    torch.manual_seed(42)
    tok_q, tok_o = _load_toks()
    prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    texts = build_texts_payload(prompts)

    cfg_q = Qwen2Config(
        vocab_size=max(len(tok_q), 152064), hidden_size=32, intermediate_size=64,
        num_hidden_layers=24, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256,
    )
    mq = Qwen2ForCausalLM(cfg_q).eval()
    mq.config._attn_implementation = "sdpa"
    p_q = l16_run.check_parity_for_layer(mq, tok_q, texts["base_neutral_prefix"], 21, "cpu")
    assert p_q["tail_vs_full_single_probe"] == 0.0 and p_q["tail_vs_full_stream_probe"] == 0.0

    cfg_o = Olmo2Config(
        vocab_size=max(len(tok_o), 100352), hidden_size=32, intermediate_size=64,
        num_hidden_layers=28, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=256,
    )
    mo = Olmo2ForCausalLM(cfg_o).eval()
    mo.config._attn_implementation = "sdpa"
    p_o24 = l16_run.check_parity_for_layer(mo, tok_o, texts["base_neutral_prefix"], 24, "cpu")
    p_o20 = l16_run.check_parity_for_layer(mo, tok_o, texts["base_neutral_prefix"], 20, "cpu")
    assert p_o24["tail_vs_full_single_probe"] == 0.0 and p_o24["tail_vs_full_stream_probe"] == 0.0
    assert p_o20["tail_vs_full_single_probe"] == 0.0 and p_o20["tail_vs_full_stream_probe"] == 0.0
    print("  [PASS] test_parity_real_tiny_qwen_and_olmo2 (exact 0.0 on both architectures)")


def _make_mock_bundle_and_run(td: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(12345)
    n_ref, n_l8, n_p = 45, 27, 9  # 9 pairs = 18 mols (divisible by batch_size=6)
    l8_g = np.repeat(np.arange(3, dtype=np.int32), n_l8 // 3)
    cell9 = np.arange(9, dtype=np.int32)
    grp9 = (cell9 // 3).astype(np.int32)
    elem9 = (cell9 % 3).astype(np.int32)

    mol_d = {
        "ref_topo_live": rng.normal(size=(n_ref, 5)).astype(np.float32),
        "ref_topo_fixed": rng.normal(size=(n_ref, 5)).astype(np.float32),
        "ref_desc": rng.normal(size=(n_ref, 15)).astype(np.float32),
        "l8p_topo_live": rng.normal(size=(2 * n_l8, 5)).astype(np.float32),
        "l8p_topo_fixed": rng.normal(size=(2 * n_l8, 5)).astype(np.float32),
        "l8p_desc": rng.normal(size=(2 * n_l8, 15)).astype(np.float32),
        "l8p_group": l8_g,
        "q9_topo_live": rng.normal(size=(2 * n_p, 5)).astype(np.float32),
        "q9_topo_fixed": rng.normal(size=(2 * n_p, 5)).astype(np.float32),
        "q9_desc": rng.normal(size=(2 * n_p, 15)).astype(np.float32),
        "l9_group": grp9,
        "l9_cell": cell9,
        "q16_topo_live": rng.normal(size=(2 * n_p, 5)).astype(np.float32),
        "q16_topo_fixed": rng.normal(size=(2 * n_p, 5)).astype(np.float32),
        "q16_desc": rng.normal(size=(2 * n_p, 15)).astype(np.float32),
        "l16_group": grp9,
        "l16_elem": elem9,
        "l16_cell": cell9,
    }
    bdir = td / "bundle"
    bdir.mkdir()
    np.savez_compressed(bdir / "molecular_l16.npz", **mol_d)
    prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    texts = build_texts_payload(prompts)
    (bdir / "texts.json").write_text(json.dumps(texts, sort_keys=True))
    lock = {
        "tier": "PRELIMINARY / EXPLORATORY",
        "experiment": "M2D-L16",
        "molecular_l16_sha256": _sha(bdir / "molecular_l16.npz"),
        "models": {
            "qwen": {"repo": "mock/qwen", "revision": "0" * 40},
            "olmo2": {"repo": "mock/olmo2", "revision": "1" * 40},
        },
    }
    (bdir / "lock.json").write_text(json.dumps(lock, sort_keys=True))
    manifest = {p.name: _sha(p) for p in sorted(bdir.iterdir()) if p.is_file()}
    (bdir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))

    torch.manual_seed(7)
    tok_q, tok_o = _load_toks()
    mq = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=max(len(tok_q), 152064), hidden_size=16, intermediate_size=32,
            num_hidden_layers=23, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=256,
        )
    ).eval()
    mq.config._attn_implementation = "sdpa"
    mo = Olmo2ForCausalLM(
        Olmo2Config(
            vocab_size=max(len(tok_o), 100352), hidden_size=16, intermediate_size=32,
            num_hidden_layers=26, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=256,
        )
    ).eval()
    mo.config._attn_implementation = "sdpa"

    raw_dir = td / "raw"
    meta = l16_run.run_experiment(
        bdir, raw_dir, device="cpu", batch_size=6,
        execution_commit="a" * 40, allow_dirty=True,
        model_tok_map={"qwen": (mq, tok_q), "olmo2": (mo, tok_o)},
    )
    assert meta["max_tile_copy_spread"] == 0.0
    return bdir, raw_dir


def test_end_to_end_runner_and_analyzer():
    """Run full M2D-L16 runner + deterministic offline analyzer on tiny Qwen2 + Olmo2."""
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        bdir, raw_dir = _make_mock_bundle_and_run(td)
        res1 = l16_analyze.analyze_run(raw_dir, bdir / "molecular_l16.npz", n_boot=199)
        res2 = l16_analyze.analyze_run(raw_dir, bdir / "molecular_l16.npz", n_boot=199)
        assert json.dumps(res1, sort_keys=True) == json.dumps(res2, sort_keys=True)
        assert set(res1["gates"].keys()) == {"G1", "G2", "G3", "G4", "G5", "G6"}
        b4_diffs = res1["meta"]["block2_vs_block3_b4_single_max_diffs"]
        assert set(b4_diffs.keys()) == {"qwen__l16__cut21", "olmo2__l16__cut24", "olmo2__l9__cut24"}
        for k, v in b4_diffs.items():
            assert v == 0.0, f"Non-zero b4 diff on {k}: {v}"
        # Check principal angles recorded for both models and all layers
        assert set(res1["models"]["qwen"]["plane_angles"].keys()) == {"cut21"}
        assert set(res1["models"]["olmo2"]["plane_angles"].keys()) == {"cut24", "cut20"}
    print("  [PASS] test_end_to_end_runner_and_analyzer (byte-exact replay & 0.0 b4 diff)")


def test_gate_pass_and_kill_regressions():
    """Verify synthetic PASS on all G1-G6, plus kill regressions on shared branch evaluator (G2), G4, and SHA tamper."""
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        bdir, raw_dir = _make_mock_bundle_and_run(td)
        meta = json.loads((raw_dir / "run_meta.json").read_bytes())
        arrs = dict(np.load(raw_dir / "part_cross_gen.npz"))
        mol = dict(np.load(bdir / "molecular_l16.npz"))

        def _synth_lp(n_p: int, grp: np.ndarray, slices: list[tuple[int, int]], n_c: int, signal: float) -> np.ndarray:
            out = np.zeros((2 * n_p, n_c), dtype=np.float32)
            out_p = out.reshape(n_p, 2, n_c)
            for pi in range(n_p):
                a, b = l16_analyze.SITES[int(grp[pi])]
                for s0, s1 in slices:
                    out_p[pi, 0, s0 + a] = signal
                    out_p[pi, 0, s0 + b] = -signal
                    out_p[pi, 1, s0 + b] = signal
                    out_p[pi, 1, s0 + a] = -signal
            return out

        # Zero all unpatched baselines & inject clean synthetic signals so ALL 6 gates PASS
        for mkey in ("qwen", "olmo2"):
            ti = meta["models"][mkey]["token_info"]
            b1_sl = [tuple(ti["block1_set_slices"][s]) for s in l16_analyze.BLOCK1_PRIMARY_SETS]
            b2_sl = [tuple(ti["block2_set_slices"][s]) for s in l16_analyze.L9_PRIMARY_SETS]
            for blk, nc in (("block1", 12), ("block2", 30), ("block3", 30)):
                for met in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
                    arrs[f"{mkey}__{blk}__unpatched__{met}"] = np.zeros((1, nc), dtype=np.float32)

            cut = "cut21" if mkey == "qwen" else "cut24"
            # Block 1 L16: strong K=0, decaying K=1..10, reversed swap, neutral shuf/desc
            b1_arms = meta["models"][mkey]["arms"][cut]["l16__block1"]
            g16 = mol["l16_group"]
            for met in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
                buf = np.zeros((len(b1_arms), 2 * len(g16), 12), dtype=np.float32)
                for idx, an in enumerate(b1_arms):
                    if an == "k0__topo_live__single":
                        buf[idx] = _synth_lp(len(g16), g16, b1_sl, 12, +2.0)
                    elif an == "k0__topo_live__single_swap":
                        buf[idx] = _synth_lp(len(g16), g16, b1_sl, 12, -2.0)
                    elif an in ("k1__topo_live__single", "k3__topo_live__single", "k6__topo_live__single", "k10__topo_live__single"):
                        knum = int(an.split("__")[0][1:])
                        # Strictly decreasing fraction of pairs correct as K increases
                        frac_keep = {1: 8, 3: 6, 6: 4, 10: 2}[knum]
                        m_arr = _synth_lp(len(g16), g16, b1_sl, 12, +1.0)
                        m_arr[2 * frac_keep:] = -1.0 * m_arr[2 * frac_keep:]
                        buf[idx] = m_arr
                arrs[f"{mkey}__l16__block1__{cut}__{met}"] = buf

            # Block 2 & Block 3 on active panels
            panels = ["l16"] if mkey == "qwen" else ["l16", "l9"]
            for pn in panels:
                gp = mol[f"{pn}_group"]
                b2_arms = meta["models"][mkey]["arms"][cut][f"{pn}__block2"]
                b3_arms = meta["models"][mkey]["arms"][cut][f"{pn}__block3"]
                for met in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
                    arrs[f"{mkey}__{pn}__block2__{cut}__{met}"] = np.zeros((len(b2_arms), 2 * len(gp), 30), dtype=np.float32)
                    buf3 = np.zeros((len(b3_arms), 2 * len(gp), 30), dtype=np.float32)
                    for idx, an in enumerate(b3_arms):
                        if an == "topo_live__branch_single":
                            buf3[idx] = _synth_lp(len(gp), gp, b2_sl, 30, +2.0)
                        elif an == "topo_live__branch_single_swap":
                            buf3[idx] = _synth_lp(len(gp), gp, b2_sl, 30, -2.0)
                    arrs[f"{mkey}__{pn}__block3__{cut}__{met}"] = buf3

        synth_dir = td / "synth_pass"
        synth_dir.mkdir()
        np.savez_compressed(synth_dir / "part_cross_gen.npz", **arrs)
        (synth_dir / "run_meta.json").write_text(json.dumps(meta))
        res_pass = l16_analyze.analyze_run(synth_dir, bdir / "molecular_l16.npz", n_boot=199)
        assert res_pass["gate_summary"]["passed"] == 6, f"Expected 6/6 PASS, got {res_pass['gates']}"

        # Kill regression 1: matched full_mean_lp gain fails on G2 while tail_mean_lp stays 100%!
        arrs_k1 = dict(arrs)
        i_b3 = meta["models"]["qwen"]["arms"]["cut21"]["l16__block3"].index("topo_live__branch_single")
        arrs_k1["qwen__l16__block3__cut21__full_mean_lp"] = arrs["qwen__l16__block3__cut21__full_mean_lp"].copy()
        arrs_k1["qwen__l16__block3__cut21__full_mean_lp"][i_b3] = 0.0
        k1_dir = td / "kill_g2_full"
        k1_dir.mkdir()
        np.savez_compressed(k1_dir / "part_cross_gen.npz", **arrs_k1)
        (k1_dir / "run_meta.json").write_text(json.dumps(meta))
        res_k1 = l16_analyze.analyze_run(k1_dir, bdir / "molecular_l16.npz", n_boot=199)
        assert not res_k1["gates"]["G2"]["pass"]
        assert not res_k1["gates"]["G2"]["checks"]["matched_full_branch_minus_colon_single_ci_lb"]

        # Kill regression 2: G4 fails when K=10 matches K=0
        arrs_k2 = dict(arrs)
        o_b1 = meta["models"]["olmo2"]["arms"]["cut24"]["l16__block1"]
        arrs_k2["olmo2__l16__block1__cut24__tail_mean_lp"] = arrs["olmo2__l16__block1__cut24__tail_mean_lp"].copy()
        arrs_k2["olmo2__l16__block1__cut24__tail_mean_lp"][o_b1.index("k10__topo_live__single")] = (
            arrs["olmo2__l16__block1__cut24__tail_mean_lp"][o_b1.index("k0__topo_live__single")]
        )
        k2_dir = td / "kill_g4"
        k2_dir.mkdir()
        np.savez_compressed(k2_dir / "part_cross_gen.npz", **arrs_k2)
        (k2_dir / "run_meta.json").write_text(json.dumps(meta))
        res_k2 = l16_analyze.analyze_run(k2_dir, bdir / "molecular_l16.npz", n_boot=199)
        assert not res_k2["gates"]["G4"]["pass"]

        # Kill regression 3: molecular_l16.npz SHA mismatch rejected
        bad_meta = json.loads(json.dumps(meta))
        bad_meta["bundle_lock"]["molecular_l16_sha256"] = "0" * 64
        k3_dir = td / "kill_sha"
        k3_dir.mkdir()
        np.savez_compressed(k3_dir / "part_cross_gen.npz", **arrs)
        (k3_dir / "run_meta.json").write_text(json.dumps(bad_meta))
        try:
            l16_analyze.analyze_run(k3_dir, bdir / "molecular_l16.npz", n_boot=99)
            raise AssertionError("Expected SHA mismatch ValueError")
        except ValueError:
            pass
    print("  [PASS] test_gate_pass_and_kill_regressions (6/6 PASS + G2/G4/SHA kill checks)")


def main() -> None:
    print("Running M2D-L16 CPU test suite...")
    test_dual_real_tokenizers()
    test_principal_angles_exact()
    test_parity_real_tiny_qwen_and_olmo2()
    test_end_to_end_runner_and_analyzer()
    test_gate_pass_and_kill_regressions()
    print("ALL 5 M2D-L16 CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
