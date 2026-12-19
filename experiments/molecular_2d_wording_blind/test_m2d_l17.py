"""CPU unit & end-to-end tests for M2D-L17 (wording-blind transport, cascade, e2e static control)."""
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

from experiments.molecular_2d_prefix_ablation.prepare import build_texts_payload
from experiments.molecular_2d_wording_blind import analyze as l17_analyze
from experiments.molecular_2d_wording_blind import run_gpu as l17_run

QWEN_REV = "d149729398750b98c0af14eb82c78cfe92750796"
OLMO2_REV = "7df9a82518afdecae4e8c026b27adccc8c1f0032"

# Exact mirror of prepare.py clauses (avoids importing RDKit in torch-only CPU env)
GENERIC_ATLAS_CLAUSES = [
    " In this aromatic compound, both functional units rest on",
    " Around this benzene core, paired branches connect to",
    " Along this cyclic frame, each halogen atom joins at",
    " Within this parent skeleton, paired moieties sit upon",
    " Measuring along a carbon cycle, substituted sites span",
    " Looking at this aromatic perimeter, paired atoms link via",
    " Inside this halogenated benzene, paired residues reside at",
    " Over this planar framework, both side elements lie on",
]


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _load_toks():
    return (
        AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B", revision=QWEN_REV, local_files_only=True),
        AutoTokenizer.from_pretrained("allenai/OLMo-2-1124-7B", revision=OLMO2_REV, local_files_only=True),
    )


def test_generic_clauses_disjoint_and_dual_tokenizers():
    """Verify zero 2-gram/3-gram overlap with M2D-L9 prompts & zero BPE drift on BOTH Qwen2.5 and OLMo-2."""
    import re
    prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    # Verify clauses match prepare.py verbatim
    prep_txt = (HERE / "prepare.py").read_text()
    for c in GENERIC_ATLAS_CLAUSES:
        assert repr(c) in prep_txt or f'"{c}"' in prep_txt, f"Clause mismatch vs prepare.py: {c!r}"

    def _words(s):
        return re.findall(r"[a-z]+", s.lower())

    def _ngrams(ws, n):
        return {tuple(ws[i : i + n]) for i in range(max(0, len(ws) - n + 1))}

    test_sents = [s for lst in prompts.values() for s in lst]
    t2 = set().union(*(_ngrams(_words(s), 2) for s in test_sents))
    t3 = set().union(*(_ngrams(_words(s), 3) for s in test_sents))
    for c in GENERIC_ATLAS_CLAUSES:
        ws = _words(c)
        assert not (_ngrams(ws, 2) & t2), f"2-gram leak: {c}"
        assert not (_ngrams(ws, 3) & t3), f"3-gram leak: {c}"

    texts = build_texts_payload(prompts)
    texts["generic_atlas_clauses"] = list(GENERIC_ATLAS_CLAUSES)
    tok_q, tok_o = _load_toks()
    iq = l17_run.verify_and_build_token_specs(tok_q, texts)
    io = l17_run.verify_and_build_token_specs(tok_o, texts)
    assert iq["pb_len"] == 23 and io["pb_len"] == 23
    assert iq["atlas_clause_lens"] == io["atlas_clause_lens"]
    assert sum(iq["atlas_clause_lens"]) >= 80
    print(f"  [PASS] test_generic_clauses_disjoint_and_dual_tokenizers (8 clauses, {sum(iq['atlas_clause_lens'])} post-colon tokens, 0 2-gram/3-gram overlap)")


def test_parity_field_and_cascade_real_tiny_models():
    """Verify exact 0.0 layer (single/stream/field/h_pre) and multi-layer cascade parity on tiny Qwen2 & Olmo2."""
    torch.manual_seed(42)
    tok_q, tok_o = _load_toks()
    prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    texts = build_texts_payload(prompts)

    mq = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=max(len(tok_q), 152064), hidden_size=32, intermediate_size=64,
            num_hidden_layers=26, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        )
    ).eval()
    mq.config._attn_implementation = "sdpa"
    pq = l17_run.check_parity_for_layer(mq, tok_q, texts["base_neutral_prefix"], 21, "cpu")
    pcq = l17_run.check_parity_for_cascade(mq, tok_q, texts["base_neutral_prefix"], (9, 13, 17, 21), "cpu")
    assert pq["tail_vs_full_field_probe"] == 0.0 and pq["h_pre_vs_layer_hook"] == 0.0
    assert pcq["tail_vs_full_cascade_probe"] == 0.0 and pcq["cascade_minus_first_layer"] > 0.0

    mo = Olmo2ForCausalLM(
        Olmo2Config(
            vocab_size=max(len(tok_o), 100352), hidden_size=32, intermediate_size=64,
            num_hidden_layers=30, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
        )
    ).eval()
    mo.config._attn_implementation = "sdpa"
    po = l17_run.check_parity_for_layer(mo, tok_o, texts["base_neutral_prefix"], 24, "cpu")
    pco = l17_run.check_parity_for_cascade(mo, tok_o, texts["base_neutral_prefix"], (10, 14, 18, 22), "cpu")
    assert po["tail_vs_full_field_probe"] == 0.0 and po["h_pre_vs_layer_hook"] == 0.0
    assert pco["tail_vs_full_cascade_probe"] == 0.0 and pco["cascade_minus_first_layer"] > 0.0
    print("  [PASS] test_parity_field_and_cascade_real_tiny_models (exact 0.0 on Qwen2 & Olmo2)")


def test_rank2_field_einsum_exact_equivalence():
    """Verify rank-2 GPU einsum matches explicit per-atlas-entry Delta_h summation to FP32 roundoff."""
    rng = np.random.default_rng(99)
    M, B, T, D = 12, 6, 9, 32
    W = rng.dirichlet(np.ones(M), size=T).astype(np.float32)  # (T, M)
    u = rng.normal(size=(M, B, 2)).astype(np.float32)
    basis = rng.normal(size=(M, D, 2)).astype(np.float64)
    rad = rng.uniform(0.5, 2.0, size=M)
    B_scaled = (rad[:, None, None] * np.transpose(basis, (0, 2, 1))).astype(np.float32)

    # Explicit naive reference
    ref = np.zeros((B, T, D), dtype=np.float64)
    for m in range(M):
        delta_m = rad[m] * (u[m].astype(np.float64) @ basis[m].T)  # (B, D)
        for t in range(T):
            ref[:, t, :] += 0.5 * W[t, m] * delta_m

    fast = (
        0.5 * torch.einsum("tm,mbk,mkd->btd", torch.tensor(W), torch.tensor(u), torch.tensor(B_scaled))
    ).numpy()
    err = float(np.max(np.abs(ref - fast)))
    assert err < 1e-5, f"Rank-2 einsum error too large: {err}"
    print(f"  [PASS] test_rank2_field_einsum_exact_equivalence (max_err={err:.2e})")


def _make_mock_bundle_and_run(td: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(54321)
    n_ref, n_l8, n_p = 45, 27, 9
    l8_g = np.repeat(np.arange(3, dtype=np.int32), n_l8 // 3)
    cell9 = np.arange(9, dtype=np.int32)
    grp9 = (cell9 // 3).astype(np.int32)
    elem9 = (cell9 % 3).astype(np.int32)

    mol_d = {
        "ref_topo_live": rng.normal(size=(n_ref, 5)).astype(np.float32),
        "ref_topo_fixed": rng.normal(size=(n_ref, 5)).astype(np.float32),
        "ref_topo_static_e2e": rng.normal(size=(n_ref, 5)).astype(np.float32),
        "ref_desc": rng.normal(size=(n_ref, 15)).astype(np.float32),
        "l8p_topo_live": rng.normal(size=(2 * n_l8, 5)).astype(np.float32),
        "l8p_topo_fixed": rng.normal(size=(2 * n_l8, 5)).astype(np.float32),
        "l8p_topo_static_e2e": rng.normal(size=(2 * n_l8, 5)).astype(np.float32),
        "l8p_desc": rng.normal(size=(2 * n_l8, 15)).astype(np.float32),
        "l8p_group": l8_g,
        "q16_topo_live": rng.normal(size=(2 * n_p, 5)).astype(np.float32),
        "q16_topo_fixed": rng.normal(size=(2 * n_p, 5)).astype(np.float32),
        "q16_topo_static_e2e": rng.normal(size=(2 * n_p, 5)).astype(np.float32),
        "q16_desc": rng.normal(size=(2 * n_p, 15)).astype(np.float32),
        "l16_group": grp9,
        "l16_elem": elem9,
        "l16_cell": cell9,
    }
    bdir = td / "bundle"
    bdir.mkdir()
    np.savez_compressed(bdir / "molecular_l17.npz", **mol_d)
    prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    texts = build_texts_payload(prompts)
    texts["generic_atlas_clauses"] = list(GENERIC_ATLAS_CLAUSES)
    (bdir / "texts.json").write_text(json.dumps(texts, sort_keys=True))
    lock = {
        "tier": "PRELIMINARY / EXPLORATORY",
        "experiment": "M2D-L17",
        "molecular_l17_sha256": _sha(bdir / "molecular_l17.npz"),
        "models": {
            "qwen": {"repo": "mock/qwen", "revision": "0" * 40},
            "olmo2": {"repo": "mock/olmo2", "revision": "1" * 40},
        },
    }
    (bdir / "lock.json").write_text(json.dumps(lock, sort_keys=True))
    manifest = {p.name: _sha(p) for p in sorted(bdir.iterdir()) if p.is_file()}
    (bdir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))

    torch.manual_seed(11)
    tok_q, tok_o = _load_toks()
    mq = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=max(len(tok_q), 152064), hidden_size=16, intermediate_size=32,
            num_hidden_layers=26, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
        )
    ).eval()
    mq.config._attn_implementation = "sdpa"
    mo = Olmo2ForCausalLM(
        Olmo2Config(
            vocab_size=max(len(tok_o), 100352), hidden_size=16, intermediate_size=32,
            num_hidden_layers=30, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
        )
    ).eval()
    mo.config._attn_implementation = "sdpa"

    raw_dir = td / "raw"
    meta = l17_run.run_experiment(
        bdir, raw_dir, device="cpu", batch_size=6,
        execution_commit="b" * 40, allow_dirty=True,
        model_tok_map={"qwen": (mq, tok_q), "olmo2": (mo, tok_o)},
    )
    assert meta["max_tile_copy_spread"] == 0.0
    return bdir, raw_dir


def test_end_to_end_runner_analyzer_and_gate_regressions():
    """Run full M2D-L17 runner + deterministic analyzer + synthetic 6/6 PASS & kill regressions."""
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        bdir, raw_dir = _make_mock_bundle_and_run(td)
        res1 = l17_analyze.analyze_run(raw_dir, bdir / "molecular_l17.npz", n_boot=199)
        res2 = l17_analyze.analyze_run(raw_dir, bdir / "molecular_l17.npz", n_boot=199)
        assert json.dumps(res1, sort_keys=True) == json.dumps(res2, sort_keys=True)
        assert set(res1["gates"].keys()) == {"W1", "W2", "W3", "W4", "W5", "W6"}
        for mk, v in res1["meta"]["block2_vs_block3_b4_single_max_diffs"].items():
            assert v == 0.0, f"Non-zero b4 diff on {mk}: {v}"

        # Synthetic 6/6 PASS test + kill regressions on W2 matched gain, W5 static_e2e parity, and SHA tamper
        meta = json.loads((raw_dir / "run_meta.json").read_bytes())
        arrs = dict(np.load(raw_dir / "part_wording_blind.npz"))
        mol = dict(np.load(bdir / "molecular_l17.npz"))
        grp = mol["l16_group"]

        def _synth(slices, signal):
            out = np.zeros((2 * len(grp), 30), dtype=np.float32)
            op = out.reshape(len(grp), 2, 30)
            for pi in range(len(grp)):
                a, b = l17_analyze.SITES[int(grp[pi])]
                for s0, s1 in slices:
                    op[pi, 0, s0 + a] = signal
                    op[pi, 0, s0 + b] = -signal
                    op[pi, 1, s0 + b] = signal
                    op[pi, 1, s0 + a] = -signal
            return out

        for mkey in ("qwen", "olmo2"):
            smap = meta["models"][mkey]["token_info"]["block2_set_slices"]
            prim_sl = [tuple(smap[s]) for s in l17_analyze.L9_PRIMARY_SETS]
            for blk in ("block2", "block3"):
                for met in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
                    arrs[f"{mkey}__{blk}__unpatched__{met}"] = np.zeros((1, 30), dtype=np.float32)
            b2_arms = meta["models"][mkey]["arms"]["block2_wording_blind"]
            b3_arms = meta["models"][mkey]["arms"]["block3_branch_ref"]
            for met in ("tail_mean_lp", "tail_sum_lp", "full_mean_lp", "full_sum_lp"):
                buf2 = np.zeros((len(b2_arms), 2 * len(grp), 30), dtype=np.float32)
                for idx, an in enumerate(b2_arms):
                    if an in ("colon_cascade__topo_live", "frame_transport__topo_live"):
                        buf2[idx] = _synth(prim_sl, +2.0)
                    elif an in ("colon_cascade__topo_live_swap", "frame_transport__topo_live_swap"):
                        buf2[idx] = _synth(prim_sl, -2.0)
                arrs[f"{mkey}__block2_wording_blind__{met}"] = buf2

                buf3 = np.zeros((len(b3_arms), 2 * len(grp), 30), dtype=np.float32)
                for idx, an in enumerate(b3_arms):
                    if an == "topo_live__branch_single":
                        buf3[idx] = _synth(prim_sl, +2.0)
                    elif an == "topo_static_e2e__branch_single":
                        # 5 of 9 pairs correct -> 55.6% < 100% so topo_live strictly beats static_e2e
                        m_arr = _synth(prim_sl, +1.0)
                        m_arr[2 * 5:] = -m_arr[2 * 5:]
                        buf3[idx] = m_arr
                arrs[f"{mkey}__block3_branch_ref__{met}"] = buf3

        pdir = td / "synth_pass"
        pdir.mkdir()
        np.savez_compressed(pdir / "part_wording_blind.npz", **arrs)
        (pdir / "run_meta.json").write_text(json.dumps(meta))
        res_p = l17_analyze.analyze_run(pdir, bdir / "molecular_l17.npz", n_boot=199)
        assert res_p["gate_summary"]["passed"] == 6, f"Expected 6/6 PASS, got {res_p['gates']}"

        # Kill regression 1: W2 fails when colon_single also hits 100% (no matched full_mean_lp gain)
        arrs_k1 = dict(arrs)
        i_col = meta["models"]["qwen"]["arms"]["block2_wording_blind"].index("colon_single__topo_live")
        i_ft = meta["models"]["qwen"]["arms"]["block2_wording_blind"].index("frame_transport__topo_live")
        arrs_k1["qwen__block2_wording_blind__full_mean_lp"] = arrs["qwen__block2_wording_blind__full_mean_lp"].copy()
        arrs_k1["qwen__block2_wording_blind__full_mean_lp"][i_col] = arrs_k1["qwen__block2_wording_blind__full_mean_lp"][i_ft]
        k1 = td / "kill_w2"
        k1.mkdir()
        np.savez_compressed(k1 / "part_wording_blind.npz", **arrs_k1)
        (k1 / "run_meta.json").write_text(json.dumps(meta))
        rk1 = l17_analyze.analyze_run(k1, bdir / "molecular_l17.npz", n_boot=199)
        assert not rk1["gates"]["W2"]["pass"]
        assert not rk1["gates"]["W2"]["checks"]["matched_full_minus_colon_single_ci_lb_gt_04"]

        # Kill regression 2: W5 fails when topo_static_e2e matches topo_live
        arrs_k2 = dict(arrs)
        i_lv = meta["models"]["qwen"]["arms"]["block3_branch_ref"].index("topo_live__branch_single")
        i_st = meta["models"]["qwen"]["arms"]["block3_branch_ref"].index("topo_static_e2e__branch_single")
        arrs_k2["qwen__block3_branch_ref__tail_mean_lp"] = arrs["qwen__block3_branch_ref__tail_mean_lp"].copy()
        arrs_k2["qwen__block3_branch_ref__tail_mean_lp"][i_st] = arrs_k2["qwen__block3_branch_ref__tail_mean_lp"][i_lv]
        k2 = td / "kill_w5"
        k2.mkdir()
        np.savez_compressed(k2 / "part_wording_blind.npz", **arrs_k2)
        (k2 / "run_meta.json").write_text(json.dumps(meta))
        rk2 = l17_analyze.analyze_run(k2, bdir / "molecular_l17.npz", n_boot=199)
        assert not rk2["gates"]["W5"]["pass"]

        # Kill regression 3: molecular_l17.npz SHA tamper rejected
        bad_meta = json.loads(json.dumps(meta))
        bad_meta["bundle_lock"]["molecular_l17_sha256"] = "0" * 64
        k3 = td / "kill_sha"
        k3.mkdir()
        np.savez_compressed(k3 / "part_wording_blind.npz", **arrs)
        (k3 / "run_meta.json").write_text(json.dumps(bad_meta))
        try:
            l17_analyze.analyze_run(k3, bdir / "molecular_l17.npz", n_boot=99)
            raise AssertionError("Expected SHA mismatch ValueError")
        except ValueError:
            pass
    print("  [PASS] test_end_to_end_runner_analyzer_and_gate_regressions (byte-exact replay, 0.0 b4, 6/6 PASS + W2/W5/SHA kills)")


def main() -> None:
    print("Running M2D-L17 CPU test suite...")
    test_generic_clauses_disjoint_and_dual_tokenizers()
    test_parity_field_and_cascade_real_tiny_models()
    test_rank2_field_einsum_exact_equivalence()
    test_end_to_end_runner_analyzer_and_gate_regressions()
    print("ALL 4 M2D-L17 CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
