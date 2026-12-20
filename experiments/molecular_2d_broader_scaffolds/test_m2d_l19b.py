"""Comprehensive CPU unit, invariance, lexical-safety, & mock-model end-to-end tests for M2D-L19B."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_broader_scaffolds.analyze import analyze_run
from experiments.molecular_2d_broader_scaffolds.prepare import (
    NEW_BROADER_BASE_FAM,
    NEW_BROADER_BASE_NEU,
    OLD_BROADER_BASE_FAM,
    OLD_BROADER_BASE_NEU,
    apply_anchor_standardizer,
    build_texts_payload,
    compute_count_glob_similarity_block,
    compute_ring_spectral_similarity_block,
    compute_sealed_code_sha256,
    count_all_broader_family_motifs,
    extract_ring_spectral_features,
    fit_anchor_standardizer,
    parse_and_verify_broader_mol_cross_family_unique,
    verify_wording_safety,
)
from experiments.molecular_2d_broader_scaffolds.run_gpu import (
    TAU_PRIMARY,
    compute_routing_and_gamma,
    digest,
    resolve_execution_provenance,
    run_experiment,
)
from experiments.molecular_2d_wording_blind_v2.prepare import (
    BROADER_FAMILIAR_SENTS,
    BROADER_GENERIC_ATLAS_CLAUSES,
    BROADER_PROMPTS,
    parse_and_verify_broader_mol,
    verify_broader_pair_obj,
)


def test_ring_spectral_invariance_and_physics() -> None:
    # 1. Verify strictly label-blind signature (takes ONLY SMILES strings, zero labels or family flags)
    sig = list(inspect.signature(extract_ring_spectral_features).parameters.keys())
    assert sig == ["smiles_list"], f"Unexpected feature extractor signature: {sig}"

    # 2. Diverse molecules: methyl, methoxy, pyridyl (isomer pairs with identical formula & exact mass!),
    #    halogenated phenyl (generality check), plus aliphatic / 5-ring non-6-arom edge cases!
    isomer_pairs = [
        ("methyl", 2, 4, "Cc1ccccc1C(=O)Nc1ccc(C(=O)N2CCOCC2)cc1", "Cc1ccc(C(=O)Nc2ccc(C(=O)N3CCOCC3)cc2)cc1"),
        ("methoxy", 2, 3, "COc1ccccc1C(=O)Nc1ccc(C(=O)N2CCOCC2)cc1", "COc1cccc(C(=O)Nc2ccc(C(=O)N3CCOCC3)cc2)c1"),
        ("pyridyl", 2, 4, "O=C(Nc1ccc(N2CCOCC2)cc1)c1ccccn1", "O=C(Nc1ccc(N2CCOCC2)cc1)c1ccncc1"),
    ]
    all_smis: list[str] = []
    for fam, p1, p2, s1, s2 in isomer_pairs:
        r1 = parse_and_verify_broader_mol(s1, fam, p1)
        r2 = parse_and_verify_broader_mol(s2, fam, p2)
        assert r1 is not None and r2 is not None
        pair = verify_broader_pair_obj(r1, r2, 1, 2)
        assert pair is not None
        # Confirm identical molecular formula & exact mass (zero MolWt/formula shortcut possible)
        assert rdMolDescriptors.CalcMolFormula(r1["mol"]) == rdMolDescriptors.CalcMolFormula(r2["mol"])
        assert abs(rdMolDescriptors.CalcExactMolWt(r1["mol"]) - rdMolDescriptors.CalcExactMolWt(r2["mol"])) < 1e-12
        all_smis.extend([s1, s2])

    # Add halogenated benzene pair + aliphatic cyclohexane + 5-ring furan edge cases
    all_smis.extend([
        "Fc1ccccc1C(=O)Nc1ccccc1",
        "Fc1ccc(C(=O)Nc2ccccc2)cc1",
        "C1CCCCC1",
        "c1ccoc1C(=O)N",
    ])

    ap, tt, gg, rs = extract_ring_spectral_features(all_smis)
    assert ap.shape == (10, 2048) and tt.shape == (10, 2048) and gg.shape == (10, 40) and rs.shape == (10, 24)
    assert np.all(np.isfinite(ap)) and np.all(np.isfinite(tt)) and np.all(np.isfinite(gg)) and np.all(np.isfinite(rs))

    # Every positional isomer pair (methyl, methoxy, pyridyl, AND halogen!) must be cleanly separated in ring_spec!
    for pair_idx in range(4):
        i0, i1 = 2 * pair_idx, 2 * pair_idx + 1
        diff_rs = float(np.linalg.norm(rs[i0] - rs[i1]))
        assert diff_rs > 0.5, f"Expected strong ring_spec separation for isomer pair {pair_idx}, got {diff_rs}"

    # Verify leaf 2-site cyclic-arc distribution directly captures ortho/meta/para universally across all 4 families:
    # Pair 0 (methyl 2 vs 4): dC=1 vs dC=3
    assert rs[0, 0] == 1.0 and rs[1, 2] == 1.0
    # Pair 1 (methoxy 2 vs 3): dC=1 vs dC=2
    assert rs[2, 0] == 1.0 and rs[3, 1] == 1.0
    # Pair 2 (pyridyl 2 vs 4): dC=1 vs dC=3 (identical ring_spec axis as methyl/methoxy/halogen!)
    assert rs[4, 0] == 1.0 and rs[5, 2] == 1.0
    # Pair 3 (halogen 2 vs 4): dC=1 vs dC=3
    assert rs[6, 0] == 1.0 and rs[7, 2] == 1.0
    # Aliphatic & 5-ring edge cases gracefully yield 0 in 6-arom ring_spec without crashing
    assert float(np.linalg.norm(rs[8])) == 0.0 and float(np.linalg.norm(rs[9])) == 0.0

    # 3. Exact 100% atom-order / non-canonical SMILES permutation invariance across 10 random renumberings!
    rng = np.random.default_rng(20261224)
    for _ in range(10):
        perm_smis = []
        for s in all_smis:
            m = Chem.MolFromSmiles(s)
            order = rng.permutation(m.GetNumAtoms()).tolist()
            m_p = Chem.RenumberAtoms(m, order)
            perm_smis.append(Chem.MolToSmiles(m_p, canonical=False))
        ap_p, tt_p, gg_p, rs_p = extract_ring_spectral_features(perm_smis)
        assert float(np.max(np.abs(ap - ap_p))) == 0.0
        assert float(np.max(np.abs(tt - tt_p))) == 0.0
        assert float(np.max(np.abs(gg - gg_p))) < 1e-10
        assert float(np.max(np.abs(rs - rs_p))) < 1e-10

    # 4. Verify zero-knob similarity kernel symmetry, range [0, 1], and unit diagonal
    gg_mu, gg_sd, gg_keep = fit_anchor_standardizer(gg)
    rs_mu, rs_sd, rs_keep = fit_anchor_standardizer(rs)
    gg_s = apply_anchor_standardizer(gg, gg_mu, gg_sd, gg_keep)
    rs_s = apply_anchor_standardizer(rs, rs_mu, rs_sd, rs_keep)
    K = compute_ring_spectral_similarity_block(
        ap, tt, gg_s, rs_s, ap, tt, gg_s, rs_s, float(2.0 * gg_s.shape[1]), float(2.0 * rs_s.shape[1])
    )
    assert K.shape == (10, 10)
    assert np.allclose(K, K.T, atol=1e-10)
    assert np.allclose(np.diag(K), 1.0, atol=1e-6)
    assert float(K.min()) >= -1e-12 and float(K.max()) <= 1.0 + 1e-12

    # 5. Ring-free count_glob kernel symmetry and range [0, 1]
    K_cg = compute_count_glob_similarity_block(ap, tt, gg_s, ap, tt, gg_s, float(2.0 * gg_s.shape[1]))
    assert K_cg.shape == (10, 10) and np.allclose(K_cg, K_cg.T, atol=1e-10) and np.allclose(np.diag(K_cg), 1.0, atol=1e-6)

    # 6. Cross-family motif uniqueness (Astra R1 P1-2 exact counterexample must be rejected!)
    ambig_m1 = "Cc1ccccc1NC(=O)c1ccncc1"
    ambig_m2 = "Cc1cccc(NC(=O)c2ccncc2)c1"
    assert len(count_all_broader_family_motifs(Chem.MolFromSmiles(ambig_m1))) == 2
    assert parse_and_verify_broader_mol_cross_family_unique(ambig_m1, "methyl", 2) is None
    assert parse_and_verify_broader_mol_cross_family_unique(ambig_m1, "pyridyl", 4) is None
    assert parse_and_verify_broader_mol_cross_family_unique(ambig_m2, "methyl", 3) is None
    # Single-motif valid pairs must pass cross-family uniqueness
    for fam, p1, p2, s1, s2 in isomer_pairs:
        assert parse_and_verify_broader_mol_cross_family_unique(s1, fam, p1) is not None
        assert parse_and_verify_broader_mol_cross_family_unique(s2, fam, p2) is not None
    print("[PASS] test_ring_spectral_invariance_and_physics")


def test_wording_lexical_disjointness_and_tokenizers() -> None:
    verify_wording_safety()
    texts = build_texts_payload()
    assert set(texts.keys()) == {"new_wording", "old_wording"}
    assert len(BROADER_GENERIC_ATLAS_CLAUSES) == 8

    # Check both cached Qwen2.5-7B and OLMo-2-1124-7B tokenizers if installed locally
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("[SKIP] tokenizers package not installed for BPE check")
        return

    import os
    hub = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")))
    checked = 0
    for pat in (
        "models--Qwen--Qwen2.5-7B/snapshots/*/tokenizer.json",
        "models--allenai--OLMo-2-1124-7B/snapshots/*/tokenizer.json",
    ):
        ms = list(hub.glob(pat))
        if not ms:
            continue
        tk = Tokenizer.from_file(str(ms[0]))
        if not hasattr(tk, "encode"):
            continue
        for wkey, neu, fams in (
            ("new_wording", NEW_BROADER_BASE_NEU, NEW_BROADER_BASE_FAM),
            ("old_wording", OLD_BROADER_BASE_NEU, OLD_BROADER_BASE_FAM),
        ):
            pb = tk.encode(neu, add_special_tokens=False).ids
            fbs = [tk.encode(fb, add_special_tokens=False).ids for fb in fams]
            for c in BROADER_GENERIC_ATLAS_CLAUSES:
                ci = tk.encode(c, add_special_tokens=False).ids
                assert tk.encode(neu + c, add_special_tokens=False).ids == pb + ci, f"BPE drift {wkey} neu+clause"
                for j, fb in enumerate(fams):
                    assert tk.encode(fb + c, add_special_tokens=False).ids == fbs[j] + ci, f"BPE drift {wkey} fam{j}+clause"
            for s_list in (*BROADER_PROMPTS.values(), BROADER_FAMILIAR_SENTS):
                for s in s_list:
                    fc = " " + s
                    assert tk.encode(neu + fc, add_special_tokens=False).ids == pb + tk.encode(fc, add_special_tokens=False).ids
        checked += 1
    print(f"[PASS] test_wording_lexical_disjointness_and_tokenizers (checked={checked} cached tokenizers)")


def test_norm_preservation_and_zero_gamma_clipping() -> None:
    rng = np.random.default_rng(77)
    M, D = 14, 32
    # Construct correlated frames with realistic alignment so gamma >= 1 and zero clipping (< 4.0)
    base_tri = rng.normal(size=(1, 3, D))
    base_tri -= base_tri.mean(axis=1, keepdims=True)
    hc_all = base_tri + 0.35 * rng.normal(size=(M, 3, D))
    hc_all -= hc_all.mean(axis=1, keepdims=True)
    rad_all = np.linalg.norm(hc_all, axis=-1).mean(axis=-1)
    h_neu = rng.normal(size=(M, D))
    h_neu_mean = h_neu.mean(axis=0)
    keys = h_neu - h_neu_mean[None, :]
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    atlas = {
        "h_neu_mean": h_neu_mean,
        "keys_unit": keys,
        "rad_all": rad_all,
        "hc_all": hc_all,
        "is_post_colon": np.arange(M) > 0,
    }
    q = rng.normal(size=(6, D))
    wp, gp, _, gs = compute_routing_and_gamma(q, atlas, tau=TAU_PRIMARY, post_only=True)
    assert float(np.max(np.abs(wp[:, 0]))) == 0.0
    assert np.allclose(wp.sum(axis=-1), 1.0, atol=1e-6)
    assert np.all(gp >= 1.0 - 1e-6)
    assert gs["n_capped"] == 0
    r_bar = wp.astype(np.float64) @ rad_all
    r_restored = np.linalg.norm(gp[:, None, None].astype(np.float64) * np.einsum("tm,mkd->tkd", wp.astype(np.float64), hc_all), axis=-1).mean(axis=-1)
    assert np.max(np.abs(r_restored - r_bar)) < 1e-4
    print("[PASS] test_norm_preservation_and_zero_gamma_clipping")


class _MockTokenizer:
    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<eos>": 0}
        self._inv: dict[int, str] = {0: "<eos>"}
        self.eos_token_id = 0
        self.pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        parts = []
        i = 0
        while i < len(text):
            if text[i] == "\n":
                parts.append("\n")
                i += 1
            else:
                j = i + 1
                while j < len(text) and text[j] not in " \n":
                    j += 1
                parts.append(text[i:j])
                i = j
        ids = []
        for p in parts:
            if p not in self._vocab:
                idx = len(self._vocab)
                self._vocab[p] = idx
                self._inv[idx] = p
            ids.append(self._vocab[p])
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._inv.get(int(i), "") for i in ids if not (skip_special_tokens and int(i) == 0))


class _MockBlock(nn.Module):
    def __init__(self, d: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = nn.Parameter(torch.randn(d, d, generator=g) * 0.08)

    def forward(self, h, **kwargs):
        c = torch.cumsum(h, dim=1) / torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype)[None, :, None]
        return (h + 0.15 * (c @ self.w),)


class _MockInner(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(777)
        self.emb = nn.Embedding(vocab_size, d)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, d, generator=g))
        self.layers = nn.ModuleList([_MockBlock(d, 100 + i) for i in range(n_layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
        h = self.emb(input_ids)
        for blk in self.layers:
            h = blk(h)[0]
        h = self.norm(h)
        return type("Out", (), {"last_hidden_state": h})()


class _MockCausalLM(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d})()
        self.model = _MockInner(vocab_size, d, n_layers)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        g = torch.Generator().manual_seed(999)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.2)

    def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache, return_dict=return_dict).last_hidden_state
        return type("Out", (), {"logits": self.lm_head(h)})()


def test_mock_end_to_end_and_deterministic_replay() -> None:
    rng = np.random.default_rng(20261224)
    texts_payload = build_texts_payload()
    # Keep 2 generic clauses for compact fast mock test
    for wk in ("new_wording", "old_wording"):
        texts_payload[wk]["generic_atlas_clauses"] = list(BROADER_GENERIC_ATLAS_CLAUSES[:2])

    n_ref, n_cal, n_test, dim = 36, 18, 18, 16
    cells = np.tile(np.arange(9, dtype=np.int32), 2)
    groups = cells // 3
    fams = cells % 3

    def _rand_unit(n: int, d: int) -> np.ndarray:
        x = rng.normal(size=(n, d)).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    mol_out = {
        "ref_ring_live": _rand_unit(n_ref, dim),
        "cal_ring_live": _rand_unit(2 * n_cal, dim),
        "l19_ring_live": _rand_unit(2 * n_test, dim),
        "l18_ring_live": _rand_unit(2 * n_test, dim),
        "ref_ring_static_e2e": _rand_unit(n_ref, dim),
        "cal_ring_static_e2e": _rand_unit(2 * n_cal, dim),
        "l19_ring_static_e2e": _rand_unit(2 * n_test, dim),
        "l18_ring_static_e2e": _rand_unit(2 * n_test, dim),
        "ref_count_glob_live": _rand_unit(n_ref, dim),
        "cal_count_glob_live": _rand_unit(2 * n_cal, dim),
        "l19_count_glob_live": _rand_unit(2 * n_test, dim),
        "l18_count_glob_live": _rand_unit(2 * n_test, dim),
        "ref_old_gen_live": _rand_unit(n_ref, dim),
        "cal_old_gen_live": _rand_unit(2 * n_cal, dim),
        "l19_old_gen_live": _rand_unit(2 * n_test, dim),
        "l18_old_gen_live": _rand_unit(2 * n_test, dim),
        "ref_desc": rng.normal(size=(n_ref, 15)).astype(np.float32),
        "cal_desc": rng.normal(size=(2 * n_cal, 15)).astype(np.float32),
        "l19_desc": rng.normal(size=(2 * n_test, 15)).astype(np.float32),
        "l18_desc": rng.normal(size=(2 * n_test, 15)).astype(np.float32),
        "cal_group": groups,
        "cal_family": fams,
        "cal_cell": cells,
        "l19_group": groups,
        "l19_family": fams,
        "l19_cell": cells,
        "l18_group": groups,
        "l18_family": fams,
        "l18_cell": cells,
    }

    tok = _MockTokenizer()
    for wk in ("new_wording", "old_wording"):
        tok.encode(texts_payload[wk]["base_neutral_prefix"])
        for p in texts_payload[wk]["base_calibration_prompts"]:
            tok.encode(p)
        for c in texts_payload[wk]["generic_atlas_clauses"]:
            tok.encode(c)
        for lst in texts_payload[wk]["continuations"].values():
            for s in lst:
                tok.encode(s)
    tok.encode(" The two groups occupy adjacent carbons of the ring.")
    tok.encode(" The two groups occupy opposite carbons of the ring.")

    vocab_sz = len(tok._vocab) + 16
    m_q = _MockCausalLM(vocab_sz, 24, 23).eval()
    m_o = _MockCausalLM(vocab_sz, 24, 26).eval()

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "bundle"
        odir = Path(td) / "raw"
        bdir.mkdir()
        mp = bdir / "molecular_l19b.npz"
        tp = bdir / "texts.json"
        np.savez_compressed(mp, **mol_out)
        tp.write_text(json.dumps(texts_payload))
        lock = {
            "experiment": "M2D-L19B",
            "tier": "PRELIMINARY / EXPLORATORY",
            "commit": "0" * 40,
            "dirty": False,
            "protocol_sha256": "a" * 64,
            "code_sha256": compute_sealed_code_sha256(ROOT),
            "molecular_l19b_sha256": digest(mp),
            "l19_fresh_stats": {"n_fresh_pairs": n_test},
            "manifold_diagnostics": {},
            "models": {
                "qwen": {"repo": "mock/qwen", "revision": "mock"},
                "olmo2": {"repo": "mock/olmo2", "revision": "mock"},
            },
        }
        lp = bdir / "lock.json"
        lp.write_text(json.dumps(lock))
        manifest = {"molecular_l19b.npz": digest(mp), "texts.json": digest(tp), "lock.json": digest(lp)}
        (bdir / "manifest.json").write_text(json.dumps(manifest))

        run_experiment(
            bdir,
            odir,
            device="cpu",
            batch_size=6,
            execution_commit="0" * 40,
            allow_dirty=True,
            enforce_zero_gamma_clip=True,
            model_tok_map={"qwen": (m_q, tok), "olmo2": (m_o, tok)},
        )
        res1 = analyze_run(odir, mp, n_boot=99)
        res2 = analyze_run(odir, mp, n_boot=99)
        assert json.dumps(res1, sort_keys=True) == json.dumps(res2, sort_keys=True)

        assert set(res1["gates"].keys()) == {"T1_Qwen", "T1_OLMo2", "T2_Qwen", "T2_OLMo2", "R1_Qwen", "R2_OLMo2"}
        assert len(res1["gates"]["T1_Qwen"]["checks"]) == 9
        assert len(res1["gates"]["T2_Qwen"]["checks"]) == 14
        assert len(res1["gates"]["R1_Qwen"]["checks"]) == 4
        assert res1["overall_two_tier_verdict"] in {
            "TIER_2_FULL_MASTERY_BOTH",
            "TIER_2_SINGLE_MODEL_PLUS_TIER_1_BOTH",
            "TIER_1_CAUSAL_SIGNAL_BOTH",
            "PARTIAL_SINGLE_MODEL",
            "NULL_NO_CAUSAL_SIGNAL",
        }

        for mk in ("qwen", "olmo2"):
            assert len(res1["models"][mk]["arms"]["l19_fresh"]) == 16
            assert len(res1["models"][mk]["arms"]["l18_broader"]) == 6
            # Verify zero gamma clipping on both wordings
            for wk in ("new_wording", "old_wording"):
                gd = res1["models"][mk]["gamma_diagnostics"][wk]
                assert gd["post_only"]["total_capped"] == 0
                assert gd["with_colon"]["total_capped"] == 0
            # Verify exact per-(mol,tok) L2 norm matching <= 1e-5
            fn = res1["models"][mk]["field_norm_diagnostics"]["l19_fresh"]
            assert abs(fn["dyn_post_only__topo_ring_live"] - fn["const_post_only__topo_ring_live"]) < 1e-5
            assert abs(fn["dyn_post_only__topo_ring_live_swap"] - fn["const_post_only__topo_ring_live_swap"]) < 1e-5
            nm = res1["models"][mk]["norm_match_diagnostics"]["l19_fresh"]
            assert nm["const_post_only__topo_ring_live"] <= 1e-5
            assert nm["const_post_only__topo_ring_live_swap"] <= 1e-5
            assert "ring_spec_minus_count_glob_ind" in res1["models"][mk]["contrasts"]["l19_fresh"]
            assert "count_glob_minus_old_gen_ind" in res1["models"][mk]["contrasts"]["l19_fresh"]
            # Verify complete 2x2 attribution tables (pooled + by_family + by_contrast) on BOTH panels
            for pk in ("l19_fresh", "l18_broader"):
                a2 = res1["models"][mk]["attribution_2x2"][pk]
                assert set(a2["cells"].keys()) == {
                    "old_wording__old_kernel",
                    "old_wording__new_kernel",
                    "new_wording__old_kernel",
                    "new_wording__new_kernel",
                }
                assert "pure_mol_gain_at_new_wording" in a2["diffs_ind"]
                assert "pure_wording_gain_at_new_kernel" in a2["diffs_ind"]
                assert "interaction_synergy" in a2["diffs_ind"]
                assert set(a2["by_family"].keys()) == {"methyl", "methoxy", "pyridyl"}
                assert set(a2["by_contrast"].keys()) == {"2-3", "2-4", "3-4"}
                for grp_dict in (*a2["by_family"].values(), *a2["by_contrast"].values()):
                    assert len(grp_dict["diffs_ind"]) == 6 and len(grp_dict["diffs_ass"]) == 6
                assert "living_minus_static_e2e_ind" in res1["models"][mk]["contrasts"][pk]

        # Provenance enforcement tests (Astra R1 P1-3)
        real_code = compute_sealed_code_sha256(ROOT)
        good_lock = {"commit": "a" * 40, "code_sha256": real_code}
        p_exp = resolve_execution_provenance("a" * 40, good_lock, allow_dirty=False, force_no_git=True)
        assert p_exp["provenance_mode"] == "exported_bundle_sha_verified"
        # Mismatched commit in exported mode must fail
        try:
            resolve_execution_provenance("b" * 40, good_lock, allow_dirty=False, force_no_git=True)
            raise AssertionError("Expected RuntimeError on mismatched commit")
        except RuntimeError:
            pass
        # Mismatched code digest in exported mode must fail
        bad_code = dict(real_code)
        bad_code["experiments/molecular_2d_broader_scaffolds/run_gpu.py"] = "0" * 64
        try:
            resolve_execution_provenance("a" * 40, {"commit": "a" * 40, "code_sha256": bad_code}, allow_dirty=False, force_no_git=True)
            raise AssertionError("Expected RuntimeError on mismatched code_sha256")
        except RuntimeError:
            pass
        # Mismatched --execution-commit vs real Git HEAD must fail (cannot bypass git check!)
        try:
            resolve_execution_provenance("0" * 40, {"commit": "0" * 40, "code_sha256": real_code}, allow_dirty=False, force_no_git=False)
            raise AssertionError("Expected RuntimeError when --execution-commit disagrees with Git HEAD or tree is dirty")
        except RuntimeError:
            pass
    print("[PASS] test_mock_end_to_end_and_deterministic_replay")


def test_zero_workstation_path_leaks() -> None:
    forbidden = ["/" + seg + "/" for seg in ("Users", "Volumes", "home", "tmp")]
    checked = 0
    for p in sorted(HERE.iterdir()):
        if not p.is_file() or p.suffix not in (".py", ".md", ".json"):
            continue
        txt = p.read_text()
        for pat in forbidden:
            assert pat not in txt, f"Workstation path leak {pat!r} found in {p.name}"
        checked += 1
    assert checked == 5, f"Expected 5 experiment files, checked {checked}"
    print(f"[PASS] test_zero_workstation_path_leaks (checked={checked} files)")


def main() -> None:
    test_ring_spectral_invariance_and_physics()
    test_wording_lexical_disjointness_and_tokenizers()
    test_norm_preservation_and_zero_gamma_clipping()
    test_mock_end_to_end_and_deterministic_replay()
    test_zero_workstation_path_leaks()
    print("\nALL 5 M2D-L19B CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
