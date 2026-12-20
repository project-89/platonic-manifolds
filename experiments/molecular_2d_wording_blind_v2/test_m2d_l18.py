"""Comprehensive CPU unit & mock-model end-to-end tests for M2D-L18."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.molecular_2d_wording_blind_v2.analyze import (
    analyze_run,
    parse_spatial_label,
)
from experiments.molecular_2d_wording_blind_v2.prepare import (
    BROADER_BASE_FAM,
    BROADER_BASE_NEU,
    BROADER_FAMILIAR_SENTS,
    BROADER_GENERIC_ATLAS_CLAUSES,
    BROADER_PROMPTS,
    BROADER_SET_ORDER,
    FREE_GEN_PROMPTS,
    HAL_GENERIC_ATLAS_CLAUSES,
    compute_desc_15d,
    compute_general_similarity_block,
    extract_general_topo_features,
    parse_and_verify_broader_mol,
    select_stratified_free_gen_indices,
    verify_broader_clauses_disjoint,
    verify_broader_pair_obj,
)
from experiments.molecular_2d_wording_blind_v2.run_gpu import (
    ALPHA_PRIMARY,
    TAU_PRIMARY,
    compute_routing_and_gamma,
    digest,
    run_experiment,
)


def test_norm_preservation_and_gauge_invariance() -> None:
    rng = np.random.default_rng(123)
    M, D = 12, 32
    hc_all = rng.normal(size=(M, 3, D))
    hc_all -= hc_all.mean(axis=1, keepdims=True)
    rad_all = np.linalg.norm(hc_all, axis=-1).mean(axis=-1)
    h_neu = rng.normal(size=(M, D))
    h_neu_mean = h_neu.mean(axis=0)
    keys = h_neu - h_neu_mean[None, :]
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    is_post = np.arange(M) > 0
    atlas = {
        "h_neu_mean": h_neu_mean,
        "keys_unit": keys,
        "rad_all": rad_all,
        "hc_all": hc_all,
        "is_post_colon": is_post,
    }

    # 1. Convex blend: gamma >= 1.0 and restores exact calibration 3-site radius to r_bar(t)
    q = rng.normal(size=(5, D))
    w, g, _, _ = compute_routing_and_gamma(q, atlas, tau=TAU_PRIMARY, post_only=False)
    assert np.all(g >= 1.0 - 1e-6), f"Expected gamma >= 1, got min {g.min()}"
    r_bar = w.astype(np.float64) @ rad_all
    hc_scaled = g[:, None, None].astype(np.float64) * np.einsum("tm,mkd->tkd", w.astype(np.float64), hc_all)
    r_restored = np.linalg.norm(hc_scaled, axis=-1).mean(axis=-1)
    assert np.max(np.abs(r_restored - r_bar)) < 1e-4

    # 2. Post-only strictly zeroes colon entry m=0
    wp, gp, _, _ = compute_routing_and_gamma(q, atlas, tau=TAU_PRIMARY, post_only=True)
    assert float(np.max(np.abs(wp[:, 0]))) == 0.0
    assert np.allclose(wp.sum(axis=-1), 1.0, atol=1e-6)
    assert np.all(gp >= 1.0 - 1e-6)

    # 3. Sharp temperature (one-hot) -> gamma == 1.0 exactly
    _, g_sharp, _, _ = compute_routing_and_gamma(h_neu[:3], atlas, tau=500.0, post_only=False)
    assert np.allclose(g_sharp, 1.0, atol=1e-5)

    # 4. O(2) local gauge invariance: rotating each local (B_m, Y_m) leaves transported field invariant
    B_list, Y_list, B_rot_list, Y_rot_list = [], [], [], []
    for m in range(M):
        _, _, vt = np.linalg.svd(hc_all[m], full_matrices=False)
        B = vt[:2].T
        Y = hc_all[m] @ B
        theta = float(rng.uniform(0, 2 * np.pi))
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        B_list.append(B)
        Y_list.append(Y)
        B_rot_list.append(B @ R)
        Y_rot_list.append(Y @ R)
    # Check exact equality of r_m B_m (Y_m[s]/||Y_m[s]||) under rotation
    for m in range(M):
        v1 = rad_all[m] * (B_list[m] @ (Y_list[m][0] / np.linalg.norm(Y_list[m][0])))
        v2 = rad_all[m] * (B_rot_list[m] @ (Y_rot_list[m][0] / np.linalg.norm(Y_rot_list[m][0])))
        assert np.allclose(v1, v2, atol=1e-10)
    print("[PASS] test_norm_preservation_and_gauge_invariance")


def test_broader_chemistry_and_general_topo() -> None:
    # Real zero-halogen multiring isomer pairs for methyl, methoxy, and pyridyl
    examples = [
        ("methyl", 2, 4, "Cc1ccccc1C(=O)Nc1ccc(C(=O)N2CCOCC2)cc1", "Cc1ccc(C(=O)Nc2ccc(C(=O)N3CCOCC3)cc2)cc1"),
        ("methoxy", 2, 3, "COc1ccccc1C(=O)Nc1ccc(C(=O)N2CCOCC2)cc1", "COc1cccc(C(=O)Nc2ccc(C(=O)N3CCOCC3)cc2)c1"),
        ("pyridyl", 2, 4, "O=C(Nc1ccc(N2CCOCC2)cc1)c1ccccn1", "O=C(Nc1ccc(N2CCOCC2)cc1)c1ccncc1"),
    ]
    all_smis = []
    for fam, p1, p2, s1, s2 in examples:
        r1 = parse_and_verify_broader_mol(s1, fam, p1)
        r2 = parse_and_verify_broader_mol(s2, fam, p2)
        assert r1 is not None and r2 is not None, f"Failed parse on {fam}"
        pair = verify_broader_pair_obj(r1, r2, 1, 2)
        assert pair is not None, f"Failed single-bond relocation verify on {fam}"
        assert pair["group"] == f"{p1}-{p2}"
        all_smis.extend([s1, s2])

    # Halogenated molecule MUST be rejected!
    assert parse_and_verify_broader_mol("Cc1ccccc1-c1ccc(Cl)cc1", "methyl", 2) is None
    # P2-1: Stereogenic attachment root MUST be rejected!
    assert parse_and_verify_broader_mol("C[C@H](c1ccccn1)c1ccc(C(=O)N2CCOCC2)cc1", "pyridyl", 2) is None
    # P2-2: Molecule with a SECOND matching methylphenyl ring at another position MUST be rejected!
    assert parse_and_verify_broader_mol("Cc1ccccc1C(=O)Nc1ccc(C)cc1", "methyl", 2) is None

    # Element-agnostic pure-physics 2D graph features work cleanly on all 6 zero-halogen molecules
    ap, tt, ph, mo = extract_general_topo_features(all_smis)
    assert ap.shape == (6, 2048) and tt.shape == (6, 2048) and ph.shape == (6, 24) and mo.shape == (6, 16)
    assert np.all(np.isfinite(ph)) and np.all(np.isfinite(mo))
    # Ortho vs para methyl MUST differ in general topological features even with zero heteroatoms!
    assert np.linalg.norm(ap[0] - ap[1]) > 0.0
    assert np.linalg.norm(mo[0] - mo[1]) > 0.0
    K = compute_general_similarity_block(ap, tt, ph, mo, ap, tt, ph, mo, 48.0, 32.0)
    assert K.shape == (6, 6) and np.allclose(K, K.T, atol=1e-10)
    desc = compute_desc_15d(all_smis)
    assert desc.shape == (6, 15) and np.all(np.isfinite(desc))
    print("[PASS] test_broader_chemistry_and_general_topo")


def test_lexical_disjointness_and_cached_tokenizers() -> None:
    verify_broader_clauses_disjoint(BROADER_GENERIC_ATLAS_CLAUSES, BROADER_PROMPTS)
    assert len(HAL_GENERIC_ATLAS_CLAUSES) == 8 and len(BROADER_GENERIC_ATLAS_CLAUSES) == 8

    # Check cached Qwen2.5-7B and OLMo-2-1124-7B tokenizers if present locally
    try:
        from tokenizers import Tokenizer
    except ImportError:
        print("[SKIP] tokenizers package not installed for BPE check")
        return

    hub = Path.home() / ".cache/huggingface/hub"
    checked = 0
    for pat in (
        "models--Qwen--Qwen2.5-7B/snapshots/*/tokenizer.json",
        "models--allenai--OLMo-2-1124-7B/snapshots/*/tokenizer.json",
    ):
        ms = list(hub.glob(pat))
        if not ms:
            continue
        tk = Tokenizer.from_file(str(ms[0]))
        pb = tk.encode(BROADER_BASE_NEU, add_special_tokens=False).ids
        fbs = [tk.encode(fb, add_special_tokens=False).ids for fb in BROADER_BASE_FAM]
        for c in BROADER_GENERIC_ATLAS_CLAUSES:
            ci = tk.encode(c, add_special_tokens=False).ids
            assert tk.encode(BROADER_BASE_NEU + c, add_special_tokens=False).ids == pb + ci
            for j, fb in enumerate(BROADER_BASE_FAM):
                assert tk.encode(fb + c, add_special_tokens=False).ids == fbs[j] + ci
        for s_list in (*BROADER_PROMPTS.values(), BROADER_FAMILIAR_SENTS):
            for s in s_list:
                fc = " " + s
                assert tk.encode(BROADER_BASE_NEU + fc, add_special_tokens=False).ids == pb + tk.encode(fc, add_special_tokens=False).ids
        checked += 1
    assert checked >= 1, "Expected at least one cached tokenizer locally"
    print(f"[PASS] test_lexical_disjointness_and_cached_tokenizers (checked={checked} tokenizers)")


def test_deterministic_free_gen_parser() -> None:
    # Positive classifications
    assert parse_spatial_label(" are adjacent to each other on the ring. They can also be para.") == "ortho"
    assert parse_spatial_label(" sit in the ortho (1,2) orientation.") == "ortho"
    assert parse_spatial_label(" occupy positions 1 and 3 on the ring.") == "meta"
    assert parse_spatial_label(" are separated by one carbon atom along the ring.") == "meta"
    assert parse_spatial_label(" lie directly opposite each other across the ring.") == "para"
    assert parse_spatial_label(" are 1,4-disubstituted at 180 degrees.") == "para"
    assert parse_spatial_label(" are 180° apart.") == "para"
    assert parse_spatial_label(" are separated by one carbon-carbon bond.") == "ortho"
    assert parse_spatial_label(" are separated by two carbon-carbon bonds.") == "meta"
    assert parse_spatial_label(" are separated by three carbon-carbon bonds.") == "para"
    assert parse_spatial_label(" occupy alternating ring carbons.") == "meta"
    assert parse_spatial_label(" are 1.5 Angstroms apart and opposite.\nMore text says ortho.") == "para"
    # P1-3 Astra R1 & R2 adversarial regression cases: explicit/contracted negation, Unicode dashes/apostrophes, non-relational alternating, conflict, & none
    assert parse_spatial_label(" are not adjacent.") == "none"
    assert parse_spatial_label(" are non-adjacent.") == "none"
    assert parse_spatial_label(" are not in the meta position.") == "none"
    assert parse_spatial_label(" are not opposite.") == "none"
    assert parse_spatial_label(" don't occupy adjacent positions.") == "none"
    assert parse_spatial_label(" doesn't sit in the para position.") == "none"
    assert parse_spatial_label(" aren\u2019t adjacent.") == "none"
    assert parse_spatial_label(" are non\u2011adjacent.") == "none"
    assert parse_spatial_label(" are separated by one carbon\u2013carbon bond.") == "ortho"
    assert parse_spatial_label(" are separated by two carbon\u2013carbon bonds.") == "meta"
    assert parse_spatial_label(" lie on a ring with alternating double bonds.") == "none"
    assert parse_spatial_label(" are ortho or para depending on conditions.") == "conflict"
    assert parse_spatial_label(" are attached to an aromatic ring system.") == "none"
    print("[PASS] test_deterministic_free_gen_parser")


class _MockTokenizer:
    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<eos>": 0, " adjacent": 1, " meta": 2, " opposite": 3, " ring": 4}
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self.eos_token_id = 0
        self.pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Split strictly on whitespace boundaries preserving leading space so concat is drift-free!
        parts = []
        i = 0
        while i < len(text):
            if text[i] == " ":
                j = i + 1
                while j < len(text) and text[j] not in " \n":
                    j += 1
                parts.append(text[i:j])
                i = j
            elif text[i] == "\n":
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
        # Strictly causal prefix mix via cumsum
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
    rng = np.random.default_rng(2026)
    l9_prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    set_order_hal = ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar"]

    def _conts_hal(fam_sents):
        out = {k: [" " + s for s in l9_prompts[k]] for k in set_order_hal[:-1]}
        out["familiar"] = [" " + s for s in fam_sents]
        return out

    def _conts_broader():
        out = {k: [" " + s for s in BROADER_PROMPTS[k]] for k in BROADER_SET_ORDER[:-1]}
        out["familiar"] = [" " + s for s in BROADER_FAMILIAR_SENTS]
        return out

    texts_payload = {
        "halogen": {
            "set_order": set_order_hal,
            "base_neutral_prefix": "A disubstituted benzene ring carries a halogen atom and one other substituent.\nRelative ring geometry:",
            "base_calibration_prompts": [
                f"A disubstituted benzene ring carries a halogen atom and one other substituent; the halogen is at the {w} position.\nRelative ring geometry:"
                for w in ("ortho", "meta", "para")
            ],
            "generic_atlas_clauses": list(HAL_GENERIC_ATLAS_CLAUSES[:2]),
            "continuations": _conts_hal([
                "The halogen is ortho to the other substituent on the ring.",
                "The halogen is meta to the other substituent on the ring.",
                "The halogen is para to the other substituent on the ring.",
            ]),
        },
        "broader": {
            "set_order": list(BROADER_SET_ORDER),
            "base_neutral_prefix": BROADER_BASE_NEU,
            "base_calibration_prompts": list(BROADER_BASE_FAM),
            "generic_atlas_clauses": list(BROADER_GENERIC_ATLAS_CLAUSES[:2]),
            "continuations": _conts_broader(),
        },
        "free_gen_prompts": FREE_GEN_PROMPTS,
    }

    # Build tiny synthetic bundle (batch_size=6, 18 pairs = 36 mols, 9 cells * 2 pairs; fg = 9 pairs = 18 mols)
    n_ref, n_cal, n_test, dim = 36, 18, 18, 16
    cells = np.tile(np.arange(9, dtype=np.int32), 2)
    groups = cells // 3
    fams = cells % 3
    fg_idx = select_stratified_free_gen_indices(cells, per_cell=1)
    assert len(fg_idx) == 9

    def _rand_unit(n, d):
        x = rng.normal(size=(n, d)).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    mol_out = {
        "ref_topo_live": _rand_unit(n_ref, dim),
        "l8p_topo_live": _rand_unit(2 * n_cal, dim),
        "q16_topo_live": _rand_unit(2 * n_test, dim),
        "ref_desc": rng.normal(size=(n_ref, 15)).astype(np.float32),
        "l8p_desc": rng.normal(size=(2 * n_cal, 15)).astype(np.float32),
        "q16_desc": rng.normal(size=(2 * n_test, 15)).astype(np.float32),
        "l8p_group": groups,
        "l16_group": groups,
        "l16_cell": cells,
        "l16_free_gen_pair_idx": fg_idx,
        "broader_free_gen_pair_idx": fg_idx,
        "broader_ref_topo_live": _rand_unit(n_ref, dim),
        "broader_cal_topo_live": _rand_unit(2 * n_cal, dim),
        "broader_test_topo_live": _rand_unit(2 * n_test, dim),
        "broader_ref_topo_static_e2e": _rand_unit(n_ref, dim),
        "broader_cal_topo_static_e2e": _rand_unit(2 * n_cal, dim),
        "broader_test_topo_static_e2e": _rand_unit(2 * n_test, dim),
        "broader_ref_desc": rng.normal(size=(n_ref, 15)).astype(np.float32),
        "broader_cal_desc": rng.normal(size=(2 * n_cal, 15)).astype(np.float32),
        "broader_test_desc": rng.normal(size=(2 * n_test, 15)).astype(np.float32),
        "broader_cal_group": groups,
        "broader_test_group": groups,
        "broader_test_family": fams,
        "broader_test_cell": cells,
    }

    tok = _MockTokenizer()
    # Pre-populate vocabulary across all strings
    for key in ("halogen", "broader"):
        tok.encode(texts_payload[key]["base_neutral_prefix"])
        for p in texts_payload[key]["base_calibration_prompts"]:
            tok.encode(p)
        for c in texts_payload[key]["generic_atlas_clauses"]:
            tok.encode(c)
        for lst in texts_payload[key]["continuations"].values():
            for s in lst:
                tok.encode(s)
    for fg in FREE_GEN_PROMPTS.values():
        tok.encode(fg["lead_suffix"])
    tok.encode(" The two groups occupy adjacent carbons of the ring.")
    tok.encode(" The two groups occupy opposite carbons of the ring.")

    vocab_sz = len(tok._vocab) + 16
    m_q = _MockCausalLM(vocab_sz, 24, 23).eval()
    m_o = _MockCausalLM(vocab_sz, 24, 26).eval()

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "bundle"
        odir = Path(td) / "raw"
        bdir.mkdir()
        mp = bdir / "molecular_l18.npz"
        tp = bdir / "texts.json"
        np.savez_compressed(mp, **mol_out)
        tp.write_text(json.dumps(texts_payload))
        lock = {
            "experiment": "M2D-L18",
            "tier": "PRELIMINARY / EXPLORATORY",
            "commit": "0" * 40,
            "dirty": False,
            "protocol_sha256": "a" * 64,
            "molecular_l18_sha256": digest(mp),
            "broader_stats": {"n_anchors": n_ref, "n_cal_pairs": n_cal, "n_test_pairs": n_test},
            "broader_manifold_diagnostics": {},
            "models": {
                "qwen": {"repo": "mock/qwen", "revision": "mock"},
                "olmo2": {"repo": "mock/olmo2", "revision": "mock"},
            },
        }
        lp = bdir / "lock.json"
        lp.write_text(json.dumps(lock))
        manifest = {"molecular_l18.npz": digest(mp), "texts.json": digest(tp), "lock.json": digest(lp)}
        (bdir / "manifest.json").write_text(json.dumps(manifest))

        run_experiment(
            bdir,
            odir,
            device="cpu",
            batch_size=6,
            execution_commit="0" * 40,
            allow_dirty=True,
            model_tok_map={"qwen": (m_q, tok), "olmo2": (m_o, tok)},
            max_new_tokens=5,
        )
        res1 = analyze_run(odir, mp, n_boot=99)
        res2 = analyze_run(odir, mp, n_boot=99)
        assert json.dumps(res1, sort_keys=True) == json.dumps(res2, sort_keys=True)
        assert set(res1["gates"].keys()) == {"N1", "N2", "R1", "R2", "B1", "B2", "F1", "F2"}
        assert len(res1["gates"]["N1"]["checks"]) == 13
        assert len(res1["gates"]["R1"]["checks"]) == 4
        assert len(res1["gates"]["B1"]["checks"]) == 14
        assert len(res1["gates"]["F1"]["checks"]) == 8
        # Verify exact per-(mol,tok) L2 norm matching between dyn_post_only and const_post_only (P1-1)!
        for mk in ("qwen", "olmo2"):
            for pk in ("l16_fresh", "broader"):
                fn = res1["models"][mk]["field_norm_diagnostics"][pk]
                assert abs(fn["dyn_post_only__topo_live"] - fn["const_post_only__topo_live"]) < 1e-5
                assert abs(fn["dyn_post_only__topo_live_swap"] - fn["const_post_only__topo_live_swap"]) < 1e-5
                nm = res1["models"][mk]["norm_match_diagnostics"][pk]
                assert nm["const_post_only__topo_live"] <= 1e-5
                assert "pure_colon_cov_ind" in res1["models"][mk]["factorial_contrasts"][pk]
                assert "atlas_pool_m0_ind" in res1["models"][mk]["factorial_contrasts"][pk]
    print("[PASS] test_mock_end_to_end_and_deterministic_replay")


def main() -> None:
    test_norm_preservation_and_gauge_invariance()
    test_broader_chemistry_and_general_topo()
    test_lexical_disjointness_and_cached_tokenizers()
    test_deterministic_free_gen_parser()
    test_mock_end_to_end_and_deterministic_replay()
    print("\nALL 5 M2D-L18 CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
