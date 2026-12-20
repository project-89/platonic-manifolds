"""Comprehensive CPU unit & mock-model end-to-end tests for M2D-L19A."""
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

from experiments.molecular_2d_free_gen.analyze import (
    analyze_run,
    parse_spatial_label,
    score_free_gen_per_pair,
)
from experiments.molecular_2d_free_gen.prepare import (
    INSTRUCT_MODELS,
    build_texts_l19a,
    seal_bundle,
    verify_texts_disjoint_and_blind,
)
from experiments.molecular_2d_free_gen.run_gpu import (
    TAU_PRIMARY,
    compute_routing_and_gamma,
    decode_before_eos,
    digest,
    run_experiment,
    verify_and_build_chat_specs,
)


def _make_sample_l18_texts() -> dict:
    l9_prompts = json.loads((ROOT / "experiments/molecular_2d_wording/prompts.json").read_bytes())
    set_order = ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar"]
    conts = {k: [" " + s for s in l9_prompts[k]] for k in set_order[:-1]}
    conts["familiar"] = [
        " The halogen is ortho to the other substituent on the ring.",
        " The halogen is meta to the other substituent on the ring.",
        " The halogen is para to the other substituent on the ring.",
    ]
    return {
        "halogen": {
            "set_order": set_order,
            "generic_atlas_clauses": [
                " In this aromatic compound, both functional units rest on",
                " Around this benzene core, paired branches connect to",
                " Along this cyclic frame, each halogen atom joins at",
                " Within this parent skeleton, paired moieties sit upon",
                " Measuring along a carbon cycle, substituted sites span",
                " Looking at this aromatic perimeter, paired atoms link via",
                " Inside this halogenated benzene, paired residues reside at",
                " Over this planar framework, both side elements lie on",
            ],
            "continuations": conts,
        }
    }


def test_norm_preservation_post_only_and_gauge_invariance() -> None:
    rng = np.random.default_rng(123)
    M, D = 12, 32
    hc_all = rng.normal(size=(M, 3, D))
    hc_all -= hc_all.mean(axis=1, keepdims=True)
    rad_all = np.linalg.norm(hc_all, axis=-1).mean(axis=-1)
    h_neu = rng.normal(size=(M, D))
    is_post = np.arange(M) > 0
    h_neu_mean = h_neu[is_post].mean(axis=0)
    keys = h_neu - h_neu_mean[None, :]
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
    atlas = {
        "h_neu_mean": h_neu_mean,
        "keys_unit": keys,
        "rad_all": rad_all,
        "hc_all": hc_all,
        "is_post_header": is_post,
    }

    q = rng.normal(size=(5, D))
    wp, gp, _, _ = compute_routing_and_gamma(q, atlas, tau=TAU_PRIMARY, post_only=True)
    # 1. Header entry m=0 strictly receives exact 0.0 weight
    assert float(np.max(np.abs(wp[:, 0]))) == 0.0
    assert np.allclose(wp.sum(axis=-1), 1.0, atol=1e-6)
    # 2. Minkowski norm restoration: gamma >= 1 and exact radius restoration to r_bar
    assert np.all(gp >= 1.0 - 1e-6)
    r_bar = wp.astype(np.float64) @ rad_all
    hc_scaled = gp[:, None, None].astype(np.float64) * np.einsum("tm,mkd->tkd", wp.astype(np.float64), hc_all)
    r_restored = np.linalg.norm(hc_scaled, axis=-1).mean(axis=-1)
    assert np.max(np.abs(r_restored - r_bar)) < 1e-4

    # 3. Sharp temperature one-hot -> gamma == 1.0
    _, g_sharp, _, _ = compute_routing_and_gamma(h_neu[1:4], atlas, tau=500.0, post_only=True)
    assert np.allclose(g_sharp, 1.0, atol=1e-5)

    # 4. Exact local O(2) gauge invariance
    for m in range(1, M):
        _, _, vt = np.linalg.svd(hc_all[m], full_matrices=False)
        B = vt[:2].T
        Y = hc_all[m] @ B
        theta = float(rng.uniform(0, 2 * np.pi))
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        v1 = rad_all[m] * (B @ (Y[0] / np.linalg.norm(Y[0])))
        v2 = rad_all[m] * ((B @ R) @ ((Y @ R)[0] / np.linalg.norm((Y @ R)[0])))
        assert np.allclose(v1, v2, atol=1e-10)
    print("[PASS] test_norm_preservation_post_only_and_gauge_invariance")


def test_texts_disjointness_and_cached_instruct_tokenizers() -> None:
    # Verify all pinned HF file SHA-256 digests are well-formed 64-char lowercase hex
    for mkey, spec in INSTRUCT_MODELS.items():
        assert len(spec["revision"]) == 40 and all(c in "0123456789abcdef" for c in spec["revision"]), mkey
        for fname, dig in spec["files"].items():
            assert len(dig) == 64 and all(c in "0123456789abcdef" for c in dig), f"{mkey}:{fname} bad sha256 len={len(dig)}"

    texts_l19a = build_texts_l19a(_make_sample_l18_texts())
    info = verify_texts_disjoint_and_blind(texts_l19a)
    assert info["n_clauses"] == 8 and info["max_2gram_overlap"] == 0 and info["max_3gram_overlap"] == 0

    # Negative check 1: leaking a spatial term into wording-blind prompt must fail
    bad1 = json.loads(json.dumps(texts_l19a))
    bad1["free_gen_prompts"]["gen_spatial_open"]["user"] += " Mention ortho or meta."
    try:
        verify_texts_disjoint_and_blind(bad1)
        raise AssertionError("Expected ValueError on forbidden spatial word in gen_spatial_open")
    except ValueError:
        pass

    # Negative check 2: 2-gram overlap in generic calibration clause must fail
    bad2 = json.loads(json.dumps(texts_l19a))
    bad2["calibration"]["generic_atlas_clauses"][0] = "In this benzene ring, the halogen sits"
    try:
        verify_texts_disjoint_and_blind(bad2)
        raise AssertionError("Expected ValueError on 2-gram overlap in generic clause")
    except ValueError:
        pass

    # Optional real Instruct tokenizer check if cached locally in HF hub cache
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("[PASS] test_texts_disjointness_and_cached_instruct_tokenizers (transformers not installed)")
        return

    hub = Path.home() / ".cache/huggingface/hub"
    checked = 0
    for mkey, spec in INSTRUCT_MODELS.items():
        slug = "models--" + spec["repo"].replace("/", "--")
        snap = hub / slug / "snapshots" / spec["revision"]
        if not (snap / "tokenizer_config.json").exists():
            continue
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        tok_info = verify_and_build_chat_specs(tok, texts_l19a)
        assert len(tok_info["specs_post"]) == 30
        assert tok_info["fg_prompts"]["gen_spatial_open"]["lead_len"] == 13
        assert tok_info["fg_prompts"]["gen_term_direct"]["lead_len"] == 20
        checked += 1
    print(f"[PASS] test_texts_disjointness_and_cached_instruct_tokenizers (checked={checked} cached Instruct tokenizers)")


def test_hardened_free_gen_parser_both_scopes() -> None:
    # Positive classifications across all 3 classes
    assert parse_spatial_label(" adjacent to each other on the ring. They can also be para.") == "ortho"
    assert parse_spatial_label(" in the ortho (1,2) orientation.") == "ortho"
    assert parse_spatial_label(" attached to carbons 1 and 2 of the ring.") == "ortho"
    assert parse_spatial_label(" positioned at C1 and C2 at 60 degrees apart.") == "ortho"
    assert parse_spatial_label(" separated by 60° around the ring.") == "ortho"
    assert parse_spatial_label(" separated by one carbon-carbon bond.") == "ortho"
    assert parse_spatial_label(" separated by no unsubstituted ring carbons between them.") == "ortho"

    assert parse_spatial_label(" at positions 1 and 3 on the ring.") == "meta"
    assert parse_spatial_label(" on carbons C-1 and C-3 (120°).") == "meta"
    assert parse_spatial_label(" spaced by 120° apart around the ring.") == "meta"
    assert parse_spatial_label(" separated by one carbon atom along the ring.") == "meta"
    assert parse_spatial_label(" separated by two carbon-carbon bonds.") == "meta"
    assert parse_spatial_label(" on alternating ring carbons.") == "meta"

    assert parse_spatial_label(" directly opposite each other across the ring.") == "para"
    assert parse_spatial_label(" at opposite positions on the benzene ring.") == "para"
    assert parse_spatial_label(" 1,4-disubstituted at 180 degrees apart.") == "para"
    assert parse_spatial_label(" separated by 180° around the ring.") == "para"
    assert parse_spatial_label(" on carbons 1 and 4 (180°).") == "para"
    assert parse_spatial_label(" separated by two carbon atoms on either side.") == "para"
    assert parse_spatial_label(" separated by three carbon-carbon bonds.") == "para"
    assert parse_spatial_label(" 1.5 Angstroms apart at opposite positions on the ring.\nMore text says ortho.") == "para"

    # Astra R1 stereochemistry, bond-angle, & multi-position enumeration rejections (symmetric across classes)
    assert parse_spatial_label(" on opposite faces of the ring (trans).") == "none"
    assert parse_spatial_label(" on opposite sides of the plane of the ring.") == "none"
    assert parse_spatial_label(" positioned at a 60° bond angle on each carbon atom.") == "none"
    assert parse_spatial_label(" positioned at a 120° bond angle on each carbon atom.") == "none"
    assert parse_spatial_label(" positioned at a 180° bond angle on each carbon atom.") == "none"
    assert parse_spatial_label(" at positions 1 and 2, 3, or 4.") == "conflict"
    assert parse_spatial_label(" at positions 1 and 2 or 3.") == "conflict"
    assert parse_spatial_label(" at positions 1 and 3 or 4.") == "conflict"
    assert parse_spatial_label(" on carbons 1, 2, 3, or 4.") == "conflict"
    assert parse_spatial_label(" on opposite sides of the ring.") == "none"

    # Negation, contrastive, non-relational, conflict, & none regression checks
    assert parse_spatial_label(" not adjacent.") == "none"
    assert parse_spatial_label(" non-adjacent.") == "none"
    assert parse_spatial_label(" don't occupy adjacent positions.") == "none"
    assert parse_spatial_label(" aren\u2019t adjacent.") == "none"
    assert parse_spatial_label(" non\u2011adjacent.") == "none"
    assert parse_spatial_label(" adjacent rather than opposite.") == "none"
    assert parse_spatial_label(" ortho, unlike meta.") == "none"
    assert parse_spatial_label(" para as opposed to meta.") == "none"
    assert parse_spatial_label(" on a ring with alternating double bonds.") == "none"
    assert parse_spatial_label(" ortho or para depending on conditions.") == "conflict"
    assert parse_spatial_label(" attached to an aromatic ring system.") == "none"

    # First-sentence vs full-generation scope separation (Astra M2D-L18 recommendation!)
    delayed = " on the same side of the ring (cis). Specifically, they are in the ortho position."
    assert parse_spatial_label(delayed, scope="first_sentence") == "none"
    assert parse_spatial_label(delayed, scope="full") == "ortho"

    multi_neg = " directly opposite each other. They are not adjacent."
    assert parse_spatial_label(multi_neg, scope="first_sentence") == "para"
    assert parse_spatial_label(multi_neg, scope="full") == "none"

    # EOS truncation helper check
    class _MiniTok:
        def decode(self, ids, skip_special_tokens=True):
            mp = {1: " ortho", 2: " position.", 99: "<eos>", 3: " user:", 4: " meta"}
            return "".join(mp[i] for i in ids)

    txts, frac, mlen = decode_before_eos(_MiniTok(), np.array([[1, 2, 99, 3, 4], [1, 2, 1, 2, 1]]), {99})
    assert txts == [" ortho position.", " ortho position. ortho position. ortho"]
    assert abs(frac - 0.5) < 1e-9 and abs(mlen - 3.5) < 1e-9
    print("[PASS] test_hardened_free_gen_parser_both_scopes")


def test_two_tier_free_gen_scoring_and_partner_exchange() -> None:
    # 6 pairs: 2 of each group (0='2-3', 1='2-4', 2='3-4')
    groups = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    perfect = [
        " ortho.", " meta.", " ortho.", " meta.",
        " ortho.", " para.", " ortho.", " para.",
        " meta.", " para.", " meta.", " para.",
    ]
    pd, ex, pw, bc, pr, cnt = score_free_gen_per_pair(perfect, groups)
    assert np.allclose(pd, 1.0) and np.allclose(ex, 1.0) and np.allclose(pw, 0.0) and np.allclose(bc, 1.0) and np.allclose(pr, 1.0)
    assert cnt["ortho"] == 4 and cnt["meta"] == 4 and cnt["para"] == 4

    swapped = [
        " meta.", " ortho.", " meta.", " ortho.",
        " para.", " ortho.", " para.", " ortho.",
        " para.", " meta.", " para.", " meta.",
    ]
    pd_s, ex_s, pw_s, bc_s, pr_s, _ = score_free_gen_per_pair(swapped, groups)
    assert np.allclose(pd_s, 0.0) and np.allclose(ex_s, 0.0) and np.allclose(pw_s, 1.0) and np.allclose(bc_s, 0.0) and np.allclose(pr_s, 1.0)
    print("[PASS] test_two_tier_free_gen_scoring_and_partner_exchange")


class _MockChatTokenizer:
    def __init__(self, style: str = "chatml") -> None:
        self.style = style
        self._vocab: dict[str, int] = {
            "<|im_end|>": 0,
            "<|endoftext|>": 1,
            "<|im_start|>": 2,
            "<|system|>": 3,
            "<|user|>": 4,
            "<|assistant|>": 5,
            "\n": 6,
            " ortho": 7,
            " meta": 8,
            " para": 9,
            " adjacent": 10,
            " opposite": 11,
            " ring": 12,
        }
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}
        self.eos_token_id = 0 if style == "chatml" else 1
        self.pad_token_id = 1

    def apply_chat_template(self, messages: list[dict], tokenize: bool = False, add_generation_prompt: bool = True):
        parts = []
        if self.style == "chatml":
            for m in messages:
                parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
        else:
            parts.append("<|endoftext|>")
            for m in messages:
                parts.append(f"<|{m['role']}|>\n{m['content']}\n")
            if add_generation_prompt:
                parts.append("<|assistant|>\n")
        rendered = "".join(parts)
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        specials = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>")
        parts = []
        i = 0
        n = len(text)
        while i < n:
            matched_sp = False
            for sp in specials:
                if text.startswith(sp, i):
                    parts.append(sp)
                    i += len(sp)
                    matched_sp = True
                    break
            if matched_sp:
                continue
            if text[i] == "\n":
                parts.append("\n")
                i += 1
            elif text[i] == " ":
                j = i + 1
                while j < n and text[j] not in " \n<":
                    j += 1
                parts.append(text[i:j])
                i = j
            else:
                j = i + 1
                while j < n and text[j] not in " \n<":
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
        skip = {0, 1, 2, 3, 4, 5} if skip_special_tokens else set()
        return "".join(self._inv.get(int(i), "") for i in ids if int(i) not in skip)


class _MockCausalBlock(nn.Module):
    """Strictly causal prefix-mean mixing block supporting both full-sequence and incremental KV-cache decoding."""

    def __init__(self, d: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = nn.Parameter(torch.randn(d, d, generator=g) * 0.08)

    def forward(self, h, past_state=None, use_cache: bool = False):
        if past_state is None:
            csum = torch.cumsum(h, dim=1)
            denom = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype)[None, :, None]
            c = csum / denom
            new_state = (csum[:, -1:, :].detach(), int(h.shape[1])) if use_cache else None
        else:
            prev_sum, prev_len = past_state
            csum = prev_sum + torch.cumsum(h, dim=1)
            denom = torch.arange(prev_len + 1, prev_len + h.shape[1] + 1, device=h.device, dtype=h.dtype)[None, :, None]
            c = csum / denom
            new_state = (csum[:, -1:, :].detach(), prev_len + int(h.shape[1])) if use_cache else None
        out = h + 0.15 * (c @ self.w)
        return (out, new_state) if use_cache else (out,)


class _MockInner(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(777)
        self.emb = nn.Embedding(vocab_size, d)
        with torch.no_grad():
            self.emb.weight.copy_(torch.randn(vocab_size, d, generator=g))
        self.layers = nn.ModuleList([_MockCausalBlock(d, 100 + i) for i in range(n_layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache: bool = False, return_dict: bool = True):
        h = self.emb(input_ids)
        next_past = [] if use_cache else None
        for idx, blk in enumerate(self.layers):
            ps = past_key_values[idx] if past_key_values is not None else None
            out = blk(h, past_state=ps, use_cache=use_cache)
            h = out[0]
            if use_cache:
                next_past.append(out[1])
        h = self.norm(h)
        return type("Out", (), {"last_hidden_state": h, "past_key_values": next_past})()


class _MockCausalLM(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int, eos_ids) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d})()
        self.generation_config = type("GenCfg", (), {"eos_token_id": eos_ids})()
        self.model = _MockInner(vocab_size, d, n_layers)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        g = torch.Generator().manual_seed(999)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.randn(vocab_size, d, generator=g) * 0.2)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache: bool = False, return_dict: bool = True):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            return_dict=return_dict,
        )
        return type("Out", (), {"logits": self.lm_head(out.last_hidden_state), "past_key_values": out.past_key_values})()


def test_prepare_run_analyze_end_to_end_and_deterministic_replay() -> None:
    rng = np.random.default_rng(20261223)
    l18_texts = _make_sample_l18_texts()

    # Tiny stratified synthetic molecular arrays: batch_size=6, 18 test pairs (36 mols), 9 fg pairs (18 mols)
    n_ref, n_cal, n_test, dim = 36, 18, 18, 16
    cells = np.tile(np.arange(9, dtype=np.int32), 2)
    groups = cells // 3
    fg_idx = np.arange(9, dtype=np.int32)

    def _rand_unit(n, d):
        x = rng.normal(size=(n, d)).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    shared = {
        "ref_topo_live": _rand_unit(n_ref, dim),
        "l8p_topo_live": _rand_unit(2 * n_cal, dim),
        "q16_topo_live": _rand_unit(2 * n_test, dim),
        "ref_desc": rng.normal(size=(n_ref, 15)).astype(np.float64),
        "l8p_desc": rng.normal(size=(2 * n_cal, 15)).astype(np.float64),
        "q16_desc": rng.normal(size=(2 * n_test, 15)).astype(np.float32),
        "l8p_group": groups,
        "l16_group": groups,
        "l16_cell": cells,
    }
    l18_mol = {**shared, "l16_free_gen_pair_idx": fg_idx}
    l17_mol = {
        **shared,
        "ref_topo_static_e2e": _rand_unit(n_ref, dim),
        "l8p_topo_static_e2e": _rand_unit(2 * n_cal, dim),
        "q16_topo_static_e2e": _rand_unit(2 * n_test, dim),
    }

    tok_q = _MockChatTokenizer("chatml")
    tok_o = _MockChatTokenizer("olmo")

    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        l18_dir = troot / "l18"
        l17_dir = troot / "l17"
        bdir = troot / "bundle"
        odir = troot / "raw"
        l18_dir.mkdir()
        l17_dir.mkdir()
        np.savez_compressed(l18_dir / "molecular_l18.npz", **l18_mol)
        (l18_dir / "texts.json").write_text(json.dumps(l18_texts))
        np.savez_compressed(l17_dir / "molecular_l17.npz", **l17_mol)

        lock = seal_bundle(l18_dir, l17_dir, bdir, commit="0" * 40, dirty=False, verify_pinned_source_shas=False)
        # Override cut depths to tiny mock layer counts & re-seal manifest for fast CPU mock run
        lock["models"]["qwen"]["layers"] = 6
        lock["models"]["qwen"]["primary_cut"] = 4
        lock["models"]["qwen"]["secondary_cut"] = 3
        lock["models"]["olmo2"]["layers"] = 7
        lock["models"]["olmo2"]["primary_cut"] = 5
        lock["models"]["olmo2"]["secondary_cut"] = 3
        (bdir / "lock_l19a.json").write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n")
        manifest = {
            "molecular_l19a.npz": digest(bdir / "molecular_l19a.npz"),
            "texts_l19a.json": digest(bdir / "texts_l19a.json"),
            "lock_l19a.json": digest(bdir / "lock_l19a.json"),
        }
        (bdir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")

        texts_l19a = json.loads((bdir / "texts_l19a.json").read_bytes())
        # Pre-populate mock vocab across all chat strings
        for tk in (tok_q, tok_o):
            verify_and_build_chat_specs(tk, texts_l19a)
            tk.encode("The two groups occupy adjacent carbons of the ring.")
            tk.encode("The two groups occupy opposite carbons of the ring.")

        m_q = _MockCausalLM(len(tok_q._vocab) + 16, 24, 6, [0, 1]).eval()
        m_o = _MockCausalLM(len(tok_o._vocab) + 16, 24, 7, 1).eval()

        meta = run_experiment(
            bdir,
            odir,
            device="cpu",
            batch_size=6,
            execution_commit="0" * 40,
            allow_dirty=True,
            model_tok_map={"qwen": (m_q, tok_q), "olmo2": (m_o, tok_o)},
            max_new_tokens=6,
            use_cache=True,
        )
        assert meta["max_tile_copy_spread"] <= 1e-6

        res1 = analyze_run(odir, bdir / "molecular_l19a.npz", n_boot=99)
        res2 = analyze_run(odir, bdir / "molecular_l19a.npz", n_boot=99)
        assert json.dumps(res1, sort_keys=True) == json.dumps(res2, sort_keys=True)

        assert set(res1["gates"].keys()) == {"FG1", "FG2", "FG3", "FG4", "FC1", "FC2"}
        for gname in ("FG1", "FG2", "FG3", "FG4"):
            g = res1["gates"][gname]
            assert len(g["tier1_checks"]) == 9
            assert len(g["tier2_checks"]) == 11
            assert g["verdict"] in ("TIER_2_FULL_MASTERY", "TIER_1_CAUSAL_SIGNAL", "NO_SIGNAL")
            assert "dyn_minus_const_pair_disc" in g["diffs"]
            assert "live_minus_static_e2e_pair_disc" in g["diffs"]
            assert "full_generation_dyn_post_only" in g["diagnostics"]
        for gname in ("FC1", "FC2"):
            g = res1["gates"][gname]
            assert len(g["tier1_checks"]) == 7
            assert len(g["tier2_checks"]) == 12
            assert g["verdict"] in ("TIER_2_FULL_MASTERY", "TIER_1_CAUSAL_SIGNAL", "NO_SIGNAL")
            assert "dyn_minus_const_ind" in g["diffs"]
            assert "live_minus_static_e2e_ind" in g["diffs"]

        for mk in ("qwen", "olmo2"):
            mm = res1["models"][mk]
            # Forced-choice exact norm matching
            assert mm["norm_match_diagnostics"]["primary"]["const_post_only__topo_live"] <= 1e-5
            assert mm["norm_match_diagnostics"]["primary"]["const_post_only__topo_live_swap"] <= 1e-5
            fn = mm["field_norm_diagnostics"]["primary"]
            assert abs(fn["dyn_post_only__topo_live"] - fn["const_post_only__topo_live"]) < 1e-5
            # Online free-gen exact norm matching & parity
            for fg_name in ("gen_spatial_open", "gen_term_direct"):
                c_st = mm["free_gen_stats"]["primary"][fg_name]["const_post_only"]
                assert c_st["max_norm_err"] <= 1e-5
                assert "oracle_3" in mm["free_gen"]["primary"][fg_name]["oracles"]
                assert "oracle_3_a1.0" in mm["free_gen"]["primary"][fg_name]["oracles"]
                assert "dyn_post_only_a1.0" in mm["free_gen"]["primary"][fg_name]["first_sentence"]["arms"]
                assert "dyn_post_only" in mm["free_gen"]["secondary"][fg_name]["first_sentence"]["arms"]
                p_fg = mm["parity"][f"free_gen__{fg_name}__cut{mm['primary_cut']}"]
                assert p_fg["zero_alpha_token_mismatches"] == 0
                assert p_fg["active_cached_vs_uncached_token_mismatches"] == 0
                assert p_fg["header_weight_max"] == 0.0
                assert p_fg["pre_assist_err"] == 0.0
    print("[PASS] test_prepare_run_analyze_end_to_end_and_deterministic_replay")


def test_two_tier_verdicts_all_branches() -> None:
    """Verify analyze_run produces TIER_2_FULL_MASTERY, TIER_1_CAUSAL_SIGNAL, and NO_SIGNAL accurately across FG & FC."""
    n_test = 180
    cells = np.tile(np.arange(9, dtype=np.int32), n_test // 9)
    groups = cells // 3
    fg_idx = np.arange(n_test, dtype=np.int32)
    sites = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int32)
    snames = ("ortho", "meta", "para")

    # Helper to synthesize free-gen text list with target parse rate & accuracy
    def _synth_fg(parse_frac: float, acc_when_parsed: float, *, invert: bool = False) -> list[str]:
        out = []
        for i in range(n_test):
            sa = snames[int(sites[groups[i], 0])]
            sb = snames[int(sites[groups[i], 1])]
            if (i % 10) >= int(round(parse_frac * 10)):
                out.extend([" on the ring.", " on the ring."])
                continue
            correct_a, correct_b = (sb, sa) if invert else (sa, sb)
            wrong_a, wrong_b = (sa, sb) if invert else (sb, sa)
            if ((i * 7) % 10) < int(round(acc_when_parsed * 10)):
                out.extend([f" {correct_a}.", f" {correct_b}."])
            else:
                out.extend([f" {wrong_a}.", f" {wrong_b}."])
        return out

    # Helper to synthesize forced-choice logprobs for 10 sets x 3 classes = 30 conts
    fc_arms = [
        "dyn_post_only__topo_live", "dyn_post_only__topo_live_swap",
        "const_post_only__topo_live", "const_post_only__topo_live_swap",
        "dyn_post_only__topo_static_e2e",
        "dyn_post_only__topo_live_shuf_0", "dyn_post_only__topo_live_shuf_1",
        "dyn_post_only__topo_live_shuf_2", "dyn_post_only__topo_live_shuf_3",
        "dyn_post_only__desc_15d",
    ]
    set_order = ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4", "example", "familiar"]
    set_slices = {s: [3 * i, 3 * i + 3] for i, s in enumerate(set_order)}

    def _synth_fc_lp(mode: str) -> np.ndarray:
        lp = np.zeros((2 * n_test, 30), dtype=np.float32)
        if mode == "null":
            return lp
        for i in range(n_test):
            a, b = int(sites[groups[i], 0]), int(sites[groups[i], 1])
            for s_i in range(10):
                base = 3 * s_i
                if mode == "mastery":
                    lp[2 * i, base + a] = 1.0
                    lp[2 * i + 1, base + b] = 1.0
                elif mode == "tier1_only":
                    # ~56% ind (passes Tier 1 >50% & beats nulls, fails Tier 2 ind_ci_lo >56% / breadth / swap <45%)
                    if (i % 10) < 6:
                        lp[2 * i, base + a] = 1.0
                        lp[2 * i + 1, base + b] = 1.0
                    else:
                        lp[2 * i, base + b] = 1.0
                        lp[2 * i + 1, base + a] = 1.0
                elif mode == "swap_mastery":
                    lp[2 * i, base + b] = 1.0
                    lp[2 * i + 1, base + a] = 1.0
                elif mode == "swap_tier1":
                    if (i % 10) < 6:
                        lp[2 * i, base + b] = 1.0
                        lp[2 * i + 1, base + a] = 1.0
                    else:
                        lp[2 * i, base + a] = 1.0
                        lp[2 * i + 1, base + b] = 1.0
        return lp

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        mol_p = tdir / "molecular_l19a.npz"
        np.savez_compressed(mol_p, l16_group=groups, l16_cell=cells, l16_free_gen_pair_idx=fg_idx)
        raw_dir = tdir / "raw"
        raw_dir.mkdir()

        npz_d = {}
        fg_json = {"experiment": "M2D-L19A", "models": {}}
        meta_models = {}

        # qwen: FG1 = TIER_2_FULL_MASTERY, FG3 = TIER_1_CAUSAL_SIGNAL (40% parse rate!), FC1 = TIER_2_FULL_MASTERY
        # olmo2: FG2 = NO_SIGNAL (0% parse rate!), FG4 = TIER_2_FULL_MASTERY, FC2 = TIER_1_CAUSAL_SIGNAL
        for mk in ("qwen", "olmo2"):
            is_q = (mk == "qwen")
            unp = np.zeros((1, 30), dtype=np.float32)
            ora = np.zeros((3, 30), dtype=np.float32)
            for k_m in ("full_mean_lp", "full_sum_lp", "tail_mean_lp", "tail_sum_lp"):
                npz_d[f"{mk}__fc__unpatched__{k_m}"] = unp
                npz_d[f"{mk}__fc__oracle__dyn_post_only_a0.75__{k_m}"] = ora
                npz_d[f"{mk}__fc_sec__oracle__dyn_post_only_a0.75__{k_m}"] = ora
                stack = np.stack(
                    [
                        _synth_fc_lp("mastery" if is_q else "tier1_only"),
                        _synth_fc_lp("swap_mastery" if is_q else "swap_tier1"),
                        _synth_fc_lp("mastery" if is_q else "tier1_only"),
                        _synth_fc_lp("swap_mastery" if is_q else "swap_tier1"),
                        _synth_fc_lp("mastery" if is_q else "tier1_only"),
                        _synth_fc_lp("null"), _synth_fc_lp("null"), _synth_fc_lp("null"), _synth_fc_lp("null"),
                        _synth_fc_lp("null"),
                    ],
                    axis=0,
                )
                npz_d[f"{mk}__fc__{k_m}"] = stack

            def _mk_fg_entry(parse_f: float, acc_f: float) -> dict:
                return {
                    "layer": 21 if is_q else 24,
                    "user": "u",
                    "lead_in": "l",
                    "wording_blind": True,
                    "arms": {
                        "unpatched": [" on the ring."],
                        "oracle_3": [" ortho.", " meta.", " para."],
                        "oracle_3_a1.0": [" ortho.", " meta.", " para."],
                        "dyn_post_only": _synth_fg(parse_f, acc_f),
                        "dyn_post_only_static": _synth_fg(parse_f, acc_f),
                        "const_post_only": _synth_fg(parse_f, acc_f),
                        "label_swap": _synth_fg(parse_f, acc_f, invert=True),
                        "shuf_0": _synth_fg(parse_f, 0.5),
                        "shuf_1": _synth_fg(parse_f, 0.5),
                        "shuf_2": _synth_fg(parse_f, 0.5),
                        "shuf_3": _synth_fg(parse_f, 0.5),
                        "desc_15d": _synth_fg(parse_f, 0.5),
                        "dyn_post_only_a1.0": _synth_fg(parse_f, acc_f),
                    },
                }

            fg_json["models"][mk] = {
                "primary": {
                    "gen_spatial_open": _mk_fg_entry(0.9, 0.9) if is_q else _mk_fg_entry(0.0, 0.5),
                    "gen_term_direct": _mk_fg_entry(0.4, 0.9) if is_q else _mk_fg_entry(0.9, 0.9),
                },
                "secondary": {},
            }
            meta_models[mk] = {
                "repo": f"mock/{mk}",
                "revision": "mock",
                "primary_cut": 21 if is_q else 24,
                "secondary_cut": 18 if is_q else 20,
                "token_info": {"set_slices": set_slices, "set_order": set_order},
                "atlas_stats": {},
                "gamma_diagnostics": {},
                "field_norm_diagnostics": {"primary": {}},
                "norm_match_diagnostics": {"primary": {"const_post_only__topo_live": 0.0}},
                "free_gen_stats": {"primary": {}},
                "parity": {},
                "oracles": {"primary": ["dyn_post_only_a0.75"], "secondary": ["dyn_post_only_a0.75"]},
                "arms": {"primary": fc_arms},
            }

        np.savez_compressed(raw_dir / "part_m2d_l19a.npz", **npz_d)
        (raw_dir / "free_gen.json").write_text(json.dumps(fg_json))
        meta = {
            "experiment": "M2D-L19A",
            "tier": "PRELIMINARY / EXPLORATORY",
            "batch_size": 60,
            "lam_diff": 0.05,
            "tau_primary": 10.0,
            "alpha_primary": 0.75,
            "alpha_diag": 1.0,
            "gamma_max": 4.0,
            "max_new_tokens": 28,
            "use_cache": True,
            "execution_commit": "0" * 40,
            "execution_dirty": False,
            "run_gpu_sha256": "b" * 64,
            "max_tile_copy_spread": 0.0,
            "bundle_lock": {
                "commit": "0" * 40,
                "dirty": False,
                "molecular_l19a_sha256": digest(mol_p),
                "source_molecular_l18_sha256": "c" * 64,
                "source_molecular_l17_sha256": "d" * 64,
                "source_texts_l18_sha256": "e" * 64,
                "protocol_sha256": "f" * 64,
            },
            "models": meta_models,
        }
        (raw_dir / "run_meta.json").write_text(json.dumps(meta))
        res = analyze_run(raw_dir, mol_p, n_boot=199)
        assert res["gates"]["FG1"]["verdict"] == "TIER_2_FULL_MASTERY"
        assert res["gates"]["FG3"]["verdict"] == "TIER_1_CAUSAL_SIGNAL"
        assert res["gates"]["FG2"]["verdict"] == "NO_SIGNAL"
        assert res["gates"]["FG4"]["verdict"] == "TIER_2_FULL_MASTERY"
        assert res["gates"]["FC1"]["verdict"] == "TIER_2_FULL_MASTERY"
        assert res["gates"]["FC2"]["verdict"] == "TIER_1_CAUSAL_SIGNAL"
        assert res["gate_summary"]["tier1_passed"] == 5
        assert res["gate_summary"]["tier2_passed"] == 3
    print("[PASS] test_two_tier_verdicts_all_branches")


def test_zero_workstation_path_leaks() -> None:
    forbidden = tuple("/" + p + "/" for p in ("Users", "Volumes", "home", "tmp"))
    for fname in ("PROTOCOL.md", "prepare.py", "run_gpu.py", "analyze.py", "test_m2d_l19a.py"):
        txt = (HERE / fname).read_text()
        for pat in forbidden:
            assert pat not in txt, f"Workstation path leak {pat!r} found in {fname}"
    print("[PASS] test_zero_workstation_path_leaks")


def main() -> None:
    test_norm_preservation_post_only_and_gauge_invariance()
    test_texts_disjointness_and_cached_instruct_tokenizers()
    test_hardened_free_gen_parser_both_scopes()
    test_two_tier_free_gen_scoring_and_partner_exchange()
    test_two_tier_verdicts_all_branches()
    test_prepare_run_analyze_end_to_end_and_deterministic_replay()
    test_zero_workstation_path_leaks()
    print("\nALL 7 M2D-L19A CPU TESTS PASSED!")


if __name__ == "__main__":
    main()
