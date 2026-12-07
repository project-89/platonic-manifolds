"""
Pilot D3A — Layer-Depth x Readout Geometry Sweep (Pure Physics / Zero-NN).

Directly tests and extends the RuxyTrace (Dec 2026) depth-vs-readout findings on local Apple
Silicon MLX models (`Qwen3-4B-4bit`, 36 layers; `Meta-Llama-3.1-8B-Instruct-4bit`, 32 layers)
in two clean-room parts:

  Part 1 (Brain-Free Clean-State Depth x Readout Law):
    Uses the exact 50 held-out Kunz T15 sentences + abstract communicative-intent gists from
    `cache/ruxytrace/is5_all_trials.json`. Injects noise-free hidden states `V_L` into blank
    placeholder slots at layers spanning 0%..83% depth and compares:
      (a) Direct 4-way Intent QA (`NoCoT`, single forward pass, chance = 25%)
      (b) Direct Verbatim Readout (`Repeat exact sentence`)
      (c) Two-Stage Verbalized Readout (`Readout -> Layer-0 Re-entry -> 4-way Intent QA`)
      (d) Swapped-state negative control at mid-depth.

  Part 2 (Real 32-Ch Zero-NN Two-Hop Platonic Bridge Depth x Readout Sweep):
    Sweeps injection layer `L in {2, 6, 12, 18, 24, 30}` on `Qwen3-4B-4bit` across the exact
    same 203 unseen content words (5-fold word-disjoint CV, strict `RESID [len, freq, pos]`,
    zero neural adapters, closed-form orthogonal Procrustes `R in O(d)` via `CC_dirJW_50K`):
      - Maps the exact Hop-2 Platonic resonance profile (`CC_dirJW_50K -> Qwen3_L`) across depth.
      - Measures 1-pass associative steering (`BRIDGE_EEG_RESID` vs `SHUFFLED_BRIDGE_NULL` &
        `CC50K_ORACLE`) across all 6 depths.
      - Compares Direct 4-Way Semantic Topic QA (`NoCoT`) vs Two-Stage Verbalized Readout
        (`Steered Association -> Layer-0 4-Way QA`) at early (`L=6`), mid (`L=12`), and deep
        (`L=24`) layers!
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
sys.modules["torchvision"] = None  # type: ignore[assignment]
import transformers.utils.import_utils as _tf_iu

_tf_iu._torchvision_available = False  # Avoid broken torchvision::nms op when loading LlamaConfig
_tf_iu.is_torchvision_available = lambda: False
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    PurePhysics50KAtlas,
    WF_PAIRED,
    ZeroNNCoherenceCapitalEEGManifold,
)
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS, k_means_spherical  # noqa: E402
from run_pilot_d_live_eeg_steering import (  # noqa: E402
    extract_mid_layer_hidden,
    get_lm_head_logits,
    run_steered_forward,
    shell_project_back,
)
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

CACHE_RUXY = _THIS_DIR / "cache" / "ruxytrace" / "is5_all_trials.json"
OUT_JSON = _THIS_DIR / "results_pilot_d3a_layer_depth_readout.json"


def _norm_words(s: str) -> List[str]:
    return re.findall(r"[a-z']+", s.lower())


def _token_f1(ref: str, hyp: str) -> float:
    r = _norm_words(ref)
    h = _norm_words(hyp)
    if not r or not h:
        return 0.0
    rc = defaultdict(int)
    hc = defaultdict(int)
    for w in r:
        rc[w] += 1
    for w in h:
        hc[w] += 1
    ov = sum(min(rc[w], hc[w]) for w in rc)
    if ov == 0:
        return 0.0
    p = ov / len(h)
    rec = ov / len(r)
    return 2.0 * p * rec / (p + rec)


def _get_abcd_ids(tok) -> List[List[int]]:
    out = []
    for ch in ("A", "B", "C", "D"):
        ids = set()
        for variant in (ch, " " + ch):
            enc = tok.encode(variant, add_special_tokens=False)
            if enc:
                ids.add(int(enc[-1]))
        out.append(sorted(ids))
    return out


def _score_abcd_from_logp(logp: np.ndarray, abcd_ids: List[List[int]]) -> np.ndarray:
    scores = np.zeros(4, dtype=np.float64)
    for k, ids in enumerate(abcd_ids):
        vals = logp[ids]
        m = float(np.max(vals))
        scores[k] = m + float(np.log(np.sum(np.exp(vals - m))))
    return scores


def extract_sequence_hidden_all_layers(
    model,
    tok,
    text: str,
    target_layers: List[int],
) -> Dict[int, mx.array]:
    """
    Runs a single forward pass on `text` and returns hidden state inputs to each layer in
    `target_layers` (`hs[L]` is the exact input tensor entering `model.model.layers[L]`).
    """
    ids = tok.encode(text, add_special_tokens=False)
    x = mx.array([ids])
    h = model.model.embed_tokens(x)
    mask = mlx_lm.models.base.create_attention_mask(h, None)
    want = set(target_layers)
    saved: Dict[int, mx.array] = {}
    max_L = max(target_layers)
    for i in range(max_L + 1):
        if i in want:
            saved[i] = h
        if i < max_L:
            h = model.model.layers[i](h, mask, None)
    mx.eval(*saved.values())
    return saved


def forward_with_prefix_patch(
    model,
    input_ids: List[int],
    layer_idx: int,
    patch_seq: mx.array | None,
) -> np.ndarray:
    """
    Runs full forward pass on `input_ids`, overwriting positions `0..T_v-1` immediately BEFORE
    `model.model.layers[layer_idx]` when `patch_seq` is provided. Returns next-token logp (V,).
    """
    x = mx.array([input_ids])
    h = model.model.embed_tokens(x)
    mask = mlx_lm.models.base.create_attention_mask(h, None)
    for i in range(len(model.model.layers)):
        if i == layer_idx and patch_seq is not None:
            T_v = int(patch_seq.shape[1])
            h = mx.concatenate([patch_seq.astype(h.dtype), h[:, T_v:, :]], axis=1)
        h = model.model.layers[i](h, mask, None)
    logits = get_lm_head_logits(model, h)[0, -1].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(logp)
    return np.asarray(logp, dtype=np.float64)


def greedy_readout_with_prefix_patch(
    model,
    tok,
    input_ids: List[int],
    layer_idx: int,
    patch_seq: mx.array | None,
    max_tokens: int = 16,
    stop_chars: Tuple[str, ...] = ('"', "\n"),
) -> str:
    """
    Fast KV-cached greedy readout: prefills `input_ids` with `patch_seq` injected at `layer_idx`,
    then decodes up to `max_tokens` single tokens using the prompt KV cache.
    """
    cache = make_prompt_cache(model)
    x = mx.array([input_ids])
    h = model.model.embed_tokens(x)
    mask = mlx_lm.models.base.create_attention_mask(h, cache[0])
    for i, layer in enumerate(model.model.layers):
        if i == layer_idx and patch_seq is not None:
            T_v = int(patch_seq.shape[1])
            h = mx.concatenate([patch_seq.astype(h.dtype), h[:, T_v:, :]], axis=1)
        h = layer(h, mask, cache[i])
    logits = get_lm_head_logits(model, h)[0, -1]
    nxt = int(mx.argmax(logits).item())

    gen_ids: List[int] = []
    eos_ids = set(getattr(tok, "eos_token_ids", []) or [])
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))

    for _ in range(max_tokens):
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        piece = tok.decode([nxt])
        if any(sc in piece for sc in stop_chars):
            break
        x_step = mx.array([[nxt]])
        h_s = model.model.embed_tokens(x_step)
        mask_s = mlx_lm.models.base.create_attention_mask(h_s, cache[0])
        for i, layer in enumerate(model.model.layers):
            h_s = layer(h_s, mask_s, cache[i])
        logits_s = get_lm_head_logits(model, h_s)[0, -1]
        nxt = int(mx.argmax(logits_s).item())

    text = tok.decode(gen_ids)
    for sc in stop_chars:
        if sc in text:
            text = text.split(sc, 1)[0]
    return text.strip()


def run_part1_clean_depth_sweep(model_id: str, sweep_layers: List[int], trials: List[dict]) -> dict:
    """
    Brain-free Clean-State Depth x Readout sweep on one frozen LLM (`N=50` Kunz T15 sentences).
    """
    t0 = time.perf_counter()
    print(f"\n=== [PART 1] Clean-State Depth x Readout Sweep: {model_id} ===")
    model, tok = mlx_lm.load(model_id)
    n_layers = len(model.model.layers)
    layers = sorted(set(min(n_layers - 2, L) for L in sweep_layers))
    abcd_ids = _get_abcd_ids(tok)
    pad_ids = tok.encode(" ", add_special_tokens=False)
    pad_id = int(pad_ids[0]) if pad_ids else 0

    N = len(trials)
    foil_offset = max(1, N // 2)
    print(f"  Model layers={n_layers}, sweeping L={layers}, N={N} Kunz T15 sentences...")

    # Pre-extract clean hidden states across all sweep layers in ONE pass per sentence!
    trial_hs: List[Dict[int, mx.array]] = []
    for tr in trials:
        s_txt = f'The person is silently thinking: "{tr["true_sentence"]}"'
        trial_hs.append(extract_sequence_hidden_all_layers(model, tok, s_txt, layers))

    readout_suffix_ids = tok.encode(
        '\nRepeat the person\'s exact silent sentence inside quotes: "',
        add_special_tokens=False,
    )

    per_layer = {}
    mid_L = layers[len(layers) // 2]

    for L in layers:
        tL = time.perf_counter()
        direct_hits, verb_hits, exact_hits, f1_scores = [], [], [], []
        direct_margins, verb_margins = [], []
        swapped_direct_hits, swapped_verb_hits = [], []
        sample_readouts = []

        for i, tr in enumerate(trials):
            V = trial_hs[i][L]
            T_v = int(V.shape[1])
            dummy_ids = [pad_id] * T_v

            g_true = tr["abstract_intent"]
            g_f1 = trials[(i + foil_offset) % N]["abstract_intent"]
            g_f2 = trials[(i + max(2, N // 3)) % N]["abstract_intent"]
            g_f3 = trials[(i + max(3, (2 * N) // 3)) % N]["abstract_intent"]
            # Ensure distractors do not collide with g_true
            used = {g_true}
            foils = []
            for cand_idx in [(i + foil_offset) % N, (i + max(2, N // 3)) % N, (i + max(3, (2 * N) // 3)) % N]:
                j = cand_idx
                while trials[j]["abstract_intent"] in used:
                    j = (j + 1) % N
                used.add(trials[j]["abstract_intent"])
                foils.append(trials[j]["abstract_intent"])
            pos4 = i % 4
            opts = list(foils)
            opts.insert(pos4, g_true)

            q_str = (
                "\nQuestion: Which communicative intent matches the person's thought above?\n"
                f"(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\n"
                "Answer (A, B, C, or D):"
            )
            q_ids = tok.encode(q_str, add_special_tokens=False)

            # (1) Direct 4-way QA (NoCoT, 1 forward pass!)
            lp_dir = forward_with_prefix_patch(model, dummy_ids + q_ids, L, V)
            sc_dir = _score_abcd_from_logp(lp_dir, abcd_ids)
            direct_hits.append(int(int(np.argmax(sc_dir)) == pos4))
            other_dir = np.mean([sc_dir[k] for k in range(4) if k != pos4])
            direct_margins.append(float(sc_dir[pos4] - other_dir))

            # (2) Direct Verbatim Readout from injected layer L
            readout_txt = greedy_readout_with_prefix_patch(
                model, tok, dummy_ids + readout_suffix_ids, L, V, max_tokens=16
            )
            ref_norm = " ".join(_norm_words(tr["true_sentence"]))
            hyp_norm = " ".join(_norm_words(readout_txt))
            exact_hits.append(int(ref_norm == hyp_norm and len(ref_norm) > 0))
            f1_scores.append(_token_f1(tr["true_sentence"], readout_txt))
            if i < 4:
                sample_readouts.append({"true": tr["true_sentence"], "readout": readout_txt})

            # (3) Two-Stage Verbalized Readout -> Layer-0 Re-Entry -> Same 4-way QA!
            reentry_str = f'The person is silently thinking: "{readout_txt}"' + q_str
            reentry_ids = tok.encode(reentry_str, add_special_tokens=False)
            lp_verb = forward_with_prefix_patch(model, reentry_ids, 0, None)
            sc_verb = _score_abcd_from_logp(lp_verb, abcd_ids)
            verb_hits.append(int(int(np.argmax(sc_verb)) == pos4))
            other_verb = np.mean([sc_verb[k] for k in range(4) if k != pos4])
            verb_margins.append(float(sc_verb[pos4] - other_verb))

            # Swapped negative control at mid layer
            if L == mid_L:
                V_sw = trial_hs[(i + foil_offset) % N][L]
                d_sw = [pad_id] * int(V_sw.shape[1])
                lp_sw = forward_with_prefix_patch(model, d_sw + q_ids, L, V_sw)
                sc_sw = _score_abcd_from_logp(lp_sw, abcd_ids)
                swapped_direct_hits.append(int(int(np.argmax(sc_sw)) == pos4))
                r_sw = greedy_readout_with_prefix_patch(
                    model, tok, d_sw + readout_suffix_ids, L, V_sw, max_tokens=16
                )
                lp_sw_v = forward_with_prefix_patch(
                    model,
                    tok.encode(f'The person is silently thinking: "{r_sw}"' + q_str, add_special_tokens=False),
                    0,
                    None,
                )
                swapped_verb_hits.append(int(int(np.argmax(_score_abcd_from_logp(lp_sw_v, abcd_ids))) == pos4))

        row = {
            "layer": L,
            "depth_frac": round(L / n_layers, 3),
            "direct_qa4_acc": float(np.mean(direct_hits)),
            "direct_qa4_margin": float(np.mean(direct_margins)),
            "readout_exact_acc": float(np.mean(exact_hits)),
            "readout_token_f1": float(np.mean(f1_scores)),
            "verbalized_l0_qa4_acc": float(np.mean(verb_hits)),
            "verbalized_l0_qa4_margin": float(np.mean(verb_margins)),
            "delta_verb_minus_direct": float(np.mean(verb_hits) - np.mean(direct_hits)),
            "samples": sample_readouts,
            "elapsed_s": round(time.perf_counter() - tL, 1),
        }
        if L == mid_L:
            row["swapped_direct_qa4_acc"] = float(np.mean(swapped_direct_hits))
            row["swapped_verbalized_qa4_acc"] = float(np.mean(swapped_verb_hits))
        per_layer[f"L{L}"] = row
        print(
            f"  L={L:2d}/{n_layers} ({100*L/n_layers:4.1f}%): "
            f"Direct_QA4={row['direct_qa4_acc']:5.1%} (m={row['direct_qa4_margin']:+.2f}) | "
            f"Readout_Exact={row['readout_exact_acc']:5.1%} (F1={row['readout_token_f1']:.3f}) | "
            f"Verbalized->L0_QA4={row['verbalized_l0_qa4_acc']:5.1%} (Δ={row['delta_verb_minus_direct']:+.1%}) "
            f"[{row['elapsed_s']}s]"
        )

    del model
    mx.clear_cache()
    return {
        "model": model_id,
        "n_layers": n_layers,
        "n_sentences": N,
        "per_layer": per_layer,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def run_part2_real_eeg_depth_sweep() -> dict:
    """
    Real 32-Ch Zero-NN Two-Hop Platonic Bridge (`EEG -> CC_dirJW_50K -> Qwen3-4B-4bit`) swept
    across depths `L in {2, 6, 12, 18, 24, 30}` + Direct vs Verbalized 4-Way Semantic Choice!
    """
    t0 = time.perf_counter()
    print("\n=== [PART 2] Real 32-Ch Zero-NN Two-Hop Platonic Bridge Depth Sweep (`Qwen3-4B-4bit`) ===")
    atlas = PurePhysics50KAtlas()
    d = np.load(WF_PAIRED, allow_pickle=True)
    X_eeg_all = np.asarray(d["X_eeg"], dtype=np.float64)
    texts = [str(t).strip().lower() for t in d["texts"]]

    word_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, w in enumerate(texts):
        word_to_idx[w].append(i)

    words, X_list, Zcc_list, nuis_list = [], [], [], []
    anchor_words, anchor_Zcc_list = [], []
    for w, idxs in sorted(word_to_idx.items()):
        if w in CLOSED_CLASS_STOPWORDS or len(w) < 3 or not w.isalpha():
            continue
        vc = atlas.embed_word(w)
        if vc is None:
            continue
        if len(idxs) >= 15:
            words.append(w)
            X_list.append(np.mean(X_eeg_all[idxs], axis=0))
            Zcc_list.append(vc)
            nuis_list.append([float(len(w)), float(np.log1p(len(idxs))), float(np.mean(idxs)) / len(texts)])
        elif len(idxs) >= 4:
            anchor_words.append(w)
            anchor_Zcc_list.append(vc)

    N_w = len(words)
    X_w = np.stack(X_list, axis=0)
    Z_cc = np.stack(Zcc_list, axis=0)
    Nuis = np.stack(nuis_list, axis=0)
    Z_cc_anc = np.stack(anchor_Zcc_list, axis=0)
    K_cls = 8
    cls_labels, cls_centers = k_means_spherical(Z_cc, k=K_cls, n_iters=30, seed=42)

    # Human-readable topic labels from top-4 central words of each unsupervised CC_dirJW_50K cluster
    cls_descs = []
    for c in range(K_cls):
        members = [j for j in range(N_w) if cls_labels[j] == c]
        sims = Z_cc[members] @ cls_centers[c]
        top_w = [words[members[k]] for k in np.argsort(-sims)[:4]]
        cls_descs.append(", ".join(top_w))

    # Precompute Hop-1 (`Zero-NN EEG -> CC_dirJW_50K`) OOF vectors ONCE (layer-independent!)
    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(N_w), 5)
    Z_hat_cc_raw = np.zeros_like(Z_cc)
    Z_hat_cc_resid = np.zeros_like(Z_cc)
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        man = ZeroNNCoherenceCapitalEEGManifold(dim=32, p=0.5, max_kappa=6.0, n_steps=120, seed=42 + fi).fit(X_w[tr])
        Z_te, _ = man.transform(X_w[te], n_steps=80)
        c1 = fit_rigid_procrustes(man.Z_ref_, Z_cc[tr], d_proj=20)
        z_rec = c1.h_mu[None, :] + c1.transform_source(Z_te) @ c1.Ph.T
        Z_hat_cc_raw[te] = z_rec / (np.linalg.norm(z_rec, axis=1, keepdims=True) + EPS)

        n_mu, n_sd = Nuis[tr].mean(axis=0), Nuis[tr].std(axis=0) + 1e-8
        N_tr = np.hstack([(Nuis[tr] - n_mu) / n_sd, np.ones((len(tr), 1))])
        N_te = np.hstack([(Nuis[te] - n_mu) / n_sd, np.ones((len(te), 1))])
        Bx, _, _, _ = np.linalg.lstsq(N_tr, X_w[tr], rcond=None)
        Bc, _, _, _ = np.linalg.lstsq(N_tr, Z_cc[tr], rcond=None)
        man_r = ZeroNNCoherenceCapitalEEGManifold(dim=32, p=0.5, max_kappa=6.0, n_steps=120, seed=142 + fi).fit(
            X_w[tr] - N_tr @ Bx
        )
        Z_te_r, _ = man_r.transform(X_w[te] - N_te @ Bx, n_steps=80)
        c1r = fit_rigid_procrustes(man_r.Z_ref_, Z_cc[tr] - N_tr @ Bc, d_proj=20)
        z_rrec = c1.h_mu[None, :] + c1r.transform_source(Z_te_r) @ c1r.Ph.T
        Z_hat_cc_resid[te] = z_rrec / (np.linalg.norm(z_rrec, axis=1, keepdims=True) + EPS)

    model, tok = mlx_lm.load("mlx-community/Qwen3-4B-4bit")
    n_layers = len(model.model.layers)
    abcd_ids = _get_abcd_ids(tok)
    sweep_layers = [2, 6, 12, 18, 24, 30]
    qa_layers = {6, 12, 24}

    S_cc = Z_cc @ Z_cc.T
    np.fill_diagonal(S_cc, -1e9)
    cc_top10_neighbors = [np.argsort(-S_cc[i])[:10].tolist() for i in range(N_w)]
    word_first_tok_id = [int(tok.encode(" " + w, add_special_tokens=False)[0]) for w in words]
    cls_tok_sets = [sorted(set(word_first_tok_id[j] for j in range(N_w) if cls_labels[j] == c)) for c in range(K_cls)]

    rng_pair = np.random.default_rng(2026)
    base_idx = np.zeros(N_w, dtype=int)
    shuf_idx = np.zeros(N_w, dtype=int)
    for i in range(N_w):
        diff = np.where(cls_labels != cls_labels[i])[0]
        base_idx[i] = int(rng_pair.choice(diff))
        shuf_idx[i] = int(rng_pair.choice(diff))

    # Extract hidden states for ALL sweep layers in ONE forward pass per word!
    print(f"  Extracting Qwen3-4B activations at layers {sweep_layers} for {N_w} eval + {len(anchor_words)} anchor words...")
    from run_pilot_d_live_eeg_steering import PREFIX_STR, SUFFIX_STR

    def extract_multi_layer_word(word: str) -> Tuple[Dict[int, np.ndarray], int, List[int]]:
        pw_ids = tok.encode(PREFIX_STR + word, add_special_tokens=True)
        full_ids = tok.encode(PREFIX_STR + word + SUFFIX_STR, add_special_tokens=True)
        si = len(pw_ids) - 1
        x = mx.array([full_ids])
        h = model.model.embed_tokens(x)
        mask = mlx_lm.models.base.create_attention_mask(h, None)
        want = set(sweep_layers)
        vecs = {}
        for li in range(max(sweep_layers) + 1):
            if li in want:
                vecs[li] = np.asarray(h[0, si].astype(mx.float32)).astype(np.float64)
            if li < max(sweep_layers):
                h = model.model.layers[li](h, mask, None)
        return vecs, si, full_ids

    H_llm_by_L = {L: np.zeros((N_w, model.args.hidden_size), dtype=np.float64) for L in sweep_layers}
    H_anc_by_L = {L: np.zeros((len(anchor_words), model.args.hidden_size), dtype=np.float64) for L in sweep_layers}
    subj_indices, full_ids_list = [], []
    for i, w in enumerate(words):
        vs, si, fids = extract_multi_layer_word(w)
        subj_indices.append(si)
        full_ids_list.append(fids)
        for L in sweep_layers:
            H_llm_by_L[L][i] = vs[L]
    for i, w in enumerate(anchor_words):
        vs, _, _ = extract_multi_layer_word(w)
        for L in sweep_layers:
            H_anc_by_L[L][i] = vs[L]

    per_layer = {}
    for L in sweep_layers:
        tL = time.perf_counter()
        H_llm = H_llm_by_L[L]
        H_anc = H_anc_by_L[L]

        H_oracle = np.zeros_like(H_llm)
        H_raw = np.zeros_like(H_llm)
        H_resid = np.zeros_like(H_llm)
        hop2_cos, bridge_raw_cos, bridge_resid_cos = [], [], []

        for fi in range(5):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(5) if j != fi])
            Z_tr_h2 = np.vstack([Z_cc_anc, Z_cc[tr]])
            H_tr_h2 = np.vstack([H_anc, H_llm[tr]])
            c2 = fit_rigid_procrustes(Z_tr_h2, H_tr_h2, d_proj=32)
            r_shell = float(np.mean(np.linalg.norm(H_tr_h2 - c2.h_mu[None, :], axis=1)))

            Ht = c2.project_target(H_llm[te])
            Ht_n = Ht / (np.linalg.norm(Ht, axis=1, keepdims=True) + EPS)

            zo = c2.transform_source(Z_cc[te])
            H_oracle[te] = shell_project_back(zo, c2, r_shell)
            hop2_cos.extend(np.sum((zo / (np.linalg.norm(zo, axis=1, keepdims=True) + EPS)) * Ht_n, axis=1).tolist())

            zr = c2.transform_source(Z_hat_cc_raw[te])
            H_raw[te] = shell_project_back(zr, c2, r_shell)
            bridge_raw_cos.extend(np.sum((zr / (np.linalg.norm(zr, axis=1, keepdims=True) + EPS)) * Ht_n, axis=1).tolist())

            zres = c2.transform_source(Z_hat_cc_resid[te])
            H_resid[te] = shell_project_back(zres, c2, r_shell)
            bridge_resid_cos.extend(np.sum((zres / (np.linalg.norm(zres, axis=1, keepdims=True) + EPS)) * Ht_n, axis=1).tolist())

        # Direct next-token associative steering across all 203 unseen words
        arms = ("CC50K_ORACLE", "BRIDGE_EEG_RAW", "BRIDGE_EEG_RESID", "SHUFFLED_NULL")
        nbr_lp = {a: [] for a in arms}
        cls_lo = {a: [] for a in arms}
        cls_acc = {a: [] for a in arms}

        for i in range(N_w):
            bi, si = int(base_idx[i]), int(shuf_idx[i])
            fids, s_pos = full_ids_list[bi], subj_indices[bi]
            c_donor = int(cls_labels[i])
            nbr_toks = sorted(set(word_first_tok_id[j] for j in cc_top10_neighbors[i] if j != bi))
            patches = {
                "CC50K_ORACLE": H_oracle[i],
                "BRIDGE_EEG_RAW": H_raw[i],
                "BRIDGE_EEG_RESID": H_resid[i],
                "SHUFFLED_NULL": H_raw[si],
            }
            for a in arms:
                lp = run_steered_forward(model, fids, s_pos, L, patches[a])
                nbr_lp[a].append(float(np.mean(lp[nbr_toks])))
                c_sc = np.array([float(np.mean(lp[cls_tok_sets[c]])) for c in range(K_cls)])
                cls_lo[a].append(float(c_sc[c_donor] - np.mean([c_sc[c] for c in range(K_cls) if c != c_donor])))
                cls_acc[a].append(int(int(np.argmax(c_sc)) == c_donor))

        def _contrast(test_a: str, ctrl_a: str = "SHUFFLED_NULL") -> dict:
            dn = np.array(nbr_lp[test_a]) - np.array(nbr_lp[ctrl_a])
            dc = np.array(cls_lo[test_a]) - np.array(cls_lo[ctrl_a])
            return {
                "delta_nbr": float(np.mean(dn)),
                "win_nbr": float(np.mean(dn > 0)),
                "p_nbr": float(stats.wilcoxon(dn, alternative="greater").pvalue),
                "delta_8cls": float(np.mean(dc)),
                "win_8cls": float(np.mean(dc > 0)),
                "p_8cls": float(stats.wilcoxon(dc, alternative="greater").pvalue),
                "acc_8cls": float(np.mean(cls_acc[test_a])),
            }

        row = {
            "layer": L,
            "depth_frac": round(L / n_layers, 3),
            "hop2_cc_to_llm_oof_cos": float(np.mean(hop2_cos)),
            "bridge_raw_oof_cos": float(np.mean(bridge_raw_cos)),
            "bridge_resid_oof_cos": float(np.mean(bridge_resid_cos)),
            "oracle_vs_shuf": _contrast("CC50K_ORACLE"),
            "raw_vs_shuf": _contrast("BRIDGE_EEG_RAW"),
            "resid_vs_shuf": _contrast("BRIDGE_EEG_RESID"),
            "shuf_acc_8cls": float(np.mean(cls_acc["SHUFFLED_NULL"])),
        }

        # Direct 4-Way Semantic Topic QA (NoCoT) vs Two-Stage Verbalized Readout at {6, 12, 24}
        if L in qa_layers:
            qa_sub = list(range(0, N_w, 3))  # 68 evenly spaced unseen content words
            qa_res = {}
            for arm_k, H_mat in [("ORACLE", H_oracle), ("BRIDGE_RESID", H_resid), ("SHUFFLED", None)]:
                dir_hits, verb_hits = [], []
                for idx in qa_sub:
                    bi, si = int(base_idx[idx]), int(shuf_idx[idx])
                    patch_v = H_raw[si] if H_mat is None else H_mat[idx]
                    c_true = int(cls_labels[idx])
                    # Pick 3 distinct distractor clusters (excluding base cluster to avoid easy elimination)
                    c_others = [c for c in range(K_cls) if c != c_true]
                    foils_c = [c_others[(idx + k * 2) % len(c_others)] for k in range(3)]
                    pos4 = idx % 4
                    opts_c = list(foils_c)
                    opts_c.insert(pos4, c_true)
                    q_tail = (
                        "\nQuestion: Which topic best matches the word's meaning?\n"
                        + "\n".join(f"({ch}) {cls_descs[c]}" for ch, c in zip("ABCD", opts_c))
                        + "\nAnswer (A, B, C, or D):"
                    )
                    # Direct 1-pass QA with vector patched at subj_idx of "The word {base} is closely associated with"
                    fids_qa = full_ids_list[bi] + tok.encode(q_tail, add_special_tokens=False)
                    lp_q = run_steered_forward(model, fids_qa, subj_indices[bi], L, patch_v)
                    dir_hits.append(int(int(np.argmax(_score_abcd_from_logp(lp_q, abcd_ids))) == pos4))

                    # Two-Stage Verbalized Readout: generate 6-token steered association, then feed at Layer 0!
                    cur_ids = list(full_ids_list[bi])
                    gen_ids = []
                    for _ in range(6):
                        lp_g = run_steered_forward(model, cur_ids, subj_indices[bi], L, patch_v)
                        nxt = int(np.argmax(lp_g))
                        gen_ids.append(nxt)
                        cur_ids.append(nxt)
                    assoc_txt = tok.decode(gen_ids).replace("\n", " ").strip()
                    reentry = f"A concept closely associated with: {assoc_txt}." + q_tail
                    lp_v = forward_with_prefix_patch(model, tok.encode(reentry, add_special_tokens=False), 0, None)
                    verb_hits.append(int(int(np.argmax(_score_abcd_from_logp(lp_v, abcd_ids))) == pos4))
                qa_res[arm_k] = {
                    "n": len(qa_sub),
                    "direct_qa4_acc": float(np.mean(dir_hits)),
                    "verbalized_l0_qa4_acc": float(np.mean(verb_hits)),
                }
            row["semantic_qa4"] = qa_res

        row["elapsed_s"] = round(time.perf_counter() - tL, 1)
        per_layer[f"L{L}"] = row
        qa_str = ""
        if "semantic_qa4" in row:
            qo = row["semantic_qa4"]["ORACLE"]
            qr = row["semantic_qa4"]["BRIDGE_RESID"]
            qs = row["semantic_qa4"]["SHUFFLED"]
            qa_str = (
                f" | QA4 Oracle={qo['direct_qa4_acc']:.0%}->{qo['verbalized_l0_qa4_acc']:.0%}, "
                f"EEG_RESID={qr['direct_qa4_acc']:.0%}->{qr['verbalized_l0_qa4_acc']:.0%}, "
                f"Shuf={qs['direct_qa4_acc']:.0%}->{qs['verbalized_l0_qa4_acc']:.0%}"
            )
        print(
            f"  L={L:2d}/{n_layers} ({100*L/n_layers:4.1f}%): Hop2_cos={row['hop2_cc_to_llm_oof_cos']:+.4f} | "
            f"Oracle Δnbr={row['oracle_vs_shuf']['delta_nbr']:+.3f} (8cls={row['oracle_vs_shuf']['acc_8cls']:.1%}) | "
            f"EEG_RESID Δnbr={row['resid_vs_shuf']['delta_nbr']:+.3f} (p={row['resid_vs_shuf']['p_nbr']:.3g}), "
            f"Δ8cls={row['resid_vs_shuf']['delta_8cls']:+.3f} (p={row['resid_vs_shuf']['p_8cls']:.3g}){qa_str}"
        )

    del model
    mx.clear_cache()
    return {
        "model": "mlx-community/Qwen3-4B-4bit",
        "n_layers": n_layers,
        "n_content_words": N_w,
        "n_disjoint_anchors": len(anchor_words),
        "cluster_descriptions": cls_descs,
        "per_layer": per_layer,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    with open(CACHE_RUXY, "r", encoding="utf-8") as f:
        ruxy = json.load(f)
    t15_trials = ruxy["Qwen25_7B"]["T15"]["t15_imagined_50w_eval"]

    p1_qwen = run_part1_clean_depth_sweep(
        "mlx-community/Qwen3-4B-4bit",
        [0, 4, 8, 12, 18, 24, 30],
        t15_trials,
    )
    p1_llama = run_part1_clean_depth_sweep(
        "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
        [0, 4, 8, 12, 16, 22, 26],
        t15_trials,
    )
    p2_eeg = run_part2_real_eeg_depth_sweep()

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "part1_qwen3_4b_clean_depth": p1_qwen,
        "part1_llama31_8b_clean_depth": p1_llama,
        "part2_real_32ch_eeg_platonic_depth": p2_eeg,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot D3A saved -> {OUT_JSON.name} ({out['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()
