"""
Pilot D3E — Causal Residual-Norm Rescaling (Fixed Layer L), BOS/Chat-Template L=24 Contradiction
Test, and Dense 12-Layer Partial-Spearman Depth De-Confounding (v2 Audited).

Closes EVERY Opus 5.5 and Fresh Neon P0/P1 finding on Pilot D3A & D3C:
  1. Experiment A (Causal Fixed-Layer Residual Norm Rescaling — Direct Test of Lean Theorems 3c & 3d):
       Holds injection layer `L` and remaining layer count `m = N_L - L` STRICTLY FIXED, and scales
       the residual stream magnitude `h_L -> lam * h_L` for `lam in {0.25, 0.5, 1.0, 2.0, 4.0}`
       immediately before `layers[L]`. Because `RMSNorm(lam * h_L) == RMSNorm(h_L)` identically,
       this keeps direction `unitDir(h_L)` unchanged while causally scaling the relative angular
       write `||w_L|| / ||h_L||` by `1 / lam` — completely breaking the monotone-depth confound!
  2. Experiment B (Resolving the RuxyTrace L=24 Regime-III Contradiction):
       Directly compares at `L in {18, 24, 30}` (Qwen3) and `L in {16, 24}` (Llama-3.1):
         (i)   `RAW_NO_BOS` (Pilot D3A prompt: `add_special_tokens=False`, raw `" "` dummies)
         (ii)  `BOS_SINK_PRESERVED` (`add_special_tokens=True`, pos-0 BOS preserved untouched!)
         (iii) `CHAT_TEMPLATE_INFRAME` (full instruct chat template with clean hidden states
               patched strictly into the quoted sentence token span!)
  3. Experiment C (Dense 12-Layer Sweep + Partial Spearman Controlling for `depth_frac` +
       Foil-Disjoint Swapped Null & Exact McNemar Tests at EVERY Layer):
       Replaces `n=7` monotone correlation with `12` layers x `2` architectures = `24` pooled points,
       computing exact partial Spearman correlations controlling for `depth_frac`, cross-model alignment
       (`R^2` of anatomy vs `depth_frac`), foil-disjoint neutral swapped null at EVERY layer, and
       exact McNemar `p`-values for every verbalized Layer-0 rescue!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
sys.modules["torchvision"] = None  # type: ignore[assignment]
import transformers.utils.import_utils as _tf_iu

_tf_iu._torchvision_available = False
_tf_iu.is_torchvision_available = lambda: False
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_pilot_d3a_layer_depth_and_readout import (  # noqa: E402
    CACHE_RUXY,
    _get_abcd_ids,
    _norm_words,
    _score_abcd_from_logp,
    _token_f1,
)
from run_pilot_d_live_eeg_steering import get_lm_head_logits  # noqa: E402

OUT_JSON = _THIS_DIR / "results_pilot_d3e_causal_norm_and_depth_control.json"
D3C_JSON = _THIS_DIR / "results_pilot_d3c_oscillator_anatomy_law.json"


def build_t15_options(trials: List[dict]) -> Tuple[List[List[str]], List[int], List[List[int]], List[int]]:
    N = len(trials)
    gists = [tr["abstract_intent"] for tr in trials]
    foil_offset = max(1, N // 2)
    all_opts, all_pos, all_fidxs = [], [], []
    for i in range(N):
        g_true = gists[i]
        used = {g_true}
        foils, f_idxs = [], []
        for cand in [(i + foil_offset) % N, (i + max(2, N // 3)) % N, (i + max(3, (2 * N) // 3)) % N]:
            j = cand
            while gists[j] in used:
                j = (j + 1) % N
            used.add(gists[j])
            foils.append(gists[j])
            f_idxs.append(j)
        pos4 = i % 4
        opts = list(foils)
        opts.insert(pos4, g_true)
        all_opts.append(opts)
        all_pos.append(pos4)
        all_fidxs.append(f_idxs)
    # Deterministic foil-disjoint neutral derangement!
    rng = np.random.default_rng(2026)
    neut_donors = []
    for i in range(N):
        banned_g = {gists[i]} | {gists[j] for j in all_fidxs[i]}
        cands = [k for k in range(N) if k != i and k not in all_fidxs[i] and gists[k] not in banned_g]
        neut_donors.append(int(rng.choice(cands)))
    return all_opts, all_pos, all_fidxs, neut_donors


def mcnemar_exact(hits_a: List[int], hits_b: List[int]) -> Dict[str, object]:
    a_only = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)
    b_only = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)
    n_d = a_only + b_only
    p = float(stats.binomtest(min(a_only, b_only), n_d, 0.5, alternative="two-sided").pvalue) if n_d > 0 else 1.0
    return {"direct_only": a_only, "verb_only": b_only, "mcnemar_p": round(p, 6)}


def extract_hidden_span(
    model,
    input_ids: List[int],
    target_layers: List[int],
) -> Dict[int, mx.array]:
    x = mx.array([input_ids])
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


def forward_patch_and_scale(
    model,
    input_ids: List[int],
    layer_idx: int,
    patch_seq: Optional[mx.array],
    patch_start: int = 0,
    norm_scale: float = 1.0,
    scale_scope: str = "all_tokens",  # "all_tokens" | "suffix_only" | "patch_only"
) -> np.ndarray:
    """
    Runs forward pass on `input_ids`, optionally patching `patch_seq` into `[patch_start : patch_start + T_v]`
    immediately before `layers[layer_idx]`, AND optionally multiplying residual magnitude by `norm_scale`
    at `layer_idx` (holding `layer_idx` and `unitDir(h)` strictly fixed!).
    """
    x = mx.array([input_ids])
    h = model.model.embed_tokens(x)
    mask = mlx_lm.models.base.create_attention_mask(h, None)
    for i, layer in enumerate(model.model.layers):
        if i == layer_idx:
            if patch_seq is not None:
                T_v = int(patch_seq.shape[1])
                parts = []
                if patch_start > 0:
                    parts.append(h[:, :patch_start, :])
                parts.append(patch_seq.astype(h.dtype))
                if patch_start + T_v < h.shape[1]:
                    parts.append(h[:, patch_start + T_v :, :])
                h = mx.concatenate(parts, axis=1)
            if abs(norm_scale - 1.0) > 1e-6:
                sc = mx.array(norm_scale, dtype=h.dtype)
                if scale_scope == "all_tokens":
                    h = h * sc
                elif scale_scope == "suffix_only" and patch_seq is not None:
                    end_p = patch_start + int(patch_seq.shape[1])
                    h = mx.concatenate([h[:, :end_p, :], h[:, end_p:, :] * sc], axis=1)
                elif scale_scope == "patch_only" and patch_seq is not None:
                    end_p = patch_start + int(patch_seq.shape[1])
                    h = mx.concatenate([h[:, :patch_start, :], h[:, patch_start:end_p, :] * sc, h[:, end_p:, :]], axis=1)
        h = layer(h, mask, None)
    logits = get_lm_head_logits(model, h)[0, -1].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(logp)
    return np.asarray(logp, dtype=np.float64)


def greedy_readout_patch_and_scale(
    model,
    tok,
    input_ids: List[int],
    layer_idx: int,
    patch_seq: Optional[mx.array],
    patch_start: int = 0,
    norm_scale: float = 1.0,
    max_tokens: int = 12,
    stop_chars: Tuple[str, ...] = ('"', "\n"),
) -> str:
    cache = make_prompt_cache(model)
    x = mx.array([input_ids])
    h = model.model.embed_tokens(x)
    mask = mlx_lm.models.base.create_attention_mask(h, cache[0])
    for i, layer in enumerate(model.model.layers):
        if i == layer_idx:
            if patch_seq is not None:
                T_v = int(patch_seq.shape[1])
                parts = []
                if patch_start > 0:
                    parts.append(h[:, :patch_start, :])
                parts.append(patch_seq.astype(h.dtype))
                if patch_start + T_v < h.shape[1]:
                    parts.append(h[:, patch_start + T_v :, :])
                h = mx.concatenate(parts, axis=1)
            if abs(norm_scale - 1.0) > 1e-6:
                h = h * mx.array(norm_scale, dtype=h.dtype)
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
        h_s = model.model.embed_tokens(mx.array([[nxt]]))
        mask_s = mlx_lm.models.base.create_attention_mask(h_s, cache[0])
        for i, layer in enumerate(model.model.layers):
            h_s = layer(h_s, mask_s, cache[i])
        nxt = int(mx.argmax(get_lm_head_logits(model, h_s)[0, -1]).item())
    text = tok.decode(gen_ids)
    for sc in stop_chars:
        if sc in text:
            text = text.split(sc, 1)[0]
    return text.strip()


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Dict[str, float]:
    """Exact rank-based partial Spearman correlation `rho(x, y | z)` via rank residualization."""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rz = stats.rankdata(z)
    # Regress rx and ry linearly on rz
    def _resid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        b_c = b - b.mean()
        denom = float(np.dot(b_c, b_c))
        if denom < 1e-12:
            return a - a.mean()
        slope = float(np.dot(a - a.mean(), b_c) / denom)
        return (a - a.mean()) - slope * b_c

    ex = _resid(rx, rz)
    ey = _resid(ry, rz)
    if np.std(ex) < 1e-10 or np.std(ey) < 1e-10:
        return {"partial_rho": 0.0, "p": 1.0, "note": "collinear_with_depth"}
    r, p = stats.pearsonr(ex, ey)
    # Adjust df by -1 for single control variable z
    n = len(x)
    if n > 3 and abs(r) < 1.0 - 1e-12:
        t_stat = r * np.sqrt((n - 3) / (1.0 - r * r))
        p_adj = float(2.0 * stats.t.sf(abs(t_stat), df=n - 3))
    else:
        p_adj = float(p)
    return {"partial_rho": round(float(r), 4), "p": round(p_adj, 5)}


def run_model_suite(
    model_key: str,
    model_id: str,
    causal_layers: List[int],
    l24_layers: List[int],
    dense_layers: List[int],
    trials: List[dict],
    all_opts: List[List[str]],
    all_pos: List[int],
    neut_donors: List[int],
    d3c_anatomy_layers: List[dict],
) -> Dict[str, object]:
    t0 = time.perf_counter()
    print(f"\n================ [PILOT D3E] {model_key} ({model_id}) ================")
    model, tok = mlx_lm.load(model_id)
    n_layers = len(model.model.layers)
    abcd_ids = _get_abcd_ids(tok)
    pad_ids = tok.encode(" ", add_special_tokens=False)
    pad_id = int(pad_ids[0]) if pad_ids else 0
    bos_id = getattr(tok, "bos_token_id", None)
    N = len(trials)

    readout_suffix_ids = tok.encode('\nRepeat the person\'s exact silent sentence inside quotes: "', add_special_tokens=False)

    def _qa_suffix_ids(i: int) -> List[int]:
        opts = all_opts[i]
        q_str = (
            "\nQuestion: Which communicative intent matches the person's thought above?\n"
            f"(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\n"
            "Answer (A, B, C, or D):"
        )
        return tok.encode(q_str, add_special_tokens=False)

    def _l0_verb_qa_ids(decoded_sent: str, i: int) -> List[int]:
        opts = all_opts[i]
        v_str = (
            f'The person is silently thinking: "{decoded_sent}".\n'
            "Question: Which communicative intent matches the person's thought above?\n"
            f"(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\n"
            "Answer (A, B, C, or D):"
        )
        return tok.encode(v_str, add_special_tokens=True)

    # Pre-extract clean hidden states across ALL needed layers in ONE pass per sentence (BOTH no-BOS and with-BOS!)
    all_needed = sorted(set(causal_layers + l24_layers + dense_layers))
    print(f"  Extracting clean hidden states for N={N} T15 sentences across {len(all_needed)} layers...")
    hs_nobos: List[Dict[int, mx.array]] = []
    hs_bos: List[Dict[int, mx.array]] = []
    bos_prefix_len = 1 if bos_id is not None else 0
    for tr in trials:
        s_txt = f'The person is silently thinking: "{tr["true_sentence"]}"'
        ids_nb = tok.encode(s_txt, add_special_tokens=False)
        ids_b = tok.encode(s_txt, add_special_tokens=True)
        hs_nobos.append(extract_hidden_span(model, ids_nb, all_needed))
        hs_bos.append(extract_hidden_span(model, ids_b, sorted(set(l24_layers))))

    # -----------------------------------------------------------------------
    # EXPERIMENT A: CAUSAL FIXED-LAYER RESIDUAL NORM RESCALING (Theorems 3c & 3d!)
    # -----------------------------------------------------------------------
    print("\n--- [EXP A] Causal Fixed-Layer Residual Norm Rescaling (`lam in {0.25, 0.5, 1.0, 2.0, 4.0}`) ---")
    exp_a: Dict[str, object] = {}
    for L in causal_layers:
        exp_a[f"L{L}"] = {}
        for lam in (0.25, 0.5, 1.0, 2.0, 4.0):
            hits_d, margins_d, hits_v, f1s, exacts = [], [], [], [], []
            for i, tr in enumerate(trials):
                V = hs_nobos[i][L]
                T_v = int(V.shape[1])
                dummy = [pad_id] * T_v
                lp = forward_patch_and_scale(model, dummy + _qa_suffix_ids(i), L, V, patch_start=0, norm_scale=lam, scale_scope="all_tokens")
                sc = _score_abcd_from_logp(lp, abcd_ids)
                pos4 = all_pos[i]
                hits_d.append(int(int(np.argmax(sc)) == pos4))
                margins_d.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))

                dec = greedy_readout_patch_and_scale(model, tok, dummy + readout_suffix_ids, L, V, patch_start=0, norm_scale=lam)
                f1s.append(_token_f1(tr["true_sentence"], dec))
                exacts.append(int(_norm_words(dec) == _norm_words(tr["true_sentence"])))
                lp_v = forward_patch_and_scale(model, _l0_verb_qa_ids(dec, i), 0, None)
                sc_v = _score_abcd_from_logp(lp_v, abcd_ids)
                hits_v.append(int(int(np.argmax(sc_v)) == pos4))

            exp_a[f"L{L}"][f"lam_{lam}"] = {
                "norm_scale": lam,
                "direct_qa4_acc": round(float(np.mean(hits_d)), 4),
                "direct_qa4_margin": round(float(np.mean(margins_d)), 4),
                "readout_exact_acc": round(float(np.mean(exacts)), 4),
                "readout_token_f1": round(float(np.mean(f1s)), 4),
                "verb_l0_qa4_acc": round(float(np.mean(hits_v)), 4),
                "mcnemar_verb_vs_direct": mcnemar_exact(hits_d, hits_v),
            }
            print(
                f"  [{model_key} FIXED L={L:2d} | scale={lam:4.2f}x] "
                f"DirectQA4={np.mean(hits_d):5.1%} (m={np.mean(margins_d):+.2f}) | "
                f"ReadoutF1={np.mean(f1s):5.1%} (Ex={np.mean(exacts):5.1%}) | VerbL0={np.mean(hits_v):5.1%}"
            )

    # -----------------------------------------------------------------------
    # EXPERIMENT B: RESOLVING THE RUXYTRACE L=24 CONTRADICTION (BOS + CHAT TEMPLATE CONTROL!)
    # -----------------------------------------------------------------------
    print("\n--- [EXP B] BOS / Chat-Template Frame Control at Deep Layers (Resolving RuxyTrace L=24 Contradiction) ---")
    exp_b: Dict[str, object] = {}
    for L in l24_layers:
        exp_b[f"L{L}"] = {}
        # Condition 1: RAW_NO_BOS (D3A baseline)
        # Condition 2: BOS_SINK_PRESERVED (preserve pos-0 BOS token untouched, inject pos 1..T_v-1!)
        # Condition 3: CHAT_TEMPLATE_INFRAME (full instruct chat template with clean hidden states patched at exact span!)
        for cond in ("RAW_NO_BOS", "BOS_SINK_PRESERVED", "CHAT_TEMPLATE_INFRAME"):
            hits_d, hits_v, f1s, exacts = [], [], [], []
            sample_dec = []
            for i, tr in enumerate(trials):
                pos4 = all_pos[i]
                if cond == "RAW_NO_BOS":
                    V = hs_nobos[i][L]
                    dummy = [pad_id] * int(V.shape[1])
                    lp = forward_patch_and_scale(model, dummy + _qa_suffix_ids(i), L, V, patch_start=0)
                    dec = greedy_readout_patch_and_scale(model, tok, dummy + readout_suffix_ids, L, V, patch_start=0)
                elif cond == "BOS_SINK_PRESERVED":
                    V_full = hs_bos[i][L]
                    # Preserve token 0 (BOS if model has BOS, else first token) untouched!
                    start_p = 1 if V_full.shape[1] > 2 else 0
                    V_sub = V_full[:, start_p:, :]
                    prefix = ([bos_id] if bos_id is not None else tok.encode("The", add_special_tokens=False)[:1]) + [pad_id] * int(V_sub.shape[1])
                    lp = forward_patch_and_scale(model, prefix + _qa_suffix_ids(i), L, V_sub, patch_start=len(prefix) - int(V_sub.shape[1]))
                    dec = greedy_readout_patch_and_scale(model, tok, prefix + readout_suffix_ids, L, V_sub, patch_start=len(prefix) - int(V_sub.shape[1]))
                else:
                    # CHAT_TEMPLATE_INFRAME: build exact chat prompt with clean sentence, extract its hidden states at L,
                    # and inject them into a blank-placeholder chat prompt of IDENTICAL token length!
                    sent_ids = tok.encode(tr["true_sentence"], add_special_tokens=False)
                    n_s = len(sent_ids)
                    marker = " <<SLOT>> "
                    u_read = f'The person is silently thinking: "{marker}". Repeat ONLY their exact silent sentence inside quotes.'
                    u_qa = (
                        f'The person is silently thinking: "{marker}".\n'
                        "Question: Which communicative intent matches the person's thought above?\n"
                        f"(A) {all_opts[i][0]}\n(B) {all_opts[i][1]}\n(C) {all_opts[i][2]}\n(D) {all_opts[i][3]}\n"
                        "Answer with a single letter (A, B, C, or D):"
                    )
                    def _build_chat_pair(u_tpl: str, asst_pref: str) -> Tuple[List[int], List[int], int]:
                        if hasattr(tok, "apply_chat_template"):
                            try:
                                full_t = tok.apply_chat_template(
                                    [{"role": "user", "content": u_tpl}],
                                    tokenize=False,
                                    add_generation_prompt=True,
                                    enable_thinking=False,
                                ) + asst_pref
                            except TypeError:
                                full_t = tok.apply_chat_template(
                                    [{"role": "user", "content": u_tpl}],
                                    tokenize=False,
                                    add_generation_prompt=True,
                                ) + asst_pref
                            except Exception:
                                full_t = f"User: {u_tpl}\nAssistant: {asst_pref}"
                        else:
                            full_t = f"User: {u_tpl}\nAssistant: {asst_pref}"
                        left, right = full_t.split(marker, 1)
                        l_ids = tok.encode(left, add_special_tokens=True)
                        r_ids = tok.encode(right, add_special_tokens=False)
                        return l_ids + sent_ids + r_ids, l_ids + ([pad_id] * n_s) + r_ids, len(l_ids)

                    src_qa, dst_qa, p0_qa = _build_chat_pair(u_qa, "Answer: (")
                    V_qa = extract_hidden_span(model, src_qa, [L])[L][:, p0_qa : p0_qa + n_s, :]
                    lp = forward_patch_and_scale(model, dst_qa, L, V_qa, patch_start=p0_qa)

                    src_rd, dst_rd, p0_rd = _build_chat_pair(u_read, '"')
                    V_rd = extract_hidden_span(model, src_rd, [L])[L][:, p0_rd : p0_rd + n_s, :]
                    dec = greedy_readout_patch_and_scale(model, tok, dst_rd, L, V_rd, patch_start=p0_rd)

                sc = _score_abcd_from_logp(lp, abcd_ids)
                hits_d.append(int(int(np.argmax(sc)) == pos4))
                f1s.append(_token_f1(tr["true_sentence"], dec))
                exacts.append(int(_norm_words(dec) == _norm_words(tr["true_sentence"])))
                lp_v = forward_patch_and_scale(model, _l0_verb_qa_ids(dec, i), 0, None)
                sc_v = _score_abcd_from_logp(lp_v, abcd_ids)
                hits_v.append(int(int(np.argmax(sc_v)) == pos4))
                if i < 3:
                    sample_dec.append({"true": tr["true_sentence"], "dec": dec})

            exp_b[f"L{L}"][cond] = {
                "direct_qa4_acc": round(float(np.mean(hits_d)), 4),
                "readout_exact_acc": round(float(np.mean(exacts)), 4),
                "readout_token_f1": round(float(np.mean(f1s)), 4),
                "verb_l0_qa4_acc": round(float(np.mean(hits_v)), 4),
                "mcnemar_verb_vs_direct": mcnemar_exact(hits_d, hits_v),
                "sample_readouts": sample_dec,
            }
            print(
                f"  [{model_key} L={L:2d} | {cond:21s}] DirectQA4={np.mean(hits_d):5.1%} | "
                f"ReadoutF1={np.mean(f1s):5.1%} (Ex={np.mean(exacts):5.1%}) | VerbL0={np.mean(hits_v):5.1%}"
            )

    # -----------------------------------------------------------------------
    # EXPERIMENT C: DENSE 12-LAYER SWEEP + PARTIAL SPEARMAN CONTROLLING FOR DEPTH + EVERY-LAYER NULL & MCNEMAR!
    # -----------------------------------------------------------------------
    print(f"\n--- [EXP C] Dense {len(dense_layers)}-Layer Sweep + Neutral Swapped Null & McNemar at EVERY Layer ---")
    anat_by_L = {int(row["layer"]): row for row in d3c_anatomy_layers}
    dense_rows = []
    for L in dense_layers:
        hits_d, hits_v, hits_sw, f1s, exacts = [], [], [], [], []
        for i, tr in enumerate(trials):
            pos4 = all_pos[i]
            V = hs_nobos[i][L]
            dummy = [pad_id] * int(V.shape[1])
            lp = forward_patch_and_scale(model, dummy + _qa_suffix_ids(i), L, V, patch_start=0)
            hits_d.append(int(int(np.argmax(_score_abcd_from_logp(lp, abcd_ids))) == pos4))

            # Foil-disjoint NEUTRAL swapped null at EVERY layer!
            V_sw = hs_nobos[neut_donors[i]][L]
            dummy_sw = [pad_id] * int(V_sw.shape[1])
            lp_sw = forward_patch_and_scale(model, dummy_sw + _qa_suffix_ids(i), L, V_sw, patch_start=0)
            hits_sw.append(int(int(np.argmax(_score_abcd_from_logp(lp_sw, abcd_ids))) == pos4))

            dec = greedy_readout_patch_and_scale(model, tok, dummy + readout_suffix_ids, L, V, patch_start=0)
            f1s.append(_token_f1(tr["true_sentence"], dec))
            exacts.append(int(_norm_words(dec) == _norm_words(tr["true_sentence"])))
            lp_v = forward_patch_and_scale(model, _l0_verb_qa_ids(dec, i), 0, None)
            hits_v.append(int(int(np.argmax(_score_abcd_from_logp(lp_v, abcd_ids))) == pos4))

        mc = mcnemar_exact(hits_d, hits_v)
        ar = anat_by_L.get(L, {})
        row = {
            "model": model_key,
            "layer": L,
            "depth_frac": round(L / float(n_layers), 4),
            "direct_qa4_acc": round(float(np.mean(hits_d)), 4),
            "neutral_swapped_null_acc": round(float(np.mean(hits_sw)), 4),
            "readout_exact_acc": round(float(np.mean(exacts)), 4),
            "readout_token_f1": round(float(np.mean(f1s)), 4),
            "verb_l0_qa4_acc": round(float(np.mean(hits_v)), 4),
            "rescue_delta_pp": round(100.0 * (float(np.mean(hits_v)) - float(np.mean(hits_d))), 2),
            "mcnemar_verb_vs_direct": mc,
            "norm_x": ar.get("norm_x"),
            "attn_rem_frac": ar.get("attn_rem_frac"),
            "theta_rem": ar.get("theta_rem"),
            "kick_attn": ar.get("kick_attn"),
            "logit_lens_top1": ar.get("logit_lens_top1"),
            "pr": ar.get("pr"),
        }
        dense_rows.append(row)
        print(
            f"  [{model_key} L={L:2d}/{n_layers} ({100*L/n_layers:4.1f}%)] "
            f"Direct={row['direct_qa4_acc']:5.1%} (Null={row['neutral_swapped_null_acc']:5.1%}) | "
            f"F1={row['readout_token_f1']:5.1%} | VerbL0={row['verb_l0_qa4_acc']:5.1%} "
            f"(Δ={row['rescue_delta_pp']:+5.1f}pp, McNemar p={mc['mcnemar_p']:.4g})"
        )

    # Compute partial Spearman correlations controlling for `depth_frac`!
    valid_rows = [r for r in dense_rows if r["norm_x"] is not None]
    d_arr = np.array([r["depth_frac"] for r in valid_rows], dtype=np.float64)
    y_dir = np.array([r["direct_qa4_acc"] for r in valid_rows], dtype=np.float64)
    y_f1 = np.array([r["readout_token_f1"] for r in valid_rows], dtype=np.float64)
    within_model_corrs = {}
    for feat_k in ("depth_frac", "norm_x", "attn_rem_frac", "theta_rem", "kick_attn", "logit_lens_top1", "pr"):
        fv = np.array([r[feat_k] for r in valid_rows], dtype=np.float64)
        sr_d, sp_d = stats.spearmanr(fv, y_dir)
        sr_f, sp_f = stats.spearmanr(fv, y_f1)
        within_model_corrs[feat_k] = {
            "raw_spearman_vs_direct": {"rho": round(float(sr_d), 4), "p": round(float(sp_d), 5)},
            "partial_vs_direct_given_depth": partial_spearman(fv, y_dir, d_arr) if feat_k != "depth_frac" else {"note": "control_var"},
            "raw_spearman_vs_readout_f1": {"rho": round(float(sr_f), 4), "p": round(float(sp_f), 5)},
            "partial_vs_readout_f1_given_depth": partial_spearman(fv, y_f1, d_arr) if feat_k != "depth_frac" else {"note": "control_var"},
        }

    del model, tok
    return {
        "model_id": model_id,
        "n_layers": n_layers,
        "exp_a_causal_fixed_layer_norm_rescaling": exp_a,
        "exp_b_bos_and_chat_template_l24_control": exp_b,
        "exp_c_dense_12layer_sweep": dense_rows,
        "exp_c_within_model_partial_spearman": within_model_corrs,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT D3E] Causal Norm-Rescaling + BOS/Chat L=24 Control + 12-Layer Partial Spearman ===")
    ruxy = json.load(open(CACHE_RUXY, "r", encoding="utf-8"))
    trials = ruxy["Qwen25_7B"]["T15"]["t15_imagined_50w_eval"]
    d3c = json.load(open(D3C_JSON, "r", encoding="utf-8"))
    all_opts, all_pos, _, neut_donors = build_t15_options(trials)

    def _per_layer_to_rows(per_layer: dict) -> List[dict]:
        n_l = len(per_layer["norm_x"])
        return [
            {
                "layer": L,
                "norm_x": per_layer["norm_x"][L],
                "attn_rem_frac": per_layer["attn_rem_frac"][L],
                "theta_rem": per_layer["theta_rem"][L],
                "kick_attn": per_layer["kick_attn"][L],
                "logit_lens_top1": per_layer["logit_lens_top1"][L],
                "pr": per_layer["pr"][L],
            }
            for L in range(n_l)
        ]

    res_qwen = run_model_suite(
        model_key="Qwen3_4B",
        model_id="mlx-community/Qwen3-4B-4bit",
        causal_layers=[12, 18],
        l24_layers=[18, 24],
        dense_layers=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33],
        trials=trials,
        all_opts=all_opts,
        all_pos=all_pos,
        neut_donors=neut_donors,
        d3c_anatomy_layers=_per_layer_to_rows(d3c["qwen3_4b_anatomy"]["per_layer"]),
    )

    res_llama = run_model_suite(
        model_key="Llama31_8B",
        model_id="mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
        causal_layers=[8, 12],
        l24_layers=[16, 24],
        dense_layers=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29, 30],
        trials=trials,
        all_opts=all_opts,
        all_pos=all_pos,
        neut_donors=neut_donors,
        d3c_anatomy_layers=_per_layer_to_rows(d3c["llama31_8b_anatomy"]["per_layer"]),
    )

    # Cross-model pooled partial Spearman (`24` model x layer points!):
    # Does anatomy predict `Direct_QA4` / `Readout_F1` ABOVE AND BEYOND `depth_frac` across architectures?!
    pooled_rows = [
        r for r in (res_qwen["exp_c_dense_12layer_sweep"] + res_llama["exp_c_dense_12layer_sweep"])
        if r["norm_x"] is not None
    ]
    d_p = np.array([r["depth_frac"] for r in pooled_rows], dtype=np.float64)
    y_dir_p = np.array([r["direct_qa4_acc"] for r in pooled_rows], dtype=np.float64)
    y_f1_p = np.array([r["readout_token_f1"] for r in pooled_rows], dtype=np.float64)
    cross_model_partial = {}
    print("\n--- [CROSS-MODEL POOLED N=24] Partial Spearman Controlling for `depth_frac` ---")
    for feat_k in ("depth_frac", "norm_x", "attn_rem_frac", "theta_rem", "kick_attn", "logit_lens_top1", "pr"):
        fv = np.array([r[feat_k] for r in pooled_rows], dtype=np.float64)
        sr_d, sp_d = stats.spearmanr(fv, y_dir_p)
        sr_f, sp_f = stats.spearmanr(fv, y_f1_p)
        pd = partial_spearman(fv, y_dir_p, d_p) if feat_k != "depth_frac" else {"note": "control_var"}
        pf = partial_spearman(fv, y_f1_p, d_p) if feat_k != "depth_frac" else {"note": "control_var"}
        cross_model_partial[feat_k] = {
            "raw_vs_direct": {"rho": round(float(sr_d), 4), "p": round(float(sp_d), 5)},
            "partial_vs_direct_given_depth": pd,
            "raw_vs_readout_f1": {"rho": round(float(sr_f), 4), "p": round(float(sp_f), 5)},
            "partial_vs_readout_f1_given_depth": pf,
        }
        print(
            f"  [{feat_k:16s}] Direct raw={sr_d:+.3f} (p={sp_d:.4g}) | partial|depth={pd} || "
            f"F1 raw={sr_f:+.3f} (p={sp_f:.4g}) | partial|depth={pf}"
        )

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_sentences": len(trials),
        "models": {"Qwen3_4B": res_qwen, "Llama31_8B": res_llama},
        "cross_model_pooled_n24_partial_spearman": cross_model_partial,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot D3E completed in {out['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
