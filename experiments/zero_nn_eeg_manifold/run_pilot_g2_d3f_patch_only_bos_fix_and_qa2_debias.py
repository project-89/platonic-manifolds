"""
Pilot G2 — Theorem-Driven Causal Interventions on Frozen Transformers (Theorems 3e-3g, 4c & Kunz QA2 Debias).

Directly tests three high-value hypotheses raised by our Lean 4 v3 theorems and Round-2/Round-3 audits:
  1. **G2-A (Theorems 3e–3g — Isolated `patch_only` Goldilocks Norm Scaling + Direct `‖w‖/‖h‖` Measurement):**
     Scales ONLY the injected sentence tokens `[patch_start : patch_start + T_v]` (NEVER touching question
     or readout prompt tokens!) across `lam in {0.25, 0.5, 1.0, 2.0, 4.0}` at fixed `L = 12` (`Qwen3-4B-4bit`)
     and `L = 8` (`Meta-Llama-3.1-8B-Instruct-4bit`), `N = 50` T15 sentences.
     Simultaneously measures the exact Theorem 3f/3g geometric observables on the patched tokens at layer `L`:
       - `ratio_w_over_h = ‖w_L‖ / ‖h_L‖` (where `w_L = h_{L+1}(lam) - lam * h_L` is the block write!)
       - `delta_write = ‖unitDir(h_{L+1}) - unitDir(h_L)‖` vs Theorem 3f bound `2 * ‖w_L‖ / (lam * ‖h_L‖)`
       - `delta_keep  = ‖unitDir(h_{L+1}) - unitDir(w_L)‖` vs Theorem 3f bound `2 * (lam * ‖h_L‖) / ‖w_L‖`
  2. **G2-B (Theorem 4c — Fixed `Llama-3.1-8B` `BOS_SINK_PRESERVED` with Explicit `bos_id = 128000`):**
     Fixes `run_pilot_d3e:303`'s tokenizer mismatch (`add_special_tokens=True` omitted `<|begin_of_text|>` on
     Llama-3.1) by prepending `[bos_id]` explicitly when absent, and tests `RAW_NO_BOS` vs
     `BOS_SINK_PRESERVED_FIXED` at `L = 16` and `L = 24` (`N = 50` T15 sentences).
  3. **G2-C (Order-Swap Debiased `(T, F) + (F, T)` `Qwen3-4B` QA2 on Kunz `F3c` `PRIMARY` & `Oracle`):**
     Cancels Qwen3-4B-4bit's raw `(A)`-vs-`(B)` option-position prior by scoring both option orders
     `(true, foil)` and `(foil, true)` on the exact saved `F3c` `PRIMARY_causal_online_val_locked`
     sentences (`N = 100`) and clean `Oracle` (`N = 100`), with paired McNemar vs Zero-LLM `CC_dirJW_50K`.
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
    _get_abcd_ids,
    _norm_words,
    _score_abcd_from_logp,
    _token_f1,
    get_lm_head_logits,
)
from run_pilot_d3e_causal_norm_and_depth_control import (  # noqa: E402
    build_t15_options,
    extract_hidden_span,
    forward_patch_and_scale,
    mcnemar_exact,
)
from run_pilot_f3c_kunz_preregistered_causal import (  # noqa: E402
    OUT_JSON as F3C_JSON,
    OUT_OOF_JSON as F3C_OOF_JSON,
    build_qa_options,
    mcnemar_exact_p,
)

RUXY_TRIALS = _THIS_DIR / "cache" / "ruxytrace" / "is5_all_trials.json"
OUT_JSON = _THIS_DIR / "results_pilot_g2_d3f_patch_only_bos_fix_and_qa2_debias.json"


def greedy_readout_with_scope(
    model,
    tok,
    input_ids: List[int],
    layer_idx: int,
    patch_seq: Optional[mx.array],
    patch_start: int = 0,
    norm_scale: float = 1.0,
    scale_scope: str = "patch_only",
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
                sc = mx.array(norm_scale, dtype=h.dtype)
                if scale_scope == "all_tokens" or patch_seq is None:
                    h = h * sc
                elif scale_scope == "patch_only":
                    end_p = patch_start + int(patch_seq.shape[1])
                    h = mx.concatenate([h[:, :patch_start, :], h[:, patch_start:end_p, :] * sc, h[:, end_p:, :]], axis=1)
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


def measure_block_goldilocks_geometry(
    model,
    input_ids: List[int],
    layer_idx: int,
    patch_seq: mx.array,
    norm_scale: float,
) -> Dict[str, float]:
    """Directly measures Theorem 3f/3g geometric observables on the patched span at layer `layer_idx`."""
    x = mx.array([input_ids])
    h = model.model.embed_tokens(x)
    mask = mlx_lm.models.base.create_attention_mask(h, None)
    for i in range(layer_idx):
        h = model.model.layers[i](h, mask, None)
    T_v = int(patch_seq.shape[1])
    h_base = patch_seq.astype(h.dtype)
    sc = mx.array(norm_scale, dtype=h.dtype)
    h_in_patch = h_base * sc
    if T_v < h.shape[1]:
        h_in = mx.concatenate([h_in_patch, h[:, T_v:, :]], axis=1)
    else:
        h_in = h_in_patch
    h_out = model.model.layers[layer_idx](h_in, mask, None)
    mx.eval(h_base, h_in_patch, h_out)

    H0 = np.asarray(h_base[0].astype(mx.float32), dtype=np.float64)        # (T_v, D)
    H_in = np.asarray(h_in_patch[0].astype(mx.float32), dtype=np.float64)  # lam * H0
    H_out = np.asarray(h_out[0, :T_v].astype(mx.float32), dtype=np.float64)
    W_blk = H_out - H_in  # actual block write w(lam)

    eps = 1e-12
    n_h = np.linalg.norm(H0, axis=1) + eps
    n_w = np.linalg.norm(W_blk, axis=1) + eps
    u_h = H0 / n_h[:, None]
    u_w = W_blk / n_w[:, None]
    u_out = H_out / (np.linalg.norm(H_out, axis=1, keepdims=True) + eps)

    d_write = np.linalg.norm(u_out - u_h, axis=1)
    d_keep = np.linalg.norm(u_out - u_w, axis=1)
    b_write = 2.0 * n_w / (norm_scale * n_h)
    b_keep = 2.0 * (norm_scale * n_h) / n_w
    return {
        "mean_w_over_h_ratio": float(np.mean(n_w / n_h)),
        "mean_delta_write": float(np.mean(d_write)),
        "mean_thm3f_write_upper_bound": float(np.mean(b_write)),
        "thm3f_write_bound_holds_all_tokens": bool(np.all(d_write <= b_write + 1e-5)),
        "mean_delta_keep": float(np.mean(d_keep)),
        "mean_thm3f_keep_upper_bound": float(np.mean(b_keep)),
        "thm3f_keep_bound_holds_all_tokens": bool(np.all(d_keep <= b_keep + 1e-5)),
    }


def run_g2_model(
    model_key: str,
    model_id: str,
    fixed_L: int,
    trials: List[dict],
    all_opts: List[List[str]],
    all_pos: List[int],
    run_llama_bos_fix: bool = False,
    run_kunz_qa2_debias: bool = False,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    print(f"\n================ [PILOT G2] {model_key} ({model_id}) ================")
    model, tok = mlx_lm.load(model_id)
    abcd_ids = _get_abcd_ids(tok)
    ab_ids = abcd_ids[:2]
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

    need_layers = [fixed_L] + ([16, 24] if run_llama_bos_fix else [])
    need_layers = sorted(set(need_layers))
    hs_nobos: List[Dict[int, mx.array]] = []
    hs_bos_fixed: List[Dict[int, mx.array]] = []
    for tr in trials:
        s_txt = f'The person is silently thinking: "{tr["true_sentence"]}"'
        ids_nb = tok.encode(s_txt, add_special_tokens=False)
        hs_nobos.append(extract_hidden_span(model, ids_nb, need_layers))
        if run_llama_bos_fix:
            # FIX for run_pilot_d3e:303: explicitly prepend bos_id when not already present!
            ids_b = ([bos_id] if (bos_id is not None and (not ids_nb or ids_nb[0] != bos_id)) else []) + ids_nb
            hs_bos_fixed.append(extract_hidden_span(model, ids_b, [16, 24]))

    # --- G2-A: ISOLATED `patch_only` GOLDILOCKS NORM SCALING (Theorems 3e-3g!) ---
    print(f"\n--- [G2-A] Isolated `patch_only` Norm Scaling at FIXED L={fixed_L} (Theorems 3e-3g) ---")
    patch_only_res: Dict[str, object] = {}
    for lam in (0.25, 0.5, 1.0, 2.0, 4.0):
        hits_d, margins_d, hits_v, f1s, exacts = [], [], [], [], []
        geom_rows = []
        for i, tr in enumerate(trials):
            V = hs_nobos[i][fixed_L]
            T_v = int(V.shape[1])
            dummy = [pad_id] * T_v
            qa_ids = dummy + _qa_suffix_ids(i)
            lp = forward_patch_and_scale(model, qa_ids, fixed_L, V, patch_start=0, norm_scale=lam, scale_scope="patch_only")
            sc = _score_abcd_from_logp(lp, abcd_ids)
            pos4 = all_pos[i]
            hits_d.append(int(int(np.argmax(sc)) == pos4))
            margins_d.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))

            dec = greedy_readout_with_scope(
                model, tok, dummy + readout_suffix_ids, fixed_L, V, patch_start=0, norm_scale=lam, scale_scope="patch_only"
            )
            f1s.append(_token_f1(tr["true_sentence"], dec))
            exacts.append(int(_norm_words(dec) == _norm_words(tr["true_sentence"])))
            lp_v = forward_patch_and_scale(model, _l0_verb_qa_ids(dec, i), 0, None)
            sc_v = _score_abcd_from_logp(lp_v, abcd_ids)
            hits_v.append(int(int(np.argmax(sc_v)) == pos4))

            if i < 10:
                geom_rows.append(measure_block_goldilocks_geometry(model, qa_ids, fixed_L, V, lam))

        patch_only_res[f"lam_{lam}"] = {
            "norm_scale": lam,
            "scale_scope": "patch_only",
            "direct_qa4_acc": round(float(np.mean(hits_d)), 4),
            "direct_qa4_margin": round(float(np.mean(margins_d)), 4),
            "readout_exact_acc": round(float(np.mean(exacts)), 4),
            "readout_token_f1": round(float(np.mean(f1s)), 4),
            "verb_l0_qa4_acc": round(float(np.mean(hits_v)), 4),
            "mcnemar_verb_vs_direct": mcnemar_exact(hits_d, hits_v),
            "thm3f_block_geometry_n10": {
                "mean_w_over_h_ratio": round(float(np.mean([g["mean_w_over_h_ratio"] for g in geom_rows])), 4),
                "mean_delta_write": round(float(np.mean([g["mean_delta_write"] for g in geom_rows])), 4),
                "mean_thm3f_write_upper_bound": round(float(np.mean([g["mean_thm3f_write_upper_bound"] for g in geom_rows])), 4),
                "write_bound_100pct_satisfied": all(g["thm3f_write_bound_holds_all_tokens"] for g in geom_rows),
                "mean_delta_keep": round(float(np.mean([g["mean_delta_keep"] for g in geom_rows])), 4),
                "mean_thm3f_keep_upper_bound": round(float(np.mean([g["mean_thm3f_keep_upper_bound"] for g in geom_rows])), 4),
                "keep_bound_100pct_satisfied": all(g["thm3f_keep_bound_holds_all_tokens"] for g in geom_rows),
            },
        }
        g_s = patch_only_res[f"lam_{lam}"]["thm3f_block_geometry_n10"]
        print(
            f"  [{model_key} PATCH_ONLY L={fixed_L:2d} | lam={lam:4.2f}x] "
            f"DirectQA4={np.mean(hits_d):5.1%} (m={np.mean(margins_d):+.2f}) | "
            f"ReadoutF1={np.mean(f1s):5.1%} (Ex={np.mean(exacts):5.1%}) | VerbL0={np.mean(hits_v):5.1%} | "
            f"‖w‖/‖h‖={g_s['mean_w_over_h_ratio']:.2f}, δ_w={g_s['mean_delta_write']:.3f}≤{g_s['mean_thm3f_write_upper_bound']:.2f}, "
            f"δ_k={g_s['mean_delta_keep']:.3f}≤{g_s['mean_thm3f_keep_upper_bound']:.2f}"
        )

    out_m: Dict[str, object] = {
        "model_id": model_id,
        "fixed_layer": fixed_L,
        "g2_a_patch_only_goldilocks": patch_only_res,
    }

    # --- G2-B: FIXED LLAMA-3.1 BOS_SINK_PRESERVED (Theorem 4c!) ---
    if run_llama_bos_fix:
        print(f"\n--- [G2-B] Fixed Llama-3.1 `BOS_SINK_PRESERVED` (`bos_id={bos_id}` explicitly prepended, L=16 & L=24) ---")
        bos_res: Dict[str, object] = {}
        for L in (16, 24):
            bos_res[f"L{L}"] = {}
            for cond in ("RAW_NO_BOS", "BOS_SINK_PRESERVED_FIXED"):
                hits_d, hits_v, f1s, exacts = [], [], [], []
                samples = []
                for i, tr in enumerate(trials):
                    pos4 = all_pos[i]
                    if cond == "RAW_NO_BOS":
                        V = hs_nobos[i][L]
                        dummy = [pad_id] * int(V.shape[1])
                        lp = forward_patch_and_scale(model, dummy + _qa_suffix_ids(i), L, V, patch_start=0)
                        dec = greedy_readout_with_scope(model, tok, dummy + readout_suffix_ids, L, V, patch_start=0)
                    else:
                        V_full = hs_bos_fixed[i][L]
                        # Token 0 is genuinely bos_id (128000); preserve token 0 untouched and inject tokens 1..T-1!
                        V_sub = V_full[:, 1:, :]
                        prefix = [int(bos_id)] + [pad_id] * int(V_sub.shape[1])
                        lp = forward_patch_and_scale(model, prefix + _qa_suffix_ids(i), L, V_sub, patch_start=1)
                        dec = greedy_readout_with_scope(model, tok, prefix + readout_suffix_ids, L, V_sub, patch_start=1)
                    sc = _score_abcd_from_logp(lp, abcd_ids)
                    hits_d.append(int(int(np.argmax(sc)) == pos4))
                    f1s.append(_token_f1(tr["true_sentence"], dec))
                    exacts.append(int(_norm_words(dec) == _norm_words(tr["true_sentence"])))
                    lp_v = forward_patch_and_scale(model, _l0_verb_qa_ids(dec, i), 0, None)
                    sc_v = _score_abcd_from_logp(lp_v, abcd_ids)
                    hits_v.append(int(int(np.argmax(sc_v)) == pos4))
                    if i < 4:
                        samples.append({"true": tr["true_sentence"], "decoded": dec})
                bos_res[f"L{L}"][cond] = {
                    "direct_qa4_acc": round(float(np.mean(hits_d)), 4),
                    "readout_exact_acc": round(float(np.mean(exacts)), 4),
                    "readout_token_f1": round(float(np.mean(f1s)), 4),
                    "verb_l0_qa4_acc": round(float(np.mean(hits_v)), 4),
                    "mcnemar_verb_vs_direct": mcnemar_exact(hits_d, hits_v),
                    "samples_first4": samples,
                }
                print(
                    f"  [{model_key} L={L:2d} | {cond:25s}] "
                    f"DirectQA4={np.mean(hits_d):5.1%} | ReadoutF1={np.mean(f1s):5.1%} (Ex={np.mean(exacts):5.1%}) | "
                    f"VerbL0={np.mean(hits_v):5.1%}"
                )
        out_m["g2_b_llama_bos_sink_fixed"] = bos_res

    # --- G2-C: ORDER-SWAP DEBIASED `(T, F) + (F, T)` QWEN3-4B QA2 ON KUNZ F3c ---
    if run_kunz_qa2_debias:
        print("\n--- [G2-C] Order-Swap Debiased `(T, F) + (F, T)` Qwen3-4B QA2 on Kunz `F3c` PRIMARY & Oracle ---")
        f3c = json.load(open(F3C_JSON, "r", encoding="utf-8"))
        oof = json.load(open(F3C_OOF_JSON, "r", encoding="utf-8"))
        gists = [r["abstract_intent"] for r in oof]
        _, _, all_foil_idxs = build_qa_options(gists)
        prim_name = f3c["preregistered_primary_arm"]

        def _eval_debiased_qa2(sents: List[str]) -> Dict[str, object]:
            hits_raw_tf, hits_raw_ft, hits_debiased = [], [], []
            a_chosen_tf, a_chosen_ft = 0, 0
            for i, s in enumerate(sents):
                g_true = gists[i]
                g_foil = gists[all_foil_idxs[i][0]]
                # Order 1: (A) true, (B) foil
                p1 = (
                    f'The person is silently thinking: "{s}".\n'
                    "Question: Which communicative intent matches the person's thought above?\n"
                    f"(A) {g_true}\n(B) {g_foil}\nAnswer (A or B):"
                )
                lp1 = forward_patch_and_scale(model, tok.encode(p1, add_special_tokens=True), 0, None)
                s1 = _score_abcd_from_logp(lp1, ab_ids)[:2]
                # Order 2: (A) foil, (B) true
                p2 = (
                    f'The person is silently thinking: "{s}".\n'
                    "Question: Which communicative intent matches the person's thought above?\n"
                    f"(A) {g_foil}\n(B) {g_true}\nAnswer (A or B):"
                )
                lp2 = forward_patch_and_scale(model, tok.encode(p2, add_special_tokens=True), 0, None)
                s2 = _score_abcd_from_logp(lp2, ab_ids)[:2]

                a_chosen_tf += int(s1[0] > s1[1])
                a_chosen_ft += int(s2[0] > s2[1])
                hits_raw_tf.append(int(s1[0] > s1[1]))
                hits_raw_ft.append(int(s2[1] > s2[0]))
                # Order-swap debiased margin cancels constant (A)-(B) logit offset identically!
                debiased_margin = 0.5 * ((s1[0] - s1[1]) + (s2[1] - s2[0]))
                hits_debiased.append(int(debiased_margin > 0.0))

            n = len(sents)
            k = int(sum(hits_debiased))
            return {
                "n": n,
                "order1_TF_acc": round(float(np.mean(hits_raw_tf)), 4),
                "order2_FT_acc": round(float(np.mean(hits_raw_ft)), 4),
                "raw_A_choice_rate_across_both_orders": round(float((a_chosen_tf + a_chosen_ft) / (2 * n)), 4),
                "order_swap_debiased_qa2_hits": k,
                "order_swap_debiased_qa2_acc": round(float(k / n), 4),
                "order_swap_debiased_binom_p": float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue),
                "_hits": hits_debiased,
            }

        prim_sents = [r["decoded_by_arm"][prim_name] for r in oof]
        orac_sents = [r["true_sentence"] for r in oof]
        r_prim = _eval_debiased_qa2(prim_sents)
        r_orac = _eval_debiased_qa2(orac_sents)
        print(
            f"  [Kunz F3c PRIMARY Qwen3-4B QA2] Order(T,F)={r_prim['order1_TF_acc']:.1%}, Order(F,T)={r_prim['order2_FT_acc']:.1%}, "
            f"raw_A_bias={r_prim['raw_A_choice_rate_across_both_orders']:.1%} -> "
            f"ORDER-SWAP DEBIASED={r_prim['order_swap_debiased_qa2_hits']}/100 ({r_prim['order_swap_debiased_qa2_acc']:.1%}, p={r_prim['order_swap_debiased_binom_p']:.3g})"
        )
        print(
            f"  [Kunz F3c ORACLE  Qwen3-4B QA2] Order(T,F)={r_orac['order1_TF_acc']:.1%}, Order(F,T)={r_orac['order2_FT_acc']:.1%}, "
            f"raw_A_bias={r_orac['raw_A_choice_rate_across_both_orders']:.1%} -> "
            f"ORDER-SWAP DEBIASED={r_orac['order_swap_debiased_qa2_hits']}/100 ({r_orac['order_swap_debiased_qa2_acc']:.1%})"
        )
        out_m["g2_c_kunz_f3c_qwen_qa2_order_swap_debiased"] = {
            "primary_arm": prim_name,
            "primary_debiased": {k: v for k, v in r_prim.items() if not k.startswith("_")},
            "oracle_debiased": {k: v for k, v in r_orac.items() if not k.startswith("_")},
            "zero_llm_cc50k_qa2_reference": f3c["arms"][prim_name]["zero_llm_cc50k_qa"]["qa2_acc"],
        }

    out_m["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return out_m


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT G2] Causal `patch_only` Goldilocks (3e-3g), Fixed Llama BOS (4c) & Debiased Qwen QA2 ===")
    trials = json.load(open(RUXY_TRIALS, "r", encoding="utf-8"))["Qwen25_7B"]["T15"]["t15_imagined_50w_eval"]
    all_opts, all_pos, _, _ = build_t15_options(trials)

    res = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_t15_trials": len(trials),
        "models": {
            "Qwen3_4B": run_g2_model(
                "Qwen3_4B",
                "mlx-community/Qwen3-4B-4bit",
                fixed_L=12,
                trials=trials,
                all_opts=all_opts,
                all_pos=all_pos,
                run_llama_bos_fix=False,
                run_kunz_qa2_debias=True,
            ),
            "Llama31_8B": run_g2_model(
                "Llama31_8B",
                "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
                fixed_L=8,
                trials=trials,
                all_opts=all_opts,
                all_pos=all_pos,
                run_llama_bos_fix=True,
                run_kunz_qa2_debias=False,
            ),
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[DONE] Pilot G2 completed in {res['total_elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
