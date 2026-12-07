"""
Pilot D3C — Transformer-as-Oscillator Dynamical Anatomy vs. Optimal Thought-Injection Window.

Directly connects our `coherence-compression` Paired Dynamical Anatomy (`Gates 2, 16A, 18`) and
`foundation/` Lean 4 oscillator theorems (`NormalizedResidualRetraction.lean`,
`AttentionResidualJacobianBridge.lean`, `TimeAsDepthAndAdaptiveSettling.lean`,
`FoldCurrentIntegrity.lean`) to the empirical injection-depth & readout curves measured in
`Pilot D3A` on BOTH `Qwen3-4B-4bit` (36 layers) and `Meta-Llama-3.1-8B-Instruct-4bit` (32 layers).

Computes at EVERY layer `L = 0..N-1` (zero free parameters, pure forward-pass measurement):
  1. Residual norm growth `||x_L||` (pre-norm architectural boundary from `LOHE_COMPRESSION_SOURCE_OF_TRUTH.md`).
  2. Geodesic rotation angle per layer:
       - `dtheta_total(L) = arccos(cos(x_L, x_{L+1}))` (exact `Gate 16A` attractor settling observable)
       - `dtheta_attn(L)  = ||w_attn_L|| / ||x_L||` (exact `Gate 2` relative attention kick, `AttentionResidualJacobianBridge.lean`)
       - `dtheta_mlp(L)   = ||w_mlp_L|| / ||x_L||` (relative MLP kick)
  3. Remaining integrated geodesic routing budget from injection layer `L` to output:
       - `Theta_rem(L)    = sum_{l=L}^{N-2} dtheta_total(l)`
       - `AttnKick_rem(L) = sum_{l=L}^{N-2} dtheta_attn(l)`
  4. Decoder-grounded relaxation (`FoldCurrentIntegrity.lean` / `Gate 16A` Part 5):
       - `logit_lens_top1(L)`: fraction of tokens where `argmax(lm_head(norm(x_{L+1}))) == argmax(final_logits)`
         (properly skipping `L = N-1` double-norm artifact per Opus P0-1!).
       - `PR(L) = (sum lambda_k)^2 / sum lambda_k^2`: Participation Ratio (effective semantic rank across tokens).
  5. Platonic `CC_dirJW_50K` Resonance Profile (`cos_platonic(L)`):
       - Out-of-fold rigid Procrustes alignment `R in O(32)` from frozen pure-physics `CC_dirJW_50K`
         to each layer `L` across 200 common content words (5-fold word-disjoint CV).
  6. Quantitative Law Verification:
       - Correlates `(AttnKick_rem(L), Theta_rem(L), logit_lens_top1(L), PR(L), cos_platonic(L))`
         against `Pilot D3A`'s measured `Direct_QA4(L)`, `Readout_F1(L)`, and `CoT_Rescue(L)`
         across BOTH `Qwen3-4B-4bit` and `Meta-Llama-3.1-8B-Instruct-4bit`!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import mlx.core as mx
sys.modules["torchvision"] = None  # type: ignore[assignment]
import transformers.utils.import_utils as _tf_iu

_tf_iu._torchvision_available = False
_tf_iu.is_torchvision_available = lambda: False
import mlx_lm
import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas  # noqa: E402
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from run_pilot_d_live_eeg_steering import get_lm_head_logits  # noqa: E402
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

CACHE_RUXY = _THIS_DIR / "cache" / "ruxytrace" / "is5_all_trials.json"
D3A_JSON = _THIS_DIR / "results_pilot_d3a_layer_depth_readout.json"
OUT_JSON = _THIS_DIR / "results_pilot_d3c_oscillator_anatomy_law.json"


def _layer_substep_anatomy(layer, h: mx.array, mask) -> tuple[mx.array, mx.array, mx.array]:
    """
    Executes one standard pre-norm Transformer layer (`Qwen3` / `Llama`) decomposed cleanly into:
      r_attn = self_attn(input_layernorm(h))
      h_mid  = h + r_attn
      r_mlp  = mlp(post_attention_layernorm(h_mid))
      h_out  = h_mid + r_mlp
    Returns `(h_out, r_attn, r_mlp)`.
    """
    r_attn = layer.self_attn(layer.input_layernorm(h), mask, None)
    h_mid = h + r_attn
    r_mlp = layer.mlp(layer.post_attention_layernorm(h_mid))
    h_out = h_mid + r_mlp
    return h_out, r_attn, r_mlp


def measure_model_oscillator_anatomy(
    model_id: str,
    sentences: List[str],
    words: List[str],
    Z_words_cc: np.ndarray,
) -> dict:
    t0 = time.perf_counter()
    print(f"\n=== Measuring Oscillator Anatomy: {model_id} ===")
    model, tok = mlx_lm.load(model_id)
    n_layers = len(model.model.layers)
    d_hid = int(model.args.hidden_size)

    # Accumulators per layer (0..n_layers-1)
    norm_x = np.zeros(n_layers, dtype=np.float64)
    dtheta_total = np.zeros(n_layers, dtype=np.float64)
    kick_attn = np.zeros(n_layers, dtype=np.float64)
    kick_mlp = np.zeros(n_layers, dtype=np.float64)
    logit_agree = np.zeros(n_layers, dtype=np.float64)
    token_count = 0

    # Collect sentence-token states for PR(L) (one vector per sentence's last token)
    S_states = [np.zeros((len(sentences), d_hid), dtype=np.float64) for _ in range(n_layers)]

    for si, s in enumerate(sentences):
        ids = tok.encode(f'The person is silently thinking: "{s}"', add_special_tokens=False)
        x = mx.array([ids])
        h = model.model.embed_tokens(x)
        mask = mlx_lm.models.base.create_attention_mask(h, None)

        hs_post: List[mx.array] = []
        for L in range(n_layers):
            h_in = h
            h_out, r_attn, r_mlp = _layer_substep_anatomy(model.model.layers[L], h_in, mask)

            # Skip position 0 (BOS/sink outlier per Gate 17C Opus P0-2!)
            hi_np = np.asarray(h_in[0, 1:].astype(mx.float32), dtype=np.float64)
            ho_np = np.asarray(h_out[0, 1:].astype(mx.float32), dtype=np.float64)
            ra_np = np.asarray(r_attn[0, 1:].astype(mx.float32), dtype=np.float64)
            rm_np = np.asarray(r_mlp[0, 1:].astype(mx.float32), dtype=np.float64)

            nx = np.linalg.norm(hi_np, axis=1) + EPS
            no = np.linalg.norm(ho_np, axis=1) + EPS
            cos_step = np.clip(np.sum(hi_np * ho_np, axis=1) / (nx * no), -1.0, 1.0)
            norm_x[L] += float(np.sum(nx))
            dtheta_total[L] += float(np.sum(np.arccos(cos_step)))
            kick_attn[L] += float(np.sum(np.linalg.norm(ra_np, axis=1) / nx))
            kick_mlp[L] += float(np.sum(np.linalg.norm(rm_np, axis=1) / nx))

            S_states[L][si] = ho_np[-1]
            hs_post.append(h_out)
            h = h_out

        # Exact logit-lens settling agreement (strictly skipping final double-norm on L=n_layers-1!)
        final_top1 = np.asarray(mx.argmax(get_lm_head_logits(model, h)[0, 1:], axis=-1), dtype=np.int64)
        for L in range(n_layers - 1):
            ll_top1 = np.asarray(mx.argmax(get_lm_head_logits(model, hs_post[L])[0, 1:], axis=-1), dtype=np.int64)
            logit_agree[L] += float(np.sum(ll_top1 == final_top1))
        logit_agree[n_layers - 1] += float(len(final_top1))  # Exact final output identity = 1.0
        token_count += len(final_top1)

    norm_x /= max(1, token_count)
    dtheta_total /= max(1, token_count)
    kick_attn /= max(1, token_count)
    kick_mlp /= max(1, token_count)
    logit_agree /= max(1, token_count)

    # Effective semantic rank PR(L) across the 50 sentences at each layer (centered!)
    pr_by_layer = np.zeros(n_layers, dtype=np.float64)
    for L in range(n_layers):
        X = S_states[L] - S_states[L].mean(axis=0, keepdims=True)
        G = X @ X.T
        ev = np.maximum(np.linalg.eigvalsh(G), 0.0)
        s1, s2 = float(np.sum(ev)), float(np.sum(ev ** 2))
        pr_by_layer[L] = (s1 * s1) / (s2 + EPS)

    # Platonic CC_dirJW_50K resonance profile across EVERY layer (5-fold word-disjoint Procrustes OOF cos!)
    N_w = len(words)
    H_words = [np.zeros((N_w, d_hid), dtype=np.float64) for _ in range(n_layers)]
    for wi, w in enumerate(words):
        pw = tok.encode(f"Concept: {w}", add_special_tokens=False)
        full = tok.encode(f"Concept: {w}.", add_special_tokens=False)
        si = len(pw) - 1
        x = mx.array([full])
        h = model.model.embed_tokens(x)
        mask = mlx_lm.models.base.create_attention_mask(h, None)
        for L in range(n_layers):
            # Record input to layer L (matches exact injection point at layer L!)
            H_words[L][wi] = np.asarray(h[0, si].astype(mx.float32), dtype=np.float64)
            h = model.model.layers[L](h, mask, None)

    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(N_w), 5)
    platonic_oof_cos = np.zeros(n_layers, dtype=np.float64)
    for L in range(n_layers):
        H_L = H_words[L]
        c_list = []
        for fi in range(5):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(5) if j != fi])
            chart = fit_rigid_procrustes(Z_words_cc[tr], H_L[tr], d_proj=32)
            Zp = chart.transform_source(Z_words_cc[te])
            Ht = chart.project_target(H_L[te])
            Zp /= np.linalg.norm(Zp, axis=1, keepdims=True) + EPS
            Ht /= np.linalg.norm(Ht, axis=1, keepdims=True) + EPS
            c_list.extend(np.sum(Zp * Ht, axis=1).tolist())
        platonic_oof_cos[L] = float(np.mean(c_list))

    # Remaining integrated geodesic rotation & attention kick budgets from layer L to N-2
    theta_rem = np.array([float(np.sum(dtheta_total[L : n_layers - 1])) for L in range(n_layers)])
    attn_rem = np.array([float(np.sum(kick_attn[L : n_layers - 1])) for L in range(n_layers)])
    # Cumulative fraction of attention kick remaining (0..1)
    attn_rem_frac = attn_rem / (attn_rem[0] + EPS)

    # Identify key anatomical transitions automatically!
    #   - Peak Platonic layer: argmax platonic_oof_cos
    #   - High-kick routing end: last layer where attn_rem_frac >= 0.45
    #   - Decoder-grounding onset: first layer where logit_lens_top1 >= 0.10
    peak_platonic_L = int(np.argmax(platonic_oof_cos))
    routing_end_L = int(max([L for L in range(n_layers) if attn_rem_frac[L] >= 0.45] or [0]))
    grounding_onset_L = int(min([L for L in range(n_layers - 1) if logit_agree[L] >= 0.10] or [n_layers - 2]))

    print(
        f"  [{model_id}] N={n_layers} layers | Peak Platonic L={peak_platonic_L} ({100*peak_platonic_L/n_layers:.1f}%, cos={platonic_oof_cos[peak_platonic_L]:+.4f}) | "
        f"Attn-Kick 45%-budget cutoff L={routing_end_L} ({100*routing_end_L/n_layers:.1f}%) | "
        f"Decoder-Grounding (10% logit-lens) onset L={grounding_onset_L} ({100*grounding_onset_L/n_layers:.1f}%)"
    )
    print("  Layer | Depth | ||x_L|| | dTheta | KickAttn | KickMLP | AttnRem% | LogitLens | PR(L) | PlatonicCos")
    for L in range(0, n_layers, 2):
        print(
            f"  L={L:2d}  | {100*L/n_layers:4.1f}% | {norm_x[L]:7.2f} | {dtheta_total[L]:6.3f} | "
            f"{kick_attn[L]:8.3f} | {kick_mlp[L]:7.3f} | {100*attn_rem_frac[L]:7.1f}% | "
            f"{100*logit_agree[L]:8.1f}% | {pr_by_layer[L]:5.1f} | {platonic_oof_cos[L]:+10.4f}"
        )

    del model
    mx.clear_cache()
    return {
        "model": model_id,
        "n_layers": n_layers,
        "peak_platonic_layer": peak_platonic_L,
        "peak_platonic_frac": round(peak_platonic_L / n_layers, 3),
        "peak_platonic_cos": round(float(platonic_oof_cos[peak_platonic_L]), 4),
        "attn_kick_45pct_cutoff_layer": routing_end_L,
        "attn_kick_45pct_cutoff_frac": round(routing_end_L / n_layers, 3),
        "decoder_grounding_10pct_onset_layer": grounding_onset_L,
        "decoder_grounding_10pct_onset_frac": round(grounding_onset_L / n_layers, 3),
        "per_layer": {
            "norm_x": [round(float(x), 4) for x in norm_x],
            "dtheta_total": [round(float(x), 4) for x in dtheta_total],
            "kick_attn": [round(float(x), 4) for x in kick_attn],
            "kick_mlp": [round(float(x), 4) for x in kick_mlp],
            "theta_rem": [round(float(x), 4) for x in theta_rem],
            "attn_rem": [round(float(x), 4) for x in attn_rem],
            "attn_rem_frac": [round(float(x), 4) for x in attn_rem_frac],
            "logit_lens_top1": [round(float(x), 4) for x in logit_agree],
            "pr": [round(float(x), 3) for x in pr_by_layer],
            "platonic_cc50k_oof_cos": [round(float(x), 4) for x in platonic_oof_cos],
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT D3C] Transformer-as-Oscillator Dynamical Anatomy vs. Injection Window Law ===")
    atlas = PurePhysics50KAtlas()
    ruxy = json.load(open(CACHE_RUXY, "r", encoding="utf-8"))
    sentences = [t["true_sentence"] for t in ruxy["Qwen25_7B"]["T15"]["t15_imagined_50w_eval"]]

    # 200 clean common content words from frozen CC_dirJW_50K
    g_mark = "\u0120"
    words, Z_list = [], []
    for tid in sorted(atlas.id2tok.keys()):
        ts = atlas.id2tok[tid]
        if not ts.startswith(g_mark):
            continue
        w = ts[1:].lower()
        if len(w) < 4 or not w.isalpha() or w in CLOSED_CLASS_STOPWORDS:
            continue
        v = atlas.Z_concat[tid]
        nrm = float(np.linalg.norm(v))
        if nrm > EPS:
            words.append(w)
            Z_list.append(v / nrm)
        if len(words) >= 200:
            break
    Z_words_cc = np.stack(Z_list, axis=0)

    anat_qwen = measure_model_oscillator_anatomy("mlx-community/Qwen3-4B-4bit", sentences, words, Z_words_cc)
    anat_llama = measure_model_oscillator_anatomy("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", sentences, words, Z_words_cc)

    # Correlate anatomy observables directly against Pilot D3A empirical curves (if D3A JSON exists!)
    correlations = {}
    if D3A_JSON.exists():
        d3a = json.load(open(D3A_JSON, "r", encoding="utf-8"))
        for tag, anat, d3a_part in [
            ("Qwen3-4B", anat_qwen, d3a["part1_qwen3_4b_clean_depth"]["per_layer"]),
            ("Llama-3.1-8B", anat_llama, d3a["part1_llama31_8b_clean_depth"]["per_layer"]),
        ]:
            Ls = [row["layer"] for row in d3a_part.values()]
            dir_qa = np.array([row["direct_qa4_acc"] for row in d3a_part.values()])
            read_f1 = np.array([row["readout_token_f1"] for row in d3a_part.values()])
            verb_qa = np.array([row["verbalized_l0_qa4_acc"] for row in d3a_part.values()])
            pl = anat["per_layer"]
            c_m = {}
            for obs in ("attn_rem_frac", "theta_rem", "logit_lens_top1", "norm_x", "pr", "platonic_cc50k_oof_cos"):
                xv = np.array([pl[obs][L] for L in Ls])
                r_d, p_d = stats.spearmanr(xv, dir_qa)
                r_r, p_r = stats.spearmanr(xv, read_f1)
                c_m[obs] = {
                    "spearman_vs_direct_qa4": round(float(r_d), 4),
                    "p_direct": round(float(p_d), 5),
                    "spearman_vs_readout_f1": round(float(r_r), 4),
                    "p_readout": round(float(p_r), 5),
                }
            correlations[tag] = {"layers": Ls, "observables": c_m}
            print(f"\n  [CORRELATION · {tag} vs Pilot D3A Injection Curves]")
            for obs, vals in c_m.items():
                print(
                    f"    {obs:22s}: vs Direct_QA4 r={vals['spearman_vs_direct_qa4']:+.3f} (p={vals['p_direct']:.4g}) | "
                    f"vs Readout_F1 r={vals['spearman_vs_readout_f1']:+.3f} (p={vals['p_readout']:.4g})"
                )

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "qwen3_4b_anatomy": anat_qwen,
        "llama31_8b_anatomy": anat_llama,
        "d3a_correlations": correlations,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot D3C saved -> {OUT_JSON.name} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
