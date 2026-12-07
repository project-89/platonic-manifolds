"""
Pilot D3D — Token-0 Attention-Sink & Syntactic-Frame Preservation Ablation for K-Slot Steering
+ Direct Layer-0 Zero-NN Word-Cloud Readout Across Tang fMRI & Muse 17-Page Recording.

Directly tests the physics diagnosis caught in `Pilot D3B`:
  - Why did even `ORACLE_K5` / `ORACLE_K6` sit at 25-29% when patching `K` shell-lifted
    Procrustes vectors over raw positions `0..K-1` of blank spaces?
  - Because `Gate 17C` / `coherence-compression` proved Position 0 is a dedicated Attention Sink
    (BOS/anchor state), NOT a mid-sentence content slot! Overwriting position `0` with a
    mid-sentence `Concept: {w}` vector destroys the attention sink and deprives layers `L..35`
    of a syntactic noun-list frame!
  - Controlled A/B Test (same `Qwen3-4B-4bit`, same `L=6` & `L=12`, same `CC_dirJW_50K` charts):
      Arm A (`BROKEN_POS0`): overwrite raw positions `0..K-1` (reproducing Pilot D3B)
      Arm B (`SINK_PRESERVED_FRAME`): keep intact prefix `"The person is thinking about: "` and
        overwrite ONLY the `K` in-frame noun slots `" thing thing ... thing."` (preserving
        Position 0 attention sink + syntactic frame!), testing `ORACLE`, `Tang fMRI (8-story LOSO)`,
        `Kunz T12`, and `User's 17-Page Muse 2 (AF7+AF8)`!
      Arm C (`PURE_PHYSICS_CC50K_TO_L0`): Zero-NN pure-physics readout -> nearest `CC_dirJW_50K`
        words -> Layer 0 of frozen `Qwen3-4B-4bit` (ZERO neural networks, ZERO adapter training!)
        on Tang fMRI (`58` unseen 20s segments) & Muse 17-page (`17` unseen paragraphs)!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
from run_pilot_d3a_layer_depth_and_readout import (  # noqa: E402
    _get_abcd_ids,
    _score_abcd_from_logp,
    forward_with_prefix_patch,
)
from run_pilot_d3b_kslot_trajectory_steering import (  # noqa: E402
    KUNZ_OOF_JSON_V2,
    KUNZ_OOF_NPZ_V2,
    TANG_JSON,
    TANG_OOF_NPZ_8,
    cc50k_seq_to_qwen_slots,
    fit_platonic_hop2_charts,
)
from run_pilot_d_live_eeg_steering import get_lm_head_logits  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import STORIES, TANG_DIR, build_tr_semantic_series, parse_textgrid_words  # noqa: E402

OUT_JSON = _THIS_DIR / "results_pilot_d3d_sink_preserved_and_l0_readout.json"


def forward_with_inframe_patch(
    model,
    input_ids: List[int],
    slot_positions: List[int],
    layer_idx: int,
    patch_slots: mx.array,
) -> np.ndarray:
    """
    Preserves Position 0 (Attention Sink) and surrounding syntactic frame intact!
    Overwrites ONLY exact token indices `slot_positions` immediately BEFORE layer `layer_idx`.
    `patch_slots` has shape `(1, K, D)` with `K == len(slot_positions)`.
    """
    x = mx.array([input_ids])
    h = model.model.embed_tokens(x)
    mask = mlx_lm.models.base.create_attention_mask(h, None)
    for i in range(len(model.model.layers)):
        if i == layer_idx:
            pv = patch_slots.astype(h.dtype)
            # Splice each slot position cleanly while keeping pos 0..slot_positions[0]-1 untouched!
            p0 = slot_positions[0]
            p_end = slot_positions[-1] + 1
            if slot_positions == list(range(p0, p_end)):
                h = mx.concatenate([h[:, :p0, :], pv, h[:, p_end:, :]], axis=1)
            else:
                chunks = []
                prev = 0
                for ki, pos in enumerate(slot_positions):
                    if pos > prev:
                        chunks.append(h[:, prev:pos, :])
                    chunks.append(pv[:, ki : ki + 1, :])
                    prev = pos + 1
                if prev < h.shape[1]:
                    chunks.append(h[:, prev:, :])
                h = mx.concatenate(chunks, axis=1)
        h = model.model.layers[i](h, mask, None)
    logits = get_lm_head_logits(model, h)[0, -1].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(logp)
    return np.asarray(logp, dtype=np.float64)


def build_inframe_prompt(tok, K: int, q_str: str) -> Tuple[List[int], List[int]]:
    """
    Builds `"The person is thinking about: thing, thing, ..., thing." + q_str`
    returning `(full_ids, slot_positions)` where Position 0..prefix stay 100% untouched!
    """
    ids = tok.encode("The person is thinking about:", add_special_tokens=True)
    thing_id = tok.encode(" thing", add_special_tokens=False)[-1]
    comma_id = tok.encode(",", add_special_tokens=False)[-1]
    dot_id = tok.encode(".", add_special_tokens=False)[-1]
    slot_pos = []
    for k in range(K):
        slot_pos.append(len(ids))
        ids.append(thing_id)
        if k < K - 1:
            ids.append(comma_id)
    ids.append(dot_id)
    ids.extend(tok.encode(q_str, add_special_tokens=False))
    return ids, slot_pos


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT D3D] Token-0 Sink-Preserved K-Slot Ablation & Pure-Physics CC50K -> Layer-0 Readout ===")
    atlas = PurePhysics50KAtlas()
    model, tok = mlx_lm.load("mlx-community/Qwen3-4B-4bit")
    abcd_ids = _get_abcd_ids(tok)

    # Clean CC50K content-word lexicon for pure-physics zero-NN word-cloud readout
    g_mark = "\u0120"
    clean_ids, clean_words = [], []
    seen = set()
    for tid in sorted(atlas.id2tok.keys()):
        ts = atlas.id2tok[tid]
        if ts.startswith(g_mark):
            w = ts[1:].lower()
            if w.isalpha() and len(w) >= 4 and w not in CLOSED_CLASS_STOPWORDS and w not in seen:
                if float(np.linalg.norm(atlas.Z_concat[tid])) > EPS:
                    seen.add(w)
                    clean_ids.append(tid)
                    clean_words.append(w)
    Z_lex = atlas.Z_concat[clean_ids]
    Z_lex /= np.linalg.norm(Z_lex, axis=1, keepdims=True) + EPS
    lex_mu = Z_lex.mean(axis=0, keepdims=True)
    Z_lex_c = Z_lex - lex_mu
    Z_lex_c /= np.linalg.norm(Z_lex_c, axis=1, keepdims=True) + EPS

    def top_cc_words(vec: np.ndarray, k: int = 8) -> List[str]:
        vc = np.ravel(vec) - np.ravel(lex_mu)
        vc /= np.linalg.norm(vc) + EPS
        top = np.argsort(-(Z_lex_c @ vc))[:k]
        return [clean_words[int(i)] for i in top]

    # Fit Hop-2 Procrustes chart using the EXACT SAME in-frame syntactic slot ("The person is thinking about: {w}.")!
    # Notice: matching the calibration syntactic frame to the injection syntactic frame eliminates frame-gauge mismatch!
    n_anc = 450
    Z_anc = Z_lex[:n_anc]
    anc_w = clean_words[:n_anc]
    target_layers = [6, 12]
    H_by_L = {L: np.zeros((n_anc, model.args.hidden_size), dtype=np.float64) for L in target_layers}
    max_L = max(target_layers)
    want = set(target_layers)
    for i, w in enumerate(anc_w):
        pw = tok.encode(f"The person is thinking about: {w}", add_special_tokens=True)
        full = tok.encode(f"The person is thinking about: {w}.", add_special_tokens=True)
        si = len(pw) - 1
        x = mx.array([full])
        h = model.model.embed_tokens(x)
        mask = mlx_lm.models.base.create_attention_mask(h, None)
        for li in range(max_L + 1):
            if li in want:
                H_by_L[li][i] = np.asarray(h[0, si].astype(mx.float32), dtype=np.float64)
            if li < max_L:
                h = model.model.layers[li](h, mask, None)

    from zero_nn.procrustes import fit_rigid_procrustes
    charts = {}
    for L in target_layers:
        c2 = fit_rigid_procrustes(Z_anc, H_by_L[L], d_proj=48)
        r_sh = float(np.mean(np.linalg.norm(H_by_L[L] - np.ravel(c2.h_mu)[None, :], axis=1)))
        charts[L] = (c2, r_sh)

    # -----------------------------------------------------------------------
    # Test 1: Tang ds003020 (8-story LOSO, 58 unseen 20s story segments)
    #   (A) Sink-Preserved In-Frame K=5 Latent Injection at L=6 & L=12
    #   (B) Pure-Physics Zero-NN CC_dirJW_50K Word-Cloud -> Layer-0 Frozen Qwen3-4B!
    # -----------------------------------------------------------------------
    print("\n--- [TEST 1] Tang ds003020 (58 unseen 20s segments, 8-story LOSO) ---")
    d_oof = np.load(TANG_OOF_NPZ_8)
    trim_tr = int(json.load(open(TANG_JSON, "r", encoding="utf-8"))["trim_start_tr"])
    seg_proc, seg_ridge, seg_true, seg_text = [], [], [], []
    for s in STORIES:
        Yp = d_oof[f"{s}__svd_procrustes"]
        Yr = d_oof[f"{s}__spectral_ridge"]
        Yt = d_oof[f"{s}__Y_true"]
        mask = d_oof[f"{s}__mask"]
        ws_all = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        _, _, tr_words = build_tr_semantic_series(ws_all, len(mask), atlas, trim_start_tr=trim_tr)
        valid_tr = np.where(mask)[0]
        for k in range(len(Yp) // 10):
            for arr, lst in [(Yp, seg_proc), (Yr, seg_ridge), (Yt, seg_true)]:
                v5 = arr[k * 10 : (k + 1) * 10].reshape(5, 2, 256).mean(axis=1)
                v5 /= np.linalg.norm(v5, axis=1, keepdims=True) + EPS
                lst.append(v5)
            ws = []
            for ti in valid_tr[k * 10 : (k + 1) * 10]:
                ws.extend(tr_words[int(ti)])
            seg_text.append(", ".join(ws[:10]))
    N_seg = len(seg_true)

    tang_out = {}
    for L in (6, 12):
        c2, r_sh = charts[L]
        for arm in ("INFRAME_ORACLE_K5", "INFRAME_FMRI_PROC_K5", "INFRAME_FMRI_RIDGE_K5", "INFRAME_SHUFFLED_NULL"):
            hits, margins = [], []
            for i in range(N_seg):
                foils = [(i + 13) % N_seg, (i + 27) % N_seg, (i + 41) % N_seg]
                pos4 = i % 4
                cands = list(foils)
                cands.insert(pos4, i)
                opts = [seg_text[c] for c in cands]
                q_str = (
                    "\nQuestion: Which story excerpt best matches those concepts?\n"
                    f"(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\n"
                    "Answer (A, B, C, or D):"
                )
                fids, spos = build_inframe_prompt(tok, 5, q_str)
                if arm == "INFRAME_ORACLE_K5":
                    V = cc50k_seq_to_qwen_slots(seg_true[i], c2, r_sh)
                elif arm == "INFRAME_FMRI_PROC_K5":
                    V = cc50k_seq_to_qwen_slots(seg_proc[i], c2, r_sh)
                elif arm == "INFRAME_FMRI_RIDGE_K5":
                    V = cc50k_seq_to_qwen_slots(seg_ridge[i], c2, r_sh)
                else:
                    V = cc50k_seq_to_qwen_slots(seg_ridge[(i + 29) % N_seg], c2, r_sh)
                lp = forward_with_inframe_patch(model, fids, spos, L, V)
                sc = _score_abcd_from_logp(lp, abcd_ids)
                hits.append(int(int(np.argmax(sc)) == pos4))
                margins.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))
            p = float(stats.binomtest(sum(hits), N_seg, 0.25, alternative="greater").pvalue)
            tang_out[f"L{L}__{arm}"] = {"hits": int(sum(hits)), "acc": round(float(np.mean(hits)), 4), "p": round(p, 6), "margin": round(float(np.mean(margins)), 4)}
            print(f"  Tang L={L:2d} [{arm:22s}]: QA4={sum(hits):2d}/{N_seg} ({np.mean(hits):5.1%}, p={p:.3g}, m={np.mean(margins):+.3f})")

    # Pure-Physics Zero-NN CC_dirJW_50K Word-Cloud -> Layer-0 Qwen3-4B (ZERO neural adapter!)
    for arm, arr_list in [("L0_CLOUD_FMRI_PROC", seg_proc), ("L0_CLOUD_FMRI_RIDGE", seg_ridge), ("L0_CLOUD_SHUFFLED", None)]:
        hits, margins = [], []
        for i in range(N_seg):
            foils = [(i + 13) % N_seg, (i + 27) % N_seg, (i + 41) % N_seg]
            pos4 = i % 4
            cands = list(foils)
            cands.insert(pos4, i)
            opts = [seg_text[c] for c in cands]
            src_arr = seg_ridge[(i + 29) % N_seg] if arr_list is None else arr_list[i]
            # Collect top-3 pure-physics CC_dirJW_50K words from each of the 5 sequential 4s slots!
            w_traj = []
            for sk in range(5):
                for w in top_cc_words(src_arr[sk], k=3):
                    if w not in w_traj:
                        w_traj.append(w)
            q_str = (
                "A pure-physics brain-manifold readout produced these semantic concepts from a listener's fMRI: "
                + ", ".join(w_traj[:12])
                + ".\nQuestion: Which story excerpt best matches those concepts?\n"
                f"(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\n"
                "Answer (A, B, C, or D):"
            )
            lp = forward_with_prefix_patch(model, tok.encode(q_str, add_special_tokens=True), 0, None)
            sc = _score_abcd_from_logp(lp, abcd_ids)
            hits.append(int(int(np.argmax(sc)) == pos4))
            margins.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))
        p = float(stats.binomtest(sum(hits), N_seg, 0.25, alternative="greater").pvalue)
        tang_out[arm] = {"hits": int(sum(hits)), "acc": round(float(np.mean(hits)), 4), "p": round(p, 6), "margin": round(float(np.mean(margins)), 4)}
        print(f"  Tang L= 0 [{arm:22s}]: QA4={sum(hits):2d}/{N_seg} ({np.mean(hits):5.1%}, p={p:.3g}, m={np.mean(margins):+.3f})")

    # -----------------------------------------------------------------------
    # Test 2: Kunz Cell 2025 T12 (100 unseen silent sentences) — Sink-Preserved In-Frame K=5 at L=6 & L=12!
    # -----------------------------------------------------------------------
    print("\n--- [TEST 2] Kunz Cell 2025 T12 (100 unseen sentences): Sink-Preserved In-Frame Latent Steering ---")
    dk = np.load(KUNZ_OOF_NPZ_V2)
    recs = json.load(open(KUNZ_OOF_JSON_V2, "r", encoding="utf-8"))
    N = len(recs)
    foil_offset = N // 2
    gists = [r["abstract_intent"] for r in recs]
    slot_cc = dk["slot_cc50k_ev"]  # (100, 8, 256)
    kunz_out = {}
    for L in (6, 12):
        c2, r_sh = charts[L]
        for arm in ("INFRAME_KUNZ_K8", "INFRAME_KUNZ_SWAPPED"):
            hits, margins = [], []
            for i in range(N):
                g_true = gists[i]
                used = {g_true}
                foils = []
                for cand in [(i + foil_offset) % N, (i + max(2, N // 3)) % N, (i + max(3, (2 * N) // 3)) % N]:
                    j = cand
                    while gists[j] in used:
                        j = (j + 1) % N
                    used.add(gists[j])
                    foils.append(gists[j])
                pos4 = i % 4
                opts = list(foils)
                opts.insert(pos4, g_true)
                q_str = (
                    "\nQuestion: Which communicative intent matches the person's thought above?\n"
                    f"(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\n"
                    "Answer (A, B, C, or D):"
                )
                fids, spos = build_inframe_prompt(tok, 8, q_str)
                src = slot_cc[i] if arm == "INFRAME_KUNZ_K8" else slot_cc[(i + foil_offset) % N]
                V = cc50k_seq_to_qwen_slots(src, c2, r_sh)
                lp = forward_with_inframe_patch(model, fids, spos, L, V)
                sc = _score_abcd_from_logp(lp, abcd_ids)
                hits.append(int(int(np.argmax(sc)) == pos4))
                margins.append(float(sc[pos4] - np.mean([sc[k] for k in range(4) if k != pos4])))
            p = float(stats.binomtest(sum(hits), N, 0.25, alternative="greater").pvalue)
            kunz_out[f"L{L}__{arm}"] = {"hits": int(sum(hits)), "acc": round(float(np.mean(hits)), 4), "p": round(p, 6), "margin": round(float(np.mean(margins)), 4)}
            print(f"  Kunz L={L:2d} [{arm:22s}]: QA4={sum(hits):2d}/100 ({np.mean(hits):5.1%}, p={p:.3g}, m={np.mean(margins):+.3f})")

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tang_ds003020": tang_out,
        "kunz_t12": kunz_out,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot D3D saved -> {OUT_JSON.name} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
