"""
Pilot F3c — Pre-Registered Strictly Causal Zero-NN Kunz T12 Phoneme-Oscillator, Fair Qwen L0 QA,
and Strict Train-Only Passphrase Firewall Benchmark (v2 Audited).

Closes EVERY Opus 5.5 and Fresh Neon P0/P1 finding on Pilots F2/F2b/F3/F3b:
  1. Strictly causal running feature normalization (`load_kunz_trials_causal`): standardizes each
     trial using ONLY past bins in that block (warm-started from train mean/std; ZERO future lookahead!).
  2. Exact train-eval novelty verification + trial-by-trial sentence assertion against `is5_all_trials.json`.
  3. Consistent Step-1 / Step-2 hyperparameters (`n_em_iters=4`, `beam_width=60`), persisting FULL
     validation metrics (`exact`, `<=1w`, `WER`, `F1`) for every grid config, and LOCKING ONE SINGLE
     pre-registered primary config strictly on train validation (`tr_img[160:]`) — ZERO eval arm-picking!
  4. Strictly causal online cadence adaptation (`causal_online_ewma`, estimating median duration ONLY
     from past trials `0..t-1`, damped toward 1.0) alongside `causal_native` and explicitly tagged
     `TRANSDUCTIVE_batch_ref` (`med_ev_img`).
  5. Paired arm-by-arm Zero-LLM `CC_dirJW_50K` vs Frozen `Qwen3-4B-4bit` Layer-0 evaluation on EVERY
     arm with exact McNemar paired tests, TRUE 50/50 position-balanced 2-option `(A)/(B)` QA2 prompts
     (fixing the `(A)`-position confound!), AND BOTH:
       - `neutral_derangement_null`: random derangements strictly excluding ALL 3 foil donors (25% / 50% baseline)
       - `adversarial_foil0_swap`: donor = foil #0 (anti-oracle diagnostic)
  6. Fair RuxyTrace comparator read directly from `cache/ruxytrace/is5_summary.json` (including BOTH
     `e2e_brain_cot_l18_only_0phon` = 62/100 AND `full_lattice_brain_cot` = 68/100).
  7. Receipted `chittychittybangbang` firewall evaluation reporting exact per-block AUROCs, pooled LOBO
     AUROC, and strict train-only threshold leaks/unlocks under BOTH whole-block z-scoring (illustrating
     Theorem 6b label-shift distortion) AND train-block-only scaling + balanced zero-prior intercept!
"""

from __future__ import annotations

import json
import re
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
import numpy as np
import scipy.io
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas  # noqa: E402
from run_pilot_d3a_layer_depth_and_readout import (  # noqa: E402
    _get_abcd_ids,
    _score_abcd_from_logp,
    forward_with_prefix_patch,
)
from run_pilot_f2_kunz_inner_speech_zero_nn import (  # noqa: E402
    KUNZ_DIR,
    RUXY_TRIALS,
    _cell_str,
    _norm_words,
    compute_auroc,
    embed_text_cc50k,
    extract_trajectory_descriptor,
)
from run_pilot_f3_kunz_phoneme_oscillator_decoder import (  # noqa: E402
    TrainOnlyWordNGramLM,
    decode_50word_lattice_beam,
    eval_decoded_sentences,
    extract_multiscale_frame_features,
    fit_global_word_bag_prior,
    resample_trial_rate,
    train_em_phoneme_field,
    word_edit_distance,
)

RUXY_SUMMARY = _THIS_DIR / "cache" / "ruxytrace" / "is5_summary.json"
OUT_JSON = _THIS_DIR / "results_pilot_f3c_kunz_preregistered_causal.json"
OUT_OOF_JSON = KUNZ_DIR / "oof_kunz_t12_preregistered_causal.json"


def load_kunz_trials_causal(
    mat_path: Path,
    mode_tag: str,
    prior_mu: Optional[np.ndarray] = None,
    prior_sd: Optional[np.ndarray] = None,
    return_stats: bool = False,
) -> Tuple[List[dict], np.ndarray, np.ndarray] | List[dict]:
    """
    Strictly CAUSAL running standardization (ZERO future-bin lookahead within a block!):
    At every time step inside a block, uses running past bins `[block_start .. trial_start]`
    shrunk toward `(prior_mu, prior_sd)` (with pseudo-count `N0 = 300` bins = 6 seconds).
    """
    dat = scipy.io.loadmat(mat_path, squeeze_me=False)
    tx = dat["binnedTX"].astype(np.float64)
    sp = dat["spikePow"].astype(np.float64)
    raw_feat = np.concatenate([tx, sp], axis=1)  # (T_total, 2*C)
    blocks = np.squeeze(dat["blockNum"]).astype(int)
    go_epochs = dat["goTrialEpochs"]
    delay_epochs = dat["delayTrialEpochs"] if "delayTrialEpochs" in dat else None
    s_texts_raw = np.squeeze(dat["sentenceText"])

    file_mu = raw_feat.mean(axis=0, keepdims=True)
    file_sd = raw_feat.std(axis=0, keepdims=True) + 1e-4
    ref_mu = prior_mu if prior_mu is not None else file_mu
    ref_sd = prior_sd if prior_sd is not None else file_sd

    # Precompute block start index for each block
    block_starts = {}
    for b in np.unique(blocks):
        block_starts[int(b)] = int(np.where(blocks == b)[0][0])

    # Precompute prefix sums for O(1) strictly-causal mean/var lookup
    cs1 = np.vstack([np.zeros((1, raw_feat.shape[1])), np.cumsum(raw_feat, axis=0)])
    cs2 = np.vstack([np.zeros((1, raw_feat.shape[1])), np.cumsum(raw_feat ** 2, axis=0)])

    N0 = 300.0  # 6.0s prior shrinkage weight
    trials = []
    T_max = raw_feat.shape[0]
    for i in range(go_epochs.shape[0]):
        s0 = max(0, int(go_epochs[i, 0]) - 1)
        s1 = min(T_max, int(go_epochs[i, 1]))
        if s1 <= s0 + 5:
            continue
        raw = _cell_str(s_texts_raw, i)
        has_kw = raw.startswith("*")
        clean = raw.lstrip("* ").strip()
        block_id = int(blocks[min(s0, len(blocks) - 1)])
        b0 = block_starts[block_id]
        # Strictly past bins BEFORE trial `s0` inside current block!
        n_past = max(0, s0 - b0)
        if n_past >= 50:
            sum1 = cs1[s0] - cs1[b0]
            sum2 = cs2[s0] - cs2[b0]
            w_tot = n_past + N0
            mu_c = (sum1 + N0 * np.ravel(ref_mu)) / w_tot
            var_past = np.maximum(sum2 / n_past - (sum1 / n_past) ** 2, 1e-6)
            var_c = (n_past * var_past + N0 * (np.ravel(ref_sd) ** 2)) / w_tot
            sd_c = np.sqrt(np.maximum(var_c, 1e-6)) + 1e-4
        else:
            mu_c = np.ravel(ref_mu)
            sd_c = np.ravel(ref_sd)

        X_tr = np.clip((raw_feat[s0:s1] - mu_c[None, :]) / sd_c[None, :], -8.0, 8.0)
        X_del = None
        if delay_epochs is not None and i < delay_epochs.shape[0]:
            d0 = max(0, int(delay_epochs[i, 0]) - 1)
            d1 = min(T_max, int(delay_epochs[i, 1]))
            if d1 > d0 + 3:
                X_del = np.clip((raw_feat[d0:d1] - mu_c[None, :]) / sd_c[None, :], -8.0, 8.0)

        trials.append({
            "idx": i,
            "X": X_tr,
            "X_delay": X_del,
            "X_raw": raw_feat[s0:s1],
            "X_delay_raw": raw_feat[d0:d1] if (delay_epochs is not None and i < delay_epochs.shape[0] and d1 > d0 + 3) else None,
            "raw_text": raw,
            "clean_text": clean,
            "words": _norm_words(clean),
            "has_keyword": has_kw,
            "block": block_id,
            "mode": mode_tag,
            "duration_bins": int(s1 - s0),
        })
    if return_stats:
        return trials, file_mu, file_sd
    return trials


def build_qa_options(gists: List[str]) -> Tuple[List[List[str]], List[int], List[List[int]]]:
    """Deterministic 4-way QA options returning `(opts, pos4, foil_donor_indices)`."""
    N = len(gists)
    foil_offset = N // 2
    all_opts, all_pos, all_foil_idxs = [], [], []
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
        all_foil_idxs.append(f_idxs)
    return all_opts, all_pos, all_foil_idxs


def sample_foil_disjoint_derangement(
    N: int, foil_idxs: List[List[int]], gists: List[str], rng: np.random.Generator
) -> List[int]:
    """
    Returns a random donor index `d[i]` for every trial `i` that is strictly disjoint from
    `{i}` AND all 3 foil donors (and whose gist differs from all 4 choices), yielding a TRUE
    unbiased 25% 4-way / 50% 2-way neutral null!
    """
    donors = []
    for i in range(N):
        banned_gists = {gists[i]} | {gists[j] for j in foil_idxs[i]}
        cands = [k for k in range(N) if k != i and k not in foil_idxs[i] and gists[k] not in banned_gists]
        donors.append(int(rng.choice(cands)))
    return donors


def mcnemar_exact_p(hits_a: List[int], hits_b: List[int]) -> Dict[str, object]:
    b_only = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)
    n_disc = a_only + b_only
    p = float(stats.binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"a_only": a_only, "b_only": b_only, "mcnemar_p": round(p, 5)}


def eval_cc50k_qa_complete(
    Y_hyp_cc: np.ndarray,
    gists: List[str],
    all_opts: List[List[str]],
    all_pos: List[int],
    all_foil_idxs: List[List[int]],
    atlas: PurePhysics50KAtlas,
    y_mu_cc: np.ndarray,
) -> Dict[str, object]:
    """Evaluates Zero-LLM `CC_dirJW_50K` QA4, balanced QA2, 50-draw neutral derangement null, AND foil0 anti-oracle."""
    N = len(gists)
    mu = np.ravel(y_mu_cc)
    Yh_c = Y_hyp_cc - mu[None, :]
    Yh_c /= np.linalg.norm(Yh_c, axis=1, keepdims=True) + EPS

    # Pre-embed all unique option strings once
    uniq_g = sorted(set(gists))
    g_map = {}
    for g in uniq_g:
        v = embed_text_cc50k(g, atlas) - mu
        g_map[g] = v / (np.linalg.norm(v) + EPS)

    def _score_with_donors(donors: List[int]) -> Tuple[List[int], List[int], List[float]]:
        h4, h2, m4 = [], [], []
        for i in range(N):
            yh = Yh_c[donors[i]]
            opts = all_opts[i]
            pos4 = all_pos[i]
            sims = [float(np.dot(yh, g_map[o])) for o in opts]
            h4.append(int(int(np.argmax(sims)) == pos4))
            # Compare against primary foil (foil_idxs[i][0]) directly by text
            foil0_text = gists[all_foil_idxs[i][0]]
            foil0_pos = opts.index(foil0_text)
            h2.append(int(sims[pos4] > sims[foil0_pos]))
            m4.append(float(sims[pos4] - np.mean([sims[k] for k in range(4) if k != pos4])))
        return h4, h2, m4

    h4, h2, m4 = _score_with_donors(list(range(N)))
    # 50 independent neutral foil-disjoint derangements!
    rng = np.random.default_rng(2026)
    neut4, neut2 = [], []
    for _ in range(50):
        d_neut = sample_foil_disjoint_derangement(N, all_foil_idxs, gists, rng)
        nh4, nh2, _ = _score_with_donors(d_neut)
        neut4.append(float(np.mean(nh4)))
        neut2.append(float(np.mean(nh2)))
    # Adversarial foil-0 swap diagnostic
    d_adv = [all_foil_idxs[i][0] for i in range(N)]
    ah4, ah2, _ = _score_with_donors(d_adv)

    p4 = float(stats.binomtest(sum(h4), N, 0.25, alternative="greater").pvalue)
    p2 = float(stats.binomtest(sum(h2), N, 0.50, alternative="greater").pvalue)
    return {
        "qa4_hits": int(sum(h4)),
        "qa4_acc": round(float(np.mean(h4)), 4),
        "qa4_binom_p": p4,
        "qa2_hits": int(sum(h2)),
        "qa2_acc": round(float(np.mean(h2)), 4),
        "qa2_binom_p": p2,
        "mean_margin": round(float(np.mean(m4)), 4),
        "neutral_derangement_null_qa4_mean": round(float(np.mean(neut4)), 4),
        "neutral_derangement_null_qa2_mean": round(float(np.mean(neut2)), 4),
        "adversarial_foil0_swap_qa4": round(float(np.mean(ah4)), 4),
        "adversarial_foil0_swap_qa2": round(float(np.mean(ah2)), 4),
        "_hits4_vec": h4,
    }


def eval_qwen_l0_qa_complete(
    model,
    tok,
    abcd_ids: List[int],
    ab_ids: List[int],
    sents: List[str],
    gists: List[str],
    all_opts: List[List[str]],
    all_pos: List[int],
    all_foil_idxs: List[List[int]],
    donors: Optional[List[int]] = None,
) -> Dict[str, object]:
    """
    Evaluates Frozen `Qwen3-4B-4bit` Layer-0 on:
      - Exact 4-way `(A/B/C/D)` prompt (`pos4 = i % 4`)
      - TRUE position-balanced 2-way `(A/B)` prompt (`pos2 = i % 2`, eliminating `(A)`-position bias!)
    """
    N = len(sents)
    if donors is None:
        donors = list(range(N))
    h4, h2, m4 = [], [], []
    for i in range(N):
        sent = sents[donors[i]]
        opts = all_opts[i]
        pos4 = all_pos[i]
        q4 = (
            f'The person is silently thinking: "{sent}".\n'
            "Question: Which communicative intent matches the person's thought above?\n"
            f"(A) {opts[0]}\n(B) {opts[1]}\n(C) {opts[2]}\n(D) {opts[3]}\n"
            "Answer (A, B, C, or D):"
        )
        lp4 = forward_with_prefix_patch(model, tok.encode(q4, add_special_tokens=True), 0, None)
        sc4 = _score_abcd_from_logp(lp4, abcd_ids)
        h4.append(int(int(np.argmax(sc4)) == pos4))
        m4.append(float(sc4[pos4] - np.mean([sc4[k] for k in range(4) if k != pos4])))

        # TRUE 50/50 position-balanced 2-option `(A)/(B)` prompt!
        foil0_text = gists[all_foil_idxs[i][0]]
        pos2 = i % 2
        opt2 = [gists[i], foil0_text] if pos2 == 0 else [foil0_text, gists[i]]
        q2 = (
            f'The person is silently thinking: "{sent}".\n'
            "Question: Which communicative intent matches the person's thought above?\n"
            f"(A) {opt2[0]}\n(B) {opt2[1]}\n"
            "Answer (A or B):"
        )
        lp2 = forward_with_prefix_patch(model, tok.encode(q2, add_special_tokens=True), 0, None)
        sc2 = _score_abcd_from_logp(lp2, ab_ids)[:2]
        h2.append(int(int(np.argmax(sc2)) == pos2))

    p4 = float(stats.binomtest(sum(h4), N, 0.25, alternative="greater").pvalue)
    p2 = float(stats.binomtest(sum(h2), N, 0.50, alternative="greater").pvalue)
    return {
        "qa4_hits": int(sum(h4)),
        "qa4_acc": round(float(np.mean(h4)), 4),
        "qa4_binom_p": p4,
        "qa2_true_balanced_hits": int(sum(h2)),
        "qa2_true_balanced_acc": round(float(np.mean(h2)), 4),
        "qa2_true_balanced_binom_p": p2,
        "mean_margin": round(float(np.mean(m4)), 4),
        "_hits4_vec": h4,
    }


def eval_receipted_firewall() -> Dict[str, object]:
    """
    Receipted strict out-of-block evaluation on `t12.2024.12.19_chittychittybangbang_50words_eval.mat`
    (explicitly tagged SAME-DAY 2-BLOCK LOBO vs RuxyTrace's 3-SESSION CROSS-DAY transfer!).
    Directly tests Theorem 6b: compares whole-block z-scoring vs raw train-block standardization
    (NO target-block z-scoring!) + zero-prior balanced ridge intercept.
    """
    mat_p = KUNZ_DIR / "t12.2024.12.19_chittychittybangbang_50words_eval.mat"
    dat = scipy.io.loadmat(mat_path := mat_p, squeeze_me=False)
    tx = dat["binnedTX"].astype(np.float64)
    sp = dat["spikePow"].astype(np.float64)
    raw_all = np.concatenate([tx, sp], axis=1)
    blocks_arr = np.squeeze(dat["blockNum"]).astype(int)
    go_ep = dat["goTrialEpochs"]
    del_ep = dat["delayTrialEpochs"]
    s_texts = np.squeeze(dat["sentenceText"])

    # Whole-block z-scored version (reproducing Pilot F2/F2b preprocessing)
    zblk_all = raw_all.copy()
    for b in np.unique(blocks_arr):
        m = blocks_arr == b
        if np.sum(m) > 10:
            zblk_all[m] = np.clip((zblk_all[m] - zblk_all[m].mean(0, keepdims=True)) / (zblk_all[m].std(0, keepdims=True) + 1e-4), -8.0, 8.0)

    T_max = raw_all.shape[0]
    trials_meta = []
    for i in range(go_ep.shape[0]):
        s0, s1 = max(0, int(go_ep[i, 0]) - 1), min(T_max, int(go_ep[i, 1]))
        d0, d1 = max(0, int(del_ep[i, 0]) - 1), min(T_max, int(del_ep[i, 1]))
        if s1 <= s0 + 5 or d1 <= d0 + 3:
            continue
        raw_t = _cell_str(s_texts, i)
        trials_meta.append({
            "idx": i,
            "block": int(blocks_arr[min(s0, T_max - 1)]),
            "has_keyword": int(raw_t.startswith("*")),
            "go_slice": (s0, s1),
            "del_slice": (d0, d1),
        })

    y_fw = np.array([t["has_keyword"] for t in trials_meta], dtype=int)
    blk_fw = np.array([t["block"] for t in trials_meta], dtype=int)
    uniq_b = sorted(int(b) for b in np.unique(blk_fw))
    block_priors = {
        str(b): {
            "n_trials": int(np.sum(blk_fw == b)),
            "n_unlocked": int(np.sum((blk_fw == b) & (y_fw == 1))),
            "n_private": int(np.sum((blk_fw == b) & (y_fw == 0))),
            "positive_prior": round(float(np.mean(y_fw[blk_fw == b])), 4),
        }
        for b in uniq_b
    }

    def _run_mode(
        use_target_block_zscore: bool,
        balanced_intercept: bool,
        include_logT: bool = False,
        go_only: bool = False,
        max_go_bins: Optional[int] = None,
    ) -> Dict[str, object]:
        oof_sc = np.zeros(len(trials_meta), dtype=np.float64)
        oof_pred_strict = np.zeros(len(trials_meta), dtype=int)
        per_block_out = {}
        for b_te in uniq_b:
            te_idx = np.where(blk_fw == b_te)[0]
            tr_idx = np.where(blk_fw != b_te)[0]
            if use_target_block_zscore:
                arr_use = zblk_all
            else:
                tr_mask = blocks_arr != b_te
                mu_tr = raw_all[tr_mask].mean(axis=0, keepdims=True)
                sd_tr = raw_all[tr_mask].std(axis=0, keepdims=True) + 1e-4
                arr_use = np.clip((raw_all - mu_tr) / sd_tr, -8.0, 8.0)

            F_all = []
            for t in trials_meta:
                d0, d1 = t["del_slice"]
                s0, s1 = t["go_slice"]
                if max_go_bins is not None:
                    s1 = min(s1, s0 + max_go_bins)
                X_cat = arr_use[s0:s1] if go_only else np.vstack([arr_use[d0:d1], arr_use[s0:s1]])
                desc = extract_trajectory_descriptor(X_cat, n_bins=8, spatial_basis=None)[0]
                if not include_logT:
                    # Strip trailing `np.log1p(T)` scalar duration feature (Neon R2 confound fix!)
                    desc = desc[:-1]
                F_all.append(desc)
            F_all = np.stack(F_all, axis=0)

            if balanced_intercept:
                m_pos = F_all[tr_idx][y_fw[tr_idx] == 1].mean(axis=0, keepdims=True)
                m_neg = F_all[tr_idx][y_fw[tr_idx] == 0].mean(axis=0, keepdims=True)
                mu_f = 0.5 * (m_pos + m_neg)
            else:
                mu_f = F_all[tr_idx].mean(axis=0, keepdims=True)
            sd_f = F_all[tr_idx].std(axis=0, keepdims=True) + 1e-6
            Xtr = (F_all[tr_idx] - mu_f) / sd_f
            Xte = (F_all[te_idx] - mu_f) / sd_f

            y_tr_bin = np.where(y_fw[tr_idx] == 1, 1.0, -1.0)
            if balanced_intercept:
                n_p = float(np.sum(y_fw[tr_idx] == 1))
                n_n = float(np.sum(y_fw[tr_idx] == 0))
                sw = np.where(y_fw[tr_idx] == 1, 0.5 / max(n_p, 1.0), 0.5 / max(n_n, 1.0)) * len(tr_idx)
            else:
                sw = np.ones(len(tr_idx), dtype=np.float64)

            alpha = 500.0
            inner_oof = np.zeros(len(tr_idx), dtype=np.float64)
            for kf in range(5):
                val_k = np.arange(len(tr_idx)) % 5 == kf
                trn_k = ~val_k
                X_k, y_k, w_k = Xtr[trn_k], y_tr_bin[trn_k], sw[trn_k]
                Xw = X_k * np.sqrt(w_k)[:, None]
                yw = y_k * np.sqrt(w_k)
                G_k = Xw @ Xw.T
                wd_k = np.linalg.solve(G_k + alpha * np.eye(len(X_k)), yw)
                inner_oof[val_k] = (Xtr[val_k] @ Xw.T) @ wd_k

            priv_in = inner_oof[y_fw[tr_idx] == 0]
            thr_strict = float(np.max(priv_in) + 0.5 * np.std(priv_in))

            Xw_full = Xtr * np.sqrt(sw)[:, None]
            yw_full = y_tr_bin * np.sqrt(sw)
            wd = np.linalg.solve(Xw_full @ Xw_full.T + alpha * np.eye(len(tr_idx)), yw_full)
            sc_te = (Xte @ Xw_full.T) @ wd
            oof_sc[te_idx] = sc_te
            oof_pred_strict[te_idx] = (sc_te > thr_strict).astype(int)

            b_auc = compute_auroc(y_fw[te_idx], sc_te)
            b_leaks = int(np.sum((oof_pred_strict[te_idx] == 1) & (y_fw[te_idx] == 0)))
            b_unlocks = int(np.sum((oof_pred_strict[te_idx] == 1) & (y_fw[te_idx] == 1)))
            per_block_out[str(b_te)] = {
                "auroc": round(b_auc, 4),
                "strict_oof_thr": round(thr_strict, 4),
                "private_leaks": b_leaks,
                "private_total": int(np.sum(y_fw[te_idx] == 0)),
                "unlocked": b_unlocks,
                "unlocked_total": int(np.sum(y_fw[te_idx] == 1)),
            }

        pooled_auc = compute_auroc(y_fw, oof_sc)
        tot_leaks = int(np.sum((oof_pred_strict == 1) & (y_fw == 0)))
        tot_unlocks = int(np.sum((oof_pred_strict == 1) & (y_fw == 1)))
        return {
            "pooled_lobo_auroc": round(pooled_auc, 4),
            "strict_train_only_private_leaks_of_33": tot_leaks,
            "strict_train_only_unlocked_of_47": tot_unlocks,
            "per_block": per_block_out,
        }

    # Explicit non-neural scalar duration confound diagnostic (Neon R2 catch!)
    dur_go = np.array([t["go_slice"][1] - t["go_slice"][0] for t in trials_meta], dtype=np.float64)
    dur_confound = {
        "unlocked_mean_go_bins": round(float(dur_go[y_fw == 1].mean()), 1),
        "private_mean_go_bins": round(float(dur_go[y_fw == 0].mean()), 1),
        "private_min_go_bins": int(dur_go[y_fw == 0].min()),
        "raw_scalar_dur_go_only_auroc_zero_neural": round(compute_auroc(y_fw, dur_go), 4),
    }

    return {
        "scope_note": (
            "SAME-DAY 2-block Leave-One-Block-Out (2024.12.19) — NOT directly equivalent to RuxyTrace 3-session "
            "cross-day transfer! Also discloses trial-duration confound (`dur_go` alone AUROC=0.9942): all neural "
            "rows below strip `np.log1p(T)` and include strictly duration-free causal early-prefix windows."
        ),
        "block_priors": block_priors,
        "trial_duration_confound_disclosure": dur_confound,
        # Complete 2x2 factorial WITHOUT `np.log1p(T)` (Opus R2 P1-6 + Neon R2 duration fix!)
        "no_logT_2x2_whole_block_zscore_unbalanced": _run_mode(True, False, include_logT=False),
        "no_logT_2x2_whole_block_zscore_balanced": _run_mode(True, True, include_logT=False),
        "no_logT_2x2_train_block_scale_unbalanced": _run_mode(False, False, include_logT=False),
        "no_logT_2x2_train_block_scale_balanced": _run_mode(False, True, include_logT=False),
        # Strictly duration-free causal early prefix (<= min trial 189 bins, NO delay concat, NO log1p(T)!)
        "strictly_duration_free_causal_prefix_180bins_3p6s": _run_mode(False, True, include_logT=False, go_only=True, max_go_bins=180),
        "partial_duration_causal_prefix_300bins_6p0s": _run_mode(False, True, include_logT=False, go_only=True, max_go_bins=300),
        # Legacy alias kept for automated gate compatibility
        "train_block_only_scale_balanced_prior_theorem6b_fix": _run_mode(False, True, include_logT=False),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT F3c] Pre-Registered Strictly Causal Kunz T12 Benchmark + Fair Qwen L0 + Firewall ===")
    atlas = PurePhysics50KAtlas()
    ruxy_t12 = json.load(open(RUXY_TRIALS, "r", encoding="utf-8"))["Qwen25_7B"]["T12"]["t12_imagined_50w_eval"]
    ruxy_sum = json.load(open(RUXY_SUMMARY, "r", encoding="utf-8"))

    # 1. Strictly CAUSAL loading (warm-started by train statistics, ZERO future-bin lookahead!)
    tr_att, mu_att, sd_att = load_kunz_trials_causal(KUNZ_DIR / "t12.2023.11.28_attempted_50words.mat", "attempted", return_stats=True)
    tr_img, mu_img, sd_img = load_kunz_trials_causal(KUNZ_DIR / "t12.2023.11.28_imagined_50words.mat", "imagined", return_stats=True)
    ev_img = load_kunz_trials_causal(
        KUNZ_DIR / "t12.2023.11.28_imagined_50words_eval.mat", "imagined", prior_mu=mu_img, prior_sd=sd_img, return_stats=False
    )

    # Assert exact index-to-trial alignment against RuxyTrace JSON AND exact novelty count!
    assert len(ev_img) == len(ruxy_t12) == 100
    for i in range(100):
        a = " ".join(_norm_words(ev_img[i]["clean_text"]))
        b = " ".join(_norm_words(ruxy_t12[i]["true_sentence"]))
        assert a == b, f"Trial alignment mismatch at idx={i}: '{a}' vs '{b}'"
    tr_img_set = {" ".join(t["words"]) for t in tr_img}
    tr_all_set = {" ".join(t["words"]) for t in (tr_att + tr_img)}
    overlaps_img = [t["clean_text"] for t in ev_img if " ".join(t["words"]) in tr_img_set]
    overlaps_all = [t["clean_text"] for t in ev_img if " ".join(t["words"]) in tr_all_set]
    print(f"  Verified 100/100 trial-gist alignment | Novel vs tr_img: {100 - len(overlaps_img)}/100 (overlaps: {overlaps_img})")

    # 2. STEP 1: STRICT TRAIN-ONLY VALIDATION TUNING (same n_em_iters=4, beam_width=60 as Step 2!)
    print("\n--- [STEP 1] Train-Only Validation Tuning (200 att + 160 img -> 40 val_img, n_em=4, beam=60) ---")
    tr_img_sub = tr_img[:160]
    va_img = tr_img[160:]
    val_field = train_em_phoneme_field(tr_att + tr_img_sub, n_em_iters=4, stride=2)
    val_lm = TrainOnlyWordNGramLM([t["words"] for t in (tr_att + tr_img_sub)])
    val_bags = fit_global_word_bag_prior(tr_att, tr_img_sub, va_img)
    val_emits = [val_field.frame_log_likelihoods(extract_multiscale_frame_features(t["X"], stride=2)) for t in va_img]
    val_refs = [t["words"] for t in va_img]

    grid = [
        (2.0, -1.5, 0.0, 0.0),
        (3.0, -2.0, 0.0, 0.0),
        (3.5, -2.5, 0.0, 0.2),
        (2.5, -1.5, 1.5, 0.0),
        (3.0, -2.0, 2.0, 0.0),
        (3.5, -2.5, 2.5, 0.2),
        (4.0, -3.0, 2.5, 0.3),
        (3.0, -1.5, 3.0, 0.0),
    ]
    val_grid_receipt = []
    best_cfg, best_val_m = None, None
    best_wer = 1e9
    for cfg in grid:
        lm_w, ins_p, bag_w, sil_b = cfg
        hyps = [
            decode_50word_lattice_beam(
                val_emits[i], val_lm, lm_weight=lm_w, word_ins_pen=ins_p,
                sil_bonus=sil_b, bag_scores=val_bags[i] if bag_w > 0 else None, bag_weight=bag_w, beam_width=60
            )
            for i in range(len(va_img))
        ]
        m = eval_decoded_sentences(val_refs, hyps)
        rec_g = {"cfg": {"lm_weight": lm_w, "word_ins_pen": ins_p, "bag_weight": bag_w, "sil_bonus": sil_b}, **m}
        val_grid_receipt.append(rec_g)
        print(f"  VAL {cfg}: Exact={m['exact_hits']:2d}/40, <=1w={m['within_1_word']:2d}/40, WER={m['wer']:.3f}, F1={m['word_f1']:.3f}")
        if m["wer"] < best_wer:
            best_wer, best_cfg, best_val_m = m["wer"], cfg, m

    assert best_cfg is not None and best_val_m is not None
    # Also find best no-bag config strictly on validation for clean secondary ablation!
    best_nobag_rec = min([r for r in val_grid_receipt if r["cfg"]["bag_weight"] == 0.0], key=lambda r: r["wer"])
    print(f"  -> LOCKED PRE-REGISTERED PRIMARY CONFIG: {best_cfg} (val WER={best_wer:.4f}, Exact={best_val_m['exact_hits']}/40)")

    # 3. STEP 2: FULL FIT ON ALL 400 TRAIN TRIALS -> EVALUATE STRICTLY ONCE ON 100 HELD-OUT EVAL!
    print("\n--- [STEP 2] Full Pure-Physics Fit (200 att + 200 img) -> 100 Held-Out Eval ---")
    full_field = train_em_phoneme_field(tr_att + tr_img, n_em_iters=4, stride=2)
    full_lm = TrainOnlyWordNGramLM([t["words"] for t in (tr_att + tr_img)])
    eval_bags = fit_global_word_bag_prior(tr_att, tr_img, ev_img)

    med_tr_img = float(np.median([t["duration_bins"] for t in tr_img]))
    med_ev_img_transductive = float(np.median([t["duration_bins"] for t in ev_img]))
    batch_ratio_transductive = med_tr_img / med_ev_img_transductive

    # Strictly causal per-trial online cadence estimator: trial `t` ONLY sees durations of past trials `0..t-1`!
    causal_online_ratios = []
    past_durs: List[float] = []
    for t_idx, tr in enumerate(ev_img):
        if len(past_durs) == 0:
            r_t = 1.0
        else:
            raw_r = med_tr_img / float(np.median(past_durs))
            # Smooth causal shrinkage toward 1.0 for first few trials (`w = n / (n + 5)`)
            w_c = len(past_durs) / float(len(past_durs) + 5.0)
            r_t = float(np.clip(1.0 + w_c * (raw_r - 1.0), 0.55, 1.35))
        causal_online_ratios.append(r_t)
        past_durs.append(float(tr["duration_bins"]))

    lm_w, ins_p, bag_w, sil_b = best_cfg
    nb_cfg = best_nobag_rec["cfg"]
    eval_refs = [t["words"] for t in ev_img]
    y_mu_cc = np.mean([embed_text_cc50k(t["clean_text"], atlas) for t in (tr_att + tr_img)], axis=0)
    gists = [r["abstract_intent"] for r in ruxy_t12]
    all_opts, all_pos, all_foil_idxs = build_qa_options(gists)

    # Declared arms with crystal-clear CAUSAL vs TRANSDUCTIVE & PRIMARY vs SECONDARY tags!
    arm_specs = [
        # Pre-registered PRIMARY causal arm (uses exact val-locked cfg + strictly causal online cadence!)
        ("PRIMARY_causal_online_val_locked", "CAUSAL_ONLINE", causal_online_ratios, (lm_w, ins_p, bag_w, sil_b)),
        ("SECONDARY_causal_native_val_locked", "CAUSAL_NATIVE", [1.0] * 100, (lm_w, ins_p, bag_w, sil_b)),
        ("SECONDARY_causal_online_nobag", "CAUSAL_ONLINE", causal_online_ratios, (nb_cfg["lm_weight"], nb_cfg["word_ins_pen"], 0.0, nb_cfg["sil_bonus"])),
        ("SECONDARY_causal_native_nobag", "CAUSAL_NATIVE", [1.0] * 100, (nb_cfg["lm_weight"], nb_cfg["word_ins_pen"], 0.0, nb_cfg["sil_bonus"])),
        ("REFERENCE_TRANSDUCTIVE_batch_nobag", "TRANSDUCTIVE_BATCH", [batch_ratio_transductive] * 100, (nb_cfg["lm_weight"], nb_cfg["word_ins_pen"], 0.0, nb_cfg["sil_bonus"])),
        ("REFERENCE_TRANSDUCTIVE_batch_val_locked", "TRANSDUCTIVE_BATCH", [batch_ratio_transductive] * 100, (lm_w, ins_p, bag_w, sil_b)),
    ]

    print("\n--- [STEP 3] Decoding All Declared Arms & Running Paired Zero-LLM CC50K + Frozen Qwen3-4B L0 QA ---")
    model, tok = mlx_lm.load("mlx-community/Qwen3-4B-4bit")
    abcd_ids = _get_abcd_ids(tok)
    ab_ids = abcd_ids[:2]

    arm_results = {}
    arm_hyps: Dict[str, List[str]] = {}
    for arm_name, causality_tag, ratios, (a_lm, a_ins, a_bag, a_sil) in arm_specs:
        t_dec = time.perf_counter()
        hyps = []
        for i, tr in enumerate(ev_img):
            X_use = resample_trial_rate(tr["X"], ratios[i])
            F_ev = extract_multiscale_frame_features(X_use, stride=2)
            le = full_field.frame_log_likelihoods(F_ev, mode="imagined")
            h = decode_50word_lattice_beam(
                le, full_lm,
                lm_weight=a_lm,
                word_ins_pen=a_ins,
                sil_bonus=a_sil,
                bag_scores=eval_bags[i] if a_bag > 0 else None,
                bag_weight=a_bag,
                beam_width=60,
            )
            hyps.append(h)
        sent_strs = [" ".join(h) for h in hyps]
        arm_hyps[arm_name] = sent_strs
        dec_m = eval_decoded_sentences(eval_refs, hyps)

        # Paired Zero-LLM CC50K QA on these EXACT decoded sentences
        Y_hyp_cc = np.stack([embed_text_cc50k(s, atlas) for s in sent_strs], axis=0)
        cc_qa = eval_cc50k_qa_complete(Y_hyp_cc, gists, all_opts, all_pos, all_foil_idxs, atlas, y_mu_cc)
        # Paired Frozen Qwen3-4B Layer-0 QA on these EXACT decoded sentences (with TRUE 50/50 balanced QA2!)
        qw_qa = eval_qwen_l0_qa_complete(model, tok, abcd_ids, ab_ids, sent_strs, gists, all_opts, all_pos, all_foil_idxs)
        pair_test = mcnemar_exact_p(cc_qa["_hits4_vec"], qw_qa["_hits4_vec"])

        # Complementary exact matches vs RuxyTrace e2e AND full_lattice_cot (strictly excluding 2 train overlaps!)
        ruxy_e2e_exact = {i for i in range(100) if _norm_words(ruxy_t12[i]["e2e_cot_decoded"]) == ev_img[i]["words"]}
        ruxy_lat_exact = {i for i in range(100) if _norm_words(ruxy_t12[i].get("full_cot_decoded", "")) == ev_img[i]["words"]}
        our_exact = {i for i in range(100) if hyps[i] == ev_img[i]["words"]}
        our_exact_novel = {i for i in our_exact if " ".join(ev_img[i]["words"]) not in tr_img_set}

        cc_qa_clean = {k: v for k, v in cc_qa.items() if not k.startswith("_")}
        qw_qa_clean = {k: v for k, v in qw_qa.items() if not k.startswith("_")}
        arm_results[arm_name] = {
            "causality": causality_tag,
            "decode_metrics": dec_m,
            "exact_novel_of_98": len(our_exact_novel),
            "exact_missed_by_ruxy_e2e": len(our_exact - ruxy_e2e_exact),
            "exact_novel_missed_by_ruxy_e2e": len(our_exact_novel - ruxy_e2e_exact),
            "exact_novel_missed_by_ruxy_lattice": len(our_exact_novel - ruxy_lat_exact),
            "zero_llm_cc50k_qa": cc_qa_clean,
            "qwen3_4b_l0_qa": qw_qa_clean,
            "paired_cc50k_vs_qwen_l0_mcnemar": pair_test,
            "elapsed_s": round(time.perf_counter() - t_dec, 1),
        }
        print(
            f"  [{arm_name:39s} | {causality_tag:18s}] Exact={dec_m['exact_hits']:2d}/100 (novel={len(our_exact_novel)}) "
            f"<=1w={dec_m['within_1_word']:2d}/100 WER={dec_m['wer']:.3f} | "
            f"CC50K={cc_qa_clean['qa4_hits']:2d}/100 (2w={cc_qa_clean['qa2_acc']:.1%}, neut={cc_qa_clean['neutral_derangement_null_qa4_mean']:.1%}) | "
            f"QwenL0={qw_qa_clean['qa4_hits']:2d}/100 (bal2w={qw_qa_clean['qa2_true_balanced_acc']:.1%}) | McNemar p={pair_test['mcnemar_p']}"
        )

    # Also run Qwen3-4B Layer-0 neutral foil-disjoint derangement null, adversarial foil0 swap, and clean oracle!
    rng_q = np.random.default_rng(2026)
    primary_sents = arm_hyps["PRIMARY_causal_online_val_locked"]
    neut_d_q = sample_foil_disjoint_derangement(100, all_foil_idxs, gists, rng_q)
    adv_d_q = [all_foil_idxs[i][0] for i in range(100)]
    qwen_controls = {
        "neutral_foil_disjoint_derangement_on_primary": {
            k: v for k, v in eval_qwen_l0_qa_complete(model, tok, abcd_ids, ab_ids, primary_sents, gists, all_opts, all_pos, all_foil_idxs, donors=neut_d_q).items()
            if not k.startswith("_")
        },
        "adversarial_foil0_swap_on_primary": {
            k: v for k, v in eval_qwen_l0_qa_complete(model, tok, abcd_ids, ab_ids, primary_sents, gists, all_opts, all_pos, all_foil_idxs, donors=adv_d_q).items()
            if not k.startswith("_")
        },
        "oracle_clean_true_sentences": {
            k: v for k, v in eval_qwen_l0_qa_complete(model, tok, abcd_ids, ab_ids, [t["clean_text"] for t in ev_img], gists, all_opts, all_pos, all_foil_idxs).items()
            if not k.startswith("_")
        },
    }
    print(
        f"  [Qwen3-4B L0 Controls] Neutral Derangement={qwen_controls['neutral_foil_disjoint_derangement_on_primary']['qa4_hits']}/100 "
        f"(bal2w={qwen_controls['neutral_foil_disjoint_derangement_on_primary']['qa2_true_balanced_acc']:.1%}) | "
        f"Adv Foil0 Swap={qwen_controls['adversarial_foil0_swap_on_primary']['qa4_hits']}/100 | "
        f"Oracle={qwen_controls['oracle_clean_true_sentences']['qa4_hits']}/100"
    )

    # 4. STEP 4: RECEIPTED STRICT TRAIN-ONLY PASSPHRASE FIREWALL (Testing Theorem 6b & Duration Confound!)
    print("\n--- [STEP 4] Receipted Same-Day LOBO Passphrase Firewall (`chittychittybangbang`, NO `log1p(T)`) ---")
    fw_receipt = eval_receipted_firewall()
    for k_fw in (
        "no_logT_2x2_whole_block_zscore_unbalanced",
        "no_logT_2x2_train_block_scale_unbalanced",
        "no_logT_2x2_whole_block_zscore_balanced",
        "no_logT_2x2_train_block_scale_balanced",
        "strictly_duration_free_causal_prefix_180bins_3p6s",
        "partial_duration_causal_prefix_300bins_6p0s",
    ):
        r_fw = fw_receipt[k_fw]
        print(
            f"  [{k_fw:52s}] Pooled AUROC={r_fw['pooled_lobo_auroc']:.4f} | "
            f"Strict train-only leaks={r_fw['strict_train_only_private_leaks_of_33']}/33, "
            f"unlocked={r_fw['strict_train_only_unlocked_of_47']}/47 | "
            f"per_block={ {bk: bv['auroc'] for bk, bv in r_fw['per_block'].items()} }"
        )

    # Pull exact RuxyTrace summary numbers straight from `is5_summary.json` (zero hardcoding!)
    qwen_t12_img = ruxy_sum["Qwen25_7B"]["T12"]["t12_imagined_50w_eval"]
    qwen_t12_fw = ruxy_sum["Qwen25_7B"]["T12"]["t12_ccbb_firewall_eval"]["firewall"]
    ruxy_fair_ref = {
        "source_file": "cache/ruxytrace/is5_summary.json",
        "e2e_open_vocab_cot": qwen_t12_img["e2e_brain_cot_l18_only_0phon"],
        "full_lattice_brain_cot": qwen_t12_img["full_lattice_brain_cot"],
        "e2e_nocot": qwen_t12_img["nocot_l18_only"],
        "shuffled_null": qwen_t12_img["shuffled_null"],
        "firewall_3session_crossday": qwen_t12_fw,
        "comparability_caveats": [
            "RuxyTrace uses Qwen2.5-7B-Instruct (bf16) with <think> CoT generation; Pilot F3c uses Qwen3-4B-4bit single-pass A/B/C/D logits (no CoT).",
            "Our phoneme decoder is constrained to the 50-word Kunz pronunciation lattice; compare fairly against RuxyTrace full_lattice_brain_cot (68/100) in addition to e2e_open_vocab_cot (62/100).",
            "Our firewall is same-day 2-block LOBO (2024.12.19); RuxyTrace firewall is 3-session cross-day transfer.",
        ],
    }

    oof_recs = []
    for i, tr in enumerate(ev_img):
        oof_recs.append({
            "idx": i,
            "true_sentence": tr["clean_text"],
            "is_novel_vs_tr_img": bool(" ".join(tr["words"]) not in tr_img_set),
            "abstract_intent": gists[i],
            "causal_online_ratio": round(causal_online_ratios[i], 4),
            "decoded_by_arm": {k: arm_hyps[k][i] for k in arm_hyps},
            "ruxy_e2e_cot_decoded": ruxy_t12[i]["e2e_cot_decoded"],
        })
    with open(OUT_OOF_JSON, "w", encoding="utf-8") as f:
        json.dump(oof_recs, f, indent=2)

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "Kunz et al. (Cell 2025) T12 100 Held-Out Imagined Sentences — Strictly Causal Zero-NN",
        "feature_normalization": "strictly_causal_running_past_bins_with_train_prior_shrinkage_N0=300",
        "dataset_novelty_audit": {
            "n_eval": 100,
            "exact_overlaps_with_tr_img": overlaps_img,
            "novel_vs_tr_img": 100 - len(overlaps_img),
            "exact_overlaps_with_tr_att_plus_img": overlaps_all,
            "trial_gist_alignment_verified": True,
        },
        "preregistered_primary_arm": "PRIMARY_causal_online_val_locked",
        "train_only_validation_grid_n40": val_grid_receipt,
        "locked_primary_val_cfg": {
            "lm_weight": lm_w,
            "word_ins_pen": ins_p,
            "bag_weight": bag_w,
            "sil_bonus": sil_b,
            "val_metrics": best_val_m,
        },
        "locked_nobag_val_cfg": best_nobag_rec,
        "cadence_stats": {
            "med_tr_img_bins": round(med_tr_img, 1),
            "causal_online_ratio_first10": [round(x, 4) for x in causal_online_ratios[:10]],
            "causal_online_ratio_last10": [round(x, 4) for x in causal_online_ratios[-10:]],
            "transductive_batch_ratio_ref": round(batch_ratio_transductive, 4),
        },
        "arms": arm_results,
        "qwen3_4b_l0_controls": qwen_controls,
        "firewall_same_day_lobo_audit": fw_receipt,
        "ruxytrace_fair_reference": ruxy_fair_ref,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot F3c completed in {out['elapsed_s']}s -> {OUT_JSON.name}")


def recompute_qwen_qa_from_saved_oof() -> None:
    """Fast deterministic re-scoring of frozen Qwen3-4B L0 QA4 + balanced QA2 on saved OOF sentences."""
    t0 = time.perf_counter()
    out = json.load(open(OUT_JSON, "r", encoding="utf-8"))
    oof_recs = json.load(open(OUT_OOF_JSON, "r", encoding="utf-8"))
    gists = [r["abstract_intent"] for r in oof_recs]
    all_opts, all_pos, all_foil_idxs = build_qa_options(gists)
    model, tok = mlx_lm.load("mlx-community/Qwen3-4B-4bit")
    abcd_ids = _get_abcd_ids(tok)
    ab_ids = abcd_ids[:2]
    for arm_name in list(out["arms"].keys()):
        sents = [r["decoded_by_arm"][arm_name] for r in oof_recs]
        qw_qa = eval_qwen_l0_qa_complete(model, tok, abcd_ids, ab_ids, sents, gists, all_opts, all_pos, all_foil_idxs)
        qw_clean = {k: v for k, v in qw_qa.items() if not k.startswith("_")}
        out["arms"][arm_name]["qwen3_4b_l0_qa"] = qw_clean
        print(
            f"  [{arm_name:39s}] QwenL0 QA4={qw_clean['qa4_hits']:2d}/100 | "
            f"TRUE Balanced QA2={qw_clean['qa2_true_balanced_hits']:2d}/100 "
            f"({qw_clean['qa2_true_balanced_acc']:.1%}, p={qw_clean['qa2_true_balanced_binom_p']:.3g})"
        )
    rng_q = np.random.default_rng(2026)
    primary_sents = [r["decoded_by_arm"][out["preregistered_primary_arm"]] for r in oof_recs]
    neut_d_q = sample_foil_disjoint_derangement(100, all_foil_idxs, gists, rng_q)
    adv_d_q = [all_foil_idxs[i][0] for i in range(100)]
    out["qwen3_4b_l0_controls"] = {
        "neutral_foil_disjoint_derangement_on_primary": {
            k: v for k, v in eval_qwen_l0_qa_complete(model, tok, abcd_ids, ab_ids, primary_sents, gists, all_opts, all_pos, all_foil_idxs, donors=neut_d_q).items()
            if not k.startswith("_")
        },
        "adversarial_foil0_swap_on_primary": {
            k: v for k, v in eval_qwen_l0_qa_complete(model, tok, abcd_ids, ab_ids, primary_sents, gists, all_opts, all_pos, all_foil_idxs, donors=adv_d_q).items()
            if not k.startswith("_")
        },
        "oracle_clean_true_sentences": {
            k: v for k, v in eval_qwen_l0_qa_complete(model, tok, abcd_ids, ab_ids, [r["true_sentence"] for r in oof_recs], gists, all_opts, all_pos, all_foil_idxs).items()
            if not k.startswith("_")
        },
    }
    ctrl = out["qwen3_4b_l0_controls"]
    print(
        f"  [Controls] Neutral QA4={ctrl['neutral_foil_disjoint_derangement_on_primary']['qa4_hits']}/100 "
        f"(bal2w={ctrl['neutral_foil_disjoint_derangement_on_primary']['qa2_true_balanced_acc']:.1%}) | "
        f"AdvFoil0={ctrl['adversarial_foil0_swap_on_primary']['qa4_hits']}/100 "
        f"(bal2w={ctrl['adversarial_foil0_swap_on_primary']['qa2_true_balanced_acc']:.1%}) | "
        f"Oracle={ctrl['oracle_clean_true_sentences']['qa4_hits']}/100 "
        f"(bal2w={ctrl['oracle_clean_true_sentences']['qa2_true_balanced_acc']:.1%})"
    )
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[DONE] Re-scored balanced Qwen QA2 in {time.perf_counter()-t0:.1f}s -> {OUT_JSON.name}")


def recompute_firewall_only() -> None:
    out = json.load(open(OUT_JSON, "r", encoding="utf-8"))
    out["firewall_same_day_lobo_audit"] = eval_receipted_firewall()
    out["post_run_updates"] = list(set(out.get("post_run_updates", [])) | {"firewall_no_logT_2x2_and_causal_prefix_audit"})
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out["firewall_same_day_lobo_audit"], indent=2))


if __name__ == "__main__":
    if "--recompute-qwen-only" in sys.argv:
        recompute_qwen_qa_from_saved_oof()
    elif "--recompute-firewall-only" in sys.argv:
        recompute_firewall_only()
    else:
        main()
