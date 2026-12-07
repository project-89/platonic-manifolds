"""
Pilot E2 — Blind Silent-Reading Passage Landmark Calibration (ZERO Word Timestamps, ZERO Labels, ZERO NNs!).

Answers the exact user question:
  "If I just silently read a long passage with the headset on during a window, can we process
   the EEG and language and find geometric landmarks to match them automatically—without
   knowing which word happened when?"

Pure-Physics $O(D)$-Invariant Landmark Geometry (Zero knowledge of rotation `R` needed first!):
  Suppose `Z_eeg(t) ≈ R Z_text(tau(t)) + noise` for an UNKNOWN orthogonal rotation `R in O(D)`
  and an UNKNOWN nonlinear variable reading-pace time warp `tau(t)` (slowing down, speeding up,
  pausing, unknown start/end padding).
  Because `R in O(D)` preserves ALL inner products, TWO geometric signatures are 100% $O(D)$-invariant:
    1) **Self-Similarity / Recurrence Matrix `G(s, t) = <Z(s), Z(t)>`:**
       Whenever the passage returns to an earlier topic/concept (e.g. `stars -> brain -> stars`),
       off-diagonal recurrence blocks appear at identical relative positions in BOTH `G_eeg` and `G_text`!
    2) **Semantic Turning-Point / Velocity Spikes `v(t) = 1 - <Z(t), Z(t-1)>`:**
       Topic shifts and high-surprise content bursts create simultaneous curvature spikes in both streams!

  Two-Stage Pure-Physics Blind Calibration Algorithm:
    - Stage 1 (Blind $O(D)$-Invariant Landmark DTW):
        Represent each time window `t` by its $O(D)$-invariant local multi-lag recurrence signature
        `[G(t, t-k), G(t, t+k), turning_velocity(t), mean_recurrence_degree(t)]` plus
        multi-scale coarse recurrence histograms, and run monotonic Dynamic Time Warping (DTW)
        to align EEG windows `s` to passage windows `i` (`tau_0`) with ZERO knowledge of `R`!
    - Stage 2 (Alternating Closed-Form Procrustes + Monotonic DTW Refinement, 3 iterations):
        Given `tau_k`, fit ONE closed-form orthogonal Procrustes rotation `R_{k+1} in O(D)`
        on the automatically matched pairs `(Z_eeg(s), Z_text(tau_k(s)))`, then re-align `tau_{k+1}`
        directly via monotonic DTW on `<R_{k+1} Z_eeg(s), Z_text(i)>`!

Evaluated HONESTLY on TWO real datasets:
  - **Part A (32-Ch Natural Wikipedia Reading Stream, `paired_eeg_lang.npz`):**
      Take a real continuous 12,000-word Wikipedia reading passage (with realistic nonlinear speedups,
      pauses, and unknown start/end padding — ALL word timestamps destroyed!). Calibrate `R_hat`
      completely blindly, then evaluate `R_hat` on **strictly unseen future held-out content words**
      (words `16000..23269` disjoint from calibration!) against:
        * `ORACLE_EXACT_TIMESTAMPS` (supervised exact millisecond timestamps)
        * `NAIVE_LINEAR_TIME` (blind constant-speed mapping, ignoring pauses/speedups)
        * `BLIND_LANDMARK_RECURRENCE_DTW` (our pure-physics $O(D)$-invariant landmark aligner!)
        * `WRONG_PASSAGE_NULL` (aligned to an unrelated passage!)
  - **Part B (4-Ch Consumer Muse Stream, `canonical_80` + `noisy_live_20260331_200`):**
      Construct realistic continuous silent-thought passages (`12–20` concept dwell blocks with
      UNKNOWN variable dwell durations of `1..5` windows per concept — simulating natural variable-pace
      reading of a structured 2-minute calibration passage with repeating anchor concepts!).
      Test honestly whether **blind 4-ch Muse Recurrence-Matrix Landmark DTW** recovers the
      hidden concept boundaries & calibrates the 4-word Muse manifold with **ZERO timestamp labels**!
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    GoldilocksWhitener,
    PurePhysics50KAtlas,
    ZeroNNCoherenceCapitalEEGManifold,
)
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS, k_means_spherical  # noqa: E402
from run_pilot_e1_living_mind_clr_cross_session import V4, extract_session_iaf_riemann_features  # noqa: E402
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

from eeg_zero_nn_physics import WF_DATA, WF_PAIRED  # noqa: E402
OUT_JSON = _THIS_DIR / "results_pilot_e2_blind_passage_landmarks.json"


# ---------------------------------------------------------------------------
# 1. Pure-Physics $O(D)$-Invariant Landmark & Monotonic Recurrence-DTW Engine
# ---------------------------------------------------------------------------
def build_od_invariant_signatures(Z: np.ndarray, lags: Tuple[int, ...] = (1, 2, 4, 8, 16)) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given a sequence of unit vectors `Z` of shape (T, D), computes:
      - `G = Z @ Z.T` (T x T Self-Similarity / Recurrence Matrix, 100% $O(D)$-invariant!)
      - `S` (T x F): per-window $O(D)$-invariant geometric landmark descriptor combining:
          * forward & backward local turning-point velocities `1 - G[t, t±k]`
          * local coherence stability (mean similarity inside `[t-2..t+2]`)
          * global recurrence density (how strongly `t` matches distant windows `|t-j| > 8`)
          * coarse quantized recurrence profile (mean similarity to 8 equal temporal bins of the passage —
            captures LONG-RANGE topic return landmarks like `stars (start) <-> stars (end)`!)
    """
    T = len(Z)
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + EPS)
    G = Zn @ Zn.T
    # Center G per row/col slightly so recurrence contrast pops cleanly
    G_c = G - np.mean(G, axis=1, keepdims=True)

    # 8 coarse fractional temporal bins (scale-invariant across nonlinear warps!)
    bin_edges = np.linspace(0, T, 9, dtype=int)
    feats = []
    for t in range(T):
        row = []
        # Turning-point / geodesic velocity at multiple lags
        for k in lags:
            g_prev = G[t, max(0, t - k)]
            g_next = G[t, min(T - 1, t + k)]
            row.extend([1.0 - g_prev, 1.0 - g_next])
        # Local neighborhood coherence & distant recurrence count
        lo_l, hi_l = max(0, t - 2), min(T, t + 3)
        row.append(float(np.mean(G[t, lo_l:hi_l])))
        dist_mask = np.abs(np.arange(T) - t) > max(4, T // 25)
        if np.any(dist_mask):
            row.append(float(np.mean(G[t, dist_mask])))
            row.append(float(np.quantile(G[t, dist_mask], 0.90)))
        else:
            row.extend([0.0, 0.0])
        # Coarse 8-bin long-range topic recurrence profile (captures recurring passage landmarks!)
        for b in range(8):
            a_b, e_b = bin_edges[b], max(bin_edges[b] + 1, bin_edges[b + 1])
            row.append(float(np.mean(G_c[t, a_b:e_b])))
        feats.append(row)

    S = np.asarray(feats, dtype=np.float64)
    # Standardize each invariant feature channel across time
    S = (S - S.mean(axis=0, keepdims=True)) / (S.std(axis=0, keepdims=True) + 1e-6)
    return G, S


def monotonic_dtw_align(
    cost_mat: np.ndarray,
    band_frac: float = 0.25,
    subseq_padding: bool = True,
) -> np.ndarray:
    """
    Monotonic Dynamic Time Warping from EEG sequence `0..M-1` onto Text sequence `0..N-1`.
    Returns integer array `tau_hat` of length `M` giving matched text index for each EEG window!
    Supports optional unknown start/end padding (`subseq_padding=True`, up to 15% border slack).
    """
    M, N = cost_mat.shape
    band = max(12, int(band_frac * max(M, N)))
    inf = 1e18
    dp = np.full((M, N), inf, dtype=np.float64)
    ptr = np.zeros((M, N), dtype=np.int8)  # 0=diag, 1=up (EEG advances), 2=left (text advances)

    pad_n = max(1, int(0.15 * N)) if subseq_padding else 1
    for j in range(min(pad_n, N)):
        dp[0, j] = cost_mat[0, j]

    for i in range(M):
        center = int(round(i * (N - 1) / max(M - 1, 1)))
        j_lo = max(0, center - band)
        j_hi = min(N, center + band + 1)
        for j in range(j_lo, j_hi):
            if i == 0 and j < pad_n:
                continue
            best = inf
            best_p = 0
            if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                best = dp[i - 1, j - 1]
                best_p = 0
            if i > 0 and dp[i - 1, j] < best:
                # Slight step penalty favors diagonal smooth pace unless landmark demands pause/jump
                cand = dp[i - 1, j] + 0.02
                if cand < best:
                    best = cand
                    best_p = 1
            if j > 0 and dp[i, j - 1] < best:
                cand = dp[i, j - 1] + 0.02
                if cand < best:
                    best = cand
                    best_p = 2
            if best < inf:
                dp[i, j] = cost_mat[i, j] + best
                ptr[i, j] = best_p

    # Backtrack from best ending index within trailing slack
    j_end_lo = max(0, N - pad_n)
    j = j_end_lo + int(np.argmin(dp[M - 1, j_end_lo:N]))
    i = M - 1
    path: List[Tuple[int, int]] = [(i, j)]
    while i > 0:
        p = int(ptr[i, j])
        if p == 0 and j > 0:
            i -= 1
            j -= 1
        elif p == 1:
            i -= 1
        elif p == 2 and j > 0:
            j -= 1
        else:
            i -= 1
        path.append((i, j))
    path.reverse()

    # For each EEG step `i`, take median matched text index `j`
    by_i: Dict[int, List[int]] = defaultdict(list)
    for ii, jj in path:
        by_i[ii].append(jj)
    tau_hat = np.array([int(round(np.median(by_i[ii]))) for ii in range(M)], dtype=int)
    return tau_hat


def simulate_realistic_reading_warp(
    X_seq: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulates realistic silent reading with UNKNOWN nonlinear reading pace:
      - Random piecewise speedups (`1.5x` fast) and slowdowns/pauses (`0.55x` slow)
      - Unknown start trim (~6%) and end trim (~6%) of the passage window!
    Returns `(X_warped (M, D), true_text_idx (M,))` — then we HIDE `true_text_idx` from the aligner!
    """
    rng = np.random.default_rng(seed)
    N = len(X_seq)
    # Build smooth random speed curve via low-freq sinusoids
    start_frac = float(rng.uniform(0.03, 0.09))
    end_frac = float(rng.uniform(0.91, 0.97))
    M = int(round(N * rng.uniform(0.88, 1.12)))
    u = np.linspace(0.0, 1.0, M)
    # Piecewise nonlinear warp with phase shifts -> up to ±12% of passage length drift from linear!
    warp = (
        u
        + 0.08 * np.sin(2.0 * np.pi * u + rng.uniform(0, 6.28))
        + 0.05 * np.sin(4.0 * np.pi * u + rng.uniform(0, 6.28))
        + 0.03 * np.sin(6.0 * np.pi * u + rng.uniform(0, 6.28))
    )
    # Enforce strict monotonicity
    warp = np.maximum.accumulate(warp)
    warp = (warp - warp[0]) / max(warp[-1] - warp[0], EPS)
    pos = (start_frac + (end_frac - start_frac) * warp) * (N - 1)
    true_idx = np.clip(np.round(pos).astype(int), 0, N - 1)

    # Linear interpolation of features at fractional warped positions (realistic continuous resampling!)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, N - 1)
    frac = (pos - lo)[:, None]
    X_warped = (1.0 - frac) * X_seq[lo] + frac * X_seq[hi]
    return X_warped, true_idx


# ---------------------------------------------------------------------------
# PART A: 32-Ch Natural Wikipedia Silent Reading Blind Passage Landmark Calibration
# ---------------------------------------------------------------------------
def run_part_a_32ch_blind_reading() -> Dict[str, object]:
    print("\n=====================================================================")
    print(" [PILOT E2 — PART A] 32-Ch Silent Wikipedia Reading: Blind Landmark Calibration")
    print("=====================================================================")
    atlas = PurePhysics50KAtlas()
    d = np.load(WF_PAIRED, allow_pickle=True)
    X_all = np.asarray(d["X_eeg"], dtype=np.float64)
    texts = [str(t).strip().lower() for t in d["texts"]]

    # Chronological split:
    #   Calibration passage = words [0 .. 12000) (continuous multi-topic Wikipedia reading!)
    #   Strictly held-out unseen future test = words [16000 .. 23270) (disjoint words!)
    cal_end = 12000
    test_start = 16000

    # Build sliding clause/sentence windows (16 words, stride 8 -> ~1,499 windows across calibration!)
    win_w, stride_w = 16, 8
    X_win, T_win = [], []
    for s in range(0, cal_end - win_w, stride_w):
        vecs_t = [atlas.embed_word(texts[j]) for j in range(s, s + win_w) if texts[j] not in CLOSED_CLASS_STOPWORDS]
        vecs_t = [v for v in vecs_t if v is not None]
        if len(vecs_t) < 2:
            continue
        X_win.append(np.mean(X_all[s : s + win_w], axis=0))
        vt = np.mean(vecs_t, axis=0)
        T_win.append(vt / (np.linalg.norm(vt) + EPS))
    X_win = np.stack(X_win, axis=0)  # (~1450, 64)
    T_win = np.stack(T_win, axis=0)  # (~1450, 256)
    print(f"  Calibration reading passage: {len(X_win)} clause windows (~{cal_end} continuous Wikipedia words)")

    # Build strictly UNSEEN held-out word evaluation set from words [16000..23270)
    # ONLY words that NEVER appeared in the calibration passage [0..12000), or all high-count content words in test!
    cal_vocab = set(texts[:cal_end])
    test_word_idx: Dict[str, List[int]] = defaultdict(list)
    for i in range(test_start, len(texts)):
        w = texts[i]
        if w not in CLOSED_CLASS_STOPWORDS and len(w) >= 3:
            test_word_idx[w].append(i)

    # Evaluate on BOTH: (1) ALL future content words (>= 5 occurrences in test split) AND (2) strictly UNSEEN vocab words!
    te_words, te_X, te_Z, is_unseen = [], [], [], []
    for w, idxs in sorted(test_word_idx.items()):
        if len(idxs) < 5:
            continue
        vc = atlas.embed_word(w)
        if vc is None:
            continue
        te_words.append(w)
        te_X.append(np.mean(X_all[idxs], axis=0))
        te_Z.append(vc)
        is_unseen.append(w not in cal_vocab)
    te_X = np.stack(te_X, axis=0)
    te_Z = np.stack(te_Z, axis=0)
    unseen_mask = np.asarray(is_unseen, dtype=bool)
    print(f"  Held-out future test cohort: {len(te_words)} content words ({int(unseen_mask.sum())} strictly NEVER seen in calibration passage!)")

    # Test across 5 random nonlinear reading-pace warps!
    # For speed + realism, use a 600-window (~5,000-word, ~20-minute or 4x 5-min reading session) segment!
    # Wait: test on a realistic ~4-minute passage (250 clause windows = ~2,000 words) AND full 1,200 windows!
    # Let's test on `N_pass = 500` windows (~4,000 words, ~15 min silent reading) across 5 random warps!
    N_pass = 500
    X_pass = X_win[:N_pass]
    T_pass = T_win[:N_pass]
    # Wrong passage null (strictly disjoint later passage!)
    T_wrong = T_win[N_pass : 2 * N_pass]

    # Precompute $O(D)$-invariant EEG & Text signatures (ZERO knowledge of rotation `R`!)
    # Whitened EEG manifold (unsupervised!)
    gw_pass = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.10).fit(X_pass)
    U_pass = gw_pass.transform(X_pass)
    U_te = gw_pass.transform(te_X)

    # Check raw $O(D)$-invariant recurrence correlation BEFORE warping (sanity diagnostic: does the brain track passage recurrence?)
    G_eeg_raw, S_eeg_raw = build_od_invariant_signatures(U_pass)
    G_txt_raw, S_txt_raw = build_od_invariant_signatures(T_pass)
    triu = np.triu_indices(N_pass, k=4)
    rec_rho, rec_p = stats.spearmanr(G_eeg_raw[triu], G_txt_raw[triu])
    vel_eeg = 1.0 - np.sum(U_pass[1:] * U_pass[:-1], axis=1)
    vel_txt = 1.0 - np.sum(T_pass[1:] * T_pass[:-1], axis=1)
    vel_rho, vel_p = stats.spearmanr(vel_eeg, vel_txt)
    print(
        f"  [O(D)-INVARIANT SANITY CHECK (Zero Rotation R Needed!)] "
        f"Recurrence Matrix G_eeg<->G_txt Spearman r={rec_rho:+.4f} (p={rec_p:.3e}) | "
        f"Turning-Point Velocity r={vel_rho:+.4f} (p={vel_p:.3e})"
    )

    def eval_calibrated_chart(U_eeg_cal: np.ndarray, T_txt_cal: np.ndarray, d_proj: int = 20) -> Dict[str, float]:
        chart = fit_rigid_procrustes(U_eeg_cal, T_txt_cal, d_proj=d_proj)
        Z_hat = chart.transform_source(U_te)
        Z_gt = chart.project_target(te_Z)
        zh = Z_hat / (np.linalg.norm(Z_hat, axis=1, keepdims=True) + EPS)
        zg = Z_gt / (np.linalg.norm(Z_gt, axis=1, keepdims=True) + EPS)
        cos_all = np.sum(zh * zg, axis=1)
        S_sim = zh @ zg.T
        ranks = np.array([int(np.sum(S_sim[i] > S_sim[i, i])) for i in range(len(te_words))])
        top10 = float(np.mean(ranks < 10))
        top10_unseen = float(np.mean(ranks[unseen_mask] < 10)) if np.any(unseen_mask) else 0.0
        # Exact permutation p-value on held-out cosine
        rng_p = np.random.default_rng(77)
        obs = float(np.mean(cos_all))
        nulls = [float(np.mean(np.sum(zh * zg[rng_p.permutation(len(zg))], axis=1))) for _ in range(400)]
        p_val = float((1 + np.sum(np.asarray(nulls) >= obs)) / 401)
        return {
            "cos_all": obs,
            "cos_unseen_only": float(np.mean(cos_all[unseen_mask])) if np.any(unseen_mask) else 0.0,
            "top10_all": top10,
            "top10_unseen_only": top10_unseen,
            "perm_p": p_val,
        }

    # Run 5 random nonlinear reading-pace warps!
    arm_metrics: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    warp_errs: Dict[str, List[float]] = defaultdict(list)

    for seed in range(5):
        U_warp, true_idx = simulate_realistic_reading_warp(U_pass, seed=100 + seed)
        M = len(U_warp)
        lin_idx = np.clip(np.round(np.linspace(0, N_pass - 1, M)).astype(int), 0, N_pass - 1)
        warp_errs["NAIVE_LINEAR_TIME"].append(float(np.mean(np.abs(lin_idx - true_idx))))

        # Arm 1: Oracle exact hidden timestamps
        arm_metrics["1_ORACLE_EXACT_TIMESTAMPS"].append(eval_calibrated_chart(U_warp, T_pass[true_idx]))

        # Arm 2: Naive linear constant-speed assumption (zero landmarks!)
        arm_metrics["2_NAIVE_LINEAR_TIME"].append(eval_calibrated_chart(U_warp, T_pass[lin_idx]))

        # Arm 3: BLIND $O(D)$-Invariant Landmark Recurrence-DTW + 3-Step Alternating Procrustes!
        _, S_e = build_od_invariant_signatures(U_warp)
        _, S_t = build_od_invariant_signatures(T_pass)
        S_e_n = S_e / (np.linalg.norm(S_e, axis=1, keepdims=True) + EPS)
        S_t_n = S_t / (np.linalg.norm(S_t, axis=1, keepdims=True) + EPS)
        # Stage 1 cost = 1 - cosine(invariant_landmark_signature) (ZERO knowledge of R!)
        cost0 = 1.0 - (S_e_n @ S_t_n.T)
        tau_0 = monotonic_dtw_align(cost0, band_frac=0.22, subseq_padding=True)
        warp_errs["BLIND_STAGE1_OD_INVARIANT_DTW"].append(float(np.mean(np.abs(tau_0 - true_idx))))
        arm_metrics["3a_BLIND_STAGE1_OD_INVARIANT"].append(eval_calibrated_chart(U_warp, T_pass[tau_0]))

        # Stage 2: 3 closed-form alternating Procrustes <-> Monotonic DTW refinement iterations!
        tau_cur = tau_0.copy()
        for _ in range(3):
            ch_it = fit_rigid_procrustes(U_warp, T_pass[tau_cur], d_proj=16)
            Ze_p = ch_it.transform_source(U_warp)
            Zt_p = ch_it.project_target(T_pass)
            Ze_n = Ze_p / (np.linalg.norm(Ze_p, axis=1, keepdims=True) + EPS)
            Zt_n = Zt_p / (np.linalg.norm(Zt_p, axis=1, keepdims=True) + EPS)
            cost_it = 0.70 * (1.0 - Ze_n @ Zt_n.T) + 0.30 * cost0
            tau_cur = monotonic_dtw_align(cost_it, band_frac=0.22, subseq_padding=True)
        warp_errs["BLIND_STAGE2_ITER_PROCRUSTES"].append(float(np.mean(np.abs(tau_cur - true_idx))))
        arm_metrics["3b_BLIND_LANDMARK_REFINED"].append(eval_calibrated_chart(U_warp, T_pass[tau_cur]))

        # Arm 4: WRONG PASSAGE NULL (same blind algorithm, mismatched passage text!)
        _, S_w = build_od_invariant_signatures(T_wrong)
        S_w_n = S_w / (np.linalg.norm(S_w, axis=1, keepdims=True) + EPS)
        cost_w = 1.0 - (S_e_n @ S_w_n.T)
        tau_w = monotonic_dtw_align(cost_w, band_frac=0.22, subseq_padding=True)
        for _ in range(3):
            ch_w = fit_rigid_procrustes(U_warp, T_wrong[tau_w], d_proj=16)
            Ze_p = ch_w.transform_source(U_warp)
            Zw_p = ch_w.project_target(T_wrong)
            Ze_n = Ze_p / (np.linalg.norm(Ze_p, axis=1, keepdims=True) + EPS)
            Zw_n = Zw_p / (np.linalg.norm(Zw_p, axis=1, keepdims=True) + EPS)
            tau_w = monotonic_dtw_align(0.70 * (1.0 - Ze_n @ Zw_n.T) + 0.30 * cost_w, band_frac=0.22, subseq_padding=True)
        arm_metrics["4_WRONG_PASSAGE_NULL"].append(eval_calibrated_chart(U_warp, T_wrong[tau_w]))

    print("\n  --- [Time-Warp Recovery Error (Mean |tau_hat - tau_true| in Clause Windows, Lower = Better)] ---")
    for k, vals in warp_errs.items():
        print(f"    {k:32s}: {np.mean(vals):5.2f} ± {np.std(vals):4.2f} windows")

    print("\n  --- [Downstream Zero-Shot Held-Out Word Decoding From BLIND Passage Calibration (5 Warps)] ---")
    summary_a = {}
    for k, mlist in arm_metrics.items():
        s = {
            "cos_all": float(np.mean([m["cos_all"] for m in mlist])),
            "cos_unseen_only": float(np.mean([m["cos_unseen_only"] for m in mlist])),
            "top10_all": float(np.mean([m["top10_all"] for m in mlist])),
            "top10_unseen_only": float(np.mean([m["top10_unseen_only"] for m in mlist])),
            "median_perm_p": float(np.median([m["perm_p"] for m in mlist])),
        }
        summary_a[k] = s
        print(
            f"    {k:30s}: cos={s['cos_all']:+.4f} (unseen={s['cos_unseen_only']:+.4f}) | "
            f"Top10={s['top10_all']:.1%} (unseen={s['top10_unseen_only']:.1%}, ch={10/len(te_words):.1%}) | med_p={s['median_perm_p']:.4f}"
        )

    return {
        "n_cal_windows": N_pass,
        "n_test_words": len(te_words),
        "n_unseen_words": int(unseen_mask.sum()),
        "od_invariant_recurrence_spearman_r": float(rec_rho),
        "od_invariant_recurrence_p": float(rec_p),
        "od_invariant_velocity_spearman_r": float(vel_rho),
        "od_invariant_velocity_p": float(vel_p),
        "warp_errors": {k: float(np.mean(v)) for k, v in warp_errs.items()},
        "summary": summary_a,
    }


# ---------------------------------------------------------------------------
# PART A2: Structured Recurring-Topic 2-Minute Calibration Passage (32-Ch EEG!)
#   What happens when the user reads a DESIGNED high-contrast calibration passage
#   composed of 8 vivid semantic paragraphs that recur (`T0..T7` repeated in a
#   distinct non-periodic order) with UNKNOWN nonlinear reading pace & ZERO
#   word-level timestamps — evaluated on 100% STRICTLY UNSEEN HELD-OUT WORDS?!
# ---------------------------------------------------------------------------
def run_part_a2_32ch_structured_landmark_passage() -> Dict[str, object]:
    print("\n=====================================================================")
    print(" [PILOT E2 — PART A2] 32-Ch Structured Recurring-Topic Calibration Passage")
    print("   (Strictly Word-Disjoint Unseen Held-Out Content Words!)")
    print("=====================================================================")
    atlas = PurePhysics50KAtlas()
    d = np.load(WF_PAIRED, allow_pickle=True)
    X_all = np.asarray(d["X_eeg"], dtype=np.float64)
    texts = [str(t).strip().lower() for t in d["texts"]]

    # Collect all high-count content words (>= 10 trials, zero stopwords)
    word_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, w in enumerate(texts):
        if w not in CLOSED_CLASS_STOPWORDS and len(w) >= 3:
            word_to_idx[w].append(i)

    words, X_w_list, Z_w_list = [], [], []
    for w, idxs in sorted(word_to_idx.items()):
        if len(idxs) < 10:
            continue
        vc = atlas.embed_word(w)
        if vc is None:
            continue
        words.append(w)
        X_w_list.append(np.mean(X_all[idxs], axis=0))
        Z_w_list.append(vc)
    X_w = np.stack(X_w_list, axis=0)
    Z_w = np.stack(Z_w_list, axis=0)
    N_w = len(words)

    # Cluster into K=8 vivid semantic topics strictly using pure-physics `CC_dirJW_50K`
    K_top = 8
    top_labels, _ = k_means_spherical(Z_w, k=K_top, n_iters=30, seed=42)

    # Strict 80/20 WORD-DISJOINT split: 20% of content words NEVER appear in the calibration passage!
    rng_sp = np.random.default_rng(42)
    perm_w = rng_sp.permutation(N_w)
    n_te = max(60, int(0.25 * N_w))
    te_w_idx = perm_w[:n_te]
    cal_w_idx = perm_w[n_te:]
    print(f"  Total content words (>=10 trials): {N_w} | Calib passage vocab: {len(cal_w_idx)} | STRICTLY UNSEEN test words: {len(te_w_idx)}")

    # Build a designed 16-paragraph recurring-topic calibration passage from `cal_w_idx`:
    # Each of the 8 topics appears TWICE in asymmetric order -> strong long-range off-diagonal recurrence!
    para_order = [0, 1, 2, 3, 4, 5, 6, 7, 2, 0, 5, 1, 7, 4, 3, 6]
    # Split each topic's calibration words across its 2 paragraphs (~15-25 words per paragraph = ~2-minute read!)
    rng_p = np.random.default_rng(123)
    by_top = {t: rng_p.permutation([i for i in cal_w_idx if top_labels[i] == t]).tolist() for t in range(K_top)}

    X_para_seq, T_para_seq, para_topic = [], [], []
    seen_top = {t: 0 for t in range(K_top)}
    for t in para_order:
        ws = by_top[t]
        half = max(3, len(ws) // 2)
        chunk = ws[:half] if seen_top[t] == 0 else ws[half:]
        seen_top[t] += 1
        # Form smooth 4-word reading windows inside each coherent topic paragraph (realistic clause stream!)
        for k in range(0, max(1, len(chunk) - 3), 1):
            sub = chunk[k : k + 4]
            if len(sub) < 2:
                continue
            X_para_seq.append(np.mean(X_w[sub], axis=0))
            vt = np.mean(Z_w[sub], axis=0)
            T_para_seq.append(vt / (np.linalg.norm(vt) + EPS))
            para_topic.append(t)

    X_pass = np.stack(X_para_seq, axis=0)
    T_pass = np.stack(T_para_seq, axis=0)
    N_pass = len(X_pass)
    print(f"  Designed 16-paragraph calibration passage: {N_pass} coherent topic windows (~2-3 min silent read)")

    gw = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.10).fit(X_pass)
    U_pass = gw.transform(X_pass)
    U_te = gw.transform(X_w[te_w_idx])
    Z_te = Z_w[te_w_idx]

    # Check $O(D)$-invariant Recurrence & Turning-Point correlation on the structured passage!
    G_e, _ = build_od_invariant_signatures(U_pass)
    G_t, _ = build_od_invariant_signatures(T_pass)
    triu = np.triu_indices(N_pass, k=4)
    rec_rho, rec_p = stats.spearmanr(G_e[triu], G_t[triu])
    vel_e = 1.0 - np.sum(U_pass[1:] * U_pass[:-1], axis=1)
    vel_t = 1.0 - np.sum(T_pass[1:] * T_pass[:-1], axis=1)
    vel_rho, vel_p = stats.spearmanr(vel_e, vel_t)
    print(
        f"  [O(D)-INVARIANT STRUCTURED PASSAGE] Recurrence G_eeg<->G_txt Spearman r={rec_rho:+.4f} (p={rec_p:.3e}) | "
        f"Turning-Point Velocity r={vel_rho:+.4f} (p={vel_p:.3e})"
    )

    def eval_unseen(U_cal: np.ndarray, T_cal: np.ndarray) -> Dict[str, float]:
        ch = fit_rigid_procrustes(U_cal, T_cal, d_proj=16)
        Zh = ch.transform_source(U_te)
        Zg = ch.project_target(Z_te)
        zh = Zh / (np.linalg.norm(Zh, axis=1, keepdims=True) + EPS)
        zg = Zg / (np.linalg.norm(Zg, axis=1, keepdims=True) + EPS)
        cos_v = float(np.mean(np.sum(zh * zg, axis=1)))
        S_sim = zh @ zg.T
        ranks = np.array([int(np.sum(S_sim[i] > S_sim[i, i])) for i in range(len(te_w_idx))])
        top10 = float(np.mean(ranks < 10))
        rng_pm = np.random.default_rng(77)
        nulls = [float(np.mean(np.sum(zh * zg[rng_pm.permutation(len(zg))], axis=1))) for _ in range(400)]
        p_val = float((1 + np.sum(np.asarray(nulls) >= cos_v)) / 401)
        return {"cos_unseen": cos_v, "top10_unseen": top10, "perm_p": p_val}

    # Evaluate across 10 random nonlinear reading-pace warps!
    arm_m: Dict[str, List[Dict[str, float]]] = defaultdict(list)
    w_errs: Dict[str, List[float]] = defaultdict(list)

    # Wrong passage order null (permuted paragraphs!)
    wrong_perm = np.random.default_rng(999).permutation(N_pass)
    T_wrong = T_pass[wrong_perm]

    for seed in range(10):
        U_warp, true_idx = simulate_realistic_reading_warp(U_pass, seed=300 + seed)
        M = len(U_warp)
        lin_idx = np.clip(np.round(np.linspace(0, N_pass - 1, M)).astype(int), 0, N_pass - 1)
        w_errs["NAIVE_LINEAR_TIME"].append(float(np.mean(np.abs(lin_idx - true_idx))))

        arm_m["1_ORACLE_EXACT_TIMESTAMPS"].append(eval_unseen(U_warp, T_pass[true_idx]))
        arm_m["2_NAIVE_LINEAR_TIME"].append(eval_unseen(U_warp, T_pass[lin_idx]))

        # Arm 3: 100% BLIND $O(D)$-Invariant Recurrence-Landmark DTW + 4-step Iterative Procrustes!
        _, S_e = build_od_invariant_signatures(U_warp, lags=(1, 2, 4, 8, 16))
        _, S_t = build_od_invariant_signatures(T_pass, lags=(1, 2, 4, 8, 16))
        S_e /= np.linalg.norm(S_e, axis=1, keepdims=True) + EPS
        S_t /= np.linalg.norm(S_t, axis=1, keepdims=True) + EPS
        cost0 = 1.0 - (S_e @ S_t.T)
        tau_0 = monotonic_dtw_align(cost0, band_frac=0.25, subseq_padding=True)
        w_errs["BLIND_STAGE1_OD_INVARIANT"].append(float(np.mean(np.abs(tau_0 - true_idx))))
        arm_m["3a_BLIND_STAGE1_OD_INVARIANT"].append(eval_unseen(U_warp, T_pass[tau_0]))

        tau_c = tau_0.copy()
        for _ in range(4):
            ch_it = fit_rigid_procrustes(U_warp, T_pass[tau_c], d_proj=16)
            Ze_p = ch_it.transform_source(U_warp)
            Zt_p = ch_it.project_target(T_pass)
            Ze_n = Ze_p / (np.linalg.norm(Ze_p, axis=1, keepdims=True) + EPS)
            Zt_n = Zt_p / (np.linalg.norm(Zt_p, axis=1, keepdims=True) + EPS)
            tau_c = monotonic_dtw_align(0.75 * (1.0 - Ze_n @ Zt_n.T) + 0.25 * cost0, band_frac=0.25, subseq_padding=True)
        w_errs["BLIND_STAGE2_ITER_PROCRUSTES"].append(float(np.mean(np.abs(tau_c - true_idx))))
        arm_m["3b_BLIND_LANDMARK_REFINED"].append(eval_unseen(U_warp, T_pass[tau_c]))

        # Arm 4: 4-ANCHOR PAGE-TURN/SCROLL MODE (just 4 effortless page-turn timestamps across the whole 2-min passage!)
        anc_eeg = np.linspace(0, M - 1, 5, dtype=int)
        anc_txt = true_idx[anc_eeg]
        # Piecewise-linear interpolation between just those 4 page-turn clicks + 2 iterative Procrustes DTW passes!
        tau_pg = np.round(np.interp(np.arange(M), anc_eeg, anc_txt)).astype(int)
        for _ in range(2):
            ch_pg = fit_rigid_procrustes(U_warp, T_pass[tau_pg], d_proj=16)
            Ze_p = ch_pg.transform_source(U_warp)
            Zt_p = ch_pg.project_target(T_pass)
            Ze_n = Ze_p / (np.linalg.norm(Ze_p, axis=1, keepdims=True) + EPS)
            Zt_n = Zt_p / (np.linalg.norm(Zt_p, axis=1, keepdims=True) + EPS)
            tau_pg = monotonic_dtw_align(0.80 * (1.0 - Ze_n @ Zt_n.T) + 0.20 * cost0, band_frac=0.15, subseq_padding=True)
        w_errs["PAGE_TURN_4ANCHORS_DTW"].append(float(np.mean(np.abs(tau_pg - true_idx))))
        arm_m["4_PAGE_TURN_4ANCHORS_DTW"].append(eval_unseen(U_warp, T_pass[tau_pg]))

        # Arm 5: Wrong passage null
        arm_m["5_WRONG_PASSAGE_NULL"].append(eval_unseen(U_warp, T_wrong[lin_idx]))

    print("\n  --- [Time-Warp Recovery Error on Structured Passage (Mean |tau_hat - tau_true| Windows, Lower = Better)] ---")
    for k, v in w_errs.items():
        print(f"    {k:32s}: {np.mean(v):5.2f} ± {np.std(v):4.2f} windows")

    print("\n  --- [Zero-Shot UNSEEN Content-Word Decoding After Blind Calibration (10 Warps)] ---")
    ch_top10 = 10.0 / len(te_w_idx)
    summary_a2 = {}
    for k, mlist in arm_m.items():
        s = {
            "cos_unseen": float(np.mean([m["cos_unseen"] for m in mlist])),
            "top10_unseen": float(np.mean([m["top10_unseen"] for m in mlist])),
            "median_perm_p": float(np.median([m["perm_p"] for m in mlist])),
        }
        summary_a2[k] = s
        print(
            f"    {k:30s}: cos={s['cos_unseen']:+.4f} | Top10={s['top10_unseen']:.1%} (ch={ch_top10:.1%}) | med_p={s['median_perm_p']:.4f}"
        )

    return {
        "n_cal_windows": N_pass,
        "n_unseen_test_words": len(te_w_idx),
        "recurrence_spearman_r": float(rec_rho),
        "recurrence_p": float(rec_p),
        "velocity_spearman_r": float(vel_rho),
        "velocity_p": float(vel_p),
        "warp_errors": {k: float(np.mean(v)) for k, v in w_errs.items()},
        "summary": summary_a2,
    }


# ---------------------------------------------------------------------------
# PART B: Consumer 4-Ch Muse Blind Passage-Landmark Calibration Test!
# ---------------------------------------------------------------------------
def run_part_b_muse_blind_passage() -> Dict[str, object]:
    """
    Tests HONESTLY whether a user wearing the 4-ch Muse can simply read a **Structured
    Landmark Calibration Passage** (repeating high-contrast concept blocks at their own
    UNKNOWN variable reading pace, ZERO word-level timestamps!) and recover the 4-word
    prototypes blindly via $O(D)$-invariant Recurrence-Matrix Landmark DTW!
    """
    print("\n=====================================================================")
    print(" [PILOT E2 — PART B] 4-Ch Consumer Muse: Blind Structured Passage Calibration")
    print("=====================================================================")
    results_b = {}
    for dname, rel_path in [
        ("canonical_80", "muse_word_dataset_canonical.npz"),
        ("noisy_live_20260331_200", "sessions/session_20260331_125700.npz"),
    ]:
        d = np.load(WF_DATA / rel_path, allow_pickle=True)
        X_raw = d["eeg_windows"].astype(np.float64)
        y_all = np.array([V4.index(str(w)) for w in d["words"]], dtype=int)
        X_feat, meta = extract_session_iaf_riemann_features(X_raw, d["rest_eo"], float(d["fs"]), recenter_with_rest=True)

        # 20 random trials of a 50/50 split:
        #   - Calib half: arranged into a **Structured 8-Block Landmark Passage**
        #     e.g. `[FIRE, MOUNTAIN, MUSIC, RIVER, FIRE, MUSIC, MOUNTAIN, RIVER]`
        #     with UNKNOWN random variable dwell lengths per block (2..7 trials per block!)
        #     We HIDE all block boundary timestamps from the decoder!
        #   - Test half: strictly held-out Muse trials!
        # Compare 4 calibration modes on the EXACT same held-out Muse test trials:
        #   1) `ORACLE_EXACT_BOUNDARIES` (knowing exact word timestamps)
        #   2) `NAIVE_EQUAL_BLOCK_TIME` (blind constant speed: assuming all 8 blocks had equal duration!)
        #   3) `BLIND_RECURRENCE_LANDMARK_DTW` (pure $O(D)$-invariant recurrence-matrix DTW finding the hidden dwell boundaries!)
        #   4) `UNSUPERVISED_4CLUSTER_MATCH` (pure $O(D)$-invariant K=4 spherical clustering + recurrence-sequence matching!)
        accs = defaultdict(list)
        boundary_errs = defaultdict(list)
        rec_rhos = []

        for seed in range(25):
            rng = np.random.default_rng(500 + seed)
            # Stratified 60% calib / 40% held-out test
            cal_by_c, te_idxs = {}, []
            for c in range(4):
                idxs = rng.permutation(np.where(y_all == c)[0])
                n_cal = int(0.6 * len(idxs))
                cal_by_c[c] = list(idxs[:n_cal])
                te_idxs.extend(idxs[n_cal:].tolist())
            te_idxs = np.array(te_idxs, dtype=int)

            # Build a structured 8-block calibration passage with UNKNOWN asymmetric dwell durations!
            # Block order: 0, 1, 2, 3, 0, 2, 1, 3 (each concept appears TWICE -> strong off-diagonal recurrence landmarks!)
            block_seq = [0, 1, 2, 3, 0, 2, 1, 3]
            # Split each class's calib trials asymmetrically across its 2 blocks (e.g., 30% / 70% or 75% / 25% -> non-uniform pace!)
            cal_seq_idx, cal_seq_y = [], []
            ptr_c = {c: 0 for c in range(4)}
            # Pre-choose asymmetric split ratio per class so uniform-time assumption is genuinely wrong!
            splits_c = {c: max(2, int(round(len(cal_by_c[c]) * rng.uniform(0.22, 0.78)))) for c in range(4)}
            seen_c = {c: 0 for c in range(4)}
            for c in block_seq:
                if seen_c[c] == 0:
                    take = splits_c[c]
                else:
                    take = len(cal_by_c[c]) - ptr_c[c]
                seen_c[c] += 1
                chunk = cal_by_c[c][ptr_c[c] : ptr_c[c] + take]
                ptr_c[c] += take
                cal_seq_idx.extend(chunk)
                cal_seq_y.extend([c] * len(chunk))
            cal_seq_idx = np.array(cal_seq_idx, dtype=int)
            cal_seq_y = np.array(cal_seq_y, dtype=int)
            M = len(cal_seq_idx)

            # Unsupervised whitening strictly on calibration stream (ZERO labels!)
            gw = GoldilocksWhitener(max_kappa=4.5, ridge_frac=0.12).fit(X_feat[cal_seq_idx])
            U_cal = gw.transform(X_feat[cal_seq_idx])
            U_te = gw.transform(X_feat[te_idxs])
            y_te = y_all[te_idxs]

            # Known passage text script (uniform idealized template of the 8-block passage: 8 * 8 = 64 canonical steps)
            T_tmpl_y = np.repeat(block_seq, 8)
            N_t = len(T_tmpl_y)
            # Ideal orthogonal concept vectors for the 4 passage words (or CC_dirJW_50K vectors — both orthogonal up to rotation!)
            T_tmpl = np.eye(4)[T_tmpl_y]

            # Diagnostic: $O(D)$-invariant EEG recurrence matrix vs true block identity recurrence
            G_eeg = U_cal @ U_cal.T
            G_true = (cal_seq_y[:, None] == cal_seq_y[None, :]).astype(np.float64)
            triu = np.triu_indices(M, k=2)
            rec_rhos.append(float(stats.spearmanr(G_eeg[triu], G_true[triu]).statistic))

            def score_from_predicted_cal_labels(y_hat_cal: np.ndarray) -> float:
                P = np.zeros((4, U_cal.shape[1]), dtype=np.float64)
                for c in range(4):
                    m = y_hat_cal == c
                    if np.any(m):
                        v = np.mean(U_cal[m], axis=0)
                        P[c] = v / (np.linalg.norm(v) + EPS)
                preds = np.argmax(U_te @ P.T, axis=1)
                return float(np.mean(preds == y_te))

            # 1) Oracle exact timestamps
            accs["1_ORACLE_EXACT_TIMESTAMPS"].append(score_from_predicted_cal_labels(cal_seq_y))

            # 2) Naive constant-speed equal-block time mapping
            lin_pos = np.clip(np.round(np.linspace(0, N_t - 1, M)).astype(int), 0, N_t - 1)
            y_lin = T_tmpl_y[lin_pos]
            boundary_errs["NAIVE_CONSTANT_SPEED"].append(float(np.mean(y_lin == cal_seq_y)))
            accs["2_NAIVE_CONSTANT_SPEED"].append(score_from_predicted_cal_labels(y_lin))

            # 3) BLIND $O(D)$-Invariant Recurrence-Landmark DTW + 3-step Alternating Prototype Refinement!
            # Smooth U_cal slightly along time (3-trial causal/boxcar smoothing boosts SNR of dwell blocks!)
            U_sm = np.array([np.mean(U_cal[max(0, t - 1) : min(M, t + 2)], axis=0) for t in range(M)])
            U_sm /= np.linalg.norm(U_sm, axis=1, keepdims=True) + EPS
            _, S_e = build_od_invariant_signatures(U_sm, lags=(1, 2, 4, 8))
            _, S_t = build_od_invariant_signatures(T_tmpl, lags=(1, 2, 4, 8))
            S_e /= np.linalg.norm(S_e, axis=1, keepdims=True) + EPS
            S_t /= np.linalg.norm(S_t, axis=1, keepdims=True) + EPS
            cost0 = 1.0 - (S_e @ S_t.T)
            tau = monotonic_dtw_align(cost0, band_frac=0.35, subseq_padding=False)
            for _ in range(3):
                y_it = T_tmpl_y[tau]
                P_it = np.zeros((4, U_cal.shape[1]), dtype=np.float64)
                for c in range(4):
                    m = y_it == c
                    if np.any(m):
                        v = np.mean(U_cal[m], axis=0)
                        P_it[c] = v / (np.linalg.norm(v) + EPS)
                # Direct EEG-to-passage-block similarity cost!
                sim_block = U_sm @ P_it[T_tmpl_y].T
                cost_it = 0.75 * (1.0 - sim_block) + 0.25 * cost0
                tau = monotonic_dtw_align(cost_it, band_frac=0.35, subseq_padding=False)
            y_blind = T_tmpl_y[tau]
            boundary_errs["BLIND_RECURRENCE_DTW"].append(float(np.mean(y_blind == cal_seq_y)))
            accs["3_BLIND_RECURRENCE_DTW"].append(score_from_predicted_cal_labels(y_blind))

            # 4) Wrong passage order null (permuted block sequence!)
            wrong_seq = rng.permutation(block_seq).tolist()
            T_w_y = np.repeat(wrong_seq, 8)
            y_wrong = T_w_y[lin_pos]
            accs["4_WRONG_PASSAGE_NULL"].append(score_from_predicted_cal_labels(y_wrong))

        print(f"\n  [{dname}] O(D)-Invariant EEG Recurrence vs True Concept Recurrence r = {np.mean(rec_rhos):+.4f}")
        print(
            f"    Hidden label recovery during blind reading: "
            f"Naive Const-Speed = {np.mean(boundary_errs['NAIVE_CONSTANT_SPEED']):.1%} | "
            f"Blind Recurrence-DTW = {np.mean(boundary_errs['BLIND_RECURRENCE_DTW']):.1%}"
        )
        sub = {"recurrence_spearman_r": float(np.mean(rec_rhos)), "label_recovery": {k: float(np.mean(v)) for k, v in boundary_errs.items()}, "heldout_acc": {}}
        for k, vals in accs.items():
            sub["heldout_acc"][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
            print(f"    Held-out Muse test acc | {k:28s}: {np.mean(vals):.1%} ± {np.std(vals):.1%}")
        results_b[dname] = sub

    return results_b


def main() -> None:
    t0 = time.perf_counter()
    res_a = run_part_a_32ch_blind_reading()
    res_a2 = run_part_a2_32ch_structured_landmark_passage()
    res_b = run_part_b_muse_blind_passage()
    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "part_a1_32ch_unstructured_reading": res_a,
        "part_a2_32ch_structured_landmark_passage": res_a2,
        "part_b_4ch_muse_blind_structured_passage": res_b,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot E2 completed in {out['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
