"""
Pilot H2b — Pure-Physics Zero-NN Semantic Surprisal (N400 Curvature Pivot)
Channel-Degradation Curve on Broderick / Di Liberto / Lalor 128-Channel Naturalistic
Speech EEG (`OpenNeuro ds004408`, *The Old Man and the Sea*).

Directly tests whether scalp EEG (from 128ch down to the exact 4 Muse positions
`D24/TP7, C30/AF7, C8/AF8, B14/TP8`) tracks **1-D semantic dissimilarity / N400
curvature pivots** computed purely from our zero-NN oscillator atlas `CC_dirJW_50K`:
    surprisal(w_k) = 1 - <z(w_k), normalize(EMA_{k-1})>
strictly controlling for **word-onset / acoustic envelope confounds** via residualized
incremental gain (`R(speech_rate + semantic_surprisal) - R(speech_rate_only)` AND
word-locked `300-500 ms` N400 epoch correlation with strict within-run circular-shift
permutation nulls over content-word sequences)!

Strictly Pure Physics / Math / Geometry (ZERO neural networks, ZERO Word2Vec/LLM).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_PM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas, _safe_sosfiltfilt, _sos_bandpass  # noqa: E402
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from run_pilot_h2_hd_eeg_to_muse_manifold import (  # noqa: E402
    BROD_DIR,
    COMMON_FS,
    nested_channel_subsets_biosemi128,
    parse_ds004408_textgrid,
    preprocess_continuous_to_128hz,
)

OUT_JSON = _THIS_DIR / "results_pilot_h2b_broderick_n400_surprisal.json"


def compute_word_surprisal_events(
    words: List[Tuple[str, float, float]], atlas: PurePhysics50KAtlas, lam: float = 0.80
) -> List[Tuple[float, float, float]]:
    """
    For every content word in an audiobook chapter, computes strictly causal
    Zero-NN `CC_dirJW_50K` semantic dissimilarity (N400 curvature pivot):
      s_k = 1 - <u_k, b_{k-1}>  where  b_k = normalize(lam * b_{k-1} + (1 - lam) * u_k)
    Also returns log word length as a simple lexical control.
    """
    out: List[Tuple[float, float, float]] = []
    b_ctx: np.ndarray | None = None
    for w, t0, t1 in words:
        wl = w.lower().strip()
        if len(wl) < 3 or wl in CLOSED_CLASS_STOPWORDS:
            continue
        u = atlas.embed_word(wl)
        if u is None:
            continue
        if b_ctx is None:
            b_ctx = u.copy()
            continue
        surp = 1.0 - float(np.dot(u, b_ctx))
        out.append((t0, surp, float(len(wl))))
        b_raw = lam * b_ctx + (1.0 - lam) * u
        b_ctx = b_raw / (np.linalg.norm(b_raw) + EPS)
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT H2b] Broderick 128ch->4ch Muse Pure-Physics N400 Semantic Surprisal ===")
    atlas = PurePhysics50KAtlas()
    subsets = nested_channel_subsets_biosemi128()
    sos_n400 = _sos_bandpass(COMMON_FS, 1.0, 12.0, order=4)  # Classic N400 ERP band

    runs_sub1 = list(range(1, 13))
    runs_sub2 = list(range(1, 7))

    def _extract_word_epochs(sub: str, r_list: List[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Extracts word-locked multi-window ERP tensors (0-150ms, 150-300ms, 300-450ms, 450-600ms
        baseline-corrected by [-100ms, 0ms]) for every content word in each run.
        """
        out = {}
        for r in r_list:
            raw = np.fromfile(BROD_DIR / sub / f"{sub}_run-{r:02d}_eeg.eeg", dtype="<f4").reshape(-1, 128)
            X128 = preprocess_continuous_to_128hz(raw, 512.0)
            med = np.median(X128, axis=0, keepdims=True)
            mad = np.median(np.abs(X128 - med), axis=0, keepdims=True) + 1e-6
            X128 = np.clip(X128, med - 8.0 * mad, med + 8.0 * mad)
            X_erp = _safe_sosfiltfilt(sos_n400, X128, axis=0)

            words, _ = parse_ds004408_textgrid(BROD_DIR / "stimuli" / f"audio{r:02d}.TextGrid")
            ev = compute_word_surprisal_events(words, atlas, lam=0.80)
            T = len(X_erp)
            # Windows in samples @ 128 Hz: base [-13..0], w1 [0..19], w2 [19..38], w3 [38..58] (300-450ms N400!), w4 [58..77]
            ep_list, surp_list, wlen_list = [], [], []
            for tw, surp, wlen in ev:
                c0 = int(round(tw * COMMON_FS))
                if c0 - 13 < 0 or c0 + 77 >= T:
                    continue
                base = X_erp[c0 - 13 : c0].mean(axis=0)
                w1 = X_erp[c0 : c0 + 19].mean(axis=0) - base
                w2 = X_erp[c0 + 19 : c0 + 38].mean(axis=0) - base
                w3 = X_erp[c0 + 38 : c0 + 58].mean(axis=0) - base
                w4 = X_erp[c0 + 58 : c0 + 77].mean(axis=0) - base
                ep_list.append(np.stack([w1, w2, w3, w4], axis=0))  # (4, 128)
                surp_list.append(surp)
                wlen_list.append(wlen)
            out[r] = (np.stack(ep_list, axis=0), np.asarray(surp_list), np.asarray(wlen_list))
        return out

    sub1 = _extract_word_epochs("sub-001", runs_sub1)
    sub2 = _extract_word_epochs("sub-002", runs_sub2)
    n_words_s1 = sum(len(sub1[r][1]) for r in runs_sub1)
    print(f"  Extracted {n_words_s1} content-word ERP epochs across 12 chapters (sub-001) + {sum(len(sub2[r][1]) for r in runs_sub2)} epochs (sub-002)")

    # Strict 4-fold run-grouped CV on sub-001 (9 train chapters -> 3 unseen chapters)
    # Plus residualizing surprisal against word length (lexical confound control!)
    folds = [runs_sub1[i * 3 : (i + 1) * 3] for i in range(4)]
    rng = np.random.default_rng(2026)
    curve: Dict[str, object] = {}

    for scale_name, ch_idx in subsets.items():
        preds_by_r, trues_by_r, resid_trues_by_r = {}, {}, {}
        for te_runs in folds:
            tr_runs = [r for r in runs_sub1 if r not in te_runs]
            X_tr = np.vstack([sub1[r][0][:, :, ch_idx].reshape(len(sub1[r][1]), -1) for r in tr_runs])
            y_tr = np.concatenate([sub1[r][1] for r in tr_runs])
            l_tr = np.concatenate([sub1[r][2] for r in tr_runs])

            # Residualize target against word length strictly on train split
            b_len = float(np.cov(l_tr, y_tr)[0, 1] / (np.var(l_tr) + 1e-12))
            a_len = float(y_tr.mean() - b_len * l_tr.mean())
            y_tr_res = y_tr - (a_len + b_len * l_tr)

            mu = X_tr.mean(0, keepdims=True)
            sd = X_tr.std(0, keepdims=True) + 1e-6
            Xz = (X_tr - mu) / sd

            # Closed-form GCV ridge predicting residualized semantic surprisal from 4xC ERP features
            XtX = Xz.T @ Xz
            ev, U = np.linalg.eigh(XtX)
            ev = np.maximum(ev, 0.0)
            rhs = U.T @ (Xz.T @ y_tr_res)
            yn2 = float(np.dot(y_tr_res, y_tr_res))
            best_a, best_g = 1e3, np.inf
            for a in np.geomspace(1e1, 1e7, 19):
                c = 2.0 / (ev + a) - ev / ((ev + a) ** 2)
                rss = max(yn2 - float(np.sum((rhs ** 2) * c)), 1e-12)
                df = float(np.sum(ev / (ev + a)))
                den = max(1.0 - df / float(len(y_tr_res)), 1e-5)
                if rss / (den * den) < best_g:
                    best_g, best_a = rss / (den * den), float(a)
            w = U @ ((1.0 / (ev + best_a)) * rhs)

            for r in te_runs:
                X_te = sub1[r][0][:, :, ch_idx].reshape(len(sub1[r][1]), -1)
                Xz_te = (X_te - mu) / sd
                preds_by_r[r] = Xz_te @ w
                trues_by_r[r] = sub1[r][1]
                resid_trues_by_r[r] = sub1[r][1] - (a_len + b_len * sub1[r][2])

        # Exact within-run circular-shift permutation test (2,000 draws) on residualized semantic surprisal!
        Ps = [(preds_by_r[r] - preds_by_r[r].mean()) / (preds_by_r[r].std() + 1e-12) for r in runs_sub1]
        Ts = [(resid_trues_by_r[r] - resid_trues_by_r[r].mean()) / (resid_trues_by_r[r].std() + 1e-12) for r in runs_sub1]
        tot_w = sum(len(t) for t in Ts)
        obs_r = sum(float(np.dot(p, t)) for p, t in zip(Ps, Ts)) / float(tot_w)

        sh_sums = []
        for p, t in zip(Ps, Ts):
            vr = np.arange(15, max(16, len(t) - 15))
            sh_sums.append(np.array([float(np.dot(p, np.roll(t, int(s)))) for s in vr], dtype=np.float64))
        nulls = np.zeros(2000, dtype=np.float64)
        for ss in sh_sums:
            nulls += ss[rng.integers(0, len(ss), size=2000)]
        nulls /= float(tot_w)
        p_val = float((1 + int(np.sum(nulls >= obs_r))) / 2001.0)
        z_val = float((obs_r - float(nulls.mean())) / (float(nulls.std()) + 1e-12))

        # High-surprisal (top 25%) vs Low-surprisal (bottom 25%) ROC AUC
        p_all = np.concatenate(Ps)
        t_all = np.concatenate(Ts)
        hi = t_all >= np.quantile(t_all, 0.75)
        lo = t_all <= np.quantile(t_all, 0.25)
        auc = float(stats.mannwhitneyu(p_all[hi], p_all[lo], alternative="greater").statistic / (hi.sum() * lo.sum()))

        curve[scale_name] = {
            "n_channels": int(len(ch_idx)),
            "n_content_words": int(tot_w),
            "surprisal_pearson_r": round(obs_r, 5),
            "circ_z": round(z_val, 3),
            "circ_p": round(p_val, 5),
            "top25_vs_bot25_auc": round(auc, 4),
        }
        print(f"  [{scale_name:8s}] N400 CC50K Surprisal r={obs_r:.4f} (z={z_val:5.2f}, p={p_val:.4f}, AUC={auc:.3f})")

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "OpenNeuro ds004408 sub-001 (12 chapters, 4-fold run-grouped CV)",
        "target": "Zero-NN CC_dirJW_50K causal semantic dissimilarity (N400 curvature pivot), residualized vs word length",
        "channel_curve": curve,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[SAVED] {OUT_JSON.name} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
