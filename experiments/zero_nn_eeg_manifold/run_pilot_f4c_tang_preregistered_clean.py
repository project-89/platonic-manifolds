"""
Pilot F4c — Pre-Registered Zero-Leakage Pure-Physics Tang ds003020 Scaling & Readout Benchmark (v2 Audited).

Closes EVERY Opus 5.5 and Fresh Neon P0/P1 finding on Pilot F4/F4b:
  1. Train-only `trim_start_tr` calibration: Sweeps `trim_start_tr in {0, 3, 5, 8, 10, 15}` STRICTLY
     inside the 24 non-test training stories (20 train -> 4 internal val) before touching TEST_STORIES.
  2. Strict zero-test-peeking segment centering: Subtracts ONLY train-only `y_mu_train` from both
     segment predictions and ground truth (ZERO test-story batch mean `P.mean` / `G.mean`!).
  3. Zero boundary-straddling segments: Slices non-overlapping 10-TR (20s) segments strictly WITHIN
     each individual test story before pooling across all 4 unseen test stories.
  4. Exact within-story circular shifts:
       - Per-story: exhaustive enumeration over all valid shifts `s in [min_shift, T_s - min_shift]`
         with explicit `n_valid_shifts` and `p_floor` logged.
       - Pooled: `5,000` independent within-story shift tuples `(s_1, s_2, s_3, s_4)` (ZERO cross-story
         wrap-around, `p_floor = 1/5001 = 0.0002`).
  5. Widened GCV alpha grids (`1e2 .. 1e7` primal, `1e3 .. 1e8` dual; 25 log-spaced points) with explicit `gcv_interior_minimum`
     check verifying the selected ridge penalty is strictly interior (not pinned at upper bound!).
  6. Single declared pre-registered primary arm (`spectral_ridge_24st`), with `svd_procrustes` and
     `fullvox_8000_dual_ridge` clearly tagged as declared secondary arms.
  7. Reproducible train-only `GoldilocksWhitener(max_kappa=6.0)` concept readout with objective
     hubness diagnostics (unique word coverage & entropy) and non-ground-truth-cherry-picked segment
     samples persisted verbatim to `results_pilot_f4c_tang_preregistered_clean.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import EPS, GoldilocksWhitener, PurePhysics50KAtlas  # noqa: E402
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import (  # noqa: E402
    TANG_DIR,
    TR_SEC,
    build_tr_semantic_series,
    make_hrf_lagged_features,
    parse_textgrid_words,
)
from zero_nn.procrustes import fit_rigid_procrustes  # noqa: E402

MANIFEST_PATH = TANG_DIR / "stories_28_manifest.json"
OUT_JSON = _THIS_DIR / "results_pilot_f4c_tang_preregistered_clean.json"
OUT_OOF_NPZ = TANG_DIR / "oof_tang_28story_preregistered_clean.npz"
TEST_STORIES = ["sweetaspie", "againstthewind", "myfathershands", "thetiniestbouquet"]


def _tr_centered_cos(Y_hat: np.ndarray, Y_true: np.ndarray, y_mu_train: np.ndarray) -> float:
    mu = np.ravel(y_mu_train)[None, :]
    A = Y_hat - mu
    B = Y_true - mu
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + EPS)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + EPS)
    return float(np.mean(np.sum(A * B, axis=1)))


def exact_within_story_circular_shift(
    Y_hat: np.ndarray, Y_true: np.ndarray, y_mu_train: np.ndarray, min_shift: int = 10
) -> Dict[str, object]:
    """Exhaustive enumeration over ALL valid within-story circular shifts (reports exact floor!)."""
    T = len(Y_true)
    mu = np.ravel(y_mu_train)[None, :]
    A = Y_hat - mu
    B = Y_true - mu
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + EPS)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + EPS)
    obs = float(np.mean(np.sum(A * B, axis=1)))
    valid_shifts = list(range(min_shift, max(min_shift + 1, T - min_shift)))
    nulls = np.array([float(np.mean(np.sum(A * np.roll(B, s, axis=0), axis=1))) for s in valid_shifts], dtype=np.float64)
    n_sh = len(valid_shifts)
    p_val = float((1 + int(np.sum(nulls >= obs))) / (n_sh + 1))
    z_val = float((obs - float(np.mean(nulls))) / (float(np.std(nulls)) + 1e-12))
    return {
        "tr_ccos": round(obs, 5),
        "null_mean": round(float(np.mean(nulls)), 5),
        "circ_z": round(z_val, 3),
        "circ_p": round(p_val, 6),
        "n_valid_shifts": n_sh,
        "p_floor": round(1.0 / (n_sh + 1), 6),
    }


def pooled_within_story_circular_shift(
    yh_by_story: Dict[str, np.ndarray],
    yt_by_story: Dict[str, np.ndarray],
    stories: List[str],
    y_mu_train: np.ndarray,
    n_draws: int = 5000,
    min_shift: int = 10,
    seed: int = 2026,
) -> Dict[str, object]:
    """
    Independent within-story multi-story circular-shift resampling (ZERO cross-story wrap-around!).
    Every null draw independently rolls each story strictly within its own length `[min_shift, T_s - min_shift]`.
    """
    mu = np.ravel(y_mu_train)[None, :]
    As, Bs, valid_ranges, weights = [], [], [], []
    tot_T = 0
    for s in stories:
        A = yh_by_story[s] - mu
        B = yt_by_story[s] - mu
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + EPS)
        B = B / (np.linalg.norm(B, axis=1, keepdims=True) + EPS)
        T = len(B)
        As.append(A)
        Bs.append(B)
        valid_ranges.append(np.arange(min_shift, max(min_shift + 1, T - min_shift), dtype=int))
        weights.append(T)
        tot_T += T

    # Precompute all valid shift scores per story (tiny: ~130 floats/story -> blazingly fast!)
    obs_sum = sum(float(np.sum(A * B)) for A, B in zip(As, Bs))
    obs = obs_sum / float(tot_T)
    story_shift_sums = []
    for A, B, vr in zip(As, Bs, valid_ranges):
        sums = np.array([float(np.sum(A * np.roll(B, int(sh), axis=0))) for sh in vr], dtype=np.float64)
        story_shift_sums.append(sums)

    rng = np.random.default_rng(seed)
    nulls = np.zeros(n_draws, dtype=np.float64)
    for sums in story_shift_sums:
        idx = rng.integers(0, len(sums), size=n_draws)
        nulls += sums[idx]
    nulls /= float(tot_T)

    p_val = float((1 + int(np.sum(nulls >= obs))) / (n_draws + 1))
    z_val = float((obs - float(np.mean(nulls))) / (float(np.std(nulls)) + 1e-12))
    return {
        "tr_ccos": round(obs, 5),
        "null_mean": round(float(np.mean(nulls)), 5),
        "circ_z": round(z_val, 3),
        "circ_p": round(p_val, 6),
        "n_draws": n_draws,
        "p_floor": round(1.0 / (n_draws + 1), 6),
        "cross_story_wrap": False,
    }


def build_within_story_segments(
    yh_by_story: Dict[str, np.ndarray],
    yt_by_story: Dict[str, np.ndarray],
    stories: List[str],
    y_mu_train: np.ndarray,
    seg_len: int = 10,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, int]]]:
    """
    Slices non-overlapping `seg_len`-TR segments STRICTLY WITHIN each story (ZERO straddling segments!)
    and centers BOTH predictions and targets strictly with train-only `y_mu_train` (ZERO test batch mean!).
    """
    mu = np.ravel(y_mu_train)
    P_list, G_list, meta = [], [], []
    for s in stories:
        Yh, Yt = yh_by_story[s], yt_by_story[s]
        n_seg = len(Yt) // seg_len
        for k in range(n_seg):
            p = Yh[k * seg_len : (k + 1) * seg_len].mean(axis=0) - mu
            g = Yt[k * seg_len : (k + 1) * seg_len].mean(axis=0) - mu
            p /= np.linalg.norm(p) + EPS
            g /= np.linalg.norm(g) + EPS
            P_list.append(p)
            G_list.append(g)
            meta.append((s, k))
    return np.stack(P_list, axis=0), np.stack(G_list, axis=0), meta


def segment_ident_strict(
    P_c: np.ndarray, G_c: np.ndarray, seed: int = 123
) -> Dict[str, object]:
    """Evaluates exact 2-way, 4-way, 10-way, 20-way, and full N-way segment ID on pre-centered vectors."""
    n_seg = len(P_c)
    S = P_c @ G_c.T
    # Exact pairwise 2-way (all N*(N-1) ordered pairs)
    wins2, tot2 = 0, 0
    for i in range(n_seg):
        for j in range(n_seg):
            if i == j:
                continue
            tot2 += 1
            if S[i, i] > S[i, j]:
                wins2 += 1
    acc2 = wins2 / max(tot2, 1)
    acc_full = float(np.mean(np.argmax(S, axis=1) == np.arange(n_seg)))

    out: Dict[str, object] = {
        "n_segments": n_seg,
        "acc_2way": round(acc2, 4),
        "acc_full_nway": round(acc_full, 4),
        "mean_diag_ccos": round(float(np.mean(np.diag(S))), 4),
    }
    rng = np.random.default_rng(seed)
    for kway in (4, 10, 20):
        if n_seg < kway:
            continue
        hits = []
        n_rep = 200
        for i in range(n_seg):
            others = [j for j in range(n_seg) if j != i]
            for _ in range(n_rep):
                foils = rng.choice(others, size=kway - 1, replace=False)
                cands = [i] + foils.tolist()
                hits.append(1.0 if cands[int(np.argmax([S[i, c] for c in cands]))] == i else 0.0)
        out[f"acc_{kway}way"] = round(float(np.mean(hits)), 4)
    return out


def calibrate_trim_train_only(
    train_pool: List[str],
    story_fmri: Dict[str, np.ndarray],
    story_word_events: Dict[str, List[Tuple[str, float, float]]],
    atlas: PurePhysics50KAtlas,
) -> Tuple[int, Dict[str, float]]:
    """
    Calibrates `trim_start_tr` STRICTLY on the 24 non-test training stories (first 20 -> last 4 of train_pool).
    ZERO contact with TEST_STORIES!
    """
    cal_tr = train_pool[:20]
    cal_va = train_pool[20:]
    # Quick fixed spatial SVD on cal_tr using top 2,500 variance voxels (unsupervised, trim-independent!)
    X_cal = np.vstack([story_fmri[s] for s in cal_tr])
    v_var = np.var(X_cal, axis=0)
    sel_v = np.argsort(-v_var)[:2500]
    X_c = X_cal[:, sel_v].astype(np.float64)
    mu_v = X_c.mean(axis=0, keepdims=True)
    Xc = X_c - mu_v
    G = Xc @ Xc.T
    ev, U = np.linalg.eigh(G)
    ord_e = np.argsort(ev)[::-1][:80]
    sig = np.sqrt(np.maximum(ev[ord_e], 1e-8))
    V_k = (Xc.T @ U[:, ord_e]) / sig[None, :]
    Z_by_s = {s: (story_fmri[s][:, sel_v].astype(np.float64) - mu_v) @ V_k for s in train_pool}
    lags = (1, 2, 3, 4)
    F_by_s = {s: make_hrf_lagged_features(Z_by_s[s], lags=lags) for s in train_pool}

    scores: Dict[str, float] = {}
    best_trim, best_r = 5, -1e9
    for trim_cand in (0, 3, 5, 8, 10, 15):
        S_tmp, M_tmp = {}, {}
        for s in train_pool:
            S_s, m_s, _ = build_tr_semantic_series(story_word_events[s], story_fmri[s].shape[0], atlas, trim_start_tr=trim_cand)
            S_tmp[s], M_tmp[s] = S_s, m_s
        F_tr = np.vstack([F_by_s[s][M_tmp[s]] for s in cal_tr])
        Y_tr = np.vstack([S_tmp[s][M_tmp[s]] for s in cal_tr])
        f_mu, f_sd = F_tr.mean(0, keepdims=True), F_tr.std(0, keepdims=True) + 1e-6
        Fz = (F_tr - f_mu) / f_sd
        y_mu = Y_tr.mean(0, keepdims=True)
        Yc = Y_tr - y_mu
        FtF = Fz.T @ Fz
        ev_f, U_f = np.linalg.eigh(FtF)
        ev_f = np.maximum(ev_f, 0.0)
        W = U_f @ ((1.0 / (ev_f + 2500.0))[:, None] * (U_f.T @ (Fz.T @ Yc)))
        va_rs = []
        for s in cal_va:
            Fva = (F_by_s[s][M_tmp[s]] - f_mu) / f_sd
            Yh = Fva @ W + y_mu
            va_rs.append(_tr_centered_cos(Yh, S_tmp[s][M_tmp[s]], y_mu))
        mean_r = float(np.mean(va_rs))
        scores[str(trim_cand)] = round(mean_r, 5)
        if mean_r > best_r:
            best_r, best_trim = mean_r, trim_cand
    return best_trim, scores


def select_train_voxels(
    tr_stories: List[str],
    story_fmri: Dict[str, np.ndarray],
    story_S: Dict[str, np.ndarray],
    story_mask: Dict[str, np.ndarray],
    top_v: int,
) -> Tuple[np.ndarray, np.ndarray]:
    Y_tr_cat = np.vstack([story_S[s][story_mask[s]] for s in tr_stories])
    y_mu0 = Y_tr_cat.mean(axis=0, keepdims=True)
    _, _, Vt_y = np.linalg.svd(Y_tr_cat - y_mu0, full_matrices=False)
    Py32 = Vt_y[:32].T.astype(np.float32)

    V_total = story_fmri[tr_stories[0]].shape[1]
    vox_coh = np.zeros(V_total, dtype=np.float64)
    for s in tr_stories:
        Xs = story_fmri[s]
        m = story_mask[s]
        Ys_p = ((story_S[s] - y_mu0).astype(np.float32)) @ Py32
        X_hrf = np.empty_like(Xs)
        X_hrf[:-3] = 0.5 * (Xs[2:-1] + Xs[3:])
        X_hrf[-3:] = Xs[-1:]
        Xh_m = X_hrf[m] - X_hrf[m].mean(axis=0, keepdims=True)
        Ym = Ys_p[m] / (np.linalg.norm(Ys_p[m], axis=0, keepdims=True) + np.float32(EPS))
        C_vy = (Xh_m.T @ Ym).astype(np.float64) / max(1, len(Ym))
        vox_coh += np.sum(C_vy * C_vy, axis=1)
    return np.argsort(-vox_coh)[:top_v], y_mu0


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT F4c] Pre-Registered Zero-Leakage Tang ds003020 v2 Benchmark ===")
    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    all_stories: List[str] = manifest["stories"]
    train_pool = [s for s in all_stories if s not in TEST_STORIES]
    atlas = PurePhysics50KAtlas()

    story_fmri: Dict[str, np.ndarray] = {}
    story_word_events: Dict[str, List[Tuple[str, float, float]]] = {}
    for s in TEST_STORIES + train_pool:
        with h5py.File(TANG_DIR / f"{s}.hf5", "r") as f:
            story_fmri[s] = np.asarray(f["data"][:], dtype=np.float32)
        story_word_events[s] = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")

    # 1. STRICT TRAIN-ONLY `trim_start_tr` calibration (ZERO TEST_STORIES touched!)
    trim_tr, trim_scores = calibrate_trim_train_only(train_pool, story_fmri, story_word_events, atlas)
    print(f"  Train-only (20->4) trim calibration: scores={trim_scores} -> locked trim_start_tr={trim_tr}")

    story_S: Dict[str, np.ndarray] = {}
    story_mask: Dict[str, np.ndarray] = {}
    story_words: Dict[str, List[List[str]]] = {}
    for s in TEST_STORIES + train_pool:
        S, m, tw = build_tr_semantic_series(story_word_events[s], story_fmri[s].shape[0], atlas, trim_start_tr=trim_tr)
        story_S[s], story_mask[s], story_words[s] = S, m, tw

    # Widened log-spaced GCV grids (25 points!) so optimal shrinkage is strictly interior!
    primal_alpha_grid = np.geomspace(1e2, 1e7, 25)
    dual_alpha_grid = np.geomspace(1e3, 1e8, 25)
    lags = (1, 2, 3, 4)

    scales = [3, 7, 15, len(train_pool)]
    scaling_curve: Dict[str, object] = {}
    saved_24_oof: Dict[str, Dict[str, np.ndarray]] = {}
    y_mu_24: np.ndarray | None = None
    Y_tr_24_cat: np.ndarray | None = None

    for n_tr in scales:
        t_s = time.perf_counter()
        tr_stories = train_pool[:n_tr]
        n_tr_trs = sum(int(story_mask[s].sum()) for s in tr_stories)
        train_min = sum(story_fmri[s].shape[0] for s in tr_stories) * TR_SEC / 60.0
        print(f"\n--- Scale N_train={n_tr} ({n_tr_trs} content TRs, {train_min:.1f} min) -> 4 Fixed Unseen Stories ---")

        sel_vox, _ = select_train_voxels(tr_stories, story_fmri, story_S, story_mask, top_v=6000)
        X_tr_raw = np.vstack([story_fmri[s][:, sel_vox] for s in tr_stories]).astype(np.float64)
        mu_v = X_tr_raw.mean(axis=0, keepdims=True)
        X_tr_c = X_tr_raw - mu_v

        if X_tr_c.shape[0] <= X_tr_c.shape[1]:
            G_tr = X_tr_c @ X_tr_c.T
            evals, evecs = np.linalg.eigh(G_tr)
            ord_e = np.argsort(evals)[::-1]
            k_svd = min(140, X_tr_c.shape[0] - 2)
            sig = np.sqrt(np.maximum(evals[ord_e[:k_svd]], 1e-8))
            U_tr = evecs[:, ord_e[:k_svd]]
            V_k = (X_tr_c.T @ U_tr) / sig[None, :]
            Z_tr_all = U_tr * sig[None, :]
        else:
            evals, evecs = np.linalg.eigh(X_tr_c.T @ X_tr_c)
            ord_e = np.argsort(evals)[::-1]
            k_svd = 140
            V_k = evecs[:, ord_e[:k_svd]]
            Z_tr_all = X_tr_c @ V_k

        F_tr_list, Y_tr_list = [], []
        idx0 = 0
        for s in tr_stories:
            n_s = story_fmri[s].shape[0]
            Zs = Z_tr_all[idx0 : idx0 + n_s]
            idx0 += n_s
            Fl = make_hrf_lagged_features(Zs, lags=lags)
            m = story_mask[s]
            F_tr_list.append(Fl[m])
            Y_tr_list.append(story_S[s][m])
        F_tr = np.vstack(F_tr_list)
        Y_tr = np.vstack(Y_tr_list)

        f_mu, f_sd = F_tr.mean(0, keepdims=True), F_tr.std(0, keepdims=True) + 1e-6
        F_tr_z = (F_tr - f_mu) / f_sd
        y_mu = Y_tr.mean(0, keepdims=True)
        Y_tr_c = Y_tr - y_mu

        d_proc = 48 if n_tr >= 15 else 32
        chart_svd = fit_rigid_procrustes(F_tr_z, Y_tr, d_proj=d_proc)

        # Primal exact GCV over widened grid [1e2 .. 1e7]
        FtF = F_tr_z.T @ F_tr_z
        FtY = F_tr_z.T @ Y_tr_c
        ev_f, U_f = np.linalg.eigh(FtF)
        ev_f = np.maximum(ev_f, 0.0)
        UtFtY = U_f.T @ FtY
        row_sq = np.sum(UtFtY ** 2, axis=1)
        total_y_ss = float(np.sum(Y_tr_c ** 2))
        N_fit = len(F_tr_z)
        best_alpha, best_gcv, best_idx = float(primal_alpha_grid[0]), 1e18, 0
        for ai, alpha in enumerate(primal_alpha_grid):
            inv_ev = 1.0 / (ev_f + float(alpha))
            rss = max(1e-9, total_y_ss - float(np.sum((2.0 * inv_ev - ev_f * (inv_ev ** 2)) * row_sq)))
            df_eff = float(np.sum(ev_f * inv_ev))
            gcv = (rss / N_fit) / max(1e-6, (1.0 - df_eff / N_fit) ** 2)
            if gcv < best_gcv:
                best_gcv, best_alpha, best_idx = gcv, float(alpha), ai
        interior_min = bool(0 < best_idx < len(primal_alpha_grid) - 1)
        W_ridge = U_f @ ((1.0 / (ev_f + best_alpha))[:, None] * UtFtY)

        yh_map = {"svd_procrustes": {}, "spectral_ridge": {}}
        yt_map = {ts: story_S[ts][story_mask[ts]] for ts in TEST_STORIES}
        per_story_res = {}
        for ts in TEST_STORIES:
            Z_te = (story_fmri[ts][:, sel_vox].astype(np.float64) - mu_v) @ V_k
            m_te = story_mask[ts]
            F_te_z = (make_hrf_lagged_features(Z_te, lags=lags)[m_te] - f_mu) / f_sd

            # Keep predictions in exact train-centered tangent space (`Yh = y_mu + ΔŶ`, NO artificial
            # unit-renormalization before subtracting `y_mu` — avoids the 0.15 * u_mu norm offset!)
            Yh_proc = np.ravel(chart_svd.h_mu)[None, :] + chart_svd.transform_source(F_te_z) @ chart_svd.Ph.T
            Yh_ridge = F_te_z @ W_ridge + y_mu

            yh_map["svd_procrustes"][ts] = Yh_proc
            yh_map["spectral_ridge"][ts] = Yh_ridge
            per_story_res[ts] = {}
            for mname, Yh in [("svd_procrustes", Yh_proc), ("spectral_ridge", Yh_ridge)]:
                sh_m = exact_within_story_circular_shift(Yh, yt_map[ts], y_mu_train=y_mu, min_shift=10)
                Ps, Gs, _ = build_within_story_segments({ts: Yh}, {ts: yt_map[ts]}, [ts], y_mu_train=y_mu, seg_len=10)
                seg_m = segment_ident_strict(Ps, Gs)
                per_story_res[ts][mname] = {**sh_m, **seg_m}

        pooled_res = {}
        for mname in ("svd_procrustes", "spectral_ridge"):
            sh_p = pooled_within_story_circular_shift(yh_map[mname], yt_map, TEST_STORIES, y_mu_train=y_mu, n_draws=5000, min_shift=10)
            Pp, Gp, _ = build_within_story_segments(yh_map[mname], yt_map, TEST_STORIES, y_mu_train=y_mu, seg_len=10)
            seg_p = segment_ident_strict(Pp, Gp)
            pooled_res[mname] = {
                **sh_p,
                "mean_story_2way": round(float(np.mean([per_story_res[ts][mname]["acc_2way"] for ts in TEST_STORIES])), 4),
                "mean_story_4way": round(float(np.mean([per_story_res[ts][mname]["acc_4way"] for ts in TEST_STORIES])), 4),
                "mean_story_10way": round(float(np.mean([per_story_res[ts][mname]["acc_10way"] for ts in TEST_STORIES])), 4),
                "pooled_within_story_segments": seg_p,
            }
            print(
                f"  [{mname:15s}] TR_ccos={sh_p['tr_ccos']:+.4f} (z={sh_p['circ_z']:+.2f}, p={sh_p['circ_p']:.5f}, "
                f"floor={sh_p['p_floor']}) | Strict Pooled {seg_p['n_segments']}-seg: "
                f"2w={seg_p['acc_2way']:.1%}, 4w={seg_p['acc_4way']:.1%}, 10w={seg_p['acc_10way']:.1%}, 20w={seg_p.get('acc_20way', 0):.1%}"
            )

        scaling_curve[f"train_{n_tr}_stories"] = {
            "n_train_stories": n_tr,
            "n_train_content_trs": n_tr_trs,
            "train_duration_min": round(train_min, 1),
            "gcv_alpha": round(best_alpha, 2),
            "gcv_interior_minimum": interior_min,
            "gcv_grid_range": [float(primal_alpha_grid[0]), float(primal_alpha_grid[-1])],
            "pooled": pooled_res,
            "per_story": per_story_res,
            "elapsed_s": round(time.perf_counter() - t_s, 1),
        }
        if n_tr == len(train_pool):
            saved_24_oof["svd_procrustes"] = yh_map["svd_procrustes"]
            saved_24_oof["spectral_ridge"] = yh_map["spectral_ridge"]
            y_mu_24 = y_mu
            Y_tr_24_cat = Y_tr

    # 2. Secondary Arm at 24 stories: Full 8,000-Voxel FIR Dual-Gram (`32,000D`) with widened GCV grid!
    print("\n--- Secondary Arm: Full 8,000-Voxel FIR Dual-Gram (`32,000D`, widened GCV [1e3..1e8]) ---")
    t_fv = time.perf_counter()
    sel_vox_8k, _ = select_train_voxels(train_pool, story_fmri, story_S, story_mask, top_v=8000)
    assert y_mu_24 is not None and Y_tr_24_cat is not None
    N_tr = len(Y_tr_24_cat)
    N_te = sum(int(story_mask[ts].sum()) for ts in TEST_STORIES)
    G_tr = np.zeros((N_tr, N_tr), dtype=np.float64)
    K_te_tr = np.zeros((N_te, N_tr), dtype=np.float64)
    for lg in lags:
        Xtr_l = []
        for s in train_pool:
            Xs = story_fmri[s][:, sel_vox_8k]
            B = np.empty_like(Xs)
            B[: len(Xs) - lg] = Xs[lg:]
            B[len(Xs) - lg :] = Xs[-1:]
            Xtr_l.append(B[story_mask[s]])
        Xtr_a = np.vstack(Xtr_l)
        mu_l, sd_l = Xtr_a.mean(0, keepdims=True), Xtr_a.std(0, keepdims=True) + np.float32(1e-4)
        Xtr_a = (Xtr_a - mu_l) / sd_l
        Xte_l = []
        for ts in TEST_STORIES:
            Xs = story_fmri[ts][:, sel_vox_8k]
            B = np.empty_like(Xs)
            B[: len(Xs) - lg] = Xs[lg:]
            B[len(Xs) - lg :] = Xs[-1:]
            Xte_l.append(B[story_mask[ts]])
        Xte_a = (np.vstack(Xte_l) - mu_l) / sd_l
        G_tr += (Xtr_a @ Xtr_a.T).astype(np.float64)
        K_te_tr += (Xte_a @ Xtr_a.T).astype(np.float64)

    evals, U = np.linalg.eigh(G_tr)
    evals = np.maximum(evals, 0.0)
    UtY = U.T @ (Y_tr_24_cat - y_mu_24)
    best_da, best_dgcv, best_di = float(dual_alpha_grid[0]), 1e18, 0
    for ai, alpha in enumerate(dual_alpha_grid):
        sh = evals / (evals + float(alpha))
        resid = (1.0 - sh)[:, None] * UtY
        df_eff = float(np.sum(sh))
        gcv = float(np.mean(resid ** 2)) / max(1e-6, (1.0 - df_eff / N_tr) ** 2)
        if gcv < best_dgcv:
            best_dgcv, best_da, best_di = gcv, float(alpha), ai
    dual_interior = bool(0 < best_di < len(dual_alpha_grid) - 1)
    W_dual = U @ ((1.0 / (evals + best_da))[:, None] * UtY)
    Yh_fv_all = K_te_tr @ W_dual + y_mu_24

    yh_fv_map = {}
    yt_map = {ts: story_S[ts][story_mask[ts]] for ts in TEST_STORIES}
    fv_per_story = {}
    idx0 = 0
    for ts in TEST_STORIES:
        n_s = int(story_mask[ts].sum())
        Yh = Yh_fv_all[idx0 : idx0 + n_s]
        idx0 += n_s
        yh_fv_map[ts] = Yh
        sh_m = exact_within_story_circular_shift(Yh, yt_map[ts], y_mu_train=y_mu_24, min_shift=10)
        Ps, Gs, _ = build_within_story_segments({ts: Yh}, {ts: yt_map[ts]}, [ts], y_mu_train=y_mu_24, seg_len=10)
        seg_m = segment_ident_strict(Ps, Gs)
        fv_per_story[ts] = {**sh_m, **seg_m}

    fv_sh_p = pooled_within_story_circular_shift(yh_fv_map, yt_map, TEST_STORIES, y_mu_train=y_mu_24, n_draws=5000, min_shift=10)
    Pp_fv, Gp_fv, seg_meta_fv = build_within_story_segments(yh_fv_map, yt_map, TEST_STORIES, y_mu_train=y_mu_24, seg_len=10)
    fv_seg_p = segment_ident_strict(Pp_fv, Gp_fv)
    print(
        f"  [fullvox_8000_dual] alpha={best_da:.1f} (interior={dual_interior}) | TR_ccos={fv_sh_p['tr_ccos']:+.4f} "
        f"(z={fv_sh_p['circ_z']:+.2f}, p={fv_sh_p['circ_p']:.5f}) | Strict {fv_seg_p['n_segments']}-seg: "
        f"2w={fv_seg_p['acc_2way']:.1%}, 4w={fv_seg_p['acc_4way']:.1%}, 10w={fv_seg_p['acc_10way']:.1%}, 20w={fv_seg_p.get('acc_20way', 0):.1%}"
    )

    # 3. Receipted Train-Only `GoldilocksWhitener(max_kappa=6.0)` Hubness & Concept Readout Audit!
    print("\n--- Receipted Train-Only GoldilocksWhitener Hubness & Concept Readout Audit ---")
    extra_fillers = {
        "just", "things", "thing", "everything", "something", "someone", "your", "really", "actually",
        "going", "little", "even", "here", "there", "think", "know", "like", "said", "want", "well",
        "mean", "kind", "yeah", "right", "good", "time", "back", "come", "make", "take", "look", "people",
        "everyone", "anything", "anyone", "nothing", "always", "doing", "what", "because", "about", "would",
    }
    g_mark = "\u0120"
    clean_ids, clean_words = [], []
    seen = set()
    for tid in sorted(atlas.id2tok.keys()):
        if tid > 18000:
            break
        ts = atlas.id2tok[tid]
        if ts.startswith(g_mark):
            w = ts[1:].lower()
            if w.isalpha() and len(w) >= 4 and w not in CLOSED_CLASS_STOPWORDS and w not in extra_fillers and w not in seen:
                if float(np.linalg.norm(atlas.Z_concat[tid])) > EPS:
                    seen.add(w)
                    clean_ids.append(tid)
                    clean_words.append(w)
    Z_lex = atlas.Z_concat[clean_ids]
    Z_lex /= np.linalg.norm(Z_lex, axis=1, keepdims=True) + EPS

    # Method A: Train-mean centered cosine
    Z_lex_mc = Z_lex - y_mu_24
    Z_lex_mc /= np.linalg.norm(Z_lex_mc, axis=1, keepdims=True) + EPS

    # Method B: Train-only `GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.05)` fit STRICTLY on Y_tr_24_cat!
    gw_sem = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.05).fit(Y_tr_24_cat)
    Z_lex_gw = gw_sem.transform(Z_lex)
    Z_lex_gw /= np.linalg.norm(Z_lex_gw, axis=1, keepdims=True) + EPS

    # Evaluate across ALL pure within-story segments of primary arm (`spectral_ridge_24st`) without cherry-picking!
    raw_seg_preds = []
    seg_records = []
    for ts in TEST_STORIES:
        Yh = saved_24_oof["spectral_ridge"][ts]
        Yt = yt_map[ts]
        valid_tr = np.where(story_mask[ts])[0]
        n_seg = len(Yh) // 10
        for k in range(n_seg):
            p_raw = Yh[k * 10 : (k + 1) * 10].mean(axis=0)
            g_raw = Yt[k * 10 : (k + 1) * 10].mean(axis=0)
            raw_seg_preds.append(p_raw)
            pc = p_raw - np.ravel(y_mu_24)
            gc = g_raw - np.ravel(y_mu_24)
            pc /= np.linalg.norm(pc) + EPS
            gc /= np.linalg.norm(gc) + EPS
            top_mc = [clean_words[int(i)] for i in np.argsort(-(Z_lex_mc @ pc))[:6]]
            pgw = gw_sem.transform(p_raw[None, :])[0]
            pgw /= np.linalg.norm(pgw) + EPS
            top_gw = [clean_words[int(i)] for i in np.argsort(-(Z_lex_gw @ pgw))[:6]]
            ws = [w for ti in valid_tr[k * 10 : (k + 1) * 10] for w in story_words[ts][int(ti)] if w not in extra_fillers]
            seg_records.append({
                "story": ts,
                "seg_idx": k,
                "pred_norm_centered": round(float(np.linalg.norm(p_raw - np.ravel(y_mu_24))), 5),
                "spoken_words_sample": ws[:10],
                "mean_centered_top6": top_mc,
                "goldilocks_top6": top_gw,
            })

    def _hubness_stats(key: str) -> Dict[str, object]:
        top1s = [r[key][0] for r in seg_records]
        all6 = [w for r in seg_records for w in r[key]]
        uniq1 = len(set(top1s))
        uniq6 = len(set(all6))
        counts = {}
        for w in top1s:
            counts[w] = counts.get(w, 0) + 1
        ps = np.array([c / len(top1s) for c in counts.values()], dtype=np.float64)
        ent = float(-np.sum(ps * np.log(np.maximum(ps, 1e-12))))
        top_hub = max(counts.items(), key=lambda kv: kv[1])
        return {
            "n_segments": len(top1s),
            "unique_top1": uniq1,
            "unique_top6": uniq6,
            "top1_entropy_nats": round(ent, 3),
            "most_frequent_top1": {"word": top_hub[0], "count": top_hub[1]},
        }

    hub_mc = _hubness_stats("mean_centered_top6")
    hub_gw = _hubness_stats("goldilocks_top6")
    print(f"  Hubness (mean_centered): unique_top1={hub_mc['unique_top1']}/{hub_mc['n_segments']}, ent={hub_mc['top1_entropy_nats']}, top_hub={hub_mc['most_frequent_top1']}")
    print(f"  Hubness (goldilocks_k6): unique_top1={hub_gw['unique_top1']}/{hub_gw['n_segments']}, ent={hub_gw['top1_entropy_nats']}, top_hub={hub_gw['most_frequent_top1']}")

    # Non-cherry-picked systematic sample: fixed segment indices `seg_idx in (1, 5)` of each test story!
    systematic_sample = [r for r in seg_records if r["seg_idx"] in (1, 5)]

    # Save strict OOF `.npz`
    npz_out = {"y_mu_train_24": y_mu_24}
    for ts in TEST_STORIES:
        npz_out[f"{ts}__Y_true"] = yt_map[ts]
        npz_out[f"{ts}__spectral_ridge_24"] = saved_24_oof["spectral_ridge"][ts]
        npz_out[f"{ts}__svd_procrustes_24"] = saved_24_oof["svd_procrustes"][ts]
        npz_out[f"{ts}__fullvox_8000_dual"] = yh_fv_map[ts]
    np.savez_compressed(OUT_OOF_NPZ, **npz_out)

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "preregistered_primary_arm": "train_24_stories.pooled.spectral_ridge",
        "declared_secondary_arms": ["train_24_stories.pooled.svd_procrustes", "fullvox_8000_dual_24st"],
        "test_stories": TEST_STORIES,
        "train_only_trim_calibration": {
            "calibration_split": "train_pool[0:20] -> train_pool[20:24] (ZERO test stories)",
            "scores_by_trim_tr": trim_scores,
            "locked_trim_start_tr": trim_tr,
        },
        "evaluation_invariants": {
            "segment_centering": "strict_train_only_y_mu_train (ZERO test mean)",
            "straddling_segments": 0,
            "pooled_circular_shift": "within_story_independent_5000_draws (ZERO cross-story wrap)",
        },
        "scaling_curve": scaling_curve,
        "fullvox_8000_dual_24st": {
            "n_selected_voxels": 8000,
            "n_fir_features": 32000,
            "gcv_alpha": round(best_da, 2),
            "gcv_interior_minimum": dual_interior,
            "gcv_grid_range": [float(dual_alpha_grid[0]), float(dual_alpha_grid[-1])],
            "pooled": {
                **fv_sh_p,
                "mean_story_2way": round(float(np.mean([fv_per_story[ts]["acc_2way"] for ts in TEST_STORIES])), 4),
                "mean_story_4way": round(float(np.mean([fv_per_story[ts]["acc_4way"] for ts in TEST_STORIES])), 4),
                "mean_story_10way": round(float(np.mean([fv_per_story[ts]["acc_10way"] for ts in TEST_STORIES])), 4),
                "pooled_within_story_segments": fv_seg_p,
            },
            "per_story": fv_per_story,
            "elapsed_s": round(time.perf_counter() - t_fv, 1),
        },
        "goldilocks_readout_audit": {
            "whitener_fit": "strictly train_24_stories Y_tr_24_cat (max_kappa=6.0, ridge_frac=0.05)",
            "lexicon_size": len(clean_words),
            "hubness_mean_centered": hub_mc,
            "hubness_goldilocks": hub_gw,
            "systematic_segment_samples_seg1_seg5": systematic_sample,
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot F4c completed in {out['elapsed_s']}s -> {OUT_JSON.name}")


if __name__ == "__main__":
    main()
