"""
Pilot J1 — Multi-Human 3-Stage Pure-Physics Commercial Thought-Interface Proof
(`Person B [UTS02] & Person C [UTS03] -> Few-Story Brain-Only Sync to Main Human Brain Manifold
 -> ONE Frozen Brain<->Language Alignment -> Unseen Story Continuous Trajectory Decoding`).

Directly tests the exact 3-stage zero-ML commercial architecture:
  Stage 1 (Individual -> Main Human Brain Manifold):
    A brand-new human (`UTS02` or `UTS03`, completely different anatomy & voxel counts!) listens to
    `N_cal in {1, 2, 4, 8}` shared calibration stories (BRAIN-TO-BRAIN ONLY, ZERO language labels for
    Person B/C!). Pure analytical alignment maps Person B/C's unsupervised cortical eigenmodes into
    the Main Human Brain Manifold (`UTS01`, or generalized 2-human `UTS01+UTS02` consensus manifold!)
    via BOTH:
      (a) Pure Rigid Orthogonal Hyperalignment `Q_{B->A} in O(d)` (Procrustes — pure isometry!), and
      (b) Closed-form exact-GCV Functional Alignment `M_{B->A}`.
  Stage 2 (Main Human Brain Manifold -> Frozen Zero-NN Language Manifold `CC_dirJW_50K`):
    Trained ONCE on Person A (`UTS01`, 24 training stories, ZERO `TEST_STORIES`, ZERO Person B/C data)
    and FROZEN FOREVER! Evaluated for BOTH closed-form Spectral Ridge AND single rigid rotation `O(d)`.
  Stage 3 (Real-Time Continuous Trajectory Decoding on 4 Completely Unseen Stories):
    Passes Person B/C's synced unseen-story brain trajectories straight through Person A's FROZEN
    language chart — ZERO language retraining! Evaluates:
      - Pooled independent within-story circular-shift nulls (`2,000` draws, ZERO cross-story wrap!)
      - Lean Theorem 5a Continuous Trajectory Accumulation (`2s, 10s, 20s, 40s, 80s`; exact `replace=False`
        2-way & 20-way + half-shift null check `~0.500`!)
      - Lean Theorem 2 Monotone Curvature-Pivot Topic-Shift Detection (`1 - <u_t, b_{t-1}>`)
      - Direct Head-to-Head vs. **Person B Native From-Scratch Decoder** (trained WITH language labels
        on the exact same `N_cal` stories!): tests whether syncing to the 24-story Main Human Manifold
        BEATS training a new user from scratch!
      - Generalized Multi-Human Consensus Test: Does syncing Person C (`UTS03`) to a **2-Human Consensus
        Main Manifold (`UTS01 + UTS02`)** beat syncing to a single human (`UTS01` alone)?
      - Shifted-Calibration Negative Control (must collapse to `z ~ 0`, `2-way ~ 0.500`!).

Strictly Pure Physics / Math / Geometry (ZERO neural networks, ZERO PyTorch, ZERO backprop, ZERO path leaks).
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
from scipy.linalg import eigh as sp_eigh, orthogonal_procrustes

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_PM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import (  # noqa: E402
    TANG_DIR,
    TR_SEC,
    build_tr_semantic_series,
    make_hrf_lagged_features,
    parse_textgrid_words,
)
from run_pilot_f4c_tang_preregistered_clean import (  # noqa: E402
    build_within_story_segments,
    pooled_within_story_circular_shift,
    segment_ident_strict,
    select_train_voxels,
)
from run_pilot_h1_tang_28story_zeronn_manifold import fit_gcv_ridge  # noqa: E402
from zero_nn.nematic_lohe import row_l2_normalize  # noqa: E402

MANIFEST_PATH = TANG_DIR / "stories_28_manifest.json"
OUT_JSON = _THIS_DIR / "results_pilot_j1_cross_human_manifold_alignment.json"
LOCKED_TRIM_TR = 5

TEST_STORIES = ["sweetaspie", "againstthewind", "myfathershands", "thetiniestbouquet"]
CAL_STORIES = [
    "wildwomenanddancingqueens",
    "jugglingandjesus",
    "golfclubbing",
    "thetriangleshirtwaistconnection",
    "inamoment",
    "theinterview",
    "metsmagic",
    "forgettingfear",
]
SUB_NEEDED_STORIES = TEST_STORIES + CAL_STORIES


def _download_if_missing(url: str, dest: Path, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CoherenceLattice-ZeroNN/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Failed downloading {url}: {e}") from e
            time.sleep(1.5 + attempt)
    return dest


def download_subject_stories(subs: Tuple[str, ...], stories: List[str]) -> None:
    tasks = []
    for sub in subs:
        for s in stories:
            url = f"https://s3.amazonaws.com/openneuro.org/ds003020/derivatives/preprocessed_data/{sub}/{s}.hf5"
            dest = TANG_DIR / sub / f"{s}.hf5"
            if not (dest.exists() and dest.stat().st_size > 1_000_000):
                tasks.append((url, dest))
    if not tasks:
        return
    print(f"  [DL] Downloading {len(tasks)} multi-subject ds003020 fMRI stories ({', '.join(subs)})...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_download_if_missing, u, d) for u, d in tasks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()


def load_subject_fmri(sub: str, stories: List[str]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for s in stories:
        path = (TANG_DIR / f"{s}.hf5") if sub == "UTS01" else (TANG_DIR / sub / f"{s}.hf5")
        with h5py.File(path, "r") as f:
            arr = np.asarray(f["data"][:], dtype=np.float32)
        # Replace any rare NaNs/Infs in raw preprocessed voxels with 0.0
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        out[s] = arr
    return out


def fit_unsupervised_subject_basis(
    cal_stories: List[str],
    sub_fmri: Dict[str, np.ndarray],
    top_v: int = 6000,
    k_svd: int = 120,
    lags: Tuple[int, ...] = (1, 2, 3, 4),
) -> Dict[str, object]:
    """
    Strictly UNSUPERVISED subject-specific cortical basis fit ONLY on `cal_stories`
    (ZERO language labels, ZERO TEST_STORIES!):
      1. Selects top `top_v` variance voxels strictly on `cal_stories`.
      2. Extracts top `k_svd` spatial eigenmodes via exact truncated `sp_eigh`.
      3. Builds causal HRF-lagged trajectory features `(lags = 1..4 TRs)` + calibration z-stats.
    """
    X_cal_full = np.vstack([sub_fmri[s] for s in cal_stories])
    v_var = np.var(X_cal_full, axis=0)
    sel_v = np.argsort(-v_var)[: min(top_v, X_cal_full.shape[1])]
    X_cal = X_cal_full[:, sel_v].astype(np.float64)
    mu_v = X_cal.mean(axis=0, keepdims=True)
    Xc = X_cal - mu_v

    n_tr, n_v = Xc.shape
    k_use = min(k_svd, n_tr - 2, n_v - 1)
    if n_tr <= n_v:
        G = Xc @ Xc.T
        ev, U = sp_eigh(G, subset_by_index=[n_tr - k_use, n_tr - 1])
        ev = np.maximum(ev[::-1], 1e-8)
        U = U[:, ::-1]
        V_k = (Xc.T @ U) / np.sqrt(ev)[None, :]
    else:
        _, evecs = sp_eigh(Xc.T @ Xc, subset_by_index=[n_v - k_use, n_v - 1])
        V_k = evecs[:, ::-1]

    def _transform_story(s: str) -> np.ndarray:
        Zs = (sub_fmri[s][:, sel_v].astype(np.float64) - mu_v) @ V_k
        return make_hrf_lagged_features(Zs, lags=lags)

    F_cal_by_s = {s: _transform_story(s) for s in cal_stories}
    F_cal_cat = np.vstack([F_cal_by_s[s] for s in cal_stories])
    f_mu = F_cal_cat.mean(0, keepdims=True)
    f_sd = F_cal_cat.std(0, keepdims=True) + 1e-6
    return {
        "sel_v": sel_v,
        "mu_v": mu_v,
        "V_k": V_k,
        "f_mu": f_mu,
        "f_sd": f_sd,
        "lags": lags,
        "transform": lambda s: (_transform_story(s) - f_mu) / f_sd,
    }


def eval_stage3_trajectories(
    yh_by_story: Dict[str, np.ndarray],
    yt_by_story: Dict[str, np.ndarray],
    stories: List[str],
    y_mu_train: np.ndarray,
    k_steps_list: Tuple[int, ...] = (1, 5, 10, 20, 40),
    seed: int = 2026,
) -> Dict[str, object]:
    """
    Audited Stage-3 continuous trajectory evaluation on unseen test stories:
      - Independent within-story circular-shift null (`2,000` draws, ZERO wrap!)
      - Strict within-story 20s bag-of-TRs segment ID (centered strictly by train-only `y_mu_train`)
      - Lean Theorem 5a Matched-Filter Trajectory Accumulation (`K = 1, 5, 10, 20, 40` TRs) with
        exact `replace=False` 20-way AND half-shift null check (`~0.500`!)
      - Lean Theorem 2 Monotone Curvature-Pivot Topic-Shift Detection (`1 - <u_t, b_{t-1}>`).
    """
    circ = pooled_within_story_circular_shift(
        yh_by_story, yt_by_story, stories, y_mu_train, n_draws=2000, min_shift=10, seed=seed
    )
    P_seg, G_seg, _ = build_within_story_segments(yh_by_story, yt_by_story, stories, y_mu_train, seg_len=10)
    seg20 = segment_ident_strict(P_seg, G_seg, seed=123)

    # Theorem 5a trajectory accumulation curve with exact `replace=False` and half-shift null!
    mu = np.ravel(y_mu_train)[None, :]
    rng = np.random.default_rng(seed)
    traj_curve: Dict[str, object] = {}
    for K in k_steps_list:
        U_blks, P_blks, P_null_blks = [], [], []
        for s in stories:
            A = yh_by_story[s] - mu
            B = yt_by_story[s] - mu
            A /= np.linalg.norm(A, axis=1, keepdims=True) + EPS
            B /= np.linalg.norm(B, axis=1, keepdims=True) + EPS
            B_sh = np.roll(B, len(B) // 2, axis=0)
            n_b = len(B) // K
            for b in range(n_b):
                U_blks.append(A[b * K : (b + 1) * K])
                P_blks.append(B[b * K : (b + 1) * K])
                P_null_blks.append(B_sh[b * K : (b + 1) * K])
        N_b = len(U_blks)
        if N_b < 8:
            continue
        U_m = np.stack(U_blks, axis=0).reshape(N_b, -1)
        P_m = np.stack(P_blks, axis=0).reshape(N_b, -1)
        Pn_m = np.stack(P_null_blks, axis=0).reshape(N_b, -1)
        S = (U_m @ P_m.T) / float(K)
        Sn = (U_m @ Pn_m.T) / float(K)
        diag = np.diag(S)
        acc2 = float(np.sum(diag[:, None] > S)) / float(N_b * (N_b - 1))
        acc2_null = float(np.sum(np.diag(Sn)[:, None] > Sn)) / float(N_b * (N_b - 1))

        rec = {
            "K_steps": K,
            "duration_sec": K * 2,
            "n_trajectories": N_b,
            "acc_2way": round(acc2, 4),
            "halfshift_null_2way": round(acc2_null, 4),
        }
        for kw in (10, 20):
            if N_b >= kw:
                hits = []
                for i in range(N_b):
                    others = np.delete(np.arange(N_b), i)
                    for _ in range(150):
                        foils = rng.choice(others, size=kw - 1, replace=False)
                        hits.append(1.0 if diag[i] > float(np.max(S[i, foils])) else 0.0)
                rec[f"acc_{kw}way"] = round(float(np.mean(hits)), 4)
        traj_curve[f"K_{K}_{K * 2}s"] = rec

    # Lean Theorem 2 Monotone Curvature-Pivot (`1 - <u_t, b_{t-1}>`) Topic-Shift Detection
    lam = 0.70
    ps_l, ts_l = [], []
    for s in stories:
        U = yh_by_story[s] - mu
        Y = yt_by_story[s] - mu
        U /= np.linalg.norm(U, axis=1, keepdims=True) + EPS
        Y /= np.linalg.norm(Y, axis=1, keepdims=True) + EPS
        T = len(U)
        bu, by = U[0].copy(), Y[0].copy()
        p_s, t_s = np.zeros(T), np.zeros(T)
        for t in range(1, T):
            p_s[t] = 1.0 - float(np.dot(U[t], bu))
            t_s[t] = 1.0 - float(np.dot(Y[t], by))
            bu = lam * bu + (1.0 - lam) * U[t]
            bu /= np.linalg.norm(bu) + EPS
            by = lam * by + (1.0 - lam) * Y[t]
            by /= np.linalg.norm(by) + EPS
        p_s, t_s = p_s[5:], t_s[5:]
        ps_l.append((p_s - p_s.mean()) / (p_s.std() + 1e-12))
        ts_l.append((t_s - t_s.mean()) / (t_s.std() + 1e-12))
    tot_p = sum(len(x) for x in ts_l)
    obs_piv = sum(float(np.dot(p, t)) for p, t in zip(ps_l, ts_l)) / float(tot_p)
    sh_p = []
    for p, t in zip(ps_l, ts_l):
        vr = np.arange(10, max(11, len(t) - 10))
        sh_p.append(np.array([float(np.dot(p, np.roll(t, int(sh)))) for sh in vr], dtype=np.float64))
    nulls_p = np.zeros(1000, dtype=np.float64)
    for ss in sh_p:
        nulls_p += ss[rng.integers(0, len(ss), size=1000)]
    nulls_p /= float(tot_p)
    piv_res = {
        "monotone_pivot_r": round(obs_piv, 5),
        "circ_z": round(float((obs_piv - nulls_p.mean()) / (nulls_p.std() + 1e-12)), 3),
        "circ_p": round(float((1 + np.sum(nulls_p >= obs_piv)) / 1001.0), 5),
    }

    return {
        "circular_shift": circ,
        "seg20s_bag": seg20,
        "thm5a_trajectory_curve": traj_curve,
        "thm2_monotone_curvature_pivot": piv_res,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT J1] Multi-Human 3-Stage Pure-Physics Alignment (Person B/C -> Main Brain Manifold -> Frozen Language Chart) ===")
    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    all28: List[str] = manifest["stories"]
    train24 = [s for s in all28 if s not in TEST_STORIES]

    # 1. Download UTS02 & UTS03 overlapping calibration + test stories (12 stories each)
    download_subject_stories(("UTS02", "UTS03"), SUB_NEEDED_STORIES)

    atlas = PurePhysics50KAtlas()
    fmri_s1 = load_subject_fmri("UTS01", all28)
    fmri_s2 = load_subject_fmri("UTS02", SUB_NEEDED_STORIES)
    fmri_s3 = load_subject_fmri("UTS03", SUB_NEEDED_STORIES)

    # Verify exact TR length matching across subjects on shared stories
    for s in SUB_NEEDED_STORIES:
        t1, t2, t3 = fmri_s1[s].shape[0], fmri_s2[s].shape[0], fmri_s3[s].shape[0]
        assert t1 == t2 == t3, f"TR mismatch on {s}: UTS01={t1}, UTS02={t2}, UTS03={t3}"
    print(
        f"  Verified exact TR alignment across 3 humans! Voxel dims: "
        f"UTS01={fmri_s1[TEST_STORIES[0]].shape[1]}, UTS02={fmri_s2[TEST_STORIES[0]].shape[1]}, UTS03={fmri_s3[TEST_STORIES[0]].shape[1]}"
    )

    story_S, story_mask = {}, {}
    for s in all28:
        ev = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")
        S, m, _ = build_tr_semantic_series(ev, fmri_s1[s].shape[0], atlas, trim_start_tr=LOCKED_TRIM_TR)
        story_S[s], story_mask[s] = S, m

    # -----------------------------------------------------------------------
    # STAGE 2: Build & FREEZE Main Brain Manifold + Language Chart STRICTLY on Person A (UTS01, 24 stories)!
    # -----------------------------------------------------------------------
    print("\n=== [STAGE 2] Building & FREEZING Main Brain Manifold + Language Chart on Person A (UTS01, 24 train stories) ===")
    lags = (1, 2, 3, 4)
    sel_vox_a, _ = select_train_voxels(train24, fmri_s1, story_S, story_mask, top_v=6000)
    Xa_raw = np.vstack([fmri_s1[s][:, sel_vox_a] for s in train24]).astype(np.float64)
    mu_va = Xa_raw.mean(0, keepdims=True)
    Xa_c = Xa_raw - mu_va
    k_svd_a = 140
    _, evecs_a = sp_eigh(Xa_c.T @ Xa_c, subset_by_index=[Xa_c.shape[1] - k_svd_a, Xa_c.shape[1] - 1])
    V_ka = evecs_a[:, ::-1]

    def _s1_lag_feat(s: str) -> np.ndarray:
        Zs = (fmri_s1[s][:, sel_vox_a].astype(np.float64) - mu_va) @ V_ka
        return make_hrf_lagged_features(Zs, lags=lags)

    Fa_tr_all = {s: _s1_lag_feat(s) for s in train24}
    Fa_te_all = {s: _s1_lag_feat(s) for s in TEST_STORIES}
    Fa_tr_cat = np.vstack([Fa_tr_all[s][story_mask[s]] for s in train24])
    Ya_tr_cat = np.vstack([story_S[s][story_mask[s]] for s in train24])

    fa_mu, fa_sd = Fa_tr_cat.mean(0, keepdims=True), Fa_tr_cat.std(0, keepdims=True) + 1e-6
    Fa_tr_z = (Fa_tr_cat - fa_mu) / fa_sd
    ya_mu = Ya_tr_cat.mean(0, keepdims=True)
    Ya_tr_c = Ya_tr_cat - ya_mu

    # Also build full-TR (unmasked) UTS01 Main Manifold z-series on CAL_STORIES for brain-to-brain sync!
    Fa_cal_z = {s: (Fa_tr_all[s] - fa_mu) / fa_sd for s in CAL_STORIES}
    Fa_te_z = {s: (Fa_te_all[s] - fa_mu) / fa_sd for s in TEST_STORIES}

    # Frozen Stage-2 Chart A: Closed-form GCV Spectral Ridge (`Main Brain -> CC_dirJW_50K`)
    W_main_ridge, a_main, int_main = fit_gcv_ridge(Fa_tr_z, Ya_tr_c, np.geomspace(1e2, 1e7, 25))

    # Frozen Stage-2 Chart B: Single Rigid Orthogonal Rotation `Q* in O(256)` (`Main Brain -> CC_dirJW_50K`)
    D_lang = Ya_tr_c.shape[1]
    _, _, Vt_fa = np.linalg.svd(Fa_tr_z, full_matrices=False)
    P_fa = Vt_fa[:D_lang].T
    R_main_proc, _ = orthogonal_procrustes(row_l2_normalize(Fa_tr_z @ P_fa), row_l2_normalize(Ya_tr_c))

    # Verify Person A (UTS01) native ceiling on the 4 unseen test stories
    yt_test = {s: story_S[s][story_mask[s]] for s in TEST_STORIES}
    yh_a_ridge = {s: Fa_te_z[s][story_mask[s]] @ W_main_ridge + ya_mu for s in TEST_STORIES}
    yh_a_proc = {s: (row_l2_normalize(Fa_te_z[s][story_mask[s]] @ P_fa) @ R_main_proc) + ya_mu for s in TEST_STORIES}
    res_a_ridge = eval_stage3_trajectories(yh_a_ridge, yt_test, TEST_STORIES, ya_mu.ravel())
    res_a_proc = eval_stage3_trajectories(yh_a_proc, yt_test, TEST_STORIES, ya_mu.ravel())
    print(
        f"  UTS01 (Person A Native Ceiling, 24 train stories, alpha={a_main:.0f}, int={int_main}):\n"
        f"    Ridge:     TR_ccos={res_a_ridge['circular_shift']['tr_ccos']:.4f} (z={res_a_ridge['circular_shift']['circ_z']:.2f}) | "
        f"20s 2w={res_a_ridge['thm5a_trajectory_curve']['K_10_20s']['acc_2way']:.3f} | 80s 2w={res_a_ridge['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}\n"
        f"    Procrustes:TR_ccos={res_a_proc['circular_shift']['tr_ccos']:.4f} (z={res_a_proc['circular_shift']['circ_z']:.2f}) | "
        f"20s 2w={res_a_proc['thm5a_trajectory_curve']['K_10_20s']['acc_2way']:.3f} | 80s 2w={res_a_proc['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}"
    )

    # -----------------------------------------------------------------------
    # STAGE 1 -> STAGE 2 -> STAGE 3: Sync Brand-New Humans (UTS02 & UTS03) to Person A's Main Manifold!
    # -----------------------------------------------------------------------
    cal_alpha_grid = np.geomspace(1e1, 1e6, 21)
    sync_results: Dict[str, object] = {}

    for sub_name, sub_fmri in (("UTS02", fmri_s2), ("UTS03", fmri_s3)):
        print(f"\n=== [STAGE 1->2->3] Syncing Unseen Human {sub_name} -> Frozen UTS01 Main Manifold (ZERO Language Labels for {sub_name}!) ===")
        sub_out: Dict[str, object] = {}
        for n_cal in (1, 2, 4, 8):
            c_stories = CAL_STORIES[:n_cal]
            cal_min = sum(sub_fmri[s].shape[0] for s in c_stories) * TR_SEC / 60.0

            # 1. Strictly UNSUPERVISED cortical eigenmode basis for Person B/C fit ONLY on `c_stories`!
            b_basis = fit_unsupervised_subject_basis(c_stories, sub_fmri, top_v=6000, k_svd=120, lags=lags)
            Fb_cal = np.vstack([b_basis["transform"](s) for s in c_stories])
            Fa_cal = np.vstack([Fa_cal_z[s] for s in c_stories])

            # Stage 1A: Exact Closed-Form GCV Functional Alignment `M_{B->A}` (Brain-to-Brain ONLY!)
            M_ba, a_ba, int_ba = fit_gcv_ridge(Fb_cal, Fa_cal, cal_alpha_grid)

            # Stage 1B: Pure Rigid Orthogonal Hyperalignment `Q_{B->A} in O(d_h)` (Brain-to-Brain ONLY!)
            d_hyp = min(180, Fb_cal.shape[1], Fa_cal.shape[1], len(Fb_cal) - 2)
            _, _, Vt_hb = np.linalg.svd(Fb_cal, full_matrices=False)
            _, _, Vt_ha = np.linalg.svd(Fa_cal, full_matrices=False)
            Pb_h, Pa_h = Vt_hb[:d_hyp].T, Vt_ha[:d_hyp].T
            Q_ba, _ = orthogonal_procrustes(row_l2_normalize(Fb_cal @ Pb_h), row_l2_normalize(Fa_cal @ Pa_h))

            # Project Person B/C's 4 COMPLETELY UNSEEN TEST STORIES into Person A's Main Manifold,
            # then through Person A's FROZEN Language Chart (`W_main_ridge` and rigid `R_main_proc`)!
            yh_sync_ridge, yh_sync_double_proc = {}, {}
            for s in TEST_STORIES:
                Fb_te = b_basis["transform"](s)[story_mask[s]]
                # Route 1: Brain-to-Brain GCV Functional Sync -> Frozen UTS01 Language Chart
                Fa_hat = Fb_te @ M_ba
                yh_sync_ridge[s] = Fa_hat @ W_main_ridge + ya_mu
                # Route 2: Pure DOUBLE-ISOMETRY (Rigid O(d) Brain-to-Brain Hyperalignment -> Frozen O(256) Brain-to-Language!)
                Fa_hyp = (row_l2_normalize(Fb_te @ Pb_h) @ Q_ba) @ Pa_h.T
                yh_sync_double_proc[s] = (row_l2_normalize(Fa_hyp @ P_fa) @ R_main_proc) + ya_mu

            res_sr = eval_stage3_trajectories(yh_sync_ridge, yt_test, TEST_STORIES, ya_mu.ravel(), seed=2026 + n_cal)
            res_dp = eval_stage3_trajectories(yh_sync_double_proc, yt_test, TEST_STORIES, ya_mu.ravel(), seed=3026 + n_cal)

            # Direct Head-to-Head Comparator: Native Person B/C From-Scratch Decoder (trained WITH language
            # labels on the exact same `n_cal` stories — NO Main Human Manifold!)
            Fb_cal_m = np.vstack([b_basis["transform"](s)[story_mask[s]] for s in c_stories])
            Yb_cal_m = np.vstack([story_S[s][story_mask[s]] for s in c_stories])
            yb_mu = Yb_cal_m.mean(0, keepdims=True)
            W_nat, _, _ = fit_gcv_ridge(Fb_cal_m, Yb_cal_m - yb_mu, cal_alpha_grid)
            yh_nat = {s: b_basis["transform"](s)[story_mask[s]] @ W_nat + yb_mu for s in TEST_STORIES}
            res_nat = eval_stage3_trajectories(yh_nat, yt_test, TEST_STORIES, yb_mu.ravel(), seed=4026 + n_cal)

            sub_out[f"cal_{n_cal}_stories"] = {
                "n_cal_stories": n_cal,
                "cal_duration_min": round(cal_min, 1),
                "gcv_alpha_b2a": round(a_ba, 2),
                "gcv_interior_b2a": int_ba,
                "stage1_sync_to_frozen_main_ridge": res_sr,
                "stage1_double_rigid_procrustes": res_dp,
                "native_person_from_scratch_with_lang_labels": res_nat,
            }
            print(
                f"  [{sub_name} N_cal={n_cal} ({cal_min:4.1f}m)] "
                f"3-Stage Sync->FrozenMain: z={res_sr['circular_shift']['circ_z']:5.2f} (p={res_sr['circular_shift']['circ_p']:.4f}) | "
                f"20s 2w={res_sr['thm5a_trajectory_curve']['K_10_20s']['acc_2way']:.3f}, 80s 2w={res_sr['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f} | "
                f"DoubleRigidO(d) z={res_dp['circular_shift']['circ_z']:5.2f} (80s 2w={res_dp['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}) | "
                f"vs NativeFromScratch: z={res_nat['circular_shift']['circ_z']:5.2f} (20s 2w={res_nat['thm5a_trajectory_curve']['K_10_20s']['acc_2way']:.3f}, 80s 2w={res_nat['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f})"
            )

        # Negative Control at N_cal = 8: circularly shift calibration stories before Stage-1 sync!
        c8 = CAL_STORIES[:8]
        b8 = fit_unsupervised_subject_basis(c8, sub_fmri, top_v=6000, k_svd=120, lags=lags)
        Fb_shuf = np.vstack([np.roll(b8["transform"](s), len(sub_fmri[s]) // 2, axis=0) for s in c8])
        Fa_c8 = np.vstack([Fa_cal_z[s] for s in c8])
        M_null, _, _ = fit_gcv_ridge(Fb_shuf, Fa_c8, cal_alpha_grid)
        yh_null = {s: (b8["transform"](s)[story_mask[s]] @ M_null) @ W_main_ridge + ya_mu for s in TEST_STORIES}
        res_null = eval_stage3_trajectories(yh_null, yt_test, TEST_STORIES, ya_mu.ravel(), seed=9999)
        sub_out["shifted_calibration_negative_control_8st"] = res_null
        print(
            f"  [{sub_name} SHIFTED-CAL NULL (8st)]: z={res_null['circular_shift']['circ_z']:+5.2f} "
            f"(p={res_null['circular_shift']['circ_p']:.4f}) | 20s 2w={res_null['thm5a_trajectory_curve']['K_10_20s']['acc_2way']:.3f}, "
            f"80s 2w={res_null['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f}"
        )
        sync_results[sub_name] = sub_out

    # -----------------------------------------------------------------------
    # GENERALIZED MULTI-HUMAN CONSENSUS MAIN MANIFOLD TEST (`UTS01 + UTS02` -> Unseen 3rd Human `UTS03`!)
    # -----------------------------------------------------------------------
    print("\n=== [MULTI-HUMAN CONSENSUS] Building 2-Human Generalized Brain Manifold (UTS01 + UTS02) -> Syncing 3rd Human UTS03 ===")
    # Align UTS02 onto UTS01 on CAL_STORIES[:8] -> average brain trajectories to form cleaner 2-Human Consensus Manifold!
    b2_8 = fit_unsupervised_subject_basis(CAL_STORIES[:8], fmri_s2, top_v=6000, k_svd=120, lags=lags)
    M_2to1, _, _ = fit_gcv_ridge(
        np.vstack([b2_8["transform"](s) for s in CAL_STORIES[:8]]),
        np.vstack([Fa_cal_z[s] for s in CAL_STORIES[:8]]),
        cal_alpha_grid,
    )
    # 2-human denoised shared consensus target trajectory on CAL_STORIES (pure brain averaging, zero language labels!)
    F_cons_cal = {s: 0.5 * (Fa_cal_z[s] + b2_8["transform"](s) @ M_2to1) for s in CAL_STORIES[:8]}

    consensus_out: Dict[str, object] = {}
    for n_cal in (2, 4, 8):
        c_st = CAL_STORIES[:n_cal]
        b3 = fit_unsupervised_subject_basis(c_st, fmri_s3, top_v=6000, k_svd=120, lags=lags)
        M_3toCons, _, _ = fit_gcv_ridge(
            np.vstack([b3["transform"](s) for s in c_st]),
            np.vstack([F_cons_cal[s] for s in c_st]),
            cal_alpha_grid,
        )
        yh_3c = {s: (b3["transform"](s)[story_mask[s]] @ M_3toCons) @ W_main_ridge + ya_mu for s in TEST_STORIES}
        res_3c = eval_stage3_trajectories(yh_3c, yt_test, TEST_STORIES, ya_mu.ravel(), seed=7026 + n_cal)
        consensus_out[f"cal_{n_cal}_stories"] = res_3c
        single_z = sync_results["UTS03"][f"cal_{n_cal}_stories"]["stage1_sync_to_frozen_main_ridge"]["circular_shift"]["circ_z"]
        single_80 = sync_results["UTS03"][f"cal_{n_cal}_stories"]["stage1_sync_to_frozen_main_ridge"]["thm5a_trajectory_curve"]["K_40_80s"]["acc_2way"]
        print(
            f"  [UTS03 -> 2-Human Consensus, N_cal={n_cal}] z={res_3c['circular_shift']['circ_z']:.2f} (vs 1-human {single_z:.2f}) | "
            f"20s 2w={res_3c['thm5a_trajectory_curve']['K_10_20s']['acc_2way']:.3f} | "
            f"80s 2w={res_3c['thm5a_trajectory_curve']['K_40_80s']['acc_2way']:.3f} (vs 1-human {single_80:.3f})"
        )

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "OpenNeuro ds003020 Multi-Human (UTS01 -> Main Manifold; Unseen Humans UTS02 & UTS03 synced brain-only -> Frozen CC_dirJW_50K Chart)",
        "test_stories": TEST_STORIES,
        "cal_stories": CAL_STORIES,
        "locked_trim_start_tr": LOCKED_TRIM_TR,
        "stage2_uts01_native_ceiling_24st": {
            "gcv_alpha": round(a_main, 2),
            "gcv_interior": int_main,
            "spectral_ridge": res_a_ridge,
            "rigid_procrustes": res_a_proc,
        },
        "stage1_to_3_cross_human_sync": sync_results,
        "multi_human_consensus_uts01_plus_uts02_to_uts03": consensus_out,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON.name} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
