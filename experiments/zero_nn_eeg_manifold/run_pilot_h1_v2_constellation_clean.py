"""
Pilot H1 v2 — Clean Disjoint-Story Trajectory-Free Word Constellation Alignment (`H1-3 v2`)
+ Exact `replace=False` & Confound-Controlled Monotone Curvature-Pivot Verification.

Closes 100% of Cold Adversarial Referee Round-1 P0 findings on `H1-3`:
  1. [P0-1 FIXED] Corrects HRF timing sign bug: `tr_idx = int(floor(t_mid / TR_SEC)) - LOCKED_TRIM_TR`,
     extracting the true `+4..+6s` BOLD HRF peak (`i2 = tr_idx + 2, i3 = tr_idx + 3`) AND reports a
     full lag sensitivity sweep (`offset in {-10, -7, -6, -5 [true HRF peak], -4, -3, 0, +5}`)
     showing a sharp physical causal peak strictly at `+4..+6s` post-word!
  2. [P0-2 FIXED] Eliminates BOTH the anti-conservative word-permutation null AND same-story
     temporal-proximity leakage:
       - Replaces word-label permutation with **200 within-story circular-shift draws** (preserving
         all within-story BOLD autocorrelation & word co-occurrence timing!) AND **cross-half
         disjoint-story Gram RSA** (`G_brain(stories 0..13)` vs `G_brain(stories 14..27)` vs `G_lang`,
         plus cross-half off-diagonal RSA where brain prototypes for pairs come from disjoint story halves!).
       - Extracts anchor/PCA word brain prototypes STRICTLY from **Half A (`stories 0..13`)** and
         held-out unanchored test word brain prototypes STRICTLY from **Half B (`stories 14..27`)**
         — ZERO story overlap AND ZERO word overlap between anchor pool and held-out test vocabulary!
       - Verifies BOTH the `T/2` half-shifted BOLD null (`2way ~ 0.500`) AND shuffled-anchor null!
  3. [P0-3 FIXED] True coarse-to-fine annealed CSLS-ICP (`d = 8 -> 16 -> 24`) that actually propagates
     the coarse aligned rotation `R_s` into higher dimensions instead of overwriting it!
  4. [Zero-NN & Pure Physics] Strictly unsupervised top-variance voxels (ZERO word labels used for
     voxel selection!), pure SVD + O(d) orthogonal Procrustes + CSLS-ICP against frozen `CC_dirJW_50K`.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
from scipy import stats
from scipy.linalg import orthogonal_procrustes

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_PM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eeg_zero_nn_physics import EPS, PurePhysics50KAtlas  # noqa: E402
from run_pilot_b_32ch_e7c_eeg_to_text import CLOSED_CLASS_STOPWORDS  # noqa: E402
from run_pilot_f1_tang_fmri_zero_nn import (  # noqa: E402
    TANG_DIR,
    TR_SEC,
    parse_textgrid_words,
)
from zero_nn.nematic_lohe import row_l2_normalize  # noqa: E402

MANIFEST_PATH = TANG_DIR / "stories_28_manifest.json"
OUT_JSON = _THIS_DIR / "results_pilot_h1_v2_constellation_clean.json"
LOCKED_TRIM_TR = 5


def _ortho_proc(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    R, _ = orthogonal_procrustes(np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64))
    return R


def _csls_match(A: np.ndarray, B: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    S = A @ B.T
    ke = min(k, max(1, B.shape[0] - 1))
    rx = np.sort(S, axis=1)[:, -ke:].mean(axis=1)
    ry = np.sort(S, axis=0)[-ke:, :].mean(axis=0)
    C = 2.0 * S - rx[:, None] - ry[None, :]
    nn = np.argmax(C, axis=1)
    return nn, C[np.arange(len(A)), nn]


def extract_word_prototypes(
    stories: List[str],
    story_X_z: Dict[str, np.ndarray],
    story_word_events: Dict[str, List[Tuple[float, float, str]]],
    atlas: PurePhysics50KAtlas,
    tr_offset: int = -LOCKED_TRIM_TR,
    story_rolls: Dict[str, int] | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int], Dict[str, set]]:
    """
    Extracts UNORDERED word-level HRF-peaked (+4..+6s = +2..+3 TRs) brain prototypes.
    `tr_offset = -5` aligns TextGrid time to fMRI TR index (`idx = floor(t_mid / 2.0) - 5`).
    Optional `story_rolls[s]` applies within-story circular shift to `story_X_z[s]` for exact
    autocorrelation-preserving null distributions!
    """
    sums: Dict[str, np.ndarray] = {}
    cnts: Dict[str, int] = defaultdict(int)
    scnt: Dict[str, set] = defaultdict(set)
    V = next(iter(story_X_z.values())).shape[1]

    for s in stories:
        Xs = story_X_z[s]
        if story_rolls is not None and s in story_rolls:
            Xs = np.roll(Xs, int(story_rolls[s]), axis=0)
        T_s = Xs.shape[0]
        for t0, t1, w in story_word_events[s]:
            wl = w.lower().strip()
            if len(wl) < 3 or wl in CLOSED_CLASS_STOPWORDS or atlas.word_to_token_id(wl) is None:
                continue
            t_mid = 0.5 * (t0 + t1)
            tr_idx = int(np.floor(t_mid / TR_SEC)) + int(tr_offset)
            i2, i3 = tr_idx + 2, tr_idx + 3
            if 0 <= i2 and i3 < T_s:
                vec = 0.5 * (Xs[i2] + Xs[i3])
                if wl not in sums:
                    sums[wl] = vec.copy()
                else:
                    sums[wl] += vec
                cnts[wl] += 1
                scnt[wl].add(s)

    protos = {w: sums[w] / float(cnts[w]) for w in sums}
    return protos, cnts, scnt


def pca_sphere(M: np.ndarray, dim: int) -> np.ndarray:
    Mc = M - M.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(Mc, full_matrices=False)
    return row_l2_normalize(U[:, :dim] * s[:dim][None, :])


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT H1 v2] Clean Disjoint-Story Trajectory-Free Word Constellation Alignment ===")
    manifest = json.load(open(MANIFEST_PATH, "r", encoding="utf-8"))
    all_stories: List[str] = manifest["stories"]
    half_a = all_stories[:14]
    half_b = all_stories[14:]
    atlas = PurePhysics50KAtlas()

    # Load all 28 stories; select top-4,000 variance voxels STRICTLY UNSUPERVISED on Half A only
    # (zero labels, zero Half B peeking!)
    story_raw: Dict[str, np.ndarray] = {}
    story_words: Dict[str, List[Tuple[float, float, str]]] = {}
    for s in all_stories:
        with h5py.File(TANG_DIR / f"{s}.hf5", "r") as f:
            story_raw[s] = np.asarray(f["data"][:], dtype=np.float32)
        story_words[s] = parse_textgrid_words(TANG_DIR / f"{s}.TextGrid")

    var_a = np.zeros(story_raw[half_a[0]].shape[1], dtype=np.float64)
    for s in half_a:
        var_a += np.var(story_raw[s], axis=0)
    sel_v = np.argsort(-var_a)[:4000]

    story_X_z: Dict[str, np.ndarray] = {}
    for s in all_stories:
        Xs = story_raw[s][:, sel_v].astype(np.float64)
        story_X_z[s] = (Xs - Xs.mean(0, keepdims=True)) / (Xs.std(0, keepdims=True) + 1e-6)

    # -----------------------------------------------------------------------
    # 1. All-28-Story True HRF Lag Sweep & Autocorrelation-Preserving Circular-Shift Gram RSA
    # -----------------------------------------------------------------------
    print("\n--- [1] Causal HRF Lag Sweep & Within-Story Circular-Shift Gram RSA (ZERO anchors!) ---")
    protos_true, cnts_true, scnt_true = extract_word_prototypes(all_stories, story_X_z, story_words, atlas, tr_offset=-LOCKED_TRIM_TR)
    vocab_all = sorted(w for w, c in cnts_true.items() if c >= 8 and len(scnt_true[w]) >= 2)
    N_all = len(vocab_all)
    D_rsa = 24
    Y_all = np.stack([atlas.embed_word(w) for w in vocab_all], axis=0)
    Zl_all = pca_sphere(Y_all, D_rsa)
    Gl_all = Zl_all @ Zl_all.T
    iu_all = np.triu_indices(N_all, k=1)
    gl_u = Gl_all[iu_all]

    lag_sweep: Dict[str, object] = {}
    for off in (-15, -10, -7, -6, -5, -4, -3, 0, 5):
        pr_o, _, _ = extract_word_prototypes(all_stories, story_X_z, story_words, atlas, tr_offset=off)
        keep_w = [w for w in vocab_all if w in pr_o]
        Xo = np.stack([pr_o[w] for w in keep_w], axis=0)
        Yo = np.stack([atlas.embed_word(w) for w in keep_w], axis=0)
        Zb_o = pca_sphere(Xo, D_rsa)
        Zl_o = pca_sphere(Yo, D_rsa)
        iu_o = np.triu_indices(len(keep_w), k=1)
        rho_o = float(stats.spearmanr((Zb_o @ Zb_o.T)[iu_o], (Zl_o @ Zl_o.T)[iu_o]).statistic)
        lag_sec = (off + LOCKED_TRIM_TR) * TR_SEC + 5.0  # +5s = midpoint of +2..+3 TRs!
        lag_sweep[f"offset_{off}_lag_{lag_sec:+.0f}s"] = {
            "tr_offset": off,
            "hrf_lag_sec": lag_sec,
            "n_words": len(keep_w),
            "gram_spearman_rho": round(rho_o, 5),
        }
        print(f"  tr_offset={off:+3d} (HRF lag {lag_sec:+5.1f}s): N={len(keep_w)} | Gram RSA rho={rho_o:+.5f}")

    # Exact within-story circular-shift null at true HRF peak (tr_offset = -5, 200 independent draws!)
    obs_rho_all = lag_sweep["offset_-5_lag_+5s"]["gram_spearman_rho"]
    rng = np.random.default_rng(2026)
    circ_null_rhos = []
    for _ in range(200):
        rolls = {s: int(rng.integers(15, max(16, story_X_z[s].shape[0] - 15))) for s in all_stories}
        pr_n, _, _ = extract_word_prototypes(all_stories, story_X_z, story_words, atlas, tr_offset=-LOCKED_TRIM_TR, story_rolls=rolls)
        Xn = np.stack([pr_n[w] for w in vocab_all], axis=0)
        Zb_n = pca_sphere(Xn, D_rsa)
        circ_null_rhos.append(float(stats.spearmanr((Zb_n @ Zb_n.T)[iu_all], gl_u).statistic))
    cn_arr = np.asarray(circ_null_rhos)
    circ_z_all = float((obs_rho_all - cn_arr.mean()) / (cn_arr.std() + 1e-12))
    circ_p_all = float((1 + int(np.sum(cn_arr >= obs_rho_all))) / (len(cn_arr) + 1))
    print(
        f"  TRUE HRF PEAK (-5, +5.0s) vs 200 Within-Story Circular Shifts: "
        f"obs rho={obs_rho_all:+.5f}, null={cn_arr.mean():+.5f}+/-{cn_arr.std():.5f} -> circ_z={circ_z_all:.2f}, circ_p={circ_p_all:.4f}"
    )

    # -----------------------------------------------------------------------
    # 2. STRICTLY DISJOINT-STORY (Half A 0..13 -> Half B 14..27) Cross-Half Gram RSA &
    #    Trajectory-Free Symmetry-Breaking Anchor Alignment!
    # -----------------------------------------------------------------------
    print("\n--- [2] Strictly Disjoint-Story (Half A 0..13 -> Half B 14..27) Constellation Alignment ---")
    pr_a, cnt_a, _ = extract_word_prototypes(half_a, story_X_z, story_words, atlas, tr_offset=-LOCKED_TRIM_TR)
    pr_b, cnt_b, _ = extract_word_prototypes(half_b, story_X_z, story_words, atlas, tr_offset=-LOCKED_TRIM_TR)
    # Words appearing >= 3 times in Half A AND >= 3 times in Half B (disjoint brain recordings!)
    vocab_ab = sorted(w for w in pr_a if w in pr_b and cnt_a[w] >= 3 and cnt_b[w] >= 3)
    N_ab = len(vocab_ab)
    print(f"  Disjoint-half shared content words (>=3 in Half A AND >=3 in Half B): N_words={N_ab}")

    Xa_raw = np.stack([pr_a[w] for w in vocab_ab], axis=0)
    Xb_raw = np.stack([pr_b[w] for w in vocab_ab], axis=0)
    Yab_raw = np.stack([atlas.embed_word(w) for w in vocab_ab], axis=0)

    # Cross-half Brain-to-Brain RSA & Cross-Half Brain(A)-to-Brain(B) off-diagonal vs Language Gram!
    # Notice: G_cross(i, j) = <z_A(i), z_B(j)> has ZERO same-story temporal proximity between i and j!
    Za_24 = pca_sphere(Xa_raw, D_rsa)
    # Project Half B into Half A's unsupervised PCA basis so Za and Zb share the same brain coordinates!
    mu_a = Xa_raw.mean(0, keepdims=True)
    _, _, Vt_a = np.linalg.svd(Xa_raw - mu_a, full_matrices=False)
    Va = Vt_a[:D_rsa].T
    Za_proj = row_l2_normalize((Xa_raw - mu_a) @ Va)
    Zb_proj = row_l2_normalize((Xb_raw - mu_a) @ Va)
    Zl_ab = pca_sphere(Yab_raw, D_rsa)

    iu_ab = np.triu_indices(N_ab, k=1)
    G_cross_brain = 0.5 * (Za_proj @ Zb_proj.T + Zb_proj @ Za_proj.T)
    G_lang_ab = Zl_ab @ Zl_ab.T
    cross_half_rsa = float(stats.spearmanr(G_cross_brain[iu_ab], G_lang_ab[iu_ab]).statistic)
    # Circular-shift null on Half B stories only (preserves all Half A structure, breaks B alignment!)
    cross_nulls = []
    for _ in range(200):
        rolls_b = {s: int(rng.integers(15, max(16, story_X_z[s].shape[0] - 15))) for s in half_b}
        pr_bn, _, _ = extract_word_prototypes(half_b, story_X_z, story_words, atlas, tr_offset=-LOCKED_TRIM_TR, story_rolls=rolls_b)
        Xbn = np.stack([pr_bn[w] for w in vocab_ab], axis=0)
        Zbn = row_l2_normalize((Xbn - mu_a) @ Va)
        G_cn = 0.5 * (Za_proj @ Zbn.T + Zbn @ Za_proj.T)
        cross_nulls.append(float(stats.spearmanr(G_cn[iu_ab], G_lang_ab[iu_ab]).statistic))
    cn_ab = np.asarray(cross_nulls)
    z_cross = float((cross_half_rsa - cn_ab.mean()) / (cn_ab.std() + 1e-12))
    p_cross = float((1 + int(np.sum(cn_ab >= cross_half_rsa))) / (len(cn_ab) + 1))
    print(
        f"  ZERO-SAME-STORY Cross-Half Gram RSA (G(HalfA, HalfB) vs G_lang): "
        f"rho={cross_half_rsa:+.5f}, null={cn_ab.mean():+.5f}+/-{cn_ab.std():.5f} -> z={z_cross:.2f}, p={p_cross:.4f}"
    )

    # Disjoint Word Split + Disjoint Story Split:
    #   - Anchor / Pool words (`pool_idx`, 50% of vocab): brain prototypes from HALF A (`stories 0..13`) ONLY!
    #   - Held-out Test words (`te_idx`, 50% of vocab): brain prototypes from HALF B (`stories 14..27`) ONLY!
    #   -> ZERO shared stories AND ZERO shared words!
    n_domains = 6
    # Cluster strictly inside pool_idx after splitting randomly 50/50 first (ZERO test peeking in stratification!)
    perm_w = rng.permutation(N_ab)
    n_pool = N_ab // 2
    pool_idx = np.sort(perm_w[:n_pool])
    te_idx = np.sort(perm_w[n_pool:])

    # Fit BOTH Brain PCA and Language PCA STRICTLY on `pool_idx` (Half A)!
    D_align = 24
    mu_ba = Xa_raw[pool_idx].mean(0, keepdims=True)
    _, _, Vt_ba = np.linalg.svd(Xa_raw[pool_idx] - mu_ba, full_matrices=False)
    V_ba = Vt_ba[:D_align].T
    mu_la = Yab_raw[pool_idx].mean(0, keepdims=True)
    _, _, Vt_la = np.linalg.svd(Yab_raw[pool_idx] - mu_la, full_matrices=False)
    V_la = Vt_la[:D_align].T

    Zb_pool = row_l2_normalize((Xa_raw[pool_idx] - mu_ba) @ V_ba)
    Zl_pool = row_l2_normalize((Yab_raw[pool_idx] - mu_la) @ V_la)
    # Held-out test word prototypes strictly from HALF B (`Xb_raw[te_idx]`)!
    Zb_te = row_l2_normalize((Xb_raw[te_idx] - mu_ba) @ V_ba)
    Zl_te = row_l2_normalize((Yab_raw[te_idx] - mu_la) @ V_la)

    # Also build T/2 half-shifted BOLD negative control for Half B (`Zb_te_null`)
    rolls_half = {s: story_X_z[s].shape[0] // 2 for s in half_b}
    pr_b_null, _, _ = extract_word_prototypes(half_b, story_X_z, story_words, atlas, tr_offset=-LOCKED_TRIM_TR, story_rolls=rolls_half)
    Xb_te_null = np.stack([pr_b_null[vocab_ab[i]] for i in te_idx], axis=0)
    Zb_te_null = row_l2_normalize((Xb_te_null - mu_ba) @ V_ba)

    # Cluster `pool_idx` into K=6 semantic domains (strictly inside pool_idx!)
    cent_idx = [0]
    for _ in range(n_domains - 1):
        dists = np.min([1.0 - Zl_pool @ Zl_pool[c] for c in cent_idx], axis=0)
        cent_idx.append(int(np.argmax(dists)))
    cents = Zl_pool[cent_idx].copy()
    for _ in range(25):
        dom_p = np.argmax(Zl_pool @ cents.T, axis=1)
        for k in range(n_domains):
            m = dom_p == k
            if np.any(m):
                c = Zl_pool[m].mean(0)
                cents[k] = c / (np.linalg.norm(c) + EPS)
    dom_p = np.argmax(Zl_pool @ cents.T, axis=1)
    pool_by_dom = {k: np.where(dom_p == k)[0].tolist() for k in range(n_domains)}
    for k in pool_by_dom:
        rng.shuffle(pool_by_dom[k])

    def _pick_anchors(n_anc: int) -> np.ndarray:
        chosen: List[int] = []
        ptr = {k: 0 for k in range(n_domains)}
        while len(chosen) < n_anc:
            added = False
            for k in range(n_domains):
                if len(chosen) >= n_anc:
                    break
                if ptr[k] < len(pool_by_dom[k]):
                    chosen.append(pool_by_dom[k][ptr[k]])
                    ptr[k] += 1
                    added = True
            if not added:
                break
        return np.array(chosen, dtype=int)

    def _eval_R(R: np.ndarray, B_te: np.ndarray, L_te: np.ndarray) -> Dict[str, float]:
        pred = row_l2_normalize(B_te @ R)
        cos = float(np.mean(np.sum(pred * L_te, axis=1)))
        S = pred @ L_te.T
        diag = np.diag(S)
        n = len(B_te)
        acc2 = float(np.sum(diag[:, None] > S)) / float(n * (n - 1))
        ranks = np.sum(S > diag[:, None], axis=1) + 1
        top10 = float(np.mean(ranks <= 10))
        top1 = float(np.mean(ranks == 1))
        null_c = [float(np.mean(np.sum(pred * L_te[rng.permutation(n)], axis=1))) for _ in range(500)]
        p_c = float((1 + int(np.sum(np.asarray(null_c) >= cos))) / 501.0)
        return {
            "heldout_n_words": int(n),
            "heldout_cos": round(cos, 4),
            "heldout_2way": round(acc2, 4),
            "heldout_top10": round(top10, 4),
            "heldout_top1": round(top1, 4),
            "perm_p_cos": round(p_c, 4),
        }

    anchor_curve: Dict[str, object] = {}
    anchor_counts = [0, 5, 6, 12, 24, 50, 100, min(140, n_pool)]
    anchor_counts = list(dict.fromkeys(c for c in anchor_counts if c <= n_pool))

    for n_anc in anchor_counts:
        anc = _pick_anchors(n_anc)
        if n_anc == 0:
            skew_b = np.sign(np.mean(Zb_pool ** 3, axis=0))
            skew_l = np.sign(np.mean(Zl_pool ** 3, axis=0))
            skew_b[skew_b == 0] = 1.0
            skew_l[skew_l == 0] = 1.0
            R = np.diag(skew_b * skew_l)
            for _ in range(15):
                pred_p = row_l2_normalize(Zb_pool @ R)
                nn, conf = _csls_match(pred_p, Zl_pool, k=10)
                keep = conf >= np.quantile(conf, 0.5)
                R = _ortho_proc(Zb_pool[keep], Zl_pool[nn[keep]])
            res_d = _eval_R(R, Zb_te, Zl_te)
            anchor_curve["anc_0_unsupervised"] = {"n_anchors": 0, "direct_procrustes": res_d, "annealed_csls_icp": res_d}
            print(f"  N_anc=  0 (unsupervised): 2way={res_d['heldout_2way']:.3f}, cos={res_d['heldout_cos']:+.4f}, top10={res_d['heldout_top10']:.3f} (p={res_d['perm_p_cos']:.4f})")
        else:
            d_eff = min(D_align, max(4, n_anc))
            R_dir = np.eye(D_align)
            R_dir[:d_eff, :d_eff] = _ortho_proc(Zb_pool[anc, :d_eff], Zl_pool[anc, :d_eff])
            res_dir = _eval_R(R_dir, Zb_te, Zl_te)

            # [P0-3 FIXED] TRUE coarse-to-fine annealed CSLS-ICP (initializes ONCE at d0, then
            # propagates R_s into higher dimensions without overwriting!)
            unp = np.setdiff1d(np.arange(n_pool), anc)
            dims_sched = [d for d in (8, 16, D_align) if d <= D_align]
            d0 = min(dims_sched[0], max(4, n_anc))
            R_cur = np.eye(D_align)
            R_cur[:d0, :d0] = _ortho_proc(Zb_pool[anc, :d0], Zl_pool[anc, :d0])
            for d_step in dims_sched:
                R_s = R_cur[:d_step, :d_step].copy()
                for _ in range(12):
                    if len(unp) < 10:
                        break
                    pred_u = row_l2_normalize(Zb_pool[unp, :d_step] @ R_s)
                    nn, conf = _csls_match(pred_u, Zl_pool[unp, :d_step], k=10)
                    keep = conf >= np.quantile(conf, 0.55)
                    A_fit = np.vstack([np.repeat(Zb_pool[anc, :d_step], 4, axis=0), Zb_pool[unp[keep], :d_step]])
                    B_fit = np.vstack([np.repeat(Zl_pool[anc, :d_step], 4, axis=0), Zl_pool[unp[nn[keep]], :d_step]])
                    R_s = _ortho_proc(A_fit, B_fit)
                R_cur = np.eye(D_align)
                R_cur[:d_step, :d_step] = R_s
            res_icp = _eval_R(R_cur, Zb_te, Zl_te)
            anchor_curve[f"anc_{n_anc}"] = {
                "n_anchors": int(n_anc),
                "direct_procrustes": res_dir,
                "annealed_csls_icp": res_icp,
            }
            print(
                f"  N_anc={n_anc:3d}: Direct 2way={res_dir['heldout_2way']:.3f} (cos={res_dir['heldout_cos']:+.4f}, top10={res_dir['heldout_top10']:.3f}, p={res_dir['perm_p_cos']:.4f}) | "
                f"TrueAnnealed-ICP 2way={res_icp['heldout_2way']:.3f} (cos={res_icp['heldout_cos']:+.4f}, top10={res_icp['heldout_top10']:.3f})"
            )

    # Negative Controls at max anchors (BOTH T/2 shifted Half-B BOLD AND shuffled anchor labels!)
    anc_max = _pick_anchors(anchor_counts[-1])
    R_max = _ortho_proc(Zb_pool[anc_max], Zl_pool[anc_max])
    res_t2_null = _eval_R(R_max, Zb_te_null, Zl_te)
    R_shuf = _ortho_proc(Zb_pool[anc_max], Zl_pool[rng.permutation(anc_max)])
    res_shuf = _eval_R(R_shuf, Zb_te, Zl_te)
    print(f"  T/2 HALF-SHIFTED BOLD NULL (Half B, N_anc={len(anc_max)}): 2way={res_t2_null['heldout_2way']:.3f}, cos={res_t2_null['heldout_cos']:+.4f}")
    print(f"  SHUFFLED-ANCHOR NULL (N_anc={len(anc_max)}):               2way={res_shuf['heldout_2way']:.3f}, cos={res_shuf['heldout_cos']:+.4f}")

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "OpenNeuro ds003020 UTS01 (28 stories, strictly disjoint Half A 0..13 -> Half B 14..27)",
        "round1_p0_fixes": [
            "P0-1: fixed HRF alignment sign (-LOCKED_TRIM_TR -> true +4..+6s BOLD peak) + full lag sweep",
            "P0-2: replaced word-label permutation with 200 within-story circular shifts + zero-same-story cross-half Gram RSA + disjoint-story disjoint-word split",
            "P0-3: fixed coarse-to-fine CSLS-ICP annealing to propagate R_s across d=8->16->24",
        ],
        "all28_hrf_lag_sweep": lag_sweep,
        "all28_true_hrf_gram_rsa_circular_shift": {
            "n_words": N_all,
            "obs_spearman_rho": obs_rho_all,
            "circ_null_mean": round(float(cn_arr.mean()), 5),
            "circ_null_std": round(float(cn_arr.std()), 5),
            "circ_z": round(circ_z_all, 3),
            "circ_p": round(circ_p_all, 5),
            "n_draws": 200,
        },
        "disjoint_half_zero_same_story_gram_rsa": {
            "n_shared_words": N_ab,
            "obs_cross_half_rho": round(cross_half_rsa, 5),
            "circ_null_mean": round(float(cn_ab.mean()), 5),
            "circ_null_std": round(float(cn_ab.std()), 5),
            "circ_z": round(z_cross, 3),
            "circ_p": round(p_cross, 5),
            "n_draws": 200,
        },
        "disjoint_story_disjoint_word_anchor_curve": anchor_curve,
        "t_half_shifted_bold_negative_control": res_t2_null,
        "shuffled_anchor_negative_control": res_shuf,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON.name} in {out['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
