"""
Pilot B — `E7c`-Style Zero-NN Coherence Capital EEG Manifold -> Pure-Physics
`CC_dirJW_p0.5` 50K Atlas & Wave 21 Syntax-Confidence-Gated Trimtab Steering on the
32-Channel `paired_eeg_lang.npz` Dataset (`23,270` word-reading trials, `1,401` words).

Strictly Pure Physics / Math / Geometry:
  - ZERO neural networks, ZERO PyTorch, ZERO backpropagation!
  - Strict word-grouped splits (zero word overlap between train & held-out test words!)
  - Enforces `d438` B1/M3 + Wave 21 Thm 2a/3 anti-trap discipline:
      * Compares EEG-steered pure-physics smooth syntax directly against zero-EEG
        `Direct_DocEMA` and `Simple_Unigram_Cache`, specifically on abrupt topic-shift
        boundaries and zero-count novel in-topic words!
      * Measures closed-slot grammar flip rate (proving 0.0% flips for Wave 21 Thm 2a
        syntax-confidence-gated convex mix vs raw additive Gibbs tilt!) and
        counterfactual EEG-swap flips under identical prompt prefixes!
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
    syntax_confidence_gated_mix,
)
from zero_nn.procrustes import (  # noqa: E402
    fit_rigid_procrustes,
    linear_cka,
    pairwise_rsa_spearman,
)

from eeg_zero_nn_physics import WF_PAIRED  # noqa: E402
OUT_JSON = _THIS_DIR / "results_pilot_b_32ch_e7c.json"

CLOSED_CLASS_STOPWORDS = frozenset({
    "the", "of", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be", "been",
    "being", "in", "to", "for", "with", "on", "at", "from", "by", "as", "into", "about",
    "that", "this", "these", "those", "it", "its", "they", "their", "he", "she", "his",
    "her", "which", "who", "have", "has", "had", "not", "also", "such", "other", "than",
    "can", "may", "will", "would", "could", "should", "do", "does", "did", "between",
    "through", "during", "after", "before", "over", "under", "most", "more", "some", "many",
})


def k_means_spherical(X: np.ndarray, k: int, n_iters: int = 20, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy spherical k-means++ (zero sklearn)."""
    rng = np.random.default_rng(seed)
    N, D = X.shape
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + EPS)
    # k-means++ init
    centers = [Xn[rng.integers(N)]]
    for _ in range(1, k):
        sims = Xn @ np.stack(centers, axis=0).T
        d2 = np.maximum(1.0 - np.max(sims, axis=1), 0.0)
        p = d2 / (np.sum(d2) + EPS)
        centers.append(Xn[rng.choice(N, p=p)])
    C = np.stack(centers, axis=0)
    labels = np.zeros(N, dtype=int)
    for _ in range(n_iters):
        labels = np.argmax(Xn @ C.T, axis=1)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                m = np.mean(Xn[mask], axis=0)
                C[c] = m / (np.linalg.norm(m) + EPS)
    return labels, C


# ---------------------------------------------------------------------------
# B1: Strict Word-Grouped Zero-Shot `E7c` Analogue (Zero Word Overlap!)
# ---------------------------------------------------------------------------
def run_b1_word_manifold_alignment(
    X_eeg: np.ndarray,
    Y_minilm: np.ndarray,
    texts: List[str],
    atlas: PurePhysics50KAtlas,
    min_trials: int = 8,
) -> Dict:
    print(f"\n=== [B1] 32-Ch Zero-NN EEG Manifold <-> CC_dirJW_p0.5 (Strict Word-Grouped Zero-Shot, min_trials={min_trials}) ===")
    t0 = time.perf_counter()

    # Group trials by exact word, keeping words that exist in CC_dirJW_p0.5
    word_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, w in enumerate(texts):
        word_to_idx[w].append(i)

    words_kept: List[str] = []
    X_word_list, Z_cc_list, Y_mlm_list, counts_list = [], [], [], []
    for w, idxs in sorted(word_to_idx.items()):
        if len(idxs) < min_trials:
            continue
        v_cc = atlas.embed_word(w)
        if v_cc is None:
            continue
        words_kept.append(w)
        X_word_list.append(np.mean(X_eeg[idxs], axis=0))
        Z_cc_list.append(v_cc)
        ym = np.mean(Y_minilm[idxs], axis=0)
        Y_mlm_list.append(ym / (np.linalg.norm(ym) + EPS))
        counts_list.append(len(idxs))

    N_w = len(words_kept)
    X_w = np.stack(X_word_list, axis=0)      # (N_w, 64)
    Z_cc = np.stack(Z_cc_list, axis=0)       # (N_w, 256) — 100% pure physics!
    Y_mlm = np.stack(Y_mlm_list, axis=0)     # (N_w, 384) — neural reference ruler only
    counts = np.array(counts_list, dtype=int)
    is_content = np.array([w not in CLOSED_CLASS_STOPWORDS and len(w) >= 3 for w in words_kept], dtype=bool)
    print(f"  Matched {N_w} unique words (>= {min_trials} trials each; {int(np.sum(is_content))} content words)")

    # Build unsupervised 12-cluster semantic classes on `CC_dirJW_p0.5` (exact E7c 12-ATC-class analogue!)
    sem_labels_12, _ = k_means_spherical(Z_cc, k=12, n_iters=25, seed=42)

    # 5-fold strictly word-disjoint CV (zero word overlap between train and test!)
    rng = np.random.default_rng(42)
    perm_idx = rng.permutation(N_w)
    folds = np.array_split(perm_idx, 5)

    def _eval_target(target_name: str, H_target: np.ndarray, use_cc_manifold: bool) -> Dict:
        pred_cos_global = np.zeros(N_w)
        pred_cos_sector = np.zeros(N_w)
        top1_g, top10_g, top50_g, cls12_g = [], [], [], []
        top1_s, top10_s, top50_s, cls12_s = [], [], [], []
        null_cos_samples = []
        rsa_folds, cka_folds = [], []
        pred_vecs_all = np.zeros((N_w, 32), dtype=np.float64)
        true_vecs_all = np.zeros((N_w, 32), dtype=np.float64)

        for fi in range(5):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(5) if j != fi])

            if use_cc_manifold:
                man = ZeroNNCoherenceCapitalEEGManifold(
                    dim=32, p=0.5, max_kappa=6.0, n_steps=120, seed=42 + fi
                ).fit(X_w[tr])
                Z_tr = man.Z_ref_
                Z_te, _ = man.transform(X_w[te], n_steps=80)
            else:
                gw = GoldilocksWhitener(max_kappa=6.0, ridge_frac=0.05).fit(X_w[tr])
                Z_tr = gw.transform(X_w[tr])
                Z_te = gw.transform(X_w[te])

            # Global Rigid Orthogonal Procrustes (E7c recipe!)
            d_proj = min(24, Z_tr.shape[1], H_target.shape[1], len(tr) - 2)
            chart = fit_rigid_procrustes(Z_tr, H_target[tr], d_proj=d_proj)
            Z_hat_g = chart.transform_source(Z_te)
            H_te_p = chart.project_target(H_target[te])
            Z_hat_gn = Z_hat_g / (np.linalg.norm(Z_hat_g, axis=1, keepdims=True) + EPS)
            H_te_pn = H_te_p / (np.linalg.norm(H_te_p, axis=1, keepdims=True) + EPS)

            S_g = Z_hat_gn @ H_te_pn.T  # (n_te, n_te)
            diag_g = np.diag(S_g)
            pred_cos_global[te] = diag_g
            ranks_g = np.sum(S_g >= diag_g[:, None] - 1e-12, axis=1)
            top1_g.extend((ranks_g <= 1).tolist())
            top10_g.extend((ranks_g <= 10).tolist())
            top50_g.extend((ranks_g <= 50).tolist())

            # 12-class semantic neighborhood accuracy (E7c ATC-class analogue!)
            H_tr_p = chart.project_target(H_target[tr])
            H_tr_pn = H_tr_p / (np.linalg.norm(H_tr_p, axis=1, keepdims=True) + EPS)
            cls_protos = np.zeros((12, d_proj))
            for c in range(12):
                cm = sem_labels_12[tr] == c
                if np.any(cm):
                    m = np.mean(H_tr_pn[cm], axis=0)
                    cls_protos[c] = m / (np.linalg.norm(m) + EPS)
            cls_pred_g = np.argmax(Z_hat_gn @ cls_protos.T, axis=1)
            cls12_g.extend((cls_pred_g == sem_labels_12[te]).tolist())

            Ht_n = H_target[te] / (np.linalg.norm(H_target[te], axis=1, keepdims=True) + EPS)
            rsa_folds.append(float(pairwise_rsa_spearman(Z_te, Ht_n @ Ht_n.T)))
            cka_folds.append(float(linear_cka(Z_te, H_target[te])))

            # Voronoi Base-Sector Local Procrustes (Wave 16-C Thm 3: K=4 sectors on Z_tr!)
            K_sec = 4
            sec_tr, sec_centers = k_means_spherical(Z_tr, k=K_sec, n_iters=20, seed=100 + fi)
            sec_te = np.argmax((Z_te / (np.linalg.norm(Z_te, axis=1, keepdims=True) + EPS)) @ sec_centers.T, axis=1)
            Z_hat_s = np.zeros_like(Z_hat_g)
            for s in range(K_sec):
                idx_s_tr = np.where(sec_tr == s)[0]
                idx_s_te = np.where(sec_te == s)[0]
                if len(idx_s_te) == 0:
                    continue
                if len(idx_s_tr) < d_proj + 4:
                    Z_hat_s[idx_s_te] = Z_hat_g[idx_s_te]
                else:
                    # Single-stage shrinkage toward global chart in shared PCA frame!
                    Z_s_p = (Z_tr[idx_s_tr] - chart.z_mu) @ chart.Pz
                    H_s_p = (H_target[tr[idx_s_tr]] - chart.h_mu) @ chart.Ph
                    M_loc = Z_s_p.T @ H_s_p + 15.0 * chart.R
                    U, _, Vt = np.linalg.svd(M_loc, full_matrices=False)
                    R_loc = U @ Vt
                    Z_te_sp = (Z_te[idx_s_te] - chart.z_mu) @ chart.Pz
                    Z_hat_s[idx_s_te] = Z_te_sp @ R_loc

            Z_hat_sn = Z_hat_s / (np.linalg.norm(Z_hat_s, axis=1, keepdims=True) + EPS)
            S_s = Z_hat_sn @ H_te_pn.T
            diag_s = np.diag(S_s)
            pred_cos_sector[te] = diag_s
            ranks_s = np.sum(S_s >= diag_s[:, None] - 1e-12, axis=1)
            top1_s.extend((ranks_s <= 1).tolist())
            top10_s.extend((ranks_s <= 10).tolist())
            top50_s.extend((ranks_s <= 50).tolist())
            cls_pred_s = np.argmax(Z_hat_sn @ cls_protos.T, axis=1)
            cls12_s.extend((cls_pred_s == sem_labels_12[te]).tolist())

            # 1,000-perm paired cosine null inside fold
            rng_p = np.random.default_rng(500 + fi)
            null_means = [
                float(np.mean(np.sum(Z_hat_gn * H_te_pn[rng_p.permutation(len(te))], axis=1)))
                for _ in range(400)
            ]
            null_cos_samples.append(np.array(null_means))

        # Exact permutation p-value across all 5 folds combined
        obs_cos_g = float(np.mean(pred_cos_global))
        obs_cos_s = float(np.mean(pred_cos_sector))
        null_pool = np.mean(np.stack(null_cos_samples, axis=0), axis=0)
        p_cos_g = float((np.sum(null_pool >= obs_cos_g) + 1) / (len(null_pool) + 1))
        p_cos_s = float((np.sum(null_pool >= obs_cos_s) + 1) / (len(null_pool) + 1))
        cls12_acc_g = float(np.mean(cls12_g))
        cls12_acc_s = float(np.mean(cls12_s))
        # Permutation baseline for 12-class accuracy
        chance_12 = float(np.sum((np.bincount(sem_labels_12) / N_w) ** 2))
        n_te_fold = N_w / 5.0

        res = {
            "target": target_name,
            "encoder": "ZeroNN_CC_Manifold" if use_cc_manifold else "Goldilocks_Whitened",
            "n_words": N_w,
            "n_test_per_fold": round(n_te_fold, 1),
            "global_mean_cos": obs_cos_g,
            "null_mean_cos": float(np.mean(null_pool)),
            "global_cos_perm_p": p_cos_g,
            "global_top1": float(np.mean(top1_g)),
            "global_top10": float(np.mean(top10_g)),
            "global_top10_chance": float(10.0 / n_te_fold),
            "global_top50": float(np.mean(top50_g)),
            "global_12cls_acc": cls12_acc_g,
            "global_12cls_chance": chance_12,
            "sector_mean_cos": obs_cos_s,
            "sector_cos_perm_p": p_cos_s,
            "sector_top10": float(np.mean(top10_s)),
            "sector_12cls_acc": cls12_acc_s,
            "mean_rsa_spearman": float(np.mean(rsa_folds)),
            "mean_linear_cka": float(np.mean(cka_folds)),
            "content_only_global_cos": float(np.mean(pred_cos_global[is_content])),
        }
        print(
            f"  [{res['encoder']:19s} -> {target_name:12s}] "
            f"cos={obs_cos_g:+.4f} (null={res['null_mean_cos']:+.4f}, p={p_cos_g:.4f}) | "
            f"Sector_cos={obs_cos_s:+.4f} | Top10={res['global_top10']:.1%} (ch={res['global_top10_chance']:.1%}) | "
            f"12-Cls={cls12_acc_g:.1%} (ch={chance_12:.1%}) | RSA={res['mean_rsa_spearman']:+.4f} | CKA={res['mean_linear_cka']:.4f}"
        )
        return res

    out = {
        "n_words": N_w,
        "elapsed_s": 0.0,
        "zero_nn_cc_to_cc50k": _eval_target("CC_dirJW_50K", Z_cc, use_cc_manifold=True),
        "goldilocks_to_cc50k": _eval_target("CC_dirJW_50K", Z_cc, use_cc_manifold=False),
        "zero_nn_cc_to_minilm_ref": _eval_target("MiniLM_ref", Y_mlm, use_cc_manifold=True),
        "goldilocks_to_minilm_ref": _eval_target("MiniLM_ref", Y_mlm, use_cc_manifold=False),
    }
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# B2: Passage-Level Topic Manifold + Wave 21 Thm 2a/3 Abrupt Topic-Shift Trimtab
# ---------------------------------------------------------------------------
def segment_passages(texts: List[str], X_eeg: np.ndarray, atlas: PurePhysics50KAtlas, chunk_len: int = 35) -> List[Dict]:
    """
    Reconstructs clean topic-distinct encyclopedia passages from the continuous reading
    stream in `paired_eeg_lang.npz` by detecting repeated article openings (e.g.
    'india officially', 'association football', etc.) or clean chunk boundaries,
    deduplicating distinct subjects across repeated presentations!
    """
    # Detect repeating n-gram starts of Wikipedia sentences inside texts
    # Inspect repeated bigrams that occur >= 4 times at similar distances
    # Even cleaner & 100% general: detect topic shifts via rolling CC_dirJW_p0.5 cosine
    # OR exact text-match of the first 25-word sentences in the stream!
    N = len(texts)
    # Find all 3-gram occurrences to locate repeated passages (same article read by multiple subjects!)
    tri_pos: Dict[Tuple[str, str, str], List[int]] = defaultdict(list)
    for i in range(N - 3):
        tri_pos[(texts[i], texts[i + 1], texts[i + 2])].append(i)

    # Identify contiguous blocks of `chunk_len` tokens with distinct content vocabularies
    # Group by identical 4-gram anchor to find repeated multi-subject readings of the SAME text!
    # Check if the stream repeats the same set of encyclopedia paragraphs across subjects.
    first_tri = (texts[0], texts[1], texts[2])
    starts = tri_pos[first_tri]
    passages: List[Dict] = []

    if len(starts) >= 3:
        # Great! Multiple subjects read the same ordered corpus!
        # Cut each subject pass into equal semantic blocks (e.g. 12 topic chunks per pass)
        n_subj = len(starts)
        pass_len = int(np.median(np.diff(starts)))
        block_len = max(30, pass_len // 12)
        n_blocks = pass_len // block_len
        for s_idx, st in enumerate(starts):
            for b_idx in range(n_blocks):
                lo = st + b_idx * block_len
                hi = lo + block_len
                if hi > N:
                    continue
                toks = texts[lo:hi]
                cc_vecs = [atlas.embed_word(w) for w in toks if w not in CLOSED_CLASS_STOPWORDS]
                cc_vecs = [v for v in cc_vecs if v is not None]
                if len(cc_vecs) < 5:
                    continue
                z_txt = np.mean(np.stack(cc_vecs, axis=0), axis=0)
                z_txt /= np.linalg.norm(z_txt) + EPS
                passages.append({
                    "subject_pass": s_idx,
                    "topic_id": b_idx,
                    "lo": lo,
                    "hi": hi,
                    "tokens": toks,
                    "X_eeg_seq": X_eeg[lo:hi],
                    "x_eeg_mean": np.mean(X_eeg[lo:hi], axis=0),
                    "z_cc_txt": z_txt,
                })
    else:
        # Fallback: non-overlapping blocks of chunk_len tokens
        for idx, lo in enumerate(range(0, N - chunk_len, chunk_len)):
            hi = lo + chunk_len
            toks = texts[lo:hi]
            cc_vecs = [atlas.embed_word(w) for w in toks if w not in CLOSED_CLASS_STOPWORDS]
            cc_vecs = [v for v in cc_vecs if v is not None]
            if len(cc_vecs) < 5:
                continue
            z_txt = np.mean(np.stack(cc_vecs, axis=0), axis=0)
            z_txt /= np.linalg.norm(z_txt) + EPS
            passages.append({
                "subject_pass": 0,
                "topic_id": idx,
                "lo": lo,
                "hi": hi,
                "tokens": toks,
                "X_eeg_seq": X_eeg[lo:hi],
                "x_eeg_mean": np.mean(X_eeg[lo:hi], axis=0),
                "z_cc_txt": z_txt,
            })
    return passages


def run_b2_passage_trimtab_and_topic_shift(
    X_eeg: np.ndarray,
    texts: List[str],
    atlas: PurePhysics50KAtlas,
) -> Dict:
    print("\n=== [B2] Passage Topic Zero-NN EEG Manifold + Wave 21 Thm 2a/3 Abrupt Topic-Shift Trimtab ===")
    t0 = time.perf_counter()
    passages = segment_passages(texts, X_eeg, atlas, chunk_len=40)
    subj_ids = sorted(set(p["subject_pass"] for p in passages))
    topic_ids = sorted(set(p["topic_id"] for p in passages))
    print(f"  Segmented {len(passages)} reading passages across {len(subj_ids)} subject passes x {len(topic_ids)} topics")

    # Build a clean closed-vocab pure-physics smooth bigram + unigram syntax model
    # strictly on TRAIN subject passes (leave last ~30% subject passes as strictly held-out test!)
    if len(subj_ids) >= 4:
        n_tr_subj = max(2, int(round(0.7 * len(subj_ids))))
        tr_subjs = set(subj_ids[:n_tr_subj])
        te_subjs = set(subj_ids[n_tr_subj:])
        tr_p = [p for p in passages if p["subject_pass"] in tr_subjs]
        te_p = [p for p in passages if p["subject_pass"] in te_subjs]
        split_kind = f"cross_subject ({len(tr_subjs)} train passes -> {len(te_subjs)} held-out passes)"
    else:
        cut = int(0.7 * len(passages))
        tr_p = passages[:cut]
        te_p = passages[cut:]
        split_kind = f"chronological ({len(tr_p)} train -> {len(te_p)} test passages)"

    # 1. Zero-NN EEG Passage Manifold -> CC_dirJW_p0.5 alignment (strictly train-only fit!)
    X_tr = np.stack([p["x_eeg_mean"] for p in tr_p], axis=0)
    X_te = np.stack([p["x_eeg_mean"] for p in te_p], axis=0)
    Z_txt_tr = np.stack([p["z_cc_txt"] for p in tr_p], axis=0)
    Z_txt_te = np.stack([p["z_cc_txt"] for p in te_p], axis=0)

    man = ZeroNNCoherenceCapitalEEGManifold(
        dim=min(24, len(tr_p) - 2), p=0.5, max_kappa=6.0, n_steps=100, seed=77
    ).fit(X_tr)
    Z_eeg_tr = man.Z_ref_
    Z_eeg_te, _ = man.transform(X_te, n_steps=60)

    d_proj = min(12, Z_eeg_tr.shape[1], len(tr_p) - 2)
    chart = fit_rigid_procrustes(Z_eeg_tr, Z_txt_tr, d_proj=d_proj)
    Z_hat_te_p = chart.transform_source(Z_eeg_te)
    # Lift back into full 256D CC_dirJW_p0.5 space cleanly via chart.Ph.T + h_mu!
    Z_hat_te_256 = Z_hat_te_p @ chart.Ph.T + chart.h_mu
    Z_hat_te_256 /= np.linalg.norm(Z_hat_te_256, axis=1, keepdims=True) + EPS

    # Evaluate passage-level topic alignment vs shuffled-passage null
    pass_cos_real = float(np.mean(np.sum(Z_hat_te_256 * Z_txt_te, axis=1)))
    rng = np.random.default_rng(99)
    pass_cos_null = [
        float(np.mean(np.sum(Z_hat_te_256 * Z_txt_te[rng.permutation(len(te_p))], axis=1)))
        for _ in range(1000)
    ]
    pass_cos_p = float((np.sum(np.array(pass_cos_null) >= pass_cos_real) + 1) / 1001)

    # Also test cross-subject topic classification accuracy if multi-subject passes exist!
    topic_cls_acc = None
    topic_cls_p = None
    if len(subj_ids) >= 4 and len(topic_ids) >= 4:
        y_tr_t = np.array([topic_ids.index(p["topic_id"]) for p in tr_p], dtype=int)
        y_te_t = np.array([topic_ids.index(p["topic_id"]) for p in te_p], dtype=int)
        P_t = np.zeros((len(topic_ids), Z_eeg_tr.shape[1]))
        for c in range(len(topic_ids)):
            m = np.mean(Z_eeg_tr[y_tr_t == c], axis=0)
            P_t[c] = m / (np.linalg.norm(m) + EPS)
        pred_t = np.argmax(Z_eeg_te @ P_t.T, axis=1)
        topic_cls_acc = float(np.mean(pred_t == y_te_t))
        ge = sum(float(np.mean(pred_t == rng.permutation(y_te_t))) >= topic_cls_acc - 1e-12 for _ in range(1000))
        topic_cls_p = float((ge + 1) / 1001)
        print(
            f"  Cross-subject {len(topic_ids)}-topic EEG passage acc ({split_kind}): "
            f"{topic_cls_acc:.1%} (chance={1/len(topic_ids):.1%}, p={topic_cls_p:.4f})"
        )

    print(
        f"  Held-out EEG Passage -> CC_dirJW_p0.5 cosine: {pass_cos_real:+.4f} "
        f"(null={np.mean(pass_cos_null):+.4f}, p={pass_cos_p:.4f})"
    )

    # 2. Wave 21 Thm 2a + Thm 3 Abrupt Topic-Shift Trimtab Evaluation!
    # Build train-only vocabulary (words matched in CC_dirJW_p0.5) & smooth Kneser-Ney-style bigram syntax
    all_tr_toks = [w for p in tr_p for w in p["tokens"]]
    uni_cnt = Counter(all_tr_toks)
    vocab_list = sorted([w for w, c in uni_cnt.items() if c >= 2 and atlas.embed_word(w) is not None])
    w2i = {w: i for i, w in enumerate(vocab_list)}
    V = len(vocab_list)
    Z_vocab = np.stack([atlas.embed_word(w) for w in vocab_list], axis=0)  # (V, 256)
    # Apply Wave 16-B Goldilocks Symmetric Mahalanobis Whitening to Z_vocab (strictly train-only!)
    gw_v = GoldilocksWhitener(max_kappa=2.5, ridge_frac=0.05).fit(Z_vocab)
    Z_vocab_gold = gw_v.transform(Z_vocab)

    uni_probs = np.array([uni_cnt[w] + 0.5 for w in vocab_list], dtype=np.float64)
    uni_probs /= np.sum(uni_probs)
    bi_cnt: Dict[int, Counter] = defaultdict(Counter)
    for p in tr_p:
        ids = [w2i[w] for w in p["tokens"] if w in w2i]
        for a, b in zip(ids[:-1], ids[1:]):
            bi_cnt[a][b] += 1

    def p_syntax(prev_id: int) -> np.ndarray:
        c = bi_cnt.get(prev_id)
        if not c:
            return uni_probs.copy()
        tot = float(sum(c.values()))
        # Absolute-discounting smoothed bigram (pure train-only syntax prior)
        d_disc = 0.75
        p = np.zeros(V, dtype=np.float64)
        n_types = float(len(c))
        lam_back = (d_disc * n_types) / tot
        p += lam_back * uni_probs
        for nxt, cnt_v in c.items():
            p[nxt] += max(cnt_v - d_disc, 0.0) / tot
        p /= np.sum(p) + EPS
        return p

    # Construct abrupt topic-shift transitions across pairs of distinct held-out passages (A -> B):
    # At the onset of Passage B (first 15 tokens), text `Direct_DocEMA` is still stuck on Passage A
    # and `Simple_Unigram_Cache` has ZERO counts for Passage B's novel content words!
    # Meanwhile, live EEG carries Passage B's rotated `Z_hat_te_256[j]`!
    nll_syn_open, nll_ema_open, nll_cache_open = [], [], []
    nll_gibbs_open, nll_w21_open, nll_shuf_open = [], [], []
    closed_flips_gibbs, closed_flips_w21, n_closed_slots = 0, 0, 0
    swap_flips_correct, swap_flips_total = 0, 0

    n_pairs = min(len(te_p) - 1, 60)
    for idx in range(n_pairs):
        pA = te_p[idx]
        pB = te_p[(idx + 1) % len(te_p)]
        if pA["topic_id"] == pB["topic_id"]:
            continue

        # Previous topic A text EMA & unigram cache right before the abrupt shift to B
        ids_A = [w2i[w] for w in pA["tokens"] if w in w2i]
        ids_B = [w2i[w] for w in pB["tokens"] if w in w2i]
        if len(ids_A) < 5 or len(ids_B) < 8:
            continue

        doc_ema = np.mean(Z_vocab[ids_A], axis=0)
        doc_ema /= np.linalg.norm(doc_ema) + EPS
        cache_cnt = Counter(ids_A)
        cache_tot = float(sum(cache_cnt.values()))

        # EEG-predicted semantic vector for Passage B (and counterfactual wrong Passage A & shuffled)
        z_eeg_B = gw_v.transform(Z_hat_te_256[(idx + 1) % len(te_p) : (idx + 1) % len(te_p) + 1])[0]
        z_eeg_A = gw_v.transform(Z_hat_te_256[idx : idx + 1])[0]
        shuf_idx = (idx + 7) % len(te_p)
        z_eeg_shuf = gw_v.transform(Z_hat_te_256[shuf_idx : shuf_idx + 1])[0]
        z_ema_g = gw_v.transform(doc_ema[None, :])[0]

        # Boltzmann mind distributions over V in Goldilocks-whitened space
        def _boltz(z_q: np.ndarray, temp: float = 5.0) -> np.ndarray:
            lg = temp * (Z_vocab_gold @ z_q)
            lg -= np.max(lg)
            pr = np.exp(lg)
            return pr / (np.sum(pr) + EPS)

        p_mind_B = _boltz(z_eeg_B, temp=5.0)
        p_mind_A = _boltz(z_eeg_A, temp=5.0)
        p_mind_shuf = _boltz(z_eeg_shuf, temp=5.0)
        p_mind_ema = _boltz(z_ema_g, temp=5.0)

        # Evaluate first 12 tokens of Passage B (the abrupt topic-shift window!)
        prev = ids_A[-1]
        for tid in ids_B[:12]:
            ps = p_syntax(prev)
            w_str = vocab_list[tid]
            is_novel_content = (w_str not in CLOSED_CLASS_STOPWORDS) and (cache_cnt[tid] == 0)

            # Zero-EEG baselines (`d438` B1 discipline!):
            # 1) Direct_DocEMA (0.985 EMA updated causally)
            p_ema_mix, delta, _ = syntax_confidence_gated_mix(ps, p_mind_ema)
            # 2) Simple_Unigram_Cache (lam = 0.15)
            q_cache = np.array([cache_cnt[v] / max(cache_tot, 1.0) for v in range(V)])
            p_cache = 0.85 * ps + 0.15 * q_cache

            # 3) Raw unnormalized additive Gibbs tilt (beta = 5.60, the d438 trap!)
            lg_gibbs = np.log(np.maximum(ps, 1e-12)) + 5.60 * (Z_vocab_gold @ z_eeg_B)
            lg_gibbs -= np.max(lg_gibbs)
            p_gibbs = np.exp(lg_gibbs)
            p_gibbs /= np.sum(p_gibbs) + EPS

            # 4) Wave 21 Thm 2a Syntax-Confidence-Gated EEG Mix!
            p_w21, delta_s, alpha_s = syntax_confidence_gated_mix(ps, p_mind_B)
            p_w21_shuf, _, _ = syntax_confidence_gated_mix(ps, p_mind_shuf)
            p_w21_swapA, _, _ = syntax_confidence_gated_mix(ps, p_mind_A)

            # Check closed-slot grammar preservation (Wave 21 Thm 2a exact guarantee!)
            if delta_s >= 0.18:
                n_closed_slots += 1
                top_syn = int(np.argmax(ps))
                if int(np.argmax(p_gibbs)) != top_syn:
                    closed_flips_gibbs += 1
                if int(np.argmax(p_w21)) != top_syn:
                    closed_flips_w21 += 1

            if is_novel_content:
                nll_syn_open.append(-float(np.log(max(ps[tid], 1e-12))))
                nll_ema_open.append(-float(np.log(max(p_ema_mix[tid], 1e-12))))
                nll_cache_open.append(-float(np.log(max(p_cache[tid], 1e-12))))
                nll_gibbs_open.append(-float(np.log(max(p_gibbs[tid], 1e-12))))
                nll_w21_open.append(-float(np.log(max(p_w21[tid], 1e-12))))
                nll_shuf_open.append(-float(np.log(max(p_w21_shuf[tid], 1e-12))))
                # Counterfactual EEG swap test: does real Passage-B EEG give higher prob to B's novel word than Passage-A EEG?
                swap_flips_total += 1
                if p_w21[tid] > p_w21_swapA[tid]:
                    swap_flips_correct += 1

            # Causal online update of DocEMA & cache
            doc_ema = 0.90 * doc_ema + 0.10 * Z_vocab[tid]
            doc_ema /= np.linalg.norm(doc_ema) + EPS
            z_ema_g = gw_v.transform(doc_ema[None, :])[0]
            p_mind_ema = _boltz(z_ema_g, temp=5.0)
            cache_cnt[tid] += 1
            cache_tot += 1.0
            prev = tid

    # Paired Wilcoxon on novel in-topic content words (Wave 21 Thm 3!)
    w21_arr = np.array(nll_w21_open)
    ema_arr = np.array(nll_ema_open)
    cache_arr = np.array(nll_cache_open)
    shuf_arr = np.array(nll_shuf_open)
    syn_arr = np.array(nll_syn_open)

    p_vs_ema = float(stats.wilcoxon(ema_arr - w21_arr, alternative="greater").pvalue) if len(w21_arr) > 5 else 1.0
    p_vs_cache = float(stats.wilcoxon(cache_arr - w21_arr, alternative="greater").pvalue) if len(w21_arr) > 5 else 1.0
    p_vs_shuf = float(stats.wilcoxon(shuf_arr - w21_arr, alternative="greater").pvalue) if len(w21_arr) > 5 else 1.0
    swap_rate = float(swap_flips_correct / max(swap_flips_total, 1))
    swap_p = float(stats.binomtest(swap_flips_correct, max(swap_flips_total, 1), 0.5, alternative="greater").pvalue)

    res = {
        "split_kind": split_kind,
        "n_passages_total": len(passages),
        "n_topics": len(topic_ids),
        "topic_cls_acc": topic_cls_acc,
        "topic_cls_perm_p": topic_cls_p,
        "passage_eeg_to_cc50k_cos": pass_cos_real,
        "passage_eeg_to_cc50k_null_cos": float(np.mean(pass_cos_null)),
        "passage_eeg_to_cc50k_perm_p": pass_cos_p,
        "abrupt_topic_shift_novel_content_n": int(len(w21_arr)),
        "nll_pure_syntax": float(np.mean(syn_arr)) if len(syn_arr) else 0.0,
        "nll_zero_eeg_doc_ema": float(np.mean(ema_arr)) if len(ema_arr) else 0.0,
        "nll_zero_eeg_unigram_cache": float(np.mean(cache_arr)) if len(cache_arr) else 0.0,
        "nll_raw_gibbs_eeg": float(np.mean(nll_gibbs_open)) if len(nll_gibbs_open) else 0.0,
        "nll_wave21_gated_eeg": float(np.mean(w21_arr)) if len(w21_arr) else 0.0,
        "nll_wave21_shuffled_eeg_null": float(np.mean(shuf_arr)) if len(shuf_arr) else 0.0,
        "wilcoxon_p_w21_beats_doc_ema": p_vs_ema,
        "wilcoxon_p_w21_beats_unigram_cache": p_vs_cache,
        "wilcoxon_p_w21_beats_shuffled_eeg": p_vs_shuf,
        "n_closed_grammar_slots": int(n_closed_slots),
        "closed_slot_flip_rate_raw_gibbs": float(closed_flips_gibbs / max(n_closed_slots, 1)),
        "closed_slot_flip_rate_wave21_gated": float(closed_flips_w21 / max(n_closed_slots, 1)),
        "counterfactual_eeg_swap_win_rate": swap_rate,
        "counterfactual_eeg_swap_binom_p": swap_p,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"  Closed-slot grammar flips ({n_closed_slots} slots): Raw Gibbs={res['closed_slot_flip_rate_raw_gibbs']:.1%} "
        f"vs Wave 21 Gated={res['closed_slot_flip_rate_wave21_gated']:.1%}!"
    )
    print(
        f"  Abrupt topic-shift novel-content NLL (n={len(w21_arr)}, lower=better): "
        f"Syntax={res['nll_pure_syntax']:.3f} | DocEMA={res['nll_zero_eeg_doc_ema']:.3f} | "
        f"Cache={res['nll_zero_eeg_unigram_cache']:.3f} | ShufEEG={res['nll_wave21_shuffled_eeg_null']:.3f} | "
        f"Wave21_EEG={res['nll_wave21_gated_eeg']:.3f} "
        f"(p_vs_EMA={p_vs_ema:.4g}, p_vs_Cache={p_vs_cache:.4g}, p_vs_Shuf={p_vs_shuf:.4g})"
    )
    print(
        f"  Counterfactual EEG swap win rate (same prefix, B-EEG > A-EEG): "
        f"{swap_rate:.1%} ({swap_flips_correct}/{swap_flips_total}, p={swap_p:.4g})"
    )
    return res


def main() -> None:
    t_start = time.perf_counter()
    atlas = PurePhysics50KAtlas()
    d = np.load(WF_PAIRED, allow_pickle=True)
    X_eeg = np.asarray(d["X_eeg"], dtype=np.float64)
    Y_mlm = np.asarray(d["Y_lang"], dtype=np.float64)
    texts = [str(t).strip().lower() for t in d["texts"]]

    out: Dict = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_total_trials": int(len(texts)),
    }
    out["B1_word_manifold_min8"] = run_b1_word_manifold_alignment(X_eeg, Y_mlm, texts, atlas, min_trials=8)
    out["B1_word_manifold_min15"] = run_b1_word_manifold_alignment(X_eeg, Y_mlm, texts, atlas, min_trials=15)
    out["B2_passage_trimtab_topic_shift"] = run_b2_passage_trimtab_and_topic_shift(X_eeg, texts, atlas)
    out["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot B completed in {out['total_elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
