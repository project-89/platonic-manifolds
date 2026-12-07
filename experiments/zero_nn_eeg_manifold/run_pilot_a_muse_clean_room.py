"""
Pilot A — Clean-Room Pure-Physics Zero-NN EEG Manifold & Denoising Benchmark on ALL
Existing 4-Channel Muse Datasets (Zero Neural Networks, Zero Leakage, Touches Zero
Legacy Files).

Benchmarks:
  A1: Forensic Bug-Fix Audit on `muse_word_dataset_canonical.npz`:
      - Legacy `mean_analytic` carrier cancellation vs `demod` / `global_ref`
      - Legacy buggy 256x-aliased `EXP-EEG-02` Tangent PR vs Fixed `wrap(diff)/dt`
      - Legacy concentric linear OLS `s_off` (Quality Weight Paradox) vs Wave 21 Thm 4
        all-oscillator runner-up contrast `C_12` + Sherman-Morrison MDL novelty
  A2: Consumer Headphone / Muse Denoising & Zero-NN Coherence Capital Manifold across:
      - `muse_word_dataset_canonical.npz` (80 trials, clean, official 40->40 + 5-fold CV)
      - `muse_word_dataset_combined_240.npz` (240 trials across canonical/halo, 5-fold CV)
      - `session_20260331_125700.npz` (200 trials, NOISY LIVE SESSION w/ 62.7 uV TP9!)
      - Cross-session rigid O(D) Procrustes vault alignment (`canonical` <-> live `0331`)
  A3: 10-Word Muse Zero-NN Manifold <-> Pure-Physics `CC_dirJW_p0.5` 50K Atlas
      (`muse_word_dataset_big.npz`, 150 trials, 10 words: CAT..LIGHT)
  A4: 5-Sentence Muse Trajectories (`muse_sentence_dataset_canonical.npz`, 10 x 21 wins)
      comparing Flat Bag vs Module 31 `tensorBind` orthogonal phase binding + `CC_dirJW_p0.5`
      trajectory kinematics match.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    CLASSIC_3_BANDS,
    EPS,
    PHYS_BANDS,
    GoldilocksWhitener,
    PurePhysics50KAtlas,
    ZeroNNCoherenceCapitalEEGManifold,
    adaptive_gram_lockstep_denoise,
    compute_tangent_pr_comparison,
    extract_physics_eeg_features,
    extract_trial_trajectory_features,
    legacy_mean_analytic_vs_safe_snapshot,
    orthogonal_role_keys,
    runner_up_contrast_scores,
    tensor_bind_trajectory,
)
from zero_nn.procrustes import (  # noqa: E402
    fit_rigid_procrustes,
    linear_cka,
    pairwise_rsa_spearman,
)

from eeg_zero_nn_physics import WF_DATA  # noqa: E402
OUT_JSON = _THIS_DIR / "results_pilot_a_muse.json"


def stratified_kfold_indices(y: np.ndarray, k: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    folds: List[List[int]] = [[] for _ in range(k)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        for i, ix in enumerate(idx):
            folds[i % k].append(int(ix))
    splits = []
    all_idx = np.arange(len(y))
    for f in range(k):
        te = np.array(sorted(folds[f]), dtype=int)
        tr = np.setdiff1d(all_idx, te)
        splits.append((tr, te))
    return splits


def perm_pvalue_acc(y_true: np.ndarray, y_pred: np.ndarray, n_perm: int = 2000, seed: int = 7) -> float:
    rng = np.random.default_rng(seed)
    obs = float(np.mean(y_true == y_pred))
    ge = 0
    for _ in range(n_perm):
        yp = rng.permutation(y_true)
        if float(np.mean(yp == y_pred)) >= obs - 1e-12:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def class_prototypes_unit(Z: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    D = Z.shape[1]
    P = np.zeros((n_classes, D), dtype=np.float64)
    for c in range(n_classes):
        mask = y == c
        if np.any(mask):
            m = np.mean(Z[mask], axis=0)
            P[c] = m / (np.linalg.norm(m) + EPS)
    return P


def eval_risk_coverage(y_true: np.ndarray, pred: np.ndarray, conf: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Evaluates monotonic Wave 21 C_12 risk-coverage curve at 100%, 75%, 50%, 35% coverage."""
    out: Dict[str, Dict[str, float]] = {}
    N = len(y_true)
    order = np.argsort(-conf)
    for frac_label, frac in [("100%", 1.0), ("75%", 0.75), ("50%", 0.50), ("35%", 0.35)]:
        k = max(4, int(round(frac * N)))
        sel = order[:k]
        acc = float(np.mean(y_true[sel] == pred[sel]))
        out[frac_label] = {
            "n_kept": int(k),
            "coverage": float(k / N),
            "selective_acc": acc,
            "c12_thresh": float(conf[sel[-1]]),
        }
    return out


# ---------------------------------------------------------------------------
# A1: Forensic Bug-Fix Audit on `canonical` (80 trials)
# ---------------------------------------------------------------------------
def run_a1_forensic_audit() -> Dict:
    print("\n=== [A1] Forensic Bug-Fix Audit on muse_word_dataset_canonical.npz ===")
    d = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    X_raw = d["eeg_windows"].astype(np.float64)  # (80, 1024, 4)
    words = np.array([str(w) for w in d["words"]])
    vocab = sorted(np.unique(words).tolist())
    y = np.array([vocab.index(w) for w in words], dtype=int)
    fs = float(d["fs"])

    # 1. Carrier cancellation comparison across all 80 trials (0.4s windows at t=0.5s & full 4s)
    norms_04 = {"mean_analytic": [], "demod": [], "global_ref": []}
    norms_40 = {"mean_analytic": [], "demod": [], "global_ref": []}
    for i in range(len(X_raw)):
        w04 = X_raw[i, 128:230, :]  # 0.4s
        s04 = legacy_mean_analytic_vs_safe_snapshot(w04, fs=fs)
        s40 = legacy_mean_analytic_vs_safe_snapshot(X_raw[i], fs=fs)
        for k in norms_04:
            norms_04[k].append(float(np.linalg.norm(s04[k])))
            norms_40[k].append(float(np.linalg.norm(s40[k])))

    carrier_summary = {
        "win_0.4s_mean_norm": {k: float(np.mean(v)) for k, v in norms_04.items()},
        "win_4.0s_mean_norm": {k: float(np.mean(v)) for k, v in norms_40.items()},
        "signal_retention_ratio_0.4s_global_ref_over_mean_analytic": float(
            np.mean(norms_04["global_ref"]) / max(np.mean(norms_04["mean_analytic"]), EPS)
        ),
        "signal_retention_ratio_4.0s_global_ref_over_mean_analytic": float(
            np.mean(norms_40["global_ref"]) / max(np.mean(norms_40["mean_analytic"]), EPS)
        ),
    }
    print(
        f"  Carrier-cancellation check (4.0s norm): mean_analytic={carrier_summary['win_4.0s_mean_norm']['mean_analytic']:.3f} "
        f"vs demod={carrier_summary['win_4.0s_mean_norm']['demod']:.3f} "
        f"vs global_ref={carrier_summary['win_4.0s_mean_norm']['global_ref']:.3f} "
        f"({carrier_summary['signal_retention_ratio_4.0s_global_ref_over_mean_analytic']:.1f}x loss in legacy mean_analytic!)"
    )

    # 2. Fixed EXP-EEG-02 Tangent PR (LT-208) vs Legacy Buggy 256x Wrap PR across bands
    tpr_report: Dict[str, Dict[str, float]] = {}
    for bname, lo, hi in CLASSIC_3_BANDS:
        buggy_vals, fixed_vals, rel_vals = [], [], []
        for i in range(len(X_raw)):
            res = compute_tangent_pr_comparison(X_raw[i], fs=fs, lo=lo, hi=hi)
            buggy_vals.append(res["legacy_buggy_pr"])
            fixed_vals.append(res["fixed_tangent_pr"])
            rel_vals.append(res["fixed_rel_tangent_pr"])
        buggy_arr = np.array(buggy_vals)
        fixed_arr = np.array(fixed_vals)
        rel_arr = np.array(rel_vals)
        f_bug, p_bug = stats.f_oneway(*[buggy_arr[y == c] for c in range(len(vocab))])
        f_fix, p_fix = stats.f_oneway(*[fixed_arr[y == c] for c in range(len(vocab))])
        f_rel, p_rel = stats.f_oneway(*[rel_arr[y == c] for c in range(len(vocab))])
        tpr_report[bname] = {
            "legacy_buggy_mean": float(np.mean(buggy_arr)),
            "legacy_buggy_std": float(np.std(buggy_arr)),
            "legacy_buggy_anova_F": float(f_bug),
            "legacy_buggy_anova_p": float(p_bug),
            "fixed_mean": float(np.mean(fixed_arr)),
            "fixed_std": float(np.std(fixed_arr)),
            "fixed_anova_F": float(f_fix),
            "fixed_anova_p": float(p_fix),
            "fixed_rel_mean": float(np.mean(rel_arr)),
            "fixed_rel_anova_F": float(f_rel),
            "fixed_rel_anova_p": float(p_rel),
        }
        print(
            f"  Tangent PR [{bname:5s}]: LEGACY_BUGGY={np.mean(buggy_arr):.3f}±{np.std(buggy_arr):.3f} (F={f_bug:.2f}, p={p_bug:.3f}) "
            f"| FIXED={np.mean(fixed_arr):.3f}±{np.std(fixed_arr):.3f} (F={f_fix:.2f}, p={p_fix:.3f}) "
            f"| REL={np.mean(rel_arr):.3f} (F={f_rel:.2f}, p={p_rel:.3f})"
        )

    # 3. Concentric linear OLS `s_off` degeneracy verification on REST_EO
    rest = d["rest_eo"].astype(np.float64)
    # Cut 0.5s windows from rest_eo
    win_n = int(0.5 * fs)
    rest_feats = np.stack([
        extract_physics_eeg_features(rest[s : s + win_n], fs=fs, bands=CLASSIC_3_BANDS)
        for s in range(0, len(rest) - win_n, win_n)
    ])
    mu = rest_feats.mean(axis=0)
    sd = rest_feats.std(axis=0) + 1e-8
    Xn = (rest_feats - mu) / sd
    _, _, Vt = np.linalg.svd(Xn, full_matrices=False)
    W4 = Vt[:4].T
    Z_val = Xn @ W4
    rng = np.random.default_rng(42)
    Z_noise = rng.standard_normal(Xn.shape) @ W4
    Z_all = np.vstack([Z_val, Z_noise])
    y_all = np.concatenate([np.zeros(len(Z_val)), np.ones(len(Z_noise))])
    Z_aug = np.hstack([Z_all, np.ones((len(Z_all), 1))])
    w_ols, _, _, _ = np.linalg.lstsq(Z_aug, y_all, rcond=None)
    s_val = np.clip(Z_val @ w_ols[:-1] + w_ols[-1], 0.0, 1.0)
    s_noi = np.clip(Z_noise @ w_ols[:-1] + w_ols[-1], 0.0, 1.0)
    # Contrast with quadratic Mahalanobis / Sherman-Morrison score on exact same Z_val vs Z_noise!
    P_sm = np.linalg.inv(0.25 * np.eye(4) + Z_val.T @ Z_val)
    q_val = np.log1p(np.einsum("ni,ij,nj->n", Z_val, P_sm, Z_val))
    # Rescale Z_noise to realistic 2x OOD variance to test OOD separation cleanly
    Z_ood = 2.5 * rng.standard_normal((len(Z_val), 4)) * np.std(Z_val, axis=0, keepdims=True)
    s_ood = np.clip(Z_ood @ w_ols[:-1] + w_ols[-1], 0.0, 1.0)
    q_ood = np.log1p(np.einsum("ni,ij,nj->n", Z_ood, P_sm, Z_ood))

    # Exact AUROC (Mann-Whitney)
    def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
        u, _ = stats.mannwhitneyu(pos, neg, alternative="two-sided")
        return float(u / (len(pos) * len(neg)))

    ols_auroc = auroc(s_ood, s_val)
    sm_auroc = auroc(q_ood, q_val)
    print(
        f"  OOD Scorer (2.5x noise vs REST): Legacy linear OLS AUROC={ols_auroc:.4f} (mean rest={s_val.mean():.3f}, ood={s_ood.mean():.3f}) "
        f"vs Sherman-Morrison MDL AUROC={sm_auroc:.4f}!"
    )
    return {
        "carrier_cancellation": carrier_summary,
        "tangent_pr_lt208_honest": tpr_report,
        "ood_scorer_comparison": {
            "legacy_linear_ols_auroc": ols_auroc,
            "legacy_ols_rest_mean": float(s_val.mean()),
            "legacy_ols_ood_mean": float(s_ood.mean()),
            "sherman_morrison_mdl_auroc": sm_auroc,
        },
    }


# ---------------------------------------------------------------------------
# A2: Denoising + Zero-NN Coherence Capital Manifold + TensorBind + Sub-Organ PoE
# ---------------------------------------------------------------------------
def evaluate_4word_dataset(
    name: str,
    X_raw: np.ndarray,
    y: np.ndarray,
    vocab: List[str],
    fs: float,
    official_split: Tuple[np.ndarray, np.ndarray] | None = None,
) -> Dict:
    print(f"\n=== [A2] Dataset: {name} (N={len(X_raw)}, classes={len(vocab)}, chance={1/len(vocab):.1%}) ===")
    results: Dict = {"n_trials": int(len(X_raw)), "vocab": vocab, "chance": float(1.0 / len(vocab)), "denoise_modes": {}}
    splits = stratified_kfold_indices(y, k=5, seed=42)

    for dmode in ("none", "bandpass_only", "robust_car", "adaptive_lockstep"):
        t0 = time.perf_counter()
        X_clean = np.empty_like(X_raw, dtype=np.float64)
        diag_list = []
        for i in range(len(X_raw)):
            yc, diag = adaptive_gram_lockstep_denoise(X_raw[i], fs=fs, mode=dmode)
            X_clean[i] = yc
            diag_list.append(diag)

        # Extract full-trial physics features + suborgans + 4-slot trajectory features
        full_feats_list = []
        sub_feats_dict: Dict[str, List[np.ndarray]] = {}
        slot_feats_list = []
        for i in range(len(X_clean)):
            ff, subs = extract_physics_eeg_features(X_clean[i], fs=fs, bands=PHYS_BANDS, return_suborgans=True)
            full_feats_list.append(ff)
            for sk, sv in subs.items():
                sub_feats_dict.setdefault(sk, []).append(sv)
            _, sf = extract_trial_trajectory_features(X_clean[i], fs=fs, n_slots=4, win_sec=1.25, bands=CLASSIC_3_BANDS)
            slot_feats_list.append(sf)

        X_full = np.stack(full_feats_list, axis=0)
        X_slots = np.stack(slot_feats_list, axis=0)  # (N, 4, F_slot)
        sub_arrays = {sk: np.stack(sv, axis=0) for sk, sv in sub_feats_dict.items()}

        # Strictly zero-leakage 5-fold CV across 4 pure-physics decoders:
        # (1) Goldilocks Whitened Prototype (pure Symmetric Mahalanobis)
        # (2) Zero-NN Coherence Capital C_p(Z) EEG Manifold (p=0.5, zero labels, frozen-bath insertion)
        # (3) Module 31 Orthogonal `tensorBind` 4-Slot Trajectory Prototype
        # (4) Tier-2 Multi-Band Sub-Organ Normalized PoE (Module 31 KL-Barycenter!)
        preds_gw = np.zeros(len(y), dtype=int)
        c12_gw = np.zeros(len(y), dtype=np.float64)

        preds_cc = np.zeros(len(y), dtype=int)
        c12_cc = np.zeros(len(y), dtype=np.float64)
        mdl_cc = np.zeros(len(y), dtype=np.float64)

        preds_tb = np.zeros(len(y), dtype=int)
        c12_tb = np.zeros(len(y), dtype=np.float64)

        preds_poe = np.zeros(len(y), dtype=int)
        c12_poe = np.zeros(len(y), dtype=np.float64)

        n_cls = len(vocab)
        role_K = orthogonal_role_keys(4, 4, seed=12345)

        for fold_i, (tr, te) in enumerate(splits):
            # (1) Goldilocks Whitened Prototype
            gw = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.08).fit(X_full[tr])
            Z_tr_gw = gw.transform(X_full[tr])
            Z_te_gw = gw.transform(X_full[te])
            P_gw = class_prototypes_unit(Z_tr_gw, y[tr], n_cls)
            p1, c1, _ = runner_up_contrast_scores(Z_te_gw, P_gw, beta=6.0)
            preds_gw[te], c12_gw[te] = p1, c1

            # (2) Zero-NN Coherence Capital C_p(Z) EEG Manifold
            cc_man = ZeroNNCoherenceCapitalEEGManifold(
                dim=min(16, max(4, len(tr) // 4)),
                p=0.5,
                max_kappa=5.0,
                n_steps=100,
                seed=42 + fold_i,
            ).fit(X_full[tr])
            Z_tr_cc = cc_man.Z_ref_
            Z_te_cc, mdl_te = cc_man.transform(X_full[te], n_steps=60)
            P_cc = class_prototypes_unit(Z_tr_cc, y[tr], n_cls)
            p2, c2, _ = runner_up_contrast_scores(Z_te_cc, P_cc, beta=6.0)
            preds_cc[te], c12_cc[te], mdl_cc[te] = p2, c2, mdl_te

            # (3) Module 31 Orthogonal `tensorBind` 4-Slot Trajectory
            # Fit shared Goldilocks whitener on ALL training slot windows (strictly train-only!)
            gw_slot = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.10).fit(X_slots[tr].reshape(-1, X_slots.shape[2]))
            Z_tr_tb = np.stack([
                tensor_bind_trajectory(gw_slot.transform(X_slots[idx]), role_K)
                for idx in tr
            ])
            Z_te_tb = np.stack([
                tensor_bind_trajectory(gw_slot.transform(X_slots[idx]), role_K)
                for idx in te
            ])
            P_tb = class_prototypes_unit(Z_tr_tb, y[tr], n_cls)
            p3, c3, _ = runner_up_contrast_scores(Z_te_tb, P_tb, beta=6.0)
            preds_tb[te], c12_tb[te] = p3, c3

            # (4) Tier-2 Sub-Organ Normalized PoE KL-Barycenter (sum alpha_k = 1, Module 31!)
            # Weight each sub-organ strictly by its internal TRAIN-ONLY class Fisher separation
            # (zero test leakage!)
            sub_logp_te = []
            sub_weights = []
            for sk, S_arr in sub_arrays.items():
                gws = GoldilocksWhitener(max_kappa=4.0, ridge_frac=0.12).fit(S_arr[tr])
                Ztr_s = gws.transform(S_arr[tr])
                Zte_s = gws.transform(S_arr[te])
                Ps = class_prototypes_unit(Ztr_s, y[tr], n_cls)
                # Train-only within-vs-between margin (self-coherence weight)
                sims_tr = Ztr_s @ Ps.T
                pos_s = sims_tr[np.arange(len(tr)), y[tr]]
                neg_mask = np.ones_like(sims_tr, dtype=bool)
                neg_mask[np.arange(len(tr)), y[tr]] = False
                neg_s = np.max(np.where(neg_mask, sims_tr, -1e9), axis=1)
                margin_s = max(float(np.mean(pos_s - neg_s)), 0.0)
                _, _, probs_te_s = runner_up_contrast_scores(Zte_s, Ps, beta=5.0)
                sub_logp_te.append(np.log(np.maximum(probs_te_s, 1e-12)))
                sub_weights.append(margin_s ** 1.5)
            # Also include tensorBind trajectory organ inside the normalized PoE!
            sims_tr_tb = Z_tr_tb @ P_tb.T
            pos_tb = sims_tr_tb[np.arange(len(tr)), y[tr]]
            neg_tb_mask = np.ones_like(sims_tr_tb, dtype=bool)
            neg_tb_mask[np.arange(len(tr)), y[tr]] = False
            margin_tb = max(float(np.mean(pos_tb - np.max(np.where(neg_tb_mask, sims_tr_tb, -1e9), axis=1))), 0.0)
            _, _, probs_te_tb = runner_up_contrast_scores(Z_te_tb, P_tb, beta=6.0)
            sub_logp_te.append(np.log(np.maximum(probs_te_tb, 1e-12)))
            sub_weights.append(2.0 * (margin_tb ** 1.5))

            w_arr = np.asarray(sub_weights, dtype=np.float64)
            if np.sum(w_arr) <= EPS:
                w_arr = np.ones_like(w_arr)
            alpha_k = w_arr / np.sum(w_arr)  # EXACT Module 31 simplex sum alpha_k = 1!
            log_poe = sum(a * lp for a, lp in zip(alpha_k, sub_logp_te))
            log_poe -= np.max(log_poe, axis=1, keepdims=True)
            p_poe = np.exp(log_poe)
            p_poe /= np.sum(p_poe, axis=1, keepdims=True) + EPS
            ord_p = np.argsort(p_poe, axis=1)
            preds_poe[te] = ord_p[:, -1]
            a1 = p_poe[np.arange(len(te)), ord_p[:, -1]]
            a2 = p_poe[np.arange(len(te)), ord_p[:, -2]]
            c12_poe[te] = (a1 - a2) / np.maximum(a1, EPS)

        # Also evaluate official calib->test split if provided (e.g. canonical 40->40)
        official_res = None
        if official_split is not None:
            tr_o, te_o = official_split
            gw_o = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.08).fit(X_full[tr_o])
            P_o = class_prototypes_unit(gw_o.transform(X_full[tr_o]), y[tr_o], n_cls)
            po_gw, co_gw, _ = runner_up_contrast_scores(gw_o.transform(X_full[te_o]), P_o, beta=6.0)

            cc_o = ZeroNNCoherenceCapitalEEGManifold(dim=12, p=0.5, max_kappa=5.0, n_steps=100, seed=42).fit(X_full[tr_o])
            Zte_o, _ = cc_o.transform(X_full[te_o], n_steps=60)
            P_cco = class_prototypes_unit(cc_o.Z_ref_, y[tr_o], n_cls)
            po_cc, co_cc, _ = runner_up_contrast_scores(Zte_o, P_cco, beta=6.0)

            gw_so = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.10).fit(X_slots[tr_o].reshape(-1, X_slots.shape[2]))
            Ztr_tbo = np.stack([tensor_bind_trajectory(gw_so.transform(X_slots[idx]), role_K) for idx in tr_o])
            Zte_tbo = np.stack([tensor_bind_trajectory(gw_so.transform(X_slots[idx]), role_K) for idx in te_o])
            P_tbo = class_prototypes_unit(Ztr_tbo, y[tr_o], n_cls)
            po_tb, co_tb, _ = runner_up_contrast_scores(Zte_tbo, P_tbo, beta=6.0)

            official_res = {
                "n_test": int(len(te_o)),
                "gw_acc_100pct": float(np.mean(po_gw == y[te_o])),
                "gw_perm_p": perm_pvalue_acc(y[te_o], po_gw),
                "gw_risk_cov": eval_risk_coverage(y[te_o], po_gw, co_gw),
                "cc_manifold_acc_100pct": float(np.mean(po_cc == y[te_o])),
                "cc_manifold_perm_p": perm_pvalue_acc(y[te_o], po_cc),
                "cc_manifold_risk_cov": eval_risk_coverage(y[te_o], po_cc, co_cc),
                "tensorbind_acc_100pct": float(np.mean(po_tb == y[te_o])),
                "tensorbind_perm_p": perm_pvalue_acc(y[te_o], po_tb),
                "tensorbind_risk_cov": eval_risk_coverage(y[te_o], po_tb, co_tb),
            }

        # Check MDL novelty correlation with correctness (verify zero Quality Weight Paradox!)
        corr_cc = (preds_cc == y).astype(float)
        r_c12, p_c12 = stats.pointbiserialr(corr_cc, c12_cc)
        r_mdl, p_mdl = stats.pointbiserialr(corr_cc, mdl_cc)

        mode_entry = {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "mean_car_weight": float(np.mean([dg["car_weight"] for dg in diag_list])),
            "mean_lockstep": float(np.mean([dg["lockstep"] for dg in diag_list])),
            "cv5_goldilocks_acc": float(np.mean(preds_gw == y)),
            "cv5_goldilocks_perm_p": perm_pvalue_acc(y, preds_gw),
            "cv5_goldilocks_risk_cov": eval_risk_coverage(y, preds_gw, c12_gw),
            "cv5_zero_nn_cc_acc": float(np.mean(preds_cc == y)),
            "cv5_zero_nn_cc_perm_p": perm_pvalue_acc(y, preds_cc),
            "cv5_zero_nn_cc_risk_cov": eval_risk_coverage(y, preds_cc, c12_cc),
            "cv5_tensorbind_acc": float(np.mean(preds_tb == y)),
            "cv5_tensorbind_perm_p": perm_pvalue_acc(y, preds_tb),
            "cv5_tensorbind_risk_cov": eval_risk_coverage(y, preds_tb, c12_tb),
            "cv5_poe_suborgans_acc": float(np.mean(preds_poe == y)),
            "cv5_poe_suborgans_perm_p": perm_pvalue_acc(y, preds_poe),
            "cv5_poe_suborgans_risk_cov": eval_risk_coverage(y, preds_poe, c12_poe),
            "c12_correctness_r": float(r_c12) if np.isfinite(r_c12) else 0.0,
            "c12_correctness_p": float(p_c12) if np.isfinite(p_c12) else 1.0,
            "mdl_novelty_correctness_r": float(r_mdl) if np.isfinite(r_mdl) else 0.0,
            "official_split": official_res,
        }
        results["denoise_modes"][dmode] = mode_entry
        print(
            f"  [{dmode:17s}] car_w={mode_entry['mean_car_weight']:.2f} | "
            f"5-CV 100%cov: GW={mode_entry['cv5_goldilocks_acc']:.1%}(p={mode_entry['cv5_goldilocks_perm_p']:.4f}) "
            f"CC_Manifold={mode_entry['cv5_zero_nn_cc_acc']:.1%}(p={mode_entry['cv5_zero_nn_cc_perm_p']:.4f}) "
            f"TensorBind={mode_entry['cv5_tensorbind_acc']:.1%}(p={mode_entry['cv5_tensorbind_perm_p']:.4f}) "
            f"PoE={mode_entry['cv5_poe_suborgans_acc']:.1%}(p={mode_entry['cv5_poe_suborgans_perm_p']:.4f}) | "
            f"50%cov_PoE={mode_entry['cv5_poe_suborgans_risk_cov']['50%']['selective_acc']:.1%} (r_C12={mode_entry['c12_correctness_r']:+.3f})"
        )
        if official_res:
            print(
                f"     Official 40->40: GW={official_res['gw_acc_100pct']:.1%} (50%cov={official_res['gw_risk_cov']['50%']['selective_acc']:.1%}) | "
                f"CC={official_res['cc_manifold_acc_100pct']:.1%} (50%cov={official_res['cc_manifold_risk_cov']['50%']['selective_acc']:.1%}) | "
                f"TensorBind={official_res['tensorbind_acc_100pct']:.1%} (50%cov={official_res['tensorbind_risk_cov']['50%']['selective_acc']:.1%})"
            )

    return results


def run_cross_session_procrustes_vault() -> Dict:
    """
    Tests FoldCore/Platonic-Vault cross-session rigid O(D) transfer between two totally
    separate days/headset placements:
      Day A: `muse_word_dataset_canonical.npz` (80 trials)
      Day B: `session_20260331_125700.npz` (200 noisy live trials, 3 months later!)
    Compare:
      (1) Raw zero-shot Day A -> Day B (no rotation alignment)
      (2) Rigid Orthogonal Procrustes Q* in O(D) fit strictly on 4 anchor trials/word
          (16 anchors from Day B), tested on the remaining 184 Day B trials!
    """
    print("\n=== [A2b] Cross-Session Rigid O(D) Vault Transfer (Canonical -> Noisy Live 2026-03-31) ===")
    dA = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    dB = np.load(WF_DATA / "sessions/session_20260331_125700.npz", allow_pickle=True)
    vocab = ["FIRE", "MOUNTAIN", "MUSIC", "RIVER"]
    yA = np.array([vocab.index(str(w)) for w in dA["words"]], dtype=int)
    yB = np.array([vocab.index(str(w)) for w in dB["words"]], dtype=int)

    XA = np.stack([
        extract_physics_eeg_features(adaptive_gram_lockstep_denoise(w, 256.0, mode="adaptive_lockstep")[0], 256.0)
        for w in dA["eeg_windows"].astype(np.float64)
    ])
    XB = np.stack([
        extract_physics_eeg_features(adaptive_gram_lockstep_denoise(w, 256.0, mode="adaptive_lockstep")[0], 256.0)
        for w in dB["eeg_windows"].astype(np.float64)
    ])

    gwA = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.08).fit(XA)
    ZA = gwA.transform(XA)
    # Use Day B's own unsupervised Goldilocks whitener (zero labels!)
    gwB = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.08).fit(XB)
    ZB = gwB.transform(XB)

    PA = class_prototypes_unit(ZA, yA, 4)
    # 1) Direct unaligned transfer Day A -> Day B
    pred_raw, _, _ = runner_up_contrast_scores(ZB, PA, beta=6.0)
    raw_acc = float(np.mean(pred_raw == yB))
    raw_p = perm_pvalue_acc(yB, pred_raw)

    # 2) Repeated 20-seed 4-anchor/word Orthogonal Procrustes Q* in O(d) (16 anchors -> 184 test!)
    rng = np.random.default_rng(123)
    proc_accs, local_only_accs = [], []
    for _ in range(20):
        anc_idx = []
        for c in range(4):
            c_idx = np.where(yB == c)[0]
            anc_idx.extend(rng.choice(c_idx, size=4, replace=False).tolist())
        anc_idx = np.array(sorted(anc_idx))
        te_idx = np.setdiff1d(np.arange(len(yB)), anc_idx)

        # Anchor class centroids in Day B vs Day A -> closed-form orthogonal Procrustes R in O(d)
        PB_anc = class_prototypes_unit(ZB[anc_idx], yB[anc_idx], 4)
        # Project to shared 4D span of prototypes or full space SVD Procrustes:
        M = PB_anc.T @ PA
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
        R_AB = U @ Vt
        ZB_rot = ZB[te_idx] @ R_AB
        pred_p, _, _ = runner_up_contrast_scores(ZB_rot, PA, beta=6.0)
        proc_accs.append(float(np.mean(pred_p == yB[te_idx])))

        # Fair comparator: Day-B-only using ONLY those same 16 anchors
        pred_loc, _, _ = runner_up_contrast_scores(ZB[te_idx], PB_anc, beta=6.0)
        local_only_accs.append(float(np.mean(pred_loc == yB[te_idx])))

    res = {
        "raw_cross_session_acc": raw_acc,
        "raw_cross_session_perm_p": raw_p,
        "procrustes_16anchor_mean_acc": float(np.mean(proc_accs)),
        "procrustes_16anchor_std": float(np.std(proc_accs)),
        "dayB_16anchor_only_mean_acc": float(np.mean(local_only_accs)),
    }
    print(
        f"  Raw A->B: {raw_acc:.1%} (p={raw_p:.4f}) | "
        f"Rigid O(D) Procrustes (16 anchors -> 184 test): {res['procrustes_16anchor_mean_acc']:.1%}±{res['procrustes_16anchor_std']:.1%} "
        f"(vs Day-B 16-anchor local only: {res['dayB_16anchor_only_mean_acc']:.1%})"
    )
    return res


# ---------------------------------------------------------------------------
# A3: 10-Word Muse Zero-NN Manifold <-> Pure-Physics `CC_dirJW_p0.5` 50K Atlas
# ---------------------------------------------------------------------------
def run_a3_10word_semantic_alignment(atlas: PurePhysics50KAtlas) -> Dict:
    print("\n=== [A3] 10-Word Muse Zero-NN Manifold <-> Pure-Physics CC_dirJW_p0.5 (150 trials, 10 words) ===")
    d = np.load(WF_DATA / "muse_word_dataset_big.npz", allow_pickle=True)
    X_raw = d["eeg_windows"].astype(np.float64)  # (150, 102, 4) — 0.4s windows
    words = np.array([str(w) for w in d["words"]])
    vocab = sorted(np.unique(words).tolist())
    y = np.array([vocab.index(w) for w in words], dtype=int)
    fs = float(d["fs"])

    X_feat = np.stack([
        extract_physics_eeg_features(
            adaptive_gram_lockstep_denoise(w, fs=fs, mode="adaptive_lockstep")[0],
            fs=fs,
            bands=CLASSIC_3_BANDS,
        )
        for w in X_raw
    ])

    # 1) 10-way strict 5-fold CV classification (chance = 10%)
    splits = stratified_kfold_indices(y, k=5, seed=42)
    preds_gw = np.zeros(len(y), dtype=int)
    preds_cc = np.zeros(len(y), dtype=int)
    c12_cc = np.zeros(len(y), dtype=np.float64)
    for fi, (tr, te) in enumerate(splits):
        gw = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.10).fit(X_feat[tr])
        P = class_prototypes_unit(gw.transform(X_feat[tr]), y[tr], len(vocab))
        preds_gw[te], _, _ = runner_up_contrast_scores(gw.transform(X_feat[te]), P, beta=6.0)

        cc = ZeroNNCoherenceCapitalEEGManifold(dim=12, p=0.5, max_kappa=5.0, n_steps=100, seed=42 + fi).fit(X_feat[tr])
        Zte, _ = cc.transform(X_feat[te], n_steps=60)
        Pcc = class_prototypes_unit(cc.Z_ref_, y[tr], len(vocab))
        preds_cc[te], c12_cc[te], _ = runner_up_contrast_scores(Zte, Pcc, beta=6.0)

    acc_gw = float(np.mean(preds_gw == y))
    p_gw = perm_pvalue_acc(y, preds_gw)
    acc_cc = float(np.mean(preds_cc == y))
    p_cc = perm_pvalue_acc(y, preds_cc)

    # 2) Oscillator-to-Oscillator Gram Alignment: Zero-NN EEG 10-word manifold vs CC_dirJW_p0.5
    cc_all = ZeroNNCoherenceCapitalEEGManifold(dim=9, p=0.5, max_kappa=5.0, n_steps=120, seed=99).fit(X_feat)
    Z_eeg_10 = class_prototypes_unit(cc_all.Z_ref_, y, len(vocab))  # (10, 9)
    Z_txt_10 = np.stack([atlas.embed_word(w) for w in vocab], axis=0)  # (10, 256)

    K_txt_10 = Z_txt_10 @ Z_txt_10.T
    rsa_obs = float(pairwise_rsa_spearman(Z_eeg_10, K_txt_10))
    cka_obs = float(linear_cka(Z_eeg_10, Z_txt_10))

    # Exact 1,000 word-permutation null on RSA & CKA
    rng = np.random.default_rng(77)
    rsa_null, cka_null = [], []
    for _ in range(1000):
        perm = rng.permutation(len(vocab))
        rsa_null.append(float(pairwise_rsa_spearman(Z_eeg_10[perm], K_txt_10)))
        cka_null.append(float(linear_cka(Z_eeg_10[perm], Z_txt_10)))
    rsa_p = float((np.sum(np.array(rsa_null) >= rsa_obs) + 1) / 1001)
    cka_p = float((np.sum(np.array(cka_null) >= cka_obs) + 1) / 1001)

    # Leave-2-words-out zero-shot Procrustes (45 word pairs): can held-out pair tell which word is which?
    # Note: strictly 2-alternative forced choice (chance = 50%)!
    pair_correct = 0
    pair_total = 0
    for i in range(len(vocab)):
        for j in range(i + 1, len(vocab)):
            tr_w = [k for k in range(len(vocab)) if k not in (i, j)]
            te_w = [i, j]
            chart = fit_rigid_procrustes(Z_eeg_10[tr_w], Z_txt_10[tr_w], d_proj=4)
            Z_hat = chart.transform_source(Z_eeg_10[te_w])  # (2, 4) in text PCA space
            H_te = chart.project_target(Z_txt_10[te_w])      # (2, 4)
            # Cosine matching diag vs swapped
            Z_hat_n = Z_hat / (np.linalg.norm(Z_hat, axis=1, keepdims=True) + EPS)
            H_te_n = H_te / (np.linalg.norm(H_te, axis=1, keepdims=True) + EPS)
            s_correct = float(Z_hat_n[0] @ H_te_n[0] + Z_hat_n[1] @ H_te_n[1])
            s_swapped = float(Z_hat_n[0] @ H_te_n[1] + Z_hat_n[1] @ H_te_n[0])
            if s_correct > s_swapped:
                pair_correct += 1
            pair_total += 1
    l2o_acc = float(pair_correct / pair_total)
    l2o_p = float(stats.binomtest(pair_correct, pair_total, 0.5, alternative="greater").pvalue)

    print(
        f"  10-way 5-CV (chance 10.0%): GW={acc_gw:.1%}(p={p_gw:.4f}) | Zero-NN CC={acc_cc:.1%}(p={p_cc:.4f}) "
        f"(50%cov={eval_risk_coverage(y, preds_cc, c12_cc)['50%']['selective_acc']:.1%})"
    )
    print(
        f"  Zero-NN EEG <-> CC_dirJW_p0.5 (10 words): RSA={rsa_obs:+.4f}(p={rsa_p:.4f}) | CKA={cka_obs:.4f}(p={cka_p:.4f}) "
        f"| Leave-2-Words-Out 2AFC={l2o_acc:.1%} ({pair_correct}/{pair_total}, p={l2o_p:.4f})"
    )
    return {
        "vocab": vocab,
        "n_trials": int(len(y)),
        "chance": 0.10,
        "cv5_goldilocks_acc": acc_gw,
        "cv5_goldilocks_perm_p": p_gw,
        "cv5_zero_nn_cc_acc": acc_cc,
        "cv5_zero_nn_cc_perm_p": p_cc,
        "cv5_zero_nn_cc_risk_cov": eval_risk_coverage(y, preds_cc, c12_cc),
        "eeg_to_cc50k_rsa": rsa_obs,
        "eeg_to_cc50k_rsa_perm_p": rsa_p,
        "eeg_to_cc50k_cka": cka_obs,
        "eeg_to_cc50k_cka_perm_p": cka_p,
        "leave_2_words_out_2afc": l2o_acc,
        "leave_2_words_out_binom_p": l2o_p,
    }


# ---------------------------------------------------------------------------
# A4: Muse 5-Sentence Trajectories — Flat Bag vs Module 31 `tensorBind`
# ---------------------------------------------------------------------------
def run_a4_muse_sentences(atlas: PurePhysics50KAtlas) -> Dict:
    print("\n=== [A4] Muse 5-Sentence Trajectories (10 trials x 21 windows): Flat Bag vs Module 31 tensorBind ===")
    d = np.load(WF_DATA / "muse_sentence_dataset_canonical.npz", allow_pickle=True)
    trajs = d["eeg_trajs"]  # 10 trials, each (21, 102, 4)
    sents = [str(s) for s in d["sentences"]]
    uniq_s = sorted(list(set(sents)))
    y = np.array([uniq_s.index(s) for s in sents], dtype=int)
    fs = float(d["fs"])

    # Extract per-window clean physics features -> (10, 21, F)
    W_feats = []
    for i in range(len(trajs)):
        tr_i = np.asarray(trajs[i], dtype=np.float64)
        wf_i = np.stack([
            extract_physics_eeg_features(
                adaptive_gram_lockstep_denoise(tr_i[t], fs=fs, mode="adaptive_lockstep")[0],
                fs=fs,
                bands=CLASSIC_3_BANDS,
            )
            for t in range(len(tr_i))
        ])
        W_feats.append(wf_i)
    W_arr = np.stack(W_feats, axis=0)  # (10, 21, F)

    # Group 21 windows into 7 clean temporal phases (3 windows averaged per phase) for Module 31 tensorBind
    P_slots = 7
    role_K = orthogonal_role_keys(P_slots, P_slots, seed=777)

    # Strict Leave-1-Trial-Out CV (each sentence has 2 trials -> train has 1 trial of each of 5 sentences!)
    pred_bag = np.zeros(len(y), dtype=int)
    pred_tb = np.zeros(len(y), dtype=int)
    for i in range(len(y)):
        tr = np.array([j for j in range(len(y)) if j != i])
        gw = GoldilocksWhitener(max_kappa=4.0, ridge_frac=0.15).fit(W_arr[tr].reshape(-1, W_arr.shape[2]))

        def _encode_bag(idx: int) -> np.ndarray:
            z = gw.transform(W_arr[idx])
            m = np.mean(z, axis=0)
            return m / (np.linalg.norm(m) + EPS)

        def _encode_tb(idx: int) -> np.ndarray:
            z = gw.transform(W_arr[idx])  # (21, F)
            slots = np.stack([np.mean(z[3 * p : 3 * (p + 1)], axis=0) for p in range(P_slots)])
            slots /= np.linalg.norm(slots, axis=1, keepdims=True) + EPS
            return tensor_bind_trajectory(slots, role_K)

        Ztr_bag = np.stack([_encode_bag(j) for j in tr])
        Ztr_tb = np.stack([_encode_tb(j) for j in tr])
        P_bag = class_prototypes_unit(Ztr_bag, y[tr], len(uniq_s))
        P_tb = class_prototypes_unit(Ztr_tb, y[tr], len(uniq_s))

        pred_bag[i] = int(np.argmax(_encode_bag(i) @ P_bag.T))
        pred_tb[i] = int(np.argmax(_encode_tb(i) @ P_tb.T))

    acc_bag = float(np.mean(pred_bag == y))
    acc_tb = float(np.mean(pred_tb == y))
    p_bag = float(stats.binomtest(int(np.sum(pred_bag == y)), len(y), 0.2, alternative="greater").pvalue)
    p_tb = float(stats.binomtest(int(np.sum(pred_tb == y)), len(y), 0.2, alternative="greater").pvalue)

    # Trajectory kinematics vs CC_dirJW_p0.5 sentence token curvature (strictly pure-physics text!)
    gw_all = GoldilocksWhitener(max_kappa=4.0, ridge_frac=0.15).fit(W_arr.reshape(-1, W_arr.shape[2]))
    real_corrs, shuf_corrs = [], []
    rng = np.random.default_rng(101)
    for i, s in enumerate(sents):
        _, Z_txt = atlas.embed_sentence_tokens(s)  # (L, 256)
        Z_eeg = gw_all.transform(W_arr[i])  # (21, F)
        L = len(Z_txt)
        if L < 4:
            continue
        # Resample EEG trajectory cleanly into L bins to match token steps
        bins = np.array_split(Z_eeg, L, axis=0)
        Z_eeg_L = np.stack([np.mean(b, axis=0) for b in bins])
        Z_eeg_L /= np.linalg.norm(Z_eeg_L, axis=1, keepdims=True) + EPS

        def _turning_angles(Z: np.ndarray) -> np.ndarray:
            v = np.diff(Z, axis=0)
            v /= np.linalg.norm(v, axis=1, keepdims=True) + EPS
            return np.arccos(np.clip(np.sum(v[:-1] * v[1:], axis=1), -1.0, 1.0))

        curv_txt = _turning_angles(Z_txt)
        curv_eeg = _turning_angles(Z_eeg_L)
        if np.std(curv_txt) > 1e-8 and np.std(curv_eeg) > 1e-8:
            real_corrs.append(float(np.corrcoef(curv_txt, curv_eeg)[0, 1]))
            # Shuffled EEG order null (100 perms)
            sc = []
            for _ in range(100):
                ce = _turning_angles(Z_eeg_L[rng.permutation(L)])
                if np.std(ce) > 1e-8:
                    sc.append(float(np.corrcoef(curv_txt, ce)[0, 1]))
            shuf_corrs.append(float(np.mean(sc)))

    print(
        f"  LOO 5-sentence acc (chance 20%, N=10): Flat Bag={acc_bag:.1%}(p={p_bag:.4f}) "
        f"| Module 31 tensorBind={acc_tb:.1%}(p={p_tb:.4f})"
    )
    print(
        f"  EEG vs CC_dirJW_p0.5 sentence turning-angle corr: real={np.mean(real_corrs):+.4f} vs shuf={np.mean(shuf_corrs):+.4f} (n={len(real_corrs)})"
    )
    return {
        "n_trials": int(len(y)),
        "sentences": uniq_s,
        "chance": 0.20,
        "loo_flat_bag_acc": acc_bag,
        "loo_flat_bag_binom_p": p_bag,
        "loo_tensorbind_acc": acc_tb,
        "loo_tensorbind_binom_p": p_tb,
        "turning_angle_corr_real_mean": float(np.mean(real_corrs)) if real_corrs else 0.0,
        "turning_angle_corr_shuf_mean": float(np.mean(shuf_corrs)) if shuf_corrs else 0.0,
    }


def main() -> None:
    t_start = time.perf_counter()
    atlas = PurePhysics50KAtlas()
    out: Dict = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    out["A1_forensic_audit"] = run_a1_forensic_audit()

    # A2 Datasets
    d_can = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    v4 = ["FIRE", "MOUNTAIN", "MUSIC", "RIVER"]
    y_can = np.array([v4.index(str(w)) for w in d_can["words"]], dtype=int)
    tr_can = np.where(d_can["phases"] == "calib")[0]
    te_can = np.where(d_can["phases"] == "test")[0]
    out["A2_canonical_80"] = evaluate_4word_dataset(
        "canonical_80", d_can["eeg_windows"].astype(np.float64), y_can, v4, float(d_can["fs"]), (tr_can, te_can)
    )

    d_comb = np.load(WF_DATA / "muse_word_dataset_combined_240.npz", allow_pickle=True)
    y_comb = np.array([v4.index(str(w)) for w in d_comb["words"]], dtype=int)
    out["A2_combined_240"] = evaluate_4word_dataset(
        "combined_240", d_comb["eeg_windows"].astype(np.float64), y_comb, v4, float(d_comb["fs"])
    )

    d_live = np.load(WF_DATA / "sessions/session_20260331_125700.npz", allow_pickle=True)
    y_live = np.array([v4.index(str(w)) for w in d_live["words"]], dtype=int)
    out["A2_noisy_live_20260331_200"] = evaluate_4word_dataset(
        "noisy_live_20260331_200 (62.7uV TP9)",
        d_live["eeg_windows"].astype(np.float64),
        y_live,
        v4,
        float(d_live["fs"]),
    )

    out["A2b_cross_session_procrustes"] = run_cross_session_procrustes_vault()
    out["A3_10word_big_semantic"] = run_a3_10word_semantic_alignment(atlas)
    out["A4_5sentence_tensorbind"] = run_a4_muse_sentences(atlas)

    out["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot A completed in {out['total_elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
