"""
Pilot E1-v3 — Apples-to-Apples Living Mind CLR (`dK/dt != 0`) on the `31.5%` Zero-Shot 3-Month
Cross-Session Baseline (`30D` `robust_car` Log-SPD: `canonical_80` -> `noisy_live_20260331_200`).

In `Pilot E1-v2`, we discovered TWO surprises:
  1. Simply compressing `328D -> 30D` `robust_car` Log-SPD ALREADY broke the 3-month zero-shot
     cross-session wall: **`31.5%` (`63/200`, zero Session-2 labels!)** vs legacy `24.8%`!
  2. `E1-v2` ran Living Mind CLR on the weaker `22.5%` rest-recentered 5-band features rather
     than on top of the `31.5%` `30D` `robust_car` features!
Here we run ALL 8 arms strictly apples-to-apples on the EXACT SAME `30D` `robust_car` Log-SPD features!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import GoldilocksWhitener, adaptive_gram_lockstep_denoise  # noqa: E402
from run_audit_and_ablation import extract_compact_spd_only  # noqa: E402
from run_pilot_a_muse_clean_room import class_prototypes_unit, perm_pvalue_acc  # noqa: E402
from run_pilot_e_v2_refinements import LeanCoherenceGatedLivingMind, V4, WF_DATA  # noqa: E402

OUT_JSON = _THIS_DIR / "results_pilot_e1_v3_3band_clr.json"


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT E1-v3] Apples-to-Apples Living Mind CLR on 30D 3-Band Cross-Session Baseline ===")
    d1 = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    d2 = np.load(WF_DATA / "sessions/session_20260331_125700.npz", allow_pickle=True)
    X1_raw, y1 = d1["eeg_windows"].astype(np.float64), np.array([V4.index(str(w)) for w in d1["words"]])
    X2_raw, y2 = d2["eeg_windows"].astype(np.float64), np.array([V4.index(str(w)) for w in d2["words"]])
    phases2 = [str(p) for p in d2["phases"]]
    fs1, fs2 = float(d1["fs"]), float(d2["fs"])

    X1 = np.stack([extract_compact_spd_only(adaptive_gram_lockstep_denoise(w, fs=fs1, mode="robust_car")[0], fs1) for w in X1_raw])
    X2 = np.stack([extract_compact_spd_only(adaptive_gram_lockstep_denoise(w, fs=fs2, mode="robust_car")[0], fs2) for w in X2_raw])

    gw1 = GoldilocksWhitener(max_kappa=4.5, ridge_frac=0.12).fit(X1)
    P_sem = class_prototypes_unit(gw1.transform(X1), y1, 4)
    mu1 = X1.mean(axis=0)
    cov1 = np.cov(X1, rowvar=False) + 1e-4 * np.eye(X1.shape[1])

    def run_arm(order, fbm, cg, aw, dinv, pw=2.5, seed=42):
        lm = LeanCoherenceGatedLivingMind(
            P_sem=P_sem,
            mu_init=mu1,
            cov_init=cov1,
            rho_gate=0.15,
            prior_weight=pw,
            use_coherence_gate=cg,
            adapt_whitener=aw,
            ewma_cov=0.02,
        )
        rng = np.random.default_rng(seed)
        N = len(order)
        preds = np.zeros(N, dtype=int)
        trues = np.zeros(N, dtype=int)
        ph = [phases2[i] for i in order]
        for step, idx in enumerate(order):
            x = X2[idx]
            yt = int(y2[idx])
            yp, c12, u, r_t = lm.predict(x)
            preds[step] = yp
            trues[step] = yt
            if dinv and ph[step] == "invalid":
                continue
            lm.update_cov(x, r_t)
            if fbm == "none":
                continue
            elif fbm == "unsupervised_cov_only":
                continue
            elif fbm == "unsupervised_clr":
                if c12 > 0.30 and r_t > 0.60:
                    lm.update_clr(u, yp, r_t, conf=c12 * 0.5)
            elif fbm == "full_fb":
                lm.update_clr(u, yt, r_t, conf=1.0)
            elif fbm == "sparse_25pct":
                if rng.random() < 0.25:
                    lm.update_clr(u, yt, r_t, conf=1.0)
            elif fbm == "first_half_freeze":
                if step < N // 2:
                    lm.update_clr(u, yt, r_t, conf=1.0)
        tl = np.array([p in ("test", "live") for p in ph])
        return {
            "all": float(np.mean(preds == trues)),
            "first": float(np.mean(preds[: N // 2] == trues[: N // 2])),
            "second": float(np.mean(preds[N // 2 :] == trues[N // 2 :])),
            "test_live_48": float(np.mean(preds[tl] == trues[tl])),
            "p_all": perm_pvalue_acc(trues, preds),
            "p_second": perm_pvalue_acc(trues[N // 2 :], preds[N // 2 :]),
            "upd": lm.n_updates,
            "gated": lm.n_gated_out,
        }

    arms = [
        ("1_FROZEN_dK0_ZeroLabels", "none", True, False, False, 2.5),
        ("2_UNSUP_CovAdapt_ZeroLabels", "unsupervised_cov_only", True, True, False, 2.5),
        ("3_LM_UNSUP_CLR_ZeroLabels", "unsupervised_clr", True, True, False, 2.5),
        ("4_UNGATED_Hebbian_NoLean", "full_fb", False, True, False, 2.0),
        ("5_LM_CLR_DropLegacyInvalid", "full_fb", True, True, True, 2.0),
        ("6_LM_CLR_Sparse25pct_100Cov", "sparse_25pct", True, True, False, 2.0),
        ("7_LM_CLR_FullStream_100Cov", "full_fb", True, True, False, 2.0),
        ("8_LM_CLR_Adapt1stHalf_Freeze", "first_half_freeze", True, True, False, 2.0),
    ]

    print("\n  --- [Protocol 1: True Chronological Order (0..199)] ---")
    chrono = {}
    for name, fbm, cg, aw, dinv, pw in arms:
        r = run_arm(np.arange(len(y2)), fbm, cg, aw, dinv, pw, seed=42)
        chrono[name] = r
        star = " ***" if r["p_all"] < 0.01 else (" *" if r["p_all"] < 0.05 else "")
        print(
            f"    {name:30s}: All={r['all']:.1%}(p={r['p_all']:.4f}) | 1st={r['first']:.1%} | "
            f"2ndHalf={r['second']:.1%}(p={r['p_second']:.4f}) | Test+Live48={r['test_live_48']:.1%} "
            f"[upd={r['upd']}, gated={r['gated']}]{star}"
        )

    print("\n  --- [Protocol 2: 20x Randomized Interleaved Streams (Zero Block/Order Confound)] ---")
    rand = {}
    per_arm_late = {}
    for name, fbm, cg, aw, dinv, pw in arms:
        alls, firsts, seconds = [], [], []
        for s in range(20):
            ord_s = np.random.default_rng(1000 + s).permutation(len(y2))
            r = run_arm(ord_s, fbm, cg, aw, dinv, pw, seed=2000 + s)
            alls.append(r["all"])
            firsts.append(r["first"])
            seconds.append(r["second"])
        per_arm_late[name] = np.array(seconds)
        _, p_gt25 = stats.ttest_1samp(seconds, 0.25, alternative="greater")
        rand[name] = {
            "mean_all": float(np.mean(alls)),
            "mean_early": float(np.mean(firsts)),
            "mean_late": float(np.mean(seconds)),
            "std_late": float(np.std(seconds)),
            "p_late_gt_25": float(p_gt25),
        }
        print(
            f"    {name:30s}: All={np.mean(alls):.1%} | Early={np.mean(firsts):.1%} -> "
            f"Late(101..200)={np.mean(seconds):.1%}±{np.std(seconds):.1%} (p_gt25={p_gt25:.2e})"
        )

    # Paired contrasts on Late(101..200) across the 20 identical streams!
    contrasts = {}
    for a, b in [
        ("7_LM_CLR_FullStream_100Cov", "1_FROZEN_dK0_ZeroLabels"),
        ("7_LM_CLR_FullStream_100Cov", "4_UNGATED_Hebbian_NoLean"),
        ("7_LM_CLR_FullStream_100Cov", "5_LM_CLR_DropLegacyInvalid"),
        ("6_LM_CLR_Sparse25pct_100Cov", "1_FROZEN_dK0_ZeroLabels"),
        ("3_LM_UNSUP_CLR_ZeroLabels", "1_FROZEN_dK0_ZeroLabels"),
    ]:
        diff = per_arm_late[a] - per_arm_late[b]
        _, p_pair = stats.ttest_rel(per_arm_late[a], per_arm_late[b], alternative="greater")
        contrasts[f"{a}_vs_{b}"] = {"delta_late": float(np.mean(diff)), "paired_p": float(p_pair)}
        print(f"    PAIRED {a} vs {b}: Δlate={np.mean(diff):+.2%} (p={p_pair:.4g})")

    out = {"chronological": chrono, "randomized_20seeds": rand, "contrasts": contrasts, "elapsed_s": round(time.perf_counter() - t0, 2)}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot E1-v3 completed in {out['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
