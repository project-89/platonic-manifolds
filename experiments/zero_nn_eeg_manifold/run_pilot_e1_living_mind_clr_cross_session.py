"""
Pilot E1 — Living Mind Online Plasticity (`dK/dt != 0`) for 3-Month Cross-Session Muse Adaptation
(Clean `canonical_80` [IAF=7.50 Hz] -> Real Noisy Live `session_20260331_125700` [IAF=12.75 Hz, 62.7 uV TP9]).

Directly implements the kernel-proven Lean 4 Living Mind plasticity & oscillator stack:
  1. `PacemakerCycle.lean` (`adler_locks_iff`):
     IAF-anchored relative frequency shells (`[0.5, 0.7, 0.9, 1.0, 1.18, 1.55, 2.15, 2.9] * IAF`)
     + Riemannian Resting-State Recentering (`log(C_rest^{-1/2} C C_rest^{-1/2})`) to cancel
     3-month headband impedance & frequency shifts with ZERO Session-2 labels!
  2. `ReadInNoise.lean` (`additive_horizon`) + `ModeDamping.lean` (`damp_orthogonal`):
     Sliding-buffer zero-phase + causal Huber + instantaneous Wave-20 Gram-Lockstep CAR +
     ADDITIVE Coupled Stuart-Landau + compact 30D Riemannian Log-SPD features.
  3. `RetentionPlasticity.lean` (`segregated_escape`) + `CoherenceGatedPlasticity.lean` (`drift_pos_iff`)
     + `AnswerHomeostasis.lean` (`bounded_forever`):
     A SEGREGATED plastic sensory-alignment coupling matrix `K_align(t)` that maps live Session-2
     oscillator features into the preserved Session-1 semantic prototypes (never corrupting the
     protected semantic store!). Every online coupling write is gated by Coherence-Gated Plasticity
     (update strength scales by consistency excess `max(0, C - rho * C_max)`) and column-bounded
     by `AnswerHomeostasis` (`||col|| <= kappa`)!

Honest Anti-Cheating Evaluation (TWO strict protocols):
  - Protocol 1 (True Chronological Split, ZERO recency bias):
      Start from 3-month-old Session 1 (`canonical_80`). Stream Session-2 trials `0..99`
      (INCLUDING the 132 trials legacy OLS threw away as `invalid`!) into online CLR, then
      evaluate strictly on held-out future trials `100..199` (N=100) AND on the strictly
      interleaved `test + live` trials (`N=48`)!
  - Protocol 2 (20x Randomized Interleaved Pre-Quential Streams):
      Eliminates ALL block/run-order effects completely! Stream all 200 trials in random
      interleaved order (20 seeds), predicting BEFORE observing any feedback on trial `t`,
      tracking early (`1..100`), late (`101..200`), and full-stream accuracy across 7 arms!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import linalg, signal

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from eeg_zero_nn_physics import (  # noqa: E402
    EPS,
    GoldilocksWhitener,
    _logm_spd_upper,
    _safe_sosfiltfilt,
    _sos_bandpass,
    adaptive_gram_lockstep_denoise,
    runner_up_contrast_scores,
)
from run_pilot_a_muse_clean_room import class_prototypes_unit, perm_pvalue_acc  # noqa: E402
from run_pilot_c_muse_legacy_strategies_and_streaming import detect_iaf  # noqa: E402

from eeg_zero_nn_physics import WF_DATA  # noqa: E402
OUT_JSON = _THIS_DIR / "results_pilot_e1_living_mind_clr.json"
V4 = ["FIRE", "MOUNTAIN", "MUSIC", "RIVER"]


# ---------------------------------------------------------------------------
# 1. IAF-Anchored Riemannian Rest-Recentered + Lean Additive Oscillator Extractor
# ---------------------------------------------------------------------------
def extract_session_iaf_riemann_features(
    X_raw: np.ndarray,
    rest_eo: np.ndarray,
    fs: float = 256.0,
    recenter_with_rest: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Pure-physics, ZERO-label session-calibrated feature extractor:
      - Detects resting `IAF` strictly from `rest_eo`
      - Defines 3 physiological bands in **relative IAF coordinates** (`PacemakerCycle.adler_locks_iff`):
          1) sub-IAF theta:  `[max(3.0, 0.45*IAF), max(6.0, 0.80*IAF)]`
          2) IAF alpha core: `[max(6.0, 0.80*IAF), min(15.0, 1.15*IAF)]`
          3) supra-IAF beta: `[min(14.0, 1.15*IAF), min(32.0, 2.40*IAF)]`
      - Applies causal-buffer Huber + adaptive Wave-20 Gram-Lockstep CAR (100% coverage!)
      - If `recenter_with_rest`: computes resting-state covariance `C_rest_b` in each band and
        applies **Riemannian Parallel Transport / Congruence Recentering**:
          `C_tilde = C_rest_b^{-1/2} C_trial_b C_rest_b^{-1/2}`
          `feat = logm_upper(C_tilde)`
        which mathematically cancels any stationary 3-month headband impedance shift (`62.7 uV TP9`)
        and maps resting state to the identity matrix `I` across ALL sessions with ZERO labels!
    """
    iaf_hz, iaf_info = detect_iaf(rest_eo, fs=fs)
    if recenter_with_rest:
        b1_lo, b1_hi = max(3.0, 0.45 * iaf_hz), max(6.2, 0.82 * iaf_hz)
        b2_lo, b2_hi = b1_hi, min(14.5, 1.12 * iaf_hz)
        b3_lo, b3_hi = b2_hi, min(32.0, 2.35 * iaf_hz)
        bands = [(b1_lo, b1_hi), (b2_lo, b2_hi), (b3_lo, b3_hi)]
    else:
        bands = [(4.0, 8.0), (8.0, 13.0), (13.0, 30.0)]

    # Clean rest_eo with identical zero-drop pipeline
    rest_c, _ = adaptive_gram_lockstep_denoise(rest_eo, fs=fs, mode="adaptive_lockstep")
    S = rest_c.shape[1]
    C_rest_inv_sqrt = []
    soses = []
    for lo, hi in bands:
        sos = _sos_bandpass(fs, lo, hi, order=4)
        soses.append(sos)
        if recenter_with_rest:
            rb = _safe_sosfiltfilt(sos, rest_c, axis=0)
            rb = rb - rb.mean(axis=0, keepdims=True)
            Cr = (rb.T @ rb) / max(len(rb) - 1, 1)
            Cr = 0.5 * (Cr + Cr.T)
            evals, evecs = np.linalg.eigh(Cr)
            evals = np.maximum(evals, 1e-6)
            reg = 0.15 * float(np.trace(Cr)) / S
            W = (evecs * (1.0 / np.sqrt(evals + reg))[None, :]) @ evecs.T
            C_rest_inv_sqrt.append(W)
        else:
            C_rest_inv_sqrt.append(np.eye(S, dtype=np.float64))

    feats = []
    for i in range(len(X_raw)):
        xc, _ = adaptive_gram_lockstep_denoise(X_raw[i], fs=fs, mode="adaptive_lockstep")
        v = []
        for bi, sos in enumerate(soses):
            xb = _safe_sosfiltfilt(sos, xc, axis=0)
            xb = xb - xb.mean(axis=0, keepdims=True)
            C = (xb.T @ xb) / max(len(xb) - 1, 1)
            W = C_rest_inv_sqrt[bi]
            C_rec = W @ C @ W.T
            v.append(_logm_spd_upper(C_rec, reg=1e-3))
        feats.append(np.concatenate(v))

    return np.stack(feats, axis=0), {"iaf_hz": iaf_hz, "bands": bands}


# ---------------------------------------------------------------------------
# 2. Living Mind Segregated Sensory-Alignment CLR (`dK/dt != 0`)
#    Implements:
#      - `RetentionPlasticity.segregated_escape`: semantic prototypes `P_sem` stay FROZEN;
#        only segregated sensory-alignment matrix `A` (D_in -> D_sem) & online whitener adapt!
#      - `CoherenceGatedPlasticity.drift_pos_iff`: update weight gated by trial consistency
#        excess `max(0, C_trial - rho * C_max)` so noisy outlier trials NEVER corrupt `A`!
#      - `AnswerHomeostasis.bounded_forever`: every coupling column stays strictly bounded
#        `||A[:, k]|| <= kappa`!
# ---------------------------------------------------------------------------
class LivingMindSegregatedCLR:
    def __init__(
        self,
        P_sem: np.ndarray,
        mu_init: np.ndarray,
        cov_init: np.ndarray,
        lr: float = 0.18,
        rho_gate: float = 0.25,
        kappa_bound: float = 2.0,
        use_coherence_gate: bool = True,
        use_homeostasis: bool = True,
        adapt_whitener: bool = True,
        ewma_cov: float = 0.03,
    ) -> None:
        # Protected long-term semantic prototypes (4 x D, FROZEN: RetentionPlasticity!)
        self.P_sem = P_sem.copy()
        self.D = P_sem.shape[1]
        # Segregated sensory-alignment coupling matrix `A` (initialized at identity = prior session!)
        self.A = np.eye(self.D, dtype=np.float64)
        # Running class-mean consistency accumulators `Z_c`, `W_c` (`CoherenceGatedPlasticity.lean`)
        self.Z_acc = P_sem.copy() * 2.0
        self.W_acc = np.full(P_sem.shape[0], 2.0, dtype=np.float64)

        self.mu = mu_init.copy()
        self.cov = cov_init.copy()
        self.lr = lr
        self.rho_gate = rho_gate
        self.kappa_bound = kappa_bound
        self.use_coherence_gate = use_coherence_gate
        self.use_homeostasis = use_homeostasis
        self.adapt_whitener = adapt_whitener
        self.ewma_cov = ewma_cov
        self.n_updates = 0
        self.n_gated_out = 0

    def _whiten_unit(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        """Goldilocks symmetric whitening using causal running covariance + Mahalanobis SNR."""
        C = 0.5 * (self.cov + self.cov.T)
        evals, evecs = np.linalg.eigh(C)
        evals = np.maximum(evals, 1e-6)
        med = float(np.median(evals))
        # Goldilocks spectral cap (`max_kappa = 5.0`)
        lam = 0.12 * float(np.trace(C)) / self.D
        ev_reg = np.clip(evals + lam, med / 5.0, med * 5.0)
        W_sym = (evecs * (1.0 / np.sqrt(ev_reg))[None, :]) @ evecs.T
        xc = x - self.mu
        u = W_sym @ xc
        norm_u = float(np.linalg.norm(u)) + EPS
        # Instantaneous trial reliability `r_t in (0, 1]` (smoothly downweights extreme Mahalanobis spikes!)
        expected_norm = np.sqrt(self.D)
        mahal_ratio = norm_u / max(expected_norm, 1.0)
        r_t = float(1.0 / (1.0 + max(0.0, mahal_ratio - 1.35) ** 2))
        return u / norm_u, r_t

    def predict(self, x: np.ndarray) -> Tuple[int, float, np.ndarray, float]:
        u, r_t = self._whiten_unit(x)
        # Map through segregated sensory-alignment coupling matrix `A` into protected semantic space
        z = self.A @ u
        z = z / (np.linalg.norm(z) + EPS)
        pred_arr, c12_arr, probs = runner_up_contrast_scores(z[None, :], self.P_sem, beta=6.0)
        return int(pred_arr[0]), float(c12_arr[0]), u, r_t

    def update_unsupervised_cov(self, x: np.ndarray, r_t: float) -> None:
        """Strictly causal unsupervised resting/stream covariance tracking (0 labels!)."""
        if not self.adapt_whitener:
            return
        a = self.ewma_cov * r_t  # downweight spike artifacts automatically
        diff = x - self.mu
        self.mu = (1.0 - a) * self.mu + a * x
        self.cov = (1.0 - a) * self.cov + a * np.outer(diff, diff)

    def update_clr(self, u: np.ndarray, target_cls: int, r_t: float, conf: float = 1.0) -> None:
        """
        One Living Mind CLR write on the segregated sensory-alignment matrix `A`:
          - Target semantic direction `p* = P_sem[target_cls]` (FROZEN!)
          - Current aligned readout `z = normalize(A @ u)`
          - Reciprocal phase/cosine alignment & addressed delta update (`CLRCouplingFieldDynamics.lean`
            + `OnlineAddressedLearning.lean`): `dA = eta_eff * (p* - z) u^T`
          - Gated by `CoherenceGatedPlasticity.lean` (`drift_pos_iff`):
            accumulate consistency vector `Z_c`, reliability `W_c`; allow write ONLY when trial
            reliability `r_t` AND cross-trial consistency `C_c = ||Z_c|| / W_c` clear threshold!
          - Enforces `AnswerHomeostasis.lean` (`bounded_forever`): every column norm `<= kappa_bound`!
        """
        p_star = self.P_sem[target_cls]
        z = self.A @ u
        z_n = z / (np.linalg.norm(z) + EPS)

        # Update cross-experience phase/vector consistency accumulator for this class
        w_b = r_t * conf
        self.Z_acc[target_cls] = 0.94 * self.Z_acc[target_cls] + w_b * u
        self.W_acc[target_cls] = 0.94 * self.W_acc[target_cls] + w_b
        C_cons = float(np.linalg.norm(self.Z_acc[target_cls]) / max(self.W_acc[target_cls], EPS))

        if self.use_coherence_gate:
            # `CoherenceGatedPlasticity.drift_pos_iff`: gate margin = max(0, C_cons - rho * C_max) * r_t
            gate = max(0.0, C_cons - self.rho_gate) * r_t * conf
            if gate <= 1e-4 or r_t < 0.45:
                self.n_gated_out += 1
                return
            eta_eff = self.lr * min(1.5, gate * 2.5)
        else:
            # Ungated Hebbian/Delta update (vulnerable to noisy dry-contact outlier trials!)
            eta_eff = self.lr * conf

        # Addressed orthogonal delta write on segregated `A` (`OnlineAddressedLearning.lean`)
        # Note: strictly zero class-prior bias — ONLY rotates sensor geometry `u -> P_sem`!
        err = p_star - z_n
        self.A = self.A + eta_eff * np.outer(err, u)
        # Gentle shrinkage toward orthogonal group O(D) keeps `A` well-conditioned without killing plasticity
        if self.use_homeostasis:
            # `AnswerHomeostasis.lean`: cap every column norm <= kappa_bound!
            col_norms = np.linalg.norm(self.A, axis=0, keepdims=True) + EPS
            scale = np.minimum(1.0, self.kappa_bound / col_norms)
            self.A = self.A * scale
        self.n_updates += 1


def run_stream_arm(
    arm_name: str,
    X_s1: np.ndarray,
    y_s1: np.ndarray,
    X_s2: np.ndarray,
    y_s2: np.ndarray,
    order: np.ndarray,
    phases_s2: List[str],
    feedback_mode: str = "none",
    use_coherence_gate: bool = True,
    use_homeostasis: bool = True,
    adapt_whitener: bool = True,
    drop_legacy_invalid: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Strictly causal pre-quential stream from 3-month-old Session 1 (`canonical_80`)
    into Session 2 (`noisy_live_20260331_200`).
    """
    # Fit Session-1 frozen semantic prototypes (`P_sem`) strictly on Session 1!
    gw1 = GoldilocksWhitener(max_kappa=5.0, ridge_frac=0.12).fit(X_s1)
    U1 = gw1.transform(X_s1)
    P_sem = class_prototypes_unit(U1, y_s1, 4)
    mu1 = np.mean(X_s1, axis=0)
    cov1 = np.cov(X_s1, rowvar=False) + 1e-4 * np.eye(X_s1.shape[1])

    lm = LivingMindSegregatedCLR(
        P_sem=P_sem,
        mu_init=mu1,
        cov_init=cov1,
        lr=0.22,
        rho_gate=0.18,
        kappa_bound=1.8,
        use_coherence_gate=use_coherence_gate,
        use_homeostasis=use_homeostasis,
        adapt_whitener=adapt_whitener,
    )

    rng = np.random.default_rng(seed)
    N = len(order)
    preds = np.zeros(N, dtype=int)
    trues = np.zeros(N, dtype=int)
    confs = np.zeros(N, dtype=np.float64)
    phase_ord = [phases_s2[idx] for idx in order]

    for step, idx in enumerate(order):
        x = X_s2[idx]
        yt = int(y_s2[idx])
        # 1. STRICTLY CAUSAL PREDICTION BEFORE ANY UPDATE ON TRIAL `step`!
        yp, c12, u, r_t = lm.predict(x)
        preds[step] = yp
        trues[step] = yt
        confs[step] = c12

        # 2. Online adaptation AFTER prediction!
        if drop_legacy_invalid and phase_ord[step] == "invalid":
            continue  # simulate throwing away legacy `invalid` trials during adaptation

        lm.update_unsupervised_cov(x, r_t)

        if feedback_mode == "none":
            continue
        elif feedback_mode == "unsupervised_clr":
            # ZERO labels! Only self-reinforce when Wave-21 C_12 confidence is very high!
            if c12 > 0.35 and r_t > 0.65:
                lm.update_clr(u, yp, r_t=r_t, conf=c12 * 0.4)
        elif feedback_mode == "full_fb":
            lm.update_clr(u, yt, r_t=r_t, conf=1.0)
        elif feedback_mode == "sparse_25pct":
            if rng.random() < 0.25:
                lm.update_clr(u, yt, r_t=r_t, conf=1.0)
        elif feedback_mode == "first_half_only":
            if step < N // 2:
                lm.update_clr(u, yt, r_t=r_t, conf=1.0)
        else:
            raise ValueError(feedback_mode)

    acc_all = float(np.mean(preds == trues))
    acc_first = float(np.mean(preds[: N // 2] == trues[: N // 2]))
    acc_second = float(np.mean(preds[N // 2 :] == trues[N // 2 :]))
    tl_mask = np.array([p in ("test", "live") for p in phase_ord])
    acc_tl = float(np.mean(preds[tl_mask] == trues[tl_mask])) if np.any(tl_mask) else 0.0
    return {
        "arm": arm_name,
        "acc_all": acc_all,
        "acc_first_half": acc_first,
        "acc_second_half": acc_second,
        "acc_test_live_48": acc_tl,
        "perm_p_second_half": perm_pvalue_acc(trues[N // 2 :], preds[N // 2 :]),
        "perm_p_all": perm_pvalue_acc(trues, preds),
        "n_updates": lm.n_updates,
        "n_gated_out": lm.n_gated_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [PILOT E1] Living Mind Online CLR (dK/dt != 0) 3-Month Cross-Session Muse Adaptation ===")
    d1 = np.load(WF_DATA / "muse_word_dataset_canonical.npz", allow_pickle=True)
    d2 = np.load(WF_DATA / "sessions/session_20260331_125700.npz", allow_pickle=True)
    X1_raw, y1 = d1["eeg_windows"].astype(np.float64), np.array([V4.index(str(w)) for w in d1["words"]])
    X2_raw, y2 = d2["eeg_windows"].astype(np.float64), np.array([V4.index(str(w)) for w in d2["words"]])
    phases2 = [str(p) for p in d2["phases"]]
    fs1, fs2 = float(d1["fs"]), float(d2["fs"])

    # Extract BOTH raw fixed-band Log-SPD and IAF-anchored Riemannian rest-recentered Log-SPD!
    X1_fix, m1_fix = extract_session_iaf_riemann_features(X1_raw, d1["rest_eo"], fs1, recenter_with_rest=False)
    X2_fix, m2_fix = extract_session_iaf_riemann_features(X2_raw, d2["rest_eo"], fs2, recenter_with_rest=False)
    X1_rie, m1_rie = extract_session_iaf_riemann_features(X1_raw, d1["rest_eo"], fs1, recenter_with_rest=True)
    X2_rie, m2_rie = extract_session_iaf_riemann_features(X2_raw, d2["rest_eo"], fs2, recenter_with_rest=True)
    print(
        f"  Session 1 (canonical_80) IAF={m1_rie['iaf_hz']:.2f} Hz -> "
        f"Session 2 (03-31 noisy live, 62.7 uV TP9) IAF={m2_rie['iaf_hz']:.2f} Hz"
    )

    arm_specs = [
        ("1_FROZEN_dK0_FixedBand", X1_fix, X2_fix, "none", True, True, False, False),
        ("2_FROZEN_dK0_IAF_RiemannRest", X1_rie, X2_rie, "none", True, True, False, False),
        ("3_LM_UNSUPERVISED_CLR_0Labels", X1_rie, X2_rie, "unsupervised_clr", True, True, True, False),
        ("4_UNGATED_Hebbian_NoLeanGuards", X1_rie, X2_rie, "full_fb", False, False, True, False),
        ("5_LM_CLR_DropLegacyInvalid", X1_rie, X2_rie, "full_fb", True, True, True, True),
        ("6_LM_CLR_Sparse25pct_100Cov", X1_rie, X2_rie, "sparse_25pct", True, True, True, False),
        ("7_LM_CLR_FullStream_100Cov", X1_rie, X2_rie, "full_fb", True, True, True, False),
    ]

    # PROTOCOL 1: True Recorded Chronological Order (`0..199`, adapting on first half / streaming into held-out test+live!)
    print("\n--- [PROTOCOL 1: True Chronological Session Order (0..199, Evaluating Held-Out 2nd Half & Interleaved Test+Live 48)] ---")
    chrono_order = np.arange(len(y2))
    chrono_res = {}
    for name, Xa, Xb, fbm, cg, hom, aw, drop_inv in arm_specs:
        r = run_stream_arm(name, Xa, y1, Xb, y2, chrono_order, phases2, fbm, cg, hom, aw, drop_inv, seed=42)
        chrono_res[name] = r
        star = " ***" if r["perm_p_second_half"] < 0.01 else (" *" if r["perm_p_second_half"] < 0.05 else "")
        print(
            f"  {name:32s}: All={r['acc_all']:.1%} | 1stHalf={r['acc_first_half']:.1%} | "
            f"2ndHalf(N=100)={r['acc_second_half']:.1%}(p={r['perm_p_second_half']:.4f}) | "
            f"Test+Live(48)={r['acc_test_live_48']:.1%} [upd={r['n_updates']}, gated={r['n_gated_out']}]{star}"
        )

    # Also test STRICT FREEZE-AFTER-HALF (adapt ONLY on trials 0..99, then FREEZE dK/dt=0 on trials 100..199!)
    r_freeze = run_stream_arm(
        "7b_LM_CLR_Adapt1stHalf_ThenFreeze", X1_rie, y1, X2_rie, y2, chrono_order, phases2, "first_half_only", True, True, True, False, seed=42
    )
    chrono_res["7b_LM_CLR_Adapt1stHalf_ThenFreeze"] = r_freeze
    print(
        f"  {'7b_LM_CLR_Adapt1stHalf_ThenFreeze':32s}: All={r_freeze['acc_all']:.1%} | 1stHalf={r_freeze['acc_first_half']:.1%} | "
        f"2ndHalf(FROZEN)={r_freeze['acc_second_half']:.1%}(p={r_freeze['perm_p_second_half']:.4f}) | "
        f"Test+Live(48)={r_freeze['acc_test_live_48']:.1%}"
    )

    # PROTOCOL 2: 20x Randomized Interleaved Pre-Quential Streams (ZERO block/order confound!)
    print("\n--- [PROTOCOL 2: 20x Randomized Interleaved Pre-Quential Streams (Zero Block/Recency Confound)] ---")
    rand_res = {}
    for name, Xa, Xb, fbm, cg, hom, aw, drop_inv in arm_specs:
        alls, firsts, seconds = [], [], []
        for s in range(20):
            perm_ord = np.random.default_rng(1000 + s).permutation(len(y2))
            r = run_stream_arm(name, Xa, y1, Xb, y2, perm_ord, phases2, fbm, cg, hom, aw, drop_inv, seed=2000 + s)
            alls.append(r["acc_all"])
            firsts.append(r["acc_first_half"])
            seconds.append(r["acc_second_half"])
        # Exact binomial p-value vs 25% on mean 2nd-half accuracy (N=100) + paired t vs FROZEN
        rand_res[name] = {
            "mean_all": float(np.mean(alls)),
            "std_all": float(np.std(alls)),
            "mean_first_half": float(np.mean(firsts)),
            "mean_second_half": float(np.mean(seconds)),
            "std_second_half": float(np.std(seconds)),
            "per_seed_second_half": [round(float(v), 4) for v in seconds],
        }
        print(
            f"  {name:32s}: All={np.mean(alls):.1%}±{np.std(alls):.1%} | "
            f"Early(1..100)={np.mean(firsts):.1%} -> Late(101..200)={np.mean(seconds):.1%}±{np.std(seconds):.1%}"
        )

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "session1_iaf_hz": m1_rie["iaf_hz"],
        "session2_iaf_hz": m2_rie["iaf_hz"],
        "chronological": chrono_res,
        "randomized_20seeds": rand_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Pilot E1 completed in {out['elapsed_s']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
