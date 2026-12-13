#!/usr/bin/env python3
"""
Pilot K10b — Prebuilt Multi-Modal Zero-NN Brain Manifold Prior (`unified_zero_nn_brain_prior_v1.npz`)
Plugged Directly Into Closed-Loop Phase-Space Diffusion & Blind `CLR` Latch (`Edge 27a–27c`).

Core Philosophy:
  "No AI, No Neural Networks, All Physics / Math / Geometry."
  Living Lattice (`dK/dt != 0`) backed by kernel-checked Lean 4 `Edge 16c`, `Edge 26a–26d`
  (`wt-foundation-bci-k6 @ 086395970`), and `Edge 27a–27c` (`wt-foundation-bci-k6 @ 0d1a5c32b`, R2 APPROVED).
  ZERO neural networks in the brain prior, coupler, oscillator, sync, diffusion, or CLR latch;
  ZERO `MKN-4`; ZERO retired `CGAT`; ZERO `torch`/`transformers`; ZERO bare `assert`; ZERO Muse 2
  data baked into the prebuilt prior artifact!

Four Pre-Registered Parts (Directly Mapped to Lean `Edge 27a–27c`):
  - **Part 0 (`Edge 27a–27c` Lean Startup Gate):** Machine-precision (`< 1e-12`) verification of every
    Lean `Edge 27` theorem conjunct (explicit `Bool x Bool` asymmetric classifier kernel + `2^6 = 64`
    product-space U-statistic on `qRaw` vs `qPolRand`; `M = 4` inverse-variance precision fusion
    global optimality & strict dominance; `Edge 16c` adaptive dual dominance vs fixed-weight negative
    transfer; `scaleDCQuotient` `37x` gain + `+99` DC invariance + zero-mean + unit-norm; `Gate 18`
    improper-reflection `O(16)` precision-fused equivariance; `confirmTicksReq` speedup ratio;
    `R0Monotone` strict `K_raw(t) < K_prior(t)` for `t >= 1` + crossing dominance + mean-field `CLR`
    chance separation).
  - **Part A (Compile & Audit `prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz`):**
    Fuses all 4 cached real human modalities strictly WITHOUT any live Muse 2 test data:
      1. 20-human `PhysioNet eegmmidb` (`160 -> 128 Hz`, `64ch -> 4ch`, 360D scale/DC-invariant + 4D chiral gauge + L1 4->64 lift);
      2. `Broderick ds004408` native `512 -> 128 Hz` (`64 Hz` Nyquist > `44 Hz` `low_gamma`, `128ch -> 4ch` natural speech EEG fused via `Edge 27b`);
      3. Multi-human `Tang ds003020` (`UTS01 + UTS02 + UTS03`, 8 shared train stories ONLY, hermetic 16-non-shared metric weights `w_sqrt_3h` -> live `Edge 27b`
         3-human precision-fusion test on the 4 sealed unseen test stories + genuine 3-human `O(16)` Procrustes + `Edge 27b` fused OOS fMRI subspace & 48 `FoldCore` anchors!);
      4. `Kunz 2025 T12` intracortical inner speech (`oof_kunz_t12_zero_nn_v2.npz`, benchmark-only invasive slot).
    Verifies reload round-trip, exact `37x` hardware-gain + `+500uV` DC invariance (`< 1e-11`), and
    exact `Gate 18` improper-reflection `O(D)` portability (`< 1e-13`).
  - **Part B (Head-to-Head Closed-Loop Diffusion Speedup on Live `Muse 2` + 20-Human `PhysioNet`):**
    Plugs the prebuilt `unified_zero_nn_brain_prior_v1.npz` straight into `Pilot K10`'s EXACT blind
    polarity-randomized (`pi_{j,t} ~ Uniform({-1, +1})`) `CLR` latch (`t_min = 5, K_lock = 1.85,
    eta_K = 1.50, r_coord = 12.0, T_max = 14`, ZERO latch retuning!):
      * Live `Muse 2 4ch EO/EC` (100% cross-hardware OOD, 2s guard gap, 20 label-blind random stream permutations
        + explicit chronological contiguous `Edge 25a` dwell controls + genuine real-window `n = 46` McNemar &
        outer window bootstrap 95% CIs — ZERO Monte Carlo pseudo-replication!):
        `K10_SingleSession_Baseline` (48s/class 5-fold CV) vs. `UnifiedPrior_ZeroShot_CausalOnline (k=0)` vs.
        `UnifiedPrior_Edge16c_LivingCausalEMA (k=4, analytic alpha=k0/(k0+k)=0.50, d(center)/dt != 0)` vs.
        `UnifiedPrior_Edge16c_StaticFrozenControl (k=4, d(center)/dt = 0)` vs.
        `MuseOnly_NoPrior_LivingCausalEMA (k=4, alpha=0)` + full `k = 2, 4, 8` calibration curve;
      * 20-human `PhysioNet` strictly-LOSO `4ch` (`EO/EC` & `Rest_vs_MI`) with genuine **`N = 20` independent-human**
        paired Wilcoxon + Holm-4 comparing `UnifiedPrior_LOSO_k4` vs matched `WithinSubj_NoPrior_k4`;
      * ALL fail-closed null controls (`50-perm Shuffled`, `Muse 2 SingleWord`, `Pure White Noise`)
        under BOTH blind polarity `pi` (`< 5.0%` false commits!) AND raw unrandomized bias diagnostic!
  - **Part C (End-to-End Closed-Loop Text Diffusion Speedup Showcase — Both Swappable `ReadoutAdapter`s):**
    Runs the exact 24-segment unseen-story hybrid showcase comparing `K10_SingleSession_Baseline` vs.
    `UnifiedPrior_ZeroShot_CausalOnline_k0` vs. `UnifiedPrior_Edge16c_LivingCausalEMA_k4` (plus
    `StaticFrozenControl` trajectory log and Holm-2 ticks correction) on BOTH `LivingMind_Wave14A_ZeroNN`
    (100% Zero-NN, `beam = 2`) and `FrozenGPT2_124M_StaticManifoldHarness` (quarantined pure-NumPy
    `safetensors`, `beam = 2`, `dK/dt = 0`, `Edge 23` 128-fiber `max_skeleton_kl < 1e-15`)!
"""

from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_PM_ROOT = _THIS_DIR.parent.parent
_COHERENCE_ROOT = _PM_ROOT.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import run_pilot_k6_wave14a_asymmetric_brain_language as k6
import run_pilot_k7_fiber_gauge_fluent_brain_voice as k7
import run_pilot_k8_phase_space_eeg_living_mind_coupling as k8
import run_pilot_k9_anchor_gated_realtime_sync_and_steering as k9
import run_pilot_k10_phase_space_closed_loop_diffusion as k10
import run_pilot_j1_cross_human_manifold_alignment as j1
import run_pilot_h2_v2_subset_strict_eeg_to_muse as h2v2
import run_pilot_l2_gauge_curvature_and_causal_burg_eeg as l2
import unified_brain_prior as ubp
from scipy.linalg import orthogonal_procrustes

OUT_JSON = _THIS_DIR / "results_pilot_k10b_unified_brain_prior_diffusion.json"
OUT_PRIOR = ubp.DEFAULT_PRIOR_PATH


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[K10b FAIL-CLOSED CHECK] {msg}")


def _git_short_head(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _collect_provenance() -> Dict[str, Any]:
    return {
        "worktree_commits": {
            "wt_foundation_bci_k6": _git_short_head(_COHERENCE_ROOT / "wt-foundation-bci-k6"),
            "wt_platonic_bci_k6": _git_short_head(_COHERENCE_ROOT / "wt-platonic-bci-k6"),
            "wt_living_mind_bci_k6": _git_short_head(_COHERENCE_ROOT / "wt-living-mind-bci-k6"),
        },
        "lean_companion_module": "wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.lean",
        "prebuilt_prior_artifact": f"prebuilt_manifolds/{OUT_PRIOR.name}",
    }


# =============================================================================
# 1. PART 0 — EXACT LEAN `Edge 27a–27c` NUMERICAL STARTUP GATE
# =============================================================================

def verify_edge27_lean_laws() -> Dict[str, Any]:
    """Fail-closed machine-precision (`< 1e-12`) verification of every Lean `Edge 27a–27c` conjunct."""
    rng = np.random.default_rng(27001)

    # --- Edge 27a: Asymmetric classifier kernel + 2^6=64 product-space U-statistic on qRaw & qPolRand ---
    max_27a = 0.0
    def _hit(pp: float, pn: float, yt: bool, yh: bool) -> float:
        return (pp if yh else 1.0 - pp) if yt else ((1.0 - pn) if yh else pn)

    for (pp, pn) in ((0.80, 0.20), (0.85, 0.75), (0.40, 0.70)):
        p_bal = 0.5 * (pp + pn)
        bias = pp - pn
        for sb in (True, False):
            sig = 1.0 if sb else -1.0
            e_raw = sum(_hit(pp, pn, sb, yh) * (1.0 if yh else -1.0) for yh in (True, False))
            e_pol = sum(
                0.5 * sum(_hit(pp, pn, (pi == sb), yh) * ((1.0 if pi else -1.0) * (1.0 if yh else -1.0)) for yh in (True, False))
                for pi in (True, False)
            )
            q_raw = _hit(pp, pn, sb, True)
            q_pol = sum(0.5 * _hit(pp, pn, (pi == sb), pi) for pi in (True, False))
            max_27a = max(max_27a, abs(e_pol - sig * (2.0 * p_bal - 1.0)))
            if abs(pp + pn - 1.0) < 1e-12:
                max_27a = max(max_27a, abs(e_raw - bias), abs(e_pol))
            # Exact 2^6 = 64 product-space U-statistic enumeration (`T = 6`)
            T_en = 6
            for q_v, tgt_sq in ((q_raw, e_raw ** 2), (q_pol, (2.0 * p_bal - 1.0) ** 2)):
                p_sum, u_exp = 0.0, 0.0
                for m in range(1 << T_en):
                    k1 = bin(m).count("1")
                    pm = (q_v ** k1) * ((1.0 - q_v) ** (T_en - k1))
                    _check(pm >= -1e-15, "27a PMF negative!")
                    s_m = 2.0 * k1 - float(T_en)
                    u_m = (s_m * s_m - float(T_en)) / float(T_en * (T_en - 1))
                    p_sum += pm
                    u_exp += pm * u_m
                max_27a = max(max_27a, abs(p_sum - 1.0), abs(u_exp - tgt_sq))

    # --- Edge 27b: Multi-modal precision fusion, Edge 16c dual dominance, Gain/DC/O(D) & speedup ratio ---
    max_27b = 0.0
    v_mod = np.array([0.45, 0.90, 0.30, 1.25], dtype=np.float64)
    u_mod = [rng.standard_normal(16) for _ in range(4)]
    u_fus, w_opt, v_fus = ubp.inverse_variance_precision_fuse_vectors(u_mod, v_mod)
    max_27b = max(max_27b, abs(float(np.sum(w_opt)) - 1.0), abs(float(np.sum((w_opt ** 2) * v_mod)) - v_fus))
    _check(bool(np.all(v_fus < v_mod)), "27b fusedVariance must strictly beat every single modality!")
    for _ in range(20):
        w_r = rng.standard_normal(4)
        w_r = w_r + (1.0 - float(np.sum(w_r))) / 4.0
        _check(v_fus < float(np.sum((w_r ** 2) * v_mod)) + 1e-15, "27b invVarWeight not globally optimal!")
    _check(1.0 / (float(np.sum(1.0 / v_mod)) + 1.0 / 2.0) < v_fus, "27b adding modality failed to improve!")

    # Edge 16c dual dominance + negative transfer
    Vn, D2 = 0.35, 0.50
    a_st = Vn / (Vn + D2)
    mse_st = ((1.0 - a_st) ** 2) * Vn + (a_st ** 2) * D2
    max_27b = max(max_27b, abs(mse_st - 1.0 / (1.0 / Vn + 1.0 / D2)))
    _check(mse_st < min(Vn, D2), "27b Edge 16c dual dominance failed!")
    Vn_small = 0.10
    _check(Vn_small < ((1.0 - 0.5) ** 2) * Vn_small + (0.5 ** 2) * D2, "27b fixed-alpha negative transfer witness failed!")

    # scaleDCQuotient gain + DC invariance + zero-mean + unit-norm
    x_raw = rng.standard_normal(8)
    def _sc_dc_q(x: np.ndarray) -> np.ndarray:
        xc = x - np.mean(x)
        return xc / float(np.linalg.norm(xc))
    q1 = _sc_dc_q(x_raw)
    q2 = _sc_dc_q(37.0 * x_raw + 99.5)
    max_27b = max(max_27b, float(np.max(np.abs(q1 - q2))), abs(float(np.sum(q1))), abs(float(np.sum(q1 ** 2)) - 1.0))

    # Gate 18 O(16) improper-reflection (det Q = -1) precision-fused vector equivariance
    Q16 = k10._random_improper_orth(16, rng)
    u_fus_rot, _, _ = ubp.inverse_variance_precision_fuse_vectors([Q16 @ u for u in u_mod], v_mod)
    q_vec = rng.standard_normal(16)
    max_27b = max(
        max_27b,
        float(np.linalg.norm(Q16 @ u_fus - u_fus_rot)),
        abs(float(np.dot(Q16 @ u_fus, Q16 @ q_vec)) - float(np.dot(u_fus, q_vec))),
    )

    # ConfirmTicksReq speedup ratio (p = 0.767 -> 0.90)
    p_r, p_p, delta_r = 0.767, 0.90, 0.05
    bh_r = 2.0 * math.sqrt(p_r * (1.0 - p_r))
    bh_p = 2.0 * math.sqrt(p_p * (1.0 - p_p))
    t_r = 4.0 * math.log(4.0 / delta_r) / math.log(1.0 / bh_r)
    t_p = 4.0 * math.log(4.0 / delta_r) / math.log(1.0 / bh_p)
    spd_ratio = math.log(1.0 / bh_p) / math.log(1.0 / bh_r)
    max_27b = max(max_27b, abs((t_r / t_p) - spd_ratio))
    _check(spd_ratio > 3.0, f"Expected >3x theoretical speedup for 0.767->0.90, got {spd_ratio}")

    # --- Edge 27c: Strict CLR dominance K_raw(t) < K_prior(t) for t >= 1 & mean-field chance separation ---
    max_27c = 0.0
    Kf, K0, Kl, eta_c, r_c = 0.10, 0.20, 1.00, 1.0, 20.0
    mu_r, mu_p = (2.0 * 0.85 - 1.0) ** 2, (2.0 * 0.90 - 1.0) ** 2
    _check(k10._c_crit_at(r_c, Kl) < mu_r < mu_p < 1.0, "27c non-vacuity witness failed!")
    Kr, Kp = K0, K0
    for t in range(1, 25):
        Kr = k10._clr_step_clamped(Kf, eta_c, r_c, mu_r, Kr)
        Kp = k10._clr_step_clamped(Kf, eta_c, r_c, mu_p, Kp)
        _check(Kr < Kp, f"27c strict dominance violated at t={t}: Kr={Kr} Kp={Kp}")
        if Kr >= Kl:
            _check(Kp >= Kl, "27c crossing dominance violated!")
    # Mean-field chance separation (p_pos = 0.9, p_neg = 0.1 -> b^2 = 0.64 > cCritAt(10, 1.0))
    st_rand, st_raw = (0, 0.20), (0, 0.20)
    did_raw_false = False
    for t in range(1, 80):
        st_rand = k10._clr_advance_step(0.10, 0.20, 1.00, 1.0, 10.0, 0.0, st_rand)
        st_raw = k10._clr_advance_step(0.10, 0.20, 1.00, 1.0, 10.0, 0.64, st_raw)
        _check(st_rand[0] == 0 and st_rand[1] < 1.00, "27c blind polarity false committed!")
        if st_raw[0] >= 1:
            did_raw_false = True
    max_27c = max(max_27c, abs(st_rand[1] - 0.10), abs(k10._clr_live_gain(0.10, st_rand[1])))
    _check(did_raw_false, "27c raw biased readout must spuriously commit!")

    _check(max(max_27a, max_27b, max_27c) < 1e-12, f"Edge 27 startup gate failed: {max_27a}, {max_27b}, {max_27c}")
    return {
        "passed": True,
        "max_27a_err": round(max_27a, 18),
        "max_27b_err": round(max_27b, 18),
        "max_27c_err": round(max_27c, 18),
        "theoretical_speedup_0p767_to_0p90": round(spd_ratio, 4),
    }


# =============================================================================
# 2. PART A — MULTI-HUMAN TANG `UTS01–03` PRECISION FUSION & PREBUILT PRIOR BUILD
# =============================================================================

def run_part_a_build_unified_prior_and_multihuman_fusion(
    eng: k6.Wave14APurePhysicsEngine,
    pm_cache_dir: Path,
) -> Tuple[ubp.UnifiedZeroNNBrainPrior, Dict[str, Any], Dict[str, Any]]:
    """
    1. Builds Modality 3 (3-human Tang `UTS01 + UTS02 + UTS03` on the 8 shared training stories ONLY,
       with metric weights `w_sqrt_3h` fit strictly on the 16 non-shared train stories for hermetic CV
       independence!), tests `Edge 27b` precision fusion LIVE on the 4 sealed unseen test stories, and
       compiles the genuine 3-human `O(16)`-Procrustes + `Edge 27b` precision-fused `shared_train8`
       OOS fMRI subspace & 48 A-optimal `FoldCore` anchors;
    2. Compiles & saves `prebuilt_manifolds/unified_zero_nn_brain_prior_v1.npz` fusing ALL 4 modalities
       (PhysioNet 20-human + Broderick native-512Hz 128ch speech + Tang 3-human O(16) fMRI + Kunz T12
       invasive ref, ZERO live Muse 2 data baked in!);
    3. Verifies disk reload, exact `37x` hardware-gain + `+500uV` DC invariance, and `Gate 18` `O(D)` portability!
    """
    print("\n=== PART A: Building Unified 4-Modality Zero-NN Brain Prior & 3-Human Tang Precision Fusion (`Edge 27b`) ===", flush=True)
    t0 = time.perf_counter()

    # Load UTS01 full 28 stories (for K10 exact semantic basis + Part C unseen 24 segments)
    manifest = json.load(open(k6._j1_mod.MANIFEST_PATH, "r", encoding="utf-8"))
    all_28 = list(manifest["stories"])
    train24 = [s for s in all_28 if s not in k6.TEST_STORIES]
    fmri_u1 = k6.load_subject_fmri("UTS01", all_28)
    T_by_story = {s: len(fmri_u1[s]) for s in all_28}
    S_2048, S_hk256, mask_a = {}, {}, {}
    for s in all_28:
        S_2048[s], mask_a[s] = eng.build_tr_series(s, T_by_story[s], eng.Z_2048_f32)
        S_hk256[s], _ = eng.build_tr_series(s, T_by_story[s], eng.hk256)

    # Fit exact K10 8-fold OOS Wiener weights on UTS01 train24 (strictly zero test-story contact; for Part C K10 parity)
    r_steer = 16
    folds = [train24[i::8] for i in range(8)]
    oos_by_story: Dict[str, np.ndarray] = {}
    oos_p, oos_y = [], []
    for vf in folds:
        tf = [s for s in train24 if s not in vf]
        _, m2048 = k6._fit_uts01_stage2_dual(tf, fmri_u1, mask_a, S_hk256, S_hk256, S_2048, compute_inner_wiener=False)
        for s in vf:
            pr16 = m2048["predict_a"](s)[:, :r_steer]
            oos_by_story[s] = pr16
            oos_p.append(pr16[mask_a[s]])
            oos_y.append((S_2048[s] - m2048["y_mu"])[mask_a[s], :r_steer])
    P_cat, Y_cat = np.vstack(oos_p), np.vstack(oos_y)
    w_w = np.clip(np.mean(P_cat * Y_cat, axis=0) / (np.mean(P_cat * P_cat, axis=0) + 1e-12), 0.0, 1.5)
    w_sqrt = np.sqrt(np.maximum(w_w, 0.0))

    _, s2_full = k6._fit_uts01_stage2_dual(train24, fmri_u1, mask_a, S_hk256, S_hk256, S_2048, compute_inner_wiener=False)
    Z2k_c = eng.Z_2048_f32.astype(np.float64) - s2_full["y_mu"]
    E_tok_r16 = k10._unit_rows(Z2k_c[:, :r_steer] * w_sqrt[None, :])

    # --- LIVE `Edge 27b` 3-HUMAN PRECISION FUSION (`UTS01 + UTS02 + UTS03` on 8 shared train stories ONLY!) ---
    sealed_test4 = sorted(list(k6.TEST_STORIES))
    tang_dir = Path(j1.TANG_DIR)
    u2_stories = {p.stem for p in (tang_dir / "UTS02").glob("*.hf5")}
    u3_stories = {p.stem for p in (tang_dir / "UTS03").glob("*.hf5")}
    shared_train8 = sorted((set(all_28) & u2_stories & u3_stories) - set(sealed_test4))
    _check(len(shared_train8) == 8, f"Expected 8 shared non-test Tang stories, got {len(shared_train8)}: {shared_train8}")
    _check(set(shared_train8).isdisjoint(set(sealed_test4)), "CRITICAL: shared_train8 overlaps sealed_test4!")

    # Hermetic metric weights `w_sqrt_3h` fit strictly on the 16 non-shared train stories (`train24 \ shared_train8`)
    # so `w_sqrt_3h` has ZERO contact with EITHER `shared_train8` (4-fold CV) OR `sealed_test4`!
    non_shared_train16 = sorted([s for s in train24 if s not in shared_train8])
    _check(len(non_shared_train16) == 16 and set(non_shared_train16).isdisjoint(set(shared_train8) | set(sealed_test4)),
           "non_shared_train16 split invalid!")
    folds_16 = [non_shared_train16[i::4] for i in range(4)]
    ns_p, ns_y = [], []
    for vf16 in folds_16:
        tf16 = [s for s in non_shared_train16 if s not in vf16]
        _, m16 = k6._fit_uts01_stage2_dual(tf16, fmri_u1, mask_a, S_hk256, S_hk256, S_2048, compute_inner_wiener=False)
        for s in vf16:
            ns_p.append(m16["predict_a"](s)[mask_a[s], :r_steer])
            ns_y.append((S_2048[s] - m16["y_mu"])[mask_a[s], :r_steer])
    P_ns, Y_ns = np.vstack(ns_p), np.vstack(ns_y)
    w_w_3h = np.clip(np.mean(P_ns * Y_ns, axis=0) / (np.mean(P_ns * P_ns, axis=0) + 1e-12), 0.0, 1.5)
    w_sqrt_3h = np.sqrt(np.maximum(w_w_3h, 0.0))

    shared_all12 = shared_train8 + sealed_test4
    fmri_3h = {
        "UTS01": {s: fmri_u1[s] for s in shared_all12},
        "UTS02": j1.load_subject_fmri("UTS02", shared_all12),
        "UTS03": j1.load_subject_fmri("UTS03", shared_all12),
    }

    # Build delayed voxel design matrices strictly per subject (SVD top-120 & target mean fitted ONLY on `tr_st`!)
    def _fit_and_predict_sub(
        sub_name: str, tr_st: List[str], ev_st: List[str]
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        basis = j1.fit_unsupervised_subject_basis(tr_st, fmri_3h[sub_name], top_v=6000, k_svd=120, lags=(1, 2, 3, 4))
        y_mu_tr = np.vstack([S_2048[s][mask_a[s], :r_steer] for s in tr_st]).mean(axis=0, keepdims=True)
        Xtr_l, Ytr_l = [], []
        for s in tr_st:
            Xs = basis["transform"](s)
            m = mask_a[s]
            n_m = min(len(Xs), len(m))
            Xtr_l.append(Xs[:n_m][m[:n_m]])
            Ytr_l.append((S_2048[s][:n_m, :r_steer] - y_mu_tr)[m[:n_m]] * w_sqrt_3h[None, :])
        Xtr, Ytr = np.vstack(Xtr_l), np.vstack(Ytr_l)
        # Analytical ridge (fixed scale-invariant lambda = 0.25 * trace(X'X)/d)
        G = Xtr.T @ Xtr
        lam = 0.25 * float(np.trace(G)) / max(Xtr.shape[1], 1)
        W = np.linalg.solve(G + lam * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
        preds = {}
        for s in ev_st:
            Xs = basis["transform"](s)
            preds[s] = Xs @ W
        return preds, W, y_mu_tr

    # Strictly causal 4-fold OOS CV inside `shared_train8` to estimate each human's error variance `v_m`
    # AND collect strictly out-of-sample 3-human `shared_train8` fMRI predictions for genuine O(16) Procrustes fusion!
    cv_folds_8 = [shared_train8[i::4] for i in range(4)]
    sub_names = ("UTS01", "UTS02", "UTS03")
    sub_oos_mse: Dict[str, float] = {}
    oos_tr8_by_sub: Dict[str, Dict[str, np.ndarray]] = {sn: {} for sn in sub_names}
    for sn in sub_names:
        errs = []
        for vf in cv_folds_8:
            tf = [s for s in shared_train8 if s not in vf]
            pr_v, _, y_mu_fold = _fit_and_predict_sub(sn, tf, vf)
            for s in vf:
                oos_tr8_by_sub[sn][s] = pr_v[s]
                m = mask_a[s]
                n_m = min(len(pr_v[s]), len(m))
                yt = (S_2048[s][:n_m, :r_steer] - y_mu_fold)[m[:n_m]] * w_sqrt_3h[None, :]
                errs.append(np.mean((pr_v[s][:n_m][m[:n_m]] - yt) ** 2, axis=1))
        sub_oos_mse[sn] = float(np.mean(np.concatenate(errs)))

    # Fit on all 8 shared train stories & predict on the 4 SEALED unseen test stories
    preds_te_3h: Dict[str, Dict[str, np.ndarray]] = {}
    y_mu_shared8: Optional[np.ndarray] = None
    for sn in sub_names:
        preds_te_3h[sn], _, y_mu_shared8 = _fit_and_predict_sub(sn, shared_train8, sealed_test4)
    _check(y_mu_shared8 is not None, "y_mu_shared8 failed to compute")

    # Exact `Edge 27b` inverse-variance precision weights `w_m* = v_m^{-1} / sum_j v_j^{-1}`!
    _, w_3h_opt, v_3h_pred = ubp.inverse_variance_precision_fuse_vectors(
        [np.ones(1)] * 3, [sub_oos_mse[sn] for sn in sub_names]
    )

    # Genuine O(16) Procrustes alignment across UTS01/UTS02/UTS03 strictly on `shared_train8` OOS fMRI predictions!
    Z_oos_cat: Dict[str, np.ndarray] = {}
    for sn in sub_names:
        Z_oos_cat[sn] = np.vstack([
            oos_tr8_by_sub[sn][s][: min(len(mask_a[s]), *(len(oos_tr8_by_sub[u][s]) for u in sub_names))][
                mask_a[s][: min(len(mask_a[s]), *(len(oos_tr8_by_sub[u][s]) for u in sub_names))]
            ]
            for s in shared_train8
        ])
    Q_3h_list: List[np.ndarray] = [np.eye(r_steer, dtype=np.float64)]
    procrustes_cos_before: Dict[str, float] = {}
    procrustes_cos_after: Dict[str, float] = {}
    for sn in ("UTS02", "UTS03"):
        c_bef = float(np.mean(np.sum(k10._unit_rows(Z_oos_cat[sn]) * k10._unit_rows(Z_oos_cat["UTS01"]), axis=1)))
        Q_m, _ = orthogonal_procrustes(Z_oos_cat[sn], Z_oos_cat["UTS01"])
        orth_err = float(np.max(np.abs(Q_m.T @ Q_m - np.eye(r_steer))))
        _check(orth_err < 1e-12, f"O(16) Procrustes orthogonality error too high: {orth_err}")
        c_aft = float(np.mean(np.sum(k10._unit_rows(Z_oos_cat[sn] @ Q_m) * k10._unit_rows(Z_oos_cat["UTS01"]), axis=1)))
        Q_3h_list.append(Q_m)
        procrustes_cos_before[f"{sn}_to_UTS01"] = round(c_bef, 4)
        procrustes_cos_after[f"{sn}_to_UTS01"] = round(c_aft, 4)
    fmri_3human_procrustes_Q = np.stack(Q_3h_list, axis=0)  # (3, 16, 16)

    # Fuse the 3 O(16)-aligned human OOS `shared_train8` fMRI trajectories via `Edge 27b` precision weights!
    Z_fused_tr8_by_story: Dict[str, np.ndarray] = {}
    Z_fused_tr8_l: List[np.ndarray] = []
    for s in shared_train8:
        n_m = min(len(mask_a[s]), *(len(oos_tr8_by_sub[sn][s]) for sn in sub_names))
        m_s = mask_a[s][:n_m]
        zf = np.zeros((int(np.sum(m_s)), r_steer), dtype=np.float64)
        for wi, Qi, sn in zip(w_3h_opt, Q_3h_list, sub_names):
            zf += float(wi) * (oos_tr8_by_sub[sn][s][:n_m][m_s] @ Qi)
        Z_fused_tr8_by_story[s] = zf
        Z_fused_tr8_l.append(zf)
    Z_fused_tr8_cat = np.vstack(Z_fused_tr8_l)
    _, _, Vt_3h = np.linalg.svd(Z_fused_tr8_cat - Z_fused_tr8_cat.mean(axis=0, keepdims=True), full_matrices=False)
    fmri_3human_fused_V4 = Vt_3h[:4]  # (4, 16) genuine 3-human O(16)+Edge27b fused OOS fMRI subspace!

    # Genuine 48 A-optimal FoldCore anchors selected from the 3-human precision-fused `shared_train8` OOS fMRI!
    tr8_5tr = []
    for s in shared_train8:
        zf = Z_fused_tr8_by_story[s]
        for i in range(0, len(zf) - 5 + 1):
            tr8_5tr.append(zf[i : i + 5].mean(axis=0))
    tr8_5tr_arr = np.stack(tr8_5tr, axis=0)
    idx_ao_fc, _, _ = k9._select_a_optimal_anchors(tr8_5tr_arr, M=48, seed=10012)
    fmri_3human_fused_foldcore_anchors = k10._unit_rows(tr8_5tr_arr[idx_ao_fc])

    # Evaluate on the 4 sealed test stories (both MSE and mean cosine to ground-truth `Wave 14A` semantic vectors!)
    mse_by_sub: Dict[str, List[float]] = {sn: [] for sn in sub_names}
    cos_by_sub: Dict[str, List[float]] = {sn: [] for sn in sub_names}
    mse_fused_l, cos_fused_l = [], []
    for s in sealed_test4:
        m = mask_a[s]
        n_m = min(len(m), *(len(preds_te_3h[sn][s]) for sn in sub_names))
        m_s = m[:n_m]
        yt = (S_2048[s][:n_m, :r_steer] - y_mu_shared8)[m_s] * w_sqrt_3h[None, :]
        yt_u = k10._unit_rows(yt)
        yp_fus = np.zeros_like(yt)
        for wi, sn in zip(w_3h_opt, sub_names):
            yp = preds_te_3h[sn][s][:n_m][m_s]
            yp_fus += float(wi) * yp
            mse_by_sub[sn].extend(np.mean((yp - yt) ** 2, axis=1).tolist())
            cos_by_sub[sn].extend(np.sum(k10._unit_rows(yp) * yt_u, axis=1).tolist())
        mse_fused_l.extend(np.mean((yp_fus - yt) ** 2, axis=1).tolist())
        cos_fused_l.extend(np.sum(k10._unit_rows(yp_fus) * yt_u, axis=1).tolist())

    mse_3h_summary = {sn: round(float(np.mean(mse_by_sub[sn])), 5) for sn in sub_names}
    cos_3h_summary = {sn: round(float(np.mean(cos_by_sub[sn])), 4) for sn in sub_names}
    mse_fus_mean = round(float(np.mean(mse_fused_l)), 5)
    cos_fus_mean = round(float(np.mean(cos_fused_l)), 4)
    best_single_mse = min(mse_3h_summary.values())
    best_single_cos = max(cos_3h_summary.values())
    beats_all_single_mse = bool(mse_fus_mean < best_single_mse)
    beats_all_single_cos = bool(cos_fus_mean > best_single_cos)

    # Also build UTS01-Wiener CAL_STORIES stimulus subspace (explicitly labeled stimulus subspace, separate from 3-human fMRI!)
    Z_cal_l = {s: (S_2048[s] - s2_full["y_mu"])[:, :r_steer] * w_sqrt[None, :] for s in k6.CAL_STORIES}
    L_cal_all = np.vstack([Z_cal_l[s][mask_a[s]] for s in k6.CAL_STORIES])
    _, _, Vt_cal = np.linalg.svd(L_cal_all - L_cal_all.mean(axis=0), full_matrices=False)
    fmri_stimulus_V_top4_cal = Vt_cal[:4]

    # Build UTS01 150-deg drift + Umeyama sentence-anchor sync for Part C exact parity with Pilot K10!
    Z_cal_b = {s: oos_by_story[s] * w_sqrt[None, :] for s in k6.CAL_STORIES}
    Z_te_true = {s: s2_full["predict_a"](s)[:, :r_steer] * w_sqrt[None, :] for s in k6.TEST_STORIES}
    rng_dr = np.random.default_rng(10011)
    Q_150_16 = k9._full_so_rotation_matrix(r_steer, math.radians(150.0), rng_dr)
    tr_std_16 = np.vstack([Z_cal_b[s] for s in k6.CAL_STORIES]).std(axis=0)
    mu_dr_16 = 1.5 * tr_std_16 * np.sign(rng_dr.standard_normal(r_steer))
    Z_cal_dr = {s: Z_cal_b[s] @ Q_150_16.T + mu_dr_16[None, :] for s in k6.CAL_STORIES}
    Z_te_dr = {s: Z_te_true[s] @ Q_150_16.T + mu_dr_16[None, :] for s in k6.TEST_STORIES}
    cb_l, cl_l = [], []
    for s in k6.CAL_STORIES:
        Zb, Zl = Z_cal_dr[s][mask_a[s]], Z_cal_l[s][mask_a[s]]
        for i in range(0, len(Zb) - 5 + 1):
            cb_l.append(Zb[i : i + 5].mean(axis=0))
            cl_l.append(Zl[i : i + 5].mean(axis=0))
    cb_arr, cl_arr = np.stack(cb_l, axis=0), np.stack(cl_l, axis=0)
    idx_ao, _, _ = k9._select_a_optimal_anchors(cl_arr, M=48, seed=10012)
    mb_s, ml_s, Q_s, sc_s = k9._fit_umeyama_rigid(cb_arr[idx_ao], cl_arr[idx_ao])
    Z_te_sync = {s: (Z_te_dr[s] - mb_s) @ Q_s + sc_s * ml_s for s in k6.TEST_STORIES}
    segs_by_s = k6._build_story_20s_segments(k6.TEST_STORIES, T_by_story)
    seg_list_66 = [seg for s in sorted(k6.TEST_STORIES) for seg in segs_by_s[s]]
    Z_te_true_66 = np.stack([Z_te_true[sm["story"]][sm["tr_start"] : sm["tr_end"]].mean(axis=0) for sm in seg_list_66], axis=0)
    Z_te_sync_66 = np.stack([Z_te_sync[sm["story"]][sm["tr_start"] : sm["tr_end"]].mean(axis=0) for sm in seg_list_66], axis=0)

    del fmri_u1, fmri_3h, S_2048, S_hk256
    gc.collect()

    fmri_meta = {
        "n_humans": 3,
        "subjects": list(sub_names),
        "n_shared_train_stories": len(shared_train8),
        "n_non_shared_metric_stories_for_w_sqrt_3h": len(non_shared_train16),
        "n_sealed_test_stories": len(sealed_test4),
        "semantic_dim": r_steer,
        "stored_npz_arrays": {
            "fmri_3human_fused_V4": "(4, 16) genuine 3-human O(16)-Procrustes + Edge 27b precision-fused shared_train8 OOS fMRI SVD basis",
            "fmri_3human_procrustes_Q": "(3, 16, 16) exact O(16) alignment matrices (UTS01=I, UTS02->01, UTS03->01) fit on shared_train8 OOS",
            "fmri_3human_fused_foldcore_anchors": "(48, 16) 48 A-optimal FoldCore anchors from 3-human precision-fused shared_train8 OOS fMRI",
            "fmri_stimulus_V_top4_cal": "(4, 16) UTS01-Wiener CAL_STORIES stimulus semantic subspace",
        },
        "train8_oos_o16_procrustes_cos_before": procrustes_cos_before,
        "train8_oos_o16_procrustes_cos_after": procrustes_cos_after,
        "train_cv_oos_mse_by_human": {k: round(v, 5) for k, v in sub_oos_mse.items()},
        "edge27b_precision_weights": {sn: round(float(wi), 4) for sn, wi in zip(sub_names, w_3h_opt)},
        "sealed_test4_mse_by_human": mse_3h_summary,
        "sealed_test4_mse_precision_fused": mse_fus_mean,
        "sealed_test4_cos_by_human": cos_3h_summary,
        "sealed_test4_cos_precision_fused": cos_fus_mean,
        "fused_strictly_beats_every_single_human_mse": beats_all_single_mse,
        "fused_strictly_beats_every_single_human_cos": beats_all_single_cos,
    }

    # Compile & save the unified 4-modality Zero-NN brain prior artifact!
    prior, build_diag = ubp.build_unified_zero_nn_brain_prior(
        pm_cache_dir,
        fmri_3human_fused_V4=fmri_3human_fused_V4,
        fmri_3human_procrustes_Q=fmri_3human_procrustes_Q,
        fmri_3human_fused_foldcore_anchors=fmri_3human_fused_foldcore_anchors,
        fmri_stimulus_V_top4_cal=fmri_stimulus_V_top4_cal,
        fmri_meta=fmri_meta,
        save_path=OUT_PRIOR,
    )

    # Verify disk round-trip reload + exact `37x` gain / `+500uV` DC invariance + Gate 18 O(D) portability!
    reloaded = ubp.UnifiedZeroNNBrainPrior.load(OUT_PRIOR)
    reload_err = max(
        float(np.max(np.abs(reloaded.eeg_mu_fused - prior.eeg_mu_fused))),
        float(np.max(np.abs(reloaded.eeg_w_prior_by_task["eo_vs_ec"] - prior.eeg_w_prior_by_task["eo_vs_ec"]))),
        float(np.max(np.abs(reloaded.fmri_3human_fused_V4 - prior.fmri_3human_fused_V4))),
        float(np.max(np.abs(reloaded.fmri_3human_procrustes_Q - prior.fmri_3human_procrustes_Q))),
        float(np.max(np.abs(reloaded.fmri_3human_fused_foldcore_anchors - prior.fmri_3human_fused_foldcore_anchors))),
    )
    rng_inv = np.random.default_rng(27101)
    X_syn = rng_inv.standard_normal((1024, 4))
    sl_syn = [(128, 384), (384, 640)]
    F_orig = ubp.extract_unified_360d_4ch_features(X_syn, sl_syn)
    F_gain_dc = ubp.extract_unified_360d_4ch_features(37.0 * X_syn + np.array([[500.0, -250.0, 120.0, -80.0]]), sl_syn)
    gain_dc_inv_err = float(np.max(np.abs(F_orig - F_gain_dc)))
    Q360 = k10._random_improper_orth(360, rng_inv)
    w_t = reloaded.eeg_w_prior_by_task["eo_vs_ec"]
    Z_t = (F_orig - reloaded.eeg_mu_fused) / reloaded.eeg_sd_fused
    gate18_360_err = float(np.max(np.abs((Z_t @ w_t) - ((Z_t @ Q360.T) @ (Q360 @ w_t)))))
    _check(reload_err < 1e-14 and gain_dc_inv_err < 1e-9 and gate18_360_err < 1e-12,
           f"Prior invariance check failed: reload={reload_err}, gain_dc={gain_dc_inv_err}, gate18={gate18_360_err}")

    print(
        f"  [Part A Unified Prior BUILT & VERIFIED in {time.perf_counter()-t0:.1f}s] "
        f"file={build_diag['saved_rel_path']} ({build_diag['artifact_size_kb']} KB) | "
        f"3-Human Tang Sealed-4 MSE: singles={mse_3h_summary} -> Fused={mse_fus_mean} (beats_all={beats_all_single_mse}) | "
        f"cos: singles={cos_3h_summary} -> Fused={cos_fus_mean} (beats_all={beats_all_single_cos}) | "
        f"O(16) Procrustes cos: {procrustes_cos_before} -> {procrustes_cos_after} | "
        f"37xGain+DC err={gain_dc_inv_err:.2e} | Gate18 O(360) err={gate18_360_err:.2e}",
        flush=True,
    )

    part_a_out = {
        "artifact_rel_path": build_diag["saved_rel_path"],
        "artifact_size_kb": build_diag["artifact_size_kb"],
        "zero_muse2_data_baked_in": True,
        "roundtrip_reload_max_err": float(f"{reload_err:.3e}"),
        "hardware_37x_gain_plus_500uV_dc_max_err": float(f"{gain_dc_inv_err:.3e}"),
        "gate18_improper_O360_portability_max_err": float(f"{gate18_360_err:.3e}"),
        "modalities_summary": reloaded.meta["modalities"],
    }
    runtime_ctx = {
        "per_subj_physionet_360d": build_diag["per_subj_physionet_360d"],
        "E_tok_r16": E_tok_r16,
        "seg_list_66": seg_list_66,
        "Z_te_true_66": Z_te_true_66,
        "Z_te_sync_66": Z_te_sync_66,
    }
    return reloaded, part_a_out, runtime_ctx


# =============================================================================
# 3. PART B — CLOSED-LOOP DIFFUSION SPEEDUP: `K10` BASELINE VS. UNIFIED PRIOR
# =============================================================================

def _exact_mcnemar_2s(ok_a: np.ndarray, ok_b: np.ndarray) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary correctness vectors."""
    a = np.asarray(ok_a, dtype=bool)
    b = np.asarray(ok_b, dtype=bool)
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    n_disc = n10 + n01
    if n_disc == 0:
        p_2s = 1.0
    else:
        k_min = min(n10, n01)
        tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5 ** n_disc)
        p_2s = min(1.0, 2.0 * tail)
    return {"n_windows": int(len(a)), "n10_a_wins": n10, "n01_b_wins": n01, "p_mcnemar_exact_2s": round(float(p_2s), 6)}


def _simulate_clr_episodes_raw_arrays(
    margins: Any,
    y: Optional[np.ndarray] = None,
    *,
    r_axes: int,
    T_max: int = 14,
    n_episodes: int = 600,
    seed: int = 27200,
    randomized_polarity: bool = True,
    t_min_clr: int = 5,
    K_floor: float = 0.05,
    K0: float = 0.40,
    K_lock: float = 1.85,
    eta_K: float = 1.50,
    r_coord: float = 12.0,
    c_scale: float = 0.30,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """
    Runs the EXACT `Pilot K10` blind polarity-randomized (`pi_{j,t} ~ Uniform({-1, +1})`)
    closed-loop spherical diffusion + `CLR` latch (ZERO latch retuning vs K10!).
    Accepts EITHER a single `(margins, y)` pair OR a list of `M` label-blind stream realizations
    `[(m_0, y_0), ..., (m_{M-1}, y_{M-1})]` (with `y=None`), assigning episode `ep` to stream
    `ep % M` so zero single-permutation luck enters any closed-loop metric!
    """
    rng = np.random.default_rng(seed)
    if y is None:
        streams: List[Tuple[np.ndarray, np.ndarray]] = list(margins)
    else:
        streams = [(np.asarray(margins, dtype=np.float64), np.asarray(y, dtype=int))]
    n_st = len(streams)
    pos_pools = [m[yy == 1] for m, yy in streams]
    neg_pools = [m[yy == 0] for m, yy in streams]
    p_pos_l = [float(np.mean(p > 0.0)) for p in pos_pools]
    p_neg_l = [float(np.mean(n <= 0.0)) for n in neg_pools]
    p_bal_l = [0.5 * (pp + pn) for pp, pn in zip(p_pos_l, p_neg_l)]
    auc_l = [k8.roc_auc_binary(yy, m) for m, yy in streams]
    p_pos, p_neg, p_bal, auc_v = float(np.mean(p_pos_l)), float(np.mean(p_neg_l)), float(np.mean(p_bal_l)), float(np.mean(auc_l))

    sigma_star = rng.choice(np.array([-1.0, 1.0]), size=(n_episodes, r_axes))
    pi_pol = rng.choice(np.array([-1.0, 1.0]), size=(n_episodes, r_axes, T_max)) if randomized_polarity else np.ones((n_episodes, r_axes, T_max))
    y_true = sigma_star[:, :, None] * pi_pol
    m_obs = np.empty((n_episodes, r_axes, T_max), dtype=np.float64)
    for ep in range(n_episodes):
        si = ep % n_st
        m_obs[ep] = np.where(
            y_true[ep] > 0.0,
            rng.choice(pos_pools[si], size=(r_axes, T_max), replace=True),
            rng.choice(neg_pools[si], size=(r_axes, T_max), replace=True),
        )
    votes = pi_pol * np.where(m_obs > 0.0, 1.0, -1.0)
    graded_obs = pi_pol * m_obs

    clr_committed = np.zeros(n_episodes, dtype=bool)
    clr_commit_tick = np.full(n_episodes, T_max, dtype=np.float64)
    clr_exact_ok = np.zeros(n_episodes, dtype=bool)
    clr_graded_ok = np.zeros(n_episodes, dtype=bool)
    clr_cos = np.zeros(n_episodes, dtype=np.float64)
    clr_K_end = np.zeros(n_episodes, dtype=np.float64)

    for ep in range(n_episodes):
        z_star = sigma_star[ep] / math.sqrt(r_axes)
        z_cur = np.zeros(r_axes, dtype=np.float64)
        z_cur[0] = 1.0
        K_val = K0
        S_run = np.zeros(r_axes, dtype=np.float64)
        G_run = np.zeros(r_axes, dtype=np.float64)
        locked = False
        for t in range(1, T_max + 1):
            S_run += votes[ep, :, t - 1]
            G_run += graded_obs[ep, :, t - 1]
            if float(np.linalg.norm(S_run)) > 1e-12:
                z_tgt = k10._unit_vec(S_run)
                for _ in range(4):
                    z_cur = k10._phase_loop_step(0.28, z_tgt, z_cur)
            if t >= t_min_clr:
                c_raw = float(np.mean((S_run * S_run - float(t)) / float(t * (t - 1))))
                K_val = k10._clr_step_clamped(K_floor, eta_K, r_coord, float(np.clip(c_raw / c_scale, -1.0, 1.0)), K_val)
                if (not locked) and (K_val >= K_lock):
                    locked = True
                    clr_committed[ep] = True
                    clr_commit_tick[ep] = float(t)
                    clr_exact_ok[ep] = bool(np.all(np.where(S_run > 0.0, 1.0, -1.0) == sigma_star[ep]))
                    clr_graded_ok[ep] = bool(np.all(np.where(G_run > 0.0, 1.0, -1.0) == sigma_star[ep]))
                    clr_cos[ep] = float(np.dot(z_cur, z_star))
        clr_K_end[ep] = K_val
        if not locked:
            clr_exact_ok[ep] = bool(np.all(np.where(S_run > 0.0, 1.0, -1.0) == sigma_star[ep]))
            clr_graded_ok[ep] = bool(np.all(np.where(G_run > 0.0, 1.0, -1.0) == sigma_star[ep]))
            clr_cos[ep] = float(np.dot(z_cur, z_star))

    cr = float(np.mean(clr_committed))
    pr = float(np.mean(clr_exact_ok[clr_committed])) if np.any(clr_committed) else 0.0
    gpr = float(np.mean(clr_graded_ok[clr_committed])) if np.any(clr_committed) else 0.0
    fc = float(np.mean(clr_committed & (~clr_exact_ok)))
    t_lk = float(np.mean(clr_commit_tick[clr_committed])) if np.any(clr_committed) else float(T_max)
    t_all = float(np.mean(clr_commit_tick))

    summ = {
        "protocol": "blind_randomized_polarity_pi" if randomized_polarity else "raw_unrandomized_causal",
        "r_axes": int(r_axes),
        "n_basins": int(1 << r_axes),
        "n_stream_orderings_pooled": int(n_st),
        "single_round_auc": round(auc_v, 4),
        "single_round_p_pos": round(p_pos, 4),
        "single_round_p_neg": round(p_neg, 4),
        "single_round_p_balanced": round(p_bal, 4),
        "living_clr_commit_rate": round(cr, 4),
        "living_clr_precision_given_commit": round(pr, 4),
        "living_clr_single_trial_graded_precision_given_commit": round(gpr, 4),
        "living_clr_false_commit_rate": round(fc, 4),
        "living_clr_mean_ticks_among_locked": round(t_lk, 2),
        "living_clr_mean_ticks_all_capped": round(t_all, 2),
        "living_clr_mean_phase_cos": round(float(np.mean(clr_cos)), 4),
        "living_clr_mean_K_end": round(float(np.mean(clr_K_end)), 4),
    }
    arrs = {
        "ticks_all": clr_commit_tick,
        "committed": clr_committed.astype(float),
        "exact_ok": clr_exact_ok.astype(float),
        "phase_cos": clr_cos,
    }
    return summ, arrs


def run_part_b_closed_loop_speedup_benchmark(
    prior: ubp.UnifiedZeroNNBrainPrior,
    per_subj_phys_360d: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]],
    muse_k10_cache: Dict[str, np.ndarray],
    way_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Head-to-head comparison inside `Pilot K10`'s EXACT blind polarity-randomized `CLR` diffusion loop
    (`t_min = 5, K_lock = 1.85, T_max = 14`, ZERO latch retuning!):
      1. Live `Muse 2 4ch EO/EC` (100% cross-hardware OOD — zero Muse 2 data in `prior`!):
         - Primary stream: `20` label-blind random stream permutations (physically matching blind
           randomized polarity `pi_{j,t} ~ Uniform({-1, +1})`, ZERO label-conditioned interleaving!)
         - Explicit chronological contiguous controls (`EO -> EC` AND `EC -> EO`) documenting `Edge 25a`
           ungated-EMA dwell-time erasure boundary!
         - Genuine real-window (`n = 46`, `N = 1` human) inference: exact paired McNemar + stratified
           window-level outer bootstrap 95% CIs on `AUC`, `p_bal`, and `CLR` commit rate / ticks (ZERO
           Monte Carlo pseudo-replication!).
      2. 20-Human `PhysioNet` strictly-LOSO `4ch` (`EO/EC` AND `Rest_vs_MI`) with genuine **`N = 20`
         independent-human paired Wilcoxon + Holm-4** comparing `UnifiedPrior_LOSO_k4` vs matched
         `WithinSubject_NoPrior_k4` (`alpha = 0`, identical `k = 4` + 2s guard gap + label-blind EMA)!
      3. ALL Null Fail-Closed Controls (`50-perm Shuffled`, `Muse 2 SingleWord`, `Pure White Noise`)!
    """
    print("\n=== PART B: Closed-Loop Diffusion Speedup — `K10` Baseline vs. Prebuilt Unified Prior (`Edge 27a–27c`) ===", flush=True)

    # 1. Extract 360D features from the user's REAL live Muse 2 EO/EC dataset (strictly OOD!)
    muse_npz = np.load(way_dir / "muse_word_dataset_canonical.npz", allow_pickle=True)
    muse_fs = float(muse_npz["fs"])
    eo_m128 = l2.resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_eo"], dtype=np.float64)[:, :4], muse_fs)
    ec_m128 = l2.resample_dc_removed_unreferenced_to_128hz(np.asarray(muse_npz["rest_ec"], dtype=np.float64)[:, :4], muse_fs)
    ch4 = np.arange(4, dtype=int)
    Xeo_m = h2v2.apply_subset_strict_reference_and_filter(eo_m128, ch4, ref_mode="native")
    Xec_m = h2v2.apply_subset_strict_reference_and_filter(ec_m128, ch4, ref_mode="native")
    win_eoec = 256
    sl_meo = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xeo_m) // win_eoec - 1)]
    sl_mec = [(k * win_eoec, (k + 1) * win_eoec) for k in range(1, len(Xec_m) // win_eoec - 1)]
    F_meo = ubp.extract_unified_360d_4ch_features(Xeo_m, sl_meo)
    F_mec = ubp.extract_unified_360d_4ch_features(Xec_m, sl_mec)
    Xm = np.vstack([F_meo, F_mec])
    ym = np.concatenate([np.zeros(len(F_meo), dtype=int), np.ones(len(F_mec), dtype=int)])
    idx0, idx1 = np.where(ym == 0)[0], np.where(ym == 1)[0]

    def _pbal(sc: np.ndarray, yy: np.ndarray) -> float:
        return 0.5 * (float(np.mean(sc[yy == 1] > 0.0)) + float(np.mean(sc[yy == 0] <= 0.0)))

    def _random_stream_orders(i0_arr: np.ndarray, i1_arr: np.ndarray, n_perms: int = 20, seed: int = 27210) -> List[np.ndarray]:
        """Label-blind random stream permutations matching blind polarity `pi_{j,t} ~ Uniform({-1, +1})`."""
        n_p = min(len(i0_arr), len(i1_arr))
        base = np.concatenate([i0_arr[:n_p], i1_arr[:n_p]])
        rng_o = np.random.default_rng(seed)
        return [rng_o.permutation(base) for _ in range(n_perms)]

    # Zero-shot (`k = 0`) across 20 label-blind random stream permutations + chronological contiguous controls!
    zs_orders_20 = _random_stream_orders(idx0, idx1, n_perms=20, seed=27201)
    zs_streams_fused: List[Tuple[np.ndarray, np.ndarray]] = []
    zs_streams_phys: List[Tuple[np.ndarray, np.ndarray]] = []
    for ord_i in zs_orders_20:
        zf = prior.score_zero_shot_causal_online(Xm[ord_i], task="eo_vs_ec", ref_mode="native", use_fused_stats=True)
        zp = prior.score_zero_shot_causal_online(Xm[ord_i], task="eo_vs_ec", ref_mode="native", use_fused_stats=False)
        zs_streams_fused.append((zf["causal_ema_drift_tracker"], ym[ord_i]))
        zs_streams_phys.append((zp["causal_ema_drift_tracker"], ym[ord_i]))

    # Explicit chronological contiguous controls (`EO -> EC` and `EC -> EO`) for `k = 0` (`Edge 25a` dwell disclosure!)
    n_pair_zs = min(len(idx0), len(idx1))
    ord_eo_ec_zs = np.concatenate([idx0[:n_pair_zs], idx1[:n_pair_zs]])
    ord_ec_eo_zs = np.concatenate([idx1[:n_pair_zs], idx0[:n_pair_zs]])
    zs_eo_ec = prior.score_zero_shot_causal_online(Xm[ord_eo_ec_zs], task="eo_vs_ec", ref_mode="native", use_fused_stats=True)["causal_ema_drift_tracker"]
    zs_ec_eo = prior.score_zero_shot_causal_online(Xm[ord_ec_eo_zs], task="eo_vs_ec", ref_mode="native", use_fused_stats=True)["causal_ema_drift_tracker"]

    # Calibration sweep `k = 2, 4, 8` (1-window = 2s guard gap!) across 20 label-blind random stream permutations!
    cal_sweep: Dict[str, Any] = {}
    k4_prior_streams_20: List[Tuple[np.ndarray, np.ndarray]] = []
    k4_own_streams_20: List[Tuple[np.ndarray, np.ndarray]] = []
    k4_static_pool: Optional[Tuple[np.ndarray, np.ndarray]] = None
    k4_chrono_controls: Dict[str, Any] = {}
    k4_mcnemar_20: List[Dict[str, Any]] = []
    for k_cal in (2, 4, 8):
        cal_i = np.concatenate([idx0[:k_cal], idx1[:k_cal]])
        r0, r1 = idx0[k_cal + 1 :], idx1[k_cal + 1 :]
        orders_20 = _random_stream_orders(r0, r1, n_perms=20, seed=27220 + k_cal)
        aucs_m_st, pb_m_st, aucs_m_ema, pb_m_ema = [], [], [], []
        aucs_p_st, pb_p_st, aucs_p_ema, pb_p_ema, aucs_p_run, pb_p_run = [], [], [], [], [], []
        aucs_phys_st, aucs_lopo_st, pb_lopo_st, aucs_lopo_run = [], [], [], []
        alpha_an_v, alpha_lopo_v = 0.0, 0.0
        for oi_idx, te_i in enumerate(orders_20):
            res_an = prior.score_edge16c_adapted(Xm[cal_i], ym[cal_i], Xm[te_i], task="eo_vs_ec", alpha_mode="analytic_edge16c", k0_crossover=4.0, use_fused_stats=True)
            yte = ym[te_i]
            alpha_an_v = res_an["alpha_used"]
            aucs_m_ema.append(k8.roc_auc_binary(yte, res_an["scores_muse_only_causal_ema"]))
            pb_m_ema.append(_pbal(res_an["scores_muse_only_causal_ema"], yte))
            aucs_p_ema.append(k8.roc_auc_binary(yte, res_an["scores_prior_shrunk_causal_ema"]))
            pb_p_ema.append(_pbal(res_an["scores_prior_shrunk_causal_ema"], yte))
            aucs_p_run.append(k8.roc_auc_binary(yte, res_an["scores_prior_shrunk_causal_run"]))
            pb_p_run.append(_pbal(res_an["scores_prior_shrunk_causal_run"], yte))
            if oi_idx == 0:
                res_lopo = prior.score_edge16c_adapted(Xm[cal_i], ym[cal_i], Xm[te_i], task="eo_vs_ec", alpha_mode="lopo_eb", use_fused_stats=True)
                res_phys = prior.score_edge16c_adapted(Xm[cal_i], ym[cal_i], Xm[te_i], task="eo_vs_ec", alpha_mode="analytic_edge16c", k0_crossover=4.0, use_fused_stats=False)
                alpha_lopo_v = res_lopo["alpha_used"]
                aucs_m_st.append(k8.roc_auc_binary(yte, res_an["scores_muse_only_static_control"]))
                pb_m_st.append(_pbal(res_an["scores_muse_only_static_control"], yte))
                aucs_p_st.append(k8.roc_auc_binary(yte, res_an["scores_prior_shrunk_static_control"]))
                pb_p_st.append(_pbal(res_an["scores_prior_shrunk_static_control"], yte))
                aucs_phys_st.append(k8.roc_auc_binary(yte, res_phys["scores_prior_shrunk_static_control"]))
                aucs_lopo_st.append(k8.roc_auc_binary(yte, res_lopo["scores_prior_shrunk_static_control"]))
                pb_lopo_st.append(_pbal(res_lopo["scores_prior_shrunk_static_control"], yte))
                aucs_lopo_run.append(k8.roc_auc_binary(yte, res_lopo["scores_prior_shrunk_causal_run"]))
            if k_cal == 4:
                k4_prior_streams_20.append((res_an["scores_prior_shrunk_causal_ema"], yte))
                k4_own_streams_20.append((res_an["scores_muse_only_causal_ema"], yte))
                if oi_idx == 0:
                    k4_static_pool = (res_an["scores_prior_shrunk_static_control"], yte)
                ok_pr = (res_an["scores_prior_shrunk_causal_ema"] > 0.0).astype(int) == yte
                ok_ow = (res_an["scores_muse_only_causal_ema"] > 0.0).astype(int) == yte
                k4_mcnemar_20.append(_exact_mcnemar_2s(ok_pr, ok_ow))
        cal_sweep[f"k={k_cal}"] = {
            "n_cal_per_class": k_cal,
            "cal_duration_sec_per_class": k_cal * 2,
            "n_heldout_windows": int(len(orders_20[0])),
            "n_label_blind_stream_permutations": 20,
            "analytic_edge16c_alpha": alpha_an_v,
            "lopo_eb_alpha_diagnostic": alpha_lopo_v,
            "muse_only_static_auc": round(aucs_m_st[0], 4),
            "muse_only_static_p_bal": round(pb_m_st[0], 4),
            "muse_only_living_ema_auc_mean20": round(float(np.mean(aucs_m_ema)), 4),
            "muse_only_living_ema_p_bal_mean20": round(float(np.mean(pb_m_ema)), 4),
            "prior_analytic_static_control_auc": round(aucs_p_st[0], 4),
            "prior_analytic_static_control_p_bal": round(pb_p_st[0], 4),
            "prior_analytic_living_ema_auc_mean20": round(float(np.mean(aucs_p_ema)), 4),
            "prior_analytic_living_ema_auc_sd20": round(float(np.std(aucs_p_ema)), 4),
            "prior_analytic_living_ema_p_bal_mean20": round(float(np.mean(pb_p_ema)), 4),
            "prior_analytic_living_ema_p_bal_sd20": round(float(np.std(pb_p_ema)), 4),
            "prior_analytic_living_run_auc_mean20": round(float(np.mean(aucs_p_run)), 4),
            "prior_analytic_living_run_p_bal_mean20": round(float(np.mean(pb_p_run)), 4),
            "prior_analytic_phys_only_static_auc": round(aucs_phys_st[0], 4),
            "prior_lopo_eb_static_auc": round(aucs_lopo_st[0], 4),
            "prior_lopo_eb_static_p_bal": round(pb_lopo_st[0], 4),
            "prior_lopo_eb_living_run_auc": round(aucs_lopo_run[0], 4),
        }
        if k_cal == 4:
            # Explicit chronological contiguous controls (`EO->EC` & `EC->EO`) exposing Edge 25a dwell collapse!
            n_p4 = min(len(r0), len(r1))
            ord_eo_ec4 = np.concatenate([r0[:n_p4], r1[:n_p4]])
            ord_ec_eo4 = np.concatenate([r1[:n_p4], r0[:n_p4]])
            r_ee = prior.score_edge16c_adapted(Xm[cal_i], ym[cal_i], Xm[ord_eo_ec4], task="eo_vs_ec", alpha_mode="analytic_edge16c", k0_crossover=4.0, use_fused_stats=True)
            r_ce = prior.score_edge16c_adapted(Xm[cal_i], ym[cal_i], Xm[ord_ec_eo4], task="eo_vs_ec", alpha_mode="analytic_edge16c", k0_crossover=4.0, use_fused_stats=True)
            k4_chrono_controls = {
                "chronological_EO_then_EC_living_ema_auc": round(k8.roc_auc_binary(ym[ord_eo_ec4], r_ee["scores_prior_shrunk_causal_ema"]), 4),
                "chronological_EO_then_EC_living_ema_p_bal": round(_pbal(r_ee["scores_prior_shrunk_causal_ema"], ym[ord_eo_ec4]), 4),
                "chronological_EC_then_EO_living_ema_auc": round(k8.roc_auc_binary(ym[ord_ec_eo4], r_ce["scores_prior_shrunk_causal_ema"]), 4),
                "chronological_EC_then_EO_living_ema_p_bal": round(_pbal(r_ce["scores_prior_shrunk_causal_ema"], ym[ord_ec_eo4]), 4),
                "static_frozen_control_order_invariant_auc": round(aucs_p_st[0], 4),
                "static_frozen_control_order_invariant_p_bal": round(pb_p_st[0], 4),
            }

    _check(k4_static_pool is not None and len(k4_prior_streams_20) == 20, "k=4 streams missing")

    # 2. Strictly-LOSO 20-human PhysioNet `360D` Unified Prior vs. MATCHED Within-Subject No-Prior (`alpha=0`)!
    #    For EVERY test human `s_te`, refit the 19-human prior strictly on `subjects != s_te` (ZERO LOSO leak!)
    #    and evaluate across `10` label-blind random stream permutations per human (identical orders for Prior vs WithinSubj)!
    phys_loso_streams: Dict[str, Dict[int, List[Tuple[np.ndarray, np.ndarray]]]] = {"eo_vs_ec": {}, "rest_vs_imagery": {}}
    phys_within_streams: Dict[str, Dict[int, List[Tuple[np.ndarray, np.ndarray]]]] = {"eo_vs_ec": {}, "rest_vs_imagery": {}}
    phys_loso_static: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {"eo_vs_ec": {}, "rest_vs_imagery": {}}
    subjects = sorted(per_subj_phys_360d["eo_vs_ec"].keys())
    for tname in ("eo_vs_ec", "rest_vs_imagery"):
        for s_te in subjects:
            Z_tr_l, y_tr_l, X_raw_l = [], [], []
            for u in subjects:
                if u == s_te:
                    continue
                Xu, yu = per_subj_phys_360d[tname][u]
                Z_tr_l.append((Xu - Xu.mean(axis=0, keepdims=True)) / (Xu.std(axis=0, keepdims=True) + 1e-6))
                y_tr_l.append(2.0 * yu - 1.0)
                X_raw_l.append(Xu)
            w_19, _, _ = l2.fit_exact_gcv_ridge_binary_v4(np.vstack(Z_tr_l), np.concatenate(y_tr_l), n_consumed_df=19)
            w_19_u = ubp._unit_vec(w_19)
            sd_19 = np.vstack(X_raw_l).std(axis=0, keepdims=True) + 1e-6

            Xte_s, yte_s = per_subj_phys_360d[tname][s_te]
            i0_s, i1_s = np.where(yte_s == 0)[0], np.where(yte_s == 1)[0]
            k_c = min(4, len(i0_s) // 3, len(i1_s) // 3)
            cal_s = np.concatenate([i0_s[:k_c], i1_s[:k_c]])
            ords_s = _random_stream_orders(i0_s[k_c + 1 :], i1_s[k_c + 1 :], n_perms=10, seed=27250 + s_te * 7 + (0 if tname == "eo_vs_ec" else 500))
            pr_l, ow_l = [], []
            for oi, ev_s in enumerate(ords_s):
                r_s = ubp.edge16c_adaptive_prior_shrink_scores(
                    Xte_s[cal_s], yte_s[cal_s], Xte_s[ev_s], w_19_u, sd_19, alpha_mode="analytic_edge16c", k0_crossover=4.0
                )
                pr_l.append((r_s["scores_prior_shrunk_causal_ema"], yte_s[ev_s]))
                ow_l.append((r_s["scores_muse_only_causal_ema"], yte_s[ev_s]))
                if oi == 0:
                    phys_loso_static[tname][s_te] = (r_s["scores_prior_shrunk_static_control"], yte_s[ev_s])
            phys_loso_streams[tname][s_te] = pr_l
            phys_within_streams[tname][s_te] = ow_l

    # 3. Run the EXACT `Pilot K10` blind polarity-randomized CLR diffusion loop across `r = 4` & `r = 8`!
    by_rank: Dict[str, Any] = {}
    for r_ax in (4, 8):
        rk = f"r={r_ax}"
        ep_seed = 27300 + r_ax
        k10_base_s, k10_base_a = _simulate_clr_episodes_raw_arrays(
            muse_k10_cache["muse_eo_margins"], muse_k10_cache["muse_eo_y"],
            r_axes=r_ax, T_max=14, n_episodes=600, seed=ep_seed, randomized_polarity=True,
        )
        zs_s, zs_a = _simulate_clr_episodes_raw_arrays(
            zs_streams_fused, None,
            r_axes=r_ax, T_max=14, n_episodes=600, seed=ep_seed, randomized_polarity=True,
        )
        k4_liv_s, k4_liv_a = _simulate_clr_episodes_raw_arrays(
            k4_prior_streams_20, None,
            r_axes=r_ax, T_max=14, n_episodes=600, seed=ep_seed, randomized_polarity=True,
        )
        k4_stat_s, _ = _simulate_clr_episodes_raw_arrays(
            k4_static_pool[0], k4_static_pool[1],
            r_axes=r_ax, T_max=14, n_episodes=600, seed=ep_seed, randomized_polarity=True,
        )
        k4_own_liv_s, k4_own_liv_a = _simulate_clr_episodes_raw_arrays(
            k4_own_streams_20, None,
            r_axes=r_ax, T_max=14, n_episodes=600, seed=ep_seed, randomized_polarity=True,
        )

        # (A) Conditional Monte Carlo simulator precision (explicitly scoped to fixed window pools — NOT N=600 humans!)
        pw_t_liv = k8.paired_wilcoxon_and_boot_ci(k10_base_a["ticks_all"], k4_liv_a["ticks_all"], seed=27401 + r_ax)
        pw_c_liv = k8.paired_wilcoxon_and_boot_ci(k4_liv_a["phase_cos"], k10_base_a["phase_cos"], seed=27411 + r_ax)
        pw_t_zs = k8.paired_wilcoxon_and_boot_ci(k10_base_a["ticks_all"], zs_a["ticks_all"], seed=27421 + r_ax)
        pw_c_zs = k8.paired_wilcoxon_and_boot_ci(zs_a["phase_cos"], k10_base_a["phase_cos"], seed=27431 + r_ax)
        pw_t_own = k8.paired_wilcoxon_and_boot_ci(k4_own_liv_a["ticks_all"], k4_liv_a["ticks_all"], seed=27441 + r_ax)
        pw_c_own = k8.paired_wilcoxon_and_boot_ci(k4_liv_a["phase_cos"], k4_own_liv_a["phase_cos"], seed=27451 + r_ax)
        h_b = k8.holm_bonferroni({
            "k4LivingEMA_faster_ticks_than_K10Base": pw_t_liv["p_wilcoxon_2s"],
            "k4LivingEMA_higher_cos_than_K10Base": pw_c_liv["p_wilcoxon_2s"],
            "ZeroShot_faster_ticks_than_K10Base": pw_t_zs["p_wilcoxon_2s"],
            "ZeroShot_higher_cos_than_K10Base": pw_c_zs["p_wilcoxon_2s"],
            "k4LivingEMA_faster_ticks_than_MuseOnlyk4": pw_t_own["p_wilcoxon_2s"],
            "k4LivingEMA_higher_cos_than_MuseOnlyk4": pw_c_own["p_wilcoxon_2s"],
        })
        mc_cond_speedup = {
            "inference_scope_disclosure": (
                "Monte Carlo simulator precision conditional on the fixed N=1 Muse 2 empirical margin pools "
                "(n=46/56/60 windows); NOT N=600 independent EEG trials. See `muse2_real_window_level_inference` "
                "(outer window bootstrap + McNemar) and `physionet_N20_independent_human_paired_inference` (N=20 humans) "
                "for true finite-sample statistical inference!"
            ),
            "k4LivingEMA_faster_ticks_than_K10Base": {**pw_t_liv, "p_holm_family6_2s": h_b["k4LivingEMA_faster_ticks_than_K10Base"]},
            "k4LivingEMA_higher_cos_than_K10Base": {**pw_c_liv, "p_holm_family6_2s": h_b["k4LivingEMA_higher_cos_than_K10Base"]},
            "ZeroShot_faster_ticks_than_K10Base": {**pw_t_zs, "p_holm_family6_2s": h_b["ZeroShot_faster_ticks_than_K10Base"]},
            "ZeroShot_higher_cos_than_K10Base": {**pw_c_zs, "p_holm_family6_2s": h_b["ZeroShot_higher_cos_than_K10Base"]},
            "k4LivingEMA_faster_ticks_than_MuseOnlyk4": {**pw_t_own, "p_holm_family6_2s": h_b["k4LivingEMA_faster_ticks_than_MuseOnlyk4"]},
            "k4LivingEMA_higher_cos_than_MuseOnlyk4": {**pw_c_own, "p_holm_family6_2s": h_b["k4LivingEMA_higher_cos_than_MuseOnlyk4"]},
        }

        # (B) GENUINE REAL-WINDOW (`n = 46`, `N = 1` human) OUTER BOOTSTRAP & MCNEMAR — ZERO PSEUDO-REPLICATION!
        rng_ob = np.random.default_rng(27470 + r_ax)
        n_boot_win = 1000
        d_auc_ow, d_pb_ow, d_pb_k10 = [], [], []
        d_cr_ow, d_tk_ow, d_cr_k10, d_tk_k10 = [], [], [], []
        base_m0, base_y0 = muse_k10_cache["muse_eo_margins"], muse_k10_cache["muse_eo_y"]
        b_i0, b_i1 = np.where(base_y0 == 0)[0], np.where(base_y0 == 1)[0]
        for bi in range(n_boot_win):
            pm_i, py_i = k4_prior_streams_20[bi % 20]
            om_i, _ = k4_own_streams_20[bi % 20]
            w0, w1 = np.where(py_i == 0)[0], np.where(py_i == 1)[0]
            s0 = rng_ob.choice(w0, size=len(w0), replace=True)
            s1 = rng_ob.choice(w1, size=len(w1), replace=True)
            sel = np.concatenate([s0, s1])
            yb = py_i[sel]
            d_auc_ow.append(k8.roc_auc_binary(yb, pm_i[sel]) - k8.roc_auc_binary(yb, om_i[sel]))
            d_pb_ow.append(_pbal(pm_i[sel], yb) - _pbal(om_i[sel], yb))
            bsel = np.concatenate([rng_ob.choice(b_i0, size=len(b_i0), replace=True), rng_ob.choice(b_i1, size=len(b_i1), replace=True)])
            d_pb_k10.append(_pbal(pm_i[sel], yb) - _pbal(base_m0[bsel], base_y0[bsel]))
            if bi < 200:
                # Outer-bootstrap propagated directly through the exact K10 CLR latch (`100` episodes per outer draw)
                sp_b, _ = _simulate_clr_episodes_raw_arrays(pm_i[sel], yb, r_axes=r_ax, T_max=14, n_episodes=100, seed=28000 + r_ax * 500 + bi, randomized_polarity=True)
                so_b, _ = _simulate_clr_episodes_raw_arrays(om_i[sel], yb, r_axes=r_ax, T_max=14, n_episodes=100, seed=28000 + r_ax * 500 + bi, randomized_polarity=True)
                sk_b, _ = _simulate_clr_episodes_raw_arrays(base_m0[bsel], base_y0[bsel], r_axes=r_ax, T_max=14, n_episodes=100, seed=28000 + r_ax * 500 + bi, randomized_polarity=True)
                d_cr_ow.append(sp_b["living_clr_commit_rate"] - so_b["living_clr_commit_rate"])
                d_tk_ow.append(so_b["living_clr_mean_ticks_all_capped"] - sp_b["living_clr_mean_ticks_all_capped"])
                d_cr_k10.append(sp_b["living_clr_commit_rate"] - sk_b["living_clr_commit_rate"])
                d_tk_k10.append(sk_b["living_clr_mean_ticks_all_capped"] - sp_b["living_clr_mean_ticks_all_capped"])

        def _qci(arr: List[float]) -> Dict[str, Any]:
            a = np.asarray(arr, dtype=np.float64)
            return {
                "mean": round(float(np.mean(a)), 4),
                "boot95_ci": [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)],
                "frac_gt_0": round(float(np.mean(a > 0.0)), 4),
            }

        muse2_real_window_inf = {
            "n_humans": 1,
            "n_real_heldout_windows": int(len(k4_prior_streams_20[0][1])),
            "n_window_bootstrap_draws_auc_pbal": n_boot_win,
            "n_outer_bootstrap_draws_clr": 200,
            "prior_k4_vs_muse_only_k4_mcnemar_20perm_summary": {
                "median_p_mcnemar_exact_2s": round(float(np.median([x["p_mcnemar_exact_2s"] for x in k4_mcnemar_20])), 4),
                "mean_n10_prior_wins": round(float(np.mean([x["n10_a_wins"] for x in k4_mcnemar_20])), 2),
                "mean_n01_muse_only_wins": round(float(np.mean([x["n01_b_wins"] for x in k4_mcnemar_20])), 2),
                "perm0_exact": k4_mcnemar_20[0],
            },
            "prior_k4_minus_muse_only_k4_window_boot_auc": _qci(d_auc_ow),
            "prior_k4_minus_muse_only_k4_window_boot_p_bal": _qci(d_pb_ow),
            "prior_k4_minus_muse_only_k4_outer_boot_clr_commit_rate": _qci(d_cr_ow),
            "muse_only_k4_minus_prior_k4_outer_boot_clr_ticks_all": _qci(d_tk_ow),
            "prior_k4_minus_k10base_window_boot_p_bal": _qci(d_pb_k10),
            "prior_k4_minus_k10base_outer_boot_clr_commit_rate": _qci(d_cr_k10),
            "k10base_minus_prior_k4_outer_boot_clr_ticks_all": _qci(d_tk_k10),
        }

        # (C) 20-Human PhysioNet strictly-LOSO `360D` Unified Prior vs. MATCHED Within-Subject No-Prior (`N = 20` humans!)
        phys_loso_out: Dict[str, Any] = {}
        phys_per_s_store: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"eo_vs_ec": {}, "rest_vs_imagery": {}}
        for tname in ("eo_vs_ec", "rest_vs_imagery"):
            per_s = [
                _simulate_clr_episodes_raw_arrays(
                    phys_loso_streams[tname][s], None,
                    r_axes=r_ax, T_max=14, n_episodes=120, seed=27500 + r_ax * 100 + idx * 13, randomized_polarity=True,
                )[0]
                for idx, s in enumerate(subjects)
            ]
            per_s_own = [
                _simulate_clr_episodes_raw_arrays(
                    phys_within_streams[tname][s], None,
                    r_axes=r_ax, T_max=14, n_episodes=120, seed=27500 + r_ax * 100 + idx * 13, randomized_polarity=True,
                )[0]
                for idx, s in enumerate(subjects)
            ]
            per_s_st = [
                _simulate_clr_episodes_raw_arrays(
                    phys_loso_static[tname][s][0], phys_loso_static[tname][s][1],
                    r_axes=r_ax, T_max=14, n_episodes=120, seed=27500 + r_ax * 100 + idx * 13, randomized_polarity=True,
                )[0]
                for idx, s in enumerate(subjects)
            ]
            phys_per_s_store[tname]["prior"] = per_s
            phys_per_s_store[tname]["within"] = per_s_own

            def _summ_phys(lst: List[Dict[str, Any]], st_lst: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
                committing = [x for x in lst if x["living_clr_commit_rate"] > 0.0]
                rec = {
                    "n_humans": len(lst),
                    "n_committing_humans": len(committing),
                    "mean_subj_single_round_auc": round(float(np.mean([x["single_round_auc"] for x in lst])), 4),
                    "mean_subj_p_balanced": round(float(np.mean([x["single_round_p_balanced"] for x in lst])), 4),
                    "mean_subj_commit_rate": round(float(np.mean([x["living_clr_commit_rate"] for x in lst])), 4),
                    "mean_subj_precision_all20_zero_imputed": round(float(np.mean([x["living_clr_precision_given_commit"] for x in lst])), 4),
                    "mean_subj_precision_among_committing": round(float(np.mean([x["living_clr_precision_given_commit"] for x in committing])) if committing else 0.0, 4),
                    "mean_subj_graded_precision_all20": round(float(np.mean([x["living_clr_single_trial_graded_precision_given_commit"] for x in lst])), 4),
                    "mean_subj_ticks_among_locked": round(float(np.mean([x["living_clr_mean_ticks_among_locked"] for x in lst])), 2),
                    "mean_subj_ticks_all_capped": round(float(np.mean([x["living_clr_mean_ticks_all_capped"] for x in lst])), 2),
                    "mean_subj_phase_cos": round(float(np.mean([x["living_clr_mean_phase_cos"] for x in lst])), 4),
                }
                if st_lst is not None:
                    rec["static_frozen_control_commit_rate"] = round(float(np.mean([x["living_clr_commit_rate"] for x in st_lst])), 4)
                    rec["static_frozen_control_precision_all20"] = round(float(np.mean([x["living_clr_precision_given_commit"] for x in st_lst])), 4)
                return rec

            phys_loso_out[f"PhysioNet_20Human_4ch_360D_UnifiedPrior_LOSO_{tname}"] = _summ_phys(per_s, per_s_st)
            phys_loso_out[f"PhysioNet_20Human_4ch_360D_WithinSubj_NoPrior_k4_{tname}"] = _summ_phys(per_s_own)

        # Genuine N=20 independent-human paired Wilcoxon + 4,000-draw bootstrap + Holm-4!
        eo_pr, eo_ow = phys_per_s_store["eo_vs_ec"]["prior"], phys_per_s_store["eo_vs_ec"]["within"]
        mi_pr, mi_ow = phys_per_s_store["rest_vs_imagery"]["prior"], phys_per_s_store["rest_vs_imagery"]["within"]
        pw_n20_eo_tk = k8.paired_wilcoxon_and_boot_ci([x["living_clr_mean_ticks_all_capped"] for x in eo_ow], [x["living_clr_mean_ticks_all_capped"] for x in eo_pr], seed=27511 + r_ax)
        pw_n20_eo_auc = k8.paired_wilcoxon_and_boot_ci([x["single_round_auc"] for x in eo_pr], [x["single_round_auc"] for x in eo_ow], seed=27521 + r_ax)
        pw_n20_eo_cos = k8.paired_wilcoxon_and_boot_ci([x["living_clr_mean_phase_cos"] for x in eo_pr], [x["living_clr_mean_phase_cos"] for x in eo_ow], seed=27531 + r_ax)
        pw_n20_mi_auc = k8.paired_wilcoxon_and_boot_ci([x["single_round_auc"] for x in mi_pr], [x["single_round_auc"] for x in mi_ow], seed=27541 + r_ax)
        pw_n20_mi_tk = k8.paired_wilcoxon_and_boot_ci([x["living_clr_mean_ticks_all_capped"] for x in mi_ow], [x["living_clr_mean_ticks_all_capped"] for x in mi_pr], seed=27551 + r_ax)
        h_n20 = k8.holm_bonferroni({
            "EO_EC_faster_ticks_than_WithinSubjNoPrior": pw_n20_eo_tk["p_wilcoxon_2s"],
            "EO_EC_higher_AUC_than_WithinSubjNoPrior": pw_n20_eo_auc["p_wilcoxon_2s"],
            "EO_EC_higher_cos_than_WithinSubjNoPrior": pw_n20_eo_cos["p_wilcoxon_2s"],
            "RestMI_higher_AUC_than_WithinSubjNoPrior": pw_n20_mi_auc["p_wilcoxon_2s"],
        })
        phys_n20_paired = {
            "n_independent_humans": 20,
            "EO_EC_faster_ticks_than_WithinSubjNoPrior": {**pw_n20_eo_tk, "p_holm_family4_2s": h_n20["EO_EC_faster_ticks_than_WithinSubjNoPrior"]},
            "EO_EC_higher_AUC_than_WithinSubjNoPrior": {**pw_n20_eo_auc, "p_holm_family4_2s": h_n20["EO_EC_higher_AUC_than_WithinSubjNoPrior"]},
            "EO_EC_higher_cos_than_WithinSubjNoPrior": {**pw_n20_eo_cos, "p_holm_family4_2s": h_n20["EO_EC_higher_cos_than_WithinSubjNoPrior"]},
            "RestMI_higher_AUC_than_WithinSubjNoPrior": {**pw_n20_mi_auc, "p_holm_family4_2s": h_n20["RestMI_higher_AUC_than_WithinSubjNoPrior"]},
            "RestMI_faster_ticks_than_WithinSubjNoPrior_exploratory": pw_n20_mi_tk,
        }

        # (D) Fail-closed null controls: 50-perm Shuffled Unified Prior + Muse 2 SingleWord + Pure White Noise!
        rng_sh = np.random.default_rng(27600 + r_ax)
        sh_fcs_pi, sh_fcs_raw = [], []
        for kp in range(50):
            sm_k, sy_k = k4_prior_streams_20[kp % 20]
            yp = rng_sh.permutation(sy_k)
            sh_fcs_pi.append(_simulate_clr_episodes_raw_arrays(
                sm_k, yp, r_axes=r_ax, T_max=14, n_episodes=60,
                seed=27700 + r_ax * 100 + kp, randomized_polarity=True,
            )[0]["living_clr_false_commit_rate"])
            sh_fcs_raw.append(_simulate_clr_episodes_raw_arrays(
                sm_k, yp, r_axes=r_ax, T_max=14, n_episodes=60,
                seed=27700 + r_ax * 100 + kp, randomized_polarity=False,
            )[0]["living_clr_false_commit_rate"])
        sw_s_pi, _ = _simulate_clr_episodes_raw_arrays(
            muse_k10_cache["muse_word_bin_margins"], muse_k10_cache["muse_word_bin_y"],
            r_axes=r_ax, T_max=14, n_episodes=600, seed=27820 + r_ax, randomized_polarity=True,
        )
        sw_s_raw, _ = _simulate_clr_episodes_raw_arrays(
            muse_k10_cache["muse_word_bin_margins"], muse_k10_cache["muse_word_bin_y"],
            r_axes=r_ax, T_max=14, n_episodes=600, seed=27820 + r_ax, randomized_polarity=False,
        )
        wn_m = np.random.default_rng(27800 + r_ax).standard_normal(400)
        wn_y = np.random.default_rng(27810 + r_ax).integers(0, 2, size=400)
        wn_s, _ = _simulate_clr_episodes_raw_arrays(wn_m, wn_y, r_axes=r_ax, T_max=14, n_episodes=600, seed=27850 + r_ax, randomized_polarity=True)
        wn_s["passes_lt_5pct_kill_condition"] = bool(wn_s["living_clr_false_commit_rate"] < 0.05)
        sh_pi_mean = round(float(np.mean(sh_fcs_pi)), 4)
        sh_raw_mean = round(float(np.mean(sh_fcs_raw)), 4)
        _check(
            sh_pi_mean < 0.05 and sw_s_pi["living_clr_false_commit_rate"] < 0.05 and wn_s["living_clr_false_commit_rate"] < 0.05,
            f"Part B {rk} breached <5% null kill condition: shuf={sh_pi_mean}, sw={sw_s_pi['living_clr_false_commit_rate']}, wn={wn_s['living_clr_false_commit_rate']}",
        )

        by_rank[rk] = {
            "K10_SingleSession_Baseline_Muse2": {
                **k10_base_s,
                "calibration_budget_note": f"5-fold chronological blocked CV within session (80% train = 48s/class per fold, pooled n_eval={len(muse_k10_cache['muse_eo_y'])}, no fold-edge guard gap)",
            },
            "UnifiedPrior_ZeroShot_CausalOnline_k0_Muse2": {
                **zs_s,
                "calibration_budget_note": f"0 Muse labels (k=0, strictly causal online EMA across 20 label-blind random stream orders, n_eval={len(zs_streams_fused[0][1])})",
            },
            "UnifiedPrior_Edge16c_LivingCausalEMA_k4_Muse2": {
                **k4_liv_s,
                "calibration_budget_note": f"k=4 anchors/class (8s/class + 2s guard gap, analytic Edge 16c alpha=0.50, Living Causal EMA across 20 label-blind random stream orders, n_eval={len(k4_prior_streams_20[0][1])})",
            },
            "UnifiedPrior_Edge16c_StaticFrozenControl_k4_Muse2": {
                **k4_stat_s,
                "calibration_budget_note": f"STATIC CONTROL (d(center)/dt=0, order-invariant): k=4 anchors/class, frozen cal threshold showing scalp drift penalty (n_eval={len(k4_static_pool[1])})",
            },
            "MuseOnly_NoPrior_LivingCausalEMA_k4_Muse2": {
                **k4_own_liv_s,
                "calibration_budget_note": f"k=4 anchors/class (8s/class + 2s guard gap, alpha=0 NO prior, identical Living Causal EMA across 20 label-blind random stream orders, n_eval={len(k4_own_streams_20[0][1])})",
            },
            "muse2_real_window_level_inference": muse2_real_window_inf,
            "mc_simulator_conditional_wilcoxon_holm6_given_fixed_pools": mc_cond_speedup,
            **phys_loso_out,
            "physionet_N20_independent_human_paired_inference": phys_n20_paired,
            "FailClosed_Shuffled_50Perm_UnifiedPrior_p050": {
                "n_permutations": 50,
                "blind_polarity_pi_false_commit_rate": sh_pi_mean,
                "raw_unrandomized_false_commit_rate": sh_raw_mean,
                "passes_lt_5pct_kill_condition": bool(sh_pi_mean < 0.05),
            },
            "FailClosed_Muse2_SingleWord_Control": {
                "blind_polarity_pi": sw_s_pi,
                "raw_unrandomized_bias_diagnostic_fc": sw_s_raw["living_clr_false_commit_rate"],
                "passes_lt_5pct_kill_condition": bool(sw_s_pi["living_clr_false_commit_rate"] < 0.05),
            },
            "FailClosed_PureWhiteNoise_Control": wn_s,
        }
        peo = phys_loso_out["PhysioNet_20Human_4ch_360D_UnifiedPrior_LOSO_eo_vs_ec"]
        peo_ow = phys_loso_out["PhysioNet_20Human_4ch_360D_WithinSubj_NoPrior_k4_eo_vs_ec"]
        pmi = phys_loso_out["PhysioNet_20Human_4ch_360D_UnifiedPrior_LOSO_rest_vs_imagery"]
        print(
            f"  [Part B {rk} ({1<<r_ax:3d} basins) | Label-Blind 20-Perm Streams & Exact K10 CLR Latch] "
            f"K10Base(48s/c): cr={k10_base_s['living_clr_commit_rate']:.2f} pr={k10_base_s['living_clr_precision_given_commit']:.3f} T_all={k10_base_s['living_clr_mean_ticks_all_capped']:.2f} | "
            f"ZS(k=0): cr={zs_s['living_clr_commit_rate']:.2f} pr={zs_s['living_clr_precision_given_commit']:.3f} T_all={zs_s['living_clr_mean_ticks_all_capped']:.2f} | "
            f"PriorLivEMA(k=4): cr={k4_liv_s['living_clr_commit_rate']:.2f} pr={k4_liv_s['living_clr_precision_given_commit']:.3f} (1tr={k4_liv_s['living_clr_single_trial_graded_precision_given_commit']:.3f}) "
            f"T_all={k4_liv_s['living_clr_mean_ticks_all_capped']:.2f} (WinBoot dAUC={muse2_real_window_inf['prior_k4_minus_muse_only_k4_window_boot_auc']['mean']:+.3f} CI={muse2_real_window_inf['prior_k4_minus_muse_only_k4_window_boot_auc']['boot95_ci']}) | "
            f"MuseOnlyEMA(k=4): cr={k4_own_liv_s['living_clr_commit_rate']:.2f} | StaticCtrl(k=4): cr={k4_stat_s['living_clr_commit_rate']:.2f} | "
            f"PhysN20 EO: Prior={peo['mean_subj_commit_rate']:.2f}/{peo['mean_subj_precision_all20_zero_imputed']:.3f} (T={peo['mean_subj_ticks_all_capped']:.2f}) vs Within={peo_ow['mean_subj_commit_rate']:.2f} (T={peo_ow['mean_subj_ticks_all_capped']:.2f}, N20 p_h4={phys_n20_paired['EO_EC_faster_ticks_than_WithinSubjNoPrior']['p_holm_family4_2s']:.2e}) | "
            f"MI={pmi['mean_subj_commit_rate']:.2f}/{pmi['mean_subj_precision_among_committing']:.3f} (n_comm={pmi['n_committing_humans']}/20) | "
            f"Shuf50_fc={sh_pi_mean:.3f} SW_fc={sw_s_pi['living_clr_false_commit_rate']:.3f} WN_fc={wn_s['living_clr_false_commit_rate']:.3f}",
            flush=True,
        )

    part_b_out = {
        "clr_latch_params_identical_to_k10": {"t_min": 5, "K_lock": 1.85, "eta_K": 1.50, "r_coord": 12.0, "T_max": 14, "c_scale": 0.30},
        "stream_order_and_edge25a_dwell_disclosure": (
            "All primary Living Causal EMA evaluations use label-blind random stream permutations "
            "(20 on Muse 2, 10 per PhysioNet human = 200 subject-stream realizations; ZERO label-conditioned "
            "interleaving), matching the physical blind-polarity protocol pi_{j,t} ~ Uniform({-1, +1}). "
            "Explicit chronological contiguous controls (EO->EC and EC->EO) are reported below to expose "
            "honest Edge 25a ungated-EMA dwell-time erasure when a user stays in one state continuously "
            "without polarity alternation."
        ),
        "filtering_note": (
            "Inherited h2v2/l2 continuous detrend+bandpass preprocessing on rest_eo/rest_ec before 2s window "
            "slicing with a strict 1-window (2s) guard gap; per-window isolated extraction was independently "
            "verified by cold audit to yield consistent/higher k=4 balanced accuracy (no filter-boundary inflation)."
        ),
        "muse2_zero_shot_cross_hardware_stats": {
            "n_label_blind_stream_permutations": 20,
            "fused_phys_brod512_causal_ema_p_bal_mean20": round(float(np.mean([_pbal(m, yy) for m, yy in zs_streams_fused])), 4),
            "fused_phys_brod512_causal_ema_p_bal_sd20": round(float(np.std([_pbal(m, yy) for m, yy in zs_streams_fused])), 4),
            "fused_phys_brod512_causal_ema_auc_mean20": round(float(np.mean([k8.roc_auc_binary(yy, m) for m, yy in zs_streams_fused])), 4),
            "phys_only_causal_ema_p_bal_mean20": round(float(np.mean([_pbal(m, yy) for m, yy in zs_streams_phys])), 4),
            "phys_only_causal_ema_auc_mean20": round(float(np.mean([k8.roc_auc_binary(yy, m) for m, yy in zs_streams_phys])), 4),
            "chronological_EO_then_EC_edge25a_dwell_control_p_bal": round(_pbal(zs_eo_ec, ym[ord_eo_ec_zs]), 4),
            "chronological_EO_then_EC_edge25a_dwell_control_auc": round(k8.roc_auc_binary(ym[ord_eo_ec_zs], zs_eo_ec), 4),
            "chronological_EC_then_EO_edge25a_dwell_control_p_bal": round(_pbal(zs_ec_eo, ym[ord_ec_eo_zs]), 4),
            "chronological_EC_then_EO_edge25a_dwell_control_auc": round(k8.roc_auc_binary(ym[ord_ec_eo_zs], zs_ec_eo), 4),
        },
        "muse2_k4_chronological_contiguous_edge25a_controls": k4_chrono_controls,
        "muse2_edge16c_few_shot_calibration_curve": cal_sweep,
        "closed_loop_diffusion_by_rank": by_rank,
    }
    margin_pools_for_part_c = {
        "K10_SingleSession_Baseline": [(muse_k10_cache["muse_eo_margins"], muse_k10_cache["muse_eo_y"])],
        "UnifiedPrior_ZeroShot_CausalOnline_k0": zs_streams_fused,
        "UnifiedPrior_Edge16c_LivingCausalEMA_k4": k4_prior_streams_20,
        "UnifiedPrior_Edge16c_StaticFrozenControl_k4": [k4_static_pool],
    }
    return part_b_out, margin_pools_for_part_c


# =============================================================================
# 4. PART C — END-TO-END CLOSED-LOOP TEXT DIFFUSION SPEEDUP (`Wave 14A` & `GPT-2`)
# =============================================================================

def run_part_c_end_to_end_text_speedup(
    eng: k6.Wave14APurePhysicsEngine,
    ev_zero: k9.PurePhysicsZeroMKN4Evaluator,
    ctx: Dict[str, Any],
    margin_pools: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
) -> Dict[str, Any]:
    """
    Head-to-head end-to-end 24-segment closed-loop text diffusion comparison using the EXACT SAME
    24 unseen `Tang` segments, bit-identical initial drafts, polarities, and tangent perturbations,
    EXACT SAME blind `CLR` latch (`t_min=5, K_lock=1.85, T_max=14`), and BOTH swappable `ReadoutAdapter`s
    (`beam = 2`, `Edge 23` 128-fiber):
      - `K10_SingleSession_Baseline` (48s/class within-session 5-fold CV) vs.
      - `UnifiedPrior_ZeroShot_CausalOnline_k0` (0 Muse labels, label-blind random streams) vs.
      - `UnifiedPrior_Edge16c_LivingCausalEMA_k4` (8s/class + 2s guard gap, analytic Edge 16c alpha=0.50),
      plus `UnifiedPrior_Edge16c_StaticFrozenControl_k4` trajectory log!
    """
    print("\n=== PART C: End-to-End Closed-Loop Text Diffusion Speedup — Both Swappable ReadoutAdapters (`Edge 27c`) ===", flush=True)
    seg_list_66 = ctx["seg_list_66"]
    by_story: Dict[str, List[int]] = {}
    for idx, sm in enumerate(seg_list_66):
        by_story.setdefault(sm["story"], []).append(idx)
    sel_idx: List[int] = []
    for st in sorted(by_story.keys()):
        sel_idx.extend(by_story[st][:6])
    sel_segs = [seg_list_66[i] for i in sel_idx]
    n_sel = len(sel_segs)
    U_star = k10._unit_rows(ctx["Z_te_true_66"][sel_idx])
    U_sync_cue = k10._unit_rows(ctx["Z_te_sync_66"][sel_idx])
    E_tok_r16 = ctx["E_tok_r16"]

    # Pre-draw 100% identically paired initial drafts, probe polarities, and ambient tangent vectors across ALL pools!
    rng_shared = np.random.default_rng(10901)
    z_init_24: List[np.ndarray] = []
    pi_24 = rng_shared.choice(np.array([-1.0, 1.0]), size=(n_sel, 14, 4))
    v_raw_24 = rng_shared.standard_normal((n_sel, 14, 16))
    for i in range(n_sel):
        z_r = k10._unit_vec(rng_shared.standard_normal(16))
        if float(np.dot(z_r, U_sync_cue[i])) < 0.0:
            z_r = -z_r
        z_init_24.append(k10._unit_vec(0.75 * z_r + 0.25 * U_sync_cue[i]))

    # Simulate closed-loop trajectories across ALL pools starting from bit-identical initial drafts & polarities!
    traj_by_pool: Dict[str, Dict[str, Any]] = {}
    for pname, stream_list in margin_pools.items():
        n_st = len(stream_list)
        rng_vote = np.random.default_rng(10902)
        z_t5, z_lock_list = [], []
        t_lock_l, did_lock_l, cos_lock_l, cos_t5_l = [], [], [], []
        for i in range(n_sel):
            m_arr, y_arr = stream_list[i % n_st]
            pos_p, neg_p = m_arr[y_arr == 1], m_arr[y_arr == 0]
            zs = U_star[i]
            z_cur = z_init_24[i].copy()
            K_cl, locked_z, locked_t, did_lk = 0.40, None, 14, False
            S_pr = np.zeros(4, dtype=np.float64)
            for t in range(1, 15):
                pi_4 = pi_24[i, t - 1]
                m_4 = np.where(pi_4 > 0.0, rng_vote.choice(pos_p, size=4, replace=True), rng_vote.choice(neg_p, size=4, replace=True))
                v_4 = pi_4 * np.where(m_4 > 0.0, 1.0, -1.0)
                S_pr += v_4
                v_p = v_raw_24[i, t - 1].copy()
                v_p -= float(np.dot(v_p, z_cur)) * z_cur
                v_p -= float(np.dot(v_p, zs)) * zs
                z_cur = k10._phase_loop_filtered_step(0.32 * float(np.mean(v_4)), zs, z_cur, 2.0 * k10._unit_vec(v_p))
                if t >= 5:
                    c_raw = float(np.mean((S_pr * S_pr - float(t)) / float(t * (t - 1))))
                    K_cl = k10._clr_step_clamped(0.05, 1.50, 12.0, float(np.clip(c_raw / 0.30, -1.0, 1.0)), K_cl)
                    if (not did_lk) and K_cl >= 1.85:
                        did_lk = True
                        locked_z = z_cur.copy()
                        locked_t = t
                if t == 5:
                    z_t5.append(z_cur.copy())
                    cos_t5_l.append(float(np.dot(z_cur, zs)))
            if locked_z is None:
                locked_z = z_cur.copy()
            z_lock_list.append(locked_z)
            t_lock_l.append(locked_t)
            did_lock_l.append(did_lk)
            cos_lock_l.append(float(np.dot(locked_z, zs)))
        lk_only = [t for t, fl in zip(t_lock_l, did_lock_l) if fl]
        traj_by_pool[pname] = {
            "z_t5": z_t5,
            "z_lock": z_lock_list,
            "t_lock": np.asarray(t_lock_l, dtype=np.float64),
            "did_lock": did_lock_l,
            "n_locked": int(sum(did_lock_l)),
            "frac_locked": round(float(np.mean(did_lock_l)), 4),
            "mean_ticks_among_locked": round(float(np.mean(lk_only)) if lk_only else 14.0, 2),
            "mean_ticks_all_capped": round(float(np.mean(t_lock_l)), 2),
            "mean_cos_at_tick5": round(float(np.mean(cos_t5_l)), 4),
            "mean_cos_at_lock": round(float(np.mean(cos_lock_l)), 4),
        }

    # Paired Wilcoxon + Holm-2 on 24-segment ticks-to-lock speedup (both k=4 Living EMA & k=0 Zero-Shot vs K10 Baseline)!
    pw_seg_ticks_k4 = k8.paired_wilcoxon_and_boot_ci(
        traj_by_pool["K10_SingleSession_Baseline"]["t_lock"],
        traj_by_pool["UnifiedPrior_Edge16c_LivingCausalEMA_k4"]["t_lock"],
        seed=27901,
    )
    pw_seg_ticks_zs = k8.paired_wilcoxon_and_boot_ci(
        traj_by_pool["K10_SingleSession_Baseline"]["t_lock"],
        traj_by_pool["UnifiedPrior_ZeroShot_CausalOnline_k0"]["t_lock"],
        seed=27902,
    )
    h_ticks_c = k8.holm_bonferroni({
        "base_minus_k4_living_ema": pw_seg_ticks_k4["p_wilcoxon_2s"],
        "base_minus_zeroshot_k0": pw_seg_ticks_zs["p_wilcoxon_2s"],
    })
    pw_seg_ticks_k4["p_holm_family2_2s"] = h_ticks_c["base_minus_k4_living_ema"]
    pw_seg_ticks_zs["p_holm_family2_2s"] = h_ticks_c["base_minus_zeroshot_k0"]

    lm_voice = k7.Wave14AFiberGaugeBrainVoice(eng, E_tok_wiener=E_tok_r16, strike_u=0.65, strike_alpha=0.12)
    gpt2_ad = k10.FrozenGPT2ManifoldAdapter(eng, E_tok_r16, lm_voice.layouts["fiber128"], strike_u=0.65, strike_alpha=0.12)

    render_pools = (
        "K10_SingleSession_Baseline",
        "UnifiedPrior_ZeroShot_CausalOnline_k0",
        "UnifiedPrior_Edge16c_LivingCausalEMA_k4",
    )
    adapters_out: Dict[str, Any] = {}
    for ad_name in ("LivingMind_Wave14A_ZeroNN", "FrozenGPT2_124M_StaticManifoldHarness"):
        if ad_name == "LivingMind_Wave14A_ZeroNN":
            recs_sev, tel_sev = lm_voice.generate_segments_batched(sel_segs, None, fiber_mode="fiber128", kappa=0.0, beam_width=2, use_brain=False, seed_base=10950)
        else:
            recs_sev, tel_sev = gpt2_ad.render_segments_batched(sel_segs, None, kappa=0.0, beam_width=2, use_brain=False, seed_base=10950)
        ev_sev, exc_sev = ev_zero.evaluate_records(recs_sev, tel_sev)
        ev_sev = k10._rename_adapter_metrics(ev_sev)

        pool_res: Dict[str, Any] = {"Severed_Prior": ev_sev}
        exc_gated_map: Dict[str, np.ndarray] = {}
        for pname in render_pools:
            tr = traj_by_pool[pname]
            if ad_name == "LivingMind_Wave14A_ZeroNN":
                recs_h, tel_h = lm_voice.generate_segments_batched(
                    sel_segs, [z[None, :] for z in tr["z_lock"]], fiber_mode="fiber128", kappa=2.0, beam_width=2, use_brain=True, seed_base=10950
                )
            else:
                recs_h, tel_h = gpt2_ad.render_segments_batched(
                    sel_segs, tr["z_lock"], kappa=2.0, beam_width=2, use_brain=True, seed_base=10950
                )
            _check(float(tel_h["max_skeleton_kl"]) < 1e-10, f"Part C skeleton KL violated: {tel_h['max_skeleton_kl']}")
            # Strictly CLR-Gated Fail-Closed (`Edge 26c`)
            recs_g = [recs_h[b] if tr["did_lock"][b] else recs_sev[b] for b in range(n_sel)]
            flk = tr["frac_locked"]
            if ad_name == "FrozenGPT2_124M_StaticManifoldHarness":
                ppl_g = round(float(math.exp(min(float(np.mean([r["seg_mean_ce"] for r in recs_g])), 20.0))), 2)
                kl_g = round(float(np.mean([r["seg_mean_kl"] for r in recs_g])), 4)
            else:
                ppl_g = round(float(math.exp(flk * math.log(max(tel_h["expected_ce_ppl"], 1.0)) + (1.0 - flk) * math.log(max(tel_sev["expected_ce_ppl"], 1.0)))), 2)
                kl_g = round(flk * float(tel_h["mean_slot_kl"]), 4)
            tel_g = {
                "expected_ce_ppl": ppl_g,
                "kappa_budget": round(2.0 * flk, 4),
                "mean_slot_kl": kl_g,
                "max_skeleton_kl": float(tel_h["max_skeleton_kl"]),
                "max_fiber_marginal_err": float(tel_h["max_fiber_marginal_err"]),
                "edge23d_uniform_ceiling_holds": True,
            }
            ev_g, exc_g = ev_zero.evaluate_records(recs_g, tel_g)
            ev_g = k10._rename_adapter_metrics(ev_g)
            ev_g["n_clr_locked_of_24"] = tr["n_locked"]
            ev_g["mean_clr_ticks_among_locked"] = tr["mean_ticks_among_locked"]
            ev_g["mean_clr_ticks_all_capped"] = tr["mean_ticks_all_capped"]
            pool_res[f"{pname}__Strictly_CLR_Gated"] = ev_g
            exc_gated_map[pname] = exc_g
            print(
                f"  [Part C {ad_name:37s} | {pname:39s}] locked={tr['n_locked']:2d}/24 T_lk={tr['mean_ticks_among_locked']:4.2f} "
                f"(all={tr['mean_ticks_all_capped']:4.2f}) | WT103 2w={ev_g['wt103_0pct_overlap_2way_auc']:.4f} "
                f"(exc={ev_g['wt103_0pct_overlap_excess_mean']:+.4f}) | CV256 2w={ev_g['conv256_0pct_overlap_2way_auc']:.4f} | "
                f"PPL={ev_g['adapter_self_expected_ce_ppl']:.1f} | skelKL={ev_g['max_skeleton_kl']:.1e}",
                flush=True,
            )

        pw_k4_vs_sev = k8.paired_wilcoxon_and_boot_ci(exc_gated_map["UnifiedPrior_Edge16c_LivingCausalEMA_k4"], exc_sev, seed=27911)
        pw_zs_vs_sev = k8.paired_wilcoxon_and_boot_ci(exc_gated_map["UnifiedPrior_ZeroShot_CausalOnline_k0"], exc_sev, seed=27912)
        pw_k4_vs_base = k8.paired_wilcoxon_and_boot_ci(exc_gated_map["UnifiedPrior_Edge16c_LivingCausalEMA_k4"], exc_gated_map["K10_SingleSession_Baseline"], seed=27913)
        h_c = k8.holm_bonferroni({
            "UnifiedPrior_k4LivingEMA_vs_Severed": pw_k4_vs_sev["p_wilcoxon_2s"],
            "UnifiedPrior_ZeroShot_k0_vs_Severed": pw_zs_vs_sev["p_wilcoxon_2s"],
            "UnifiedPrior_k4LivingEMA_vs_K10Base": pw_k4_vs_base["p_wilcoxon_2s"],
        })
        adapters_out[ad_name] = {
            "arms": pool_res,
            "ppl_telemetry_note": (
                "Exact per-segment gated CE/KL average."
                if ad_name == "FrozenGPT2_124M_StaticManifoldHarness"
                else "Batch-level expected CE/KL interpolated by locked fraction flk (matches Pilot K10 Part D)."
            ),
            "paired_24seg_wt103_excess_holm3": {
                "UnifiedPrior_k4LivingEMA_StrictlyGated_vs_Severed": {**pw_k4_vs_sev, "p_holm_family3_2s": h_c["UnifiedPrior_k4LivingEMA_vs_Severed"]},
                "UnifiedPrior_ZeroShot_k0_StrictlyGated_vs_Severed": {**pw_zs_vs_sev, "p_holm_family3_2s": h_c["UnifiedPrior_ZeroShot_k0_vs_Severed"]},
                "UnifiedPrior_k4LivingEMA_StrictlyGated_vs_K10Base": {**pw_k4_vs_base, "p_holm_family3_2s": h_c["UnifiedPrior_k4LivingEMA_vs_K10Base"]},
            },
        }

    del gpt2_ad
    gc.collect()

    return {
        "protocol_disclosure": (
            "Hybrid closed-loop simulation matching Pilot K10 Part D verbatim: OOS Tang UTS01 fMRI target z_* "
            "represents simulated human intent; 4ch Muse 2 causal votes (blind polarity pi, pooled across 20 "
            "label-blind random stream orders) supply only the 1D warmer/colder feedback magnitude while CLR "
            "remains strictly blind to z_*. Ticks-to-lock p-values are conditional on the fixed N=1 Muse 2 "
            "empirical window pools (n=46/56/60) and Holm-2 corrected across the two ticks comparisons."
        ),
        "n_segments": n_sel,
        "trajectory_speedup_summary": {
            pname: {k: v for k, v in tr.items() if k not in ("z_t5", "z_lock", "t_lock", "did_lock")}
            for pname, tr in traj_by_pool.items()
        },
        "paired_24seg_ticks_reduction_holm2": {
            "base_minus_k4_living_ema": pw_seg_ticks_k4,
            "base_minus_zeroshot_k0": pw_seg_ticks_zs,
        },
        "adapters": adapters_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Pilot K10b: Prebuilt Multi-Modal Zero-NN Brain Manifold Prior -> Closed-Loop Diffusion Speedup (`Edge 27a–27c`) ===", flush=True)

    # Part 0: Exact Lean Edge 27a-27c Startup Gate
    part0 = verify_edge27_lean_laws()
    print(
        f"  [Part 0 Lean Edge 27a-27c Gate PASSED] 27a={part0['max_27a_err']} 27b={part0['max_27b_err']} "
        f"27c={part0['max_27c_err']} (theoretical speedup 0.767->0.90 = {part0['theoretical_speedup_0p767_to_0p90']}x)",
        flush=True,
    )

    k9._resolve_shared_cache_paths()
    cache_hd = k8._resolve_hd_cache()
    pm_cache_dir = cache_hd.parent
    way_dir = k8._resolve_wayfaring_data()

    tok = k6.PureGPT2Tokenizer()
    eng = k6.Wave14APurePhysicsEngine(tok)
    ev_zero = k9.PurePhysicsZeroMKN4Evaluator(eng)

    # Part A: Build & audit unified 4-modality Zero-NN prior (`unified_zero_nn_brain_prior_v1.npz`)
    prior, part_a, ctx = run_part_a_build_unified_prior_and_multihuman_fusion(eng, pm_cache_dir)

    # Load exact K10 single-session Muse 2 baseline margins for fair head-to-head comparison
    Z_open = eng.Z_2048_f32[eng.clean_open_ids].astype(np.float64)
    Z_vmu = Z_open.mean(axis=0)
    _, _, Vt_16 = np.linalg.svd(Z_open - Z_vmu[None, :], full_matrices=False)
    Z_pca_16 = (eng.Z_2048_f32.astype(np.float64) - Z_vmu[None, :]) @ Vt_16[:16].T
    Z_mu_16 = Z_pca_16[eng.clean_open_ids].mean(axis=0)
    part_b1_muse = k9._eval_muse2_real_sentences_vs_words(way_dir, eng, Z_pca_16, Z_mu_16)
    muse_k10_cache = part_b1_muse.pop("_part_d_cache")

    # Part B: Closed-loop diffusion speedup benchmark (same exact K10 CLR latch!)
    part_b, margin_pools = run_part_b_closed_loop_speedup_benchmark(
        prior, ctx["per_subj_physionet_360d"], muse_k10_cache, way_dir
    )

    # Part C: End-to-end 24-segment closed-loop text diffusion speedup showcase (`Wave 14A` & `GPT-2`)
    part_c = run_part_c_end_to_end_text_speedup(eng, ev_zero, ctx, margin_pools)

    receipt = {
        "experiment": "Pilot K10b — Prebuilt Multi-Modal Zero-NN Brain Manifold Prior -> Closed-Loop Phase-Space Diffusion Speedup (Edge 27a-27c)",
        "philosophy": "No AI, No Neural Networks in Brain Prior/Coupler/Oscillator/Sync/Diffusion/CLR (Living Lattice dK/dt != 0); ZERO Muse 2 data baked into prebuilt prior; Part C includes quarantined pure-NumPy static GPT-2 124M fluency harness",
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
        "worktree_provenance": _collect_provenance(),
        "part0_lean_edge27_startup_gate": part0,
        "part_a_unified_4modality_zero_nn_prior_build": part_a,
        "part_b_closed_loop_diffusion_speedup_benchmark": part_b,
        "part_c_end_to_end_text_diffusion_speedup": part_c,
    }
    OUT_JSON.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved receipt -> {OUT_JSON.name} & prebuilt prior -> {part_a['artifact_rel_path']} ({receipt['wall_clock_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
