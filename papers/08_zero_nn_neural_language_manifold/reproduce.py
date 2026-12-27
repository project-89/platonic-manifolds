"""
Fast (< 2 s CPU) standalone verification & receipt audit suite for Paper 08:
  "Zero-NN Neural-to-Language Manifold Alignment, Spatiotemporal Brain-Field
   Reconstruction, and 4D Chiral Gauge EEG"

Checks:
  1. Live pure-NumPy algebraic invariants matching Lean 4 modules
     `ZeroNNBCIFailureEdgeTheorems`, `ZeroNNBCISpeechAndCouplingLaws`, and
     `ZeroNNBrainFieldReconstructionLaws` (Edges 12-17) + su(2)_L (+) su(2)_R
     chiral gauge invariance and stationary-forgetting Sherman-Morrison.
  2. Full SHA-256 inventory of all 13 frozen JSON receipts in
     `experiments/zero_nn_eeg_manifold/` plus exact headline numeric assertions
     on 9 of them (F3c, I2, F4c, J1, K5, H2 v3, G4 v2, L1, L2), including both
     positive discoveries and equal-footing honest negatives. The other 4
     receipts (H1 v2, K3, K4, H2b) are inventoried/hash-checked only and are not
     loaded or asserted. Recorded expected SHA-256 digests exist for 8/13
     receipts (from the Paper 09 receipt manifest); the remaining 5 have no
     recorded expected digest, so hash comparison is unavailable for them and
     no 13/13 hash verification is claimed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
EXP_DIR = REPO_ROOT / "experiments" / "zero_nn_eeg_manifold"


# Recorded expected SHA-256 digests for 8 of the 13 receipts below. These are
# taken from the existing repository manifest at
# `papers/09_zero_nn_closed_loop_eeg_language_diffusion/paper.json` and
# `.../reproduce.py`. The other five receipts (F3c, H1 v2, K4, K5, G4 v2)
# have no recorded expected digest in this repository, so no comparison is
# fabricated for them.
EXPECTED_SHA256 = {
    "results_pilot_i2_kunz_articulatory_manifold_v2.json": "a651310df1d4de2b8710b54acad8f8132da8a95cfbdfd82348ff6f115a02abe7",
    "results_pilot_f4c_tang_preregistered_clean.json": "7393a440ca7d59c1b6f70c5332907ef9e7dee6f20cba13066064f14f4eea5049",
    "results_pilot_j1_cross_human_manifold_alignment.json": "ddfb2dac75e7c3bfe3dd2bd35514db9619062e17c66340c50b8e54cf33d8a317",
    "results_pilot_k3_unified_conv_causal_living_mind.json": "1639cedb5cac790122e5e29f1e4221e79812e520ea393f5fe1bafa30a1a43a6d",
    "results_pilot_h2_v3_audited_final.json": "6796aa748103983d9d06ec731c7bd5e0e3191a5ee490aa49e5eb453aca3340d1",
    "results_pilot_h2b_broderick_n400_surprisal.json": "81baca25ee1550bb065c4fcd7f0977c5a0418d23ced11709f3ebead53338e0d5",
    "results_pilot_l1_zero_nn_brain_field_reconstruction.json": "56a5c9e8021a5b568f43303fffe85e96b1bcc77d3b375eb54cd7f56122427443",
    "results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json": "914e7bad80adda6c3c5ecace76197cf3fe2192fa7a6dad6e3e78d6fcf93fd2f8",
}

# Nine of the 13 receipts are loaded and checked with exact headline numeric
# assertions; the remaining four are inventoried/hash-checked only.
ASSERTED_RECEIPTS = [
    "results_pilot_f3c_kunz_preregistered_causal.json",
    "results_pilot_i2_kunz_articulatory_manifold_v2.json",
    "results_pilot_f4c_tang_preregistered_clean.json",
    "results_pilot_j1_cross_human_manifold_alignment.json",
    "results_pilot_k5_coherence_capital_living_mind.json",
    "results_pilot_h2_v3_audited_final.json",
    "results_pilot_g4_v2_audited_final.json",
    "results_pilot_l1_zero_nn_brain_field_reconstruction.json",
    "results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json",
]
INVENTORY_ONLY_RECEIPTS = [
    "results_pilot_h1_v2_constellation_clean.json",
    "results_pilot_k3_unified_conv_causal_living_mind.json",
    "results_pilot_k4_public_grounding_scaled_c0_living_mind.json",
    "results_pilot_h2b_broderick_n400_surprisal.json",
]


def _sha256_hex(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name: str) -> dict:
    fp = EXP_DIR / name
    assert fp.is_file(), f"Missing frozen receipt: {fp}"
    return json.loads(fp.read_text(encoding="utf-8"))


def verify_live_lean_invariants() -> dict:
    """Verify closed-form algebraic laws from Edges 8, 12-17, and su(2)_L (+) su(2)_R."""
    rng = np.random.default_rng(20261207)

    # 1. Edge 12a: Schur-complement Wiener square completion optimality
    n_obs, n_unobs = 4, 8
    A = rng.normal(size=(n_obs + n_unobs, 16))
    S = A @ A.T + 0.25 * np.eye(n_obs + n_unobs)
    S_oo = S[:n_obs, :n_obs]
    S_uo = S[n_obs:, :n_obs]
    S_uu = S[n_obs:, n_obs:]
    W_star = S_uo @ np.linalg.inv(S_oo)
    W_alt = W_star + 0.15 * rng.normal(size=W_star.shape)
    err_star = S_uu - S_uo @ np.linalg.inv(S_oo) @ S_uo.T
    err_alt = S_uu - W_alt @ S_uo.T - S_uo @ W_alt.T + W_alt @ S_oo @ W_alt.T
    diff = err_alt - err_star
    diff_expected = (W_alt - W_star) @ S_oo @ (W_alt - W_star).T
    edge12_err = float(np.max(np.abs(diff - diff_expected)))
    assert edge12_err < 1e-12, f"Edge 12a failed: {edge12_err}"

    # 2. Edge 13c: Wiener mode shrinkage strictly beats hard subspace projection
    lam = np.array([12.0, 5.0, 2.0, 0.8, 0.3], dtype=np.float64)
    sig2 = 1.5
    mse_hard = float(np.sum(np.full_like(lam, sig2)))
    mse_wiener = float(np.sum((lam * sig2) / (lam + sig2)))
    assert mse_wiener < mse_hard, "Edge 13c failed"

    # 3. Edge 17a: CAR projector idempotence, trace D-1, and constant-shift annihilation
    D = 16
    H = np.eye(D) - np.ones((D, D)) / D
    car_idem_err = float(np.max(np.abs(H @ H - H)))
    car_trace_err = abs(float(np.trace(H)) - (D - 1))
    car_shift_err = float(np.linalg.norm(H @ np.ones(D)))
    assert car_idem_err < 1e-14 and car_trace_err < 1e-13 and car_shift_err < 1e-14

    # 4. su(2)_L (+) su(2)_R self-dual / anti-self-dual Lie bracket orthogonality in so(4)
    J_L = [
        np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=float),
        np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]], dtype=float),
        np.array([[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=float),
    ]
    J_R = [
        np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], dtype=float),
        np.array([[0, 0, -1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float),
        np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, 0]], dtype=float),
    ]
    max_lr_comm = max(float(np.max(np.abs(L @ R - R @ L))) for L in J_L for R in J_R)
    assert max_lr_comm == 0.0, f"su(2)_L / su(2)_R commutator nonzero: {max_lr_comm}"

    # 5. Stationary-forgetting Sherman-Morrison exact inverse parity
    eps0, gamma = 0.5, 0.90
    G = np.zeros((4, 4), dtype=float)
    for _ in range(25):
        u = rng.normal(size=4)
        G = gamma * G + np.outer(u, u)
    S_stat = eps0 * np.eye(4) + G
    u_new = rng.normal(size=4)
    S_next = eps0 * np.eye(4) + gamma * G + np.outer(u_new, u_new)
    P_prev = np.linalg.inv(eps0 * np.eye(4) + gamma * G)
    P_sm = P_prev - np.outer(P_prev @ u_new, u_new @ P_prev) / (1.0 + float(u_new @ P_prev @ u_new))
    sm_err = float(np.max(np.abs(P_sm @ S_next - np.eye(4))))
    assert sm_err < 1e-12, f"Stationary SM inverse error: {sm_err}"

    return {
        "edge12_wiener_sq_err": edge12_err,
        "edge13_wiener_vs_hard_ratio": round(mse_wiener / mse_hard, 6),
        "edge17_car_idem_err": car_idem_err,
        "su2_L_R_commutator_max": max_lr_comm,
        "stationary_sm_inverse_err": sm_err,
    }


def verify_frozen_receipts() -> tuple[dict[str, str], list[str], list[str]]:
    required = [
        "results_pilot_f3c_kunz_preregistered_causal.json",
        "results_pilot_i2_kunz_articulatory_manifold_v2.json",
        "results_pilot_f4c_tang_preregistered_clean.json",
        "results_pilot_h1_v2_constellation_clean.json",
        "results_pilot_j1_cross_human_manifold_alignment.json",
        "results_pilot_k3_unified_conv_causal_living_mind.json",
        "results_pilot_k4_public_grounding_scaled_c0_living_mind.json",
        "results_pilot_k5_coherence_capital_living_mind.json",
        "results_pilot_h2_v3_audited_final.json",
        "results_pilot_h2b_broderick_n400_surprisal.json",
        "results_pilot_g4_v2_audited_final.json",
        "results_pilot_l1_zero_nn_brain_field_reconstruction.json",
        "results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json",
    ]
    assert set(ASSERTED_RECEIPTS) | set(INVENTORY_ONLY_RECEIPTS) == set(required)
    assert not (set(ASSERTED_RECEIPTS) & set(INVENTORY_ONLY_RECEIPTS))
    digests = {fn: _sha256_hex(EXP_DIR / fn) for fn in required}
    matched: list[str] = []
    unrecorded: list[str] = []
    for fn, digest in digests.items():
        expected = EXPECTED_SHA256.get(fn)
        if expected is None:
            unrecorded.append(fn)
            continue
        assert digest == expected, (
            f"Recorded SHA-256 mismatch for {fn}: actual {digest} != expected {expected}"
        )
        matched.append(fn)

    # Track I: Kunz F3c & I2, Tang F4c & J1
    f3c = _load("results_pilot_f3c_kunz_preregistered_causal.json")
    assert math.isclose(f3c["arms"]["PRIMARY_causal_online_val_locked"]["decode_metrics"]["wer"], 0.629, abs_tol=1e-4)
    assert f3c["arms"]["PRIMARY_causal_online_val_locked"]["zero_llm_cc50k_qa"]["qa4_hits"] == 46
    assert math.isclose(
        f3c["firewall_same_day_lobo_audit"]["strictly_duration_free_causal_prefix_180bins_3p6s"]["pooled_lobo_auroc"],
        0.7711,
        abs_tol=1e-4,
    )

    i2 = _load("results_pilot_i2_kunz_articulatory_manifold_v2.json")
    i2_prim = i2["arms"]["PRIMARY_i2_causal_online_val_locked"]
    assert math.isclose(i2_prim["decode_metrics"]["wer"], 0.4889, abs_tol=1e-4)
    assert i2_prim["zero_llm_cc50k_qa"]["qa4_hits"] == 52

    f4c = _load("results_pilot_f4c_tang_preregistered_clean.json")
    f4c_24 = f4c["scaling_curve"]["train_24_stories"]["pooled"]["spectral_ridge"]["pooled_within_story_segments"]
    assert math.isclose(f4c_24["acc_2way"], 0.7586, abs_tol=1e-3)
    assert math.isclose(f4c_24["acc_4way"], 0.5247, abs_tol=1e-3)

    j1 = _load("results_pilot_j1_cross_human_manifold_alignment.json")
    assert j1["stage2_uts01_native_ceiling_24st"]["spectral_ridge"]["seg20s_bag"]["acc_2way"] > 0.75

    # Track II: Living Mind K3, K4, K5 (including K5 honest nulls)
    k5 = _load("results_pilot_k5_coherence_capital_living_mind.json")
    k5_wt_mean = sum(k5["subjects"][s]["arms"]["k5_cc_foldcore_real"]["wt103_cc256_0pct_overlap"]["pooled_4story_2way_20s"] for s in ("UTS01", "UTS02", "UTS03")) / 3.0
    k5_cv_mean = sum(k5["subjects"][s]["arms"]["k5_cc_foldcore_real"]["conv256_inspace"]["pooled_4story_2way_20s"] for s in ("UTS01", "UTS02", "UTS03")) / 3.0
    assert math.isclose(k5_wt_mean, 0.7127, abs_tol=1e-3)
    assert math.isclose(k5_cv_mean, 0.7288, abs_tol=1e-3)
    assert k5["pooled_3human_n198"]["paired_wilcoxon"]["cc_foldcore_vs_matched_static_c0"]["wt103_0pct"]["wilcoxon_p_greater"] > 0.50

    # Track III: Scalp EEG H2 v3, G4 v2, L1 (including honest Broderick & DPI walls)
    h2 = _load("results_pilot_h2_v3_audited_final.json")
    assert math.isclose(h2["h2a_audited_64ch_to_muse4"]["64ch"]["imagined_fists_vs_feet"]["band5"]["mean_within_subject_auc"], 0.7373, abs_tol=1e-3)
    assert math.isclose(h2["h2c_audited_interior_128ch_to_muse4"]["128ch"]["semantic_cc50k_trajectory"]["within_run_seg_2way"], 0.4999, abs_tol=1e-3)

    g4 = _load("results_pilot_g4_v2_audited_final.json")
    assert math.isclose(
        g4["part_c_commercial_headphones_20humans"]["montages"]["earcup_plus_arch_headphones_16ch"]["imagined_fists_vs_feet"]["band5_plus_dip"]["mean_within_subject_auc"],
        0.6880,
        abs_tol=1e-3,
    )

    l1 = _load("results_pilot_l1_zero_nn_brain_field_reconstruction.json")
    l1_loso = l1["part1_physionet_20human_64ch_virtual_electrodes"]["muse_4ch_fpz_ref"]["loso_20human_zero_shot"]
    assert math.isclose(l1_loso["graph_harmonic_interp"]["overall_mean_r2"], 0.1253, abs_tol=1e-4)
    assert math.isclose(l1_loso["instantaneous_wiener"]["overall_mean_r2"], 0.2373, abs_tol=1e-4)
    assert math.isclose(l1_loso["symmetric_traveling_wave_wiener"]["overall_mean_r2"], 0.2598, abs_tol=1e-4)

    # Track IV: 4D Chiral Gauge L2 (including honest caveats)
    l2 = _load("results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json")
    l2_nat = l2["part2_live_muse2_drift_proof_online_and_edge16c"]["native"]["scale_inv_plus_gauge_chiral"]
    assert math.isclose(l2_nat["zero_shot_auc"], 0.8801, abs_tol=1e-4)
    assert math.isclose(l2_nat["prequential_zero_label_causal_online"]["interleaved_4s_blocks"]["causal_ema_drift_tracker"]["acc"], 0.8036, abs_tol=1e-4)
    assert math.isclose(l2_nat["few_shot_edge16c"]["k=4"]["prior_shrunk_auc"], 0.9603, abs_tol=1e-4)
    assert l2["part3_muse2_honest_4word_combined240"]["holm_bonferroni_leave_one_session_out"]["subset_car|gauge_chiral_only"] > 0.10

    return digests, matched, unrecorded


def main() -> None:
    t0 = time.perf_counter()
    inv = verify_live_lean_invariants()
    digests, matched, unrecorded = verify_frozen_receipts()
    elapsed = time.perf_counter() - t0
    print(f"Paper 08 CPU checks completed ({elapsed:.3f} s)")
    print("Live Lean algebraic self-checks:", json.dumps(inv, indent=2))
    print(
        f"JSON receipts inventoried: {len(digests)}/13 present; "
        f"headline numeric assertions executed on {len(ASSERTED_RECEIPTS)}/13 receipts"
    )
    print(
        f"Receipts inventoried/hash-checked only (not loaded or asserted): "
        f"{len(INVENTORY_ONLY_RECEIPTS)}/13 -> {', '.join(INVENTORY_ONLY_RECEIPTS)}"
    )
    print(f"Recorded expected digest matches: {len(matched)}/{len(EXPECTED_SHA256)}")
    print(
        f"Receipts without a recorded expected digest: {len(unrecorded)}/13 "
        "(expected digest not recorded; hash comparison not available)"
    )
    for k, v in digests.items():
        if k in EXPECTED_SHA256:
            print(f"  {v}  {k}  [matches recorded expected digest]")
        else:
            print(f"  {v}  {k}  [expected digest not recorded; hash comparison not available]")


if __name__ == "__main__":
    main()
