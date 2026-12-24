"""Unit tests for M3D-26 (tare3d01) continuous living CLR physics, Cremer-Pople puckering, and exact inference."""
from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.molecular_3d_reconstructed.tare3d_physics import (
    audit_dose_diagnostics,
    bounded_mean_kl_diff_pvalue,
    compute_cremer_pople_puckering,
    exact_discordant_pair_pvalue,
    integrate_living_clr_continuous,
    partial_conjunction_3_of_4,
    stratified_transcript_randomization_pvalue,
)


def test_cremer_pople_flat_vs_chair_cyclohexane():
    # Flat regular hexagon in xy-plane -> Q == 0
    ang = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    flat = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(6)])
    cp_flat = compute_cremer_pople_puckering(flat)
    assert cp_flat["Q"] < 1e-12

    # Idealized chair cyclohexane (alternating z = +/- 0.24 A) -> Q = sqrt(6) * 0.24 ~ 0.5879, |cos(theta)| == 1.0
    z_chair = np.array([0.24, -0.24, 0.24, -0.24, 0.24, -0.24])
    chair = np.column_stack([1.4 * np.cos(ang), 1.4 * np.sin(ang), z_chair])
    cp_chair = compute_cremer_pople_puckering(chair)
    assert abs(cp_chair["Q"] - math.sqrt(6.0) * 0.24) < 1e-10
    assert abs(cp_chair["abs_cos_theta"] - 1.0) < 1e-10


def test_continuous_clr_exact_horizon_budget_ascent_and_handoff():
    rng = np.random.default_rng(42)
    G = 24
    N = 2 * G
    y = np.tile(np.array([-1.0, 1.0]), G)

    # Synthetic 4-channel PSD environment 1 (channel 2 signal, channel 3 zero)
    s_sig = y + rng.normal(0.0, 0.15, size=N)
    s_noise1 = rng.normal(0.0, 1.0, size=N)
    s_noise2 = rng.normal(0.0, 1.0, size=N)
    K1 = [
        np.outer(s_noise1, s_noise1) / N,
        np.outer(s_noise2, s_noise2) / N,
        np.outer(s_sig, s_sig) / N,
        np.zeros((N, N)),
    ]
    K1 = [0.5 * (K + K.T) for K in K1]

    # Environment 2 (channel 3 signal, channel 2 zero)
    s_sig2 = y + rng.normal(0.0, 0.15, size=N)
    s_noise3 = rng.normal(0.0, 1.0, size=N)
    K2 = [
        np.outer(s_noise1, s_noise1) / N,
        np.outer(s_noise3, s_noise3) / N,
        np.zeros((N, N)),
        np.outer(s_sig2, s_sig2) / N,
    ]
    K2 = [0.5 * (K + K.T) for K in K2]

    res1 = integrate_living_clr_continuous(K1, y, horizon=32.0, n_steps=64)
    assert abs(res1["t_elapsed"] - 32.0) < 1e-10
    assert res1["max_budget_err"] < 1e-10
    assert res1["min_amp"] > 0.0
    assert res1["delta_F_within"] > 0.0
    assert res1["weights_simplex"][2] > res1["weights_simplex"][3]

    # Continuous handoff into Environment 2 (NO reset!)
    res2 = integrate_living_clr_continuous(K2, y, x_initial=res1["x_final"], horizon=32.0, n_steps=64)
    assert abs(res2["t_elapsed"] - 32.0) < 1e-10
    assert res2["max_budget_err"] < 1e-10
    assert res2["min_amp"] > 0.0
    assert res2["delta_F_within"] > 0.0
    # Verify exact directional switch: channel 3 rises, channel 2 falls!
    assert res2["weights_simplex"][3] > res1["weights_simplex"][3]
    assert res2["weights_simplex"][2] < res1["weights_simplex"][2]


def test_exact_inference_primitives():
    # Discordant pair test: 20 vs 0 -> tiny p-value; 5 vs 5 -> p > 0.5
    a = np.array([1] * 25 + [0] * 5)
    b = np.array([1] * 5 + [0] * 25)
    r = exact_discordant_pair_pvalue(a, b)
    assert r["n_a_only"] == 20 and r["n_b_only"] == 0
    assert r["p_value"] < 1e-5

    # Bounded-mean KL diff test
    p_pos = bounded_mean_kl_diff_pvalue(np.full(60, 0.5))
    p_zero = bounded_mean_kl_diff_pvalue(np.zeros(60))
    assert p_pos < 1e-3 and p_zero == 1.0

    # Partial conjunction 3-of-4
    assert np.isclose(partial_conjunction_3_of_4([0.001, 0.002, 0.005, 0.80]), 0.01)
    assert partial_conjunction_3_of_4([0.001, 0.002, 0.70, 0.90]) == 1.0

    # Stratified correspondence randomization test: perfect signal -> p == 1/1000
    perfect = ["negative", "positive"] * 30
    strata = np.repeat(np.arange(3), 10)
    rand_res = stratified_transcript_randomization_pvalue(
        perfect, tag="unit_test", strata_per_pair=strata, metric="both_correct", n_perm=999
    )
    assert rand_res["observed"] == 1.0
    assert rand_res["p_value"] <= 0.002

    # Dose audit check (orientation-blind default vs signed post-GPU mode)
    dq = np.tile(np.array([-1.0, 1.0]), 20)
    aud_blind = audit_dose_diagnostics(dq, dq, dq, 1.0, include_signed=False)
    assert aud_blind["straddle_zero_frac"] == 1.0
    assert "sign_both_correct_frac" not in aud_blind
    aud = audit_dose_diagnostics(dq, dq, dq, 1.0, include_signed=True)
    assert aud["sign_both_correct_frac"] == 1.0
    assert aud["sign_both_reversed_frac"] == 0.0


def test_analyze_t1_synthetic_end_to_end():
    from experiments.molecular_3d_reconstructed.speak3d_physics import make_molecule_reassignments
    from experiments.molecular_3d_reconstructed.tare3d_analyze import _evaluate_t1_recipient
    from experiments.molecular_3d_reconstructed.tare3d_gpu import T5_P3_ARMS

    n_pairs = 60  # 12 per cell across 5 cells
    n_mols = 2 * n_pairs
    cell_id = np.repeat(np.arange(5, dtype=np.int32), 12)
    cp_Q = np.full(n_mols, 0.45, dtype=np.float64)
    s_nb = np.tile(np.array([-1.0, 1.0], dtype=np.float64), n_pairs)

    neg_txt = " on the same side of the ring."
    pos_txt = " on opposite sides of the ring."

    def _mk_arm(texts):
        return {
            "texts": list(texts),
            "token_ids": [[1 if t == neg_txt else 2] for t in texts],
            "tok0_ids": [1 if t == neg_txt else 2 for t in texts],
            "tok0_margins": [3.0] * len(texts),
            "stats": {"mean_field_norm": 1.0},
            "meta": {"clip_frac": 0.0},
        }

    perfect_t = [neg_txt if i % 2 == 0 else pos_txt for i in range(n_mols)]
    swap_t = [pos_txt if i % 2 == 0 else neg_txt for i in range(n_mols)]
    const_t = [pos_txt] * n_mols

    # Exact deterministic reassignments matching make_molecule_reassignments!
    idx_base = np.arange(n_mols, dtype=np.float64)
    r_perms = make_molecule_reassignments(idx_base, tag="m3d26_ring", n_replicates=4, cell_ids_per_pair=cell_id)
    arms = {
        "unpatched": _mk_arm([pos_txt]),
        "tare_only_dyn": _mk_arm([pos_txt]),
        "tare_only_const": _mk_arm([pos_txt]),
        "hist_untared": _mk_arm(const_t),
        "amp_matched_untared": _mk_arm(const_t),
        "tared_live": _mk_arm(perfect_t),
        "tared_swap": _mk_arm(swap_t),
        "untared_sign_only": _mk_arm(const_t),
        "tared_sign_only": _mk_arm(perfect_t),
        "tared_local_plane": _mk_arm(perfect_t),
        "tared_mag_shuf": _mk_arm(perfect_t),
        "tared_metric_ratio": _mk_arm(const_t),
        "tared_blind_2d": _mk_arm(const_t),
        **{f"tared_reassign_{k}": _mk_arm([perfect_t[int(j)] for j in r_perms[k]]) for k in range(4)},
    }
    b1 = {
        "prompt_id": "ring_open_1",
        "lead_in": "Here, the two substituents on the ring lie",
        "alpha": 0.75,
        "t_dyn": -0.734375,
        "D_dyn": 1.265625,
        "t_const": -0.859375,
        "D_common_2x3": 1.140625,
        "arms": arms,
        "routing_2x3": {c: _mk_arm(perfect_t if c in ("DD", "CC") else const_t) for c in ("D0", "DD", "DC", "C0", "CD", "CC")},
        "perturbations": {f"delta_{d:+.4f}": _mk_arm(perfect_t) for d in (-0.125, -0.0625, 0.0625, 0.125)},
        "attenuation": {
            s: {f"eps_{e:.2f}": _mk_arm(perfect_t if s == "nb_live" else const_t) for e in (0.01, 0.05, 0.10, 0.25)}
            for s in ("nb_live", "metric_ratio", "blind_2d", "reassign_0")
        },
        "t5_phase3": {a: _mk_arm(perfect_t) for a in T5_P3_ARMS},
    }
    res = _evaluate_t1_recipient("qwen", b1, cell_id, cp_Q, s_nb)
    assert res["hygiene_ok"] is True
    assert res["p_recipient"] < 0.005
    assert res["randomization"]["gpu_vs_cpu_check"]["exact_text_match_frac"] == 1.0
    assert res["randomization"]["gpu_vs_cpu_check"]["exact_tid_match_frac"] == 1.0
    assert res["worst_perturbation_bc"] == 1.0

    # Verify P1-1: a SINGLE token-ID mismatch in reassignment forces hygiene_ok=False and p_recipient=1.0!
    b1_bad = {**b1, "arms": {**arms, "tared_reassign_0": {**arms["tared_reassign_0"], "token_ids": [[999]] + arms["tared_reassign_0"]["token_ids"][1:]}}}
    res_bad = _evaluate_t1_recipient("qwen", b1_bad, cell_id, cp_Q, s_nb)
    assert res_bad["hygiene"]["gpu_cpu_reassign_exact_100"] is False
    assert res_bad["hygiene_ok"] is False
    assert res_bad["p_recipient"] == 1.0


def test_analyze_chiral_locked_rep2_and_t4_and_mse_win():
    from experiments.molecular_3d_reconstructed.speak3d_physics import make_molecule_reassignments
    from experiments.molecular_3d_reconstructed.tare3d_analyze import (
        _evaluate_qwen_chiral_locked,
        _evaluate_t4_descriptive,
    )
    from experiments.molecular_3d_reconstructed.tare3d_gpu import T5_P2_ARMS
    from experiments.molecular_3d_reconstructed.tare3d_physics import exact_paired_mse_win_pvalue

    # 1. Exact componentwise paired MSE win test (P1-2)
    mse_live = np.full(60, 0.20)
    mse_ctrl = np.full(60, 0.50)
    wr = exact_paired_mse_win_pvalue(mse_live, mse_ctrl)
    assert wr["n_live_win"] == 60 and wr["n_ctrl_win"] == 0 and wr["p_value"] < 1e-10
    wr_bad = exact_paired_mse_win_pvalue(mse_ctrl, mse_live)
    assert wr_bad["p_value"] == 1.0

    # 2. Chiral locked + rep2 integration test (resolves P0 KeyError on tared_chiral_live + P2-2 text/tid agreement!)
    n_pairs = 60
    n_mols = 2 * n_pairs
    s_ch = np.tile(np.array([-1.0, 1.0], dtype=np.float64), n_pairs)
    e3_d = np.zeros(n_mols, dtype=np.float64)
    neg_txt = " counterclockwise."
    pos_txt = " clockwise."

    def _mk(texts):
        return {
            "texts": list(texts),
            "token_ids": [[11 if t == neg_txt else 22] for t in texts],
            "tok0_ids": [11 if t == neg_txt else 22 for t in texts],
            "tok0_margins": [2.5] * len(texts),
            "stats": {"mean_field_norm": 1.0},
            "meta": {"clip_frac": 0.0},
        }

    perfect_t = [neg_txt if i % 2 == 0 else pos_txt for i in range(n_mols)]
    swap_t = [pos_txt if i % 2 == 0 else neg_txt for i in range(n_mols)]
    const_t = [pos_txt] * n_mols
    idx_base = np.arange(n_mols, dtype=np.float64)
    r_perms = make_molecule_reassignments(idx_base, tag="m3d26_chiral", n_replicates=4, cell_ids_per_pair=None)

    b3 = {
        "prompt_id": "chiral_open_3",
        "lead_in": "With group 4 in the back, the path 1 -> 2 -> 3 rotates",
        "alpha": 1.25,
        "t_dyn": -1.109375,
        "D_dyn": 0.890625,
        "arms": {
            "unpatched": _mk([pos_txt]),
            "tare_only_dyn": _mk([pos_txt]),
            "hist_untared": _mk(const_t),
            "amp_matched_untared": _mk(const_t),
            "tared_live": _mk(perfect_t),
            "tared_swap": _mk(swap_t),
            "untared_sign_only": _mk(const_t),
            "tared_sign_only": _mk(perfect_t),
            "tared_mag_shuf": _mk(perfect_t),
            "tared_e3_mirror_blind": _mk(const_t),
            "tared_blind_2d": _mk(const_t),
            **{f"tared_reassign_{k}": _mk([perfect_t[int(j)] for j in r_perms[k]]) for k in range(4)},
        },
        "mirror_arms": {
            "tared_chiral_live": _mk(perfect_t),
            "tared_e3_mirror_blind": _mk(const_t),
            "tared_blind_2d": _mk(const_t),
        },
        "rep2_arms": {
            "tared_chiral_live": _mk(perfect_t),
            "tared_e3_mirror_blind": _mk(const_t),
        },
        "perturbations": {
            src: {f"delta_{d:+.4f}": _mk(perfect_t if src == "chiral_live" else const_t) for d in (-0.125, -0.0625, 0.0625, 0.125)}
            for src in ("chiral_live", "e3_mirror_blind")
        },
        "attenuation": {
            src: {f"eps_{e:.2f}": _mk(perfect_t if src == "chiral_live" else const_t) for e in (0.01, 0.05, 0.10, 0.25)}
            for src in ("chiral_live", "e3_mirror_blind", "reassign_0")
        },
        "t5_phase2": {a: _mk(perfect_t) for a in T5_P2_ARMS},
    }
    doses_mock = {
        "chiral_ind__chiral_live": s_ch,
        "chiral_rep2__chiral_live": s_ch,
        "chiral_ind__e3_mirror_blind": e3_d,
        "chiral_rep2__e3_mirror_blind": e3_d,
    }
    ch_res = _evaluate_qwen_chiral_locked(b3, s_ch, doses_mock)
    assert ch_res["blind_mirror_identity_exact_100"] is True
    assert ch_res["rep2_replication"]["tared_chiral_live"]["seed1_key"] == "tared_live"
    assert ch_res["rep2_replication"]["tared_chiral_live"]["mol_text_agreement_frac"] == 1.0
    assert ch_res["rep2_replication"]["tared_chiral_live"]["mol_tid_agreement_frac"] == 1.0
    assert ch_res["rep2_replication"]["tared_e3_mirror_blind"]["mol_tid_agreement_frac"] == 1.0

    # 3. T4 mutually-exclusive contingency partition sums to exact 1.0 (P2-3)
    rng = np.random.default_rng(123)
    y_c = np.tile(np.array([-1.0, 1.0]), 30)
    t4_meta = {"slots": ["s1", "s2"], "depths": {"cut14": {"cut": 14, "depth_frac": 0.5}}}
    raw_fc = {
        "t4_cut14_away__unpatched__full_mean": np.zeros((1, 4)),
        "t4_cut14_toward__unpatched__full_mean": np.zeros((1, 4)),
    }
    for arm in ("chiral_live", "e3_mirror_blind", "blind_2d"):
        raw_fc[f"t4_cut14_away__{arm}__full_mean"] = rng.normal(0.0, 0.2, size=(60, 4))
        raw_fc[f"t4_cut14_toward__{arm}__full_mean"] = rng.normal(0.0, 0.2, size=(60, 4))
    t4_res = _evaluate_t4_descriptive(raw_fc, t4_meta, y_c, delta=0.05)
    assert abs(t4_res["cut14"]["arms"]["chiral_live"]["contingency_mutually_exclusive"]["partition_sum"] - 1.0) <= 1e-12

