"""Unit tests for M3D-26 (tare3d01) Commit-1a prompt inventory, centered clipping, tare calibration, and T4 selection."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.molecular_3d_reconstructed.tare3d_engine import (
    TARE_CLIP_U,
    TARE_GRID_U,
    TARE_STAGGER_GRID_U,
    TARE_VALID_PROBE_OFFSETS,
    analyze_tare_grid,
    compute_centered_doses,
    count_adjacent_reversals,
    get_duplicate_audit_source_indices,
    get_tare_permutation_indices,
    select_t4_depth,
    validate_tare_center,
)
from experiments.molecular_3d_reconstructed.speak3d_parser import parse_domain_output
from experiments.molecular_3d_reconstructed.tare3d_prompts import (
    CHIRAL_T3_PROMPTS,
    RING_T2_PROMPTS,
    build_tare3d_inventory,
    verify_tare3d_prompt_inventory,
)


def test_new_prompts_parse_cleanly_with_locked_parser():
    for p in RING_T2_PROMPTS:
        for neg_c in (" on the same side of the ring.", " toward the same face of the ring."):
            pr = parse_domain_output("ring", p["lead_in"], neg_c, require_geometric=True)
            assert pr.label == "negative" and pr.is_geometric, f"{p['id']} + {neg_c!r} -> {pr}"
        for pos_c in (" on opposite sides of the ring.", " toward opposite faces of the ring."):
            pr = parse_domain_output("ring", p["lead_in"], pos_c, require_geometric=True)
            assert pr.label == "positive" and pr.is_geometric, f"{p['id']} + {pos_c!r} -> {pr}"

    for p in CHIRAL_T3_PROMPTS:
        for neg_c in (" counterclockwise.", " to the left."):
            pr = parse_domain_output("chiral", p["lead_in"], neg_c, require_geometric=True)
            assert pr.label == "negative" and pr.is_geometric, f"{p['id']} + {neg_c!r} -> {pr}"
        for pos_c in (" clockwise.", " to the right."):
            pr = parse_domain_output("chiral", p["lead_in"], pos_c, require_geometric=True)
            assert pr.label == "positive" and pr.is_geometric, f"{p['id']} + {pos_c!r} -> {pr}"


def test_prompt_inventory_zero_leakage_and_uniqueness():
    counts = verify_tare3d_prompt_inventory()
    assert counts["n_ring_t2_prompts"] == 4
    assert counts["n_chiral_t3_prompts"] == 4
    assert counts["n_t4_locked_slots"] == 6
    inv = build_tare3d_inventory()
    assert len(inv["ring"]["t2_prompts"]) == 4
    assert len(inv["chiral"]["t3_prompts"]) == 4
    assert inv["t4_depth_grid"]["qwen"] == [14, 18, 21]
    assert inv["t4_depth_grid"]["olmo2"] == [16, 20, 24]
    assert len({p["id"] for p in RING_T2_PROMPTS}) == 4
    assert len({p["id"] for p in CHIRAL_T3_PROMPTS}) == 4


def test_centered_clipping_bounds_oddness_and_swap():
    rng = np.random.default_rng(7)
    s = rng.normal(0.0, 1.5, size=200)
    t = -0.75
    alpha = 1.25
    res = compute_centered_doses(s, alpha=alpha, t=t)
    res_neg = compute_centered_doses(-s, alpha=alpha, t=t)

    assert np.isclose(res["D_budget"], TARE_CLIP_U - abs(t))
    assert float(np.max(np.abs(res["u_tared"]))) <= TARE_CLIP_U + 1e-12
    assert float(np.max(np.abs((res["u_tared"] + res_neg["u_tared"]) - 2.0 * t))) <= 1e-12
    assert float(np.max(np.abs(res["u_swap"] - res_neg["u_tared"]))) <= 1e-12
    # Verify exact blind invariance: identical s gives identical u_tared
    res2 = compute_centered_doses(s.copy(), alpha=alpha, t=t)
    assert np.array_equal(res["u_tared"], res2["u_tared"])


def test_tare_grid_narrow_nonmonotone_overlap_and_remote_unparsed_tail_passes():
    """Simulate Qwen M3D-25 ring_open_1 behavior: narrow non-monotone overlap near -0.75 + remote unparsed tail at +1.25."""
    verdicts = []
    for u in TARE_GRID_U:
        if u < -0.8125:
            verdicts.append("negative")
        elif u <= -0.6875:
            # Alternating reversals inside [-0.8125, -0.6875] (width = 0.125 <= 0.375)
            k = int(round((u + 0.8125) * 32))
            verdicts.append("positive" if (k % 2 == 0) else "negative")
        elif u >= 1.25:
            # Remote unparsed tail beyond t + 0.50 (like Qwen +1.25 "in opposite planes")
            verdicts.append("none")
        else:
            verdicts.append("positive")

    dup_src, _ = get_duplicate_audit_source_indices(len(TARE_GRID_U))
    dup_v = [verdicts[int(i)] for i in dup_src]
    out = analyze_tare_grid(
        TARE_GRID_U, verdicts,
        perm_verdicts=list(verdicts),
        dup_source_indices=dup_src.tolist(),
        dup_verdicts=dup_v,
    )
    assert out["primary_passed"] is True
    assert out["n_reversals"] >= 1
    assert out["transition_overlap"] > 0.0
    assert abs(out["t_candidate"] - (-0.75)) <= 0.03125
    assert len(out["remote_pos_tail_unparsed"]) > 0

    # Staggered validation around frozen t_candidate (also with remote unparsed tail >= 1.25)
    t_c = float(out["t_candidate"])
    stag_v = []
    for u in TARE_STAGGER_GRID_U:
        if u < t_c:
            stag_v.append("negative")
        elif u >= 1.25:
            stag_v.append("none")
        else:
            stag_v.append("positive")
    probe_u = [t_c + off for off in TARE_VALID_PROBE_OFFSETS]
    probe_v = ["negative", "negative", "positive", "positive"]
    val = validate_tare_center(t_c, TARE_STAGGER_GRID_U, stag_v, probe_u, probe_v)
    assert val["validation_passed"] is True
    assert val["t_frozen"] == t_c
    assert np.isclose(val["D_t"], TARE_CLIP_U - abs(t_c))


def test_tare_grid_rejects_wide_overlap_dirty_flank_and_flipped_polarity():
    # 1. Wide overlap (L - R > 0.375) must FAIL
    v_wide = ["negative" if u <= -0.25 else "positive" for u in TARE_GRID_U]
    # Inject positive point at -0.75 so L = -0.25, R = -0.75 -> width = 0.50 > 0.375
    idx_m75 = int(np.argmin(np.abs(TARE_GRID_U - (-0.75))))
    v_wide[idx_m75] = "positive"
    out_wide = analyze_tare_grid(TARE_GRID_U, v_wide)
    assert out_wide["primary_passed"] is False
    assert any("transition_too_wide" in r for r in out_wide["failure_reasons"])

    # 2. Reversed polarity (positive on left, negative on right) must FAIL without flipping atlas!
    v_flip = ["positive" if u < 0.0 else "negative" for u in TARE_GRID_U]
    out_flip = analyze_tare_grid(TARE_GRID_U, v_flip)
    assert out_flip["primary_passed"] is False

    # 3. Missing polarity must FAIL
    v_const = ["positive"] * len(TARE_GRID_U)
    out_const = analyze_tare_grid(TARE_GRID_U, v_const)
    assert out_const["primary_passed"] is False
    assert "missing_polarity" in out_const["failure_reasons"]

    # 4. Out-of-bounds center |t| > 1.5 must FAIL
    v_edge = ["negative" if u <= -1.75 else "positive" for u in TARE_GRID_U]
    out_edge = analyze_tare_grid(TARE_GRID_U, v_edge)
    assert out_edge["primary_passed"] is False
    assert any("center_out_of_bounds" in r for r in out_edge["failure_reasons"])

    # 5. Row-permutation flank instability must FAIL
    v_clean = ["negative" if u < 0.0 else "positive" for u in TARE_GRID_U]
    v_perm_bad = list(v_clean)
    idx_p25 = int(np.argmin(np.abs(TARE_GRID_U - 0.25)))
    v_perm_bad[idx_p25] = "none"
    out_perm = analyze_tare_grid(TARE_GRID_U, v_clean, perm_verdicts=v_perm_bad)
    assert out_perm["primary_passed"] is False
    assert any("perm_flank_unstable" in r for r in out_perm["failure_reasons"])


def test_tare_validation_rejects_contradiction_and_does_not_recenter():
    t_c = -0.50
    stag_v = ["negative" if u < t_c else "positive" for u in TARE_STAGGER_GRID_U]
    # Inject a contradictory negative verdict inside positive flank at t_c + 0.3125
    idx_bad = int(np.argmin(np.abs(TARE_STAGGER_GRID_U - (t_c + 0.3125))))
    stag_v[idx_bad] = "negative"
    probe_u = [t_c + off for off in TARE_VALID_PROBE_OFFSETS]
    probe_v = ["negative", "negative", "positive", "positive"]
    val = validate_tare_center(t_c, TARE_STAGGER_GRID_U, stag_v, probe_u, probe_v)
    assert val["validation_passed"] is False
    assert val["t_frozen"] is None


def test_t4_depth_selection_picks_shallowest_qualifying():
    depths = [
        {"cut": 14, "depth_frac": 14 / 28, "n_bilateral_pass": 2, "n_slots": 6},
        {"cut": 18, "depth_frac": 18 / 28, "n_bilateral_pass": 4, "n_slots": 6},
        {"cut": 21, "depth_frac": 21 / 28, "n_bilateral_pass": 6, "n_slots": 6},
    ]
    sel = select_t4_depth(depths)
    assert sel["qualified"] is True
    assert sel["selected_cut"] == 18

    depths_none = [
        {"cut": 14, "depth_frac": 14 / 28, "n_bilateral_pass": 1, "n_slots": 6},
        {"cut": 18, "depth_frac": 18 / 28, "n_bilateral_pass": 3, "n_slots": 6},
        {"cut": 21, "depth_frac": 21 / 28, "n_bilateral_pass": 0, "n_slots": 6},
    ]
    sel_none = select_t4_depth(depths_none)
    assert sel_none["qualified"] is False
    assert sel_none["selected_cut"] is None


def test_permutation_and_duplicate_helpers_deterministic():
    p1 = get_tare_permutation_indices()
    p2 = get_tare_permutation_indices()
    assert np.array_equal(p1, p2)
    assert sorted(p1.tolist()) == list(range(len(TARE_GRID_U)))
    src, n_pad = get_duplicate_audit_source_indices()
    assert n_pad == 51
    assert len(src) == 51
    assert int(np.max(src)) < 120
    assert count_adjacent_reversals([0.0, 1.0, 2.0, 3.0], ["negative", "positive", "negative", "positive"]) == 1
