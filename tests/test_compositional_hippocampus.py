"""
Unit & Mechanistic Verification Tests for `ZN-H4` Compositional Multi-Fact &
Long-Horizon Living External Hippocampus (`zero_nn/compositional_hippocampus.py`).
"""

from __future__ import annotations

import numpy as np

from experiments.zn_h2_multibranch_steering.exp_zn_h2_multibranch_steering import (
    COUNTRY_COHORT,
    LivingEntityAttributeHankelCore,
)
from experiments.zn_h4_compositional_hippocampus.exp_zn_h4_compositional_hippocampus import (
    COMPOSITIONAL_SCENARIOS,
    FIXED_PRECHANGE_DISTRACTOR,
    _find_train_only_full_swap_peer,
    _select_causal_competitor,
    validate_compositional_scenarios,
)
from zero_nn.compositional_hippocampus import (
    CompositionalControllerSuite,
    CompositionalHippocampusConfig,
    apply_multi_relation_weights_to_donor_vector,
    generate_compositional_four_phase_stream,
)


def test_zn_h4_scenarios_strictly_distinct_and_100pct_ood() -> None:
    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    info = validate_compositional_scenarios(core)
    assert info["n_distinct_test_countries"] == 8
    assert info["n_shifted_compositional_states"] == 24
    assert info["n_ood_shifted_compositional_states"] == 24
    assert info["train_pair_overlap_count"] == 0
    assert len({sc["entity"] for sc in COMPOSITIONAL_SCENARIOS}) == 8


def test_zn_h4_global_buffer_eviction_vs_indefinite_clr_silent_hold() -> None:
    """
    After Attribute A shifts to val=1 and then goes SILENT for 24 ticks while
    Attribute B receives updates, `global_win11_majority` evicts Attribute A
    completely (falling back to static prior val=0), whereas `living_clr` holds
    Attribute A locked at val=1 with zero drift!
    """
    cfg = CompositionalHippocampusConfig()
    suite = CompositionalControllerSuite(
        rel_n_candidates={"language": 12, "currency": 12},
        rel_init_idx={"language": 0, "currency": 0},
        cfg=cfg,
    )
    # Shift language to 1 for 16 ticks
    for _ in range(16):
        w = suite.step("language", 1)
    assert int(np.argmax(w["living_clr"]["language"])) == 1
    assert int(np.argmax(w["global_win11_majority"]["language"])) == 1

    # Now drive currency to 2 for 24 ticks while language is completely SILENT!
    for _ in range(24):
        w = suite.step("currency", 2)

    # Global 11-tick buffer ran out of memory and forgot language=1 (reverted to init=0)!
    assert int(np.argmax(w["global_win11_majority"]["language"])) == 0
    assert int(np.argmax(w["global_win11_majority"]["currency"])) == 2

    # Living CLR holds BOTH language=1 AND currency=2 simultaneously!
    assert int(np.argmax(w["living_clr"]["language"])) == 1
    assert int(np.argmax(w["living_clr"]["currency"])) == 2
    assert float(w["living_clr"]["language"][1]) > 0.99
    assert float(w["living_clr"]["currency"][2]) > 0.99


def test_zn_h4_3tick_burst_immunity_vs_per_attr_win5_and_argmax_ema() -> None:
    """
    Against a 3-tick coherent false-rumor burst (after 14 ticks of clean phase lock),
    `per_attr_win5_majority`, `argmax_ema`, and `direct_overwrite` ALL flip to the
    false rumor, while `living_clr` holds the true crystallized state!
    """
    cfg = CompositionalHippocampusConfig()
    suite = CompositionalControllerSuite(
        rel_n_candidates={"language": 12, "currency": 12},
        rel_init_idx={"language": 0, "currency": 0},
        cfg=cfg,
    )
    # Establish clean crystal on language=1
    for _ in range(14):
        suite.step("language", 1)
    # 3-tick coherent false-rumor burst on distractor=5
    for _ in range(3):
        w = suite.step("language", 5)

    assert int(np.argmax(w["living_clr"]["language"])) == 1
    assert int(np.argmax(w["per_attr_win5_majority"]["language"])) == 5
    assert int(np.argmax(w["argmax_ema"]["language"])) == 5
    assert int(np.argmax(w["direct_overwrite"]["language"])) == 5


def test_zn_h4_early_reversal_agility_vs_per_attr_win11() -> None:
    """
    At tick +5 (6th observation) of a clean sustained reversal `1 -> 2`,
    `living_clr` has already flipped to `2`, whereas `per_attr_win11_majority`
    is still trapped on `1` (needs 6/11 vs incumbent tie -> takes 6 ticks to tie
    or 7 to beat incumbent? Wait: 6 > 5 beats incumbent at 6th tick, while with
    1 ambient noise tick in the first 6 ticks `5 vs 5` keeps incumbent `1`!).
    """
    cfg = CompositionalHippocampusConfig()
    suite = CompositionalControllerSuite(
        rel_n_candidates={"language": 12, "currency": 12},
        rel_init_idx={"language": 0, "currency": 0},
        cfg=cfg,
    )
    for _ in range(15):
        suite.step("language", 1)
    # 6 ticks of reversal to 2 with 1 ambient noise tick (val=7) on tick 3:
    # window of 11 holds five `1`s, five `2`s, one `7` -> incumbent tie keeps `1` in win11!
    for obs in (2, 2, 7, 2, 2, 2):
        w = suite.step("language", obs)
    assert int(np.argmax(w["living_clr"]["language"])) == 2
    assert int(np.argmax(w["per_attr_win11_majority"]["language"])) == 1


def test_zn_h4_multi_relation_born_projection_and_zero_anchor_drift() -> None:
    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    anchors_before = core.Z_all[core.train_idx].copy()
    ei = core.name_to_idx["Portugal"]
    w_orig = core.W_bonds[ei].copy()

    rel_feats = {}
    rel_w = {}
    for rel in ("language", "currency"):
        train_vals = sorted(set(str(core.entities[i][rel]).strip().lower() for i in core.train_idx))
        rel_feats[rel] = [core.feature_index[(rel, v)] for v in train_vals]
        rw = np.zeros(len(train_vals), dtype=np.float64)
        rw[0] = 1.0
        rel_w[rel] = rw

    z = apply_multi_relation_weights_to_donor_vector(w_orig, rel_feats, rel_w, core.Vr_basis)
    assert abs(float(np.linalg.norm(z)) - 1.0) <= 1e-12
    assert float(np.max(np.linalg.norm(core.Z_all[core.train_idx] - anchors_before, axis=1))) == 0.0
    # Verify stream generator determinism & 9 checkpoints
    rng = np.random.default_rng(7)
    st = generate_compositional_four_phase_stream(
        rel_n_candidates={"language": 10, "currency": 10},
        phase_states=[
            {"language": 0, "currency": 0},
            {"language": 1, "currency": 0},
            {"language": 1, "currency": 2},
            {"language": 3, "currency": 2},
        ],
        active_rel_schedule=("language", "currency", "language"),
        rng=rng,
    )
    assert st["total_len"] == 96
    assert len(st["checkpoints"]) == 9
    assert st["checkpoints"][-1]["silent_ticks_elapsed"] == 23


def test_zn_h4_causal_competitor_zero_future_lookahead_and_train_only_peer() -> None:
    """
    Regression test for R1 P1-1 & P2-1:
      - Phase 2 untouched silent relation MUST NOT inspect Phase 3/4 future values
        (returns FIXED_PRECHANGE_DISTRACTOR regardless of future trajectory).
      - Phase 4 reversal MUST compare against Phase 3's most recent distinct value
        (not obsolete Phase 1 value!).
      - Burst endpoints MUST preserve the actual active rumor competitor.
      - `_find_train_only_full_swap_peer` MUST strictly return a `train_idx` entity.
    """
    phases_a = (
        {"language": "Portuguese", "currency": "euro"},
        {"language": "Spanish", "currency": "euro"},
        {"language": "Spanish", "currency": "yen"},
        {"language": "Portuguese", "currency": "yen"},
    )
    phases_b = (
        {"language": "Portuguese", "currency": "euro"},
        {"language": "Spanish", "currency": "euro"},
        {"language": "Spanish", "currency": "dollar"},
        {"language": "French", "currency": "dollar"},
    )
    # Phase 2 silent currency has no prior change -> identical fixed distractor despite different futures!
    c2_a = _select_causal_competitor(phases_a, 2, "currency", "euro", "language", None)
    c2_b = _select_causal_competitor(phases_b, 2, "currency", "euro", "language", None)
    assert c2_a == FIXED_PRECHANGE_DISTRACTOR["currency"]
    assert c2_b == FIXED_PRECHANGE_DISTRACTOR["currency"]

    # Phase 4 language reversion (Portuguese) MUST compare against Phase 3 ("spanish"), not Phase 1!
    c4_a = _select_causal_competitor(phases_a, 4, "language", "portuguese", "language", None)
    assert c4_a == "spanish"
    # Phase 4 language shift (French) MUST compare against Phase 3 ("spanish"), NOT Phase 1 ("portuguese")!
    c4_b = _select_causal_competitor(phases_b, 4, "language", "french", "language", None)
    assert c4_b == "spanish"
    # Burst endpoint preserves active rumor competitor
    c_burst = _select_causal_competitor(phases_a, 4, "language", "portuguese", "language", "greek")
    assert c_burst == "greek"

    # Train-only peer lookup strictly returns entities inside train_idx
    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    train_set = set(int(i) for i in core.train_idx)
    for sc in COMPOSITIONAL_SCENARIOS:
        for p_idx in range(1, 4):
            act = sc["active_schedule"][p_idx - 1]
            want = str(sc["phases"][p_idx][act]).strip().lower()
            peer = _find_train_only_full_swap_peer(core, act, want)
            assert peer in train_set
            assert str(core.entities[peer][act]).strip().lower() == want
