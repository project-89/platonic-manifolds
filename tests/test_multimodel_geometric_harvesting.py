"""Unit tests for zero_nn.multimodel_geometric_harvesting (EXP-NEXT-15 / zero_nn v0.10.0)."""

import numpy as np

from zero_nn import (
    discover_prose_gauge_operators,
    harvest_multimodel_geometric_bundle,
    rollout_prose_subspace_fold,
    score_donor_sector_coherence,
    select_multimodel_precision_fisher_schedule,
)


def _s3_apply(s, m):
    a, b, c = s
    return [(b, a, c), (a, c, b), (c, b, a), (c, a, b)][m]


def test_single_pass_coherence_defeats_constant_collapse_and_confident_noise():
    rng = np.random.default_rng(1501)
    states = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]

    # Sector 0: clean exact S_3 group; Sector 1: noisy 60% errors; Sector 2: constant collapse A->A!
    clean_tr, noisy_tr, const_tr = [], [], []
    p2_clean, p2_noisy = [], []
    loops_clean, loops_noisy = [], []

    for _ in range(180):
        s0 = states[int(rng.integers(0, 6))]
        m1 = int(rng.integers(0, 4))
        s1 = _s3_apply(s0, m1)
        m2 = int(rng.integers(0, 4))
        s2 = _s3_apply(s1, m2)
        clean_tr.append((0, m1, s0, s1))
        clean_tr.append((0, m2, s1, s2))
        p2_clean.append((0, m1, m2, s0, s2))
        if m1 < 3:
            # Clean involution closed loop m1, m1 returns to s0
            loops_clean.append((0, [m1, m1], s0))

        # Noisy donor on sector 1 (60% errors)
        s1_n = states[int(rng.integers(0, 6))] if rng.random() < 0.60 else s1
        s2_n = states[int(rng.integers(0, 6))] if rng.random() < 0.60 else s2
        noisy_tr.append((1, m1, s0, s1_n))
        noisy_tr.append((1, m2, s1_n, s2_n))
        p2_noisy.append((1, m1, m2, s0, s2_n))
        if s2_n == s0:
            # Empirical verifier-free closed loop detected in the noisy trajectory itself!
            loops_noisy.append((1, [m1, m2], s0))

        # Constant-collapse donor on sector 2 (always outputs (0,1,2)!)
        const_tr.append((2, m1, (0, 1, 2), (0, 1, 2)))
        const_tr.append((2, m2, (0, 1, 2), (0, 1, 2)))

    sc = score_donor_sector_coherence(
        clean_tr + noisy_tr + const_tr,
        n_sectors=3,
        n_moves=4,
        expected_steps_by_sector=[360, 360, 360],
        paths_2step=p2_clean + p2_noisy,
        closed_loops=loops_clean + loops_noisy,
        fiber_dim=16,
        seed=1501,
    )
    assert sc["all_monotone_legal"]
    assert sc["max_orth_err"] < 1e-13
    # Clean sector must score near 1.0 and dominate BOTH noisy and constant-collapse sectors!
    assert sc["sector_coherence_scores"][0] > 0.90
    assert sc["sector_coherence_scores"][1] < 0.45
    assert sc["sector_coherence_scores"][2] == 0.0  # constant collapse caught cleanly!
    assert sc["sector_details"][0]["mean_loop_holonomy_err"] < 0.05
    assert sc["sector_details"][1]["mean_loop_holonomy_err"] > 0.30
    assert sc["sector_details"][0]["loop_closure_score"] > 0.97
    assert sc["sector_details"][1]["loop_closure_score"] < 0.85


def test_multimodel_harvesting_picks_best_donor_per_sector_and_beats_each_single_donor():
    rng = np.random.default_rng(1502)
    states = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]

    # Donor A is clean on sector 0, broken (65% error) on sector 1
    # Donor B is broken (65% error) on sector 0, clean on sector 1
    tr_A, tr_B = [], []
    for _ in range(240):
        for s in (0, 1):
            st = states[int(rng.integers(0, 6))]
            m = int(rng.integers(0, 4))
            nxt_true = _s3_apply(st, m)
            if s == 0:
                tr_A.append((0, m, st, nxt_true))
                tr_B.append((0, m, st, states[int(rng.integers(0, 6))] if rng.random() < 0.65 else nxt_true))
            else:
                tr_A.append((1, m, st, states[int(rng.integers(0, 6))] if rng.random() < 0.65 else nxt_true))
                tr_B.append((1, m, st, nxt_true))

    harv = harvest_multimodel_geometric_bundle(
        {"donor_A": tr_A, "donor_B": tr_B},
        n_sectors=2,
        n_moves=4,
        expected_steps_by_sector=[240, 240],
        fiber_dim=16,
        cc_steps=60,
        seed=1502,
    )
    assert harv["winner_per_sector"] == {0: "donor_A", 1: "donor_B"}
    assert harv["winner_is_unique"][0] and harv["winner_is_unique"][1]
    assert harv["max_orth_err"] < 1e-13
    assert harv["all_monotone_legal"]

    # Verify harvested winner_bundle achieves 100% 5-step accuracy on BOTH sectors!
    wb = harv["winner_bundle"]
    for s in (0, 1):
        Z_f = wb["sector_fibers"][s]["Z_fiber"]
        s2i = wb["sector_fibers"][s]["state_to_idx"]
        R_s = wb["bank"]["R_sectors"][s]
        for _ in range(30):
            cur = states[int(rng.integers(0, 6))]
            z = Z_f[s2i[cur]].copy()
            for _step in range(5):
                m = int(rng.integers(0, 4))
                cur = _s3_apply(cur, m)
                z = z @ R_s[m]
            assert int(np.argmax(Z_f @ z)) == s2i[cur]


def test_zero_backprop_prose_filler_vs_operator_discovery_and_deep_rollout():
    rng = np.random.default_rng(1503)
    states = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    op_phrases = [
        ("swap first and second slots", 0),
        ("swap second and third slots", 1),
        ("swap first and third slots", 2),
        ("cycle shift forward around ring", 3),
    ]
    test_paraphrases = [
        ("exchange first with second position", 0),
        ("exchange second with third position", 1),
        ("exchange first with third position", 2),
        ("rotate cycle forward around ring", 3),
    ]
    filler_phrases = [
        "the gentle wind drifted across the quiet courtyard",
        "an old brass clock chimed softly down the hall",
        "silver rain tapped steadily against the tall window",
        "warm lantern light flickered along the stone wall",
        "distant footsteps echoed faintly near the garden gate",
        "pale clouds moved slowly over the northern ridge",
        "a small sparrow rested briefly on the wooden bench",
        "the evening breeze carried pine scent through the arch",
    ]

    # Pure bag-of-words hashed random-projection embedder (zero neural nets!)
    vocab_rng = np.random.default_rng(15030)
    word_vecs = {}

    def embed_prose(txt: str) -> np.ndarray:
        acc = np.zeros(48, dtype=np.float64)
        for tok in txt.lower().split():
            if tok not in word_vecs:
                word_vecs[tok] = vocab_rng.standard_normal(48)
            acc += word_vecs[tok]
        return acc / max(float(np.linalg.norm(acc)), 1e-12)

    # 90% noisy prose fillers + 10% true S_3 prose actions (zero clause-type labels!)
    stream = []
    cur = states[0]
    for _ in range(1800):
        if rng.random() < 0.90:
            txt = filler_phrases[int(rng.integers(0, len(filler_phrases)))]
            nxt = states[int(rng.integers(0, 6))] if rng.random() < 0.03 else cur
        else:
            txt, m = op_phrases[int(rng.integers(0, 4))]
            nxt = _s3_apply(cur, m)
        stream.append((txt, cur, nxt))
        cur = nxt

    pm = discover_prose_gauge_operators(
        stream, states, embed_prose, n_clusters=12, fiber_dim=16, cc_steps=60, seed=1503
    )
    assert len(pm["operator_cluster_ids"]) == 4
    assert pm["max_orth_err"] < 1e-13

    # Test unseen paraphrased stories of length T=256 with 95% fillers!
    b_radar = rng.standard_normal(8)
    b_radar /= np.linalg.norm(b_radar)
    Z_f = pm["stream_discovery"]["fiber"]["Z_fiber"]
    s2i = pm["stream_discovery"]["fiber"]["state_to_idx"]
    hits = 0
    for _ in range(30):
        st0 = states[int(rng.integers(0, 6))]
        gt = st0
        pos = set(int(x) for x in rng.choice(256, size=10, replace=False))
        story = []
        for t in range(256):
            if t in pos:
                txt, m = test_paraphrases[int(rng.integers(0, 4))]
                gt = _s3_apply(gt, m)
            else:
                txt = filler_phrases[int(rng.integers(0, len(filler_phrases)))]
            story.append(txt)
        ro = rollout_prose_subspace_fold(b_radar, st0, story, pm, embed_prose)
        assert ro["base_drift"] == 0.0
        assert ro["associativity_err"] < 1e-13
        if int(np.argmax(Z_f @ ro["fiber_final"])) == s2i[gt]:
            hits += 1
    assert hits == 30


def test_multimodel_precision_fisher_routing_sm_telescoping():
    rng = np.random.default_rng(1504)
    # 3 sectors x 30 prompts = 90 prompts, 3 donors specializing cleanly on sectors 0, 1, 2
    N, d = 90, 12
    X = rng.standard_normal((N, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    sec_ids = [i // 30 for i in range(N)]
    donors = ["donor_A", "donor_B", "donor_C"]
    taus = np.array([
        [0.90, 0.05, 0.05],
        [0.05, 0.90, 0.05],
        [0.05, 0.05, 0.90],
    ], dtype=np.float64)
    # Warm-start: 3 prompts/sector x 3 sectors x 3 donors = 27 calls
    warm = [(di, s * 30 + j) for s in range(3) for j in range(3) for di in range(3)]
    sched = select_multimodel_precision_fisher_schedule(
        X, sec_ids, donors, taus, total_budget=90, warm_pairs=warm, eps_reg=1.0
    )
    assert sched["total_calls"] == 90
    assert sched["sm_telescoping_err"] < 1e-12
    cm = sched["counts_matrix"]
    # Every active call after the 27 warm calls must route exclusively to the diagonal specialist!
    assert cm[0, 0] > 15 and cm[1, 1] > 15 and cm[2, 2] > 15
    assert cm[0, 1] == 3 and cm[0, 2] == 3 and cm[1, 0] == 3 and cm[2, 0] == 3


def test_gauge_operator_pr_catches_rank1_rival_operator_collapse():
    rng = np.random.default_rng(1505)
    states = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    # Sector 0: true 4 distinct S_3 moves; Sector 1: ALL 4 moves deterministically apply swap_01 (rank-1 gauge collapse!)
    tr = []
    for _ in range(200):
        s0 = states[int(rng.integers(0, 6))]
        m = int(rng.integers(0, 4))
        tr.append((0, m, s0, _s3_apply(s0, m)))
        tr.append((1, m, s0, _s3_apply(s0, 0)))  # 100% deterministic & bijective, yet rank-1 collapsed!
    sc = score_donor_sector_coherence(tr, n_sectors=2, n_moves=4, expected_steps_by_sector=[200, 200], fiber_dim=16, seed=1505)
    assert sc["sector_details"][0]["op_pr_delta"] > 3.0
    assert sc["sector_details"][1]["op_pr_delta"] < 1.05
    assert sc["sector_coherence_scores"][0] > 0.90
    assert sc["sector_coherence_scores"][1] < 0.05


def test_unweighted_multimodel_fisher_balanced_tie_breaking():
    rng = np.random.default_rng(1506)
    N, d = 90, 12
    X = rng.standard_normal((N, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    sec_ids = [i // 30 for i in range(N)]
    donors = ["donor_A", "donor_B", "donor_C"]
    taus_unw = np.ones((3, 3), dtype=np.float64)
    warm = [(di, s * 30 + j) for s in range(3) for j in range(3) for di in range(3)]
    sched = select_multimodel_precision_fisher_schedule(
        X, sec_ids, donors, taus_unw, total_budget=81, warm_pairs=warm, eps_reg=1.0, allow_duplicate_prompts=False
    )
    assert sched["total_calls"] == 81
    assert sched["sm_telescoping_err"] < 1e-12
    cm = sched["counts_matrix"]
    # Under equal tau === 1, all 3 donors must share active calls evenly (27 each total, max imbalance <= 1 per sector!)
    donor_totals = cm.sum(axis=1)
    assert np.all(donor_totals == 27), f"Unbalanced unweighted totals: {donor_totals}"
    for s in range(3):
        assert int(np.max(cm[:, s]) - np.min(cm[:, s])) <= 1, f"Unbalanced sector {s}: {cm[:, s]}"
    # Permuting donor order must produce the exact same total Fisher logdet and sorted allocation profile
    sched_perm = select_multimodel_precision_fisher_schedule(
        X, sec_ids, ["donor_C", "donor_A", "donor_B"], taus_unw, total_budget=81, warm_pairs=warm, eps_reg=1.0, allow_duplicate_prompts=False
    )
    assert abs(sched["total_fisher_logdet"] - sched_perm["total_fisher_logdet"]) < 1e-12
    assert np.all(sched_perm["counts_matrix"].sum(axis=1) == 27)
