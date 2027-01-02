"""Unit tests for Experiment NA-3 (zero SEALED world materialization, dual-mode safe)."""

from __future__ import annotations

from collections import Counter
import unittest

import numpy as np

from .physics import (
    NA3Config,
    compactify_lifted_state,
    predict_words_lookup,
    solve_direct_lookup,
    solve_kk_lattice,
)
from .run import verify_gauge_and_production_equivariance, verify_theorem_witnesses
from .score import apply_holm_bonferroni, exact_paired_sign_test
from .worlds import (
    DEV_SEED_HI,
    DEV_SEED_LO,
    SEALED_SEED_HI,
    SEALED_SEED_LO,
    build_suite_worlds,
    compute_group_invariants,
    get_group_catalog,
    get_suite_seed_schedule,
    make_g2_composite_world,
    make_partial_factor_world,
    make_replacement_corruption_world,
)


class TestNA3(unittest.TestCase):
    def test_01_seed_disjointness_metadata_only(self) -> None:
        """Pure metadata seed schedule check (ZERO SEALED worlds materialized)."""
        dev_sched = get_suite_seed_schedule("dev")
        sealed_sched = get_suite_seed_schedule("sealed")
        self.assertEqual(len(dev_sched), 36)
        self.assertEqual(len(sealed_sched), 36)

        dev_all = set()
        for s in dev_sched:
            self.assertGreaterEqual(int(s["seed"]), DEV_SEED_LO)
            self.assertLess(int(s["seed"]), DEV_SEED_HI)
            dev_all.add(int(s["seed"]))
            if "secondary_seed" in s:
                self.assertGreaterEqual(int(s["secondary_seed"]), DEV_SEED_LO)
                self.assertLess(int(s["secondary_seed"]), DEV_SEED_HI)
                dev_all.add(int(s["secondary_seed"]))

        sealed_all = set()
        for s in sealed_sched:
            self.assertGreaterEqual(int(s["seed"]), SEALED_SEED_LO)
            self.assertLess(int(s["seed"]), SEALED_SEED_HI)
            sealed_all.add(int(s["seed"]))
            if "secondary_seed" in s:
                self.assertGreaterEqual(int(s["secondary_seed"]), SEALED_SEED_LO)
                self.assertLess(int(s["secondary_seed"]), SEALED_SEED_HI)
                sealed_all.add(int(s["secondary_seed"]))

        self.assertEqual(len(dev_all & sealed_all), 0)
        # Disjoint from NA-1 [7.1M, 7.3M) and NA-2 [8.1M, 8.3M)
        self.assertGreaterEqual(min(dev_all), 9_100_000)
        self.assertGreaterEqual(min(sealed_all), 9_200_000)

    def test_02_order24_nonisomorphic_invariants(self) -> None:
        cat = get_group_catalog()
        inv_s4 = compute_group_invariants(cat["S_4"])
        inv_a4z2 = compute_group_invariants(cat["A_4xZ_2"])
        inv_d12 = compute_group_invariants(cat["D_12"])
        self.assertEqual(inv_s4["order"], 24)
        self.assertEqual(inv_a4z2["order"], 24)
        self.assertEqual(inv_d12["order"], 24)
        self.assertEqual(inv_s4["closure_card"], 24)
        self.assertEqual(inv_a4z2["closure_card"], 24)
        self.assertEqual(inv_d12["closure_card"], 24)
        self.assertEqual((inv_s4["involution_count"], inv_a4z2["involution_count"], inv_d12["involution_count"]), (9, 7, 13))
        self.assertEqual((inv_s4["order4_count"], inv_a4z2["order4_count"], inv_d12["order4_count"]), (6, 0, 2))
        self.assertEqual((inv_s4["order12_count"], inv_a4z2["order12_count"], inv_d12["order12_count"]), (0, 0, 4))

    def test_03_all_six_theorem_witnesses_pass(self) -> None:
        w = verify_theorem_witnesses()
        self.assertEqual(w["n_passed"], 6)
        self.assertEqual(w["n_total"], 6)

    def test_04_gauge_and_production_equivariance(self) -> None:
        eq = verify_gauge_and_production_equivariance(NA3Config())
        self.assertLessEqual(eq["kk_gauge_pos_err"], 1e-12)
        self.assertLessEqual(eq["kk_gauge_neg_err"], 1e-12)
        self.assertLessEqual(eq["thermo_gauge_pos_err"], 1e-12)
        self.assertLessEqual(eq["thermo_gauge_neg_err"], 1e-12)
        self.assertLessEqual(eq["kk_production_perm_err"], 1e-10)
        self.assertLessEqual(eq["stream_production_perm_err"], 1e-10)

    def test_05_phase1_strict_so_and_abelian_block_preservation(self) -> None:
        cat = get_group_catalog()
        w = make_replacement_corruption_world(
            world_id="T_SO", gate="test", split="dev", seed=9_199_101,
            group=cat["S_3xS_3"], r_embed=6, r_lift_target=18,
        )
        cfg = NA3Config(n_restarts=3, steps=80, kk_lift_steps=30, kk_post_anneal_steps=10, kk_post_clr_delay=10)
        res = solve_kk_lattice(w.N, w.M, w.r_embed, w.src, w.gen, w.dst, w.seed, cfg, mode="living_kk_lift", extra_dim_override=12)
        self.assertTrue(res["phase1_so"])
        self.assertLessEqual(res["phase1_max_so_det_err"], 1e-12)
        self.assertEqual(res["r_init"], 18)
        self.assertEqual(res["r_final"], 6)

        # Complete 2D Cartan block preservation in Abelian compactification (zero split blocks)
        rng = np.random.default_rng(77)
        V_l = rng.standard_normal((24, 10))
        R_l = np.stack([np.eye(10) for _ in range(4)], axis=0)
        _vp, _rp, Q_sub, _tf = compactify_lifted_state(V_l, R_l, 6, abelian=True)
        chosen_cols = [int(np.argmax(Q_sub[:, j])) for j in range(6)]
        for j in range(0, 6, 2):
            self.assertEqual(chosen_cols[j] % 2, 0)
            self.assertEqual(chosen_cols[j + 1], chosen_cols[j] + 1)

    def test_06_replacement_worlds_zero_duplicate_keys(self) -> None:
        g1_w, _g2, g3_w, _g4, _g5 = build_suite_worlds("dev")
        for w in g1_w + g3_w:
            keys = list(zip(w.src.tolist(), w.gen.tolist()))
            self.assertEqual(len(keys), len(set(keys)))
            self.assertEqual(int(w.metadata["n_duplicate_keys"]), 0)
            held_keys = {(x, word[0]) for (x, word, _y) in w.held_atomic_queries}
            self.assertEqual(len(set(keys) & held_keys), 0)
            tbl = solve_direct_lookup(w.N, w.M, w.src, w.gen, w.dst)
            self.assertEqual(int(np.sum(predict_words_lookup(tbl, w.held_atomic_queries) >= 0)), 0)
            self.assertEqual(int(np.sum(predict_words_lookup(tbl, w.unseen_4hop_queries) >= 0)), 0)

    def test_07_gate4_exact_counterfactual_balance_and_zero_cum_lookup(self) -> None:
        _g1, _g2, _g3, g4_w, _g5 = build_suite_worlds("dev")
        for w in g4_w:
            a_set = set(w.tick_A[1])
            b1_e = w.tick_B1_poison[1]
            b2_e = w.tick_B2_shift[1]
            self.assertEqual(len(b1_e), len(b2_e))
            # Exact (x, g) key-roster multiplicity match between B1_targeted_poison and B2_partial_shift
            self.assertEqual(Counter((x, g) for x, g, _y in b1_e), Counter((x, g) for x, g, _y in b2_e))
            # Exact Phase-A recurring-triple SET match (identical K_mem inheritance!)
            self.assertEqual({e for e in b1_e if e in a_set}, {e for e in b2_e if e in a_set})
            self.assertEqual(sum(1 for e in b1_e if e in a_set), sum(1 for e in b2_e if e in a_set))
            self.assertGreater(int(np.sum(w.tick_B1_poison[2])), 0)
            # Exact corruption mask separation: True iff y != true_action_old[x, g]
            for (x, g, y), is_bad in zip(b1_e, w.tick_B1_poison[2]):
                if bool(is_bad):
                    self.assertNotEqual(int(y), int(w.true_action_old[x, g]))
                else:
                    self.assertEqual(int(y), int(w.true_action_old[x, g]))
            # Zero cumulative exact-triple coverage on both q_f1 and q_f2_new
            cum = a_set | set(b1_e) | set(b2_e)
            for x, word, y in w.q_f1_atomic:
                self.assertNotIn((x, word[0], y), cum)
            for x, word, y in w.q_f2_new_atomic:
                self.assertNotIn((x, word[0], y), cum)

    def test_08_gate5_exact_counterfactual_balance_and_zero_cum_lookup(self) -> None:
        _g1, _g2, _g3, _g4, g5_w = build_suite_worlds("dev")
        for w in g5_w:
            self.assertNotEqual(w.group_old_name, w.group_new_name)
            b_set = set(w.ticks[1][1])
            c1_e = w.ticks[2][1]
            inc_e = w.incoherent_ctrl_tick[1]
            self.assertEqual(len(c1_e), len(inc_e))
            self.assertEqual(Counter((x, g) for x, g, _y in c1_e), Counter((x, g) for x, g, _y in inc_e))
            self.assertEqual({e for e in c1_e if e in b_set}, {e for e in inc_e if e in b_set})
            self.assertEqual(sum(1 for e in c1_e if e in b_set), sum(1 for e in inc_e if e in b_set))
            # Fresh incoherent flag is True IFF edge is NOT lingering old-law AND NOT retained from Phase B
            old_linger_set = {e for e, f in zip(c1_e, w.ticks[2][2]) if bool(f)}
            for e, is_inc in zip(inc_e, w.incoherent_ctrl_tick[2]):
                x, g, y = e
                expected_inc = (e not in old_linger_set) and (e not in b_set)
                self.assertEqual(bool(is_inc), expected_inc)
                if bool(is_inc):
                    self.assertNotEqual(int(y), int(w.law_old.true_action[x, g]))
            # Strict 0/100 cumulative exact-triple 4-hop coverage
            cum = set().union(*(set(t[1]) for t in w.ticks))
            for x0, word, _yt in w.law_new.unseen_4hop_queries:
                cur = int(x0)
                covered = True
                for g in reversed(word):
                    nxt = int(w.law_new.true_action[cur, g])
                    if (cur, g, nxt) not in cum:
                        covered = False
                        break
                    cur = nxt
                self.assertFalse(covered)

    def test_09_exact_sign_test_and_holm_bonferroni(self) -> None:
        res8 = exact_paired_sign_test([1.0] * 8, [0.0] * 8)
        self.assertAlmostEqual(float(res8["p_raw"]), 1.0 / 256.0, places=12)
        holm = apply_holm_bonferroni([("t1", res8), ("t2", res8), ("t3", res8), ("t4", res8)])
        self.assertTrue(all(t["pass"] for t in holm))
        self.assertAlmostEqual(float(holm[0]["p_holm"]), 4.0 / 256.0, places=12)

    def test_10_gate4_rejects_right_translation_null_relabeling(self) -> None:
        """Regression test for Round 2 P1: DEV seed 9110032 on S_3 x S_3 must reject right-translation null shift."""
        cat = get_group_catalog()
        w = make_partial_factor_world(
            world_id="REG_NULL_SHIFT", split="dev", seed=9_110_032,
            f1=cat["S_3"], f2=cat["S_3"], r_embed=6,
        )
        self.assertFalse(np.array_equal(w.true_action_old, w.true_action_new))
        self.assertGreater(int(w.metadata["n_b1_actual_corrupt"]), 0)
        self.assertGreater(int(np.sum(w.tick_B1_poison[2])), 0)
        self.assertNotEqual(set(w.tick_B1_poison[1]), set(w.tick_B2_shift[1]))
        for (x, g, y), is_bad in zip(w.tick_B1_poison[1], w.tick_B1_poison[2]):
            if bool(is_bad):
                self.assertNotEqual(int(y), int(w.true_action_old[x, g]))
            else:
                self.assertEqual(int(y), int(w.true_action_old[x, g]))


if __name__ == "__main__":
    unittest.main()
