"""Unit & Invariant Tests for Experiment NA-2 (zero sealed world materialization)."""

from __future__ import annotations

import unittest
import numpy as np

from .physics import (
    NA2Config,
    _abelian_cartan_procrustes,
    compactify_lifted_state,
    predict_words_lookup,
    predict_words_lookup_commuting,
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
    get_suite_seed_schedule,
)


class TestNA2Invariants(unittest.TestCase):
    def test_01_metadata_seed_schedule_disjoint_from_dev_and_na1(self) -> None:
        """Pure metadata disjointness check — zero sealed worlds materialized."""
        dev_sched = get_suite_seed_schedule("dev")
        sealed_sched = get_suite_seed_schedule("sealed")
        self.assertEqual(len(dev_sched), 32)
        self.assertEqual(len(sealed_sched), 32)

        dev_seeds = set()
        for item in dev_sched:
            s = int(item["seed"])
            self.assertTrue(DEV_SEED_LO <= s < DEV_SEED_HI)
            dev_seeds.add(s)
            if "secondary_seed" in item:
                s2 = int(item["secondary_seed"])
                self.assertTrue(DEV_SEED_LO <= s2 < DEV_SEED_HI)
                dev_seeds.add(s2)

        sealed_seeds = set()
        for item in sealed_sched:
            s = int(item["seed"])
            self.assertTrue(SEALED_SEED_LO <= s < SEALED_SEED_HI)
            sealed_seeds.add(s)
            if "secondary_seed" in item:
                s2 = int(item["secondary_seed"])
                self.assertTrue(SEALED_SEED_LO <= s2 < SEALED_SEED_HI)
                sealed_seeds.add(s2)

        self.assertEqual(len(dev_seeds & sealed_seeds), 0)
        # Strict disjointness from Experiment NA-1 seed bands [7,100,000, 7,300,000)
        self.assertTrue(all(s >= 8_100_000 for s in dev_seeds | sealed_seeds))

    def test_02_dev_zero_heldout_key_leakage_and_strict_zero_lookup(self) -> None:
        """Zero held-out atomic keys touched by clean or corrupt edges across all 32 DEV worlds."""
        comp_worlds, stream_worlds = build_suite_worlds("dev")
        self.assertEqual(len(comp_worlds), 16)
        self.assertEqual(len(stream_worlds), 16)

        for w in comp_worlds:
            obs_keys = {(int(x), int(g)) for x, g in zip(w.src.tolist(), w.gen.tolist())}
            held_keys = {(x, word[0]) for (x, word, _y) in w.held_atomic_queries}
            self.assertEqual(len(obs_keys & held_keys), 0, f"Leak in {w.world_id}")
            tbl = solve_direct_lookup(w.N, w.M, w.src, w.gen, w.dst)
            self.assertTrue(np.all(predict_words_lookup(tbl, w.held_atomic_queries) == -1))
            self.assertTrue(np.all(predict_words_lookup(tbl, w.g2_cross_factor_queries) == -1))
            self.assertTrue(np.all(predict_words_lookup_commuting(tbl, w.g2_cross_factor_queries) == -1))

        for w in stream_worlds:
            held_old = {(x, word[0]) for (x, word, _y) in w.law_old.held_atomic_queries}
            # Gate 3 ticks (all law_old) and Gate 4 A/B ticks must never touch held_old keys
            check_ticks = w.ticks if w.gate == "gate3_streaming_poison" else w.ticks[:2]
            for tname, edges, _fl in check_ticks:
                ekeys = {(x, g) for x, g, _y in edges}
                self.assertEqual(len(ekeys & held_old), 0, f"Leak in {w.world_id}:{tname}")
            if w.law_new is not None:
                held_new = {(x, word[0]) for (x, word, _y) in w.law_new.held_atomic_queries}
                for tname, edges, _fl in w.ticks[2:]:
                    ekeys = {(x, g) for x, g, _y in edges}
                    self.assertEqual(len(ekeys & held_new), 0, f"New-law leak in {w.world_id}:{tname}")
                # Strict cumulative-history disjointness on all 100 Gate 4 new-law 4-hop queries
                self.assertEqual(int(w.metadata["new_4hop_cumulative_exact_covered"]), 0)
                cum_triples = set()
                for _tn, edges, _fl in w.ticks:
                    cum_triples.update(edges)
                for x0, word, _yt in w.law_new.unseen_4hop_queries:
                    cur = int(x0)
                    has_unseen = False
                    for g in reversed(word):
                        nxt = int(w.law_new.true_action[cur, g])
                        if (cur, g, nxt) not in cum_triples:
                            has_unseen = True
                            break
                        cur = nxt
                    self.assertTrue(has_unseen, f"Cumulative 4-hop overlap in {w.world_id}")

    def test_03_all_6_lean_theorem_witnesses_pass(self) -> None:
        w = verify_theorem_witnesses()
        self.assertEqual(w["n_passed"], 6)
        self.assertEqual(w["n_total"], 6)

    def test_04_explicit_det_pos_neg_gauge_and_production_perm_equivariance(self) -> None:
        eq = verify_gauge_and_production_equivariance(NA2Config())
        self.assertLessEqual(eq["kk_gauge_pos_err"], 1e-12)
        self.assertLessEqual(eq["kk_gauge_neg_err"], 1e-12)
        self.assertLessEqual(eq["thermo_gauge_pos_err"], 1e-12)
        self.assertLessEqual(eq["thermo_gauge_neg_err"], 1e-12)
        self.assertLessEqual(eq["kk_production_perm_err"], 1e-10)
        self.assertLessEqual(eq["stream_production_perm_err"], 1e-10)

    def test_05_holm_bonferroni_exact_sign_test(self) -> None:
        a8 = [1.0] * 8
        b8 = [0.5] * 8
        r8 = exact_paired_sign_test(a8, b8)
        self.assertAlmostEqual(r8["p_raw"], 1.0 / 256.0, places=15)
        a12 = [1.0] * 11 + [0.0]
        b12 = [0.5] * 12
        r12 = exact_paired_sign_test(a12, b12)
        self.assertAlmostEqual(r12["p_raw"], 13.0 / 4096.0, places=15)
        holm = apply_holm_bonferroni([("t1", r12), ("t2", r8), ("t3", r8), ("t4", r8)])
        self.assertTrue(all(t["pass"] for t in holm))

    def test_06_gate4_lingering_old_edges_subset_of_phaseA_clean(self) -> None:
        """Verify Gate 4 C1 lingering old edges truly come from Phase A/B clean edges."""
        _, stream_worlds = build_suite_worlds("dev")
        g4 = [w for w in stream_worlds if w.gate == "gate4_stability_plasticity"]
        self.assertEqual(len(g4), 8)
        for w in g4:
            old_clean_set = set(w.law_old.obs_clean)
            _tname, c1_edges, c1_flags = w.ticks[2]
            linger = [e for e, f in zip(c1_edges, c1_flags) if f]
            self.assertGreater(len(linger), 0)
            self.assertTrue(set(linger).issubset(old_clean_set))

    def test_07_phase1_strict_so_invariant_and_abelian_cartan_block_preservation(self) -> None:
        """Verify Phase 1 stays strictly in SO(r + k) (|det - 1| <= 1e-12) and Abelian
        compactification preserves complete 2D Cartan rotation blocks prior to reprojection.
        """
        comp_worlds, _ = build_suite_worlds("dev")
        w0 = comp_worlds[0]
        fast_cfg = NA2Config(n_restarts=4, steps=120, kk_lift_steps=50, kk_post_anneal_steps=15, kk_post_clr_delay=20)
        res_kk = solve_kk_lattice(
            w0.N, w0.M, w0.r_embed, w0.src, w0.gen, w0.dst, w0.seed, fast_cfg, mode="living_kk_lift"
        )
        self.assertTrue(res_kk["phase1_so"])
        self.assertLessEqual(float(res_kk["phase1_max_so_det_err"]), 1e-12)

        # Abelian Cartan block preservation on both odd (9 -> 5) and even (10 -> 6) lifts
        rng = np.random.default_rng(20260422)
        for r_init, r_target in ((9, 5), (10, 6)):
            V_l = rng.standard_normal((30, r_init))
            V_l /= np.linalg.norm(V_l, axis=1, keepdims=True)
            R_l = np.stack([_abelian_cartan_procrustes(rng.standard_normal((r_init, r_init))) for _ in range(4)], axis=0)
            _vp, R_proj, Q_sub = compactify_lifted_state(V_l, R_l, r_target, abelian=True)
            for g in range(4):
                raw_block = Q_sub.T @ R_l[g] @ Q_sub
                # Exact orthogonality & zero reprojection discrepancy prove complete Cartan block preservation
                self.assertLessEqual(float(np.linalg.norm(raw_block.T @ raw_block - np.eye(r_target))), 1e-13)
                self.assertLessEqual(float(np.linalg.norm(raw_block - R_proj[g])), 1e-13)

    def test_08_gate4_incoherent_control_exact_key_and_retention_match(self) -> None:
        """Verify Gate 4 C1_incoherent75 matches C1_75new_25old identically on key roster,
        key multiplicities (zero self-conflicting majority keys), lingering old edges, and
        exact Phase B triple retention (`K_mem` inheritance).
        """
        from collections import Counter

        _, stream_worlds = build_suite_worlds("dev")
        g4 = [w for w in stream_worlds if w.gate == "gate4_stability_plasticity"]
        self.assertEqual(len(g4), 8)
        for w in g4:
            assert w.incoherent_ctrl_tick is not None
            b_set = set(w.ticks[1][1])
            _c1n, c1_edges, c1_flags = w.ticks[2]
            _incn, inc_edges, inc_flags = w.incoherent_ctrl_tick

            c1_maj = [e for e, f in zip(c1_edges, c1_flags) if not f]
            c1_ling = [e for e, f in zip(c1_edges, c1_flags) if f]
            inc_maj = [e for e, f in zip(inc_edges, inc_flags) if f]
            inc_ling = [e for e, f in zip(inc_edges, inc_flags) if not f]

            # Exact total, majority, and lingering counts + identical lingering edge set
            self.assertEqual(len(c1_edges), len(inc_edges))
            self.assertEqual(len(c1_maj), len(inc_maj))
            self.assertEqual(set(c1_ling), set(inc_ling))

            # Exact majority (x, g) key multiset & zero duplicate/conflicting majority keys
            c1_keys = Counter((x, g) for x, g, _y in c1_maj)
            inc_keys = Counter((x, g) for x, g, _y in inc_maj)
            self.assertEqual(c1_keys, inc_keys)
            self.assertEqual(max(inc_keys.values()), 1)

            # Exact Phase B recurring-triple retention match (identical K_mem inheritance)
            c1_retained = set(c1_maj) & b_set
            inc_retained = set(inc_maj) & b_set
            self.assertEqual(c1_retained, inc_retained)
            # Zero overlap between fresh incoherent majority edges and lingering old edges
            self.assertEqual(len(set(inc_maj) & set(inc_ling)), 0)


if __name__ == "__main__":
    unittest.main()
