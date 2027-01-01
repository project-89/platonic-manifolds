"""Dual-mode unit & theorem-witness tests for Experiment NA-1 (`nonabelian_symmetry_composition`).

Run under BOTH `python3 -B -O` and `python3 -B` (uses explicit `unittest.TestCase`
assertions so all checks run identically with `-O`). Strictly respects the pre-PIN
sealed-split boundary: verifies `DEV` vs `SEALED` disjointness through the pure metadata
seed schedule (`get_suite_seed_schedule`) without materializing any sealed worlds!
"""

from __future__ import annotations

import json
import unittest

import numpy as np

from .physics import (
    LatticeConfig,
    bessel_r0,
    clr_cost_exact,
    clr_cost_slope,
    clr_drift,
    clr_equilibrium,
    predict_words,
    predict_words_lookup,
    predict_words_lookup_commuting,
    solve_direct_lookup,
    solve_gauge_lattice,
)
from .run import run_theorem_witnesses
from .score import apply_holm_bonferroni, exact_one_sided_sign_test
from .worlds import (
    DEV_SEED_HI,
    DEV_SEED_LO,
    SEALED_SEED_HI,
    SEALED_SEED_LO,
    build_suite_worlds,
    get_group_catalog,
    get_suite_seed_schedule,
)


class TestNA1NonAbelianSymmetryComposition(unittest.TestCase):
    def test_01_bessel_and_clr_identities(self) -> None:
        self.assertAlmostEqual(float(bessel_r0(0.0)), 0.0, places=15)
        r_left = float(bessel_r0(24.999999))
        r_right = float(bessel_r0(25.000001))
        self.assertLess(abs(r_right - r_left), 1e-7)
        for K in (0.1, 1.2, 4.5, 12.0):
            eps = 1e-5
            fd = (clr_cost_exact(K + eps, 5.2) - clr_cost_exact(K - eps, 5.2)) / (2.0 * eps)
            exact = clr_cost_slope(K, 5.2)
            self.assertLess(abs(fd - exact), 1e-8)
        k_star = clr_equilibrium(1.0, 5.2)
        self.assertGreater(k_star, 1.0)
        self.assertLess(abs(clr_drift(k_star, 1.0, 1.0, 5.2)), 1e-12)
        self.assertEqual(clr_equilibrium(4.0 / 5.2, 5.2), 0.0)

    def test_02_group_catalog_axioms(self) -> None:
        cat = get_group_catalog()
        expected_orders = {
            "Q_8": 8, "A_4": 12, "S_4": 24,
            "S_3xS_3": 36, "S_3xD_4": 48, "D_4xD_4": 64, "S_3xD_5": 60, "D_4xD_5": 80,
        }
        for name, N_exp in expected_orders.items():
            G = cat[name]
            self.assertEqual(G.N, N_exp)
            for i in range(G.N):
                self.assertEqual(len(set(G.mul_table[i].tolist())), G.N)
                self.assertEqual(len(set(G.mul_table[:, i].tolist())), G.N)
            noncomm = np.any(G.mul_table != G.mul_table.T)
            self.assertTrue(bool(noncomm), f"{name} must be non-Abelian")

    def test_03_disjoint_seed_schedule_and_strict_dev_unseen_invariants(self) -> None:
        # Pure metadata check (ZERO sealed world instances materialized prior to PIN!)
        dev_sched = get_suite_seed_schedule("dev")
        sealed_sched = get_suite_seed_schedule("sealed")
        self.assertEqual(len(dev_sched), 60)
        self.assertEqual(len(sealed_sched), 60)

        dev_seeds = {int(s["seed"]) for s in dev_sched}
        sealed_seeds = {int(s["seed"]) for s in sealed_sched}
        dev_base = {int(s["base_world_seed"]) for s in dev_sched}
        sealed_base = {int(s["base_world_seed"]) for s in sealed_sched}

        self.assertEqual(len(dev_seeds), 60)
        self.assertEqual(len(sealed_seeds), 60)
        self.assertTrue(dev_seeds.isdisjoint(sealed_seeds))
        self.assertTrue(dev_base.isdisjoint(sealed_base))
        self.assertTrue(all(DEV_SEED_LO <= s < DEV_SEED_HI for s in dev_seeds | dev_base))
        self.assertTrue(all(SEALED_SEED_LO <= s < SEALED_SEED_HI for s in sealed_seeds | sealed_base))

        # Full DEV structural & zero-leakage verification across all 60 DEV worlds
        dev = build_suite_worlds("dev")
        self.assertEqual(len(dev), 60)
        for w in dev:
            # ALL observed keys (both clean AND corrupt!) must be 100% disjoint from held-out atomic keys
            all_obs_keys = {(int(x), int(g)) for x, g in zip(w.src.tolist(), w.gen.tolist())}
            for x, word, _y in w.held_atomic_queries:
                self.assertEqual(len(word), 1)
                self.assertNotIn((x, word[0]), all_obs_keys)

            # Verify every strict unseen 4-hop query (and Gate 2/3 noncomm 2-hop query) traverses >= 1 missing true hop
            def _has_missing(x0: int, wd: tuple) -> bool:
                cur = x0
                for g_step in reversed(wd):
                    if (cur, g_step) not in all_obs_keys:
                        return True
                    cur = int(w.true_action[cur, g_step])
                return False

            self.assertTrue(all(_has_missing(x, wd) for x, wd, _y in w.unseen_4hop_queries))
            if w.gate in ("gate2_clean_composition", "gate3_corrupted_living"):
                self.assertTrue(all(_has_missing(x, wd) for x, wd, _y in w.noncomm_2hop_queries))

            # Direct lookup must score strictly 0.0 on held-out atomic across ALL worlds,
            # and strictly 0.0 on multi-hop strict queries across all clean worlds
            tbl = solve_direct_lookup(w.N, w.M, w.src, w.gen, w.dst)
            self.assertEqual(
                float(np.mean(predict_words_lookup(tbl, w.held_atomic_queries) == np.array([q[2] for q in w.held_atomic_queries]))),
                0.0,
            )
            if not np.any(w.is_corrupt):
                self.assertEqual(
                    float(np.mean(predict_words_lookup(tbl, w.unseen_4hop_queries) == np.array([q[2] for q in w.unseen_4hop_queries]))),
                    0.0,
                )
                if w.gate == "gate2_clean_composition":
                    self.assertEqual(
                        float(np.mean(predict_words_lookup(tbl, w.noncomm_2hop_queries) == np.array([q[2] for q in w.noncomm_2hop_queries]))),
                        0.0,
                    )
            if w.gate == "gate4a_g2_quadrant":
                qcross = w.extra_queries["g2_cross_factor"]
                self.assertGreaterEqual(len(qcross), 24)
                truth = np.array([q[2] for q in qcross])
                self.assertEqual(float(np.mean(predict_words_lookup(tbl, qcross) == truth)), 0.0)
                self.assertEqual(float(np.mean(predict_words_lookup_commuting(tbl, qcross) == truth)), 0.0)

        # Verify Gate 4B true within-world nested replicates
        g4b = [w for w in dev if w.gate == "gate4b_phase_boundary"]
        by_rep = {}
        for w in g4b:
            by_rep.setdefault(w.metadata["replicate_idx"], []).append(w)
        self.assertEqual(len(by_rep), 8)
        for rep_worlds in by_rep.values():
            self.assertEqual(len(rep_worlds), 4)
            base_seeds = {w.base_world_seed for w in rep_worlds}
            held_hashes = {w.metadata["held_atomic_sha256"] for w in rep_worlds}
            act_hashes = {w.metadata["true_action_sha256"] for w in rep_worlds}
            self.assertEqual(len(base_seeds), 1)
            self.assertEqual(len(held_hashes), 1)
            self.assertEqual(len(act_hashes), 1)

    def test_04_all_8_theorem_witnesses_pass(self) -> None:
        res = run_theorem_witnesses()
        self.assertEqual(res["n_total"], 8)
        self.assertEqual(res["n_passed"], 8, f"Failed witnesses: {json.dumps(res, indent=2)}")

    def test_05_sign_test_and_holm_bonferroni(self) -> None:
        t_all = exact_one_sided_sign_test([1.0] * 8, [0.5] * 8)
        self.assertEqual(t_all["wins"], 8)
        self.assertAlmostEqual(t_all["p_raw"], 1.0 / 256.0, places=15)
        fam = apply_holm_bonferroni([dict(id=f"T{i}", **t_all) for i in range(4)])
        for item in fam:
            self.assertAlmostEqual(item["p_holm"], 4.0 / 256.0, places=15)
            self.assertTrue(item["pass"])
        t_tie = exact_one_sided_sign_test([1.0] * 4 + [0.5] * 4, [0.5] * 8)
        self.assertEqual(t_tie["wins"], 4)
        self.assertEqual(t_tie["ties"], 4)
        self.assertGreater(t_tie["p_raw"], 0.5)

    def test_06_q8_crystallization_and_determinism(self) -> None:
        dev = build_suite_worlds("dev")
        w = dev[0]  # G1_Q8_0
        cfg = LatticeConfig()
        s1 = solve_gauge_lattice(w.N, w.M, 4, w.src, w.gen, w.dst, w.seed, cfg, abelian=False, living_K=True)
        s2 = solve_gauge_lattice(w.N, w.M, 4, w.src, w.gen, w.dst, w.seed, cfg, abelian=False, living_K=True)
        self.assertEqual(float(s1["F_obs"]), float(s2["F_obs"]))
        self.assertTrue(np.array_equal(s1["V"], s2["V"]))
        self.assertTrue(np.array_equal(s1["R"], s2["R"]))
        preds = predict_words(s1["V"], s1["R"], w.held_atomic_queries)
        truth = np.array([q[2] for q in w.held_atomic_queries], dtype=np.int64)
        self.assertEqual(float(np.mean(preds == truth)), 1.0)


if __name__ == "__main__":
    unittest.main()
