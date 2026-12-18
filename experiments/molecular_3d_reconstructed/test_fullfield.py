"""Unit tests for M3D-19 centered full-field physics, LOO insertion, D1 extraction, and Holm-4 summary."""

import unittest
import numpy as np

from experiments.molecular_2d_alignment.align import frame, project, rotate, score

from .adapter import FormFactors
from .fullfield_cohort import _embed_single_worker, verify_inputs
from .fullfield_physics import (AMP_INIT, EXP_POS_FLOOR, HORIZON, R_CLR,
                                build_dense_gain_schedule, build_dense_rank_schedule,
                                center_dense_cross, center_rows, dense_bond_diagnostics,
                                dense_initial_crowding, double_center_gram,
                                evolve_full_field, extract_dense_support,
                                insert_dense_into_bath, merge_time_meshes,
                                solve_dense_equilibrium, spectral_scale)
from .fullfield_summary import PRIMARY_DECISIONS, holm_adjust, paired_stat
from .fullfield_transfer import (fit_b2_spelling_adjusted_qwen, fit_dual_target_chart,
                                 score_language_predictions)
from .reciprocal_physics import make_edge_marks


def _synthetic_dense_similarity(n=24, m=10, dim=12, seed=77):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n + m, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    # Strictly positive similarity matrix with ~0.25 background floor and unit diagonal
    s = 0.25 + 0.75 * np.exp(-0.5 * np.sum((x[:, None, :] - x[None, :n, :]) ** 2, axis=-1))
    s_tt = 0.5 * (s[:n] + s[:n].T)
    np.fill_diagonal(s_tt, 1.0)
    s_qt = s[n:]
    return s_tt, s_qt


class TestFullFieldM3D19(unittest.TestCase):
    def test_01_input_manifest_verified(self):
        digests = verify_inputs()
        self.assertEqual(len(digests), 19)

    def test_02_centered_geometry_loo_and_background_invariance(self):
        s_tt, s_qt = _synthetic_dense_similarity(n=20, m=8, seed=11)
        c_tt, col_m, grand_m = double_center_gram(s_tt)
        scale, _ = spectral_scale(c_tt)

        # Diagonal-shift identity: H(S - I)H = HSH - H
        n = len(s_tt)
        h_mat = np.eye(n) - np.ones((n, n)) / n
        c_d0, _, _ = double_center_gram(s_tt - np.eye(n))
        self.assertLess(float(np.max(np.abs(c_d0 - (c_tt - h_mat)))), 1e-13)

        # Exact leave-one-out centering equals direct (N-1)-reference centering
        k_tr, k_te = center_dense_cross(s_tt, s_qt, c_tt, col_m, grand_m, scale)
        for i in range(n):
            self.assertEqual(k_tr[i, i], 0.0)
            others = np.array([j for j in range(n) if j != i])
            s_oo = s_tt[np.ix_(others, others)]
            s_io = s_tt[i, others]
            direct = (s_io - s_io.mean() - s_oo.mean(axis=0) + s_oo.mean()) / scale
            self.assertLess(float(np.max(np.abs(k_tr[i, others] - direct))), 1e-13)

        # Background shift invariance of inductive centered query cross-kernel
        c_sh, col_sh, gr_sh = double_center_gram(s_tt + 3.5)
        sc_sh, _ = spectral_scale(c_sh)
        self.assertAlmostEqual(scale, sc_sh, places=12)
        _, k_te_sh = center_dense_cross(s_tt + 3.5, s_qt + 7.2, c_sh, col_sh, gr_sh, sc_sh)
        self.assertLess(float(np.max(np.abs(k_te - k_te_sh))), 1e-12)
        self.assertLess(float(np.max(np.abs(k_te.sum(axis=1)))), 1e-12)

    def test_03_centered_clr_positivity_certification_and_controls(self):
        s_tt, s_qt = _synthetic_dense_similarity(n=24, m=8, dim=16, seed=19)
        u0, c_tt, col_m, grand_m, scale, lam, iphi, meta = solve_dense_equilibrium(
            s_tt, seed=19, dim=16, steps=120, center_k=True
        )
        sup = extract_dense_support(s_tt, scale)
        # Centered alignment bounds [-1, 4] on unit sphere
        v0 = center_rows(u0)
        gc0 = v0 @ v0.T
        self.assertGreaterEqual(float(gc0.min()), -1.0 - 1e-12)
        self.assertLessEqual(float(gc0.max()), 4.0 + 1e-12)

        live = evolve_full_field(sup, u0, lam, mode="live", record_schedule=True)
        froz = evolve_full_field(sup, u0, lam, mode="frozen", track_shadow=True)
        self.assertTrue(live["certified"])
        self.assertTrue(froz["certified"])
        self.assertGreaterEqual(live["x_min"], EXP_POS_FLOOR - 1e-12)
        self.assertGreaterEqual(live["dF_total"], -1e-10)
        self.assertGreaterEqual(froz["dF_total"], -1e-10)

        # 64-step refinement agrees closely with 32-step live run
        ref = evolve_full_field(sup, u0, lam, mode="live", steps=64)
        self.assertLess(float(np.max(np.abs(live["U"] - ref["U"]))), 1e-2)
        self.assertLess(float(np.max(np.abs(live["x"] - ref["x"]))), 1e-2)

        # Synchronized mesh merge & prescribed controls preserve exact live multiset
        merged = merge_time_meshes([0.5, 0.5, 1.0, 2.0], [1.0, 1.0, 2.0], horizon=HORIZON)
        self.assertAlmostEqual(sum(merged), HORIZON, places=12)
        self.assertEqual(len(merged), 4)

        sched = live["schedule"]
        shad = [(s[1], s[2], s[3]) for s in froz["shadow_schedule"]]
        marks = make_edge_marks(len(sup.env), 19, 602)
        g_sched = build_dense_gain_schedule(sup, sched)
        r_sched, _ = build_dense_rank_schedule(sched, shad, marks, tie_avg=False)
        self.assertLess(float(np.max(np.abs(np.sort(r_sched[-1][3]) - np.sort(sched[-1][3])))), 1e-14)
        g_run = evolve_full_field(sup, u0, lam, mode="prescribed", k_schedule=g_sched)
        r_run = evolve_full_field(sup, u0, lam, mode="prescribed", k_schedule=r_sched)
        self.assertTrue(np.isfinite(g_run["U"]).all() and np.isfinite(r_run["U"]).all())
        # Verify prescribed runs recover actual terminal amplitudes & full net external work
        self.assertLess(float(np.max(np.abs(g_run["x"] * sup.env - g_sched[-1][3]))), 1e-13)
        self.assertLess(float(np.max(np.abs(r_run["x"] * sup.env - r_sched[-1][3]))), 1e-13)
        self.assertAlmostEqual(g_run["ext_work_net_F"], g_run["ext_work_align"] - g_run["ext_maint_delta"], places=12)
        self.assertAlmostEqual(r_run["ext_work_net_F"], r_run["ext_work_align"] - r_run["ext_maint_delta"], places=12)
        self.assertGreater(abs(g_run["ext_maint_delta"]), 1e-3)

        # Verify vectorized tie-averaging matches reciprocal_physics.assign_by_tie_avg bit-for-bit
        from .fullfield_physics import assign_by_tie_avg_fast
        from .reciprocal_physics import assign_by_tie_avg
        rng_t = np.random.default_rng(5)
        vals_t = np.sort(rng_t.uniform(0.1, 2.0, size=50))
        scores_t = np.array([0.0, 0.0, 1e-13, 0.5, 0.5, 0.5, 1.0] + list(rng_t.uniform(1.1, 5.0, size=43)))
        a_fast, d_fast = assign_by_tie_avg_fast(vals_t, scores_t)
        a_ref, d_ref = assign_by_tie_avg(vals_t, scores_t)
        self.assertTrue(np.array_equal(a_fast, a_ref))
        self.assertEqual(d_fast, d_ref)

        # Insertion & bond diagnostics
        k_tr, k_te = center_dense_cross(s_tt, s_qt, c_tt, col_m, grand_m, scale)
        z_l_tr, z_l_te = insert_dense_into_bath(k_tr, k_te, live["U"], lam, iphi)
        z_f_tr, _ = insert_dense_into_bath(k_tr, k_te, froz["U"], lam, iphi)
        self.assertTrue(np.isfinite(z_l_tr).all() and np.isfinite(z_l_te).all())
        bdiag = dense_bond_diagnostics(sup, s_tt, u0, live, froz, z_l_tr, z_f_tr)
        self.assertTrue(bdiag["x_above_exp_floor"])
        self.assertAlmostEqual(
            bdiag["share_top25_init"] + bdiag["share_26_100_init"] + bdiag["share_101p_init"],
            1.0, places=12,
        )

    def test_04_dual_target_chart_parity_and_spelling_subtraction(self):
        rng = np.random.default_rng(101)
        y_tr = rng.standard_normal((40, 120))
        y_te = rng.standard_normal((15, 120))
        x_tr = rng.standard_normal((40, 32))
        x_te = rng.standard_normal((15, 32))

        # Verify dual-Gram PCA matches align.project/frame exactly up to orthogonal sign flips
        fit_ref = project(y_tr, y_te)
        c_ref, q_ref = frame(fit_ref, 16)
        fit_src = project(x_tr, x_te)
        a_ref, b_ref = frame(fit_src, 16)
        pred_ref = b_ref @ rotate(a_ref, c_ref)

        dual_y = fit_dual_target_chart(y_tr, y_te, dim=16, post_proj_unit=True)
        dual_x = fit_dual_target_chart(x_tr, x_te, dim=16, post_proj_unit=True)
        pred_dual = dual_x["q_target"] @ rotate(dual_x["c_tr"], dual_y["c_tr"])

        sim_ref = pred_ref @ q_ref.T
        sim_dual = pred_dual @ dual_y["q_target"].T
        self.assertLess(float(np.max(np.abs(sim_ref - sim_dual))), 1e-11)

        # Verify native-radius Qwen + spelling subtraction produces valid retrieval scores
        dual_q = fit_dual_target_chart(y_tr, y_te, dim=16, post_proj_unit=False)
        names_tr = [f"drug{i}statin" for i in range(40)]
        names_te = [f"fresh{i}pril" for i in range(15)]
        q_sp, sp_pred = fit_b2_spelling_adjusted_qwen(names_tr, names_te, dual_q)
        self.assertEqual(q_sp.shape, (15, 16))
        sc = score_language_predictions(sp_pred, q_sp)
        self.assertEqual(len(sc["ahead"]), 15)
        self.assertTrue(all(t >= 1 for t in sc["tied"]))

    def test_05_deterministic_d1_extraction_without_d2_dependency(self):
        ff = FormFactors()
        ff_living = {int(z): (np.asarray(v[0], dtype=np.float64), float(v[1]))
                     for z, v in ff._tables["living"].items()}
        # Test aspirin & ethanol (standard organic drugs)
        for sm in ("CC(=O)Oc1ccccc1C(=O)O", "CCO"):
            _, p1, s1 = _embed_single_worker((0, sm, ff_living))
            _, p2, s2 = _embed_single_worker((0, sm, ff_living))
            self.assertEqual(s1, "ok")
            self.assertEqual(s2, "ok")
            self.assertEqual(len(p1["d1_3d"]), 24)
            self.assertEqual(len(p1["d1_graph"]), 24)
            self.assertEqual(len(p1["nuisance"]), 9)
            self.assertEqual(p1["d1_3d"], p2["d1_3d"])
            self.assertEqual(p1["d1_graph"], p2["d1_graph"])
            self.assertEqual(p1["nuisance"], p2["nuisance"])

    def test_06_holm4_and_paired_stat_invariants(self):
        self.assertEqual(set(PRIMARY_DECISIONS), {"G1", "G2", "G3", "G4"})
        adj = holm_adjust({"G1": 0.005, "G2": 0.04, "G3": 0.015, "G4": 0.20})
        self.assertAlmostEqual(adj["G1"], 0.020, places=12)
        self.assertAlmostEqual(adj["G3"], 0.045, places=12)
        self.assertAlmostEqual(adj["G2"], 0.080, places=12)
        self.assertAlmostEqual(adj["G4"], 0.200, places=12)

        # Synthetic positive difference across 60 intact groups yields p_1sided < 0.01 and CI_lo > 0
        rng = np.random.default_rng(7)
        diff = np.full((3, 60), 0.15) + 0.02 * rng.standard_normal((3, 60))
        w = np.full(60, 1.0 / 60.0)
        idx = np.arange(60)
        mult = rng.multinomial(60, np.full(60, 1.0 / 60.0), size=500).astype(float)
        flips = rng.choice([-1.0, 1.0], size=(1000, 60))
        st = paired_stat(diff, w, idx, mult, flips)
        self.assertGreater(st["delta"], 0.10)
        self.assertGreater(st["interval"][0], 0.10)
        self.assertLess(st["p_1sided"], 0.005)

    def test_07_cli_no_overwrite_and_custody_checks(self):
        from .fullfield_run import DEPENDENCY_FILES, main, verify_lock_and_custody
        from .adapter import ROOT
        for rel in DEPENDENCY_FILES:
            self.assertTrue((ROOT / rel).exists(), f"Missing dependency {rel}")
        # --reverse without --verify must fail closed
        with self.assertRaises(ValueError):
            main(["nonexistent_m3d19_dir", "--reverse"])
        # Recording into an existing directory must fail closed
        with self.assertRaises(ValueError):
            main(["reciprocal01", "--allow-dirty"])
        # Custody verification passes with allow_dirty=True when BLAS env vars are pinned
        custody = verify_lock_and_custody(allow_dirty=True)
        self.assertGreaterEqual(custody["n_verified_inputs"], 40)
        self.assertEqual(custody["n_verified_deps"], len(DEPENDENCY_FILES))


if __name__ == "__main__":
    unittest.main()
