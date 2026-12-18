"""Unit, symmetry, gauge-invariance, convexity-bound, decoupling, and anti-leakage tests for M3D-18."""

import unittest
import numpy as np

from .reciprocal_physics import (
    AMP_INIT,
    R_CLR,
    RHO,
    assign_by_marked_order,
    assign_by_tie_avg,
    build_env_p,
    build_gain_schedule,
    build_rank_schedule,
    clr_cost_primitive,
    clr_cost_slope,
    evolve_two_sheet,
    extract_support,
    initial_crowding,
    make_edge_marks,
    sham_env,
)
from .reciprocal_summary import DECISIONS
from .reciprocal_transfer import _prepare_ridge_solvers, _ridge_predict, env_mandatory_comparators


def _synthetic_two_sheet(seed=42, n=18, du=10, dv=6):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.0, 1.0, size=(n, n))
    a = 0.5 * (a + a.T)
    np.fill_diagonal(a, 0.0)
    k0 = np.where(a > 0.55, a, 0.0)
    d = 1.0 / np.sqrt(np.maximum(k0.sum(1), 1e-6))
    k0 = (k0 * d[:, None]) * d[None, :]
    k0 = 0.5 * (k0 + k0.T)

    b = rng.uniform(0.0, 1.0, size=(n, n))
    b = 0.5 * (b + b.T)
    np.fill_diagonal(b, 0.0)
    l0 = np.where(b > 0.50, b, 0.0)
    dv_deg = 1.0 / np.sqrt(np.maximum(l0.sum(1), 1e-6))
    l0 = (l0 * dv_deg[:, None]) * dv_deg[None, :]
    l0 = 0.5 * (l0 + l0.T)

    u0 = rng.standard_normal((n, du))
    u0 = u0 + 2.0 * (k0 @ u0)
    u0 /= np.linalg.norm(u0, axis=1, keepdims=True)
    v0 = rng.standard_normal((n, dv))
    v0 = v0 + 2.0 * (l0 @ v0)
    v0 /= np.linalg.norm(v0, axis=1, keepdims=True)
    return k0, u0, l0, v0


class TestReciprocalLattice(unittest.TestCase):
    def test_convexity_bound_and_crowding_domination(self):
        xs = np.array([0.3, 0.8, 1.5, 2.0, 3.2, 5.5])
        for x in xs:
            for xp in xs:
                lhs = float(clr_cost_primitive(np.array([xp]))[0] - clr_cost_primitive(np.array([x]))[0])
                rhs = float(clr_cost_slope(np.array([xp]))[0] * (xp - x))
                self.assertLessEqual(lhs, rhs + 1e-12)

        k0, u0, l0, v0 = _synthetic_two_sheet()
        lu, _ = initial_crowding(k0, u0)
        lv, _ = initial_crowding(l0, v0)
        beta = RHO * float(np.sqrt(lu * lv))
        hu = u0 - u0.mean(0, keepdims=True)
        hv = v0 - v0.mean(0, keepdims=True)
        cx = 0.5 * beta * float(np.sum((hu.T @ hv) ** 2))
        bound = 0.25 * RHO * (lu * float(np.sum((u0 @ u0.T) ** 2)) + lv * float(np.sum((v0 @ v0.T) ** 2)))
        self.assertLessEqual(cx, bound + 1e-12)
        # Constant sheet vanishing
        u_const = np.tile(u0[0:1], (len(u0), 1))
        hu_c = u_const - u_const.mean(0, keepdims=True)
        self.assertLess(float(np.sum((hu_c.T @ hv) ** 2)), 1e-24)

    def test_gauge_invariance_certified_ascent_and_work_split(self):
        k0, u0, l0, v0 = _synthetic_two_sheet()
        sup_u = extract_support(k0)
        sup_v = extract_support(l0)
        lu, _ = initial_crowding(k0, u0)
        lv, _ = initial_crowding(l0, v0)
        beta = RHO * float(np.sqrt(lu * lv))

        res = evolve_two_sheet(sup_u, u0, lu, sup_v, v0, lv, beta, mode="recip_live", steps=16)
        self.assertTrue(res["diag"]["certified"])
        self.assertGreaterEqual(res["diag"]["min_dlow"], -1e-11)
        self.assertGreater(res["diag"]["dF_total"], 0.0)
        # Exact discrete interaction split: work_u + work_v == dC_cross
        self.assertAlmostEqual(res["diag"]["work_u"] + res["diag"]["work_v"],
                               res["diag"]["dC_cross"], places=11)

        # Independent O(du) x O(dv) orthogonal transformations must leave Gram matrices & bonds invariant
        rng = np.random.default_rng(7)
        qu, _ = np.linalg.qr(rng.standard_normal((u0.shape[1], u0.shape[1])))
        qv, _ = np.linalg.qr(rng.standard_normal((v0.shape[1], v0.shape[1])))
        res_rot = evolve_two_sheet(sup_u, u0 @ qu, lu, sup_v, v0 @ qv, lv, beta, mode="recip_live", steps=16)
        self.assertLess(float(np.max(np.abs(res_rot["U"] @ res_rot["U"].T - res["U"] @ res["U"].T))), 1e-12)
        self.assertLess(float(np.max(np.abs(res_rot["V"] @ res_rot["V"].T - res["V"] @ res["V"].T))), 1e-12)
        self.assertLess(float(np.max(np.abs(res_rot["x"] - res["x"]))), 1e-12)
        self.assertLess(float(np.max(np.abs(res_rot["y"] - res["y"]))), 1e-12)

    def test_permutation_equivariance_and_beta_zero_decoupling(self):
        k0, u0, l0, v0 = _synthetic_two_sheet(seed=99)
        sup_u = extract_support(k0)
        sup_v = extract_support(l0)
        lu, _ = initial_crowding(k0, u0)
        lv, _ = initial_crowding(l0, v0)
        beta = RHO * float(np.sqrt(lu * lv))

        # Exact beta=0 decoupling from (V, L)
        r_auto = evolve_two_sheet(sup_u, u0, lu, sup_v, v0, lv, 0.0, mode="recip_live", steps=12)
        v_other = np.roll(v0, 5, axis=0)
        l_other = np.roll(np.roll(l0, 5, axis=0), 5, axis=1)
        r_auto2 = evolve_two_sheet(sup_u, u0, lu, extract_support(l_other), v_other, lv * 2.0, 0.0,
                                   mode="recip_live", steps=12)
        self.assertLess(float(np.max(np.abs(r_auto["U"] - r_auto2["U"]))), 1e-13)
        self.assertLess(float(np.max(np.abs(r_auto["x"] - r_auto2["x"]))), 1e-13)

        # Simultaneous vertex permutation equivariance
        perm = np.random.default_rng(123).permutation(len(u0))
        k_p = k0[np.ix_(perm, perm)]
        l_p = l0[np.ix_(perm, perm)]
        r1 = evolve_two_sheet(sup_u, u0, lu, sup_v, v0, lv, beta, mode="recip_live", steps=12)
        r2 = evolve_two_sheet(extract_support(k_p), u0[perm], lu, extract_support(l_p), v0[perm], lv,
                              beta, mode="recip_live", steps=12)
        self.assertLess(float(np.max(np.abs(r2["U"] - r1["U"][perm]))), 1e-12)
        self.assertLess(float(np.max(np.abs(r2["V"] - r1["V"][perm]))), 1e-12)

    def test_marked_rank_assignment_controls_and_sham(self):
        # Exact multiset preservation & transported-mark equivariance under exact ties
        score = np.array([0.2, 0.5, 0.5, 0.5, 0.9, 0.2])
        vals = np.sort(np.array([1.1, 2.3, 0.4, 3.7, 1.8, 0.9]))
        marks = make_edge_marks(len(score), seed=77, tag=1)
        w1 = assign_by_marked_order(vals, score, marks)
        self.assertTrue(np.allclose(np.sort(w1), vals))
        tau = np.array([4, 2, 5, 0, 1, 3])
        w2 = assign_by_marked_order(vals, score[tau], marks[tau])
        self.assertTrue(np.allclose(w2, w1[tau]))
        w_avg, disc = assign_by_tie_avg(vals, score)
        self.assertGreater(disc, 0.0)
        self.assertAlmostEqual(float(w_avg.sum()), float(vals.sum()), places=12)

        # Trajectory-level gain and shadow-rank replay + Env P singleton & sham checks
        k0, u0, _, _ = _synthetic_two_sheet(seed=55, n=18, du=8, dv=4)
        y_cls = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 5])
        v0, l0, meta_p = build_env_p(y_cls, n_classes=6)
        self.assertEqual(meta_p["singletons"], 2)
        sup_u, sup_v = extract_support(k0), extract_support(l0)
        lu, _ = initial_crowding(k0, u0)
        lv, _ = initial_crowding(l0, v0)
        beta = RHO * float(np.sqrt(lu * lv))

        # Autonomous Env P initial V motion must vanish (one-hot internal field is radial)
        ow_ev = evolve_two_sheet(sup_u, u0, lu, sup_v, v0, lv, beta, mode="oneway_evolving", steps=8)
        self.assertLess(float(np.max(np.abs(ow_ev["V"] - v0))), 1e-12)

        live = evolve_two_sheet(sup_u, u0, lu, sup_v, v0, lv, beta,
                                mode="recip_live", steps=8, record_schedule=True)
        fr_k = evolve_two_sheet(sup_u, u0, lu, sup_v, v0, lv, beta,
                                mode="recip_frozen_k", steps=8, track_shadow=True)
        gain_sched = build_gain_schedule(sup_u, live["schedule"])
        shad_scores = [(s[1], s[2], s[3]) for s in fr_k["shadow_schedule"]]
        marks_u = make_edge_marks(len(sup_u.env), seed=55, tag=9)
        fr_sched, _ = build_rank_schedule(live["schedule"], shad_scores, marks_u, tie_avg=False)
        res_gain = evolve_two_sheet(sup_u, u0, lu, sup_v, v0, lv, beta,
                                    mode="prescribed_k", k_schedule=gain_sched)
        res_fr = evolve_two_sheet(sup_u, u0, lu, sup_v, v0, lv, beta,
                                  mode="prescribed_k", k_schedule=fr_sched)
        self.assertAlmostEqual(float(np.linalg.norm(res_gain["w_u"])),
                               float(np.linalg.norm(live["w_u"])), places=12)
        self.assertTrue(np.allclose(np.sort(res_fr["w_u"]), np.sort(live["w_u"])))
        # P1-1 & P1-2 checks: all controls certified with explicit gross/maint/net work accounting
        self.assertTrue(ow_ev["diag"]["certified"])
        self.assertTrue(res_gain["diag"]["certified"])
        self.assertTrue(res_fr["diag"]["certified"])
        for res_c in (res_gain, res_fr):
            d = res_c["diag"]
            self.assertAlmostEqual(d["ctrl_work_net_F"], d["ctrl_work_align"] - d["ctrl_maint_delta"], places=11)
        self.assertAlmostEqual(ow_ev["diag"]["oneway_ext_work"], ow_ev["diag"]["work_v"], places=12)

        v_sh, l_sh = sham_env(v0, l0, seed=55)
        lv_sh, _ = initial_crowding(l_sh, v_sh)
        self.assertAlmostEqual(lv_sh, lv, places=12)

    def test_ridge_duality_and_decision_structure(self):
        # Verify kernel-form ridge matches exact primal centered ridge
        rng = np.random.default_rng(2026)
        x_tr = rng.standard_normal((30, 12))
        x_te = rng.standard_normal((10, 12))
        y_tr = rng.standard_normal((30, 5))
        solvers = _prepare_ridge_solvers(x_tr @ x_tr.T, x_te @ x_tr.T)
        pred_dual = _ridge_predict(solvers["g1"], y_tr)
        xc = x_tr - x_tr.mean(0, keepdims=True)
        xec = x_te - x_tr.mean(0, keepdims=True)
        yc = y_tr - y_tr.mean(0, keepdims=True)
        gamma = 1.0 * float(np.trace(xc @ xc.T)) / len(x_tr)
        w_primal = np.linalg.solve(xc.T @ xc + gamma * np.eye(12), xc.T @ yc)
        pred_primal = y_tr.mean(0, keepdims=True) + xec @ w_primal
        self.assertLess(float(np.max(np.abs(pred_dual - pred_primal))), 1e-11)

        # Verify 4 cross-modal primary decisions and exact 31 mandatory comparators each
        self.assertEqual(set(DECISIONS), {"A1", "A2", "B1", "B2"})
        self.assertEqual(len(env_mandatory_comparators("q")), 31)
        self.assertEqual(len(env_mandatory_comparators("p")), 31)
        self.assertEqual(DECISIONS["A1"][:2], ("available", "q_recip_live"))
        self.assertEqual(DECISIONS["A2"][:2], ("zeronn", "q_recip_live"))
        self.assertEqual(DECISIONS["B1"][:2], ("qwen", "p_recip_live"))
        self.assertEqual(DECISIONS["B2"][:2], ("zeronn", "p_recip_live"))


if __name__ == "__main__":
    unittest.main()
