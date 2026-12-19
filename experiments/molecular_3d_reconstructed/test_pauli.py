"""M3D-20 Unit Tests. Verify Pauli-Screened math laws, ODE duality, living CLR ascent, cohorts, and zero leakage."""

from fractions import Fraction
import unittest
import numpy as np
from scipy.linalg import eigh

from experiments.molecular_3d_reconstructed.pauli_cohort import (
    EXPECTED_C2_KEYS_SHA256, EXPECTED_C3_FOLDS_SHA256, EXPECTED_C3_IDX_SHA256,
    derive_c1_hydration, derive_c2_chembl, derive_c3_contrasts,
    verify_pauli_inputs,
)
from experiments.molecular_3d_reconstructed.pauli_physics import (
    CERT_TOL, MAX_BISECT, build_pauli_living_and_controls, evolve_pauli_clr,
    evolve_pauli_subkernel_clr, extract_pauli_support, pauli_charge_centered_solve,
    pauli_charge_solve, pauli_critical_r, pauli_whitened_centered_solve,
    pauli_whitened_solve, pauli_wiener_spectral, verify_charge_ode,
)
from experiments.molecular_3d_reconstructed.pauli_run import (
    DEPENDENCY_FILES, verify_lock_and_custody,
)
from experiments.molecular_3d_reconstructed.pauli_summary import (
    FLIPS, _c1_contrast, _holm_adjust, _macro_recall_contrast,
    _retrieval_contrast, _seed_from_tag, fractional_top_k,
)
from experiments.molecular_3d_reconstructed.pauli_transfer import (
    dual_pca_align, knn_regression_mean,
)
from experiments.molecular_3d_reconstructed.reciprocal_transfer import (
    _prepare_ridge_solvers, _ridge_predict,
)


def _synth_psd_kernel(n=24, m=10, seed=17):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n + m, 12))
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    # Nonnegative unit-diagonal PSD Gram via RBF + squared cosine
    d2 = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=2)
    s = 0.7 * np.exp(-0.5 * d2) + 0.3 * ((x @ x.T) ** 2)
    s = 0.5 * (s + s.T)
    np.fill_diagonal(s, 1.0)
    return s[:n, :n], s[n:, :n]


class TestPauliScreenedPhysics(unittest.TestCase):
    def test_variational_global_max_and_half_bound(self):
        rng = np.random.default_rng(101)
        # Test on INDEFINITE symmetric matrix K!
        a = rng.standard_normal((16, 16))
        k_indef = 0.5 * (a + a.T)
        gamma = 1.3
        sp = pauli_wiener_spectral(k_indef, gamma)
        g_star = sp["G"]

        def psi(g):
            ev_1mg = eigh(np.eye(16) - g, eigvals_only=True)
            self.assertTrue(np.all(ev_1mg > 0.0))
            return float(np.trace(k_indef @ g) + gamma * (np.trace(g) + np.sum(np.log(ev_1mg))))

        val_star = psi(g_star)
        self.assertAlmostEqual(val_star, sp["phi_star"], places=11)

        # Strict off-diagonal half-bound |G*_ij| < 1/2
        iu, ju = np.triu_indices(16, k=1)
        self.assertLess(float(np.max(np.abs(g_star[iu, ju]))), 0.5)

        # Random feasible non-commuting 0 <= G < I must strictly lose to G*
        for _ in range(25):
            r = rng.standard_normal((16, 16))
            q, _ = np.linalg.qr(r)
            lam = rng.uniform(0.01, 0.95, size=16)
            g_cand = (q * lam[None, :]) @ q.T
            self.assertLess(psi(g_cand), val_star)

    def test_lipschitz_and_supporting_inequality(self):
        rng = np.random.default_rng(202)
        gamma = 0.8
        for _ in range(10):
            a1 = rng.standard_normal((14, 14))
            a2 = rng.standard_normal((14, 14))
            k1 = 0.5 * (a1 + a1.T)
            k2 = 0.5 * (a2 + a2.T)
            s1 = pauli_wiener_spectral(k1, gamma)
            s2 = pauli_wiener_spectral(k2, gamma)
            # Convexity supporting inequality
            lhs = float(np.trace(s1["G"] @ (k2 - k1)))
            rhs = s2["phi_star"] - s1["phi_star"]
            self.assertLessEqual(lhs, rhs + 1e-11)
            # Global (1/gamma)-Lipschitz in Frobenius norm
            dg = float(np.linalg.norm(s1["G"] - s2["G"], ord="fro"))
            dk = float(np.linalg.norm(k1 - k2, ord="fro"))
            self.assertLessEqual(dg, (1.0 / gamma) * dk + 1e-11)

    def test_charge_ode_and_ridge_duality(self):
        s_tt, s_qt = _synth_psd_kernel(24, 10, seed=303)
        u_ref, u_q, meta = pauli_charge_solve(s_tt, s_qt)
        self.assertAlmostEqual(meta["gamma"], 1.0, places=12)
        ode = verify_charge_ode(s_tt, s_qt, u_q, meta["gamma"])
        self.assertLess(ode["max_ode_chol_err"], 1e-10)
        self.assertLess(ode["max_spectral_chol_err"], 1e-12)
        self.assertTrue(ode["euler_energy_monotone"])

        # Whitened vs Charge Grams & query duality: Z_ref Z_ref^T = G*, U_ref U_ref^T = (G*)^2, Z_q Z_ref^T = u_q
        z_ref, z_q, _ = pauli_whitened_solve(s_tt, s_qt, gamma=meta["gamma"])
        self.assertLess(float(np.max(np.abs(z_ref @ z_ref.T - u_ref))), 1e-11)
        self.assertLess(float(np.max(np.abs(u_ref @ u_ref.T - (u_ref @ u_ref)))), 1e-11)
        self.assertLess(float(np.max(np.abs(z_q @ z_ref.T - u_q))), 1e-11)

        # Exact ridge identity under matching centering and intercept conventions!
        y_ref = np.random.default_rng(404).standard_normal(24)
        u_c_ref, u_c_q, c_meta = pauli_charge_centered_solve(s_tt, s_qt)
        pred_charge_c = float(y_ref.mean()) + u_c_q @ (y_ref - float(y_ref.mean()))
        sol_g1 = _prepare_ridge_solvers(s_tt, s_qt)["g1"]
        pred_kridge_g1 = _ridge_predict(sol_g1, y_ref[:, None])[:, 0]
        self.assertLess(float(np.max(np.abs(pred_charge_c - pred_kridge_g1))), 1e-11)

        # Centered whitened drops exact null mode cleanly
        zc_ref, zc_q, wc_meta = pauli_whitened_centered_solve(s_tt, s_qt)
        self.assertGreaterEqual(wc_meta["dropped_modes"], 1)
        self.assertTrue(np.isfinite(zc_ref).all() and np.isfinite(zc_q).all())

    def test_living_pauli_clr_certification_and_controls(self):
        s_tt, s_qt = _synth_psd_kernel(22, 8, seed=505)
        probes, diag = build_pauli_living_and_controls(s_tt, s_qt, seed=505, is_pilot=True)
        self.assertTrue(diag["certified"])
        self.assertGreaterEqual(diag["dF_total"], -1e-12)
        self.assertGreaterEqual(diag["min_D_lower"], -1e-12)
        self.assertGreaterEqual(diag["x_min"], diag["x_floor"] * (1.0 - 1e-6))
        self.assertLess(diag["pilot_refine"]["dx_32v64"], 1e-2)
        self.assertLess(diag["pilot_refine"]["dF_32v64"], 1e-1)
        # Exact static parity at t=0
        u_ref, u_q, _ = pauli_charge_solve(s_tt, s_qt)
        self.assertLess(float(np.max(np.abs(probes["pauli_frozen"][0] - u_ref))), 1e-11)
        self.assertLess(float(np.max(np.abs(probes["pauli_frozen"][1] - u_q))), 1e-11)

        # Exact duplicate-query invariance under fixed-drive probe (B_T k_q^0 == B_T k_i^0 when k_q^0 == k_i^0)
        s_qt_dup = s_tt[:3].copy()
        probes_dup, _ = build_pauli_living_and_controls(s_tt, s_qt_dup, seed=505, is_pilot=False)
        for name, (ur, uq) in probes_dup.items():
            self.assertLess(float(np.max(np.abs(uq - ur[:3]))), 1e-12, f"Duplicate invariance failed for {name}")

        # Exploratory PSD sub-kernel living CLR stays strictly PSD and monotone
        s1_tt, s1_qt = _synth_psd_kernel(22, 8, seed=601)
        s2_tt, s2_qt = _synth_psd_kernel(22, 8, seed=602)
        s3_tt, s3_qt = _synth_psd_kernel(22, 8, seed=603)
        s4_tt, s4_qt = _synth_psd_kernel(22, 8, seed=604)
        _, sdiag = evolve_pauli_subkernel_clr((s1_tt, s2_tt, s3_tt, s4_tt), (s1_qt, s2_qt, s3_qt, s4_qt))
        self.assertTrue(sdiag["certified"])
        self.assertGreaterEqual(sdiag["min_eig_Kt"], -1e-9)

    def test_knn_tie_handling_and_holm(self):
        sim = np.array([[1.0, 0.5, 0.5, 0.5, 0.1]])
        y = np.array([10.0, 2.0, 4.0, 6.0, 100.0])
        # k=2: index 0 (10.0) + 1 slot averaged over {2, 4, 6} -> mean 4.0 -> (10+4)/2 = 7.0
        p = knn_regression_mean(sim, y, k=2, weighted=False)
        self.assertAlmostEqual(float(p[0]), 7.0, places=12)
        # Holm step-down check
        adj = _holm_adjust([0.04, 0.01, 0.03, 0.20])
        self.assertAlmostEqual(adj[1], 0.04, places=12)
        self.assertAlmostEqual(adj[2], 0.09, places=12)
        self.assertAlmostEqual(adj[0], 0.09, places=12)
        self.assertAlmostEqual(adj[3], 0.20, places=12)
        # Fractional top-k check
        fk = fractional_top_k([8, 9, 10], [4, 1, 1], 10)
        self.assertAlmostEqual(float(fk[0]), 0.5, places=12)
        self.assertAlmostEqual(float(fk[1]), 1.0, places=12)
        self.assertAlmostEqual(float(fk[2]), 0.0, places=12)

    def test_cohort_seals_and_disjointness(self):
        entries = verify_pauli_inputs()
        self.assertEqual(len(entries), 21)
        c1 = derive_c1_hydration()
        c3 = derive_c3_contrasts(c1_ik14=c1["ik14_all"])
        c2 = derive_c2_chembl(c1_ik14=c1["ik14_all"], c3_ik14=c3["ik14_all"])
        self.assertEqual((c1["n_ref"], c1["n_te"]), (338, 234))
        self.assertEqual(c1["n_struct_distant"], 74)
        self.assertEqual(c2["n"], 228)
        self.assertEqual(c2["keys_sha256"], EXPECTED_C2_KEYS_SHA256)
        self.assertEqual(c3["n"], 430)
        self.assertEqual(c3["idx_sha256"], EXPECTED_C3_IDX_SHA256)
        self.assertEqual(c3["folds_sha256"], EXPECTED_C3_FOLDS_SHA256)
        self.assertEqual(len(c1["ik14_all"] & c2["ik14_all"]), 0)
        self.assertEqual(len(c1["ik14_all"] & c3["ik14_all"]), 0)
        self.assertEqual(len(c2["ik14_all"] & c3["ik14_all"]), 0)

    def test_r1_regressions_signflip_cert_rank_subkernel_custody(self):
        # 1. P1-1: local positive CERT_TOL=1e-12, MAX_BISECT=8, stationary & identical subkernel certification
        self.assertEqual(CERT_TOL, 1e-12)
        self.assertEqual(MAX_BISECT, 8)
        k2 = np.array([[1.0, 0.4], [0.4, 1.0]], dtype=np.float64)
        sup2 = extract_pauli_support(k2)
        sp2 = pauli_wiener_spectral(k2, 1.0)
        r2, _, _ = pauli_critical_r(sp2["G"], sup2)
        run2 = evolve_pauli_clr(sup2, k2, 1.0, r2, mode="live")
        self.assertTrue(run2["certified"])
        self.assertEqual(run2["n_bisections"], 0)
        # Near-stationary 3-node PSD system
        k3 = np.array([[1.0, 0.3, 0.3], [0.3, 1.0, 0.3000001], [0.3, 0.3000001, 1.0]], dtype=np.float64)
        sup3 = extract_pauli_support(k3)
        sp3 = pauli_wiener_spectral(k3, 1.0)
        r3, _, _ = pauli_critical_r(sp3["G"], sup3)
        run3 = evolve_pauli_clr(sup3, k3, 1.0, r3, mode="live")
        self.assertTrue(run3["certified"])
        # Identical exploratory sub-kernels stay stationary and certify cleanly
        s_id_tt, s_id_qt = _synth_psd_kernel(14, 5, seed=707)
        (ur_sub, uq_sub), sub_diag = evolve_pauli_subkernel_clr(
            (s_id_tt, s_id_tt, s_id_tt, s_id_tt), (s_id_qt, s_id_qt, s_id_qt, s_id_qt)
        )
        self.assertTrue(sub_diag["certified"])
        # P1-4: fixed-original-drive parity and duplicate-query invariance on exploratory sub-kernel CLR
        s1_tt, s1_qt = _synth_psd_kernel(16, 4, seed=711)
        s2_tt, s2_qt = _synth_psd_kernel(16, 4, seed=712)
        s3_tt, s3_qt = _synth_psd_kernel(16, 4, seed=713)
        s4_tt, s4_qt = _synth_psd_kernel(16, 4, seed=714)
        (ur_s, uq_s), d_s = evolve_pauli_subkernel_clr((s1_tt, s2_tt, s3_tt, s4_tt), (s1_qt, s2_qt, s3_qt, s4_qt))
        a = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
        x_f = np.asarray(d_s["x_final"], dtype=np.float64)
        k0_s = sum(al * b for al, b in zip(a, (s1_tt, s2_tt, s3_tt, s4_tt)))
        kq0_s = sum(al * b for al, b in zip(a, (s1_qt, s2_qt, s3_qt, s4_qt)))
        kt_s = sum((al * xl) * b for al, xl, b in zip(a, x_f, (s1_tt, s2_tt, s3_tt, s4_tt)))
        bt_s = pauli_wiener_spectral(kt_s, 1.0)["B"]
        self.assertLess(float(np.max(np.abs(ur_s - (k0_s @ bt_s)))), 1e-12)
        self.assertLess(float(np.max(np.abs(uq_s - (kq0_s @ bt_s)))), 1e-12)

        # 2. P0-2: exact rational/integer tied-permutation regression for discrete macro recall & retrieval sign-flip
        # (a) Macro recall: 228 rows, 172 groups, 13 classes
        rng = np.random.default_rng(12345)
        y_m = np.array([i % 13 for i in range(228)], dtype=int)
        g_m = np.array([i if i < 172 else (i - 172) for i in range(228)], dtype=int)
        p_a = y_m.copy()
        p_b = y_m.copy()
        # Sparse discrete wins/losses producing exact ties under sign flips
        for idx in (0, 1, 2, 3, 4, 5, 6, 7):
            p_b[idx] = (y_m[idx] + 1) % 13
        for idx in (13, 26):
            p_a[idx] = (y_m[idx] + 1) % 13
        st_m = _macro_recall_contrast(p_a, p_b, y_m, g_m, 13, tag="toy")
        # Exact Fraction computation of the identical sign-flip stream
        cls_cnt = {c: int(np.sum(y_m == c)) for c in range(13)}
        g_ids = sorted(set(g_m.tolist()))
        gd_frac = []
        for gid in g_ids:
            acc = Fraction(0, 1)
            for i in np.flatnonzero(g_m == gid):
                diff_i = (1 if p_a[i] == y_m[i] else 0) - (1 if p_b[i] == y_m[i] else 0)
                if diff_i:
                    acc += Fraction(100 * diff_i, 13 * cls_cnt[int(y_m[i])])
            gd_frac.append(acc)
        obs_f = sum(gd_frac, Fraction(0, 1))
        signs_m = np.random.default_rng(_seed_from_tag("flip:toy")).choice(np.array([-1, 1]), size=(FLIPS, len(g_ids)))
        nz_m = [j for j, v in enumerate(gd_frac) if v != 0]
        ge_m = sum(1 for row in signs_m if sum(int(row[j]) * gd_frac[j] for j in nz_m) >= obs_f)
        p_exact_m = (1 + ge_m) / (FLIPS + 1)
        self.assertAlmostEqual(st_m["p_one_sided"], p_exact_m, places=15)

        # (b) Retrieval: 430 rows, 231 groups with sparse discrete diffs
        g_r = np.array([i if i < 231 else (i - 231) for i in range(430)], dtype=int)
        vp = np.zeros(430, dtype=np.float64)
        vc = np.zeros(430, dtype=np.float64)
        vp[:9] = 1.0
        vc[20:22] = 1.0
        st_r = _retrieval_contrast(vp, vc, g_r, tag="toy")
        g_ids_r = sorted(set(g_r.tolist()))
        # Exact integer group sums of (vp - vc)
        gd_int = [int(np.sum(vp[g_r == gid] - vc[g_r == gid])) for gid in g_ids_r]
        obs_r = sum(gd_int)
        signs_r = np.random.default_rng(_seed_from_tag("flip:toy")).choice(np.array([-1, 1]), size=(FLIPS, len(g_ids_r)))
        nz_r = [j for j, v in enumerate(gd_int) if v != 0]
        ge_r = sum(1 for row in signs_r if sum(int(row[j]) * gd_int[j] for j in nz_r) >= obs_r)
        p_exact_r = (1 + ge_r) / (FLIPS + 1)
        self.assertAlmostEqual(st_r["p_one_sided"], p_exact_r, places=15)

        # 3. P1-2: optional rank check allows graceful unavailability when strict_rank=False
        x_low = rng.standard_normal((20, 6))
        a_tr, a_te, rk = dual_pca_align(x_low, x_low[:4], width=10, strict_rank=False)
        self.assertIsNone(a_tr)
        self.assertIsNone(a_te)
        self.assertLess(rk, 10)
        with self.assertRaises(ValueError):
            dual_pca_align(x_low, x_low[:4], width=10, strict_rank=True)

        # 4. P2-2: pure zero-eigendecomposition Cholesky mode produces bit-identical output
        u_r1, u_q1, _ = pauli_charge_solve(s_id_tt, s_id_qt, compute_diagnostics=True)
        u_r2, u_q2, _ = pauli_charge_solve(s_id_tt, s_id_qt, compute_diagnostics=False)
        self.assertTrue(np.array_equal(u_r1, u_r2))
        self.assertTrue(np.array_equal(u_q1, u_q2))

        # 5. P1-3: recursive custody covers full manifest chain + scaling & fullfield01 parity receipts + probe dep
        self.assertIn("experiments/zero_nn_e7_frontier/probe_e7c_name_alignment.py", DEPENDENCY_FILES)
        cust = verify_lock_and_custody(allow_dirty=True)
        self.assertGreaterEqual(cust["n_unique_inputs"], 110)


if __name__ == "__main__":
    unittest.main()
