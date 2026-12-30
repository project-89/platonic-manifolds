"""Unit tests for Experiment R-J16 (crt_invariant_compression_wall)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (
    PHIS_REF,
    build_compression_basis,
    build_h_dense,
    build_h_sparse,
    build_weyl_bank,
    dft_matrix_exact,
    evaluate_ring_clock,
    live_heisenberg_drives_sparse,
    ortho_smooth_potential,
    perm_to_dense,
    run_jm_metriplectic_ode,
    sff_dist_and_grad_phi_dense_ops,
    sff_dist_and_grad_phi_perm,
    sff_dist_value,
    to_fourier_basis,
    verify_spot_checks_gate1,
)
from run import BUNDLE_FILES, compute_bundle_sha
from worlds import (
    CONFIRM_BAND1_COMPOSITES,
    CONFIRM_BAND2_COMPOSITES,
    CONFIRM_COMP_B,
    CONFIRM_COMP_M,
    DEV_BAND1_COMPOSITES,
    DEV_BAND2_COMPOSITES,
    DEV_COMP_B,
    DEV_COMP_M,
    assert_disjoint_splits,
    get_ring_tasks,
)


class TestCrtInvariantCompressionWall(unittest.TestCase):
    def test_splits_disjointness_and_obstruction_premises(self) -> None:
        assert_disjoint_splits()
        confirm_tasks = get_ring_tasks(smoke=False)
        dev_tasks = get_ring_tasks(smoke=True)
        self.assertEqual(len(confirm_tasks), 45)
        self.assertEqual(len(dev_tasks), 26)
        self.assertEqual(len(CONFIRM_BAND1_COMPOSITES), 10)
        self.assertEqual(len(CONFIRM_BAND2_COMPOSITES), 10)
        self.assertEqual(len(DEV_BAND1_COMPOSITES), 6)
        self.assertEqual(len(DEV_BAND2_COMPOSITES), 6)
        self.assertEqual(CONFIRM_COMP_M, 2 * CONFIRM_COMP_B + 1)
        self.assertEqual(DEV_COMP_M, 2 * DEV_COMP_B + 1)

    def test_dft_sparse_and_adaptive_hellmann_feynman_gradients(self) -> None:
        n = 77  # 7 * 11, coprime to 2,3,5 -> use n = 143 = 11 * 13 (coprime to 2,3,5,7)
        n = 143
        v = ortho_smooth_potential(n, amp=0.6)
        perms, inv_perms, csrs, csrs_dag = build_weyl_bank(n)
        k = np.array([1.2, 1.4, 1.6, 1.8], dtype=np.float64)
        phis = np.array([0.3, -0.4, 0.5, -0.2], dtype=np.float64)
        h_d = build_h_dense(v, perms, k, phis)
        h_s = build_h_sparse(v, csrs, csrs_dag, k, phis).toarray()
        self.assertLessEqual(float(np.linalg.norm(h_d - h_s)), 1e-13)

        # Verify fast FFT to_fourier_basis matches explicit F^H H F
        F = dft_matrix_exact(n)
        self.assertLessEqual(float(np.linalg.norm(to_fourier_basis(h_d) - F.conj().T @ h_d @ F)), 1e-12)

        # Regression test for P1-1: mod-reduced DFT unitarity & M = 25 mirror-degeneracy precision on DEV ring n = 299
        n_reg = 299
        F_reg = dft_matrix_exact(n_reg)
        self.assertLessEqual(float(np.linalg.norm(F_reg.conj().T @ F_reg - np.eye(n_reg))), 1e-12)
        perms_reg, _, _, _ = build_weyl_bank(n_reg)
        h_ref_reg = build_h_dense(np.zeros(n_reg), perms_reg, np.full(4, 1.8), np.array(PHIS_REF))
        Q_f25 = build_compression_basis(n_reg, 25, "fourier", h_ref_reg, haar_seed=0)
        u_f25 = [Q_f25[p, :].conj().T @ Q_f25 for p in perms_reg]
        hc_f25 = sum(
            (10.0 / 8.0) * np.exp(1j * PHIS_REF[i]) * u_f25[i]
            + (10.0 / 8.0) * np.exp(-1j * PHIS_REF[i]) * u_f25[i].conj().T
            for i in range(4)
        )
        ev_f25 = np.sort(np.linalg.eigvalsh(hc_f25))
        # Under Theorem 4 (8 * 12 = 96 < 299), the 12 positive and 12 negative frequencies form 12 exact mirror pairs
        # (plus 1 isolated k = 0 eigenvalue); verify every exact mirror pair gap is <= 1e-13!
        pair_gaps = np.sort(np.diff(ev_f25))[:11]
        self.assertLessEqual(float(np.max(pair_gaps)), 1e-13)

        # Verify sparse live Heisenberg drive matches dense commutators
        c_sp = live_heisenberg_drives_sparse(build_h_sparse(v, csrs, csrs_dag, k, phis), csrs)
        ht = h_d - (np.trace(h_d) / n) * np.eye(n)
        nh2 = float(np.sum(np.abs(ht) ** 2))
        c_dn = np.array([
            float(np.sum(np.abs(h_d @ perm_to_dense(p) - perm_to_dense(p) @ h_d) ** 2)) / (2.0 * nh2)
            for p in perms
        ])
        self.assertLessEqual(float(np.max(np.abs(c_sp - c_dn))), 1e-13)

        # Verify adaptive-tau Hellmann-Feynman perm gradient against central finite differences
        _, gp, _ = sff_dist_and_grad_phi_perm(h_d, perms, inv_perms, k, phis)
        eps = 1e-6
        gp_fd = np.zeros(4)
        for idx in range(4):
            pp = phis.copy(); pp[idx] += eps
            pm = phis.copy(); pm[idx] -= eps
            gp_fd[idx] = (
                sff_dist_value(np.linalg.eigvalsh(build_h_dense(v, perms, k, pp)))
                - sff_dist_value(np.linalg.eigvalsh(build_h_dense(v, perms, k, pm)))
            ) / (2.0 * eps)
        self.assertLessEqual(float(np.max(np.abs(gp - gp_fd))), 1e-7)

        # Verify adaptive-tau dense compressed-operator gradient against central finite differences
        Q = build_compression_basis(n, 15, "block", h_d, haar_seed=12345)
        u_ops = [Q[p, :].conj().T @ Q for p in perms]
        hc = sum(
            (k[i] / 8.0) * np.exp(1j * phis[i]) * u_ops[i]
            + (k[i] / 8.0) * np.exp(-1j * phis[i]) * u_ops[i].conj().T
            for i in range(4)
        )
        _, gp_c, _ = sff_dist_and_grad_phi_dense_ops(hc, u_ops, k, phis)
        gp_c_fd = np.zeros(4)
        for idx in range(4):
            pp = phis.copy(); pp[idx] += eps
            pm = phis.copy(); pm[idx] -= eps
            hp_c = sum((k[i] / 8.0) * np.exp(1j * pp[i]) * u_ops[i] + (k[i] / 8.0) * np.exp(-1j * pp[i]) * u_ops[i].conj().T for i in range(4))
            hm_c = sum((k[i] / 8.0) * np.exp(1j * pm[i]) * u_ops[i] + (k[i] / 8.0) * np.exp(-1j * pm[i]) * u_ops[i].conj().T for i in range(4))
            gp_c_fd[idx] = (sff_dist_value(np.linalg.eigvalsh(hp_c)) - sff_dist_value(np.linalg.eigvalsh(hm_c))) / (2.0 * eps)
        self.assertLessEqual(float(np.max(np.abs(gp_c - gp_c_fd))), 1e-7)

    def test_gate1_spot_checks_and_ode(self) -> None:
        sc = verify_spot_checks_gate1()
        self.assertEqual(sc["gcd_inv_ok"], 1.0)
        self.assertLessEqual(sc["crt_partition_err"], 1e-13)
        self.assertEqual(sc["pocket_bound_ok"], 1.0)
        self.assertLessEqual(sc["dft_weyl_err"], 1e-11)
        self.assertLessEqual(sc["offblock_leak_err"], 1e-11)
        self.assertLessEqual(sc["low_freq_wrap_blind_err"], 1e-11)
        self.assertLessEqual(sc["unit_krylov_pocket_leak"], 1e-11)
        self.assertEqual(sc["nyquist_wall_ok"], 1.0)
        self.assertGreater(sc["smooth_bridge_leak"], 1e-2)
        self.assertLessEqual(sc["prime_coset_leak"], 1e-11)

        ode = run_jm_metriplectic_ode(35, 2300903)
        self.assertEqual(ode["work_auto"], 0.0)
        self.assertLessEqual(ode["norm_drift"], 1e-13)
        self.assertLessEqual(ode["bal_quarter"], 1e-5)
        self.assertLessEqual(ode["bal_prod"], 2e-4)
        self.assertEqual(ode["restore_diff"], 0.0)

    def test_single_composite_and_prime_dev_smoke(self) -> None:
        tasks = get_ring_tasks(smoke=True)
        # First Band 1 composite (143) and first Band 1 prime (149)
        t_comp = tasks[0]
        t_prime = tasks[6]
        row_c, arr_c = evaluate_ring_clock(t_comp)
        row_p, arr_p = evaluate_ring_clock(t_prime)
        self.assertLessEqual(row_c["gate2"]["offblock_leak"], 1e-12)
        self.assertGreaterEqual(row_c["gate2"]["k_mean"], 1.0)
        self.assertGreaterEqual(row_p["gate2"]["k_mean"], 1.0)
        self.assertLessEqual(row_c["gate4"]["modes"]["fourier"]["mag_graph_diff"], 1e-12)
        self.assertLessEqual(row_c["gate4"]["modes"]["krylov_smooth"]["pocket_overlap"], 1e-12)
        for arr in list(arr_c.values()) + list(arr_p.values()):
            self.assertTrue(np.all(np.isfinite(arr)))

    def test_lean_receipt_bundle_and_no_path_leaks(self) -> None:
        bsha, files = compute_bundle_sha()
        self.assertEqual(len(bsha), 64)
        self.assertEqual(len(files), len(BUNDLE_FILES))
        receipt_p = REPO_ROOT / "experiments/geometry_of_number/crt_invariant_compression_wall_proof/receipt.json"
        receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
        self.assertEqual(receipt["tier"], "PROVEN (Lean 4)")
        self.assertEqual(len(receipt["dependencies"]), 10)
        bad_prefix = "/" + "Users" + "/"
        for rel in BUNDLE_FILES:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(bad_prefix, txt, f"Workstation path leak in {rel}")


if __name__ == "__main__":
    unittest.main()
