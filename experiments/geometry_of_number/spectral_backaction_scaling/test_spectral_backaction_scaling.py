"""Unit & regression tests for Experiment R-J15 (spectral_backaction_scaling)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (  # noqa: E402
    build_6ch_bank,
    build_h_dense,
    build_h_sparse,
    canonical_arithmetic_potential,
    evaluate_gate2_scaling_clock,
    evaluate_gate3_homeostasis_clock,
    evaluate_gate4_spontaneous_ssb_clock,
    live_heisenberg_drives,
    ortho_smooth_potential,
    perm_to_dense,
    run_jm_metriplectic_ode,
    sff_dist_and_grad_phi,
    unfold_bulk_spectrum,
    verify_spot_checks_gate1,
)
from run import BUNDLE_FILES, compute_bundle_digests  # noqa: E402
from worlds import (  # noqa: E402
    CONFIRM_OCTAVES,
    CONFIRM_PRIMES,
    DEV_PRIMES,
    assert_disjoint_splits,
    get_prime_clock_tasks,
)


class TestSpectralBackactionScaling(unittest.TestCase):
    def test_splits_and_virgin_prime_disjointness(self) -> None:
        assert_disjoint_splits()
        self.assertEqual(len(DEV_PRIMES), 18)
        self.assertEqual(len(CONFIRM_PRIMES), 36)
        self.assertEqual([len(o) for o in CONFIRM_OCTAVES], [12, 12, 12])
        self.assertLess(max(DEV_PRIMES), 211)
        # Verify exact bit-for-bit equality with R-J14 canonical_arithmetic_potential on DEV primes
        rj14_dir = REPO_ROOT / "experiments/geometry_of_number/blind_adelic_spectral"
        prev_worlds = sys.modules.pop("worlds", None)
        sys.path.insert(0, str(rj14_dir))
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("rj14_physics", rj14_dir / "physics.py")
            rj14_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rj14_mod)
            for q in (71, 83, 97):
                np.testing.assert_array_equal(
                    canonical_arithmetic_potential(q),
                    rj14_mod.canonical_arithmetic_potential(q),
                )
        finally:
            sys.path.remove(str(rj14_dir))
            sys.modules.pop("worlds", None)
            if prev_worlds is not None:
                sys.modules["worlds"] = prev_worlds

    def test_sparse_and_permutation_identities_match_dense(self) -> None:
        q = 43
        v = ortho_smooth_potential(q, amp=1.2)
        perms, inv_perms, csrs, csrs_dag = build_6ch_bank(q)
        k = np.array([1.8, 1.9, 2.0, 0.3, 0.2, 0.1], dtype=np.float64)
        phis = np.array([0.3, -0.5, 0.7, 0.2, -0.1, 0.4], dtype=np.float64)
        h_d = build_h_dense(v, perms, k, phis)
        h_s = build_h_sparse(v, csrs, csrs_dag, k, phis).toarray()
        self.assertLessEqual(float(np.linalg.norm(h_d - h_s)), 1e-13)

        # Verify live_heisenberg_drives matches dense commutators
        c_sparse = live_heisenberg_drives(build_h_sparse(v, csrs, csrs_dag, k, phis), csrs)
        ht = h_d - (np.trace(h_d) / q) * np.eye(q)
        nh2 = float(np.sum(np.abs(ht) ** 2))
        c_dense = np.array([
            float(np.sum(np.abs(h_d @ perm_to_dense(p) - perm_to_dense(p) @ h_d) ** 2)) / (2.0 * nh2)
            for p in perms
        ])
        self.assertLessEqual(float(np.max(np.abs(c_sparse - c_dense))), 1e-13)

        # Verify analytical adaptive-bandwidth Hellmann-Feynman grad_phi matches central finite differences!
        s0, gp, _ = sff_dist_and_grad_phi(h_d, perms, inv_perms, k, phis)
        eps = 1e-6

        def sff_adaptive_tau(p_vec: np.ndarray) -> float:
            ev = np.linalg.eigvalsh(build_h_dense(v, perms, k, p_vec))
            tau_a = 0.55 * float(ev[-1] - ev[0]) / float(q)
            d = ev[:, None] - ev[None, :]
            return -float(np.sum(np.exp(-0.5 * (d / tau_a) ** 2))) / float(q)

        gp_fd = np.zeros(6)
        for idx in range(6):
            pp = phis.copy(); pp[idx] += eps
            pm = phis.copy(); pm[idx] -= eps
            gp_fd[idx] = (sff_adaptive_tau(pp) - sff_adaptive_tau(pm)) / (2.0 * eps)
        self.assertLessEqual(float(np.max(np.abs(gp - gp_fd))), 1e-7)

    def test_gate1_spot_checks_and_ode(self) -> None:
        sc = verify_spot_checks_gate1()
        self.assertLessEqual(sc["ortho_harm_err"], 1e-13)
        self.assertEqual(sc["smooth_bound_ok"], 1.0)
        self.assertLessEqual(sc["homeo_eq_resid"], 1e-12)
        self.assertEqual(sc["homeo_ok"], 1.0)
        self.assertLessEqual(sc["two_level_d1_err"], 1e-12)
        self.assertLessEqual(sc["two_level_d2_err"], 1e-6)
        self.assertEqual(sc["two_level_ssb_ok"], 1.0)
        self.assertLessEqual(sc["sff_inv_err"], 1e-13)
        self.assertEqual(sc["sff_bounds_ok"], 1.0)
        self.assertLessEqual(sc["pm_inv_err"], 1e-13)
        self.assertEqual(sc["pm_drift_ok"], 1.0)
        self.assertLessEqual(sc["collapse_var_zero"], 1e-28)
        self.assertEqual(sc["collapse_id_ok"], 1.0)
        self.assertLessEqual(sc["full_h3_sym_err"], 1e-13)
        self.assertGreaterEqual(sc["full_h3_trs_break"], 1.0)
        self.assertEqual(sc["wigner_order_ok"], 1.0)

        ode = run_jm_metriplectic_ode(11, 2200901)
        self.assertEqual(ode["work_auto"], 0.0)
        self.assertLessEqual(ode["norm_drift"], 1e-13)
        self.assertLessEqual(ode["bal_quarter"], 1e-5)
        self.assertEqual(ode["restore_diff"], 0.0)

    def test_gate2_scaling_clock_smoke(self) -> None:
        task = get_prime_clock_tasks(smoke=True)[0]
        row, arrs = evaluate_gate2_scaling_clock(task)
        self.assertEqual(len(row["canonical"]["rescaled_half"]), 6)
        self.assertEqual(len(row["ortho_smooth"]["rescaled_half"]), 6)
        for arr in arrs.values():
            self.assertTrue(np.all(np.isfinite(arr)))

    def test_gate3_closed_loop_homeostasis_smoke(self) -> None:
        task = get_prime_clock_tasks(smoke=True)[-1]  # q = 173
        row, _ = evaluate_gate3_homeostasis_clock(task)
        self.assertLessEqual(row["k_melted_max"], 1e-3)
        self.assertGreaterEqual(row["k_weyl_min"], 1.50)
        self.assertLessEqual(row["k_shift_max"], 1e-3)
        self.assertGreaterEqual(row["weyl_channel_purity"], 0.999)
        self.assertGreater(row["homeostasis_delta_k"], 0.18)
        self.assertGreater(row["homeostasis_delta_k"] - row["frozen_t0_delta_k"], 0.15)
        self.assertLessEqual(row["open_loop_adapt_diff"], 1e-12)

    def test_gate4_spontaneous_ssb_and_unfolding_smoke(self) -> None:
        task = get_prime_clock_tasks(smoke=True)[-1]  # q = 173
        row, arrs = evaluate_gate4_spontaneous_ssb_clock(task)
        self.assertLessEqual(row["grad_at_zero_norm"], 1e-12)
        self.assertGreaterEqual(row["trs_break_asc"], 2.0)
        self.assertLessEqual(row["trs_break_desc"], 0.15)
        self.assertLessEqual(abs(row["r_desc"] - row["living_sym"]["r_mean"]), 5e-3)
        self.assertEqual(row["ring_phi_updates"], 38)
        self.assertLessEqual(row["ring_fro_match_err"], 1e-12)
        self.assertGreater(row["s_spec_asc"], row["s_spec_sym"])
        self.assertGreater(row["living_sff_ascent"]["min_unfolded_diff"], 0.0)
        for arr in arrs.values():
            self.assertTrue(np.all(np.isfinite(arr)))
            _, _, md = unfold_bulk_spectrum(arr)
            self.assertGreater(md, 0.0)

    def test_lean_receipt_bundle_and_no_path_leaks(self) -> None:
        rec_p = REPO_ROOT / "experiments/geometry_of_number/spectral_backaction_scaling_proof/receipt.json"
        self.assertTrue(rec_p.exists())
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        self.assertEqual(rec["tier"], "PROVEN (Lean 4)")
        self.assertEqual(len(rec["dependencies"]), 10)
        dig = compute_bundle_digests()
        self.assertEqual(len(dig["files"]), len(BUNDLE_FILES))
        bad_prefix = "/" + "Users/"
        for rel in BUNDLE_FILES:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn(bad_prefix, txt, f"Local path leak in {rel}")


if __name__ == "__main__":
    unittest.main()
