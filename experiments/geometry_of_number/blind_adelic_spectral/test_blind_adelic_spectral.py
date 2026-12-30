"""Unit tests for Experiment R-J14 (Blind Adelic Schur Interference & Spectral Universality)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
PROOF_DIR = REPO_ROOT / "experiments" / "geometry_of_number" / "blind_adelic_spectral_proof"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (  # noqa: E402
    _detect_discrete_peaks,
    evaluate_gate2_blind_world,
    evaluate_gate3_blind_multi_world,
    evaluate_gate4_spectral_clock,
    run_jm_metriplectic_ode,
    verify_spot_checks_gate1,
)
from run import BUNDLE_FILES, compute_bundle_digests  # noqa: E402
from score import apply_holm_bonferroni, exact_paired_sign_test  # noqa: E402
from worlds import (  # noqa: E402
    BLIND_WINDOW_W,
    CONFIRM_GATE1_ODE_SEEDS,
    CONFIRM_GATE2_SEEDS,
    CONFIRM_GATE3_SEEDS,
    CONFIRM_GATE4_PRIMES,
    DEV_GATE1_ODE_SEEDS,
    DEV_GATE2_SEEDS,
    DEV_GATE3_SEEDS,
    DEV_GATE4_PRIMES,
    _feasible_gate3_jammers,
    generate_gate2_blind_world,
    generate_gate3_blind_world,
    generate_gate4_clock,
)


class TestBlindAdelicSpectral(unittest.TestCase):
    def test_splits_and_prime_disjointness(self) -> None:
        dev = set(DEV_GATE1_ODE_SEEDS + DEV_GATE2_SEEDS + DEV_GATE3_SEEDS)
        conf = set(CONFIRM_GATE1_ODE_SEEDS + CONFIRM_GATE2_SEEDS + CONFIRM_GATE3_SEEDS)
        self.assertEqual(len(dev & conf), 0)
        self.assertTrue(all(s < 2_100_000 for s in dev))
        self.assertTrue(all(s >= 2_100_000 for s in conf))
        # Gate 4 primes strictly > 500 (disjoint from DEV, exploratory 101..179, R-J13 307..397, and Artin <= 479)
        self.assertEqual(len(CONFIRM_GATE4_PRIMES), 24)
        self.assertEqual(len(set(DEV_GATE4_PRIMES) & set(CONFIRM_GATE4_PRIMES)), 0)
        self.assertTrue(all(q < 101 for q in DEV_GATE4_PRIMES))
        self.assertTrue(all(q >= 503 for q in CONFIRM_GATE4_PRIMES))

    def test_lean_receipt_and_bundle_integrity(self) -> None:
        receipt = json.loads((PROOF_DIR / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["tier"], "PROVEN (Lean 4)")
        self.assertEqual(len(receipt["dependencies"]), 10)
        allowed = {"propext", "Classical.choice", "Quot.sound"}
        for decl, axs in receipt["dependencies"].items():
            self.assertTrue(set(axs).issubset(allowed), f"Bad axioms on {decl}: {axs}")
        digests = compute_bundle_digests()
        self.assertEqual(len(digests["files"]), len(BUNDLE_FILES))
        self.assertEqual(len(digests["pre_run_bundle_sha256"]), 64)

    def test_gate1_spot_checks_and_coupled_ode(self) -> None:
        sc = verify_spot_checks_gate1()
        self.assertEqual(sc["am_gm_window_ok"], 1.0)
        self.assertLessEqual(sc["full_h3_symmetry_err"], 1e-14)
        self.assertGreater(sc["full_h3_chiral_trs_break"], 1.0)
        self.assertLessEqual(sc["mixed_6ch_commutator_err"], 1e-14)
        self.assertEqual(sc["wigner_repulsion_order_ok"], 1.0)
        self.assertLessEqual(sc["number_variance_picket_err"], 1e-14)

        r_prod = run_jm_metriplectic_ode(11, DEV_GATE1_ODE_SEEDS[0], dt=0.04, n_steps=80)
        r_half = run_jm_metriplectic_ode(11, DEV_GATE1_ODE_SEEDS[0], dt=0.02, n_steps=160)
        r_quar = run_jm_metriplectic_ode(11, DEV_GATE1_ODE_SEEDS[0], dt=0.01, n_steps=320)
        r_eigh = run_jm_metriplectic_ode(11, DEV_GATE1_ODE_SEEDS[0], dt=0.005, n_steps=640)
        self.assertEqual(r_prod["work_auto"], 0.0)
        self.assertLessEqual(r_prod["norm_drift"], 1e-12)
        self.assertLessEqual(r_quar["bal_err"], 1e-4)
        self.assertEqual(r_prod["restore_diff"], 0.0)
        self.assertLessEqual(
            float(np.max(np.abs(r_quar["k_final"] - r_eigh["k_final"])))
            / max(float(np.max(np.abs(r_half["k_final"] - r_eigh["k_final"]))), 1e-15),
            0.30,
        )
        self.assertLessEqual(
            float(np.linalg.norm(r_quar["psi_final"] - r_eigh["psi_final"]))
            / max(float(np.linalg.norm(r_half["psi_final"] - r_eigh["psi_final"])), 1e-15),
            0.30,
        )

    def test_gate2_blind_contiguous_window_and_amgm_point_advantage(self) -> None:
        w = generate_gate2_blind_world(DEV_GATE2_SEEDS[0])
        self.assertEqual(w.window_width, BLIND_WINDOW_W)
        row, _ = evaluate_gate2_blind_world(w)
        self.assertEqual(row["eval_count"], 2400)
        self.assertEqual(row["living_blind_schur_clr"]["exact"], 1.0)
        self.assertGreaterEqual(row["living_blind_schur_clr"]["bond_purity"], 0.95)
        self.assertEqual(row["additive_sum_clr"]["exact"], 0.0)

    def test_gate3_blind_multi_target_superposition(self) -> None:
        # Regression test for P1-1: infeasible offset pair (900, 1480) has zero feasible jammers and is cleanly rejected
        self.assertEqual(_feasible_gate3_jammers(100000, 100900, 101480), [])
        # Regression test for P1-2: broad unimodal Gaussian + plateau produce exactly 1 local maximum (no shoulder FPs)
        x = np.arange(2400, dtype=np.float64)
        broad_gauss = np.exp(-(((x - 1200.0) / 80.0) ** 2))
        self.assertEqual(_detect_discrete_peaks(broad_gauss, 100000), [101200])
        plateau = broad_gauss.copy()
        plateau[1198:1203] = 1.0
        self.assertEqual(_detect_discrete_peaks(plateau, 100000), [101200])

        w = generate_gate3_blind_world(DEV_GATE3_SEEDS[0])
        row, _ = evaluate_gate3_blind_multi_world(w)
        self.assertEqual(row["eval_count"], 2400)
        self.assertEqual(row["living_blind_schur_clr"]["exact_both"], 1.0)
        self.assertGreaterEqual(row["living_blind_schur_clr"]["bond_purity"], 0.95)
        self.assertGreater(
            row["living_blind_schur_clr"]["target_f1"],
            row["additive_sum_clr"]["target_f1"],
        )

    def test_gate4_mixed_purification_and_multi_rmt(self) -> None:
        row, _ = evaluate_gate4_spectral_clock(generate_gate4_clock(0, smoke=True))
        self.assertLessEqual(row["k_shift_max"], 1e-3)
        self.assertGreaterEqual(row["k_weyl_min"], 2.0)
        self.assertGreaterEqual(row["weyl_channel_purity"], 0.9999)
        self.assertLessEqual(row["endpoint_equiv_diff"], 1e-12)
        self.assertLessEqual(row["herm_err"], 1e-13)
        self.assertLessEqual(row["trs_sym_err_goe"], 1e-13)
        self.assertGreaterEqual(row["trs_break_gue"], 1.0)
        self.assertGreater(row["living_gue"]["min_unfolded_diff"], 0.0)

    def test_holm_and_no_path_leaks(self) -> None:
        res = exact_paired_sign_test([1.0] * 24, [0.0] * 24)
        self.assertAlmostEqual(res["p_raw"], 1.0 / (2 ** 24), places=15)
        holm = apply_holm_bonferroni({"a": res, "b": res}, alpha=0.01)
        self.assertTrue(holm["a"]["pass"] and holm["b"]["pass"])
        banned = ("/" + "Users/", "/" + "home/")
        for rel in BUNDLE_FILES:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for pat in banned:
                self.assertNotIn(pat, txt, f"Path leak in {rel}")


if __name__ == "__main__":
    unittest.main()
