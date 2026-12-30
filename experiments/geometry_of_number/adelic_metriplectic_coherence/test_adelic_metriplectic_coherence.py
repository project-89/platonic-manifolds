"""Unit tests for Experiment R-J13 (Adelic Metriplectic Coherence Ascent)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
PROOF_DIR = REPO_ROOT / "experiments" / "geometry_of_number" / "adelic_metriplectic_coherence_proof"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (  # noqa: E402
    consecutive_gap_ratio,
    evaluate_gate2_world,
    evaluate_gate3_world,
    evaluate_gate4_world,
    run_jm_metriplectic_ode,
    verify_first_laws_gate1,
)
from run import BUNDLE_FILES, compute_bundle_digests  # noqa: E402
from score import apply_holm_bonferroni, auroc_binary, exact_paired_sign_test  # noqa: E402
from worlds import (  # noqa: E402
    CONFIRM_GATE1_SEEDS,
    CONFIRM_GATE2_SEEDS,
    CONFIRM_GATE3_SEEDS,
    CONFIRM_GATE4_PRIMES,
    CONFIRM_GATE4_SEEDS,
    DEV_GATE1_SEEDS,
    DEV_GATE2_SEEDS,
    DEV_GATE3_SEEDS,
    DEV_GATE4_PRIMES,
    DEV_GATE4_SEEDS,
    generate_gate2_world,
    generate_gate3_world,
    generate_gate4_world,
)


class TestAdelicMetriplecticCoherence(unittest.TestCase):
    def test_seed_and_prime_split_disjointness(self) -> None:
        dev_seeds = set(DEV_GATE1_SEEDS + DEV_GATE2_SEEDS + DEV_GATE3_SEEDS + DEV_GATE4_SEEDS)
        conf_seeds = set(CONFIRM_GATE1_SEEDS + CONFIRM_GATE2_SEEDS + CONFIRM_GATE3_SEEDS + CONFIRM_GATE4_SEEDS)
        self.assertEqual(len(dev_seeds & conf_seeds), 0)
        self.assertTrue(all(s < 2_000_000 for s in dev_seeds))
        self.assertTrue(all(s >= 2_000_000 for s in conf_seeds))
        self.assertEqual(len(conf_seeds), 68)
        # Gate 4 primes strictly disjoint from each other and from exploratory 101..179
        self.assertEqual(len(set(DEV_GATE4_PRIMES) & set(CONFIRM_GATE4_PRIMES)), 0)
        self.assertTrue(all(q < 101 for q in DEV_GATE4_PRIMES))
        self.assertTrue(all(q >= 307 for q in CONFIRM_GATE4_PRIMES))

    def test_lean_receipt_and_bundle_integrity(self) -> None:
        receipt = json.loads((PROOF_DIR / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["tier"], "PROVEN (Lean 4)")
        self.assertEqual(len(receipt["dependencies"]), 12)
        allowed = {"propext", "Classical.choice", "Quot.sound"}
        for decl, axs in receipt["dependencies"].items():
            self.assertTrue(set(axs).issubset(allowed), f"Bad axioms on {decl}: {axs}")
        digests = compute_bundle_digests()
        self.assertEqual(len(digests["files"]), len(BUNDLE_FILES))
        self.assertEqual(len(digests["pre_run_bundle_sha256"]), 64)

    def test_gate1_first_laws_and_metriplectic_ode(self) -> None:
        fl = verify_first_laws_gate1()
        self.assertLessEqual(fl["weyl_unitary_and_commutator_err"], 1e-12)
        self.assertEqual(fl["normalizer_separation_ok"], 1.0)
        self.assertEqual(fl["qr_witness_ladder_and_scrambled_ok"], 1.0)
        self.assertLessEqual(fl["schur_rank_lift_err"], 1e-14)
        self.assertLessEqual(fl["carry_cocycle_wrap_err"], 1e-14)
        self.assertEqual(fl["adelic_clr_starvation_ok"], 1.0)
        self.assertLessEqual(fl["dft_and_gauss_sum_err"], 1e-12)
        self.assertLessEqual(fl["hamiltonian_symmetry_err"], 1e-14)
        self.assertGreater(fl["hamiltonian_chiral_trs_break"], 1e-2)
        self.assertLessEqual(fl["gap_ratio_invariance_err"], 1e-14)

        ode_prod = run_jm_metriplectic_ode(11, DEV_GATE1_SEEDS[1], dt=0.04, n_steps=80)
        ode_half = run_jm_metriplectic_ode(11, DEV_GATE1_SEEDS[1], dt=0.02, n_steps=160)
        ode_quar = run_jm_metriplectic_ode(11, DEV_GATE1_SEEDS[1], dt=0.01, n_steps=320)
        ode_eigh = run_jm_metriplectic_ode(11, DEV_GATE1_SEEDS[1], dt=0.005, n_steps=640)
        self.assertEqual(ode_prod["work_auto"], 0.0)
        self.assertLessEqual(ode_prod["norm_drift"], 1e-12)
        self.assertGreater(ode_prod["min_df_m"], 1e-5)
        self.assertLessEqual(ode_quar["bal_err"], 1e-4)
        self.assertEqual(ode_prod["restore_diff"], 0.0)
        err_half_k = float(np.max(np.abs(ode_half["k_final"] - ode_eigh["k_final"])))
        err_quar_k = float(np.max(np.abs(ode_quar["k_final"] - ode_eigh["k_final"])))
        self.assertLessEqual(err_quar_k / max(err_half_k, 1e-15), 0.30)
        err_half_psi = float(np.linalg.norm(ode_half["psi_final"] - ode_eigh["psi_final"]))
        err_quar_psi = float(np.linalg.norm(ode_quar["psi_final"] - ode_eigh["psi_final"]))
        self.assertLessEqual(err_quar_psi / max(err_half_psi, 1e-15), 0.30)

    def test_gate2_zero_relchain_artin_and_honest_ablations(self) -> None:
        w = generate_gate2_world(DEV_GATE2_SEEDS[0])
        row, _ = evaluate_gate2_world(w)
        liv = row["living_adelic_artin_clr"]
        self.assertGreaterEqual(liv["norm_auroc"], 0.99)
        self.assertGreaterEqual(liv["artin_f1"], 0.99)
        self.assertGreaterEqual(liv["artin_purity"], 0.95)
        self.assertEqual(row["d17_witness_gain"], 0.0)
        self.assertGreater(liv["composite_score"], row["frozen_k_arm"]["composite_score"])
        self.assertGreater(liv["composite_score"], row["simple_leaky_arm"]["composite_score"])

    def test_gate3_schur_vs_additive_and_wrap_separation(self) -> None:
        w0 = generate_gate3_world(DEV_GATE3_SEEDS[0])
        w1 = generate_gate3_world(DEV_GATE3_SEEDS[1])
        # Zero target leakage via apparatus bandwidth sigma_r
        self.assertEqual(w0.sigma_r, w1.sigma_r)
        row, _ = evaluate_gate3_world(w0)
        liv = row["living_adelic_schur_clr"]
        add = row["additive_sum_clr"]
        self.assertEqual(row["eval_count"], 96)
        self.assertEqual(liv["exact"], 1.0)
        self.assertGreaterEqual(liv["bond_purity"], 0.95)
        self.assertGreater(liv["bond_purity"], add["bond_purity"] + 0.50)

    def test_gate4_deterministic_symmetries_and_clr_switch(self) -> None:
        w = generate_gate4_world(DEV_GATE4_SEEDS[0], 0, smoke=True)
        row, _ = evaluate_gate4_world(w)
        self.assertLessEqual(row["herm_err"], 1e-13)
        self.assertLessEqual(row["trs_sym_err_goe"], 1e-13)
        self.assertGreaterEqual(row["trs_break_gue"], 1.0)
        self.assertLessEqual(row["k_melted"], 1e-3)
        self.assertGreaterEqual(row["k_living"], 2.0)
        self.assertLessEqual(row["r_commuting_circ_amp_matched"], 0.05)
        self.assertLessEqual(row["endpoint_equiv_diff"], 1e-12)

    def test_gap_ratio_and_holm_statistics(self) -> None:
        r_deg = consecutive_gap_ratio(np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]), 0.0, 1.0)
        self.assertEqual(r_deg, 0.0)
        self.assertEqual(auroc_binary(np.array([3.0, 2.0, 1.0]), np.array([True, False, False])), 1.0)
        res = exact_paired_sign_test([1.0] * 16, [0.0] * 16)
        self.assertAlmostEqual(res["p_raw"], 1.0 / (2 ** 16), places=15)
        holm = apply_holm_bonferroni({"t1": res, "t2": res}, alpha=0.01)
        self.assertTrue(holm["t1"]["pass"] and holm["t2"]["pass"])

    def test_no_local_path_leaks_in_bundle(self) -> None:
        banned = ("/" + "Users/", "/" + "home/")
        for rel in BUNDLE_FILES:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for pat in banned:
                self.assertNotIn(pat, txt, f"Local path leak in {rel}")


if __name__ == "__main__":
    unittest.main()
