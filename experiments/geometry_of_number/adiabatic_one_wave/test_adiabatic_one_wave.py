"""Unit, invariant, isolation, and import-coverage regression suite for Experiment R-X17."""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.adiabatic_one_wave.physics import (
    AdiabaticOneWaveParams,
    demodulate_and_grad,
    eval_total_F,
    make_init_bundle,
    run_adiabatic_one_wave,
    verify_frechet_gradients,
)
from experiments.geometry_of_number.adiabatic_one_wave.run import (
    BUNDLE_FILES,
    STATE_KEYS,
    _measure_gauge_invariance,
    _roundtrip_npz,
    compute_bundle_digests,
)
from experiments.geometry_of_number.adiabatic_one_wave.score import (
    apply_holm,
    evaluate_all_gates,
    paired_test,
)
from experiments.geometry_of_number.adiabatic_one_wave.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    GATE1_Z30_SEEDS,
    GATE1_Z42_SEEDS,
    GATE2_Z30_DISJOINT_25_SEEDS,
    GATE3_Z30_DISJOINT_35_SEEDS,
    GATE4_Z42_DISJOINT_25_SEEDS,
    assert_disjoint_splits,
    assert_strictly_disjoint_clues,
    make_disjoint_z30_world,
    make_disjoint_z42_world,
)


class TestAdiabaticOneWave(unittest.TestCase):
    def test_01_disjoint_seed_splits_and_bundle_import_coverage(self):
        assert_disjoint_splits()
        self.assertEqual(len(ALL_PRODUCTION_SEEDS), 78)
        self.assertEqual(len(DEV_SEEDS), 10)
        self.assertEqual(len(BUNDLE_FILES), 14)
        per_file, digest = compute_bundle_digests(REPO_ROOT)
        self.assertEqual(len(per_file), 14)
        self.assertEqual(len(digest), 64)

        # AST import-coverage guard: every local experiments.* module (and existing ancestor
        # package __init__.py) imported by adiabatic_one_wave/*.py must appear in BUNDLE_FILES!
        pkg_dir = REPO_ROOT / "experiments" / "geometry_of_number" / "adiabatic_one_wave"
        bundle_set = set(BUNDLE_FILES)
        for py_path in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(py_path.read_text())
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                for mod in mods:
                    if mod.startswith("experiments."):
                        parts = mod.split(".")
                        rel_py = "/".join(parts) + ".py"
                        if (REPO_ROOT / rel_py).exists():
                            self.assertIn(rel_py, bundle_set, f"Imported module {rel_py} missing from BUNDLE_FILES")
                        for k in range(1, len(parts)):
                            init_rel = "/".join(parts[:k]) + "/__init__.py"
                            if (REPO_ROOT / init_rel).exists():
                                self.assertIn(init_rel, bundle_set, f"Ancestor package {init_rel} missing from BUNDLE_FILES")

    def test_02_strict_zero_overlap_and_exact_lies_across_dev_and_structural_splits(self):
        # Verify structural production seed splits WITHOUT instantiating production worlds pre-run
        # (production worlds enforce assert_strictly_disjoint_clues on construction during production).
        self.assertEqual(len(GATE1_Z30_SEEDS), 3)
        self.assertEqual(len(GATE1_Z42_SEEDS), 3)
        self.assertEqual(len(GATE2_Z30_DISJOINT_25_SEEDS), 24)
        self.assertEqual(len(GATE3_Z30_DISJOINT_35_SEEDS), 24)
        self.assertEqual(len(GATE4_Z42_DISJOINT_25_SEEDS), 24)
        self.assertTrue(set(ALL_PRODUCTION_SEEDS).isdisjoint(set(DEV_SEEDS)))
        for s in DEV_SEEDS:
            w30_25 = make_disjoint_z30_world(s, 0.25, 0.25)
            assert_strictly_disjoint_clues(w30_25)
            self.assertEqual(len(w30_25.wave_held_sites), 6)
            w30_35 = make_disjoint_z30_world(s, 0.35, 0.25)
            assert_strictly_disjoint_clues(w30_35)
            self.assertEqual(len(w30_35.wave_held_sites), 6)
            w42_25 = make_disjoint_z42_world(s, 0.25, 0.25)
            assert_strictly_disjoint_clues(w42_25)
            self.assertEqual(len(w42_25.wave_held_sites), 8)

    def test_03_lean_receipt_matches_proof_source(self):
        proof_dir = REPO_ROOT / "experiments" / "geometry_of_number" / "adiabatic_one_wave_proof"
        lean_src = proof_dir / "AdiabaticOneWave.lean"
        receipt = json.loads((proof_dir / "receipt.json").read_text())
        self.assertEqual(receipt["tier"], "PROVEN (Lean 4)")
        self.assertEqual(receipt["required_foundation"], "18f6765b378fb3f6eda61cf53f9e10a4984bac7b")
        self.assertEqual(receipt["sha256"], hashlib.sha256(lean_src.read_bytes()).hexdigest())
        self.assertEqual(len(receipt["dependencies"]), 10)
        allowed = {"propext", "Classical.choice", "Quot.sound"}
        for decl, axs in receipt["dependencies"].items():
            self.assertTrue(set(axs).issubset(allowed), f"Disallowed axiom on {decl}: {axs}")

    def test_04_frechet_gradients_exact_d8_d12_and_zero_omega(self):
        for D in (8, 12):
            res = verify_frechet_gradients(D=D, W=10)
            self.assertLessEqual(max(res.values()), 1e-8)
        rng = np.random.default_rng(917)
        x = rng.normal(0.0, 1.0, size=(1, 8))
        Q = rng.normal(0.0, 1.0, size=(1, 8, 8))
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        Wp = np.ones((1, 8, 8)) - np.eye(8)[None, :, :]
        _, _, _, _, gOm = demodulate_and_grad(x, Q, np.zeros((1, 8, 8)), Wp)
        dA = rng.normal(0.0, 1.0, size=(1, 8, 8))
        dOm = 0.5 * (dA - np.swapaxes(dA, -1, -2))
        eps = 1e-6
        _, cp, _, _, _ = demodulate_and_grad(x, Q, eps * dOm, Wp)
        _, cm, _, _, _ = demodulate_and_grad(x, Q, -eps * dOm, Wp)
        fd = (0.5 * float(np.sum(Wp * cp)) - 0.5 * float(np.sum(Wp * cm))) / (2 * eps)
        an = float(np.sum(gOm * dOm))
        self.assertLessEqual(abs(fd - an) / max(1.0, abs(an)), 1e-8)

    def test_05_window_active_std_chain_rule_and_held_site_isolation(self):
        w = make_disjoint_z30_world(DEV_SEEDS[0], 0.25, 0.25)
        params = AdiabaticOneWaveParams(R_batch=1)
        rng = np.random.default_rng(1705)
        ib = make_init_bundle(rng, 1, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
        # 1. Verify exact 1-step gradient of window-active F_total at t=66.0 (during adiabatic RG widening!)
        #    along BOTH training-only centered direction AND held-only direction.
        t_win = 66.0
        dt_small = 1e-6
        res0 = run_adiabatic_one_wave(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave_reaw", init_bundle=ib,
            start_time=t_win, n_steps=1, dt_override=dt_small, wave_site_mask=w.wave_train_mask,
        )
        dx_step = res0["x_all"] - ib["x"]
        gx_est = dx_step / (dt_small * params.eta_u_for(w.W))
        eps = 1e-6
        tr_idx = np.flatnonzero(w.wave_train_mask)
        mu_tr = np.mean(ib["x"][:, tr_idx], axis=1, keepdims=True)
        x_c_tr = (ib["x"] - mu_tr) * w.wave_train_mask.astype(np.float64)[None, :]
        x_c_tr /= np.linalg.norm(x_c_tr)
        dx_held = np.zeros_like(ib["x"])
        dx_held[:, w.wave_held_sites] = rng.normal(0.0, 1.0, size=(1, len(w.wave_held_sites)))
        dx_held /= np.linalg.norm(dx_held)

        from experiments.geometry_of_number.prime_ladder_phase.physics import degree_scaled_gd
        gd_f = degree_scaled_gd(w.W, len(w.fi_edges), params.r, params.alpha_eq)
        sig_t = params.sigma_cold_for(w.W)
        u_rg = 0.5 * (1.0 - math.cos(math.pi * (t_win - 62.0) / 12.0))
        m_rg = float(w.W) ** u_rg
        wg = 0.05 + 0.95 * (0.5 * (1.0 - math.cos(math.pi * (t_win - 62.0) / 16.0)))
        for direction in (x_c_tr, dx_held):
            Fp, _, _, _ = eval_total_F(
                ib["x"] + eps * direction, ib["y"], ib["lam"], ib["bt"], ib["Q"], ib["R"], ib["Omega"],
                ib["K_ar"], ib["K_fi"], ib["K_wave"], w.ar_edges, w.fi_edges, w.M_fi, params,
                sig_t, gd_f, wg, 1.0, None, m_rg, w.wave_train_mask,
            )
            Fm, _, _, _ = eval_total_F(
                ib["x"] - eps * direction, ib["y"], ib["lam"], ib["bt"], ib["Q"], ib["R"], ib["Omega"],
                ib["K_ar"], ib["K_fi"], ib["K_wave"], w.ar_edges, w.fi_edges, w.M_fi, params,
                sig_t, gd_f, wg, 1.0, None, m_rg, w.wave_train_mask,
            )
            fd = float((Fp[0] - Fm[0]) / (2 * eps))
            an = float(np.sum(gx_est * direction))
            self.assertLessEqual(abs(fd - an) / max(1.0, abs(an)), 1e-5)

        # 2. Strict held-site isolation across ALL three wave modes (main, shuffled, frozen_kw_sham)
        #    BOTH during active window widening (t=66, win_alpha=1.0) AND post-window (t=82, win_alpha=0.0):
        #    - Perturbing held x OR flipping held Q changes F_wave by EXACTLY 0.0!
        #    - Direct held-x and held-Q wave forces vanish to first order (drift/dt scales as O(dt), shrinking 10x at dt/10)!
        #    - Carrier mobility / dOmega/dt has ZERO first-order dependence on held x!
        ib_pert = {k: v.copy() for k, v in ib.items()}
        ib_pert["x"][:, w.wave_held_sites] += 0.75 * rng.normal(0.0, 1.0, size=(1, len(w.wave_held_sites)))
        ib_pert["Q"][:, w.wave_held_sites, :] *= -1.0

        for mode in ("one_wave_reaw", "shuffled_reaw", "frozen_kw_sham"):
            perm_w = None
            if mode != "one_wave_reaw":
                rng_s = np.random.default_rng(12345 ^ 0x5A5A5A5A)
                perm_w = np.arange(w.W, dtype=np.int64)
                perm_w[tr_idx] = rng_s.permutation(tr_idx).astype(np.int64)
                self.assertTrue(np.array_equal(perm_w[w.wave_held_sites], w.wave_held_sites))
            for wg_t, wa_t, m_t in ((wg, 1.0, m_rg), (1.0, 0.0, 1.0)):
                _, _, _, Fw1 = eval_total_F(
                    ib["x"], ib["y"], ib["lam"], ib["bt"], ib["Q"], ib["R"], ib["Omega"],
                    ib["K_ar"], ib["K_fi"], ib["K_wave"], w.ar_edges, w.fi_edges, w.M_fi, params,
                    sig_t, gd_f, wg_t, wa_t, perm_w, m_t, w.wave_train_mask,
                )
                _, _, _, Fw2 = eval_total_F(
                    ib_pert["x"], ib_pert["y"], ib_pert["lam"], ib_pert["bt"], ib_pert["Q"], ib_pert["R"], ib_pert["Omega"],
                    ib_pert["K_ar"], ib_pert["K_fi"], ib_pert["K_wave"], w.ar_edges, w.fi_edges, w.M_fi, params,
                    sig_t, gd_f, wg_t, wa_t, perm_w, m_t, w.wave_train_mask,
                )
                self.assertEqual(float(abs(Fw1[0] - Fw2[0])), 0.0)

            for t_check in (t_win, 82.0):
                rates_x, rates_q, rates_om = [], [], []
                for dt_c in (1e-4, 1e-5):
                    r_dec = run_adiabatic_one_wave(
                        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                        params, mode="decoupled_reaw", seed=12345, init_bundle=ib,
                        start_time=t_check, n_steps=1, dt_override=dt_c, wave_site_mask=w.wave_train_mask,
                    )
                    r_wav = run_adiabatic_one_wave(
                        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                        params, mode=mode, seed=12345, init_bundle=ib,
                        start_time=t_check, n_steps=1, dt_override=dt_c, wave_site_mask=w.wave_train_mask,
                    )
                    r_wav_p = run_adiabatic_one_wave(
                        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                        params, mode=mode, seed=12345, init_bundle=ib_pert,
                        start_time=t_check, n_steps=1, dt_override=dt_c, wave_site_mask=w.wave_train_mask,
                    )
                    rates_x.append(float(np.max(np.abs((r_wav["x_all"] - r_dec["x_all"])[:, w.wave_held_sites]))) / dt_c)
                    rates_q.append(float(np.max(np.abs((r_wav["Q_all"] - r_dec["Q_all"])[:, w.wave_held_sites, :]))) / dt_c)
                    rates_om.append(float(np.max(np.abs(r_wav_p["Omega_all"] - r_wav["Omega_all"]))) / dt_c)
                # Zero first-order direct wave force on held x, held Q, and carrier Omega:
                # rate(dt/10) must drop by ~10x (O(dt) indirect midpoint coupling only) or be ~0!
                self.assertTrue(rates_x[1] <= 1e-11 or rates_x[1] <= 0.15 * rates_x[0], f"{mode} t={t_check} rates_x={rates_x}")
                self.assertTrue(rates_q[1] <= 1e-11 or rates_q[1] <= 0.15 * rates_q[0], f"{mode} t={t_check} rates_q={rates_q}")
                self.assertTrue(rates_om[1] <= 1e-11 or rates_om[1] <= 0.15 * rates_om[0], f"{mode} t={t_check} rates_om={rates_om}")

    def test_06_four_symmetry_gauge_invariance(self):
        gi = _measure_gauge_invariance()
        self.assertLessEqual(max(gi.values()), 1e-12)

    def test_07_post_window_clr_silence_during_rg_and_starvation_after(self):
        w = make_disjoint_z30_world(DEV_SEEDS[0], 0.25, 0.25)
        params = AdiabaticOneWaveParams(R_batch=1)
        rng = np.random.default_rng(1707)
        ib = make_init_bundle(rng, 1, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
        # During RG widening [62, 78), K_wave MUST remain untouched (zero premature long-range starvation!)
        r_mid = run_adiabatic_one_wave(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave_reaw", init_bundle=ib,
            start_time=65.0, n_steps=20, wave_site_mask=w.wave_train_mask,
        )
        self.assertEqual(float(np.max(np.abs(r_mid["K_wave_all"] - ib["K_wave"]))), 0.0)
        # After T_kw_start = 78.0 on trivial Omega=0, K_wave must strictly decrease (CLR starvation)
        ib["Omega"][:] = 0.0
        r_post = run_adiabatic_one_wave(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave_reaw", init_bundle=ib,
            start_time=82.0, n_steps=50, wave_site_mask=w.wave_train_mask,
        )
        self.assertLess(r_post["mean_K_wave"], params.k0_wave)

    def test_08_autonomous_zero_work_lyapunov_and_npz_restore(self):
        w = make_disjoint_z30_world(DEV_SEEDS[0], 0.25, 0.25)
        params = AdiabaticOneWaveParams(R_batch=2)
        rng = np.random.default_rng(1708)
        ib = make_init_bundle(rng, 2, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
        res = run_adiabatic_one_wave(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave_reaw", init_bundle=ib,
            start_time=params.t_auto(), n_steps=50, record_audit=True, wave_site_mask=w.wave_train_mask,
        )
        au = res["audit"]
        self.assertEqual(au["work_auto"], 0.0)
        self.assertGreaterEqual(au["min_dF_post"], -1e-6)
        self.assertLessEqual(au["balance_err"], 1e-3)
        self.assertGreater(au["K_min"], 0.0)
        # Verify O(dt^2) halving of balance error from the same cold random state
        res_half = run_adiabatic_one_wave(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave_reaw", init_bundle=ib,
            start_time=params.t_auto(), n_steps=100, dt_override=0.5 * params.dt_for(w.W),
            record_audit=True, wave_site_mask=w.wave_train_mask,
        )
        self.assertLess(res_half["audit"]["balance_err"], 0.35 * au["balance_err"])
        snap = _roundtrip_npz({k: res[f"{k}_all"] for k in STATE_KEYS})
        rest = run_adiabatic_one_wave(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave_reaw", init_bundle=snap,
            start_time=params.t_auto() + 50 * params.dt_for(w.W), n_steps=0, wave_site_mask=w.wave_train_mask,
        )
        self.assertEqual(float(np.max(np.abs(rest["F_all"] - res["F_all"]))), 0.0)

    def test_09_sign_test_rank1_holm4_bounds_and_score_determinism(self):
        # Verify conservative rank-1 Holm-4 null bounds numerically (no ties):
        # 21/24 clears 0.001, 20/24 clears 0.01, 19/24 clears 0.05 at worst-case rank 1.
        for wins, bar in ((21, 0.001), (20, 0.01), (19, 0.05)):
            a = np.array([1.0] * wins + [0.0] * (24 - wins))
            b = np.array([0.0] * wins + [1.0] * (24 - wins))
            fam = [paired_test(a, b, f"bound_{wins}_{k}", True, "mean") for k in range(4)]
            adj = apply_holm(fam)
            self.assertLess(adj[0]["p_holm"], bar)
        # All ties returns p = 1.0 cleanly
        tt = paired_test(np.ones(24), np.ones(24), "all_ties", True, "mean")
        self.assertEqual(tt["p_sign"], 1.0)
        self.assertEqual(tt["ties"], 24)
        # Exact determinism across repeated bootstrap calls
        a = np.array([1.0] * 20 + [0.0] * 4)
        b = np.array([0.0] * 20 + [1.0] * 4)
        ta = paired_test(a, b, "det_check", True, "median")
        tb = paired_test(a, b, "det_check", True, "median")
        self.assertEqual(ta, tb)

    def test_10_stiffness_scaled_eta_u_and_schedule_constants(self):
        p = AdiabaticOneWaveParams()
        self.assertAlmostEqual(p.eta_u_for(30), 0.10, places=12)
        self.assertAlmostEqual(p.eta_u_for(42), 0.10 * (30.0 / 42.0), places=12)
        self.assertEqual(p.dt_for(30), 0.010)
        self.assertEqual(p.dt_for(42), 0.005)
        self.assertEqual(p.t_auto(), 82.0)
        self.assertEqual(p.T_kw_start, p.T_win_open_end)


if __name__ == "__main__":
    unittest.main()
