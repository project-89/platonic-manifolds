"""Unit, invariant, isolation, variational gradient, and import-coverage regression suite for Experiment R-J1 Panel 1."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.blind_wave_demix.physics import (
    ZeroClampBridgeParams,
    demodulate_and_grad,
    eval_total_F,
    fit_wave_fixed_state,
    make_init_bundle,
    run_blind_demix,
    run_zero_clamp_bridge,
    verify_frechet_gradients,
    verify_mirror_and_galois_laws,
)
from experiments.geometry_of_number.blind_wave_demix.run import (
    BUNDLE_FILES,
    STATE_KEYS,
    _build_panel_c_problem,
    _measure_gauge_invariance,
    _measure_variational_env_grad,
    _roundtrip_npz,
    compute_bundle_digests,
)
from experiments.geometry_of_number.blind_wave_demix.score import (
    apply_holm,
    paired_test,
)
from experiments.geometry_of_number.blind_wave_demix.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    GATE1_Z30_SEEDS,
    GATE1_Z42_SEEDS,
    GATE2_Z30_NOCLAMP_35_SEEDS,
    GATE3_Z30_GALOIS11_DEMIX_SEEDS,
    GATE4_Z30_MIRROR_DEMIX_SEEDS,
    assert_disjoint_splits,
    assert_strictly_disjoint_clues,
    make_disjoint_z30_world,
    make_disjoint_z42_world,
    make_rival_map,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import degree_scaled_gd


class TestBlindWaveDemix(unittest.TestCase):
    def test_01_disjoint_seed_splits_and_bundle_import_coverage(self):
        assert_disjoint_splits()
        self.assertEqual(len(ALL_PRODUCTION_SEEDS), 78)
        self.assertEqual(len(DEV_SEEDS), 10)
        self.assertEqual(len(BUNDLE_FILES), 14)
        per_file, digest = compute_bundle_digests(REPO_ROOT)
        self.assertEqual(len(per_file), 14)
        self.assertEqual(len(digest), 64)

        pkg_dir = REPO_ROOT / "experiments" / "geometry_of_number" / "blind_wave_demix"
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

    def test_02_strict_zero_overlap_and_fixed_point_free_rival_maps_dev_only(self):
        # Verify structural production seed splits WITHOUT instantiating production worlds pre-run
        self.assertEqual(len(GATE1_Z30_SEEDS), 3)
        self.assertEqual(len(GATE1_Z42_SEEDS), 3)
        self.assertEqual(len(GATE2_Z30_NOCLAMP_35_SEEDS), 24)
        self.assertEqual(len(GATE3_Z30_GALOIS11_DEMIX_SEEDS), 24)
        self.assertEqual(len(GATE4_Z30_MIRROR_DEMIX_SEEDS), 24)
        self.assertTrue(set(ALL_PRODUCTION_SEEDS).isdisjoint(set(DEV_SEEDS)))

        for s in DEV_SEEDS[:4]:
            w30 = make_disjoint_z30_world(s, 0.35, 0.25)
            assert_strictly_disjoint_clues(w30)
            self.assertEqual(len(w30.wave_held_sites), 6)
            for clash in ("galois11", "galois7", "mirror"):
                rmap = make_rival_map(w30, clash)
                self.assertEqual(len(set(int(v) for v in rmap)), 30)
                self.assertTrue(np.all(rmap != np.arange(30)))
            w42 = make_disjoint_z42_world(s, 0.25, 0.25)
            assert_strictly_disjoint_clues(w42)
            rmap5 = make_rival_map(w42, "galois5")
            self.assertEqual(len(set(int(v) for v in rmap5)), 42)
            self.assertTrue(np.all(rmap5 != np.arange(42)))

    def test_03_lean_receipt_matches_proof_source(self):
        proof_dir = REPO_ROOT / "experiments" / "geometry_of_number" / "blind_wave_demix_proof"
        lean_src = proof_dir / "BlindWaveDemix.lean"
        receipt = json.loads((proof_dir / "receipt.json").read_text())
        self.assertEqual(receipt["tier"], "PROVEN (Lean 4)")
        self.assertEqual(receipt["required_foundation"], "18f6765b378fb3f6eda61cf53f9e10a4984bac7b")
        self.assertEqual(receipt["sha256"], hashlib.sha256(lean_src.read_bytes()).hexdigest())
        self.assertEqual(len(receipt["dependencies"]), 13)
        allowed = {"propext", "Classical.choice", "Quot.sound"}
        for decl, axs in receipt["dependencies"].items():
            self.assertTrue(set(axs).issubset(allowed), f"Disallowed axiom on {decl}: {axs}")

    def test_04_frechet_gauge_mirror_galois_and_variational_env_grad(self):
        for D in (8, 12):
            res = verify_frechet_gradients(D=D, W=10)
            self.assertLessEqual(max(res.values()), 1e-8)
        gi = _measure_gauge_invariance()
        self.assertLessEqual(max(gi.values()), 1e-12)
        mg = verify_mirror_and_galois_laws()
        self.assertLessEqual(max(mg.values()), 1e-12)
        vg = _measure_variational_env_grad()
        self.assertIn("err_shape_dir", vg)
        self.assertLessEqual(max(vg.values()), 1e-5)

    def test_05_held_site_isolation_active_window_and_post_window(self):
        w = make_disjoint_z30_world(DEV_SEEDS[0], 0.35, 0.25)
        params = ZeroClampBridgeParams(R_batch=1)
        rng = np.random.default_rng(2105)
        ib = make_init_bundle(rng, 1, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
        ib_pert = {k: v.copy() for k, v in ib.items()}
        ib_pert["x"][:, w.wave_held_sites] += 0.75 * rng.normal(0.0, 1.0, size=(1, len(w.wave_held_sites)))
        ib_pert["Q"][:, w.wave_held_sites, :] *= -1.0

        gd_f = degree_scaled_gd(w.W, len(w.fi_edges), params.r, params.alpha_eq)
        sig_t = params.sigma_cold_for(w.W)
        tr_idx = np.flatnonzero(w.wave_train_mask)

        for mode in ("one_wave", "shuffled"):
            perm_w = None
            if mode == "shuffled":
                rng_s = np.random.default_rng(12345 ^ 0x5A5A5A5A)
                perm_w = np.arange(w.W, dtype=np.int64)
                perm_w[tr_idx] = rng_s.permutation(tr_idx).astype(np.int64)
                self.assertTrue(np.array_equal(perm_w[w.wave_held_sites], w.wave_held_sites))
            for wg_t, wa_t, m_t in ((0.4, 1.0, 3.0), (1.0, 0.0, 1.0)):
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

            for t_check in (66.0, 82.0):
                rates_x, rates_q, rates_om = [], [], []
                for dt_c in (1e-4, 1e-5):
                    r_dec = run_zero_clamp_bridge(
                        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                        params, mode="decoupled", seed=12345, init_bundle=ib,
                        start_time=t_check, n_steps=1, dt_override=dt_c, wave_site_mask=w.wave_train_mask,
                    )
                    r_wav = run_zero_clamp_bridge(
                        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                        params, mode=mode, seed=12345, init_bundle=ib,
                        start_time=t_check, n_steps=1, dt_override=dt_c, wave_site_mask=w.wave_train_mask,
                    )
                    r_wav_p = run_zero_clamp_bridge(
                        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                        params, mode=mode, seed=12345, init_bundle=ib_pert,
                        start_time=t_check, n_steps=1, dt_override=dt_c, wave_site_mask=w.wave_train_mask,
                    )
                    rates_x.append(float(np.max(np.abs((r_wav["x_all"] - r_dec["x_all"])[:, w.wave_held_sites]))) / dt_c)
                    rates_q.append(float(np.max(np.abs((r_wav["Q_all"] - r_dec["Q_all"])[:, w.wave_held_sites, :]))) / dt_c)
                    rates_om.append(float(np.max(np.abs(r_wav_p["Omega_all"] - r_wav["Omega_all"]))) / dt_c)
                self.assertTrue(rates_x[1] <= 1e-11 or rates_x[1] <= 0.15 * rates_x[0])
                self.assertTrue(rates_q[1] <= 1e-11 or rates_q[1] <= 0.15 * rates_q[0])
                self.assertTrue(rates_om[1] <= 1e-11 or rates_om[1] <= 0.15 * rates_om[0])

    def test_06_zero_clamp_bridge_no_t34_jump_and_autonomous_lyapunov(self):
        w = make_disjoint_z30_world(DEV_SEEDS[0], 0.35, 0.25)
        params = ZeroClampBridgeParams(R_batch=2)
        rng = np.random.default_rng(2106)
        ib = make_init_bundle(rng, 2, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
        # Set K_ar below legacy 0.35 floor and step across t=34.0: must NEVER jump upward!
        ib["K_ar"][:] = 0.05
        r_cross = run_zero_clamp_bridge(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="decoupled", init_bundle=ib, start_time=33.98, n_steps=5,
        )
        self.assertLess(float(np.max(r_cross["K_ar_all"])), 0.10)

        # Autonomous Lyapunov & O(dt^2) balance scaling on [T_auto, T_end]
        ib2 = make_init_bundle(rng, 2, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
        res = run_zero_clamp_bridge(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave", init_bundle=ib2,
            start_time=params.t_auto(), n_steps=40, record_audit=True, wave_site_mask=w.wave_train_mask,
        )
        au = res["audit"]
        self.assertEqual(au["work_auto"], 0.0)
        self.assertGreaterEqual(au["min_dF_post"], -1e-6)
        self.assertLessEqual(au["balance_err"], 1e-3)
        res_half = run_zero_clamp_bridge(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave", init_bundle=ib2,
            start_time=params.t_auto(), n_steps=80, dt_override=0.5 * params.dt_for(w.W),
            record_audit=True, wave_site_mask=w.wave_train_mask,
        )
        self.assertLess(res_half["audit"]["balance_err"], 0.35 * au["balance_err"])

        snap = _roundtrip_npz({k: res[f"{k}_all"] for k in STATE_KEYS})
        rest = run_zero_clamp_bridge(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode="one_wave", init_bundle=snap,
            start_time=params.t_auto() + 40 * params.dt_for(w.W), n_steps=0, wave_site_mask=w.wave_train_mask,
        )
        self.assertEqual(float(np.max(np.abs(rest["F_all"] - res["F_all"]))), 0.0)

    def test_07_demix_ode_autonomous_lyapunov_rival_invariance_and_phase1_seed_isolation(self):
        w = make_disjoint_z30_world(DEV_SEEDS[0], 0.15, 0.15)
        params = ZeroClampBridgeParams(demix_R_batch=2)
        rng = np.random.default_rng(2107)
        x_dec = np.linspace(-1.7, 1.7, w.W)
        Q_dec = rng.normal(0.0, 1.0, size=(w.W, w.D_compact))
        Q_dec /= np.linalg.norm(Q_dec, axis=1, keepdims=True)
        for clash in ("galois11", "mirror"):
            prob = _build_panel_c_problem(x_dec, Q_dec, w, clash, params, 101, 202)
            # Exact 1:1 balance: 24 P_0 and 24 P_1; 17 new P_0 and 17 new P_1; ZERO held Q-vectors on EITHER branch!
            self.assertEqual(int(np.sum(prob["is_p0"] == 1)), 24)
            self.assertEqual(int(np.sum(prob["is_p0"] == 0)), 24)
            self.assertEqual(int(np.sum(prob["is_new_cand"] & (prob["is_p0"] == 1))), 17)
            self.assertEqual(int(np.sum(prob["is_new_cand"] & (prob["is_p0"] == 0))), 17)
            held_set = set(int(s) for s in prob["held_sites"])
            self.assertTrue(held_set.isdisjoint(set(int(s) for s in prob["tr_idx"])))
            self.assertTrue(held_set.isdisjoint(set(int(s) for s in prob["cand_q_site_ids"])))
            # Verify no held Q-vector equals any candidate Q-vector
            for h in prob["held_sites"]:
                diffs = np.max(np.abs(prob["Q_cand"] - Q_dec[int(h)][None, :]), axis=1)
                self.assertGreater(float(np.min(diffs)), 1e-6)

        # Strict Phase-1 seed-only isolation: perturbing ALL 17 new sites + 6 held sites leaves Omega_1 bit-identical!
        prob_m = _build_panel_c_problem(x_dec, Q_dec, w, "mirror", params, 101, 202)
        x_pert = x_dec.copy()
        Q_pert = Q_dec.copy()
        non_seed = [s for s in range(w.W) if s not in set(int(v) for v in prob_m["seed_sites"])]
        x_pert[non_seed] += rng.normal(0.0, 0.5, size=len(non_seed))
        Q_pert[non_seed] *= -1.0
        p1_a = fit_wave_fixed_state(
            x_dec[prob_m["seed_sites"]], Q_dec[prob_m["seed_sites"]],
            w.D_compact, w.W, params, np.random.default_rng(999), sx_ref=None, R_b=2, T_end=2.0,
        )
        p1_b = fit_wave_fixed_state(
            x_pert[prob_m["seed_sites"]], Q_pert[prob_m["seed_sites"]],
            w.D_compact, w.W, params, np.random.default_rng(999), sx_ref=None, R_b=2, T_end=2.0,
        )
        self.assertEqual(float(np.max(np.abs(p1_a["Omega"] - p1_b["Omega"]))), 0.0)

        # Autonomous Lyapunov on [28.0, 28.4] for run_blind_demix
        Om0 = rng.normal(0.0, 0.3, size=(2, w.D_compact, w.D_compact))
        Om0 = 0.5 * (Om0 - np.swapaxes(Om0, -1, -2))
        Kw0 = np.full((2, 48, 48), 1.0, dtype=np.float64)
        init_ov = {"Omega": Om0, "K_wave": Kw0}
        res = run_blind_demix(
            prob_m["x_cand"], prob_m["Q_cand"], Om0[0], prob_m["sx_full"], w.D_compact, w.W,
            params, mode="live_single", rng=rng, init_override=init_ov,
            start_time=params.demix_T_blend_end, n_steps_override=40, record_audit=True,
        )
        au = res["audit"]
        self.assertEqual(au["work_auto"], 0.0)
        self.assertGreaterEqual(au["min_dF_post"], -1e-6)
        self.assertLessEqual(au["balance_err"], 1e-3)
        res_h = run_blind_demix(
            prob_m["x_cand"], prob_m["Q_cand"], Om0[0], prob_m["sx_full"], w.D_compact, w.W,
            params, mode="live_single", rng=rng, init_override=init_ov,
            start_time=params.demix_T_blend_end, n_steps_override=80, dt_override=0.5 * params.dt_for(w.W),
            record_audit=True,
        )
        self.assertLess(res_h["audit"]["balance_err"], 0.35 * au["balance_err"])

    def test_08_sign_test_holm4_bounds_and_bootstrap_determinism(self):
        for wins, bar in ((21, 0.001), (20, 0.01), (19, 0.05)):
            a = np.array([1.0] * wins + [0.0] * (24 - wins))
            b = np.array([0.0] * wins + [1.0] * (24 - wins))
            fam = [paired_test(a, b, f"rj1_bound_{wins}_{k}", True, "mean") for k in range(4)]
            adj = apply_holm(fam)
            self.assertLess(adj[0]["p_holm"], bar)
        ta = paired_test(np.array([1.0] * 20 + [0.0] * 4), np.array([0.0] * 20 + [1.0] * 4), "rj1_det", True, "median")
        tb = paired_test(np.array([1.0] * 20 + [0.0] * 4), np.array([0.0] * 20 + [1.0] * 4), "rj1_det", True, "median")
        self.assertEqual(ta, tb)


if __name__ == "__main__":
    unittest.main()
