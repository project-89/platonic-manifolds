"""Unit and invariant regression tests for Experiment R-X16 (The One-Wave Bridge)."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import unittest

import numpy as np

from experiments.geometry_of_number.one_wave_bridge.physics import (
    OneWaveBridgeParams,
    bessel_r0,
    demodulate_and_grad,
    eval_total_F,
    make_init_bundle,
    run_one_wave_system,
    skew_eigh_batch,
    universal_ell_unit,
    verify_frechet_gradients,
)
from experiments.geometry_of_number.one_wave_bridge.run import BUNDLE_FILES
from experiments.geometry_of_number.one_wave_bridge.score import (
    evaluate_all_gates,
    holm_adjust,
    paired_test,
)
from experiments.geometry_of_number.one_wave_bridge.worlds import (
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
    make_rx14_h2h_world,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import degree_scaled_gd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
PROOF_DIR = HERE.parent / "one_wave_bridge_proof"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


class TestOneWaveBridge(unittest.TestCase):
    def test_disjoint_seed_splits_and_bundle_files(self) -> None:
        assert_disjoint_splits()
        self.assertEqual(len(ALL_PRODUCTION_SEEDS), 58)
        self.assertEqual(len(DEV_SEEDS), 10)
        self.assertEqual(len(set(ALL_PRODUCTION_SEEDS)), 58)
        self.assertEqual(len(BUNDLE_FILES), 14)
        self.assertIn("experiments/geometry_of_number/prime_ladder_phase/physics.py", BUNDLE_FILES)
        self.assertIn("experiments/geometry_of_number/prime_ladder_phase/worlds.py", BUNDLE_FILES)
        for rel in BUNDLE_FILES:
            self.assertTrue((REPO_ROOT / rel).exists(), f"Missing BUNDLE_FILES entry: {rel}")

    def test_strictly_disjoint_clues_and_zero_held_leakage_all_seeds(self) -> None:
        for s in GATE1_Z30_SEEDS + GATE2_Z30_DISJOINT_25_SEEDS + DEV_SEEDS[:3]:
            w = make_disjoint_z30_world(s, 0.25, 0.25)
            assert_strictly_disjoint_clues(w)
            self.assertEqual(w.D_compact, 8)
            self.assertEqual(len(w.wave_held_sites), 4)
            self.assertEqual(int(np.sum(w.ar_is_lie)), int(round(int(np.sum(~w.ar_is_lie)) * 0.25)))
            self.assertEqual(int(np.sum(w.fi_is_lie)), int(round(int(np.sum(~w.fi_is_lie)) * 0.25)))
        for s in GATE3_Z30_DISJOINT_35_SEEDS:
            w = make_disjoint_z30_world(s, 0.35, 0.25)
            assert_strictly_disjoint_clues(w)
            self.assertEqual(int(np.sum(w.ar_is_lie)), int(round(int(np.sum(~w.ar_is_lie)) * 0.35)))
            self.assertEqual(int(np.sum(w.fi_is_lie)), int(round(int(np.sum(~w.fi_is_lie)) * 0.25)))
        for s in GATE1_Z42_SEEDS + GATE4_Z42_DISJOINT_25_SEEDS + DEV_SEEDS[3:6]:
            w = make_disjoint_z42_world(s, 0.25, 0.25)
            assert_strictly_disjoint_clues(w)
            self.assertEqual(w.D_compact, 12)
            self.assertEqual(len(w.wave_held_sites), 4)
            self.assertEqual(int(np.sum(w.ar_is_lie)), int(round(int(np.sum(~w.ar_is_lie)) * 0.25)))
            self.assertEqual(int(np.sum(w.fi_is_lie)), int(round(int(np.sum(~w.fi_is_lie)) * 0.25)))
            self.assertAlmostEqual(float(w.lam_targets[6]), math.log(7.0), places=12)

    def test_lean_receipt_integrity(self) -> None:
        receipt_path = PROOF_DIR / "receipt.json"
        lean_path = PROOF_DIR / "OneWaveBridge.lean"
        self.assertTrue(receipt_path.exists())
        self.assertTrue(lean_path.exists())
        receipt = json.loads(receipt_path.read_text())
        self.assertEqual(receipt["tier"], "PROVEN (Lean 4)")
        self.assertEqual(receipt["required_foundation"], "18f6765b378fb3f6eda61cf53f9e10a4984bac7b")
        actual_sha = hashlib.sha256(lean_path.read_bytes()).hexdigest()
        self.assertEqual(receipt["sha256"], actual_sha)
        deps = receipt["dependencies"]
        self.assertEqual(len(deps), 13)
        for decl, axioms in deps.items():
            self.assertTrue(set(axioms).issubset(ALLOWED_AXIOMS), f"Unexpected axioms in {decl}: {axioms}")

    def test_exact_frechet_gradients_d8_d12_and_zero_omega(self) -> None:
        for D, W in ((8, 12), (12, 14)):
            errs = verify_frechet_gradients(D=D, W=W)
            self.assertLess(errs["err_x"], 1e-8, f"D={D} err_x={errs['err_x']}")
            self.assertLess(errs["err_Q"], 1e-8, f"D={D} err_Q={errs['err_Q']}")
            self.assertLess(errs["err_Om"], 1e-8, f"D={D} err_Om={errs['err_Om']}")

        # Exact degenerate case Omega = 0 (all eigenvalues identical = 0)
        rng = np.random.default_rng(77)
        B, W, D = 2, 10, 8
        x = rng.normal(0.0, 1.0, size=(B, W))
        Q = rng.normal(0.0, 1.0, size=(B, W, D))
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        Om0 = np.zeros((B, D, D), dtype=np.float64)
        W_raw = rng.uniform(0.1, 1.0, size=(B, W, W))
        W_pair = 0.5 * (W_raw + np.swapaxes(W_raw, 1, 2))
        for b in range(B):
            np.fill_diagonal(W_pair[b], 0.0)
        _, _, _, _, gOm = demodulate_and_grad(x, Q, Om0, W_pair)

        def eval_S(Om_):
            ev, V = skew_eigh_batch(Om_)
            Vh = np.swapaxes(V.conj(), -1, -2)
            Qt = np.matmul(Q, np.swapaxes(Vh, -1, -2))
            ph = np.exp(-1j * x[:, :, None] * ev[:, None, :])
            U_ = np.matmul(ph * Qt, np.swapaxes(V, -1, -2)).real
            c_ = np.matmul(U_, np.swapaxes(U_, 1, 2))
            return 0.5 * float(np.sum(W_pair * c_))

        dA = rng.normal(0.0, 1.0, size=(B, D, D))
        dOm = 0.5 * (dA - np.swapaxes(dA, -1, -2))
        eps = 1e-6
        fd = (eval_S(Om0 + eps * dOm) - eval_S(Om0 - eps * dOm)) / (2.0 * eps)
        an = float(np.sum(gOm * dOm))
        self.assertLess(abs(fd - an) / max(1.0, abs(an)), 1e-8)

    def test_window_active_std_x_gradient_and_held_site_isolation(self) -> None:
        """Verify P1-1 (exact dF_wave/dx including state-dependent ell_b(std(x)) when win_alpha > 0)
        and P1-2 (held-out sites ~wave_site_mask have strictly zero wave force on Q and zero F_wave dependence)."""
        for w in (make_disjoint_z30_world(DEV_SEEDS[0]), make_disjoint_z42_world(DEV_SEEDS[1])):
            p = OneWaveBridgeParams(R_batch=2)
            rng = np.random.default_rng(31415 + w.W)
            ib = make_init_bundle(rng, 2, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p)
            gd_f = degree_scaled_gd(w.W, len(w.fi_edges), p.r, p.alpha_eq)

            # Evaluate one tiny Euler-like check directly against eval_total_F at t = 57.5 (win_alpha = 1.0, m_rg > 1)
            t_test = 57.5
            win_alpha = 1.0
            u_rg = 0.5 * (1.0 - math.cos(math.pi * (t_test - 56.0) / 4.5))
            m_rg = float(w.W) ** u_rg
            w_gate = p.w_lock_gate + (1.0 - p.w_lock_gate) * 0.5 * (1.0 - math.cos(math.pi * (t_test - 56.0) / 6.0))
            sig = p.sigma_cold_for(w.W)

            # Recompute analytical gx_wave directly from the exact physics.py formula
            x = ib["x"]
            Q = ib["Q"]
            Om = ib["Omega"]
            Kw = ib["K_wave"]
            sm = w.wave_train_mask.astype(np.float64)
            pair_mask = (1.0 - np.eye(w.W)[None, :, :]) * (sm[None, :, None] * sm[None, None, :])
            diffx = x[:, :, None] - x[:, None, :]
            sx_raw = np.std(x, axis=1, keepdims=True)
            sx = np.maximum(sx_raw, 1e-3)
            ell_b = sx[:, :, None] * universal_ell_unit(w.W, p.ell_mult) * m_rg
            gauss = np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
            env = (1.0 - win_alpha) + win_alpha * gauss
            coeff = p.w_scale_for(w.W) * w_gate
            _, c_wave, gQ_w, gx_phase, _ = demodulate_and_grad(x, Q, Om, coeff * pair_mask * Kw * env)
            gx_w = gx_phase + np.sum(
                (coeff * win_alpha / (ell_b * ell_b)) * pair_mask * Kw * gauss * c_wave * (-diffx),
                axis=2,
            )
            x_c = x - np.mean(x, axis=1, keepdims=True)
            s_term = np.sum(pair_mask * Kw * c_wave * gauss * ((diffx * diffx) / (ell_b * ell_b)), axis=(1, 2))[:, None]
            gx_w += (sx_raw > 1e-3).astype(np.float64) * (coeff * win_alpha / (2.0 * w.W * (sx * sx))) * x_c * s_term

            # Finite-difference check of F_wave along centered direction (exciting d(std(x))/dx!)
            dx_dir = rng.normal(0.0, 1.0, size=x.shape)
            dx_dir -= np.mean(dx_dir, axis=1, keepdims=True)
            eps = 1e-6

            def eval_Fw(x_in, Q_in):
                _, _, _, Fw = eval_total_F(
                    x_in, ib["y"], ib["lam"], ib["bt"], Q_in, ib["R"], Om,
                    ib["K_ar"], ib["K_fi"], Kw, w.ar_edges, w.fi_edges, w.M_fi,
                    p, sig, gd_f, w_gate, win_alpha, None, m_rg, w.wave_train_mask,
                )
                return float(np.sum(Fw))

            fd_x = (eval_Fw(x + eps * dx_dir, Q) - eval_Fw(x - eps * dx_dir, Q)) / (2.0 * eps)
            an_x = float(np.sum(gx_w * dx_dir))
            self.assertLess(abs(fd_x - an_x) / max(1.0, abs(an_x)), 1e-8)

            # Verify held-out sites have STRICTLY ZERO Q-gradient and ZERO F_wave sensitivity to Q[held]
            for h_idx in w.wave_held_sites:
                self.assertEqual(float(np.max(np.abs(gQ_w[:, int(h_idx), :]))), 0.0)
            Q_pert = Q.copy()
            Q_pert[:, w.wave_held_sites, :] = -Q_pert[:, w.wave_held_sites, :]
            self.assertEqual(eval_Fw(x, Q_pert), eval_Fw(x, Q))

            # Verify P1-A: BOTH shuffled_reaw AND frozen_kw_sham preserve the training set under perm_wave,
            # giving STRICTLY ZERO F_wave sensitivity and ZERO wave-induced trajectory difference on held Q sites!
            tr_idx = np.flatnonzero(w.wave_train_mask)
            rng_s = np.random.default_rng((w.seed + 17) ^ 0x5A5A5A5A)
            perm_w = np.arange(w.W, dtype=np.int64)
            perm_w[tr_idx] = rng_s.permutation(tr_idx).astype(np.int64)
            self.assertTrue(np.array_equal(perm_w[w.wave_held_sites], w.wave_held_sites))
            self.assertEqual(set(perm_w[tr_idx].tolist()), set(tr_idx.tolist()))

            for sham_mode in ("one_wave_reaw", "shuffled_reaw", "frozen_kw_sham"):
                ib_flip = {k: v.copy() for k, v in ib.items()}
                ib_flip["Q"][:, w.wave_held_sites, :] = -ib_flip["Q"][:, w.wave_held_sites, :]
                # 1. Exact zero F_wave sensitivity across ALL replicates to flipping held Q arrows
                perm_arg = None if sham_mode == "one_wave_reaw" else perm_w
                _, _, _, fw_a = eval_total_F(
                    ib["x"], ib["y"], ib["lam"], ib["bt"], ib["Q"], ib["R"], ib["Omega"],
                    ib["K_ar"], ib["K_fi"], ib["K_wave"], w.ar_edges, w.fi_edges, w.M_fi,
                    p, sig, gd_f, w_gate, win_alpha, perm_arg, m_rg, w.wave_train_mask,
                )
                _, _, _, fw_b = eval_total_F(
                    ib_flip["x"], ib_flip["y"], ib_flip["lam"], ib_flip["bt"], ib_flip["Q"], ib_flip["R"], ib_flip["Omega"],
                    ib_flip["K_ar"], ib_flip["K_fi"], ib_flip["K_wave"], w.ar_edges, w.fi_edges, w.M_fi,
                    p, sig, gd_f, w_gate, win_alpha, perm_arg, m_rg, w.wave_train_mask,
                )
                self.assertEqual(float(np.max(np.abs(fw_a - fw_b))), 0.0)

                # 2. Exact zero Omega / K_wave / x drift over 5 RK2 steps with Q/R fixed (pure wave-channel isolation)
                p_iso = OneWaveBridgeParams(R_batch=2, eta_Q=0.0, eta_R=0.0)
                ra = run_one_wave_system(
                    w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                    p_iso, mode=sham_mode, seed=w.seed + 17, init_bundle=ib,
                    start_time=57.5, n_steps=5, wave_site_mask=w.wave_train_mask,
                )
                rb = run_one_wave_system(
                    w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                    p_iso, mode=sham_mode, seed=w.seed + 17, init_bundle=ib_flip,
                    start_time=57.5, n_steps=5, wave_site_mask=w.wave_train_mask,
                )
                self.assertEqual(float(np.max(np.abs(ra["Omega_all"] - rb["Omega_all"]))), 0.0)
                self.assertEqual(float(np.max(np.abs(ra["K_wave_all"] - rb["K_wave_all"]))), 0.0)
                self.assertEqual(float(np.max(np.abs(ra["x_all"] - rb["x_all"]))), 0.0)

                # 3. Direct held-Q wave displacement check against matched decoupled_reaw at full eta_Q=3.0 (1 Euler-scale step)
                p_tiny = OneWaveBridgeParams(R_batch=2)
                r_dec = run_one_wave_system(
                    w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                    p_tiny, mode="decoupled_reaw", seed=w.seed + 17, init_bundle=ib,
                    start_time=57.5, n_steps=1, dt_override=1e-5, wave_site_mask=w.wave_train_mask,
                )
                r_wav = run_one_wave_system(
                    w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
                    p_tiny, mode=sham_mode, seed=w.seed + 17, init_bundle=ib,
                    start_time=57.5, n_steps=1, dt_override=1e-5, wave_site_mask=w.wave_train_mask,
                )
                # Direct 1st-order wave velocity on held Q sites is identically zero (only O(dt^2) indirect repulsion coupling)
                held_q_vel = float(np.max(np.abs(r_wav["Q_all"][:, w.wave_held_sites, :] - r_dec["Q_all"][:, w.wave_held_sites, :]))) / 1e-5
                self.assertLess(held_q_vel, 1e-6, f"Non-zero direct held-Q wave force in {sham_mode}: {held_q_vel}")

    def test_four_symmetry_gauge_invariance(self) -> None:
        rng = np.random.default_rng(2026)
        B, W, D = 2, 12, 8
        x = rng.normal(0.0, 1.0, size=(B, W))
        Q = rng.normal(0.0, 1.0, size=(B, W, D))
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        A = rng.normal(0.0, 1.2, size=(B, D, D))
        Om = 0.5 * (A - np.swapaxes(A, -1, -2))
        Wp = np.zeros((B, W, W))

        _, c0, _, _, _ = demodulate_and_grad(x, Q, Om, Wp)
        _, c_tr, _, _, _ = demodulate_and_grad(x + 3.7, Q, Om, Wp)
        self.assertLess(float(np.max(np.abs(c_tr - c0))), 1e-12)

        s = 2.35
        _, c_di, _, _, _ = demodulate_and_grad(s * x, Q, Om / s, Wp)
        self.assertLess(float(np.max(np.abs(c_di - c0))), 1e-12)

        M = rng.normal(0.0, 1.0, size=(D, D))
        O, _ = np.linalg.qr(M)
        Q_rot = np.einsum("de,bie->bid", O, Q)
        Om_rot = np.einsum("dp,bpq,eq->bde", O, Om, O)
        Om_rot = 0.5 * (Om_rot - np.swapaxes(Om_rot, -1, -2))
        _, c_ro, _, _, _ = demodulate_and_grad(x, Q_rot, Om_rot, Wp)
        self.assertLess(float(np.max(np.abs(c_ro - c0))), 1e-12)

        pi = rng.permutation(W)
        _, c_pi, _, _, _ = demodulate_and_grad(x[:, pi], Q[:, pi, :], Om, Wp)
        c0_pi = c0[:, pi, :][:, :, pi]
        self.assertLess(float(np.max(np.abs(c_pi - c0_pi))), 1e-12)

    def test_trivial_wave_clr_starvation(self) -> None:
        r = 5.0
        D, W = 8, 8
        Q = np.eye(D, dtype=np.float64)[None, :, :]
        x = np.linspace(-1.0, 1.0, W)[None, :]
        Om = np.zeros((1, D, D), dtype=np.float64)
        _, c_wave, _, _, _ = demodulate_and_grad(x, Q, Om, np.zeros((1, W, W)))
        off = ~np.eye(W, dtype=bool)
        c_off = c_wave[0][off]
        self.assertLess(float(np.max(c_off)), 4.0 / r)
        for K_val in (0.05, 0.45, 1.20):
            drift = bessel_r0(np.full_like(c_off, K_val)) * c_off - 2.0 * K_val / r
            self.assertTrue(np.all(drift < 0.0))

    def test_autonomous_lyapunov_and_snapshot_restore(self) -> None:
        w = make_disjoint_z30_world(DEV_SEEDS[0], frac_lie_ar=0.25, frac_lie_fi=0.25)
        p = OneWaveBridgeParams(R_batch=2)
        t_auto = p.t_auto()
        rng = np.random.default_rng(999)
        ib = make_init_bundle(rng, 2, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p)
        res = run_one_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            p, mode="one_wave_reaw", init_bundle=ib,
            start_time=t_auto, n_steps=80, record_audit=True,
            wave_site_mask=w.wave_train_mask,
        )
        aud = res["audit"]
        self.assertEqual(aud["work_auto"], 0.0)
        self.assertGreaterEqual(aud["min_dF_post"], -1e-6)
        self.assertGreater(aud["K_min"], 0.0)
        self.assertLessEqual(aud["ortho_err"], 1e-11)
        self.assertLessEqual(aud["det_err"], 1e-11)
        self.assertLessEqual(aud["norm_err"], 1e-12)
        self.assertLessEqual(aud["skew_err"], 1e-13)
        self.assertLessEqual(aud["sl2_det_err"], 1e-13)
        self.assertLessEqual(aud["balance_err"], 1e-2)
        self.assertIn("auto_start_snap", res)

        keys = ("x", "y", "lam", "bt", "Q", "R", "Omega", "K_ar", "K_fi", "K_wave")
        buf = io.BytesIO()
        np.savez(buf, **{k: res[f"{k}_all"] for k in keys})
        buf.seek(0)
        with np.load(buf) as data:
            snap = {k: np.array(data[k], copy=True) for k in keys}
        rest = run_one_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            p, mode="one_wave_reaw", init_bundle=snap,
            start_time=t_auto + 80 * p.dt, n_steps=0, wave_site_mask=w.wave_train_mask,
        )
        for k in keys:
            self.assertEqual(float(np.max(np.abs(rest[f"{k}_all"] - res[f"{k}_all"]))), 0.0)
        self.assertEqual(float(np.max(np.abs(rest["F_all"] - res["F_all"]))), 0.0)

    def test_score_paired_test_holm_and_degenerate_ties(self) -> None:
        a = [1.0] * 16
        b = [0.0] * 16
        t = paired_test(a, b, "perfect_16")
        self.assertEqual(t["wins"], 16)
        self.assertEqual(t["losses"], 0)
        self.assertEqual(t["ties"], 0)
        self.assertAlmostEqual(t["p_sign"], 2.0 ** (-16), places=12)
        self.assertEqual(t["ci95_lo"], 1.0)
        self.assertEqual(t["ci95_hi"], 1.0)

        t_tie = paired_test([0.5] * 8, [0.5] * 8, "all_tie")
        self.assertEqual(t_tie["ties"], 8)
        self.assertEqual(t_tie["p_sign"], 1.0)
        self.assertEqual(t_tie["p_wilcoxon"], 1.0)

        t1 = paired_test([0.0] * 12, [1.0] * 12, "low_is_better", lower_is_better=True)
        t2 = paired_test([1.0] * 10 + [0.0] * 2, [0.0] * 12, "ten_of_twelve")
        adj = holm_adjust([t1, t2])
        self.assertAlmostEqual(adj[0]["p_holm"], min(1.0, 2.0 * t1["p_raw"]), places=12)
        self.assertGreaterEqual(adj[1]["p_holm"], adj[0]["p_holm"])

        t_rep = paired_test([0.1 * i for i in range(12)], [0.0] * 12, "det_ci")
        t_rep2 = paired_test([0.1 * i for i in range(12)], [0.0] * 12, "det_ci")
        self.assertEqual(t_rep["ci95_lo"], t_rep2["ci95_lo"])
        self.assertEqual(t_rep["ci95_hi"], t_rep2["ci95_hi"])

        with self.assertRaises(ValueError):
            evaluate_all_gates({"gate1": float("nan")})


if __name__ == "__main__":
    unittest.main()
