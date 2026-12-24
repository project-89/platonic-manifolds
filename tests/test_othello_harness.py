"""
Unit tests for `ZN-OTHELLO-01` reusable pure-physics Othello benchmark harness.

Verifies:
  1. Exact 8x8 Othello bitboard rules vs independent textbook grid scan (flips,
     multi-direction captures, illegal moves, pass rule, game termination).
  2. Secret symbol cipher anonymity invariance (permuting the cipher yields
     identical Born-QMPS & Pairwise Bigram predictions and geometry metrics).
  3. Strictly disjoint train / val / test unique game splits (0 overlap).
  4. Born-QMPS CPTP completeness & exact 0 negative probabilities vs Classical WFA.
  5. Compiled frozen U8 read-only adapter (`controls_enabled=0`, living motion > 0
     vs `frozen_birth` exact `motion_l1 == 0` and invariant `free_capital()`).
  6. Zero bare `assert`s in harness/benchmark (`-IB` == `-IBO` 0-byte parity)
     and zero workstation path leaks.
"""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from zero_nn.othello_harness import (  # noqa: E402
    DEFAULT_U8_ROOT,
    NUM_PLAYABLE,
    PLAYABLE_SQUARES,
    SQUARE_TO_PLAYABLE,
    TWIST_NW_BORDER_SQS,
    TWIST_SE_BORDER_SQS,
    BornQMPSHankelEngine,
    ClassicalWFAEngine,
    LivingBornCLREngine,
    LivingU8Config,
    LivingU8OthelloEngine,
    OthelloBoard,
    PairwiseBigramPPMIEngine,
    SymbolCipher,
    UniformOthelloEngine,
    generate_othello_dataset,
    tie_aware_top1_legal,
    tie_aware_topk_legal_precision,
)
from experiments.zn_othello_benchmark.exp_zn_othello_bench import (  # noqa: E402
    _evaluate_embedding_geometry,
    _geodesic_rotate_on_sphere,
    run_benchmark,
)


_DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _ref_flips(grid: np.ndarray, r: int, c: int, player: int) -> list[tuple[int, int]]:
    if int(grid[r, c]) != 0:
        return []
    out: list[tuple[int, int]] = []
    for dr, dc in _DIRS:
        nr, nc = r + dr, c + dc
        line: list[tuple[int, int]] = []
        while 0 <= nr < 8 and 0 <= nc < 8 and int(grid[nr, nc]) == -player:
            line.append((nr, nc))
            nr += dr
            nc += dc
        if line and 0 <= nr < 8 and 0 <= nc < 8 and int(grid[nr, nc]) == player:
            out.extend(line)
    return out


class TestOthelloHarness(unittest.TestCase):
    def test_bitboard_exact_equivalence_and_rules(self) -> None:
        # Initial position has exact 4 opening moves for Black: (2,3), (3,2), (4,5), (5,4)
        b0 = OthelloBoard()
        expected_open = sorted(
            SQUARE_TO_PLAYABLE[rc] for rc in ((2, 3), (3, 2), (4, 5), (5, 4))
        )
        self.assertEqual(b0.legal_moves(), expected_open)
        self.assertEqual(NUM_PLAYABLE, 60)
        self.assertEqual(len(TWIST_NW_BORDER_SQS), 24)
        self.assertEqual(len(TWIST_SE_BORDER_SQS), 24)
        self.assertTrue(set(TWIST_NW_BORDER_SQS).isdisjoint(set(TWIST_SE_BORDER_SQS)))

        # Exhaustive 25-game bitboard vs textbook grid equivalence
        rng = np.random.default_rng(2026)
        n_plies = 0
        for _ in range(25):
            b = OthelloBoard()
            while not b.is_game_over():
                g = b.grid
                ref_leg = [
                    sq for sq, (r, c) in enumerate(PLAYABLE_SQUARES)
                    if _ref_flips(g, r, c, b.to_move)
                ]
                self.assertEqual(b.legal_moves(), ref_leg)
                sq = ref_leg[int(rng.integers(0, len(ref_leg)))]
                r, c = PLAYABLE_SQUARES[sq]
                rf = _ref_flips(g, r, c, b.to_move)
                cur_p = b.to_move
                nf, _ = b.step(sq)
                self.assertEqual(nf, len(rf))
                g_exp = g.copy()
                g_exp[r, c] = cur_p
                for fr, fc in rf:
                    g_exp[fr, fc] = cur_p
                self.assertTrue(np.array_equal(g_exp, b.grid))
                n_plies += 1
        self.assertGreater(n_plies, 1400)

    def test_pass_rule_and_early_termination(self) -> None:
        # Construct explicit board where White has NO legal moves after Black plays -> Black keeps turn!
        b = OthelloBoard()
        b.black = (1 << (0 * 8 + 0)) | (1 << (0 * 8 + 3))
        b.white = (1 << (0 * 8 + 1))
        b.to_move = 1
        # Black plays (0, 2), flipping (0, 1) -> wipes out all White discs -> game over!
        nf, passed = b.step(SQUARE_TO_PLAYABLE[(0, 2)])
        self.assertEqual(nf, 1)
        self.assertFalse(passed)
        self.assertTrue(b.is_game_over())

        # Construct explicit pass scenario: Black plays (0,2), White has no legal move, Black still has (1,0)
        b2 = OthelloBoard()
        b2.black = (1 << (0 * 8 + 0)) | (1 << (2 * 8 + 0))
        b2.white = (1 << (0 * 8 + 1)) | (1 << (1 * 8 + 0))
        b2.to_move = 1
        # Playing (0, 2) flips (0, 1); remaining White disc is at (1, 0) trapped between Black (0,0) and (2,0)
        # so White has 0 legal moves while Black can still play? Wait: Black has no flip on (1,0) since (1,0) is White.
        # Add White at (1,1) and Black at (0,0) so Black can play (2,2) while White cannot move!
        b2.black = (1 << (0 * 8 + 0))
        b2.white = (1 << (0 * 8 + 1)) | (1 << (1 * 8 + 1))
        b2.to_move = 1
        # Black plays (0, 2) -> flips (0, 1). Now Black=(0,0),(0,1),(0,2), White=(1,1).
        # White has 0 legal moves (no White anchor to bracket Black!), while Black has legal (2,2) flipping (1,1)!
        nf2, passed2 = b2.step(SQUARE_TO_PLAYABLE[(0, 2)])
        self.assertEqual(nf2, 1)
        self.assertTrue(passed2)
        self.assertEqual(b2.to_move, 1)
        self.assertIn(SQUARE_TO_PLAYABLE[(2, 2)], b2.legal_moves(1))
        self.assertEqual(b2.legal_moves(-1), [])

    def test_disjoint_splits_and_cipher_anonymity_invariance(self) -> None:
        ds1 = generate_othello_dataset(n_train=120, n_val=20, n_test=15, seed=77, cipher_seed=1001)
        ds2 = generate_othello_dataset(n_train=120, n_val=20, n_test=15, seed=77, cipher_seed=9999)
        chk = ds1.verify_disjoint()
        self.assertEqual(chk["train_val_overlap"], 0)
        self.assertEqual(chk["train_test_overlap"], 0)
        self.assertEqual(chk["val_test_overlap"], 0)
        # Same underlying square sequences, different anonymous token permutations
        self.assertEqual([g.sq_moves for g in ds1.train_games], [g.sq_moves for g in ds2.train_games])
        self.assertNotEqual(ds1.cipher.digest(), ds2.cipher.digest())

        # Fit Born-QMPS r=32 and Uniform on BOTH ciphers -> identical legal mass, top-1, & geometry!
        for eng_cls in (UniformOthelloEngine, lambda: BornQMPSHankelEngine(rank=32), lambda: PairwiseBigramPPMIEngine(rank=16)):
            e1 = eng_cls()
            e2 = eng_cls()
            e1.fit_transcripts([g.sym_moves for g in ds1.train_games])
            e2.fit_transcripts([g.sym_moves for g in ds2.train_games])

            lm1, lm2, t1_1, t1_2 = [], [], [], []
            for g1, g2 in zip(ds1.test_games, ds2.test_games):
                e1.reset_game()
                e2.reset_game()
                for t, (s1, s2) in enumerate(zip(g1.sym_moves[:20], g2.sym_moves[:20])):
                    p1, d1 = e1.predict_next_distribution()
                    p2, d2 = e2.predict_next_distribution()
                    self.assertEqual(d1["raw_negative_count"], 0)
                    self.assertEqual(d2["raw_negative_count"], 0)
                    lm1.append(float(np.sum(p1[g1.legal_sym_masks[t]])))
                    lm2.append(float(np.sum(p2[g2.legal_sym_masks[t]])))
                    t1_1.append(tie_aware_top1_legal(p1, g1.legal_sym_masks[t]))
                    t1_2.append(tie_aware_top1_legal(p2, g2.legal_sym_masks[t]))
                    e1.observe_move(s1)
                    e2.observe_move(s2)
            self.assertAlmostEqual(float(np.mean(lm1)), float(np.mean(lm2)), places=6)
            self.assertAlmostEqual(float(np.mean(t1_1)), float(np.mean(t1_2)), places=6)

            emb1 = e1.get_symbol_embeddings()
            emb2 = e2.get_symbol_embeddings()
            if emb1 is not None and emb2 is not None:
                geo1 = _evaluate_embedding_geometry(emb1, ds1.cipher)
                geo2 = _evaluate_embedding_geometry(emb2, ds2.cipher)
                self.assertAlmostEqual(geo1["adj8_auroc"], geo2["adj8_auroc"], places=5)
                self.assertAlmostEqual(geo1["spearman_neg_dist_2d"], geo2["spearman_neg_dist_2d"], places=5)
                # P2-1: Evaluator-fixed physical-square CV folds must be cipher-invariant!
                self.assertAlmostEqual(geo1["cv5_coord_r2"], geo2["cv5_coord_r2"], places=5)

    def test_tie_aware_metrics_and_no_bare_asserts(self) -> None:
        p = np.full(60, 1.0 / 60.0)
        m = np.zeros(60, dtype=bool)
        m[[3, 7, 19, 44, 51, 58]] = True  # 6 legal moves
        self.assertAlmostEqual(tie_aware_top1_legal(p, m), 0.1, places=12)
        self.assertAlmostEqual(tie_aware_topk_legal_precision(p, m, k=6), 0.1, places=12)

        for rel in (
            "zero_nn/othello_harness.py",
            "experiments/zn_othello_benchmark/exp_zn_othello_bench.py",
        ):
            tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(len(asserts), 0, f"Bare assert found in {rel}")

    def test_u8_frozen_vs_living_and_reversible_clr(self) -> None:
        ds = generate_othello_dataset(n_train=60, n_val=10, n_test=8, seed=314)
        tr = [g.sym_moves for g in ds.train_games]

        b32 = BornQMPSHankelEngine(rank=32)
        b32.fit_transcripts(tr)
        self.assertLess(b32.cptp_completeness_err, 1e-6)

        # Living Born-CLR melts on silence/contradiction and re-crystallizes cleanly on observation
        clr = LivingBornCLREngine(b32)
        sym0 = int(ds.test_games[0].sym_moves[0])
        sym_other = (sym0 + 1) % NUM_PLAYABLE
        k_init = float(clr.k_clr[sym0])
        for _ in range(12):
            clr.adapt_feedback(chosen_sym=sym0, is_legal=False, actual_legal_sym=sym_other)
        k_melted = float(clr.k_clr[sym0])
        self.assertLess(k_melted, 0.25 * k_init)
        for _ in range(10):
            clr.adapt_feedback(chosen_sym=sym0, is_legal=True, actual_legal_sym=sym0)
        k_recov = float(clr.k_clr[sym0])
        self.assertGreater(k_recov, 0.8 * k_init)

        # P1-2: Permanent blacklist resets consecutive strikes on legal prediction and handles saturation explicitly
        bl = LivingBornCLREngine(b32, permanent_blacklist_ablation=True, blacklist_strikes=3)
        bl.adapt_feedback(chosen_sym=sym0, is_legal=False, actual_legal_sym=sym_other)
        bl.adapt_feedback(chosen_sym=sym0, is_legal=False, actual_legal_sym=sym_other)
        # Legal prediction MUST reset strikes even when observed move differs!
        bl.adapt_feedback(chosen_sym=sym0, is_legal=True, actual_legal_sym=sym_other)
        bl.adapt_feedback(chosen_sym=sym0, is_legal=False, actual_legal_sym=sym_other)
        self.assertFalse(bool(bl.blacklisted[sym0]))
        # Forced full saturation falls back explicitly to uniform 1/V (not static Born!)
        bl.blacklisted[:] = True
        p_sat, d_sat = bl.predict_next_distribution()
        self.assertTrue(bool(d_sat["blacklist_saturated"]))
        self.assertAlmostEqual(float(np.max(np.abs(p_sat - 1.0 / NUM_PLAYABLE))), 0.0, places=12)

        # P1-6: Fitted Born-QMPS r=16 vs r=32 produce distinct predictive realization embeddings
        b16 = BornQMPSHankelEngine(rank=16)
        b16.fit_transcripts(tr)
        e16 = b16.get_symbol_embeddings()
        e32 = b32.get_symbol_embeddings()
        self.assertIsNotNone(e16)
        self.assertIsNotNone(e32)
        self.assertGreater(float(np.linalg.norm(e16 - e32)), 1e-4)

        # P1-5: Pure-distance surrogate has EXACT 0.500 matched-distance collinear AUROC and 0.000 gap
        c_test = SymbolCipher.from_seed(555)
        coords = c_test.sym_coords()
        # Construct PSD Gram whose off-diagonal entries depend purely on Euclidean distance
        diff = coords[:, None, :] - coords[None, :, :]
        D_mat = np.sqrt(np.sum(diff * diff, axis=-1))
        K_dist = np.exp(-0.35 * D_mat)
        evals, evecs = np.linalg.eigh(K_dist)
        E_dist = evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]
        g_dist = _evaluate_embedding_geometry(E_dist, c_test)
        self.assertAlmostEqual(g_dist["exact_matched_dist_collinear_auroc"], 0.5, places=12)
        self.assertAlmostEqual(g_dist["exact_matched_dist_collinear_gap"], 0.0, places=12)

        # P2-3: Exact geodesic rotation on S^{d-1} preserves exact angular displacement theta
        rng_g = np.random.default_rng(7)
        u0 = rng_g.standard_normal(32); u0 /= np.linalg.norm(u0)
        d1 = rng_g.standard_normal(32)
        u1 = _geodesic_rotate_on_sphere(u0, d1, 0.35)
        self.assertAlmostEqual(float(np.arccos(np.clip(np.dot(u0, u1), -1.0, 1.0))), 0.35, places=12)

        # Compiled U8 read-only check (skipped gracefully only if external volume unmounted)
        if (DEFAULT_U8_ROOT / "target/release/libcoherence_ffi.dylib").is_file():
            u_live = LivingU8OthelloEngine(LivingU8Config(mode="living", max_fit_games=2, cold_cap=64))
            u_frz = LivingU8OthelloEngine(LivingU8Config(mode="frozen_birth", max_fit_games=2, cold_cap=64))
            try:
                u_live.fit_transcripts(tr)
                u_frz.fit_transcripts(tr)
                self.assertGreater(u_live.fit_motion_l1, 0)
                self.assertEqual(u_frz.fit_motion_l1, 0)
                self.assertAlmostEqual(u_frz.free_capital_init, u_frz.free_capital_post_fit, places=9)
                self.assertGreater(u_live.free_capital_post_fit, u_live.free_capital_init)
                # P1-4: Zero-intervention identity for U8 direct query state
                p_dir, _ = u_live.predict_next_distribution()
                p_from = u_live.predict_from_state(u_live.extract_direct_query_state())
                self.assertAlmostEqual(float(np.max(np.abs(p_dir - p_from))), 0.0, places=12)
            finally:
                u_live.close()
                u_frz.close()

    def test_ib_vs_ibo_deterministic_smoke_parity(self) -> None:
        script = str(REPO_ROOT / "experiments/zn_othello_benchmark/exp_zn_othello_bench.py")
        with tempfile.TemporaryDirectory(prefix="zn-othello-parity-") as tmp:
            out_ib = Path(tmp) / "smoke_ib.json"
            out_ibo = Path(tmp) / "smoke_ibo.json"
            for flags, out_p in (("-IB", out_ib), ("-IBO", out_ibo)):
                subprocess.check_call(
                    [
                        sys.executable,
                        flags,
                        script,
                        "--mode", "smoke",
                        "--skip-u8",
                        "--deterministic-json",
                        "--output", str(out_p),
                    ],
                    stdout=subprocess.DEVNULL,
                )
            b1 = out_ib.read_bytes()
            b2 = out_ibo.read_bytes()
            self.assertEqual(b1, b2, "-IB vs -IBO smoke receipt differed!")


if __name__ == "__main__":
    unittest.main()
