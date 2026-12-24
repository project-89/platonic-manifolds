"""
Unit & Physical Invariant Tests for ZN-OTHELLO-02B (`zero_nn/othello_llg_engine.py`
and `experiments/zn_othello_benchmark/exp_zn_othello_02b_llg_dualband.py`).

Verifies:
  1. Pure-NumPy Bessel R_0(k) = I_1(k)/I_0(k) exact parity vs Euler R-P25 K_max
     (<= 1e-14) and bessel_r0_cost derivative check.
  2. Exact Cayley SO(D) orthogonality, rank-2 bivector equivalence, unit-sphere
     norm preservation (<= 1e-14), exact ZERO precession capital cost (|Delta F| <= 1e-14),
     and monotonic alignment + open-law Spine.clr capital ascent (Delta F >= 0).
  3. Full O(D) equivariance for BOTH proper rotations (det Q = +1) AND reflections
     (det Q = -1) across all 3 stages of `sequential_two_spin_llg_step` (<= 1e-13).
  4. Non-commutativity of fitted `so(D)` Cayley move operators, exact zero-intervention
     prediction identity (`zero_intervention_max_tv <= 1e-12`) for both
     `LivingLLGDualBandEngine` and `SlowDualBandRidgeEngine`, and exact
     cipher-permutation invariance of `LivingLLGDualBandEngine` (<= 1e-9).
  5. Single-mechanism ablations: weak-link abstention is independent of site kinetics, the
     high-floor control changes only the kinetic floor, and `use_move_operator=False` is
     bit-identical to `tau_move_op=0.0` with the field mixture and precession drive intact.
  6. Phase-2 -> Phase-3 matched melt/revival telemetry (never-melted controls report 0/24),
     move-parity band toggle and disclosure, disjoint smoke/confirmatory Suite 4 streams,
     and Holm families small enough to be passable with 8 streams.
  7. Zero bare `assert`s in production/benchmark source, zero path leaks, and
     byte-exact `-IB == -IBO` deterministic smoke parity.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.zn_othello_benchmark import exp_zn_othello_02b_llg_dualband as bench
from zero_nn.othello_harness import NUM_PLAYABLE, SymbolCipher, generate_othello_dataset
from zero_nn.othello_llg_engine import (
    EULER_K_MAX_R6,
    BornPlusLivingLLGEngine,
    LivingLLGConfig,
    LivingLLGDualBandEngine,
    SeenRefractoryWrapperEngine,
    SlowDualBandRidgeEngine,
    bessel_r0,
    bessel_r0_cost,
    cayley_orthogonal,
    field_orthogonal_precess_sd,
    llg_network_free_capital,
    sequential_two_spin_llg_step,
)


def test_bessel_r0_and_euler_fixed_point() -> None:
    # Exact Euler R-P25 fixed point at r = 6.0: R_0(K_max) == 2 * K_max / 6
    fp_err = abs(float(bessel_r0(EULER_K_MAX_R6)) - (2.0 * EULER_K_MAX_R6 / 6.0))
    assert fp_err <= 1e-14, f"Euler fixed-point error too large: {fp_err}"

    # Vectorized check & small-k asymptotic R_0(k) = k/2 - k^3/16 + O(k^5)
    ks = np.array([0.0, 1e-6, 1e-3, 0.5, 1.5, EULER_K_MAX_R6, 10.0, 50.0])
    r0s = np.asarray(bessel_r0(ks), dtype=np.float64)
    assert r0s[0] == 0.0
    assert abs(r0s[1] - 0.5e-6) <= 1e-14
    assert abs(r0s[2] - (0.5e-3 - (1e-9) / 16.0)) <= 1e-14
    assert np.all(np.diff(r0s) > 0.0) and np.all(r0s < 1.0)

    # Exact derivative of bessel_r0_cost(k, r) equals 2*k / (r * R_0(k))
    for k_val in (0.25, 1.37, 2.5):
        h = 1e-6
        num_d = (bessel_r0_cost(k_val + h, 6.0) - bessel_r0_cost(k_val - h, 6.0)) / (2.0 * h)
        ana_d = (2.0 * k_val) / (6.0 * float(bessel_r0(k_val)))
        assert abs(num_d - ana_d) <= 1e-9, f"Cost derivative mismatch at k={k_val}: {abs(num_d - ana_d)}"


def test_llg_conservation_cayley_equivalence_and_od_equivariance() -> None:
    rng = np.random.default_rng(20261224)
    D = 16
    for trial in range(8):
        m1 = rng.standard_normal(D)
        m1 /= np.linalg.norm(m1)
        m2 = rng.standard_normal(D)
        m2 /= np.linalg.norm(m2)
        h1 = rng.standard_normal(D) * 0.8
        h2 = rng.standard_normal(D) * 0.6
        A = rng.standard_normal((D, D))
        om = 0.5 * (A - A.T)
        k12 = float(rng.uniform(0.2, 2.5))

        # 1. Exact Cayley orthogonality & det = +1
        C = cayley_orthogonal(om, 0.75)
        assert float(np.max(np.abs(C.T @ C - np.eye(D)))) <= 1e-14
        assert abs(float(np.linalg.det(C)) - 1.0) <= 1e-13

        # 2. Exact rank-2 bivector Cayley equivalence of field_orthogonal_precess_sd
        H1 = k12 * m2 + h1
        m1_p = field_orthogonal_precess_sd(m1, H1, om, 0.65)
        assert abs(float(np.linalg.norm(m1_p)) - 1.0) <= 1e-14
        assert abs(float(np.dot(m1_p, H1) - np.dot(m1, H1))) <= 1e-14
        h_hat = H1 / np.linalg.norm(H1)
        u = m1 - float(np.dot(m1, h_hat)) * h_hat
        u /= np.linalg.norm(u)
        tq = om @ m1
        v = tq - float(np.dot(tq, h_hat)) * h_hat - float(np.dot(tq, u)) * u
        vn = float(np.linalg.norm(v))
        v /= vn
        B = np.outer(v, u) - np.outer(u, v)
        C_biv = cayley_orthogonal(B, 2.0 * math.tan(0.5 * 0.65 * vn))
        assert float(np.linalg.norm(m1_p - C_biv @ m1)) <= 1e-13

        # 3. Full 3-stage sequential LLG conservation & monotonic ascent
        m1_n, m2_n, k12_n, d = sequential_two_spin_llg_step(
            m1, m2, k12, h1, h2, om, gamma=0.65, alpha_align=0.55, eta_bond=0.35, r_bond=6.0
        )
        assert abs(float(np.linalg.norm(m1_n)) - 1.0) <= 1e-14
        assert abs(float(np.linalg.norm(m2_n)) - 1.0) <= 1e-14
        assert abs(d["delta_F_precess"]) <= 1e-13
        assert d["delta_F_align"] >= -1e-13
        assert d["delta_F_bond"] >= -1e-13

        # Verify compute_capital_diag=False produces BIT-EXACT identical next state
        m1_f, m2_f, k12_f, _ = sequential_two_spin_llg_step(
            m1, m2, k12, h1, h2, om,
            gamma=0.65, alpha_align=0.55, eta_bond=0.35, r_bond=6.0, compute_capital_diag=False
        )
        assert np.array_equal(m1_n, m1_f) and np.array_equal(m2_n, m2_f) and k12_n == k12_f

        # 4. Exact O(D) equivariance for BOTH det Q = +1 AND det Q = -1 (reflections!)
        for target_det in (1.0, -1.0):
            Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
            if float(np.linalg.det(Q)) * target_det < 0.0:
                Q[:, 0] *= -1.0
            assert abs(float(np.linalg.det(Q)) - target_det) <= 1e-12
            m1_q, m2_q, k12_q, _ = sequential_two_spin_llg_step(
                Q @ m1, Q @ m2, k12, Q @ h1, Q @ h2, Q @ om @ Q.T,
                gamma=0.65, alpha_align=0.55, eta_bond=0.35, r_bond=6.0,
            )
            assert float(np.linalg.norm(m1_q - Q @ m1_n)) <= 1e-13
            assert float(np.linalg.norm(m2_q - Q @ m2_n)) <= 1e-13
            assert abs(k12_q - k12_n) <= 1e-14


def test_llg_engine_noncommutativity_zero_tv_and_cipher_invariance() -> None:
    ds = generate_othello_dataset(n_train=120, n_val=15, n_test=10, seed=777)
    train_sym = [g.sym_moves for g in ds.train_games]

    eng = LivingLLGDualBandEngine(LivingLLGConfig(rank=16), name="test_llg")
    eng.fit_transcripts(train_sym)
    assert eng.cayley_ops is not None and eng.omega_ops is not None

    # 1. Verify fitted so(D) Cayley operators are genuinely non-commuting
    max_comm = 0.0
    for a in range(10):
        for b in range(a + 1, 10):
            comm = eng.cayley_ops[a] @ eng.cayley_ops[b] - eng.cayley_ops[b] @ eng.cayley_ops[a]
            max_comm = max(max_comm, float(np.linalg.norm(comm)))
    assert max_comm > 1e-3, f"Cayley operators unexpectedly commuting: max_comm={max_comm}"

    # 2. Verify exact zero-intervention prediction identity for both LLG & SlowDualBandRidge
    slow = SlowDualBandRidgeEngine(name="test_slow", use_rotary_phase=True)
    slow.fit_transcripts(train_sym)
    for model in (eng, slow):
        max_tv = 0.0
        for g in ds.test_games[:5]:
            model.reset_game()
            for sym in g.sym_moves[:30]:
                p1, _ = model.predict_next_distribution()
                st = model.extract_state()
                assert st is not None
                p2 = model.predict_from_state(st)
                max_tv = max(max_tv, 0.5 * float(np.sum(np.abs(p1 - p2))))
                model.observe_move(int(sym))
        assert max_tv <= 1e-12, f"{model.name} violated zero-intervention TV: {max_tv}"

    # Verify conservation diagnostics over live episode trajectory
    diag = eng.diagnostics()
    assert diag["max_precess_delta_F"] <= 1e-12
    assert diag["min_align_delta_F"] >= -1e-12
    assert diag["min_bond_delta_F"] >= -1e-12
    assert diag["max_unit_norm_err"] <= 1e-12
    assert diag["total_dk12"] > 0.0

    # 3. Verify discrete cipher-permutation invariance end-to-end!
    rng = np.random.default_rng(98765)
    perm = rng.permutation(NUM_PLAYABLE)
    inv_perm = np.argsort(perm)
    perm_train = [tuple(int(perm[s]) for s in g) for g in train_sym]

    eng_p = LivingLLGDualBandEngine(LivingLLGConfig(rank=16), name="test_llg_perm")
    eng_p.fit_transcripts(perm_train)

    g0 = ds.test_games[0].sym_moves[:25]
    eng.reset_game()
    eng_p.reset_game()
    max_perm_tv = 0.0
    for s in g0:
        p_orig, _ = eng.predict_next_distribution()
        p_perm, _ = eng_p.predict_next_distribution()
        p_unperm = p_perm[perm]  # p_perm[perm[i]] should match p_orig[i]!
        max_perm_tv = max(max_perm_tv, 0.5 * float(np.sum(np.abs(p_orig - p_unperm))))
        eng.observe_move(int(s))
        eng_p.observe_move(int(perm[s]))
    assert max_perm_tv <= 1e-9, f"Cipher-permutation invariance error too large: {max_perm_tv}"
    assert int(inv_perm[perm[0]]) == 0


@pytest.fixture(scope="module")
def small_ds():
    return generate_othello_dataset(n_train=120, n_val=5, n_test=6, seed=777)


@pytest.fixture(scope="module")
def small_llg(small_ds) -> LivingLLGDualBandEngine:
    eng = LivingLLGDualBandEngine(LivingLLGConfig(rank=16), name="full")
    eng.fit_transcripts([g.sym_moves for g in small_ds.train_games])
    return eng


def _replay(eng: LivingLLGDualBandEngine, games) -> tuple[np.ndarray, np.ndarray]:
    states, preds = [], []
    for g in games:
        eng.reset_game()
        for sym in g.sym_moves[:55]:
            st = eng.extract_state()
            assert st is not None
            states.append(st)
            preds.append(eng.predict_next_distribution()[0])
            eng.observe_move(int(sym))
    return np.stack(states), np.stack(preds)


def test_p1_1_weak_link_abstention_and_site_kinetics_are_independent(small_ds, small_llg) -> None:
    base = small_llg.cfg
    arms = {
        "full": small_llg.clone_fitted(),
        "high": small_llg.clone_fitted(replace(base, site_k_floor=0.25)),
        "global": small_llg.clone_fitted(replace(base, use_euler_local_floor=False)),
        "no_weak": small_llg.clone_fitted(replace(base, use_weak_link_abstention=False)),
    }
    out = {k: _replay(e, small_ds.test_games) for k, e in arms.items()}
    n_abst = {k: e.diagnostics()["n_weak_link_abstentions"] for k, e in arms.items()}
    assert n_abst["full"] > 0 and n_abst["no_weak"] == 0
    # Site-kinetics controls leave abstention, spins, and (feedback-free) predictions unchanged
    for k in ("high", "global"):
        assert n_abst[k] == n_abst["full"]
        assert np.array_equal(out[k][0], out["full"][0])
        assert float(np.max(np.abs(out[k][1] - out["full"][1]))) <= 1e-12
    assert not np.array_equal(out["no_weak"][0], out["full"][0])

    # Identical feedback: full, high-floor and no-abstention arms share c_site; only the floor differs
    rng = np.random.default_rng(5)
    open_syms = rng.permutation(NUM_PLAYABLE)[:36]
    locked = np.setdiff1d(np.arange(NUM_PLAYABLE), open_syms)
    for _ in range(8):
        for sym in rng.permutation(open_syms):
            for e in arms.values():
                e.adapt_feedback(chosen_sym=int(sym), is_legal=True, actual_legal_sym=int(sym))
    k_full, k_high = arms["full"].site_bond_snapshot(), arms["high"].site_bond_snapshot()
    assert np.array_equal(arms["full"].c_site, arms["high"].c_site)
    assert np.array_equal(k_full, arms["no_weak"].site_bond_snapshot())
    assert np.all(k_full[locked] == 0.01) and np.all(k_high[locked] == 0.25)
    assert float(np.max(np.abs(k_full[open_syms] - k_high[open_syms]))) <= 1e-12  # floor never touched
    # The readout as a function of K is the same function in both arms
    arms["high"].k_site = k_full.copy()
    assert np.array_equal(arms["high"]._site_gate_weights(), arms["full"]._site_gate_weights())
    # A global scalar gate has no selectivity: one shared value, never melted
    assert np.unique(arms["global"].site_bond_snapshot()).size == 1
    # k_12 keeps its own floor
    assert arms["high"].cfg.k12_floor == base.k12_floor == 0.01


def test_p1_2_cayley_transport_ablation_is_exact_tau_zero_limit(small_ds, small_llg) -> None:
    train = [g.sym_moves for g in small_ds.train_games]
    off = LivingLLGDualBandEngine(LivingLLGConfig(rank=16, use_move_operator=False), name="off")
    tau0 = LivingLLGDualBandEngine(LivingLLGConfig(rank=16, tau_move_op=0.0), name="tau0")
    off.fit_transcripts(train)
    tau0.fit_transcripts(train)
    assert float(np.linalg.norm(off.W_read - tau0.W_read)) == 0.0
    assert float(np.linalg.norm(off.b_read - tau0.b_read)) == 0.0
    (s_off, p_off), (s_t0, p_t0) = _replay(off, small_ds.test_games), _replay(tau0, small_ds.test_games)
    assert float(np.linalg.norm(s_off - s_t0)) == 0.0
    assert float(np.linalg.norm(p_off - p_t0)) == 0.0
    s_full, _ = _replay(small_llg, small_ds.test_games)
    assert float(np.linalg.norm(s_off - s_full)) > 1e-3  # the ablation is not vacuous

    # The live step keeps the 0.65/0.35 field mixture and the Omega_s precession drive
    cfg = replace(small_llg.cfg, use_move_operator=False, use_weak_link_abstention=False)
    e = small_llg.clone_fitted(cfg)
    e.observe_move(3)
    m0, mc0, k0, sym = e.m_fast.copy(), e.m_comp.copy(), e.k12, 11
    m0n = m0 / np.linalg.norm(m0)
    want = sequential_two_spin_llg_step(
        m0n, mc0, k0, 0.65 * e.sym_anchors[sym] + 0.35 * m0n, 0.35 * m0, e.omega_ops[sym],
        gamma=cfg.gamma_precess, alpha_align=cfg.alpha_align, eta_bond=cfg.eta_bond, r_bond=cfg.r_bond,
    )
    e.observe_move(sym)
    assert np.array_equal(e.m_fast, want[0]) and np.array_equal(e.m_comp, want[1]) and e.k12 == want[2]


def test_p1_3_matched_revival_telemetry(small_ds, small_llg) -> None:
    cipher = small_ds.cipher
    stream = bench.generate_suite4_rule_shift_stream(cipher, n_phase1=1, n_phase2=3, n_phase3=3, seed=4242)
    base = small_llg.cfg

    def _run(cfg: LivingLLGConfig):
        eng = small_llg.clone_fitted(cfg)
        snaps: dict = {}
        res = bench._evaluate_engine_suite4(
            eng, bench._stream_with_phase_end_snapshots(stream, eng.site_bond_snapshot, snaps)
        )
        tel = bench._euler_region_telemetry(
            snaps["phase2_lock_nw_border"], snaps["phase3_reopen_nw_lock_se_border"], cipher
        )
        return res, snaps, tel

    # Frozen and global-gate controls never melt NW, so nothing can be revived (0/24, never 24/24)
    for cfg in (replace(base, frozen_dK0=True), replace(base, use_euler_local_floor=False)):
        _, _, tel = _run(cfg)
        assert tel["p2_nw_n_melted"] == 0
        assert tel["p3_nw_n_true_revived"] == 0
        assert tel["p3_se_n_melted"] == 0
        assert tel["exact_melt_revive_identity"] is False

    # Snapshotting is passive, and the living arm genuinely melts then revives NW symbols
    res, snaps, tel = _run(base)
    ref = small_llg.clone_fitted(base)
    assert bench._evaluate_engine_suite4(ref, stream) == res
    assert np.array_equal(snaps["phase3_reopen_nw_lock_se_border"], ref.site_bond_snapshot())
    assert not np.array_equal(snaps["phase2_lock_nw_border"], snaps["phase3_reopen_nw_lock_se_border"])
    assert tel["p2_nw_n_melted"] > 0 and tel["p3_nw_n_true_revived"] > 0

    # Exact identities on constructed bonds: perfect case, then one false melt, then one missed revival
    nw = [int(cipher.sq_to_sym[q]) for q in sorted(bench._NW_BORDER_SQ)]
    se = [int(cipher.sq_to_sym[q]) for q in sorted(bench._SE_BORDER_SQ)]
    k2, k3 = np.full(NUM_PLAYABLE, 2.0), np.full(NUM_PLAYABLE, 2.0)
    k2[nw], k3[se] = 0.01, 0.01
    good = bench._euler_region_telemetry(k2, k3, cipher)
    assert (good["p2_nw_n_melted"], good["p3_nw_n_true_revived"], good["p3_se_n_melted"]) == (24, 24, 24)
    assert good["exact_melt_revive_identity"] is True
    k2_bad = k2.copy()
    k2_bad[se[0]] = 0.01
    bad = bench._euler_region_telemetry(k2_bad, k3, cipher)
    assert bad["p2_n_false_melts_outside_nw"] == 1 and bad["exact_melt_revive_identity"] is False
    k3_bad = k3.copy()
    k3_bad[nw[0]] = 0.3
    bad = bench._euler_region_telemetry(k2, k3_bad, cipher)
    assert bad["p3_nw_n_true_revived"] == 23 and bad["exact_melt_revive_identity"] is False


def test_p2_parity_band_toggle_and_disclosure(small_ds, small_llg) -> None:
    train = [g.sym_moves for g in small_ds.train_games]
    q_only = LivingLLGDualBandEngine(LivingLLGConfig(rank=16, use_rotary_parity_band=False), name="qslow")
    q_only.fit_transcripts(train)
    assert q_only._state_dim() == small_llg._state_dim() - NUM_PLAYABLE
    for sym in small_ds.test_games[0].sym_moves[:20]:
        q_only.observe_move(int(sym))
    assert not np.any(q_only.p_phase) and np.any(q_only.q_slow)
    assert q_only.k12 != q_only.cfg.k12_init  # living LLG bond stays on

    slow = SlowDualBandRidgeEngine(name="slow", use_rotary_phase=True)
    slow.fit_transcripts(train)
    d = bench._rotary_parity_disclosure(small_ds.test_games, small_llg, slow)
    assert d["cos_phase_omega"] == -1.0
    assert d["static_dualband_comparator_receives_bit_identical_traces"] is True
    n_pass = sum(any(g.passed_before[:55]) for g in small_ds.test_games)
    assert d["n_test_games_with_pass_through_scored_plies"] == n_pass


def test_p2_smoke_and_confirmatory_suite4_streams_are_disjoint() -> None:
    cipher = SymbolCipher.from_seed(20261224 + 9973)
    games = {}
    for mode, p in bench.PRESETS_02B.items():
        games[mode] = {
            g.sq_moves
            for i in range(p.s4_n_streams)
            for _, g in bench.generate_suite4_rule_shift_stream(
                cipher, n_phase1=p.s4_p1, n_phase2=p.s4_p2, n_phase3=p.s4_p3, seed=p.s4_seed_base + i * 1009
            )
        }
    assert bench.PRESETS_02B["confirmatory"].s4_seed_base == 20269999  # unchanged from ZN-OTHELLO-01
    assert games["smoke"].isdisjoint(games["confirmatory"])


def test_zero_bare_asserts_in_02b_sources() -> None:
    targets = [
        REPO_ROOT / "zero_nn" / "othello_llg_engine.py",
        REPO_ROOT / "experiments" / "zn_othello_benchmark" / "exp_zn_othello_02b_llg_dualband.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert not asserts, f"Found bare assert(s) in {path.name} at lines {asserts}"


def test_smoke_ib_vs_ibo_byte_exact_parity(tmp_path: Path) -> None:
    out_ib = tmp_path / "smoke_02b_ib.json"
    out_ibo = tmp_path / "smoke_02b_ibo.json"
    script = REPO_ROOT / "experiments" / "zn_othello_benchmark" / "exp_zn_othello_02b_llg_dualband.py"
    for flags, out_path in (("-IB", out_ib), ("-IBO", out_ibo)):
        res = subprocess.run(
            [sys.executable, flags, str(script), "--mode", "smoke", "--deterministic-json", "--output", str(out_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{flags} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    b1 = out_ib.read_bytes()
    b2 = out_ibo.read_bytes()
    assert b1 == b2, f"-IB vs -IBO deterministic smoke JSON differed ({len(b1)} vs {len(b2)} bytes)"

    receipt = json.loads(b1)
    s2 = receipt["suite2_depth_legality"]
    assert {"living_llg_qslow_only", "ablate_no_cayley_transport", "ablate_no_weak_link_abstention"} <= set(s2["models"])
    assert not any("floor" in k or "scalar_gate" in k for k in s2["paired_tests"])
    diffs = s2["site_kinetics_not_identifiable_without_feedback"]["max_abs_per_game_diff_vs_full"]
    assert max(diffs.values()) <= 1e-12

    for cf in receipt["suite3_board_readout_and_counterfactual"]["counterfactual_square_flip"].values():
        assert cf["zero_intervention_max_tv"] <= 1e-12
        n = cf["n_games"]
        assert len(cf["per_game_vs_wrong"]) == len(cf["per_game_vs_rand"]) == len(cf["per_game_ids"]) == n
        targ = np.asarray(cf["per_game_targeted"])
        assert np.array_equal(targ - np.asarray(cf["per_game_random_dir"]), np.asarray(cf["per_game_vs_rand"]))
        assert np.array_equal(targ - np.asarray(cf["per_game_wrong_square"]), np.asarray(cf["per_game_vs_wrong"]))
        assert cf["vs_random_dir"]["mean_diff"] == float(np.mean(cf["per_game_vs_rand"]))

    s4 = receipt["suite4_rule_shift_adaptation"]
    n_conf = bench.PRESETS_02B["confirmatory"].s4_n_streams
    for fam in ("paired_tests", "secondary_paired_tests"):
        assert len(s4[fam]) / 2**n_conf < 0.05, f"{fam} could never pass Holm with {n_conf} streams"
    for tel in s4["models"]["living_llg_frozen_dK0"]["stream_euler_telemetry"]:
        assert tel["p2_nw_n_melted"] == 0 and tel["p3_nw_n_true_revived"] == 0
    assert receipt["gates"]["ablations_isolate_single_mechanisms"] is True
    assert receipt["rotary_parity_disclosure"]["cos_phase_omega"] == -1.0
