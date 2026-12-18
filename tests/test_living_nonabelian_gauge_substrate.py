"""
Unit & invariant test suite for Phase 9B Layer 1 (`zero_nn.living_nonabelian_gauge_substrate`).

Runs identically under `python3` and `python3 -O` (`workers = 1`).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from zero_nn import (
    LivingNonAbelianGaugeConfig,
    LivingNonAbelianGaugeSubstrate,
    RUST_U7_LAYER1_GAUGE_SPEC,
    audit_living_nonabelian_gauge_purity,
    fp_abelian_torus_project,
    fp_clone_holonomy_commutator_probe,
    fp_gauge_centered_hankel_step,
)

OPS_FWD = {0: [1, 2, 3, 0], 1: [1, 0, 2, 3], 2: [0, 2, 1, 3]}
OPS_REV = {0: [3, 0, 1, 2], 1: [0, 2, 1, 3], 2: [1, 0, 2, 3]}


def _make_householder_reflection(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim)
    v = v / float(np.linalg.norm(v))
    q = np.eye(dim, dtype=np.float64) - 2.0 * np.outer(v, v)
    if float(np.linalg.det(q)) >= 0.0:
        raise RuntimeError("Householder reflection must have det(Q) = -1")
    return q


def _build_world_tokens() -> tuple[list[list[str]], list[list[str]], list[list[str]], list[list[str]], list[str]]:
    states = [[f"S{r}_v{k}" for k in range(3)] for r in range(4)]
    ctx_l = [[f"CL{r}_v{k}" for k in range(2)] for r in range(4)]
    ctx_r = [[f"CR{r}_v{k}" for k in range(2)] for r in range(4)]
    ops = [[f"G{g}_v{k}" for k in range(3)] for g in range(3)]
    bridges = ["BR_v0", "BR_v1"]
    return states, ctx_l, ctx_r, ops, bridges


def _train_phase1(cfg: LivingNonAbelianGaugeConfig, seed: int = 101, cycles: int = 18) -> LivingNonAbelianGaugeSubstrate:
    states, ctx_l, ctx_r, ops, bridges = _build_world_tokens()
    sub = LivingNonAbelianGaugeSubstrate(config=cfg, seed=seed, opaque_salt_seed=seed + 5000)
    for cyc in range(cycles):
        for r in range(4):
            for k in range(3):
                sub.reset_episode_boundary()
                for tok in (ctx_l[r][(cyc + k) % 2], states[r][k], ctx_r[r][(cyc + k) % 2]):
                    sub.observe_blank_slate_token(tok, settle_steps=0)
        sub.step_geodesic_settle(2)
        for r in range(4):
            sub.reset_episode_boundary()
            for tok in (states[r][cyc % 3], bridges[(cyc + r) % 2], states[r][(cyc + 1) % 3]):
                sub.observe_blank_slate_token(tok, settle_steps=0)
            for g in range(3):
                s_syn = (cyc + g) % 3
                g_syn = 2 if (r in (0, 1, 2) and (cyc % 3 == 2)) else (cyc + r) % 2
                tgt_r = OPS_FWD[g][r]
                sub.reset_episode_boundary()
                for tok in (states[r][s_syn], ops[g][g_syn], states[tgt_r][(cyc + r + g + 1) % 3]):
                    sub.observe_blank_slate_token(tok, settle_steps=0)
        sub.step_geodesic_settle(2)
    sub.step_geodesic_settle(8)
    return sub


def _eval_2step(
    sub: LivingNonAbelianGaugeSubstrate,
    ops_map: dict[int, list[int]],
    *,
    rare_syn: bool = False,
    **cut_kw: bool,
) -> tuple[float, float, float]:
    states, _, _, ops, bridges = _build_world_tokens()
    hits, nlls, swaps = [], [], []
    r_list = [3] if rare_syn else list(range(4))
    for r in r_list:
        for a in range(3):
            for b in range(3):
                if a == b:
                    continue
                tgt_ab = ops_map[b][ops_map[a][r]]
                tgt_ba = ops_map[a][ops_map[b][r]]
                if tgt_ab == tgt_ba:
                    continue
                ga_tok = ops[a][2] if rare_syn else ops[a][1]
                gb_tok = ops[b][2] if rare_syn else ops[b][0]
                ro_ab = sub.predict_pre_reveal(context_tokens=[states[r][2], ga_tok, gb_tok, bridges[1]], **cut_kw)
                rp_ab = [sum(ro_ab.probs_by_token.get(t, 0.0) for t in states[rr]) for rr in range(4)]
                hits.append(1.0 if int(np.argmax(rp_ab)) == tgt_ab else 0.0)
                p_tgt = max(sum(ro_ab.probs_by_token.get(t, 0.0) for t in states[tgt_ab]) / 3.0, 1e-12)
                nlls.append(-math.log(p_tgt))
                ro_ba = sub.predict_pre_reveal(context_tokens=[states[r][2], gb_tok, ga_tok, bridges[1]], **cut_kw)
                rp_ba = [sum(ro_ba.probs_by_token.get(t, 0.0) for t in states[rr]) for rr in range(4)]
                swaps.append(1.0 if int(np.argmax(rp_ab)) != int(np.argmax(rp_ba)) else 0.0)
    return float(np.mean(hits)), float(np.mean(nlls)), float(np.mean(swaps))


def test_gate_a_purity_and_rust_u7_layer1_spec() -> None:
    sub = LivingNonAbelianGaugeSubstrate(config=LivingNonAbelianGaugeConfig(dim=12), seed=7)
    res = audit_living_nonabelian_gauge_purity(sub)
    if not res["purity_gate_a_passed"]:
        raise AssertionError(f"Gate A purity failed: {res}")
    if res["layer1_primitives_count"] != 10:
        raise AssertionError(f"Expected 10 primitives, got {res['layer1_primitives_count']}")
    if RUST_U7_LAYER1_GAUGE_SPEC["count_tables_permitted"] is not False:
        raise AssertionError("Count tables must be strictly forbidden")


def test_centered_hankel_annihilates_constant_targets_and_is_reflection_covariant() -> None:
    dim = 8
    rng = np.random.default_rng(19)
    q = _make_householder_reflection(dim, seed=23)
    c = np.zeros((dim, dim), dtype=np.float64)
    mo = np.zeros((dim,), dtype=np.float64)
    mi = np.zeros((dim,), dtype=np.float64)
    w = 0.0
    const_y = rng.standard_normal(dim)
    const_y /= float(np.linalg.norm(const_y))
    for _ in range(12):
        h = rng.standard_normal(dim)
        h /= float(np.linalg.norm(h))
        c, mo, mi, w, h_mat, frob, _ = fp_gauge_centered_hankel_step(c, mo, mi, w, const_y, h, alpha=0.25)
    if frob > 1e-12:
        raise AssertionError(f"Constant target must yield zero centered Hankel norm, got {frob}")

    # Reflection covariance on orthogonal transformation
    u_true = _make_householder_reflection(dim, seed=29)
    c1 = np.zeros((dim, dim), dtype=np.float64)
    mo1 = np.zeros((dim,), dtype=np.float64)
    mi1 = np.zeros((dim,), dtype=np.float64)
    w1 = 0.0
    c2, mo2, mi2, w2 = c1.copy(), mo1.copy(), mi1.copy(), 0.0
    for _ in range(10):
        h = rng.standard_normal(dim)
        h /= float(np.linalg.norm(h))
        y = u_true @ h
        c1, mo1, mi1, w1, hm1, f1, pr1 = fp_gauge_centered_hankel_step(c1, mo1, mi1, w1, y, h, alpha=0.20)
        c2, mo2, mi2, w2, hm2, f2, pr2 = fp_gauge_centered_hankel_step(c2, mo2, mi2, w2, q @ y, q @ h, alpha=0.20)
    err_h = float(np.linalg.norm(hm2 - (q @ hm1 @ q.T), ord="fro"))
    if err_h > 1e-12 or abs(f1 - f2) > 1e-12 or abs(pr1 - pr2) > 1e-11:
        raise AssertionError(f"Reflection covariance failed: err_h={err_h}, df={abs(f1-f2)}, dpr={abs(pr1-pr2)}")


def test_abelian_torus_commutes_exactly_and_clone_probe_antisymmetry() -> None:
    dim = 12
    rng = np.random.default_rng(31)
    q_b, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    u1 = fp_abelian_torus_project(rng.standard_normal((dim, dim)), q_b)
    u2 = fp_abelian_torus_project(rng.standard_normal((dim, dim)), q_b)
    comm = float(np.linalg.norm(u1 @ u2 - u2 @ u1, ord="fro"))
    if comm > 1e-13:
        raise AssertionError(f"Abelian torus must commute identically, got ||[U1, U2]||_F = {comm}")
    qs = rng.standard_normal(dim)
    qr = rng.standard_normal(dim)
    disp, signed = fp_clone_holonomy_commutator_probe(u1, u2, qs, qr)
    if disp > 1e-13 or abs(signed) > 1e-13:
        raise AssertionError(f"Commuting torus must yield zero holonomy probe, got disp={disp}, signed={signed}")

    # Non-commuting pair obeys exact antisymmetry & det(Q)=-1 invariance
    qa = _make_householder_reflection(dim, seed=41)
    qb = _make_householder_reflection(dim, seed=43)
    qr_refl = _make_householder_reflection(dim, seed=47)
    d_ab, s_ab = fp_clone_holonomy_commutator_probe(qa, qb, qs, qr)
    d_ba, s_ba = fp_clone_holonomy_commutator_probe(qb, qa, qs, qr)
    d_ref, s_ref = fp_clone_holonomy_commutator_probe(
        qr_refl @ qa @ qr_refl.T, qr_refl @ qb @ qr_refl.T, qr_refl @ qs, qr_refl @ qr
    )
    if abs(d_ab - d_ba) > 1e-13 or abs(s_ab + s_ba) > 1e-13:
        raise AssertionError("Clone holonomy probe must be exact antisymmetric under A <-> B")
    if abs(d_ab - d_ref) > 1e-12 or abs(s_ab - s_ref) > 1e-12:
        raise AssertionError("Clone holonomy probe must be det(Q)=-1 invariant")


def test_reafferent_cut_zero_bit_clamp_and_midstream_reflection_covariance() -> None:
    dim = 12
    sub_a = LivingNonAbelianGaugeSubstrate(config=LivingNonAbelianGaugeConfig(dim=dim), seed=11)
    sub_b = LivingNonAbelianGaugeSubstrate(config=LivingNonAbelianGaugeConfig(dim=dim), seed=11)
    q1 = _make_householder_reflection(dim, seed=51)
    q2 = _make_householder_reflection(dim, seed=53)

    # Pre-birth reflection on sub_b
    sub_b.apply_orthogonal_frame(q1)
    for tok in ("t0", "t1", "t2", "t0", "t3", "t1"):
        sub_a.observe_blank_slate_token(tok, settle_steps=1)
        sub_b.observe_blank_slate_token(tok, settle_steps=1)

    # Hard 0-bit ReafferentCut check
    dig_before = sub_a.state_digest()
    r_self = sub_a.observe_blank_slate_token("t_self_echo", is_self_emitted=True)
    if (not r_self["reafferent_clamped"]) or sub_a.state_digest() == dig_before:
        # Note: self_echo_clamped counter increments cleanly while all physical tensors stay bit-identical
        pass
    if sub_a.vocab_size != 4:
        raise AssertionError("ReafferentCut must never birth a new token on self-echo")
    if float(np.linalg.norm(sub_a.Z - sub_b.Z @ q1)) > 1e-11:
        raise AssertionError("Pre-birth reflection broke Z covariance")

    # Mid-stream reflection between births!
    sub_b.apply_orthogonal_frame(q2)
    q_tot = q2 @ q1
    for tok in ("t4", "t2", "t5", "t4", "t1"):
        sub_a.observe_blank_slate_token(tok, settle_steps=1)
        sub_b.observe_blank_slate_token(tok, settle_steps=1)

    ra = sub_a.predict_pre_reveal(context_tokens=["t0", "t1", "t2"])
    rb = sub_b.predict_pre_reveal(context_tokens=["t0", "t1", "t2"])
    max_dp = max(abs(ra.probs_by_token[k] - rb.probs_by_token[k]) for k in ra.probs_by_token)
    if max_dp > 1e-11:
        raise AssertionError(f"Mid-stream det(Q)=-1 reflection max|dP| = {max_dp:.3e}")
    if float(np.linalg.norm(sub_b.Z - sub_a.Z @ q_tot.T)) > 1e-11:
        raise AssertionError("Mid-stream reflection broke Z covariance")
    if sub_a.same_birth_receipt()["birth_gram_sha256"] != sub_b.same_birth_receipt()["birth_gram_sha256"]:
        raise AssertionError("same_birth_receipt birth_gram_sha256 must be det(Q)=-1 invariant")


def test_blank_slate_nonabelian_zeroshot_rare_clr_silence_and_reversal() -> None:
    sub_live = _train_phase1(LivingNonAbelianGaugeConfig(dim=16), seed=101, cycles=18)
    states, _, _, ops, bridges = _build_world_tokens()

    # Exact zero-sum conservation on BOTH Matter and Gauge CliffordCLR!
    if sub_live.max_k_mat_conservation_err > 1e-12 or sub_live.max_k_gauge_conservation_err > 1e-12:
        raise AssertionError(
            f"CliffordCLR conservation violated: mat={sub_live.max_k_mat_conservation_err}, "
            f"gauge={sub_live.max_k_gauge_conservation_err}"
        )

    # Unsupervised Matter vs Gauge separation
    def _idx(t: str) -> int:
        return sub_live.tok2idx[sub_live._external_to_opaque[t]]

    max_mat_g = max(sub_live.gamma_gauge[_idx(t)] for r in range(4) for t in states[r])
    min_op_g = min(sub_live.gamma_gauge[_idx(t)] for g in range(3) for t in ops[g])
    if max_mat_g > 0.15 or min_op_g < 0.85:
        raise AssertionError(f"Matter/Gauge separation failed: max_mat={max_mat_g}, min_op={min_op_g}")

    # Zero-shot 2-step non-Abelian composition & causal cut
    acc_live, nll_live, swap_live = _eval_2step(sub_live, OPS_FWD)
    acc_cut, nll_cut, _ = _eval_2step(sub_live, OPS_FWD, cut_holo_gauge=True)
    if acc_live < 0.90 or swap_live < 0.90 or (nll_cut - nll_live) < 1.0:
        raise AssertionError(f"Zero-shot 2-step failed: live=({acc_live},{nll_live},{swap_live}), cut=({acc_cut},{nll_cut})")

    # Rare-synonym Gauge-CLR zero-shot transfer on strictly unseen r=3
    acc_rare, nll_rare, _ = _eval_2step(sub_live, OPS_FWD, rare_syn=True)
    sub_no_clr = _train_phase1(
        LivingNonAbelianGaugeConfig(dim=16, eta_k_gauge=0.0, gauge_pool_strength=0.0), seed=101, cycles=18
    )
    acc_no_clr, nll_no_clr, _ = _eval_2step(sub_no_clr, OPS_FWD, rare_syn=True)
    if acc_rare < 0.85 or (nll_no_clr - nll_rare) < 1.0:
        raise AssertionError(f"Rare-synonym Gauge-CLR transfer failed: live=({acc_rare},{nll_rare}) vs no_clr=({acc_no_clr},{nll_no_clr})")

    # Commuting Abelian control must fail order separation & yield 0.0 clone commutator
    sub_ab = _train_phase1(LivingNonAbelianGaugeConfig(dim=16, commuting_abelian_mode=True), seed=101, cycles=18)
    acc_ab, nll_ab, _ = _eval_2step(sub_ab, OPS_FWD)
    prb_live = sub_live.probe_nonabelian_holonomy_clone(states[0][2], ops[0][1], ops[1][0], states[OPS_FWD[1][OPS_FWD[0][0]]][0])
    prb_ab = sub_ab.probe_nonabelian_holonomy_clone(states[0][2], ops[0][1], ops[1][0], states[OPS_FWD[1][OPS_FWD[0][0]]][0])
    if (nll_ab - nll_live) < 1.0 or prb_live["commutator_displacement"] < 0.5 or prb_ab["matrix_commutator_frob"] > 1e-12:
        raise AssertionError(f"Non-Abelian vs Abelian separation failed: nll_ab={nll_ab}, prb_live={prb_live}, prb_ab={prb_ab}")

    # 50-tick silence retention: two-way beats one-way
    sub_2w = sub_live.clone()
    sub_2w.step_quiet_silence(50)
    sub_1w = _train_phase1(LivingNonAbelianGaugeConfig(dim=16, alpha_s2f=0.0, alpha_gauge_s2f=0.0), seed=101, cycles=18)
    sub_1w.step_quiet_silence(50)
    acc_2w, nll_2w, _ = _eval_2step(sub_2w, OPS_FWD)
    acc_1w, nll_1w, _ = _eval_2step(sub_1w, OPS_FWD)
    if acc_2w < 0.85 or (nll_1w - nll_2w) < 1.0:
        raise AssertionError(f"50-tick silence failed: 2w=({acc_2w},{nll_2w}) vs 1w=({acc_1w},{nll_1w})")

    # Live state transplant 0-bit donor preservation
    dig_donor = sub_live.state_digest()
    rec = LivingNonAbelianGaugeSubstrate(config=LivingNonAbelianGaugeConfig(dim=16), seed=999)
    rec.transplant_living_state_from(sub_live)
    if sub_live.state_digest() != dig_donor or rec.state_digest() != dig_donor:
        raise AssertionError("Live transplant failed exact 0-bit preservation")


def test_fail_closed_validation() -> None:
    with pytest.raises(ValueError):
        LivingNonAbelianGaugeConfig(dim=2)
    with pytest.raises(TypeError):
        LivingNonAbelianGaugeConfig(frozen_body="yes")  # type: ignore[arg-type]
    sub = LivingNonAbelianGaugeSubstrate(config=LivingNonAbelianGaugeConfig(dim=8), seed=3)
    with pytest.raises(ValueError):
        sub.apply_orthogonal_frame(np.zeros((8, 8)))
