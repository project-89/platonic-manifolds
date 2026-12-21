"""Unit tests for Past-Future Hankel Realization, Born-QMPS, Living CliffordCLR, and ZN-H1/H2."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from zero_nn.hankel_realization import (
    LivingCliffordCLRConfig,
    LivingCliffordCLRHankel,
    evaluate_3bit_parity_separation,
    evaluate_reset_forgetting_gate,
    run_two_path_commutation_test,
    sample_haar_orthogonal,
    solve_operator_intertwining_orthogonal,
    verify_jordan_wielandt_coherence_capital,
    weighted_amplitude_hankel,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise AssertionError(msg)


def test_zero_bare_asserts_and_forbidden_imports_in_hankel_bundle() -> None:
    rel_files = [
        "zero_nn/hankel_realization.py",
        "experiments/zn_h1_hankel_realization/exp_zn_h1_hankel_realization.py",
        "experiments/zn_h2_multibranch_steering/exp_zn_h2_multibranch_steering.py",
    ]
    forbidden_top = {"scipy", "sklearn", "pickle", "tensorflow", "keras", "jax"}
    for rel in rel_files:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            _require(not isinstance(node, ast.Assert), f"Bare assert found in {rel}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    _require(top not in forbidden_top, f"Forbidden import {top} in {rel}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                _require(top not in forbidden_top, f"Forbidden from-import {top} in {rel}")


def test_3bit_parity_separation_exact() -> None:
    res = evaluate_3bit_parity_separation()
    _require(res["passed"], f"3-bit parity gate failed: {res}")
    _require(res["max_pairwise_marginal_diff"] <= 1e-13, "Pairwise marginals must match identically")
    _require(res["hankel_unif_rank"] == 1 and res["hankel_par_rank"] == 2, "Expected rank 1 vs 2")
    _require(abs(res["hankel_par_s2"] - math.log(2.0)) <= 1e-13, "Expected S_2 = log(2)")
    _require(abs(res["hankel_acc_par"] - 1.0) <= 1e-13, "Expected 100% Hankel parity accuracy")
    _require(res["negative_scores_par"] == 0, "Born-QMPS must have zero negative scores")


def test_weighted_amplitude_entanglement_and_jw_identity() -> None:
    rng = np.random.default_rng(12345)
    p_past = rng.gamma(1.3, 1.0, size=9)
    p_past /= np.sum(p_past)
    P_cond = rng.gamma(0.9, 1.0, size=(9, 7))
    P_cond /= np.sum(P_cond, axis=1, keepdims=True)
    amp = weighted_amplitude_hankel(p_past, P_cond)
    _require(amp.max_identity_residual <= 1e-13, f"Entanglement residual too large: {amp.max_identity_residual}")
    _require(amp.s2_past <= amp.log_rank + 1e-13, "MPS bond bound violated")
    jw = verify_jordan_wielandt_coherence_capital(amp.H_amp)
    _require(jw.max_residual <= 1e-12, f"JW Coherence Capital residual too large: {jw.max_residual}")


def test_reset_forgetting_and_stinespring_dilation() -> None:
    res = evaluate_reset_forgetting_gate(seed=20261221)
    _require(res["passed"], f"Reset/forgetting gate failed: {res}")
    _require(res["reset_operator_rank"] == 1, "Reset Kraus operator must be rank 1")
    _require(res["max_post_reset_pairwise_dist"] <= 1e-13, "Reset must merge distinct states")
    _require(res["min_orthogonal_post_reset_dist"] >= 1.0, "O(r) rotation cannot merge distinct states")
    _require(res["stinespring_partial_trace_err"] <= 1e-13, "Stinespring partial trace mismatch")


def test_operator_intertwining_det_minus_one_and_non_tautological_commutation() -> None:
    rng = np.random.default_rng(777)
    r = 6
    raw = rng.standard_normal((3, r, r))
    G = np.einsum("aij,aik->jk", raw, raw)
    evals, evecs = np.linalg.eigh(0.5 * (G + G.T))
    G_inv_sqrt = (evecs * (1.0 / np.sqrt(np.maximum(evals, 1e-12)))) @ evecs.T
    K_ops = np.einsum("aij,jk->aik", raw, G_inv_sqrt)

    R_star = sample_haar_orthogonal(r, rng, det=-1)
    B_ops = [R_star.T @ K_ops[a] @ R_star for a in range(3)]
    res2 = solve_operator_intertwining_orthogonal(
        [K_ops[0], K_ops[1]], [B_ops[0], B_ops[1]], R_true=R_star, include_transpose=True
    )
    _require(res2.sign_invariant_err is not None and res2.sign_invariant_err <= 1e-13,
             f"Failed exact O(r) recovery: {res2}")
    _require(abs(res2.det_R_hat - (-1.0)) <= 1e-13, "Must recover det(R) = -1 reflection")

    phi0 = np.ones(r, dtype=np.float64) / math.sqrt(float(r))
    anchors = np.eye(r, dtype=np.float64)[:3]
    uni = np.full(3, 1.0 / 3.0, dtype=np.float64)
    donor = LivingCliffordCLRHankel(K_ops, phi0, anchors, uni, LivingCliffordCLRConfig())
    R_wrong = sample_haar_orthogonal(r, rng, det=+1)
    comm = run_two_path_commutation_test(
        donor_init=donor,
        update_tokens=[0, 1, 2, 0, 1, 0, 2, 1, 2, 2],
        query_prefixes=[[0], [1], [2], [0, 1], [1, 2], [2, 0]],
        R_true=R_star,
        R_est=res2.R_hat,
        R_wrong=R_wrong,
    )
    _require(comm["operator_commutation_fro_err_est"] <= 1e-12, "Operator commutation error too high")
    _require(comm["operator_commutation_fro_err_wrong_rot"] > 1.0, "Wrong rotation must fail operator commutation")
    _require(comm["path_a_donor_update_transplanted_into_recipient"]["max_tvd"] <= 1e-12, "Transplant diverged")
    _require(comm["wrong_rotation_transplant_control"]["mean_tvd"] > 0.15, "Wrong rotation transplant must fail")
    _require(comm["path_a_vs_path_b_state_injection"]["max_tvd"] <= 1e-12, "State injection diverged")
    _require(comm["donor_total_dk_norm"] > 0.0, "Living update must have dK/dt != 0")


def test_zn_h2_prompt_prefix_alias_boundary_and_dryrun() -> None:
    from experiments.zn_h2_multibranch_steering.exp_zn_h2_multibranch_steering import (
        ALL_RELATIONS,
        COUNTRY_COHORT,
        PROMPT_TEMPLATES,
        SHARED_PROMPT_PREFIX,
        _match_aliases,
        run_dryrun_verification,
        validate_cohort_and_pairs,
    )

    validate_cohort_and_pairs()
    # Verify byte-identical shared prefix through `{subject}` across all 4 branches
    for rel in ALL_RELATIONS:
        p = PROMPT_TEMPLATES[rel].format(subject="Brazil")
        _require(p.startswith(SHARED_PROMPT_PREFIX.format(subject="Brazil")), f"Prefix mismatch on {rel}")
    # Verify bounded alias matching rejects substring false positives
    _require(not _match_aliases("European Union", ["euro"]), "False positive substring match on euro")
    _require(_match_aliases("the euro.", ["euro"]), "Valid euro match failed")
    _require(_match_aliases("Brasília.", ["brasilia", "brasília"]), "Valid Brasilia match failed")

    res = run_dryrun_verification(seed=20261221)
    _require(res["passed"], f"ZN-H2 dry-run verification failed: {res}")
    _require(res["donor_core"]["donor_continent_excluded"], "Continent must be excluded from donor core")
    _require(res["test2_counterfactual_external_living_swap"]["summary"]["max_anchor_drift"] == 0.0,
             "Counterfactual swap must keep 0.0 anchor drift")
    _require(len(COUNTRY_COHORT) == 38, "Expected 38-country cohort (26 train + 12 test)")
