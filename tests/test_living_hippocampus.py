"""Unit tests for ZN-H3 Living External Hippocampus (CliffordCLR streaming controller)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from zero_nn.living_hippocampus import (
    CONTROLLER_NAMES,
    HippocampusControllerSuite,
    LivingHippocampusConfig,
    generate_three_phase_noisy_stream,
    solve_clr_crystal_fixed_point,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise AssertionError(msg)


def test_zero_bare_asserts_and_forbidden_imports_in_zn_h3_bundle() -> None:
    rel_files = [
        "zero_nn/living_hippocampus.py",
        "experiments/zn_h3_living_hippocampus/exp_zn_h3_living_hippocampus.py",
    ]
    forbidden_top = {"scipy", "sklearn", "pickle", "tensorflow", "keras", "jax"}
    for rel in rel_files:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            _require(not isinstance(node, ast.Assert), f"Bare assert found in {rel}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    _require(alias.name.split(".")[0] not in forbidden_top, f"Forbidden import in {rel}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                _require(node.module.split(".")[0] not in forbidden_top, f"Forbidden from-import in {rel}")


def test_clr_pitchfork_bifurcation_threshold_exact() -> None:
    # At r_coord = 4.0, c_crit = 2/4 = 0.50: subcritical c <= 0.50 -> k* = 0; supercritical c > 0.50 -> k* > 0
    _require(solve_clr_crystal_fixed_point(0.20, 4.0) == 0.0, "Subcritical bond must melt to 0")
    _require(solve_clr_crystal_fixed_point(0.50, 4.0) == 0.0, "Critical boundary must have k*=0")
    k_star = solve_clr_crystal_fixed_point(1.0, 4.0)
    res = abs(1.0 * math.tanh(k_star) - (2.0 * k_star) / 4.0)
    _require(k_star > 1.9 and res <= 1e-12, f"Bad crystal fixed point: k*={k_star}, res={res}")


def test_hysteresis_burst_immunity_vs_direct_and_argmax_ema() -> None:
    cfg = LivingHippocampusConfig()
    suite = HippocampusControllerSuite(n_candidates=6, init_idx=0, cfg=cfg)
    # Ambient noise tick (index 4) inside calm Phase 1 followed by a 2-tick coherent false rumor burst (index 3)!
    for obs in (0, 0, 4, 0, 3, 3):
        out = suite.step(obs)
    # At end of 2-tick burst under mild ambient noise: BOTH direct_overwrite AND argmax_ema flip to rumor 3,
    # while the seeded CliffordCLR crystal stays locked on incumbent 0!
    _require(int(np.argmax(out["living_clr"])) == 0, "CliffordCLR must resist 2-tick false rumor burst")
    _require(float(out["living_clr"][0]) > 0.90, f"Expected pure CLR weight > 0.90, got {out['living_clr'][0]}")
    _require(int(np.argmax(out["direct_overwrite"])) == 3, "Direct overwrite should flip on burst")
    _require(int(np.argmax(out["argmax_ema"])) == 3, "Argmax EMA should flip on 2-tick burst under mild noise")
    _require(float(out["linear_ema"][0]) < 0.50, "Linear EMA should show substantial rumor contamination")

    # Now apply a sustained unannounced reversal to index 2 (10 consecutive ticks) -> CLR must switch cleanly!
    for _ in range(10):
        out = suite.step(2)
    _require(int(np.argmax(out["living_clr"])) == 2, "CliffordCLR must switch on sustained reversal")
    _require(float(out["living_clr"][2]) > 0.98, f"Expected converged reversal > 0.98, got {out['living_clr'][2]}")
    _require(int(np.argmax(out["frozen_dK_zero"])) == 0, "Frozen control must remain at init")


def test_semantic_aliases_reject_cross_language_leakage() -> None:
    from experiments.zn_h2_multibranch_steering.exp_zn_h2_multibranch_steering import (
        COUNTRY_COHORT,
        LivingEntityAttributeHankelCore,
        _match_aliases,
    )
    from experiments.zn_h3_living_hippocampus.exp_zn_h3_living_hippocampus import (
        STREAM_SCENARIOS,
        _aliases_for_rel_value,
        validate_scenarios,
    )

    core = LivingEntityAttributeHankelCore.build(COUNTRY_COHORT, dim_max=25)
    validate_scenarios(core)
    _require(len(STREAM_SCENARIOS) == 8, "Expected 8 distinct-country scenarios")
    _require(len({sc["entity"] for sc in STREAM_SCENARIOS}) == 8, "Scenarios must use 8 strictly distinct countries")

    eng_al = _aliases_for_rel_value(core, "language", "english")
    swa_al = _aliases_for_rel_value(core, "language", "swahili")
    _require(not _match_aliases("French.", eng_al), "English aliases must reject French")
    _require(not _match_aliases("Irish.", eng_al), "English aliases must reject Irish")
    _require(_match_aliases("English.", eng_al), "English aliases must accept English")
    _require(not _match_aliases("English.", swa_al), "Swahili aliases must reject English")
    _require(_match_aliases("Swahili.", swa_al), "Swahili aliases must accept Swahili")


def test_three_phase_stream_generator_and_zn_h3_dryrun_pass() -> None:
    rng = np.random.default_rng(777)
    st = generate_three_phase_noisy_stream(n_candidates=5, phase_values=(0, 1, 2), rng=rng)
    _require(len(st["obs_seq"]) == 60 and len(st["true_seq"]) == 60, "Expected 60-tick stream")
    _require(len(st["burst_ends"]) == 3 and len(st["steady_ticks"]) == 3, "Expected 3 bursts & 3 steady ticks")
    _require(set(CONTROLLER_NAMES) == {
        "living_clr", "linear_ema", "argmax_ema", "direct_overwrite",
        "win5_majority", "ungated_additive", "frozen_dK_zero",
    }, "Unexpected controller list")

    from experiments.zn_h3_living_hippocampus.exp_zn_h3_living_hippocampus import run_dryrun_benchmark

    res = run_dryrun_benchmark(n_worlds=16, base_seed=20261223)
    _require(res["passed"], f"ZN-H3 dry-run failed: {res['holm_pvalues']} | {res['summary_by_arm']}")
    _require(res["max_anchor_drift"] == 0.0, "Anchor bath drifted!")
    _require(res["donor_continent_excluded"], "Continent must be excluded from donor core")
