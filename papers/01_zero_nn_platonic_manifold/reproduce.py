#!/usr/bin/env python3
"""
1-Command CPU Reproducibility Verifier for Paper 1 (v2.1.0):
  "The Analytical Shape of Shared Representations: Coupled-Oscillator Physics,
   Spectral Unification, and Zero-NN Steering of Five Pretrained Language Models"

Runs in < 4 seconds on any laptop CPU (pure NumPy + SciPy, zero GPU, zero NNs).
Verifies all 4 static Paper 1 analytical invariants live via `zero_nn v0.4.0` AND
enforces pinned SHA-256 checksums + exact headline value assertions on Paper 1's
3 frozen 5-LLM benchmark JSON artifacts in `../../results/` (pass
`--allow-missing-artifacts` only when running outside a full repository checkout).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np

# Resolve `zero_nn` via relative repository layout (zero hardcoded machine paths)
HERE = Path(__file__).resolve().parent
CANDIDATES = [
    HERE.parents[1],  # platonic-manifolds root
    HERE.parents[2] if len(HERE.parents) > 2 else HERE,
]
for cand in CANDIDATES:
    if (cand / "zero_nn").is_dir():
        sys.path.insert(0, str(cand))
        break

import zero_nn
from zero_nn import (
    build_sym_knn_coupling,
    fit_rigid_procrustes,
    participation_ratio,
    row_l2_normalize,
    solve_burg_logdet_lohe,
    solve_directed_bipartite_product_sphere,
    solve_nematic_lohe,
    solve_nystrom,
    solve_tikhonov_heat_kernel,
    solve_tikhonov_resolvent,
    verify_infonce_nematic_identity,
    water_filling_diagnostics,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Paper 1 (v2.1.0) static analytical invariants and frozen JSONs.")
    parser.add_argument(
        "--allow-missing-artifacts",
        action="store_true",
        help="Skip Step [5] JSON assertions when running outside a full repository checkout.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=" * 78)
    print(f"PAPER 1 (v2.1.0) — ZERO-NN ANALYTICAL INVARIANTS VERIFIER (zero_nn v{zero_nn.__version__})")
    print("=" * 78)

    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # [1] InfoNCE 2nd-Order Taylor/Moment Expansion == Mean + Nematic Quadrupole
    # ------------------------------------------------------------------
    Z_id = row_l2_normalize(rng.standard_normal((256, 64)))
    print("\n[1] InfoNCE 2nd-Order Moment Expansion <-> Nematic Lohe Algebraic Identity:")
    max_id_err = 0.0
    for beta in (0.5, 1.0, 2.0, 5.0):
        r = verify_infonce_nematic_identity(Z_id, beta=beta)
        max_id_err = max(max_id_err, r["abs_identity_error"])
        print(
            f"    beta={beta:.1f}: |LHS-RHS|={r['abs_identity_error']:.2e} | "
            f"rel_err vs exact E[exp]={r['truncation_rel_error']*100:.3f}%"
        )
        assert r["abs_identity_error"] < 1e-14
    assert max_id_err < 1e-14

    # ------------------------------------------------------------------
    # [2] Spectral Water-Filling, Fiedler Threshold & Strictly Full-Rank Cures
    # ------------------------------------------------------------------
    K2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    wf_k2_low = water_filling_diagnostics(K2, gamma=1.5)
    wf_k2_high = water_filling_diagnostics(K2, gamma=2.5)
    assert abs(wf_k2_low["fiedler_gap"] - 2.0) < 1e-12
    assert wf_k2_low["wf_rank"] == 1 and wf_k2_high["wf_rank"] == 2

    C4_alt = np.array(
        [
            [0.0, 2.0, 0.0, 1.0],
            [2.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 2.0],
            [1.0, 0.0, 2.0, 0.0],
        ]
    )
    wf_c4 = water_filling_diagnostics(C4_alt / 4.0, gamma=1.0)
    assert abs(wf_c4["fiedler_gap"] * 4.0 - 2.0) < 1e-12
    assert wf_c4["wf_rank"] == 2 and abs(wf_c4["wf_pr"] - 1.6) < 1e-12

    centers = row_l2_normalize(rng.standard_normal((6, 24)))
    labels = np.arange(110) % 6
    X = row_l2_normalize(centers[labels] + 0.42 * rng.standard_normal((110, 24)))
    K_at = np.exp(-np.sum((X[:, None, :] - X[:84][None, :, :]) ** 2, axis=2) / 0.5)
    Kt_tt, Kt_at = build_sym_knn_coupling(K_at, n_train=84, knn_k=16)

    wf_g = water_filling_diagnostics(Kt_tt, gamma=2.0, dim=24)
    Z_low_g, _ = solve_nematic_lohe(Kt_tt, None, dim=24, gamma_nem=2.0, steps=120, seed=42)
    Z_nys, _ = solve_nystrom(Kt_tt, None, dim=24, diffusion_t=0.5)
    Z_burg, _, info_burg = solve_burg_logdet_lohe(Kt_tt, None, dim=24, alpha=3.0, steps=140, seed=42)
    Z_res, _ = solve_tikhonov_resolvent(Kt_tt, None, dim=24, delta=1.0)
    Z_heat, _ = solve_tikhonov_heat_kernel(Kt_tt, None, dim=24, beta=2.0)

    pr_low = participation_ratio(Z_low_g)
    pr_nys = participation_ratio(Z_nys)
    pr_burg = participation_ratio(Z_burg)
    pr_res = participation_ratio(Z_res)
    pr_heat = participation_ratio(Z_heat)

    min_eig_burg = float(np.linalg.eigvalsh((Z_burg.T @ Z_burg) / len(Z_burg))[0])
    min_eig_res = float(np.linalg.eigvalsh((Z_res.T @ Z_res) / len(Z_res))[0])
    min_eig_heat = float(np.linalg.eigvalsh((Z_heat.T @ Z_heat) / len(Z_heat))[0])
    print("\n[2] Spectral Water-Filling, Fiedler Threshold & Strictly Full-Rank Cures:")
    print(
        f"    K2 Fiedler gap={wf_k2_low['fiedler_gap']:.1f} (rank@1.5={wf_k2_low['wf_rank']}, "
        f"rank@2.5={wf_k2_high['wf_rank']}) | C4(2,1)@gamma=4: rank={wf_c4['wf_rank']}, PR={wf_c4['wf_pr']:.4f} (8/5)"
    )
    print(
        f"    Graph gamma_Nys={wf_g['gamma_nys']:.2f} | PR: fixed-gamma(2)={pr_low:.2f}, Nyström={pr_nys:.2f} -> "
        f"Burg ODE={pr_burg:.2f} (dE={info_burg['energy_delta']:.4f}), Resolvent={pr_res:.2f}, Heat={pr_heat:.2f}"
    )
    print(
        f"    Full-rank min cov eig (>0): Burg={min_eig_burg:.4e}, Resolvent={min_eig_res:.4e}, Heat={min_eig_heat:.4e}"
    )
    assert info_burg["energy_delta"] < 0.0
    assert pr_burg > pr_low and pr_res > pr_low and pr_heat > pr_low
    assert min_eig_burg > 0.0 and min_eig_res > 0.0 and min_eig_heat > 0.0

    # ------------------------------------------------------------------
    # [3] Jordan-Wielandt Directed Bipartite Product-Sphere PR Boost
    # ------------------------------------------------------------------
    M_asym = rng.standard_normal((40, 40)) + 2.5 * np.roll(np.eye(40), 1, axis=1)
    E_asym, info_asym = solve_directed_bipartite_product_sphere(M_asym, dim=32, power=0.5)
    row_norm_err = float(np.max(np.abs(np.linalg.norm(E_asym, axis=1) - 1.0)))

    M_sym = 0.5 * (M_asym + M_asym.T)
    _, info_sym = solve_directed_bipartite_product_sphere(M_sym, dim=32, power=0.5)
    print("\n[3] Jordan-Wielandt Directed Product-Sphere Harmonic-Mean PR Boost:")
    print(
        f"    Unit-sphere norm err={row_norm_err:.2e} | "
        f"Asym PR={info_asym['pr_product_sphere']:.3f} > HarmLB={info_asym['pr_harmonic_lower_bound']:.3f} "
        f"(gain=+{info_asym['pr_asymmetry_gain']:.3f}) | Sym gain={info_sym['pr_asymmetry_gain']:.2e}"
    )
    assert row_norm_err < 1e-14
    assert info_asym["pr_product_sphere"] > info_asym["pr_harmonic_lower_bound"] + 1e-3
    assert abs(info_sym["pr_asymmetry_gain"]) < 1e-12

    # ------------------------------------------------------------------
    # [4] Rigid Orthogonal Procrustes O(D) Exact Recovery
    # ------------------------------------------------------------------
    Q_true, _ = np.linalg.qr(rng.standard_normal((24, 24)))
    Z_src = row_l2_normalize(rng.standard_normal((120, 24)))
    H_tgt = Z_src @ Q_true
    chart = fit_rigid_procrustes(Z_src[:70], H_tgt[:70], d_proj=24)
    orth_err = float(np.max(np.abs(chart.R.T @ chart.R - np.eye(24))))
    cos_rec = float(np.mean(np.sum(chart.transform_source(Z_src[70:]) * chart.project_target(H_tgt[70:]), axis=1)))
    print("\n[4] Rigid Orthogonal Procrustes O(D) Recovery:")
    print(f"    ||R^T R - I||_max={orth_err:.2e} | Held-out cos={cos_rec:.6f}")
    assert orth_err < 1e-13 and cos_rec > 0.999999

    # ------------------------------------------------------------------
    # [5] Pinned SHA-256 & Headline Assertions on Paper 1's 3 Frozen 5-LLM JSONs
    # ------------------------------------------------------------------
    res_dir = HERE.parents[1] / "results"
    artifact_checks: Dict[str, Tuple[str, str, Callable[[Dict[str, Any]], bool]]] = {
        "results_analytical_theory_suite.json": (
            "6471a80b52fb",
            "lohe_vs_sgd_infonce Gram r == 0.776, unif == -3.72685",
            lambda d: abs(d["law1_nematic_lohe_vs_sgd_infonce"]["gram_correlation_upper_tri"]["lohe_vs_sgd_infonce"] - 0.776) < 1e-9
            and abs(d["law1_nematic_lohe_vs_sgd_infonce"]["wang_isola_metrics_on_train_graph"]["nematic_lohe_g20"]["uniformity_log_exp"] - (-3.72685)) < 1e-9,
        ),
        "results_boltzmann_nematic_pareto.json": (
            "764e29f0cc06",
            "nematic_lohe_g=40 top10 == 0.5994, nystrom_t=0.5 == 0.5933, nystrom_t=0.0 == 0.5033",
            lambda d: abs(d["nematic_lohe_g=40"]["mean_5llm_top10"] - 0.5994) < 1e-9
            and abs(d["nystrom_t=0.5"]["mean_5llm_top10"] - 0.5933) < 1e-9
            and abs(d["nystrom_t=0.0"]["mean_5llm_top10"] - 0.5033) < 1e-9,
        ),
        "results_pareto_burg_resolvent_5llm.json": (
            "92e5c865b907",
            "auto_g=45.4 test388 == 0.6861, prod_sphere == 0.6851, tikh_nys_t=0.0 comb == 0.587",
            lambda d: abs(d["solvers"]["nematic_lohe_auto_g=45.4"]["test_388"]["top10"] - 0.6861) < 1e-9
            and abs(d["solvers"]["product_sphere_wk_x_wd_burg_a1"]["test_388"]["top10"] - 0.6851) < 1e-9
            and abs(d["solvers"]["tikh_nys_t=0.0"]["combined_629"]["top10"] - 0.587) < 1e-9,
        ),
    }

    print("\n[5] Paper 1 Frozen 5-LLM JSON SHA-256 & Headline Assertions:")
    verified = 0
    for fname, (sha_prefix, desc, check_fn) in artifact_checks.items():
        p = res_dir / fname
        if not p.exists():
            if args.allow_missing_artifacts:
                print(f"    [SKIP] {fname} (not present; --allow-missing-artifacts)")
                continue
            raise FileNotFoundError(f"Required frozen benchmark artifact missing: {p}")
        digest = _sha256_file(p)
        assert digest.startswith(sha_prefix), f"SHA-256 mismatch for {fname}: expected {sha_prefix}.., got {digest[:12]}.."
        data = json.loads(p.read_text(encoding="utf-8"))
        assert check_fn(data), f"Headline assertion failed for {fname}: {desc}"
        verified += 1
        print(f"    [PASS] {fname} (sha256:{digest[:12]}..) — {desc}")
    if not args.allow_missing_artifacts:
        assert verified == len(artifact_checks)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"ALL 4 PAPER 1 (v2.1.0) ANALYTICAL INVARIANTS + {verified}/{len(artifact_checks)} JSON AUDITS PASSED IN {elapsed:.2f}s!")
    print("=" * 78)


if __name__ == "__main__":
    main()
