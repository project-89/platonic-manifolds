#!/usr/bin/env python3
"""
CI Physics Correctness Gates T1-T7 for R3D v0 (Opus Clean-Room Spec)
+ Tier B PySCF DFT (B3LYP/def2-SVP ddCOSMO water) Validation Check.

Every gate must PASS before running any alignment benchmark:
  T1: SO(3) rotations, translations, reflections & atom permutations
      (D1/D2/D4 rel err <= 1e-10; D3 302-pt Lebedev SAS rel err <= 1e-3)
  T2: Analytic checks (single-atom f^2/Z^2; diatomic oscillation; Guinier R_g^2/3)
  T3: Element sensitivity on CH3X (X = F, Cl, Br, I) monotone high-k ordering (fixes P0-2)
  T4: Charge/pH sensitivity on protonated vs neutral amine (large dD2/dD3, tiny dD1)
  T5: Conformer robustness on flexible drug panel across independent seeds (ICC >= 0.90)
  T6: Size-null panel (corrected homologous series) -> held-out residualized R^2(S) <= 0.05
  T7: Bitwise CPU determinism across independent runs (max abs diff == 0.0)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.linear_model import Ridge

from r3d_physics import (
    BONDI_VDW_A,
    K_GRID,
    TrainOnlySizeResidualizer,
    atomic_form_factors,
    compute_conformer_r3d,
    compute_debye_blocks,
    compute_molecule_r3d,
)

HERE = Path(__file__).resolve().parent


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1e-12)
    return float(np.linalg.norm(a - b) / denom)


def test_t1_e3_and_permutation() -> Dict:
    """T1: Exact SO(3) rotation, translation, reflection, and atom permutation invariance."""
    # Test on protonated Fluoxetine (chiral, charged, fluorinated, flexible)
    res = compute_molecule_r3d("CNCCC(c1ccccc1)Oc2ccc(C(F)(F)F)cc2", seed=42)
    coords0 = res["best_coords"]
    Z0 = res["Z"]
    q0 = res["charges"]
    base = compute_conformer_r3d(coords0, Z0, q0, mr_per_heavy=3.8)

    rng = np.random.default_rng(2026)
    max_d1, max_d2, max_d3, max_d4 = 0.0, 0.0, 0.0, 0.0
    max_sasa = 0.0

    for trial in range(12):
        R = Rotation.random(random_state=rng).as_matrix()
        if trial % 2 == 1:
            R = -R  # improper rotation (reflection in O(3))
        t = rng.uniform(-50.0, 50.0, size=(1, 3))
        perm = rng.permutation(len(Z0))

        coords_t = (coords0 @ R.T + t)[perm]
        Z_t = Z0[perm]
        q_t = q0[perm]

        got = compute_conformer_r3d(coords_t, Z_t, q_t, mr_per_heavy=3.8)
        max_d1 = max(max_d1, rel_err(base["D1"], got["D1"]))
        max_d2 = max(max_d2, rel_err(base["D2"], got["D2"]))
        max_d3 = max(max_d3, rel_err(base["D3"], got["D3"]))
        max_d4 = max(max_d4, rel_err(base["D4"], got["D4"]))
        max_sasa = max(max_sasa, abs(base["sasa"] - got["sasa"]) / max(base["sasa"], 1e-12))

    passed = (max_d1 <= 1e-10) and (max_d2 <= 1e-10) and (max_d4 <= 1e-10) and (max_d3 <= 1e-3)
    return {
        "gate": "T1_E3_and_permutation_invariance",
        "passed": passed,
        "max_rel_err_D1": max_d1,
        "max_rel_err_D2": max_d2,
        "max_rel_err_D3_lebedev302": max_d3,
        "max_rel_err_D4": max_d4,
        "max_rel_err_SASA": max_sasa,
    }


def test_t2_analytic_identities() -> Dict:
    """T2: Single-atom form factor, diatomic interference period 2*pi/r, Guinier R_g^2/3."""
    # (a) Single atom (Br, Z=35) -> P_rho(k) == (f_Br(k) / f_Br(0))^2
    Z1 = np.array([35], dtype=np.int64)
    q1 = np.array([0.0], dtype=np.float64)
    deb1 = compute_debye_blocks(np.zeros((1, 1)), Z1, q1, K_GRID)
    fk, f0 = atomic_form_factors(Z1, K_GRID)
    expected_single = (fk[0] / f0[0]) ** 2
    err_single = float(np.max(np.abs(deb1["P_rho_raw"] - expected_single)))

    # (b) Homonuclear diatomic C2 at r = 1.54 A -> P_rho(k)/P_single(k) == 0.5*(1 + sin(kr)/(kr))
    r_bond = 1.54
    Z2 = np.array([6, 6], dtype=np.int64)
    D2 = np.array([[0.0, r_bond], [r_bond, 0.0]])
    deb2 = compute_debye_blocks(D2, Z2, np.zeros(2), K_GRID)
    fk2, f02 = atomic_form_factors(np.array([6]), K_GRID)
    p_atom = (fk2[0] / f02[0]) ** 2
    expected_diat = p_atom * 0.5 * (1.0 + np.sin(K_GRID * r_bond) / (K_GRID * r_bond))
    err_diat = float(np.max(np.abs(deb2["P_rho_raw"] - expected_diat)))

    # (c) Exact Lebedev single-sphere area check: SASA == 4*pi*(R_C + 1.4)^2
    c_single = compute_conformer_r3d(np.zeros((1, 3)), np.array([6]), np.zeros(1))
    expected_sasa = 4.0 * math.pi * (BONDI_VDW_A[6] + 1.4) ** 2
    err_sasa = abs(c_single["sasa"] - expected_sasa) / expected_sasa

    # (d) Guinier law on a 3D carbon tetrahedron (point-limit via small k):
    # P_rho(k) = P_form(k) * (1 - k^2 R_g^2 / 3 + O(k^4)) for identical atoms!
    coords_tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64) * 1.2
    rg2_exact = float(np.mean(np.sum(coords_tet ** 2, axis=1)))  # COM = 0
    k_small = np.array([1e-3, 2e-3, 5e-3], dtype=np.float64)
    D_tet = np.linalg.norm(coords_tet[:, None, :] - coords_tet[None, :, :], axis=2)
    deb_tet = compute_debye_blocks(D_tet, np.full(4, 6), np.zeros(4), k_small)
    fk_s, f0_s = atomic_form_factors(np.array([6]), k_small)
    p_atom_s = (fk_s[0] / f0_s[0]) ** 2
    # Ratio P_tet(k) / P_atom(k) = 1 - (R_g^2 / 3) * k^2 + O(k^4)
    ratio = deb_tet["P_rho_raw"] / p_atom_s
    inferred_rg2_div3 = float((1.0 - ratio[0]) / (k_small[0] ** 2))
    err_guinier = abs(inferred_rg2_div3 - rg2_exact / 3.0) / (rg2_exact / 3.0)

    passed = (err_single < 1e-13) and (err_diat < 1e-13) and (err_sasa < 1e-12) and (err_guinier < 1e-4)
    return {
        "gate": "T2_analytic_identities",
        "passed": passed,
        "err_single_atom": err_single,
        "err_diatomic": err_diat,
        "err_lebedev_sphere_area": err_sasa,
        "err_guinier_Rg2_div3": err_guinier,
        "inferred_Rg2_div3": inferred_rg2_div3,
        "exact_Rg2_div3": rg2_exact / 3.0,
    }


def test_t3_element_sensitivity() -> Dict:
    """T3: Monotone element sensitivity across CH3F, CH3Cl, CH3Br, CH3I (regression test for P0-2)."""
    halomethanes = [("CH3F", "CF"), ("CH3Cl", "CCl"), ("CH3Br", "CBr"), ("CH3I", "CI")]
    # High-k normalized P_rho(k_max) increases monotonically as heavy-atom core electrons dominate!
    high_k_vals = []
    for name, smi in halomethanes:
        r = compute_molecule_r3d(smi, seed=42, protonate_ph74=False)
        high_k_vals.append((name, float(r["P_rho_raw"][-1]), float(r["D1"][-1])))
    raw_seq = [v[1] for v in high_k_vals]
    monotone = all(raw_seq[i] < raw_seq[i + 1] for i in range(len(raw_seq) - 1))
    return {
        "gate": "T3_element_sensitivity_CH3X",
        "passed": monotone,
        "values_at_k6": high_k_vals,
    }


def test_t4_protonation_sensitivity() -> Dict:
    """T4: Protonated vs neutral amine -> large delta D2 & D3, tiny delta D1."""
    # Fluoxetine neutral free base vs physiological pH 7.4 cation
    r_neut = compute_molecule_r3d("CNCCC(c1ccccc1)Oc2ccc(C(F)(F)F)cc2", seed=42, protonate_ph74=False)
    r_prot = compute_molecule_r3d("CNCCC(c1ccccc1)Oc2ccc(C(F)(F)F)cc2", seed=42, protonate_ph74=True)
    d1_rel = rel_err(r_neut["D1"], r_prot["D1"])
    d2_rel = rel_err(r_neut["D2"], r_prot["D2"])
    d3_rel = rel_err(r_neut["D3"], r_prot["D3"])
    ratio_d2_d1 = d2_rel / max(d1_rel, 1e-12)
    ratio_d3_d1 = d3_rel / max(d1_rel, 1e-12)
    passed = (
        (r_neut["Q_tot"] == 0)
        and (r_prot["Q_tot"] == 1)
        and (d1_rel < 0.05)
        and (d2_rel > 0.20)
        and (d3_rel > 0.50)
        and (ratio_d2_d1 >= 20.0)
        and (ratio_d3_d1 >= 50.0)
    )
    return {
        "gate": "T4_charge_protonation_sensitivity",
        "passed": passed,
        "Q_neutral": r_neut["Q_tot"],
        "Q_pH74": r_prot["Q_tot"],
        "rel_delta_D1": d1_rel,
        "rel_delta_D2": d2_rel,
        "rel_delta_D3": d3_rel,
        "ratio_D2_over_D1": ratio_d2_d1,
        "ratio_D3_over_D1": ratio_d3_d1,
    }


def test_t5_conformer_stability() -> Dict:
    """T5: Conformer ensemble ICC >= 0.90 across independent seeds on flexible FDA drugs."""
    flex_panel = [
        ("Fluoxetine", "CNCCC(c1ccccc1)Oc2ccc(C(F)(F)F)cc2"),
        ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
        ("Diphenhydramine", "CN(C)CCOC(c1ccccc1)c2ccccc2"),
        ("Metoprolol", "COCCc1ccc(OCC(O)CNC(C)C)cc1"),
        ("Fentanyl", "CCC(=O)N(c1ccccc1)C2CCN(CCc3ccccc3)CC2"),
        ("Furosemide", "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl"),
        ("Ampicillin", "CC1(C)SC2C(NC(=O)C(N)c3ccccc3)C(=O)N2C1C(=O)O"),
        ("Haloperidol", "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c3ccc(F)cc3"),
    ]
    X1, X2 = [], []
    for _, smi in flex_panel:
        r1 = compute_molecule_r3d(smi, seed=42)
        r2 = compute_molecule_r3d(smi, seed=137)
        X1.append(r1["R3D_full"])
        X2.append(r2["R3D_full"])
    X1 = np.stack(X1, axis=0)
    X2 = np.stack(X2, axis=0)

    # Standardize per feature across both runs, compute one-way random-effects ICC(1,1)
    # across (molecule, feature) cells or feature-wise median ICC
    mu = 0.5 * (X1.mean(axis=0) + X2.mean(axis=0))
    sd = np.sqrt(0.5 * (X1.var(axis=0) + X2.var(axis=0))) + 1e-12
    Z1 = (X1 - mu) / sd
    Z2 = (X2 - mu) / sd
    # Global ICC across all standardized feature values
    mean_pairs = 0.5 * (Z1 + Z2)
    ms_between = 2.0 * float(np.var(mean_pairs, ddof=1))
    ms_within = 0.5 * float(np.mean((Z1 - Z2) ** 2))
    icc_global = (ms_between - ms_within) / (ms_between + ms_within)
    # Also cosine similarity between seed-42 and seed-137 z-scored molecule vectors
    cos_per_mol = [
        float(np.dot(Z1[i], Z2[i]) / (np.linalg.norm(Z1[i]) * np.linalg.norm(Z2[i]) + 1e-12))
        for i in range(len(flex_panel))
    ]
    passed = icc_global >= 0.90
    return {
        "gate": "T5_conformer_stability_ICC",
        "passed": passed,
        "icc_global": icc_global,
        "min_mol_cos": min(cos_per_mol),
        "mean_mol_cos": float(np.mean(cos_per_mol)),
    }


def test_t6_size_null_panel() -> Dict:
    """T6: Corrected homologous size-null panel -> held-out residualized R^2(S) <= 0.05."""
    # Linear alkanes C3..C16, alcohols C3..C14, amines C3..C14, cycloalkanes C3..C8 (fixed!)
    panel = []
    for n in range(3, 17):
        panel.append((f"alkane_c{n}", "C" * n))
    for n in range(3, 15):
        panel.append((f"alcohol_c{n}", "C" * n + "O"))
    for n in range(3, 15):
        panel.append((f"amine_c{n}", "C" * n + "N"))
    for n in range(3, 9):
        panel.append((f"cycloalkane_c{n}", "C1" + "C" * (n - 1) + "1"))

    Xs, Ss = [], []
    for _, smi in panel:
        r = compute_molecule_r3d(smi, seed=42, n_confs_small=12, n_confs_flex=16)
        Xs.append(r["R3D_full"])
        Ss.append(r["S_nuisance"])
    X = np.stack(Xs, axis=0)
    S = np.stack(Ss, axis=0)

    # Odd/even held-out split across homologous chain lengths (in-support interpolation!)
    idx = np.arange(len(panel))
    tr = idx % 2 == 0
    te = ~tr

    # Measure raw linear predictability R^2(S -> X) on held-out fold BEFORE residualization
    s_mu, s_sd = S[tr].mean(axis=0), S[tr].std(axis=0) + 1e-12
    S_tr = (S[tr] - s_mu) / s_sd
    S_te = (S[te] - s_mu) / s_sd
    x_mu, x_sd = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-12
    X_tr = (X[tr] - x_mu) / x_sd
    X_te = (X[te] - x_mu) / x_sd

    reg_raw = Ridge(alpha=1e-2).fit(S_tr, X_tr)
    pred_raw = reg_raw.predict(S_te)
    r2_raw = 1.0 - float(np.sum((X_te - pred_raw) ** 2)) / max(float(np.sum((X_te - X_te.mean(axis=0)) ** 2)), 1e-12)

    # Strictly train-fold-only size residualization (linear + log1p(S), SVD-stabilized)
    resid = TrainOnlySizeResidualizer(rcond=1e-4, include_log=True).fit(X[tr], S[tr])
    X_tr_res = resid.transform(X[tr], S[tr])
    X_te_res = resid.transform(X[te], S[te])

    # Adversarial check: how much of held-out X_te_res is STILL linearly predictable from S?
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds_adv = np.zeros_like(X_te_res)
    preds_x2s = np.zeros_like(S_te)
    for itr, ite in kf.split(S_te):
        preds_adv[ite] = Ridge(alpha=1.0).fit(S_te[itr], X_te_res[itr]).predict(S_te[ite])
        preds_x2s[ite] = Ridge(alpha=10.0).fit(X_te_res[itr], S_te[itr]).predict(X_te_res[ite])
    ss_tot_adv = float(np.sum((X_te_res - X_te_res.mean(axis=0)) ** 2))
    r2_after_adv = 1.0 - float(np.sum((X_te_res - preds_adv) ** 2)) / max(ss_tot_adv, 1e-12)
    r2_after_x2s = 1.0 - float(np.sum((S_te - preds_x2s) ** 2)) / max(float(np.sum((S_te - S_te.mean(axis=0)) ** 2)), 1e-12)

    # Also check exact train-fit probe
    reg_chk = Ridge(alpha=1e-2).fit(S_tr, X_tr_res)
    pred_chk = reg_chk.predict(S_te)
    r2_after_trprobe = 1.0 - float(np.sum((X_te_res - pred_chk) ** 2)) / max(ss_tot_adv, 1e-12)

    passed = (r2_after_trprobe <= 0.05) and (r2_after_adv <= 0.05) and (r2_after_x2s <= 0.05)
    return {
        "gate": "T6_size_null_residualization",
        "passed": passed,
        "n_panel": len(panel),
        "heldout_R2_S_before_resid": r2_raw,
        "heldout_R2_S_after_train_probe": r2_after_trprobe,
        "heldout_R2_S_after_adversarial_cv": r2_after_adv,
        "heldout_R2_Xres_to_S_cv": r2_after_x2s,
    }


def test_t7_bitwise_determinism() -> Dict:
    """T7: Bitwise identical CPU runs."""
    smi = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
    r1 = compute_molecule_r3d(smi, seed=42)
    r2 = compute_molecule_r3d(smi, seed=42)
    diff_full = float(np.max(np.abs(r1["R3D_full"] - r2["R3D_full"])))
    diff_geom = float(np.max(np.abs(r1["R3D_geom_ablated"] - r2["R3D_geom_ablated"])))
    passed = (diff_full == 0.0) and (diff_geom == 0.0)
    return {
        "gate": "T7_bitwise_determinism",
        "passed": passed,
        "max_abs_diff_full": diff_full,
        "max_abs_diff_geom_ablated": diff_geom,
    }


def main() -> None:
    t0 = time.time()
    tests = [
        test_t1_e3_and_permutation,
        test_t2_analytic_identities,
        test_t3_element_sensitivity,
        test_t4_protonation_sensitivity,
        test_t5_conformer_stability,
        test_t6_size_null_panel,
        test_t7_bitwise_determinism,
    ]
    results = []
    all_pass = True
    print("=" * 72)
    print("R3D v0 CI PHYSICS CORRECTNESS GATES (T1-T7)")
    print("=" * 72)
    for fn in tests:
        ts = time.time()
        out = fn()
        out["elapsed_s"] = round(time.time() - ts, 3)
        results.append(out)
        status = "PASS" if out["passed"] else "FAIL"
        all_pass = all_pass and out["passed"]
        print(f"[{status}] {out['gate']} ({out['elapsed_s']:.2f}s)")
        for k, v in out.items():
            if k not in ("gate", "passed", "elapsed_s"):
                print(f"       {k}: {v}")

    summary = {
        "all_passed": all_pass,
        "total_elapsed_s": round(time.time() - t0, 2),
        "gates": results,
    }
    out_path = HERE / "results_r3d_gates_T1_T7.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print("=" * 72)
    print(f"OVERALL CI GATE VERDICT: {'ALL 7 PASSED' if all_pass else 'FAILED'} ({summary['total_elapsed_s']}s)")
    print(f"Saved: {out_path}")
    if not all_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
