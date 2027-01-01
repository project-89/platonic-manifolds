"""Deterministic preregistered scorer & Holm family-wise statistics for Experiment MS-6."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple


def exact_onesided_sign_p(wins: int, losses: int) -> float:
    """Exact one-sided binomial upper-tail p-value P(Bin(n, 0.5) >= wins) against a symmetric null."""
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    tot = 0
    for k in range(int(wins), n + 1):
        tot += math.comb(n, k)
    return float(tot) / float(2 ** n)


def holm_adjust(raw_ps: Sequence[float]) -> List[float]:
    """Exact step-down Holm-Bonferroni family-wise adjustment."""
    m = len(raw_ps)
    if m == 0:
        return []
    indexed = sorted(enumerate(raw_ps), key=lambda kv: kv[1])
    out = [0.0] * m
    running = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, float(m - rank) * float(p_val))
        running = max(running, adj)
        out[orig_idx] = running
    return out


def paired_sign_test(
    name: str,
    primary: Sequence[float],
    baseline: Sequence[float],
    higher_is_better: bool = True,
    tol: float = 1e-15,
) -> Dict[str, Any]:
    """Exact directional paired sign test over matched worlds."""
    wins = losses = ties = 0
    for a, b in zip(primary, baseline):
        diff = (float(a) - float(b)) if higher_is_better else (float(b) - float(a))
        if diff > tol:
            wins += 1
        elif diff < -tol:
            losses += 1
        else:
            ties += 1
    p_raw = exact_onesided_sign_p(wins, losses)
    m_p = sum(float(x) for x in primary) / max(len(primary), 1)
    m_b = sum(float(x) for x in baseline) / max(len(baseline), 1)
    ratio = (m_p / m_b) if (higher_is_better and m_b > 0) else ((m_b / m_p) if (not higher_is_better and m_p > 0) else 0.0)
    return {
        "name": name,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n_eff": wins + losses,
        "p_raw": p_raw,
        "p_holm": p_raw,
        "mean_primary": m_p,
        "mean_baseline": m_b,
        "ratio": float(ratio),
    }


def apply_holm_family(tests: List[Dict[str, Any]], alpha: float = 0.05) -> Tuple[List[Dict[str, Any]], bool]:
    adj = holm_adjust([t["p_raw"] for t in tests])
    all_ok = True
    for t, p_h in zip(tests, adj):
        t["p_holm"] = p_h
        ok = bool(p_h <= alpha and t["losses"] == 0 and t["wins"] >= 6)
        if not ok:
            all_ok = False
    return tests, all_ok


def score_gate1(rows: Sequence[Dict[str, Any]], spot: Dict[str, Any]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    spot_ok = bool(
        spot["thm1_fsal_err"] <= 1e-14
        and spot["thm2_envelope_ok"]
        and spot["thm3_deficit_ok"]
        and spot["thm4_byte_id_err"] <= 1e-15
        and spot["thm5_cubic_ok"]
        and spot["thm6_speedup_ok"]
        and spot["thm7_scatter_mom_err"] <= 1e-14
        and spot["thm8_bridge_ok"]
    )
    checks.append({
        "name": "g1_spot_8_lean_theorems",
        "passed": spot_ok,
        "detail": {
            "thm1_fsal_err": spot["thm1_fsal_err"],
            "thm4_byte_id_err": spot["thm4_byte_id_err"],
            "thm5_coarse_floor": spot["thm5_coarse_floor"],
            "thm7_scatter_mom_err": spot["thm7_scatter_mom_err"],
        },
    })

    max_fsal_th = max(float(r["fsal_th_err"]) for r in rows)
    max_fsal_k = max(float(r["fsal_k_err"]) for r in rows)
    checks.append({
        "name": "g1_fsal_dense_exact_invariance",
        "passed": bool(max_fsal_th <= 1e-13 and max_fsal_k <= 1e-13),
        "detail": {"max_fsal_th_err": max_fsal_th, "max_fsal_k_err": max_fsal_k},
    })

    max_soa_th = max(float(r["soa_vs_ref_th_err"]) for r in rows)
    max_soa_kx = max(float(r["soa_vs_ref_kx_err"]) for r in rows)
    all_trans = all(bool(r["trans_match"]) for r in rows)
    checks.append({
        "name": "g1_soa_vs_ms5_dict_equivalence",
        "passed": bool(max_soa_th <= 1e-12 and max_soa_kx <= 1e-12 and all_trans),
        "detail": {
            "max_soa_vs_ref_th_err": max_soa_th,
            "max_soa_vs_ref_kx_err": max_soa_kx,
            "all_trans_match": all_trans,
        },
    })

    max_refl = max(float(r["refl_sym_err"]) for r in rows)
    max_fmom = max(float(r["max_force_mom_err"]) for r in rows)
    checks.append({
        "name": "g1_reflection_symmetry_and_scatter_momentum",
        "passed": bool(max_refl <= 1e-12 and max_fmom <= 1e-11),
        "detail": {"max_refl_sym_err": max_refl, "max_force_mom_err": max_fmom},
    })

    max_l0_err = max(int(r["l0_ledger_err"]) for r in rows)
    max_l2_err = max(int(r["l2_ledger_err"]) for r in rows)
    max_b_err = max(int(r["max_byte_audit_err"]) for r in rows)
    max_mmom = max(float(r["max_merge_mom_err"]) for r in rows)
    max_mke = max(float(r["max_merge_ke_id_err"]) for r in rows)
    max_mdke = max(float(r["max_merge_delta_ke"]) for r in rows)
    checks.append({
        "name": "g1_zero_byte_audit_ledger_and_merge_invariants",
        "passed": bool(
            max_l0_err == 0 and max_l2_err == 0 and max_b_err == 0
            and max_mmom <= 1e-13 and max_mke <= 1e-13 and max_mdke <= 1e-13
        ),
        "detail": {
            "max_l0_ledger_err": max_l0_err,
            "max_l2_ledger_err": max_l2_err,
            "max_byte_audit_err": max_b_err,
            "max_merge_mom_err": max_mmom,
            "max_merge_ke_id_err": max_mke,
            "max_merge_delta_ke": max_mdke,
        },
    })

    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "holm_tests": [],
    }


def score_gate2(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    max_l0_err = max(int(r["l0_ledger_err"]) for r in rows)
    max_l2_err = max(int(r["l2_ledger_err"]) for r in rows)
    max_b_err = max(int(r["max_byte_audit_err"]) for r in rows)
    min_s21 = min(int(r["splits_l2_l1"]) for r in rows)
    min_s10 = min(int(r["splits_l1_l0"]) for r in rows)
    min_m01 = min(int(r["merges_l0_l1"]) for r in rows)
    min_m12 = min(int(r["merges_l1_l2"]) for r in rows)
    max_mmom = max(float(r["max_merge_mom_err"]) for r in rows)
    max_mke = max(float(r["max_merge_ke_id_err"]) for r in rows)
    max_mdke = max(float(r["max_merge_delta_ke"]) for r in rows)
    checks.append({
        "name": "g2_exact_ledger_byte_audit_and_four_way_activity",
        "passed": bool(
            max_l0_err == 0 and max_l2_err == 0 and max_b_err == 0
            and min_s21 >= 4 and min_s10 >= 25 and min_m01 >= 50 and min_m12 >= 2
            and max_mmom <= 1e-13 and max_mke <= 1e-13 and max_mdke <= 1e-13
        ),
        "detail": {
            "max_l0_err": max_l0_err, "max_l2_err": max_l2_err, "max_byte_err": max_b_err,
            "min_s21": min_s21, "min_s10": min_s10, "min_m01": min_m01, "min_m12": min_m12,
            "max_merge_mom_err": max_mmom, "max_merge_ke_id_err": max_mke, "max_merge_delta_ke": max_mdke,
        },
    })

    # Verify EVERY world satisfies strict budget dominance across force, CLR, total work, bytes, & DOF!
    halo_dom = all(
        int(r["force_edge_work_halo_eq"]) >= int(r["force_edge_work_adaptive"])
        and int(r["clr_edge_work_halo_eq"]) >= int(r["clr_edge_work_adaptive"])
        and int(r["edge_work_halo_eq"]) >= int(r["edge_work_adaptive"])
        and float(r["pbytes_halo_eq"]) >= float(r["pbytes_mean_adaptive"])
        and float(r["dof_halo_eq"]) >= float(r["mean_dof_adaptive"])
        for r in rows
    )
    corr_dom = all(
        int(r["force_edge_work_corr_eq"]) >= int(r["force_edge_work_adaptive"])
        and int(r["clr_edge_work_corr_eq"]) >= int(r["clr_edge_work_adaptive"])
        and int(r["edge_work_corr_eq"]) >= int(r["edge_work_adaptive"])
        and float(r["pbytes_corr_eq"]) >= float(r["pbytes_mean_adaptive"])
        and float(r["dof_corr_eq"]) >= float(r["mean_dof_adaptive"])
        for r in rows
    )
    fc_gt = all(
        int(r["force_edge_work_fullcover"]) > int(r["force_edge_work_adaptive"])
        and int(r["clr_edge_work_fullcover"]) > int(r["clr_edge_work_adaptive"])
        and int(r["edge_work_fullcover"]) > int(r["edge_work_adaptive"])
        and int(r["pbytes_fullcover"]) > int(r["pbytes_peak_adaptive"])
        for r in rows
    )
    checks.append({
        "name": "g2_strict_equal_work_budget_verification",
        "passed": bool(halo_dom and corr_dom and fc_gt),
        "detail": {
            "halo_budget_dominant": halo_dom,
            "corr_budget_dominant": corr_dom,
            "fullcover_exceeds_peak_and_work": fc_gt,
            "mean_fullcover_work_ratio": sum(float(r["fullcover_work_overhead_ratio"]) for r in rows) / len(rows),
            "mean_fullcover_peak_mem_ratio": sum(float(r["fullcover_peak_mem_ratio"]) for r in rows) / len(rows),
        },
    })

    max_rms_ad = max(float(r["rms_adaptive"]) for r in rows)
    min_peak_comp = min(float(r["peak_mem_compression_vs_dense"]) for r in rows)
    min_fin_comp = min(float(r["final_mem_compression_vs_dense"]) for r in rows)
    min_work_comp = min(float(r["work_compression_vs_dense"]) for r in rows)
    checks.append({
        "name": "g2_accuracy_and_persistent_memory_compression",
        "passed": bool(
            max_rms_ad <= 0.012 and min_peak_comp >= 10.0 and min_fin_comp >= 45.0 and min_work_comp >= 15.0
        ),
        "detail": {
            "max_rms_adaptive": max_rms_ad,
            "mean_rms_adaptive": sum(float(r["rms_adaptive"]) for r in rows) / len(rows),
            "mean_rms_halo_eq": sum(float(r["rms_halo_eq"]) for r in rows) / len(rows),
            "mean_rms_corr_eq": sum(float(r["rms_corr_eq"]) for r in rows) / len(rows),
            "mean_rms_fullcover": sum(float(r["rms_fullcover"]) for r in rows) / len(rows),
            "min_peak_mem_comp": min_peak_comp,
            "min_final_mem_comp": min_fin_comp,
            "min_work_comp": min_work_comp,
        },
    })

    tests = [
        paired_sign_test(
            "g2_adapt_beats_halo_eq_rms",
            [r["rms_adaptive"] for r in rows], [r["rms_halo_eq"] for r in rows], higher_is_better=False,
        ),
        paired_sign_test(
            "g2_adapt_beats_corr_eq_rms",
            [r["rms_adaptive"] for r in rows], [r["rms_corr_eq"] for r in rows], higher_is_better=False,
        ),
        paired_sign_test(
            "g2_adapt_beats_fullcover_work",
            [r["edge_work_adaptive"] for r in rows], [r["edge_work_fullcover"] for r in rows], higher_is_better=False,
        ),
        paired_sign_test(
            "g2_adapt_beats_halo_eq_final_mem",
            [r["pbytes_final_adaptive"] for r in rows], [r["pbytes_halo_eq"] for r in rows], higher_is_better=False,
        ),
    ]
    tests, holm_ok = apply_holm_family(tests)
    checks.append({
        "name": "g2_holm_all_significant",
        "passed": holm_ok,
        "detail": {t["name"]: {"W": t["wins"], "L": t["losses"], "p_holm": t["p_holm"]} for t in tests},
    })

    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "holm_tests": tests,
    }


def score_gate3(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    max_b_err = max(int(r["max_byte_audit_err"]) for r in rows)
    max_l_err = max(int(r["max_ledger_err"]) for r in rows)
    checks.append({
        "name": "g3_exact_soa_byte_accounting_and_ledger",
        "passed": bool(max_b_err == 0 and max_l_err == 0),
        "detail": {"max_byte_audit_err": max_b_err, "max_ledger_err": max_l_err},
    })

    max_r32 = max(float(r["rms_32"]) for r in rows)
    max_r48 = max(float(r["rms_48"]) for r in rows)
    max_r64 = max(float(r["rms_64"]) for r in rows)
    checks.append({
        "name": "g3_uniform_accuracy_across_volumes",
        "passed": bool(max_r32 <= 0.018 and max_r48 <= 0.015 and max_r64 <= 0.012),
        "detail": {"max_rms_32": max_r32, "max_rms_48": max_r48, "max_rms_64": max_r64},
    })

    min_pk64 = min(float(r["peak_mem_comp_64"]) for r in rows)
    min_mn64 = min(float(r["mean_mem_comp_64"]) for r in rows)
    min_wk64 = min(float(r["work_comp_64"]) for r in rows)
    checks.append({
        "name": "g3_cubic_memory_and_work_thresholds_64cube",
        "passed": bool(min_pk64 >= 20.0 and min_mn64 >= 22.0 and min_wk64 >= 25.0),
        "detail": {
            "mean_peak_mem_comp_32": sum(float(r["peak_mem_comp_32"]) for r in rows) / len(rows),
            "mean_peak_mem_comp_48": sum(float(r["peak_mem_comp_48"]) for r in rows) / len(rows),
            "mean_peak_mem_comp_64": sum(float(r["peak_mem_comp_64"]) for r in rows) / len(rows),
            "min_peak_mem_comp_64": min_pk64,
            "min_mean_mem_comp_64": min_mn64,
            "mean_work_comp_32": sum(float(r["work_comp_32"]) for r in rows) / len(rows),
            "mean_work_comp_48": sum(float(r["work_comp_48"]) for r in rows) / len(rows),
            "mean_work_comp_64": sum(float(r["work_comp_64"]) for r in rows) / len(rows),
            "min_work_comp_64": min_wk64,
        },
    })

    tests = [
        paired_sign_test(
            "g3_peak_mem_comp_48_gt_32",
            [r["peak_mem_comp_48"] for r in rows], [r["peak_mem_comp_32"] for r in rows], higher_is_better=True,
        ),
        paired_sign_test(
            "g3_peak_mem_comp_64_gt_48",
            [r["peak_mem_comp_64"] for r in rows], [r["peak_mem_comp_48"] for r in rows], higher_is_better=True,
        ),
        paired_sign_test(
            "g3_work_comp_48_gt_32",
            [r["work_comp_48"] for r in rows], [r["work_comp_32"] for r in rows], higher_is_better=True,
        ),
        paired_sign_test(
            "g3_work_comp_64_gt_48",
            [r["work_comp_64"] for r in rows], [r["work_comp_48"] for r in rows], higher_is_better=True,
        ),
    ]
    tests, holm_ok = apply_holm_family(tests)
    checks.append({
        "name": "g3_holm_all_significant",
        "passed": holm_ok,
        "detail": {t["name"]: {"W": t["wins"], "L": t["losses"], "p_holm": t["p_holm"]} for t in tests},
    })

    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "holm_tests": tests,
    }


def score_gate4(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    max_b_err = max(int(r["max_byte_audit_err"]) for r in rows)
    max_l_err = max(int(r["max_ledger_err"]) for r in rows)
    checks.append({
        "name": "g4_exact_ledger_and_byte_accounting",
        "passed": bool(max_b_err == 0 and max_l_err == 0),
        "detail": {"max_byte_audit_err": max_b_err, "max_ledger_err": max_l_err},
    })

    max_rms = max(max(float(x) for x in r["rms_by_k"]) for r in rows)
    checks.append({
        "name": "g4_uniform_accuracy_across_filling",
        "passed": bool(max_rms <= 0.025),
        "detail": {
            "max_rms_all_k": max_rms,
            "mean_rms_by_k": [
                sum(float(r["rms_by_k"][i]) for r in rows) / len(rows) for i in range(4)
            ],
        },
    })

    all_mem_dec = all(bool(r["mem_comp_strictly_decreasing"]) for r in rows)
    all_wrk_dec = all(bool(r["work_comp_strictly_decreasing"]) for r in rows)
    min_k1_mem = min(float(r["peak_mem_comp_by_k"][0]) for r in rows)
    min_l0_ratio = min(float(r["peak_l0_ratio_k8_k1"]) for r in rows)
    checks.append({
        "name": "g4_monotone_filling_taper_and_crossover_map",
        "passed": bool(all_mem_dec and all_wrk_dec and min_k1_mem >= 10.0 and min_l0_ratio >= 4.0),
        "detail": {
            "all_mem_strictly_decreasing": all_mem_dec,
            "all_work_strictly_decreasing": all_wrk_dec,
            "mean_peak_mem_comp_by_k": [
                sum(float(r["peak_mem_comp_by_k"][i]) for r in rows) / len(rows) for i in range(4)
            ],
            "mean_work_comp_by_k": [
                sum(float(r["work_comp_by_k"][i]) for r in rows) / len(rows) for i in range(4)
            ],
            "mean_dof_by_k": [
                sum(float(r["mean_dof_by_k"][i]) for r in rows) / len(rows) for i in range(4)
            ],
            "min_peak_l0_ratio_k8_k1": min_l0_ratio,
        },
    })

    tests = [
        paired_sign_test(
            "g4_peak_mem_comp_k1_gt_k2",
            [r["peak_mem_comp_by_k"][0] for r in rows], [r["peak_mem_comp_by_k"][1] for r in rows], higher_is_better=True,
        ),
        paired_sign_test(
            "g4_peak_mem_comp_k2_gt_k4",
            [r["peak_mem_comp_by_k"][1] for r in rows], [r["peak_mem_comp_by_k"][2] for r in rows], higher_is_better=True,
        ),
        paired_sign_test(
            "g4_peak_mem_comp_k4_gt_k8",
            [r["peak_mem_comp_by_k"][2] for r in rows], [r["peak_mem_comp_by_k"][3] for r in rows], higher_is_better=True,
        ),
        paired_sign_test(
            "g4_work_comp_k1_gt_k8",
            [r["work_comp_by_k"][0] for r in rows], [r["work_comp_by_k"][3] for r in rows], higher_is_better=True,
        ),
    ]
    tests, holm_ok = apply_holm_family(tests)
    checks.append({
        "name": "g4_holm_all_significant",
        "passed": holm_ok,
        "detail": {t["name"]: {"W": t["wins"], "L": t["losses"], "p_holm": t["p_holm"]} for t in tests},
    })

    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "holm_tests": tests,
    }


def score_all(rows: Sequence[Dict[str, Any]], spot: Dict[str, Any]) -> Dict[str, Any]:
    g1_rows = [r for r in rows if r["gate"] == "gate1_soa_equivalence"]
    g2_rows = [r for r in rows if r["gate"] == "gate2_equal_work"]
    g3_rows = [r for r in rows if r["gate"] == "gate3_volume_scaling"]
    g4_rows = [r for r in rows if r["gate"] == "gate4_filling_boundary"]

    gates = {
        "gate1_soa_equivalence": score_gate1(g1_rows, spot),
        "gate2_equal_work": score_gate2(g2_rows),
        "gate3_volume_scaling": score_gate3(g3_rows),
        "gate4_filling_boundary": score_gate4(g4_rows),
    }
    gates_passed = sum(1 for g in gates.values() if g["passed"])
    checks_total = sum(len(g["checks"]) for g in gates.values())
    checks_passed = sum(sum(1 for c in g["checks"] if c["passed"]) for g in gates.values())
    holm_total = sum(len(g["holm_tests"]) for g in gates.values())
    holm_passed = sum(
        sum(1 for t in g["holm_tests"] if t["p_holm"] <= 0.05 and t["losses"] == 0 and t["wins"] >= 6)
        for g in gates.values()
    )
    verdict = "PASS" if (gates_passed == 4 and checks_passed == checks_total and holm_passed == holm_total) else "FAIL"
    return {
        "verdict": verdict,
        "gates_passed": gates_passed,
        "gates_total": 4,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "holm_passed": holm_passed,
        "holm_total": holm_total,
        "gates": gates,
    }


def score_timing_panel(
    timing_rows: Sequence[Dict[str, Any]],
    det_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Score dedicated single-threaded live hardware wall-clock & tracemalloc peak-heap benchmark."""
    t3 = [r for r in timing_rows if r["gate"] == "timing_gate3_scaling"]
    t2 = [r for r in timing_rows if r["gate"] == "timing_gate2_equal_work"]
    checks: List[Dict[str, Any]] = []

    mono_sp = all(
        float(r["speedup_32"]) < float(r["speedup_48"]) < float(r["speedup_64"]) for r in t3
    )
    min_sp64 = min(float(r["speedup_64"]) for r in t3) if t3 else 0.0
    checks.append({
        "name": "t1_wall_speedup_monotone_and_64cube_gain",
        "passed": bool(len(t3) == 4 and mono_sp and min_sp64 >= 10.0),
        "detail": {
            "all_strictly_increasing": mono_sp,
            "mean_speedup_32": sum(float(r["speedup_32"]) for r in t3) / max(len(t3), 1),
            "mean_speedup_48": sum(float(r["speedup_48"]) for r in t3) / max(len(t3), 1),
            "mean_speedup_64": sum(float(r["speedup_64"]) for r in t3) / max(len(t3), 1),
            "min_speedup_64": min_sp64,
        },
    })

    mono_tm = all(
        float(r["tm_ratio_32"]) < float(r["tm_ratio_48"]) < float(r["tm_ratio_64"]) for r in t3
    )
    min_tm64 = min(float(r["tm_ratio_64"]) for r in t3) if t3 else 0.0
    checks.append({
        "name": "t2_tracemalloc_heap_monotone_and_64cube_gain",
        "passed": bool(len(t3) == 4 and mono_tm and min_tm64 >= 20.0),
        "detail": {
            "all_strictly_increasing": mono_tm,
            "mean_tm_ratio_32": sum(float(r["tm_ratio_32"]) for r in t3) / max(len(t3), 1),
            "mean_tm_ratio_48": sum(float(r["tm_ratio_48"]) for r in t3) / max(len(t3), 1),
            "mean_tm_ratio_64": sum(float(r["tm_ratio_64"]) for r in t3) / max(len(t3), 1),
            "min_tm_ratio_64": min_tm64,
        },
    })

    fc_slower_all = all(float(r["wall_fullcover_median"]) > float(r["wall_ad_median"]) for r in t2)
    checks.append({
        "name": "t3_adaptive_beats_fullcover_real_wall_clock",
        "passed": bool(len(t2) == 4 and fc_slower_all),
        "detail": {
            "all_fullcover_slower": fc_slower_all,
            "mean_wall_ad_48": sum(float(r["wall_ad_median"]) for r in t2) / max(len(t2), 1),
            "mean_wall_halo_eq_48": sum(float(r["wall_halo_eq_median"]) for r in t2) / max(len(t2), 1),
            "mean_wall_fullcover_48": sum(float(r["wall_fullcover_median"]) for r in t2) / max(len(t2), 1),
            "mean_fc_vs_ad_ratio": sum(float(r["fullcover_vs_ad_wall_ratio"]) for r in t2) / max(len(t2), 1),
        },
    })

    # P1-3: Require deterministic archive rows and verify EVERY timed arm, size, and repetition matches identically!
    det_match = det_rows is not None and len(det_rows) > 0 and len(t2) == 4 and len(t3) == 4
    checked_g3_pairs = 0
    checked_g2_runs = 0
    if det_match:
        by_id = {r["world_id"]: r for r in det_rows}
        for r in t3:
            dr = by_id.get(r["world_id"])
            if dr is None:
                det_match = False
                break
            for L in (32, 48, 64):
                if (
                    int(r[f"force_edge_work_ad_{L}"]) != int(dr[f"force_edge_work_{L}"])
                    or int(r[f"clr_edge_work_ad_{L}"]) != int(dr[f"clr_edge_work_{L}"])
                    or int(r[f"edge_work_ad_{L}"]) != int(dr[f"edge_work_{L}"])
                    or int(r[f"pbytes_peak_ad_{L}"]) != int(dr[f"pbytes_peak_{L}"])
                ):
                    det_match = False
                checked_g3_pairs += 1
        arm_map = (
            ("ad", "force_edge_work_adaptive", "clr_edge_work_adaptive", "edge_work_adaptive", "pbytes_peak_adaptive"),
            ("halo", "force_edge_work_halo_eq", "clr_edge_work_halo_eq", "edge_work_halo_eq", "pbytes_halo_eq"),
            ("fc", "force_edge_work_fullcover", "clr_edge_work_fullcover", "edge_work_fullcover", "pbytes_fullcover"),
        )
        for r in t2:
            dr = by_id.get(r["world_id"])
            if dr is None:
                det_match = False
                break
            for tag, kf, kc, kt, kb in arm_map:
                fs = r["force_edge_work_samples"][tag]
                cs = r["clr_edge_work_samples"][tag]
                ts = r["edge_work_samples"][tag]
                bs = r["pbytes_peak_samples"][tag]
                if not (len(fs) == 3 and len(cs) == 3 and len(ts) == 3 and len(bs) == 3):
                    det_match = False
                for rep_i in range(min(len(fs), len(cs), len(ts), len(bs))):
                    if (
                        int(fs[rep_i]) != int(dr[kf])
                        or int(cs[rep_i]) != int(dr[kc])
                        or int(ts[rep_i]) != int(dr[kt])
                        or int(bs[rep_i]) != int(dr[kb])
                    ):
                        det_match = False
                    checked_g2_runs += 1
    checks.append({
        "name": "t4_timing_runs_match_deterministic_work_and_memory",
        "passed": bool(det_match and checked_g3_pairs == 12 and checked_g2_runs == 36),
        "detail": {
            "exact_match": det_match,
            "checked_g3_size_pairs": checked_g3_pairs,
            "checked_g2_arm_repetitions": checked_g2_runs,
        },
    })

    passed_n = sum(1 for c in checks if c["passed"])
    return {
        "verdict": "PASS" if passed_n == len(checks) else "FAIL",
        "checks_passed": passed_n,
        "checks_total": len(checks),
        "checks": checks,
    }
