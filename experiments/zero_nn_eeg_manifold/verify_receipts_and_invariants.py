"""
Automated Receipt-Traceability, Lean-Axiom & Zero-Leak Gate (`verify_receipts_and_invariants.py`).

Enforces Protocol Rule 8 (Receipt-Traceability Gate) before any Round-2/R3 dual-family audit:
  1. Verifies `lean_edges/FailureEdgeTheorems.lean` SHA256 matches `LEAN_BUILD_AXIOM_RECEIPT.txt`,
     exact theorem count == axiom check count, `EXIT_CODE=0`, zero `sorryAx`, and strictly allowed
     core axioms `[propext, Classical.choice, Quot.sound]`.
  2. Verifies `results_pilot_f4c_tang_preregistered_clean.json` zero-leakage invariants.
  3. Verifies `results_pilot_f3c_kunz_preregistered_causal.json` causal & comparator invariants.
  4. Verifies `results_pilot_d3e_causal_norm_and_depth_control.json` causal norm-rescaling & depth controls.
  5. Scans every non-cache file in `experiments/zero_nn_eeg_manifold/` for literal local path leaks.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent


def check_lean_receipt() -> None:
    lean_p = EXP_DIR / "lean_edges" / "FailureEdgeTheorems.lean"
    rec_p = EXP_DIR / "lean_edges" / "LEAN_BUILD_AXIOM_RECEIPT.txt"
    doc_p = EXP_DIR / "FAILURE_EDGES_AND_EXPERIMENTAL_PROTOCOL_2026-12-03.md"
    assert lean_p.exists() and rec_p.exists(), "Missing Lean file or build receipt!"
    lean_src = lean_p.read_text(encoding="utf-8")
    rec_txt = rec_p.read_text(encoding="utf-8")
    doc_txt = doc_p.read_text(encoding="utf-8")
    sha_actual = hashlib.sha256(lean_p.read_bytes()).hexdigest()
    m_sha = re.search(r"SHA256:\s*([0-9a-f]{64})", rec_txt)
    assert m_sha and m_sha.group(1) == sha_actual, "Lean SHA256 mismatch vs LEAN_BUILD_AXIOM_RECEIPT.txt!"
    assert sha_actual in doc_txt, "FAILURE_EDGES markdown SHA256 does not match FailureEdgeTheorems.lean!"
    assert re.search(r"FoundationCommit:\s*[0-9a-f]{40}", rec_txt), "Missing FoundationCommit in Lean receipt!"
    assert re.search(r"MathlibCommit:\s*[0-9a-f]{40}", rec_txt), "Missing MathlibCommit in Lean receipt!"
    assert "WarningCount: 0" in rec_txt, "Lean receipt has non-zero WarningCount!"
    assert "ErrorCount: 0" in rec_txt, "Lean receipt has non-zero ErrorCount!"
    assert "SorryAxInAxioms: 0" in rec_txt, "Lean receipt has non-zero SorryAxInAxioms!"
    assert "AllowedAxiomsOnly: true" in rec_txt, "Lean receipt does not show AllowedAxiomsOnly: true!"
    thm_names = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", lean_src, flags=re.M)
    ax_names = re.findall(r"^#print axioms\s+([A-Za-z0-9_']+)", lean_src, flags=re.M)
    assert len(thm_names) == len(ax_names) == 35, (
        f"Expected 35 theorems & 35 axiom checks, got {len(thm_names)} / {len(ax_names)}"
    )
    assert set(thm_names) == set(ax_names), (
        f"Theorem vs #print axioms name mismatch: {set(thm_names) ^ set(ax_names)}"
    )
    assert "EXIT_CODE=0" in rec_txt, "Lean receipt does not show EXIT_CODE=0!"
    assert "sorryAx" not in rec_txt, "Lean receipt contains sorryAx!"
    ax_entries = re.findall(
        r"'ZeroNNFailureEdges\.([A-Za-z0-9_']+)'\s+depends on axioms:\s*\[([^\]]+)\]",
        rec_txt,
        flags=re.S,
    )
    assert len(ax_entries) == len(thm_names), (
        f"Expected {len(thm_names)} printed axiom entries, got {len(ax_entries)}"
    )
    printed_names = {name for name, _ in ax_entries}
    assert printed_names == set(thm_names), (
        f"Printed axiom names mismatch declared theorems: {printed_names ^ set(thm_names)}"
    )
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    for name, blk in ax_entries:
        found = {tok.strip() for tok in blk.split(",") if tok.strip()}
        assert found.issubset(allowed), f"Disallowed Lean axiom in {name}: {found - allowed}"
    print(
        f"  [OK] Lean 4 v3 receipt verified: {len(thm_names)}/35 theorems 1-to-1 audited, "
        f"0 warnings, 0 errors, 0 sorryAx, SHA256={sha_actual[:12]}... (synced in doc)."
    )


def check_tang_f4c() -> None:
    p = EXP_DIR / "results_pilot_f4c_tang_preregistered_clean.json"
    assert p.exists(), f"Missing {p.name}"
    d = json.load(open(p, "r", encoding="utf-8"))
    assert d["evaluation_invariants"]["straddling_segments"] == 0
    assert d["train_only_trim_calibration"]["locked_trim_start_tr"] in (0, 3, 5, 8, 10, 15)
    sc24 = d["scaling_curve"]["train_24_stories"]
    assert sc24["pooled"]["spectral_ridge"]["cross_story_wrap"] is False
    assert sc24["pooled"]["spectral_ridge"]["n_draws"] >= 2000
    assert d["goldilocks_readout_audit"]["hubness_goldilocks"]["n_segments"] > 0
    print(
        f"  [OK] Tang F4c receipt verified: trim={d['train_only_trim_calibration']['locked_trim_start_tr']}, "
        f"24st ridge interior_gcv={sc24['gcv_interior_minimum']}, "
        f"2w={sc24['pooled']['spectral_ridge']['pooled_within_story_segments']['acc_2way']:.1%}, "
        f"4w={sc24['pooled']['spectral_ridge']['pooled_within_story_segments']['acc_4way']:.1%}."
    )


def check_kunz_f3c() -> None:
    p = EXP_DIR / "results_pilot_f3c_kunz_preregistered_causal.json"
    assert p.exists(), f"Missing {p.name}"
    d = json.load(open(p, "r", encoding="utf-8"))
    assert d["dataset_novelty_audit"]["trial_gist_alignment_verified"] is True
    assert d["dataset_novelty_audit"]["novel_vs_tr_img"] == 98
    assert "full_lattice_brain_cot" in d["ruxytrace_fair_reference"]
    prim = d["arms"][d["preregistered_primary_arm"]]
    assert prim["causality"] == "CAUSAL_ONLINE"
    fw = d["firewall_same_day_lobo_audit"]
    fw180 = fw["strictly_duration_free_causal_prefix_180bins_3p6s"]
    assert "partial_duration_causal_prefix_300bins_6p0s" in fw, "Missing renamed 300-bin partial-duration key!"
    assert fw["trial_duration_confound_disclosure"]["raw_scalar_dur_go_only_auroc_zero_neural"] > 0.99
    print(
        f"  [OK] Kunz F3c receipt verified: primary={d['preregistered_primary_arm']} "
        f"WER={prim['decode_metrics']['wer']}, CC50K={prim['zero_llm_cc50k_qa']['qa4_hits']}/100, "
        f"QwenL0={prim['qwen3_4b_l0_qa']['qa4_hits']}/100, "
        f"FW_180bin_durfree AUROC={fw180['pooled_lobo_auroc']} leaks={fw180['strict_train_only_private_leaks_of_33']}/33."
    )


def check_d3e() -> None:
    p = EXP_DIR / "results_pilot_d3e_causal_norm_and_depth_control.json"
    assert p.exists(), f"Missing {p.name}"
    d = json.load(open(p, "r", encoding="utf-8"))
    for mk in ("Qwen3_4B", "Llama31_8B"):
        m = d["models"][mk]
        assert len(m["exp_a_causal_fixed_layer_norm_rescaling"]) >= 2
        assert len(m["exp_b_bos_and_chat_template_l24_control"]) >= 2
        assert len(m["exp_c_dense_12layer_sweep"]) >= 12
    # Automated Markdown-vs-JSON parity check for FINDINGS §2C Raw rho table!
    findings_txt = (EXP_DIR / "FINDINGS_DEPTH_ANATOMY_AND_PUBLIC_BENCHMARKS_2026-12-03.md").read_text(encoding="utf-8")
    cm = d["cross_model_pooled_n24_partial_spearman"]
    for feat in ("depth_frac", "norm_x", "attn_rem_frac", "theta_rem", "kick_attn", "logit_lens_top1", "pr"):
        r_dir = f"{cm[feat]['raw_vs_direct']['rho']:+.4f}"
        r_f1 = f"{cm[feat]['raw_vs_readout_f1']['rho']:+.4f}"
        assert r_dir in findings_txt, f"FINDINGS §2C Raw rho vs DirectQA4 mismatch for {feat}: expected {r_dir}"
        assert r_f1 in findings_txt, f"FINDINGS §2C Raw rho vs ReadoutF1 mismatch for {feat}: expected {r_f1}"
    print("  [OK] D3E receipt & FINDINGS §2C Raw-rho JSON-to-MD parity verified (all 7 features exact).")


def check_zero_local_path_leaks() -> None:
    leaks = []
    # Construct regex pieces dynamically so this checker does not trigger itself!
    pat = re.compile("(" + "/" + "Users/" + "|" + "/" + "home/" + "|" + "C:" + r"\\" + "Users" + r"\\" + ")")
    exts = {".py", ".md", ".json", ".lean", ".txt", ".html", ".sh"}
    for p in EXP_DIR.rglob("*"):
        if not p.is_file() or p.suffix not in exts:
            continue
        rel = p.relative_to(EXP_DIR)
        if rel.parts and rel.parts[0] == "cache":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if pat.search(txt):
            leaks.append(str(rel))
    assert not leaks, f"Local path leaks found in: {leaks}"
    print("  [OK] Zero local path leaks across all non-cache files in zero_nn_eeg_manifold/.")


def main() -> None:
    print("=== Automated Receipt-Traceability & Invariant Gate ===")
    check_lean_receipt()
    check_tang_f4c()
    check_kunz_f3c()
    check_d3e()
    check_zero_local_path_leaks()
    print("[PASS] ALL RECEIPT & INVARIANT GATES PASSED!")


if __name__ == "__main__":
    main()
