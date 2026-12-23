#!/usr/bin/env python3
"""
Independent verifier & reproducer for Paper 11:
  Past-Future Hankel Realization and a Living Pure-Physics External Hippocampus
  for Frozen Language Models

Default behavior (fast, pure Python stdlib + NumPy, < 2s):
  1. Verifies SHA-256 hashes of all 10 committed JSON receipts against paper.json.
  2. Verifies zero workstation path leaks across all receipts & paper files.
  3. Independently recomputes summary metrics and exact sign-flip + Holm-Bonferroni
     p-values from raw per-world / per-scenario rows in ZN-H1, ZN-H2, and ZN-H3.

Optional flags:
  --replay-dryrun : Re-runs pytest suites + ZN-H1 synthetic, ZN-H2 dry-run, and
                    ZN-H3 dry-run (`-IB` vs `-IBO` 0-byte parity).
  --figures       : Regenerates all 4 PNG + PDF publication figures from receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Sequence

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent.parent
_PATH_LEAK_RE = re.compile(
    r"(?:" + "/Us" + "ers/|" + "/Vol" + "umes/|" + "/ho" + "me/|" + r"[A-Za-z]:\\Us" + r"ers\\)"
)


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise AssertionError(msg)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _exact_sign_flip(diffs: Sequence[float]) -> float:
    arr = np.asarray(diffs, dtype=np.float64).reshape(-1)
    n = int(arr.shape[0])
    obs = float(np.mean(arr))
    ints = np.arange(1 << n, dtype=np.uint32)[:, None]
    bits = ((ints >> np.arange(n, dtype=np.uint32)) & 1).astype(np.float64)
    signs = 2.0 * bits - 1.0
    means = (signs @ arr) / float(n)
    return float(np.sum(means >= obs - 1e-12) / float(1 << n))


def _holm(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    rmax = 0.0
    for i, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, float(p) * float(m - i)))
        adj[k] = rmax
    return {k: adj[k] for k in pvals}


def _assert_no_path_leaks(text: str, label: str) -> None:
    m = _PATH_LEAK_RE.search(text)
    if m is not None:
        raise AssertionError(f"Workstation path leak {m.group(0)!r} in {label}")


def verify_receipts_and_recompute() -> Dict[str, Any]:
    meta = json.loads((PAPER_DIR / "paper.json").read_text(encoding="utf-8"))
    _require(len(meta["receipts"]) == 10, f"Expected 10 receipts in paper.json, got {len(meta['receipts'])}")
    _require(len(meta["abstract"]) <= 1920, f"paper.json abstract exceeds 1920 chars: {len(meta['abstract'])}")

    # Scan all text/source files in the paper directory for absolute workstation path leaks
    paper_text_files_scanned = 0
    for fp in sorted(PAPER_DIR.rglob("*")):
        if fp.is_file() and fp.suffix.lower() in {".md", ".tex", ".bib", ".json", ".py", ".txt"}:
            _assert_no_path_leaks(fp.read_text(encoding="utf-8"), str(fp.relative_to(REPO_ROOT)))
            paper_text_files_scanned += 1

    loaded: Dict[str, Dict[str, Any]] = {}
    for entry in meta["receipts"]:
        rel = entry["path"]
        p = REPO_ROOT / rel
        _require(p.is_file(), f"Missing committed receipt: {rel}")
        got = _sha256(p)
        _require(got == entry["sha256"], f"SHA-256 mismatch on {rel}: {got} != {entry['sha256']}")
        raw_txt = p.read_text(encoding="utf-8")
        _assert_no_path_leaks(raw_txt, rel)
        loaded[Path(rel).name] = json.loads(raw_txt)

    # 1. Verify ZN-H1 summary & 8-world Holm p-values
    h1 = loaded["zn_h1_hankel_realization_receipt.json"]
    _require(h1["all_passed"] and h1["confirmatory"] and not h1["git"]["dirty"], "ZN-H1 custody gate failed")
    p2 = h1["pillar2_nonmarkov_living_vs_static"]
    worlds = p2["per_world"]
    _require(len(worlds) == 8, "Expected 8 ZN-H1 worlds")
    re_h1_p = {
        "H1_born_beats_phase_aware_wpmi_stationary_c_acc": _exact_sign_flip(
            [w["stationary"]["born_r10_c_acc"] - w["stationary"]["wpmi_phase_aware_c_acc"] for w in worlds]
        ),
        "H2_living_clr_beats_frozen_reversal_c_acc": _exact_sign_flip(
            [w["reversal_post_adapt"]["living_clr_c_acc"] - w["reversal_post_adapt"]["frozen_hankel_c_acc"] for w in worlds]
        ),
        "H3_living_clr_beats_frozen_reversal_c_nll": _exact_sign_flip(
            [w["reversal_post_adapt"]["frozen_hankel_c_nll"] - w["reversal_post_adapt"]["living_clr_c_nll"] for w in worlds]
        ),
        "H4_wfa_r7_has_negatives_vs_born_zero": _exact_sign_flip(
            [w["stationary"]["wfa_r7_neg_rate"] - w["stationary"]["born_r7_neg_rate"] for w in worlds]
        ),
        "H5_clr_gating_lower_stationary_drift_vs_ungated": _exact_sign_flip(
            [w["stationary"]["ungated_dk_norm"] - w["stationary"]["living_clr_dk_norm"] for w in worlds]
        ),
    }
    re_h1_holm = _holm(re_h1_p)
    for k, v in re_h1_holm.items():
        _require(abs(v - p2["summary"]["holm_pvalues"][k]) <= 1e-12, f"ZN-H1 Holm mismatch on {k}")

    # 2. Verify ZN-H2 5-architecture custody & grand means
    h2_live_files = [
        ("zn_h2_live_llm_pilot_receipt.json", "qwen25_7b"),
        ("zn_h2_live_llama3_8b_mps_receipt.json", "llama3_8b"),
        ("zn_h2_live_mistral_7b_mps_receipt.json", "mistral_7b"),
        ("zn_h2_live_gemma2_9b_mps_receipt.json", "gemma2_9b"),
        ("zn_h2_live_falcon3_7b_mps_receipt.json", "falcon3_7b"),
    ]
    h2_lifts = []
    h2_pos = 0
    for fn, mk in h2_live_files:
        rec = loaded[fn]
        _require(rec["all_passed"] and rec["confirmatory"] and not rec["git"]["dirty"], f"ZN-H2 {mk} custody fail")
        m = rec["per_model"][mk]
        _require(m["max_subject_prefix_causal_invariance_diff"] == 0.0, f"{mk} prefix diff != 0")
        _require(m["donor_continent_excluded"] is True, f"{mk} continent not excluded")
        _require(m["test2_counterfactual_external_living_swap"]["summary"]["max_anchor_drift"] == 0.0, f"{mk} drift != 0")
        swaps = m["test2_counterfactual_external_living_swap"]["per_swap"]
        h2_pos += sum(1 for s in swaps if s["clr_margin_lift_vs_frozen"] > 0.0)
        h2_lifts.append(float(np.mean([s["clr_margin_lift_vs_frozen"] for s in swaps])))
    _require(h2_pos == 39, f"Expected 39/40 positive ZN-H2 Test2 lifts, got {h2_pos}")

    # 3. Verify ZN-H3 dry-run (16 worlds) & 2 live 8B models (6/6 per model @ 0.0234375; joint 12/12 @ 0.046875)
    h3_dry = loaded["zn_h3_dryrun_receipt.json"]
    _require(h3_dry["all_passed"] and h3_dry["confirmatory"] and not h3_dry["git"]["dirty"], "ZN-H3 dry custody fail")
    dw = h3_dry["dryrun_benchmark"]["per_world"]
    _require(len(dw) == 16, "Expected 16 ZN-H3 dry-run worlds")
    re_h3_dry = _holm(
        {
            "H1_clr_beats_frozen_shifted_acc": _exact_sign_flip(
                [w["arms"]["living_clr"]["shifted_acc"] - w["arms"]["frozen_dK_zero"]["shifted_acc"] for w in dw]
            ),
            "H2_clr_beats_direct_burst_acc": _exact_sign_flip(
                [w["arms"]["living_clr"]["burst_acc"] - w["arms"]["direct_overwrite"]["burst_acc"] for w in dw]
            ),
            "H3_clr_beats_ema_steady_margin": _exact_sign_flip(
                [w["arms"]["living_clr"]["steady_margin"] - w["arms"]["linear_ema"]["steady_margin"] for w in dw]
            ),
            "H4_clr_beats_argmax_ema_burst_acc": _exact_sign_flip(
                [w["arms"]["living_clr"]["burst_acc"] - w["arms"]["argmax_ema"]["burst_acc"] for w in dw]
            ),
            "H5_clr_beats_full_swap_collat": _exact_sign_flip(
                [w["arms"]["living_clr"]["collat"] - w["full_swap_collat"] for w in dw]
            ),
        }
    )
    for k, v in re_h3_dry.items():
        _require(abs(v - h3_dry["dryrun_benchmark"]["holm_pvalues"][k]) <= 1e-12, f"ZN-H3 dry Holm mismatch {k}")

    live_holm_per_model_passed = 0
    joint_raw_p: Dict[str, float] = {}
    for fn, mk in [
        ("zn_h3_live_llama3_8b_mps_receipt.json", "llama3_8b"),
        ("zn_h3_live_qwen25_7b_mps_receipt.json", "qwen25_7b"),
    ]:
        rec = loaded[fn]
        _require(rec["all_passed"] and rec["confirmatory"] and not rec["git"]["dirty"], f"ZN-H3 {mk} custody fail")
        m = rec["per_model"][mk]
        _require(m["max_subject_prefix_causal_invariance_diff"] == 0.0, f"ZN-H3 {mk} prefix diff != 0")
        _require(m["max_anchor_drift"] == 0.0 and m["zero_context_tokens_added_to_llm"] is True, f"ZN-H3 {mk} custody fail")
        sc_reps = m["scenarios"]
        _require(len(sc_reps) == 8 and len({s["entity"] for s in sc_reps}) == 8, f"Expected 8 distinct countries in {mk}")
        raw_p = {}
        for comp_name, arm_b, fkind in [
            ("clr_vs_frozen_shifted_margin", "frozen_dK_zero", "shifted"),
            ("clr_vs_direct_burst_margin", "direct_overwrite", "burst"),
            ("clr_vs_ema_steady_margin", "linear_ema", "steady"),
            ("clr_vs_ema_burst_margin", "linear_ema", "burst"),
            ("clr_vs_argmax_ema_burst_margin", "argmax_ema", "burst"),
            ("clr_vs_haar_overall_margin", "haar_random", "overall"),
        ]:
            diffs = []
            for sr in sc_reps:
                ds = []
                for ck in sr["checkpoints"]:
                    keep = (
                        (fkind == "shifted" and ck["phase"] >= 2)
                        or (fkind == "burst" and ck["kind"].endswith("_burst"))
                        or (fkind == "steady" and ck["kind"].endswith("_steady"))
                        or (fkind == "overall")
                    )
                    if keep:
                        ds.append(ck["arms"]["living_clr"]["margin"] - ck["arms"][arm_b]["margin"])
                diffs.append(float(np.mean(ds)))
            p_val = _exact_sign_flip(diffs)
            raw_p[comp_name] = p_val
            joint_raw_p[f"{mk}:{comp_name}"] = p_val
        re_holm = _holm(raw_p)
        for k, v in re_holm.items():
            _require(abs(v - m["paired_scenario_holm_pvalues"][k]) <= 1e-12, f"ZN-H3 {mk} Holm mismatch on {k}")
            if v < 0.05:
                live_holm_per_model_passed += 1
    joint_holm = _holm(joint_raw_p)
    joint_passed = sum(1 for v in joint_holm.values() if v < 0.05)
    _require(live_holm_per_model_passed == 12, f"Expected 6/6 per model (12 total), got {live_holm_per_model_passed}")
    _require(joint_passed == 12, f"Expected 12/12 joint cross-model Holm p < 0.05, got {joint_passed}")

    return {
        "receipts_verified": len(meta["receipts"]),
        "paper_text_files_scanned": paper_text_files_scanned,
        "zn_h1_holm_all_lt_005": all(v < 0.05 for v in re_h1_holm.values()),
        "zn_h2_pos_lifts": f"{h2_pos}/40",
        "zn_h2_mean_lift_nats": float(np.mean(h2_lifts)),
        "zn_h3_dry_holm_all_lt_0001": all(v < 1e-4 for v in re_h3_dry.values()),
        "zn_h3_live_per_model_holm_passed": f"{live_holm_per_model_passed}/12 (6/6 each @ 0.0234375)",
        "zn_h3_live_joint_holm_passed": f"{joint_passed}/12 (max joint p={max(joint_holm.values()):.6f})",
    }


def replay_dryruns() -> None:
    py = sys.executable
    subprocess.run([py, "-m", "pytest", "-q", "tests/test_hankel_realization.py", "tests/test_living_hippocampus.py"], cwd=REPO_ROOT, check=True)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for name, cmd in [
            ("zn_h1_synth", ["experiments/zn_h1_hankel_realization/exp_zn_h1_hankel_realization.py"]),
            ("zn_h2", ["experiments/zn_h2_multibranch_steering/exp_zn_h2_multibranch_steering.py", "--mode", "dry-run"]),
            ("zn_h3", ["experiments/zn_h3_living_hippocampus/exp_zn_h3_living_hippocampus.py", "--mode", "dry-run"]),
        ]:
            ib = tdp / f"{name}_ib.json"
            ibo = tdp / f"{name}_ibo.json"
            subprocess.run([py, "-IB", *cmd, "--out", str(ib)], cwd=REPO_ROOT, check=True)
            subprocess.run([py, "-IBO", *cmd, "--out", str(ibo)], cwd=REPO_ROOT, check=True)
            _require(ib.read_bytes() == ibo.read_bytes(), f"-IB != -IBO parity mismatch on {name}")
    print("[reproduce] Dry-run replay (ZN-H1 synthetic, ZN-H2, ZN-H3) & -IB == -IBO parity: PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify & reproduce Paper 11 receipts and figures.")
    ap.add_argument("--replay-dryrun", action="store_true", help="Re-run pytest and pure-NumPy dry-run parity checks")
    ap.add_argument("--figures", action="store_true", help="Regenerate all 4 PNG + PDF figures from receipts")
    args = ap.parse_args()

    summary = verify_receipts_and_recompute()
    print("[reproduce] Verified all 10 committed receipts & recomputed statistics:", json.dumps(summary, indent=2))
    if args.replay_dryrun:
        replay_dryruns()
    if args.figures:
        subprocess.run([sys.executable, str(PAPER_DIR / "generate_figures.py")], cwd=REPO_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
