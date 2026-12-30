"""Deterministic production driver & bit-exact replay verifier for Experiment MS-2."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple
import numpy as np

# Ensure repository root is importable when invoked directly as a script
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.inertial_wave_handoff import physics, score, worlds

EXP_DIR = Path(__file__).resolve().parent
PROOF_DIR = EXP_DIR.parent / "inertial_wave_handoff_proof"
DEFAULT_SEALED_OUT = REPO_ROOT / "results" / "multiscale_living_coupling" / "inertial_wave_handoff"
DEFAULT_DEV_OUT = Path(tempfile.gettempdir()) / "ms2_dev_smoke"

LOCKED_BUNDLE_RELPATHS: Tuple[str, ...] = (
    "experiments/multiscale_living_coupling/inertial_wave_handoff/__init__.py",
    "experiments/multiscale_living_coupling/inertial_wave_handoff/PROTOCOL.md",
    "experiments/multiscale_living_coupling/inertial_wave_handoff/REPLAY.md",
    "experiments/multiscale_living_coupling/inertial_wave_handoff/physics.py",
    "experiments/multiscale_living_coupling/inertial_wave_handoff/run.py",
    "experiments/multiscale_living_coupling/inertial_wave_handoff/score.py",
    "experiments/multiscale_living_coupling/inertial_wave_handoff/test_inertial_wave_handoff.py",
    "experiments/multiscale_living_coupling/inertial_wave_handoff/worlds.py",
    "experiments/multiscale_living_coupling/inertial_wave_handoff_proof/InertialWaveHandoff.lean",
    "experiments/multiscale_living_coupling/inertial_wave_handoff_proof/README.md",
    "experiments/multiscale_living_coupling/inertial_wave_handoff_proof/check.py",
    "experiments/multiscale_living_coupling/inertial_wave_handoff_proof/receipt.json",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_pre_run_bundle_sha256() -> Tuple[str, Dict[str, str]]:
    h = hashlib.sha256()
    per_file: Dict[str, str] = {}
    for rel in LOCKED_BUNDLE_RELPATHS:
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing locked bundle file: {rel}")
        digest = sha256_file(p)
        per_file[rel] = digest
        h.update(f"{digest}  {rel}\n".encode("utf-8"))
    return h.hexdigest(), per_file


def git_info() -> Tuple[str, bool]:
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"]).decode().strip()
    return head, (len(porcelain) == 0)


def _write_deterministic_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    """Write deterministic uncompressed .npz (fixed ZIP timestamp & sorted keys for byte-exact replay)."""
    import io
    import zipfile

    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            arr = np.asarray(arrays[key], dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite value in array {key}")
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _run_suite(split: str, out_dir: Path, workers: int) -> Dict[str, Any]:
    t0 = time.time()
    disjoint = worlds.verify_split_disjointness()
    bundle_sha, bundle_files = compute_pre_run_bundle_sha256()
    head, is_clean = git_info()
    if split == "sealed" and not is_clean:
        raise RuntimeError("Refusing sealed confirmatory run on a dirty Git worktree!")

    all_w = worlds.build_all_worlds(split)
    spot = physics.run_gate1_spot_panel()
    g1_rows = [physics.run_gate1_ode_world(w) for w in all_w["gate1_ode"]]

    all_arrays: Dict[str, np.ndarray] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            g2_res = list(ex.map(physics.run_gate2_world, all_w["gate2_damping_crossover"]))
            g3_res = list(ex.map(physics.run_gate3_world, all_w["gate3_inertial_zoo"]))
            g4_res = list(ex.map(physics.run_gate4_world, all_w["gate4_wave_packet"]))
    else:
        g2_res = [physics.run_gate2_world(w) for w in all_w["gate2_damping_crossover"]]
        g3_res = [physics.run_gate3_world(w) for w in all_w["gate3_inertial_zoo"]]
        g4_res = [physics.run_gate4_world(w) for w in all_w["gate4_wave_packet"]]

    g2_rows: List[Dict[str, Any]] = []
    for rec, arrs in g2_res:
        g2_rows.append(rec)
        all_arrays.update(arrs)
    g3_rows: List[Dict[str, Any]] = []
    for rec, arrs in g3_res:
        g3_rows.append(rec)
        all_arrays.update(arrs)
    g4_rows: List[Dict[str, Any]] = []
    for rec, arrs in g4_res:
        g4_rows.append(rec)
        all_arrays.update(arrs)

    # Sort deterministically by world_id
    g1_rows.sort(key=lambda r: r["world_id"])
    g2_rows.sort(key=lambda r: r["world_id"])
    g3_rows.sort(key=lambda r: r["world_id"])
    g4_rows.sort(key=lambda r: r["world_id"])

    scored = score.evaluate_all_gates(spot, g1_rows, g2_rows, g3_rows, g4_rows)
    wall = round(time.time() - t0, 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. per_world.jsonl (deterministic sorted rows; excludes wall time)
    jsonl_path = out_dir / "per_world.jsonl"
    all_rows = g1_rows + g2_rows + g3_rows + g4_rows
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

    # 2. raw_arrays.npz (deterministic fixed-timestamp ZIP)
    npz_path = out_dir / "raw_arrays.npz"
    _write_deterministic_npz(npz_path, all_arrays)

    # 3. summary.json (strictly deterministic: omits volatile wall_seconds so replay is 100% bit-exact!)
    summary = {
        "experiment": "MS-2",
        "slug": "inertial_wave_handoff",
        "split": split,
        "evidence_tier": "PRELIMINARY / EXPLORATORY (pre-audit)",
        "formal_companion_tier": "PROVEN (Lean 4)",
        "git_head_at_run": head,
        "git_clean_at_run": is_clean,
        "pre_run_bundle_sha256": bundle_sha,
        "bundle_files_sha256": bundle_files,
        "split_disjointness": disjoint,
        "counts": {
            "spot_panels": 1,
            "gate1_ode_worlds": len(g1_rows),
            "gate2_worlds": len(g2_rows),
            "gate2_fluxon_regimes": len(g2_rows) * 4,
            "gate2_isolated_damping_runs": len(g2_rows) * 4,
            "gate3_worlds": len(g3_rows),
            "gate4_worlds": len(g4_rows),
            "total_world_records": len(all_rows),
            "total_evaluations": 1 + len(all_rows),
            "npz_array_count": len(all_arrays),
        },
        **scored,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(_canonical_json(summary), encoding="utf-8")

    # 4. receipts.sha256 (sorted deterministic checksums for all 3 primary output artifacts)
    receipt_lines = []
    for name in ("per_world.jsonl", "raw_arrays.npz", "summary.json"):
        receipt_lines.append(f"{sha256_file(out_dir / name)}  {name}\n")
    (out_dir / "receipts.sha256").write_text("".join(receipt_lines), encoding="utf-8")

    print(
        f"[MS-2 {split.upper()}] verdict={summary['verdict']} "
        f"gates={summary['gates_passed']}/{summary['gates_total']} "
        f"checks={summary['checks_passed']}/{summary['checks_total']} "
        f"wall={wall:.2f}s arrays={len(all_arrays)} bundle={bundle_sha[:12]}..."
    )
    return summary


def _replay_check(archive_dir: Path, workers: int) -> None:
    """Independently re-run SEALED_CONFIRM into a temp dir and assert 4/4 bit-exact SHA-256 parity."""
    head, is_clean = git_info()
    if not is_clean:
        raise RuntimeError("Replay check requires a clean Git worktree!")
    saved_summary = json.loads((archive_dir / "summary.json").read_text(encoding="utf-8"))
    bundle_sha, _ = compute_pre_run_bundle_sha256()
    if bundle_sha != saved_summary["pre_run_bundle_sha256"]:
        raise RuntimeError(
            f"pre_run_bundle_sha256 mismatch: current {bundle_sha} != archived {saved_summary['pre_run_bundle_sha256']}"
        )
    # Check git_head_at_run matches either HEAD (if on PIN) or HEAD~1 (if on ARCHIVE) or an ancestor
    pin_sha = saved_summary["git_head_at_run"]
    rc = subprocess.run(["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", pin_sha, head]).returncode
    if rc != 0:
        raise RuntimeError(f"Archived git_head_at_run {pin_sha} is not an ancestor of current HEAD {head}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp) / "replay"
        _run_suite("sealed", tmp_out, workers)
        # Re-normalize git_head_at_run in temp summary ONLY when replaying from an ARCHIVE/DOCS descendant
        # (so summary.json reflects exact PIN provenance while all scientific bytes match 100% identically!)
        rep_sum = json.loads((tmp_out / "summary.json").read_text(encoding="utf-8"))
        if head != pin_sha:
            rep_sum["git_head_at_run"] = pin_sha
            (tmp_out / "summary.json").write_text(_canonical_json(rep_sum), encoding="utf-8")
            receipt_lines = [
                f"{sha256_file(tmp_out / name)}  {name}\n"
                for name in ("per_world.jsonl", "raw_arrays.npz", "summary.json")
            ]
            (tmp_out / "receipts.sha256").write_text("".join(receipt_lines), encoding="utf-8")

        for fname in ("per_world.jsonl", "raw_arrays.npz", "summary.json", "receipts.sha256"):
            h_arc = sha256_file(archive_dir / fname)
            h_rep = sha256_file(tmp_out / fname)
            if h_arc != h_rep:
                raise RuntimeError(f"Replay mismatch on {fname}: archived={h_arc} != replay={h_rep}")
    print("BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)")


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment MS-2 driver and replay verifier")
    p.add_argument("--split", choices=("dev", "sealed"), default="dev")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--workers", type=int, default=min(4, max(1, os.cpu_count() or 1)))
    p.add_argument("--replay-check", action="store_true")
    p.add_argument("--print-bundle-sha", action="store_true")
    args = p.parse_args()

    if args.print_bundle_sha:
        bsha, _ = compute_pre_run_bundle_sha256()
        print(bsha)
        return
    if args.replay_check:
        _replay_check(args.out or DEFAULT_SEALED_OUT, args.workers)
        return
    out_dir = args.out or (DEFAULT_SEALED_OUT if args.split == "sealed" else DEFAULT_DEV_OUT)
    summary = _run_suite(args.split, out_dir, args.workers)
    if args.split == "dev" and summary["verdict"] != "PASS":
        for gname, g in summary["gates"].items():
            failed = [k for k, v in g["checks"].items() if not v]
            if failed:
                print(f"  FAILED {gname}: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
