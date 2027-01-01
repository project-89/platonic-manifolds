"""CLI runner, archive writer, bit-exact replay verifier, & live timing benchmark runner for Experiment MS-6."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.multiscale_3d_equal_work_scaling.physics import (
    run_gate1_spot_panel,
    run_gate1_world,
    run_gate2_world,
    run_gate3_world,
    run_gate4_world,
    run_timing_panel,
)
from experiments.multiscale_living_coupling.multiscale_3d_equal_work_scaling.score import (
    score_all,
    score_timing_panel,
)
from experiments.multiscale_living_coupling.multiscale_3d_equal_work_scaling.worlds import (
    build_all_worlds,
    verify_split_disjointness,
)

SLUG = "multiscale_3d_equal_work_scaling"
DEFAULT_ARCHIVE_DIR = REPO_ROOT / "results" / "multiscale_living_coupling" / SLUG

LOCKED_BUNDLE_FILES = (
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/MultiscaleEqualWorkHandoff.lean",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/README.md",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/check.py",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_proof/receipt.json",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/PROTOCOL.md",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/REPLAY.md",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/__init__.py",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/physics.py",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/run.py",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/score.py",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/test_multiscale_3d_equal_work_scaling.py",
    "experiments/multiscale_living_coupling/multiscale_3d_equal_work_scaling/worlds.py",
)

DET_ARCHIVE_FILES = ("per_world.jsonl", "raw_arrays.npz", "summary.json", "receipts.sha256")
TIMING_ARCHIVE_FILES = ("timing_runs.jsonl", "timing_summary.json", "timing_receipts.sha256")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_bundle_manifest() -> Tuple[str, Dict[str, str]]:
    file_hashes: Dict[str, str] = {}
    h = hashlib.sha256()
    for rel in sorted(LOCKED_BUNDLE_FILES):
        p = REPO_ROOT / rel
        d = sha256_file(p)
        file_hashes[rel] = d
        h.update(f"{d}  {rel}\n".encode("utf-8"))
    return h.hexdigest(), file_hashes


def git_info() -> Tuple[str, bool]:
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()
    porc = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"]).decode().strip()
    return head, (porc == "")


def _run_world_dispatch(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    g = world["gate"]
    if g == "gate1_soa_equivalence":
        return run_gate1_world(world)
    if g == "gate2_equal_work":
        return run_gate2_world(world)
    if g == "gate3_volume_scaling":
        return run_gate3_world(world)
    if g == "gate4_filling_boundary":
        return run_gate4_world(world)
    raise ValueError(f"Unknown gate: {g!r}")


def execute_deterministic_suite(
    split: str,
    workers: int,
    out_dir: Path,
    override_git: Optional[Tuple[str, bool]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Check Git cleanliness strictly BEFORE split verification or world construction
    head, is_clean = git_info() if override_git is None else override_git
    if split == "sealed" and override_git is None and not is_clean:
        raise RuntimeError("Refusing sealed confirmatory run on a dirty Git worktree!")
    disj = verify_split_disjointness()
    bundle_sha, file_hashes = compute_bundle_manifest()

    worlds = build_all_worlds(split)
    spot = run_gate1_spot_panel()

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_world_dispatch, worlds))
    else:
        results = [_run_world_dispatch(w) for w in worlds]

    records: List[Dict[str, Any]] = []
    all_arrs: Dict[str, np.ndarray] = {}
    for rec, arrs in results:
        records.append(rec)
        all_arrs.update(arrs)

    records.sort(key=lambda r: r["world_id"])
    scored = score_all(records, spot)

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "per_world.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n" for r in records),
        encoding="utf-8",
    )

    npz_path = out_dir / "raw_arrays.npz"
    ordered_arrs = {k: all_arrs[k] for k in sorted(all_arrs.keys())}
    np.savez(npz_path, **ordered_arrs)

    summary = {
        "experiment": "MS-6",
        "slug": SLUG,
        "split": split,
        "evidence_tier": "PRELIMINARY / EXPLORATORY (pre-audit)",
        "formal_companion_tier": "PROVEN (Lean 4)",
        "git_head_at_run": head,
        "git_clean_at_run": bool(is_clean),
        "pre_run_bundle_sha256": bundle_sha,
        "bundle_files_sha256": file_hashes,
        "split_disjointness": disj,
        "counts": {
            "gate1_worlds": sum(1 for r in records if r["gate"] == "gate1_soa_equivalence"),
            "gate2_worlds": sum(1 for r in records if r["gate"] == "gate2_equal_work"),
            "gate3_worlds": sum(1 for r in records if r["gate"] == "gate3_volume_scaling"),
            "gate4_worlds": sum(1 for r in records if r["gate"] == "gate4_filling_boundary"),
            "spot_panels": 1,
            "total_world_records": len(records),
            "total_evaluations": len(records) + 1,
            "npz_array_count": len(ordered_arrs),
        },
        "spot_panel": spot,
        **scored,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")

    sidecar_lines = []
    for fname in ("per_world.jsonl", "raw_arrays.npz", "summary.json"):
        sidecar_lines.append(f"{sha256_file(out_dir / fname)}  {fname}\n")
    (out_dir / "receipts.sha256").write_text("".join(sidecar_lines), encoding="utf-8")

    wall = time.perf_counter() - t0
    print(
        f"[MS-6 {split.upper()}] verdict={summary['verdict']} "
        f"gates={summary['gates_passed']}/{summary['gates_total']} "
        f"checks={summary['checks_passed']}/{summary['checks_total']} "
        f"holm={summary['holm_passed']}/{summary['holm_total']} "
        f"wall={wall:.2f}s out={out_dir}"
    )
    return summary


def execute_timing_suite(
    split: str,
    out_dir: Path,
    det_dir: Path,
    override_git: Optional[Tuple[str, bool]] = None,
    allow_verify_mode: bool = False,
) -> Dict[str, Any]:
    """Run strictly serial single-threaded live hardware wall-clock & tracemalloc peak-heap benchmark.

    Enforces sealed Git custody BEFORE building worlds and requires matching deterministic archive provenance.
    """
    head, is_clean = git_info() if override_git is None else override_git
    if split == "sealed" and not allow_verify_mode and override_git is None and not is_clean:
        raise RuntimeError("Refusing sealed timing run on a dirty Git worktree!")
    _ = verify_split_disjointness()
    bundle_sha, _ = compute_bundle_manifest()

    det_summary_path = det_dir / "summary.json"
    det_jsonl_path = det_dir / "per_world.jsonl"
    if not det_summary_path.exists() or not det_jsonl_path.exists():
        raise RuntimeError(f"Deterministic archive required for timing verification not found in {det_dir}")
    det_summary = json.loads(det_summary_path.read_text(encoding="utf-8"))
    if det_summary.get("split") != split:
        raise RuntimeError(f"Deterministic archive split mismatch: {det_summary.get('split')!r} != {split!r}")
    if det_summary.get("pre_run_bundle_sha256") != bundle_sha:
        raise RuntimeError("Deterministic archive pre_run_bundle_sha256 does not match current locked bundle!")
    if split == "sealed" and not allow_verify_mode and det_summary.get("git_head_at_run") != head:
        raise RuntimeError("Deterministic archive git_head_at_run does not match current clean HEAD!")

    det_rows = [json.loads(ln) for ln in det_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    worlds = build_all_worlds(split)
    t0 = time.perf_counter()
    t_rows = run_timing_panel(worlds)
    wall = time.perf_counter() - t0

    t_scored = score_timing_panel(t_rows, det_rows=det_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_jsonl = out_dir / "timing_runs.jsonl"
    t_jsonl.write_text(
        "".join(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n" for r in t_rows),
        encoding="utf-8",
    )
    t_summary = {
        "experiment": "MS-6",
        "slug": SLUG,
        "split": split,
        "benchmark_mode": "single_threaded_serial_interleaved",
        "gate3_order_scheme": "cross_world_alternating_AB_BA_1rep",
        "gate2_order_scheme": "three_arm_forward_reverse_3rep_median",
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "unset"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS", "unset"),
        },
        "git_head_at_run": head,
        "git_clean_at_run": bool(is_clean),
        "pre_run_bundle_sha256": bundle_sha,
        "matched_det_summary_sha256": sha256_file(det_summary_path),
        "total_timing_wall_s": float(wall),
        **t_scored,
    }
    t_sum_path = out_dir / "timing_summary.json"
    t_sum_path.write_text(json.dumps(t_summary, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")

    t_sidecar = []
    for fname in ("timing_runs.jsonl", "timing_summary.json"):
        t_sidecar.append(f"{sha256_file(out_dir / fname)}  {fname}\n")
    (out_dir / "timing_receipts.sha256").write_text("".join(t_sidecar), encoding="utf-8")

    print(
        f"[MS-6 TIMING {split.upper()}] verdict={t_summary['verdict']} "
        f"checks={t_summary['checks_passed']}/{t_summary['checks_total']} "
        f"wall={wall:.2f}s out={out_dir}"
    )
    return t_summary


def verify_replay(archive_dir: Path, workers: int) -> None:
    archived_summary = json.loads((archive_dir / "summary.json").read_text(encoding="utf-8"))
    split = archived_summary["split"]
    override_git = (archived_summary["git_head_at_run"], bool(archived_summary["git_clean_at_run"]))
    with tempfile.TemporaryDirectory(prefix="ms6_replay_") as tmp:
        tmp_dir = Path(tmp)
        execute_deterministic_suite(split, workers=workers, out_dir=tmp_dir, override_git=override_git)
        for fname in DET_ARCHIVE_FILES:
            h_arch = sha256_file(archive_dir / fname)
            h_new = sha256_file(tmp_dir / fname)
            if h_arch != h_new:
                raise RuntimeError(f"REPLAY MISMATCH on {fname}: archive={h_arch} vs replay={h_new}")
            print(f"BIT-EXACT OK: {fname}  {h_new}")


def verify_timing(archive_dir: Path) -> None:
    archived_summary = json.loads((archive_dir / "summary.json").read_text(encoding="utf-8"))
    split = archived_summary["split"]
    with tempfile.TemporaryDirectory(prefix="ms6_timing_verify_") as tmp:
        tmp_dir = Path(tmp)
        t_sum = execute_timing_suite(split, out_dir=tmp_dir, det_dir=archive_dir, allow_verify_mode=True)
        if t_sum["verdict"] != "PASS":
            raise RuntimeError(f"LIVE TIMING VERIFICATION FAILED: {json.dumps(t_sum, indent=2)}")
        print(f"LIVE TIMING VERIFIED OK: {t_sum['checks_passed']}/{t_sum['checks_total']} hardware gates PASS")


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment MS-6 Runner & Verifier")
    p.add_argument("--split", choices=("dev", "sealed"), default="dev")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--det-dir", type=Path, default=None, help="Deterministic archive dir for --timing-only")
    p.add_argument("--with-timing", action="store_true", help="Stage deterministic + serial timing together cleanly before exporting")
    p.add_argument("--timing-only", action="store_true", help="Run only the serial single-threaded timing & tracemalloc pass")
    p.add_argument("--verify-replay", type=Path, default=None, help="Verify bit-exact deterministic replay against archive dir")
    p.add_argument("--verify-timing", type=Path, default=None, help="Independently re-run and verify live single-threaded hardware gates")
    args = p.parse_args()

    if args.verify_replay is not None:
        verify_replay(args.verify_replay, workers=args.workers)
        return
    if args.verify_timing is not None:
        verify_timing(args.verify_timing)
        return

    out_dir = args.out if args.out is not None else (DEFAULT_ARCHIVE_DIR if args.split == "sealed" else Path("/tmp/ms6_dev"))
    if args.timing_only:
        det_dir = args.det_dir if args.det_dir is not None else out_dir
        execute_timing_suite(args.split, out_dir=out_dir, det_dir=det_dir)
        return

    if args.with_timing:
        # Check clean Git custody ONCE up front, stage BOTH phases outside the repository so the
        # worktree stays strictly clean during both deterministic and timing execution, then export!
        head, is_clean = git_info()
        if args.split == "sealed" and not is_clean:
            raise RuntimeError("Refusing sealed confirmatory run (+ timing) on a dirty Git worktree!")
        with tempfile.TemporaryDirectory(prefix="ms6_stage_") as tmp:
            stage_dir = Path(tmp)
            execute_deterministic_suite(args.split, workers=args.workers, out_dir=stage_dir, override_git=(head, is_clean))
            execute_timing_suite(args.split, out_dir=stage_dir, det_dir=stage_dir, override_git=(head, is_clean))
            out_dir.mkdir(parents=True, exist_ok=True)
            for fname in DET_ARCHIVE_FILES + TIMING_ARCHIVE_FILES:
                shutil.copy2(stage_dir / fname, out_dir / fname)
        print(f"[MS-6 EXPORTED] {len(DET_ARCHIVE_FILES) + len(TIMING_ARCHIVE_FILES)} archive receipts -> {out_dir}")
        return

    execute_deterministic_suite(args.split, workers=args.workers, out_dir=out_dir)


if __name__ == "__main__":
    main()
