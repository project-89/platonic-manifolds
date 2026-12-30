"""Deterministic production driver & bit-exact replay verifier for Experiment MS-3."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple
import zipfile
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.recursive_multilevel_handoff import physics, score, worlds

EXP_DIR = Path(__file__).resolve().parent
PROOF_DIR = EXP_DIR.parent / "recursive_multilevel_handoff_proof"
DEFAULT_SEALED_OUT = REPO_ROOT / "results" / "multiscale_living_coupling" / "recursive_multilevel_handoff"
DEFAULT_DEV_OUT = Path(tempfile.gettempdir()) / "ms3_dev_smoke"

LOCKED_BUNDLE_RELPATHS: Tuple[str, ...] = (
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff/__init__.py",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff/PROTOCOL.md",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff/REPLAY.md",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff/bench_wallclock.py",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff/physics.py",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff/run.py",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff/score.py",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff/test_recursive_multilevel_handoff.py",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff/worlds.py",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff_proof/README.md",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff_proof/RecursiveMultilevelHandoff.lean",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff_proof/check.py",
    "experiments/multiscale_living_coupling/recursive_multilevel_handoff_proof/receipt.json",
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
    """Write deterministic uncompressed .npz with fixed ZIP timestamp and sorted keys."""
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            arr = np.asarray(arrays[key], dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite value in array {key}")
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zf.writestr(zi, buf.getvalue())


def _run_one_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    g = str(world["gate"])
    if g == "gate1_ode":
        return physics.run_gate1_ode_world(world), {}
    if g == "gate2_recursive_3lvl":
        return physics.run_gate2_world(world)
    if g == "gate3_heterogeneous_media":
        return physics.run_gate3_world(world)
    if g == "gate4_scale_and_speedup":
        return physics.run_gate4_world(world)
    raise ValueError(f"Unknown gate: {g}")


def _run_suite(
    split: str,
    out_dir: Path,
    workers: int,
    override_git_head: str | None = None,
    override_git_clean: bool | None = None,
) -> Dict[str, Any]:
    disj = worlds.verify_split_disjointness()
    bundle_sha, bundle_files = compute_pre_run_bundle_sha256()
    head, clean = git_info()
    if split == "sealed" and override_git_head is None and not clean:
        raise RuntimeError("Refusing to run SEALED_CONFIRM from a dirty Git working tree! Commit clean PIN first.")
    if override_git_head is not None:
        head = override_git_head
    if override_git_clean is not None:
        clean = override_git_clean

    all_w = worlds.build_all_worlds(split)
    flat_worlds: List[Dict[str, Any]] = (
        all_w["gate1_ode"]
        + all_w["gate2_recursive_3lvl"]
        + all_w["gate3_heterogeneous_media"]
        + all_w["gate4_scale_and_speedup"]
    )

    t0 = time.perf_counter()
    spot = physics.run_gate1_spot_panel()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_one_world, flat_worlds))
    else:
        results = [_run_one_world(w) for w in flat_worlds]
    wall_s = time.perf_counter() - t0

    records: List[Dict[str, Any]] = []
    all_arrays: Dict[str, np.ndarray] = {}
    for rec, arrs in results:
        records.append(rec)
        for k, v in arrs.items():
            if k in all_arrays:
                raise RuntimeError(f"Duplicate array key: {k}")
            all_arrays[k] = v

    ev = score.evaluate_suite(spot, records)
    summary: Dict[str, Any] = {
        "experiment": "MS-3",
        "slug": "recursive_multilevel_handoff",
        "split": split,
        "evidence_tier": "PRELIMINARY / EXPLORATORY (pre-audit)",
        "formal_companion_tier": "PROVEN (Lean 4)",
        "git_head_at_run": head,
        "git_clean_at_run": bool(clean),
        "pre_run_bundle_sha256": bundle_sha,
        "bundle_files_sha256": bundle_files,
        "split_disjointness": disj,
        "counts": {
            "spot_panels": 1,
            "gate1_ode_worlds": len(all_w["gate1_ode"]),
            "gate2_worlds": len(all_w["gate2_recursive_3lvl"]),
            "gate3_worlds": len(all_w["gate3_heterogeneous_media"]),
            "gate4_worlds": len(all_w["gate4_scale_and_speedup"]),
            "total_world_records": len(records),
            "total_evaluations": len(records) + 1,
            "npz_array_count": len(all_arrays),
        },
        **ev,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "per_world.jsonl"
    npz_path = out_dir / "raw_arrays.npz"
    summary_path = out_dir / "summary.json"
    receipts_path = out_dir / "receipts.sha256"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
    _write_deterministic_npz(npz_path, all_arrays)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    lines = [
        f"{sha256_file(jsonl_path)}  per_world.jsonl",
        f"{sha256_file(npz_path)}  raw_arrays.npz",
        f"{sha256_file(summary_path)}  summary.json",
    ]
    receipts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"[MS-3 {split.upper()}] verdict={summary['verdict']} "
        f"gates={summary['gates_passed']}/{summary['gates_total']} "
        f"checks={summary['checks_passed']}/{summary['checks_total']} "
        f"wall={wall_s:.2f}s arrays={len(all_arrays)} bundle={bundle_sha[:12]}..."
    )
    return summary


def replay_check(archive_dir: Path, workers: int) -> None:
    """Bit-exact deterministic replay check against immutable archived receipts."""
    archived_summary = json.loads((archive_dir / "summary.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="ms3_replay_") as tmp:
        tmp_dir = Path(tmp)
        _run_suite(
            split="sealed",
            out_dir=tmp_dir,
            workers=workers,
            override_git_head=archived_summary["git_head_at_run"],
            override_git_clean=bool(archived_summary["git_clean_at_run"]),
        )
        files = ("per_world.jsonl", "raw_arrays.npz", "summary.json", "receipts.sha256")
        mismatches = []
        for fname in files:
            h_arch = sha256_file(archive_dir / fname)
            h_rep = sha256_file(tmp_dir / fname)
            if h_arch != h_rep:
                mismatches.append((fname, h_arch, h_rep))
        if mismatches:
            raise RuntimeError(f"BIT-EXACT REPLAY MISMATCH: {mismatches}")
    print("BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256)")


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment MS-3 deterministic driver & replay verifier.")
    p.add_argument("--split", choices=("dev", "sealed"), default="dev")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--print-bundle-sha", action="store_true")
    p.add_argument("--replay-check", action="store_true")
    args = p.parse_args()

    if args.print_bundle_sha:
        sha, _ = compute_pre_run_bundle_sha256()
        print(sha)
        return
    if args.replay_check:
        archive_dir = args.out if args.out is not None else DEFAULT_SEALED_OUT
        replay_check(archive_dir, args.workers)
        return
    out_dir = args.out if args.out is not None else (DEFAULT_SEALED_OUT if args.split == "sealed" else DEFAULT_DEV_OUT)
    _run_suite(args.split, out_dir, args.workers)


if __name__ == "__main__":
    main()
