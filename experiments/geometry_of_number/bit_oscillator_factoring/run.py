"""Confirmatory & Smoke Driver for Experiment R-J25:
Compact O(log M) Carry-Coupled Bit-Oscillator Multiplication on Living Foundation.CLR + R-J23 Reset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

from bit_osc_core import (
    KSTAR_5,
    check_continuous_lyapunov_micro,
    is_prime_exact_64,
    run_cpp_mode,
    run_discrete_sa_baseline,
    sample_distinct_nbit_semiprimes,
    simulate_python_reference,
    verify_exact_recursive_carries,
)
from score import score_rows

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]

PRE_RUN_BUNDLE_FILES = (
    "experiments/geometry_of_number/bit_oscillator_factoring/PROTOCOL.md",
    "experiments/geometry_of_number/bit_oscillator_factoring/bit_osc_kernel.cpp",
    "experiments/geometry_of_number/bit_oscillator_factoring/bit_osc_core.py",
    "experiments/geometry_of_number/bit_oscillator_factoring/run.py",
    "experiments/geometry_of_number/bit_oscillator_factoring/score.py",
    "experiments/geometry_of_number/bit_oscillator_factoring/test_bit_oscillator_factoring.py",
    "experiments/geometry_of_number/bit_oscillator_factoring_proof/BitOscillatorFactoring.lean",
    "experiments/geometry_of_number/bit_oscillator_factoring_proof/check.py",
    "experiments/geometry_of_number/bit_oscillator_factoring_proof/receipt.json",
    "experiments/geometry_of_number/bit_oscillator_factoring_proof/README.md",
)

MODES = (
    ("frozen_K", 0),
    ("living_no_reset", 1),
    ("living_reset", 2),
    ("living_mem_dual", 3),
    ("free_carry_abl", 4),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_pre_run_bundle_sha256() -> tuple[str, dict[str, str]]:
    file_hashes: dict[str, str] = {}
    h = hashlib.sha256()
    for rel in PRE_RUN_BUNDLE_FILES:
        p = REPO_ROOT / rel
        digest = sha256_file(p)
        file_hashes[rel] = digest
        h.update(f"{digest}  {rel}\n".encode("utf-8"))
    return h.hexdigest(), file_hashes


def git_status_check() -> tuple[str, bool]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True)
    tracked_dirty = []
    for line in porcelain.splitlines():
        if not line.strip():
            continue
        path_part = line[3:].strip()
        if line.startswith("?? ") and (
            path_part.startswith("experiments/multiscale_living_coupling/")
            or path_part.startswith("experiments/geometry_of_number/dynamic_so_uncloaking/smoke_results/")
            or path_part == "experiments/geometry_of_number/bit_oscillator_factoring/libbit_osc_kernel.so"
        ):
            continue
        tracked_dirty.append(line)
    return head, len(tracked_dirty) == 0


def verify_cpp_vs_python_parity() -> dict:
    """Exact micro-batch parity check between 4-thread compiled C++ kernel and pure-Python reference."""
    n = 5
    M = 17 * 23  # 391
    B = 64  # Exercises the multi-threaded (n_threads = 4) C++ path identically to --confirm
    rng = np.random.default_rng(np.random.SeedSequence([25_999, 1]))
    th_p0 = rng.uniform(0.15, np.pi - 0.15, size=(B, n))
    th_q0 = rng.uniform(0.15, np.pi - 0.15, size=(B, n))
    c0 = rng.uniform(0.0, float(n) * 0.4, size=(B, 2 * n - 1))
    max_kcol_diff = 0.0
    max_res_diff = 0.0
    solved_match = True
    for _, code in MODES:
        c_out = run_cpp_mode(M, n, th_p0, th_q0, c0, code, n_steps=50, reset_every=20, noise_seed=123456 + code)
        p_out = simulate_python_reference(M, n, th_p0, th_q0, c0, code, n_steps=50, reset_every=20, noise_seed=123456 + code)
        max_kcol_diff = max(max_kcol_diff, abs(c_out["kcol_end"] - p_out["kcol_end"]))
        max_res_diff = max(max_res_diff, abs(c_out["med_res_l1"] - p_out["med_res_l1"]))
        if c_out["n_solved"] != p_out["n_solved"]:
            solved_match = False
    return {
        "batch_size": B,
        "max_kcol_end_diff": float(max_kcol_diff),
        "max_med_res_diff": float(max_res_diff),
        "solved_count_match": bool(solved_match),
        "passed": bool(solved_match and max_kcol_diff <= 1e-12 and max_res_diff == 0.0),
    }


def build_world_specs(mode: str) -> list[dict]:
    if mode == "confirm":
        arms = [
            ("bit_10b", 5, 1400, 6, 512, 2_500_100),
            ("bit_12b", 6, 1600, 6, 512, 2_500_200),
            ("bit_14b", 7, 1800, 6, 512, 2_500_300),
            ("bit_16b", 8, 2000, 6, 1024, 2_500_400),
            ("bit_20b", 10, 2400, 4, 512, 2_500_500),
            ("bit_24b", 12, 2800, 4, 512, 2_500_600),
        ]
    else:
        arms = [
            ("bit_10b", 5, 1400, 1, 512, 9_250_100),
            ("bit_12b", 6, 1600, 1, 512, 9_250_200),
            ("bit_14b", 7, 1800, 1, 512, 9_250_300),
            ("bit_16b", 8, 2000, 1, 1024, 9_250_400),
            ("bit_20b", 10, 2400, 1, 512, 9_250_500),
            ("bit_24b", 12, 2800, 1, 512, 9_250_600),
        ]
    specs: list[dict] = []
    widx = 0
    for arm, n, n_steps, count, B, seed_base in arms:
        sampled = sample_distinct_nbit_semiprimes(n, count, seed_base)
        for i, (seed, M, p_true, q_true) in enumerate(sampled):
            specs.append(
                {
                    "world_id": f"{arm}_w{i:02d}",
                    "world_index": widx,
                    "arm": arm,
                    "bits": 2 * n,
                    "n": n,
                    "n_osc": 4 * n - 5,
                    "n_steps": n_steps,
                    "reset_every": n_steps // 5,
                    "B": B,
                    "seed": seed,
                    "M": M,
                    "p_true": p_true,
                    "q_true": q_true,
                }
            )
            widx += 1
    return specs


def run_single_world(spec: dict) -> dict:
    t0 = time.perf_counter()
    n = int(spec["n"])
    B = int(spec["B"])
    M = int(spec["M"])
    p_true = int(spec["p_true"])
    q_true = int(spec["q_true"])
    seed = int(spec["seed"])
    n_steps = int(spec["n_steps"])
    reset_every = int(spec["reset_every"])

    lo = (1 << (n - 1)) + 1
    hi = (1 << n) - 1
    inv_prime = (
        is_prime_exact_64(p_true)
        and is_prime_exact_64(q_true)
        and lo <= p_true < q_true <= hi
        and p_true * q_true == M
    )
    inv_carries = verify_exact_recursive_carries(p_true, q_true, n)

    rng = np.random.default_rng(np.random.SeedSequence([seed, 31]))
    th_p0 = rng.uniform(0.15, np.pi - 0.15, size=(B, n))
    th_q0 = rng.uniform(0.15, np.pi - 0.15, size=(B, n))
    c0 = rng.uniform(0.0, float(n) * 0.4, size=(B, 2 * n - 1))

    lyap = check_continuous_lyapunov_micro(M, n, th_p0[0], th_q0[0], c0[0])

    methods_out = {}
    factors_ok = inv_carries
    noise_seed = (seed * 7919) & 0xFFFFFFFFFFFFFFFF
    for name, code in MODES:
        t_m = time.perf_counter()
        out = run_cpp_mode(M, n, th_p0, th_q0, c0, code, n_steps=n_steps, reset_every=reset_every, noise_seed=noise_seed)
        out["time_s"] = float(time.perf_counter() - t_m)
        if out["factored"]:
            d = int(out["factor_found"])
            if not (1 < d < M and M % d == 0):
                factors_ok = False
        methods_out[name] = out

    t_sa = time.perf_counter()
    sa = run_discrete_sa_baseline(M, n, B, n_steps, seed, th_p0=th_p0, th_q0=th_q0)
    sa["time_s"] = float(time.perf_counter() - t_sa)
    if sa["factored"]:
        d = int(sa["factor_found"])
        if not (1 < d < M and M % d == 0):
            factors_ok = False
    methods_out["discrete_sa"] = sa

    return {
        "world_id": spec["world_id"],
        "world_index": spec["world_index"],
        "arm": spec["arm"],
        "bits": spec["bits"],
        "n": n,
        "n_osc": spec["n_osc"],
        "n_steps": n_steps,
        "reset_every": reset_every,
        "B": B,
        "seed": seed,
        "M": M,
        "p_true": p_true,
        "q_true": q_true,
        "wall_time_s": float(time.perf_counter() - t0),
        "lyapunov_micro": lyap,
        "invariants": {
            "primality_and_nbit": bool(inv_prime),
            "exact_factors_and_carries": bool(factors_ok),
            "continuous_capital_lyapunov": bool(lyap["passed"]),
        },
        "methods": methods_out,
    }


def write_receipts_sha256(out_dir: Path, files: list[str]) -> str:
    lines = [f"{sha256_file(out_dir / name)}  {name}" for name in sorted(files)]
    rec_path = out_dir / "receipts.sha256"
    rec_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha256_file(rec_path)


def main():
    parser = argparse.ArgumentParser(description="Run Experiment R-J25 (Carry-Coupled Bit-Oscillator Factoring)")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--confirm", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    mode = "confirm" if args.confirm else "smoke"
    head_sha, is_clean = git_status_check()
    if mode == "confirm" and (not is_clean) and (not args.allow_dirty):
        sys.stderr.write("ERROR: --confirm requires a clean Git HEAD.\n")
        sys.exit(2)

    bundle_sha, bundle_files = compute_pre_run_bundle_sha256()
    parity = verify_cpp_vs_python_parity()
    if not parity["passed"]:
        sys.stderr.write(f"ERROR: C++ vs Python parity check failed: {parity}\n")
        sys.exit(3)

    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
    elif mode == "confirm":
        out_dir = REPO_ROOT / "results" / "geometry_of_number" / "bit_oscillator_factoring"
    else:
        out_dir = EXP_DIR / "smoke_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = build_world_specs(mode)
    t_all = time.perf_counter()
    rows: list[dict] = []
    per_world_path = out_dir / "per_world.jsonl"
    with per_world_path.open("w", encoding="utf-8") as f:
        for spec in specs:
            row = run_single_world(spec)
            rows.append(row)
            f.write(json.dumps(row, sort_keys=True) + "\n")
            f.flush()
            m_frz = row["methods"]["frozen_K"]
            m_no = row["methods"]["living_no_reset"]
            m_rst = row["methods"]["living_reset"]
            m_mem = row["methods"]["living_mem_dual"]
            m_sa = row["methods"]["discrete_sa"]
            print(
                f"[{row['world_index']+1:>2}/{len(specs)}] {row['world_id']:<14} M={row['M']:<9} "
                f"| solve(frz/no/rst/mem/sa)={100*m_frz['solve_rate']:.2f}/{100*m_no['solve_rate']:.2f}/"
                f"{100*m_rst['solve_rate']:.2f}/{100*m_mem['solve_rate']:.2f}/{100*m_sa['solve_rate']:.1f}% "
                f"| |D|1(no/rst/mem/frz)={m_no['med_res_l1']:.0f}/{m_rst['med_res_l1']:.0f}/"
                f"{m_mem['med_res_l1']:.0f}/{m_frz['med_res_l1']:.0f} | {row['wall_time_s']:.1f}s",
                flush=True,
            )

    summary = score_rows(rows, mode=mode, git_clean=is_clean, bundle_sha=bundle_sha, cpp_parity_ok=parity["passed"])
    summary["provenance"] = {
        "experiment": "R-J25",
        "git_head": head_sha,
        "git_clean": bool(is_clean),
        "pre_run_bundle_sha256": bundle_sha,
        "pre_run_bundle_files": bundle_files,
        "cpp_vs_python_parity": parity,
        "kstar_r5": float(KSTAR_5),
        "total_wall_time_s": float(time.perf_counter() - t_all),
        "python_optimize_flag": int(sys.flags.optimize),
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_receipts_sha256(out_dir, ["per_world.jsonl", "summary.json"])

    print(
        f"\nOVERALL={summary['overall']} | gates={summary['gates_passed']}/{summary['gates_total']} | "
        f"checks={summary['checks_passed']}/{summary['checks_total']} | "
        f"invariants={summary['invariants_passed']}/{summary['invariants_total']} | "
        f"worlds={summary['worlds']} | wall={summary['provenance']['total_wall_time_s']:.1f}s"
    )
    if summary["overall"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
