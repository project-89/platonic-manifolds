"""Confirmatory & Smoke Driver for Experiment R-J26:
Compact O(log M) Nonlinear Living Gauge Fold vs. the Nonlocal CRT Screening Wall.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

from crt_fold_core import (
    KSTAR_5,
    L_PROBES,
    N_STEPS_DEFAULT,
    READOUT_NOISE_SIGMA,
    auroc_binary,
    blind_search_vs_random_collisions,
    build_gauge_twists,
    check_continuous_lyapunov_micro,
    is_prime_exact_64,
    run_living_gauge_fold,
    sample_distinct_nbit_semiprimes,
    sample_exact_6x6_crt_grid,
    verify_coset_orthogonality_exact,
    verify_crt_grid_exact,
    verify_iterquad_decoupling_and_floyd_factor,
)
from score import score_rows

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]

PRE_RUN_BUNDLE_FILES = (
    "experiments/geometry_of_number/crt_gauge_fold/PROTOCOL.md",
    "experiments/geometry_of_number/crt_gauge_fold/crt_fold_core.py",
    "experiments/geometry_of_number/crt_gauge_fold/run.py",
    "experiments/geometry_of_number/crt_gauge_fold/score.py",
    "experiments/geometry_of_number/crt_gauge_fold/test_crt_gauge_fold.py",
    "experiments/geometry_of_number/crt_gauge_fold_proof/CrtGaugeFold.lean",
    "experiments/geometry_of_number/crt_gauge_fold_proof/check.py",
    "experiments/geometry_of_number/crt_gauge_fold_proof/receipt.json",
    "experiments/geometry_of_number/crt_gauge_fold_proof/README.md",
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


def build_world_specs(mode: str) -> list[dict]:
    if mode == "confirm":
        arms = [
            ("crt_16b", 8, 6, 2_600_100),
            ("crt_20b", 10, 6, 2_600_200),
            ("crt_24b", 12, 6, 2_600_300),
            ("crt_28b", 14, 6, 2_600_400),
            ("crt_32b", 16, 4, 2_600_500),
            ("crt_36b", 18, 4, 2_600_600),
        ]
    else:
        arms = [
            ("crt_16b", 8, 1, 9_260_100),
            ("crt_20b", 10, 1, 9_260_200),
            ("crt_24b", 12, 1, 9_260_300),
            ("crt_28b", 14, 1, 9_260_400),
            ("crt_32b", 16, 1, 9_260_500),
            ("crt_36b", 18, 1, 9_260_600),
        ]
    specs: list[dict] = []
    widx = 0
    for arm, n, count, seed_base in arms:
        sampled = sample_distinct_nbit_semiprimes(n, count, seed_base)
        for i, (seed, M, p_true, q_true) in enumerate(sampled):
            specs.append(
                {
                    "world_id": f"{arm}_w{i:02d}",
                    "world_index": widx,
                    "arm": arm,
                    "bits": 2 * n,
                    "n": n,
                    "L": L_PROBES,
                    "n_steps": N_STEPS_DEFAULT,
                    "seed": seed,
                    "M": M,
                    "p_true": p_true,
                    "q_true": q_true,
                }
            )
            widx += 1
    return specs


def _summarize_edge_weights(
    K: np.ndarray,
    intra: np.ndarray,
    xs: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
    M: int,
    target_factor: int,
    *,
    noisy_eps: np.ndarray | None = None,
) -> dict:
    k_in = float(np.mean(K[intra == 1]))
    k_out = float(np.mean(K[intra == 0]))
    ratio = float(k_in / max(k_out, 1e-12))
    au = auroc_binary(K, intra)
    top_e = int(np.argmax(K))
    top_d = math.gcd(abs(int(xs[ii[top_e]]) - int(xs[jj[top_e]])), M)
    out = {
        "k_intra_mean": k_in,
        "k_inter_mean": k_out,
        "ratio_intra_inter": ratio,
        "auroc": au,
        "top_edge_gcd": int(top_d),
        "recovered_target_factor": bool(top_d == target_factor),
    }
    if noisy_eps is not None:
        K_noisy = K + noisy_eps
        top_n = int(np.argmax(K_noisy))
        top_dn = math.gcd(abs(int(xs[ii[top_n]]) - int(xs[jj[top_n]])), M)
        out["noisy_auroc"] = auroc_binary(K_noisy, intra)
        out["noisy_top_gcd"] = int(top_dn)
        out["noisy_recovered_target_factor"] = bool(top_dn == target_factor)
    return out


def run_single_world(spec: dict) -> dict:
    t0 = time.perf_counter()
    n = int(spec["n"])
    M = int(spec["M"])
    p_true = int(spec["p_true"])
    q_true = int(spec["q_true"])
    seed = int(spec["seed"])
    n_steps = int(spec["n_steps"])

    lo = (1 << (n - 1)) + 1
    hi = (1 << n) - 1
    xs, row_p, col_q = sample_exact_6x6_crt_grid(p_true, q_true, seed)
    grid_ok = verify_crt_grid_exact(xs, row_p, col_q, p_true, q_true)
    inv_prime = (
        is_prime_exact_64(p_true)
        and is_prime_exact_64(q_true)
        and lo <= p_true < q_true <= hi
        and p_true * q_true == M
        and grid_ok
    )

    ii, jj, a_ora_p = build_gauge_twists(xs, M, [q_true, 2 * q_true, 3 * q_true])
    _, _, a_ora_q = build_gauge_twists(xs, M, [p_true, 2 * p_true, 3 * p_true])
    _, _, a_b8 = build_gauge_twists(xs, M, list(range(1, 9)))
    _, _, a_b32 = build_gauge_twists(xs, M, list(range(1, 33)))
    _, _, a_qnl = build_gauge_twists(xs, M, list(range(1, 17)), quad_iter=2, quad_c=3)

    intra_p = (row_p[ii] == row_p[jj]).astype(np.int64)
    intra_q = (col_q[ii] == col_q[jj]).astype(np.int64)

    rng = np.random.default_rng(np.random.SeedSequence([seed, 2603]))
    th0 = rng.uniform(-0.25, 0.25, size=L_PROBES)
    noisy_eps_ep2 = rng.normal(0.0, READOUT_NOISE_SIGMA, size=len(ii))

    # Separate exact unclipped zero-noise Lyapunov micro-verification (Lean Thm 4a)
    lyap = check_continuous_lyapunov_micro(L_PROBES, ii, jj, a_ora_p, th0)

    # Exact coset-orthogonality numerical verification (Lean Thms 2 & 5)
    coset_orth = verify_coset_orthogonality_exact(p_true, q_true, seed)

    # Epoch 1: Oracle p-fold (Living vs Frozen) & 3 Blind Living Folds
    th_ep1, K_ora_p = run_living_gauge_fold(L_PROBES, ii, jj, a_ora_p, living=True, n_steps=n_steps, theta_init=th0)
    _, K_frz_p = run_living_gauge_fold(L_PROBES, ii, jj, a_ora_p, living=False, n_steps=n_steps, theta_init=th0)
    _, K_b8 = run_living_gauge_fold(L_PROBES, ii, jj, a_b8, living=True, n_steps=n_steps, theta_init=th0)
    _, K_b32 = run_living_gauge_fold(L_PROBES, ii, jj, a_b32, living=True, n_steps=n_steps, theta_init=th0)
    _, K_qnl = run_living_gauge_fold(L_PROBES, ii, jj, a_qnl, living=True, n_steps=n_steps, theta_init=th0)

    # Epoch 2: Non-stationary factor switch (p -> q) on identical 36 probes & th_ep1
    _, K_ep2_no = run_living_gauge_fold(L_PROBES, ii, jj, a_ora_q, living=True, n_steps=n_steps, theta_init=th_ep1, K_init=K_ora_p)
    _, K_ep2_rst = run_living_gauge_fold(L_PROBES, ii, jj, a_ora_q, living=True, n_steps=n_steps, theta_init=th_ep1, K_init=None)

    # Blind search vs uniform random collision test on 16b & 20b worlds
    blind_search = None
    if spec["bits"] <= 20:
        blind_search = blind_search_vs_random_collisions(M, p_true, seed, n_trials=512)

    # Exact iterQuad CRT decoupling, invariant p-seam lock & Floyd gcd birthday scaling (Lean Thms 1 & 3)
    floyd = verify_iterquad_decoupling_and_floyd_factor(M, p_true, q_true, seed, n_starts=32)

    m_ora_p = _summarize_edge_weights(K_ora_p, intra_p, xs, ii, jj, M, p_true)
    m_frz_p = _summarize_edge_weights(K_frz_p, intra_p, xs, ii, jj, M, p_true)
    m_ep2_no = _summarize_edge_weights(K_ep2_no, intra_q, xs, ii, jj, M, q_true, noisy_eps=noisy_eps_ep2)
    m_ep2_rst = _summarize_edge_weights(K_ep2_rst, intra_q, xs, ii, jj, M, q_true, noisy_eps=noisy_eps_ep2)
    m_b8 = _summarize_edge_weights(K_b8, intra_p, xs, ii, jj, M, p_true)
    m_b32 = _summarize_edge_weights(K_b32, intra_p, xs, ii, jj, M, p_true)
    m_qnl = _summarize_edge_weights(K_qnl, intra_p, xs, ii, jj, M, p_true)

    # Verify every nontrivial factor reported divides M exactly
    factors_valid = floyd["decoupling_ok"] and floyd["seam_lock_20step_ok"]
    for d_cand in (m_ora_p["top_edge_gcd"], m_ep2_rst["top_edge_gcd"], floyd["factor_sample"]):
        if d_cand is not None and d_cand > 1:
            if not (1 < int(d_cand) < M and M % int(d_cand) == 0):
                factors_valid = False

    return {
        "world_id": spec["world_id"],
        "world_index": spec["world_index"],
        "arm": spec["arm"],
        "bits": spec["bits"],
        "n": n,
        "L": L_PROBES,
        "n_steps": n_steps,
        "seed": seed,
        "M": M,
        "p_true": p_true,
        "q_true": q_true,
        "wall_time_s": float(time.perf_counter() - t0),
        "lyapunov_micro": lyap,
        "coset_orthogonality": coset_orth,
        "blind_search": blind_search,
        "floyd_iterquad": floyd,
        "invariants": {
            "primality_distinct_and_crt_grid": bool(inv_prime),
            "exact_factors_and_seam_lock": bool(factors_valid),
            "exact_coset_orthogonality": bool(coset_orth["passed"]),
            "continuous_capital_lyapunov": bool(lyap["passed"]),
        },
        "methods": {
            "oracle_living_p": m_ora_p,
            "oracle_frozen_p": m_frz_p,
            "switch_no_reset_q": m_ep2_no,
            "switch_reset_q": m_ep2_rst,
            "blind_B8": m_b8,
            "blind_B32": m_b32,
            "blind_quad_nl": m_qnl,
        },
    }


def write_receipts_sha256(out_dir: Path, files: list[str]) -> str:
    lines = [f"{sha256_file(out_dir / name)}  {name}" for name in sorted(files)]
    rec_path = out_dir / "receipts.sha256"
    rec_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha256_file(rec_path)


def main():
    parser = argparse.ArgumentParser(description="Run Experiment R-J26 (Nonlinear Living CRT Gauge Fold)")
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

    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
    elif mode == "confirm":
        out_dir = REPO_ROOT / "results" / "geometry_of_number" / "crt_gauge_fold"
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
            mo = row["methods"]["oracle_living_p"]
            mno = row["methods"]["switch_no_reset_q"]
            mr = row["methods"]["switch_reset_q"]
            mb = row["methods"]["blind_B32"]
            fl = row["floyd_iterquad"]
            print(
                f"[{row['world_index']+1:>2}/{len(specs)}] {row['world_id']:<12} M={row['M']:<12d} "
                f"| ora: rat={mo['ratio_intra_inter']:9.0f}x AU={mo['auroc']:.3f} "
                f"| sw_q(no/rst) nAU={mno['noisy_auroc']:.3f}/{mr['noisy_auroc']:.3f} "
                f"| b32 AU={mb['auroc']:.3f} | rho={fl['median_steps']:6.1f} | {row['wall_time_s']:.2f}s",
                flush=True,
            )

    summary = score_rows(rows, mode=mode, git_clean=is_clean, bundle_sha=bundle_sha)
    summary["provenance"] = {
        "experiment": "R-J26",
        "git_head": head_sha,
        "git_clean": bool(is_clean),
        "pre_run_bundle_sha256": bundle_sha,
        "pre_run_bundle_files": bundle_files,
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
        f"worlds={summary['worlds']} | wall={summary['provenance']['total_wall_time_s']:.2f}s"
    )
    if summary["overall"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
