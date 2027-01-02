"""Confirmatory & Smoke Driver for Experiment R-J24:
Compact Logarithmic Prime-Base Lattice Factoring on Living Foundation.CLR.

Writes immutable receipts to results/geometry_of_number/prime_lattice_factoring/ (or --out-dir):
  - per_world.jsonl
  - summary.json
  - receipts.sha256

Supports:
  --smoke   : Fast 6-world disjoint smoke check (1 world per arm, seeds 9_240_000+)
  --confirm : Full 32-world held-out confirmatory suite (requires clean Git HEAD unless --allow-dirty)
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

from lattice_core import (
    KSTAR_5,
    build_ridge_starts,
    check_continuous_lyapunov_micro,
    eval_exponent_vector,
    exact_schnorr_lll,
    extract_factor_gf2,
    first_k_primes,
    integrate_living_lattice,
    is_prime_exact_64,
    make_balanced_semiprime,
    run_raw_zero_lll_control,
    verify_smooth_relation_exact,
)
from score import score_rows

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
PROOF_DIR = REPO_ROOT / "experiments" / "geometry_of_number" / "prime_lattice_factoring_proof"

PRE_RUN_BUNDLE_FILES = (
    "experiments/geometry_of_number/prime_lattice_factoring/PROTOCOL.md",
    "experiments/geometry_of_number/prime_lattice_factoring/lattice_core.py",
    "experiments/geometry_of_number/prime_lattice_factoring/run.py",
    "experiments/geometry_of_number/prime_lattice_factoring/score.py",
    "experiments/geometry_of_number/prime_lattice_factoring/test_prime_lattice_factoring.py",
    "experiments/geometry_of_number/prime_lattice_factoring_proof/PrimeLatticeFactoring.lean",
    "experiments/geometry_of_number/prime_lattice_factoring_proof/check.py",
    "experiments/geometry_of_number/prime_lattice_factoring_proof/receipt.json",
    "experiments/geometry_of_number/prime_lattice_factoring_proof/README.md",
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
    # Ignore pre-existing out-of-scope UNTRACKED directories only (never ignore tracked diffs!)
    tracked_dirty = []
    for line in porcelain.splitlines():
        if not line.strip():
            continue
        path_part = line[3:].strip()
        if line.startswith("?? ") and (
            path_part.startswith("experiments/multiscale_living_coupling/")
            or path_part.startswith("experiments/geometry_of_number/dynamic_so_uncloaking/smoke_results/")
        ):
            continue
        tracked_dirty.append(line)
    return head, len(tracked_dirty) == 0


def build_world_specs(mode: str) -> list[dict]:
    if mode == "confirm":
        arms = [
            ("factoring_20b", 20, 22, 10**4, 16, 128, 10, 2_400_100),
            ("factoring_24b", 24, 26, 10**5, 28, 128, 6, 2_400_200),
            ("wall_28b", 28, 30, 10**6, 4, 128, 4, 2_400_300),
            ("wall_32b", 32, 34, 10**7, 4, 128, 4, 2_400_400),
            ("wall_36b", 36, 40, 10**8, 4, 128, 4, 2_400_500),
            ("wall_44b", 44, 48, 10**10, 4, 128, 4, 2_400_600),
        ]
    else:
        arms = [
            ("factoring_20b", 20, 22, 10**4, 16, 128, 1, 9_240_100),
            ("factoring_24b", 24, 26, 10**5, 28, 128, 1, 9_240_200),
            ("wall_28b", 28, 30, 10**6, 4, 128, 1, 9_240_300),
            ("wall_32b", 32, 34, 10**7, 4, 128, 1, 9_240_400),
            ("wall_36b", 36, 40, 10**8, 4, 128, 1, 9_240_500),
            ("wall_44b", 44, 48, 10**10, 4, 128, 1, 9_240_600),
        ]
    specs: list[dict] = []
    world_idx = 0
    for arm, bits, k, C_scale, n_bases, B_per, count, seed_base in arms:
        for i in range(count):
            specs.append(
                {
                    "world_id": f"{arm}_w{i:02d}",
                    "world_index": world_idx,
                    "arm": arm,
                    "bits": bits,
                    "k": k,
                    "C_scale": C_scale,
                    "n_bases": n_bases,
                    "B_per_base": B_per,
                    "seed": seed_base + i,
                }
            )
            world_idx += 1
    return specs


def run_single_world(spec: dict) -> dict:
    t_world = time.perf_counter()
    bits = int(spec["bits"])
    k = int(spec["k"])
    C_scale = int(spec["C_scale"])
    n_bases = int(spec["n_bases"])
    B_per = int(spec["B_per_base"])
    seed = int(spec["seed"])
    arm = str(spec["arm"])

    primes = first_k_primes(k)
    M, p_true, q_true = make_balanced_semiprime(bits, seed, primes[-1])
    log_p = np.log(np.array(primes, dtype=np.float64))
    log_M = math.log(M)

    inv_primality = (
        is_prime_exact_64(p_true)
        and is_prime_exact_64(q_true)
        and p_true < q_true
        and p_true * q_true == M
        and p_true > primes[-1]
    )

    rng = np.random.default_rng(np.random.SeedSequence([seed, 2024]))
    method_names = ["babai_same_bases", "local_round", "frozen_K", "living_no_reset", "living_reset"]
    if arm == "factoring_20b":
        method_names.append("raw_living_reset")

    acc = {
        m: {
            "rels": [],
            "seen_smooth": set(),
            "seen_raw": set(),
            "uniq_e": set(),
            "log_ws": [],
            "clashes": [],
            "l1s": [],
            "k_pre_mins": [],
            "frac_softs": [],
            "dists": [],
            "time_s": 0.0,
        }
        for m in method_names
    }

    exact_rels_ok = True
    unimodular_all_ok = True
    lyapunov_diag = None

    def record_batch(m: str, e_batch: np.ndarray):
        nonlocal exact_rels_ok
        d = acc[m]
        for row in e_batch:
            tup = tuple(int(v) for v in row)
            if tup in d["seen_raw"]:
                continue
            d["seen_raw"].add(tup)
            ev = eval_exponent_vector(row, primes, M)
            if ev is None:
                continue
            d["uniq_e"].add(tup)
            d["log_ws"].append(ev["log_w"])
            d["clashes"].append(ev["log_clash"])
            d["l1s"].append(ev["l1"])
            if ev["smooth"] and ev["e"] not in d["seen_smooth"]:
                if not verify_smooth_relation_exact(ev, primes, M):
                    exact_rels_ok = False
                d["seen_smooth"].add(ev["e"])
                d["rels"].append(ev)

    for b_idx in range(n_bases):
        t0 = time.perf_counter()
        lll_out = exact_schnorr_lll(primes, M, C_scale, rng, verify_unimodular=True)
        acc["babai_same_bases"]["time_s"] += time.perf_counter() - t0
        if not lll_out["unimodular_ok"]:
            unimodular_all_ok = False

        U = lll_out["U"]
        eff_log = lll_out["eff_log"]
        z_ls = lll_out["z_ls"]
        c_babai = lll_out["c_babai"]
        e_babai = lll_out["e_babai"]
        delta_anc = lll_out["delta_anc"]

        record_batch("babai_same_bases", e_babai[None, :])

        U_f = U.astype(np.float64)
        G_raw_u = (U_f * log_p[None, :]) @ U_f.T
        scale_g = max(float(np.mean(np.diag(G_raw_u))), 1e-12)
        G_w = G_raw_u / scale_g
        # Exact cancellation-free norm anchor gradient using small integer e_babai (NOT 1e11 c_babai!)
        Gc_exact = (U_f * (log_p / scale_g)[None, :]) @ e_babai.astype(np.float64)

        z0 = build_ridge_starts(z_ls, c_babai, B_per, rng)

        if b_idx == 0:
            # Verify Lean Thm 4b continuous Lyapunov ascent on slot 1 (a genuine ridge-kicked start)
            lyapunov_diag = check_continuous_lyapunov_micro(
                eff_log, U_f, log_p, G_w, Gc_exact, scale_g, e_babai, z0[1], c_babai, delta_anc
            )

        t0 = time.perf_counter()
        z_lr = np.rint(z0).astype(np.int64)
        acc["local_round"]["time_s"] += time.perf_counter() - t0
        record_batch("local_round", z_lr @ U)

        for m, liv, rst in (
            ("frozen_K", False, False),
            ("living_no_reset", True, False),
            ("living_reset", True, True),
        ):
            t0 = time.perf_counter()
            z_out, diag = integrate_living_lattice(
                eff_log, G_w, Gc_exact, z0, c_babai, delta_anc, living=liv, reset_pulse=rst
            )
            acc[m]["time_s"] += time.perf_counter() - t0
            acc[m]["k_pre_mins"].append(diag["k_pre_min"])
            acc[m]["frac_softs"].append(diag["frac_soft"])
            acc[m]["dists"].append(diag["dist_to_Z"])
            record_batch(m, z_out @ U)

    if arm == "factoring_20b":
        # Matched total trajectory budget B_total = n_bases * B_per in unreduced raw R^k
        t0 = time.perf_counter()
        e_raw, raw_diag = run_raw_zero_lll_control(log_p, log_M, n_bases * B_per, rng)
        acc["raw_living_reset"]["time_s"] += time.perf_counter() - t0
        acc["raw_living_reset"]["k_pre_mins"].append(raw_diag["k_pre_min"])
        acc["raw_living_reset"]["frac_softs"].append(raw_diag["frac_soft"])
        acc["raw_living_reset"]["dists"].append(raw_diag["dist_to_Z"])
        record_batch("raw_living_reset", e_raw)

    methods_out = {}
    for m in method_names:
        d = acc[m]
        fac = extract_factor_gf2(d["rels"], primes, M)
        if fac is not None:
            if not (1 < fac < M and M % fac == 0):
                exact_rels_ok = False
        n_u = len(d["uniq_e"])
        n_sm = len(d["rels"])
        methods_out[m] = {
            "factored": fac is not None,
            "factor_found": int(fac) if fac is not None else None,
            "smooth_count": int(n_sm),
            "unique_e": int(n_u),
            "smooth_yield": float(n_sm / max(n_u, 1)),
            "med_log2w": float(np.median(d["log_ws"])) if d["log_ws"] else float(bits),
            "min_log2w": float(np.min(d["log_ws"])) if d["log_ws"] else float(bits),
            "med_clash": float(np.median(d["clashes"])) if d["clashes"] else 1.0,
            "min_clash": float(np.min(d["clashes"])) if d["clashes"] else 1.0,
            "med_l1": float(np.median(d["l1s"])) if d["l1s"] else 0.0,
            "k_pre_min": float(np.min(d["k_pre_mins"])) if d["k_pre_mins"] else None,
            "frac_soft": float(np.mean(d["frac_softs"])) if d["frac_softs"] else None,
            "dist_to_Z": float(np.mean(d["dists"])) if d["dists"] else None,
            "time_s": float(d["time_s"]),
        }

    return {
        "world_id": spec["world_id"],
        "world_index": spec["world_index"],
        "arm": arm,
        "bits": bits,
        "k": k,
        "p_max": primes[-1],
        "C_scale": C_scale,
        "n_bases": n_bases,
        "B_per_base": B_per,
        "seed": seed,
        "M": int(M),
        "p_true": int(p_true),
        "q_true": int(q_true),
        "wall_time_s": float(time.perf_counter() - t_world),
        "lyapunov_micro": lyapunov_diag,
        "invariants": {
            "primality_and_base_separation": bool(inv_primality),
            "unimodular_basis_exact": bool(unimodular_all_ok),
            "exact_factor_and_smooth_relations": bool(exact_rels_ok),
            "continuous_capital_lyapunov": bool(lyapunov_diag is not None and lyapunov_diag["passed"]),
        },
        "methods": methods_out,
    }


def write_receipts_sha256(out_dir: Path, files: list[str]) -> str:
    lines = []
    for name in sorted(files):
        digest = sha256_file(out_dir / name)
        lines.append(f"{digest}  {name}")
    content = "\n".join(lines) + "\n"
    rec_path = out_dir / "receipts.sha256"
    rec_path.write_text(content, encoding="utf-8")
    return sha256_file(rec_path)


def main():
    parser = argparse.ArgumentParser(description="Run Experiment R-J24 (Compact Prime-Base Lattice Factoring)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--confirm", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    mode = "confirm" if args.confirm else "smoke"
    head_sha, is_clean = git_status_check()
    if mode == "confirm" and (not is_clean) and (not args.allow_dirty):
        sys.stderr.write("ERROR: --confirm requires a clean Git HEAD (commit locked bundle first, or pass --allow-dirty for DEV).\n")
        sys.exit(2)

    bundle_sha, bundle_files = compute_pre_run_bundle_sha256()

    if args.out_dir is not None:
        out_dir = args.out_dir.resolve()
    elif mode == "confirm":
        out_dir = REPO_ROOT / "results" / "geometry_of_number" / "prime_lattice_factoring"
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
            ml = row["methods"]["living_reset"]
            mf = row["methods"]["frozen_K"]
            mb = row["methods"]["babai_same_bases"]
            print(
                f"[{row['world_index']+1:>2}/{len(specs)}] {row['world_id']:<18} M={row['M']} "
                f"| fac(liv/frz/bab)={int(ml['factored'])}/{int(mf['factored'])}/{int(mb['factored'])} "
                f"| smooth(liv/frz)={ml['smooth_count']}/{mf['smooth_count']} "
                f"| yld={100*ml['smooth_yield']:.2f}%/{100*mf['smooth_yield']:.2f}% "
                f"| log2w={ml['med_log2w']:.2f}/{mf['med_log2w']:.2f} "
                f"| distZ={ml['dist_to_Z']:.4f}/{row['methods']['living_no_reset']['dist_to_Z']:.4f} "
                f"| {row['wall_time_s']:.1f}s",
                flush=True,
            )

    summary = score_rows(rows, mode=mode, git_clean=is_clean, bundle_sha=bundle_sha)
    summary["provenance"] = {
        "experiment": "R-J24",
        "git_head": head_sha,
        "git_clean": bool(is_clean),
        "pre_run_bundle_sha256": bundle_sha,
        "pre_run_bundle_files": bundle_files,
        "kstar_r5": float(KSTAR_5),
        "total_wall_time_s": float(time.perf_counter() - t_all),
        "python_optimize_flag": int(sys.flags.optimize),
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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
