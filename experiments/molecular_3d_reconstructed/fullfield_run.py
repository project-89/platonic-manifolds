"""M3D-19 Runner. Sealed single-lock execution, Part-A parity checks & reverse-order replay."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import numpy as np

from .adapter import HERE, RESULTS, ROOT, FormFactors, digest, require
from .fullfield_cohort import (DRAWS, FOLDS, build_2d_e7c_inputs, derive_b1_cohort,
                               derive_b2_cohort, load_b2_targets, load_cohort_cache,
                               save_cohort_cache, verify_conformer_audit_subset,
                               verify_inputs)
from .fullfield_summary import summarize_all
from .fullfield_transfer import (load_part_a_d1_blocks, trial_part_a, trial_part_b1,
                                 trial_part_b2)
from .fullfield_view import render
from .geometry_transfer import inputs as load_a_inputs
from .reciprocal_transfer import RIDGE_GRID

PLAN_COMMIT = "4cb8f3afa4a06a0656a0fcc4165ccb6f75422c92"

STUDY_FILES = (
    "experiments/molecular_3d_reconstructed/FULLFIELD_PROTOCOL.md",
    "experiments/molecular_3d_reconstructed/fullfield_inputs.sha256",
    "experiments/molecular_3d_reconstructed/lean/FullFieldLattice.lean",
    "experiments/molecular_3d_reconstructed/fullfield_cohort.py",
    "experiments/molecular_3d_reconstructed/fullfield_physics.py",
    "experiments/molecular_3d_reconstructed/fullfield_transfer.py",
    "experiments/molecular_3d_reconstructed/fullfield_summary.py",
    "experiments/molecular_3d_reconstructed/fullfield_run.py",
    "experiments/molecular_3d_reconstructed/fullfield_view.py",
    "experiments/molecular_3d_reconstructed/test_fullfield.py",
)

DEPENDENCY_FILES = (
    "zero_nn/coherence_capital.py",
    "zero_nn/nematic_lohe.py",
    "experiments/r3d_v1_molecular_resonance/protonation_engine_v1_1.py",
    "experiments/r3d_v1_molecular_resonance/r3d_v1_1_physics.py",
    "experiments/r3d_v1_molecular_resonance/r3d_v1_physics.py",
    "experiments/zero_nn_e7_frontier/build_e7_frozen_artifacts.py",
    "experiments/molecular_2d_alignment/align.py",
    "experiments/molecular_2d_alignment/language.py",
    "experiments/molecular_2d_geometry/representations.py",
    "experiments/molecular_2d_scaling/sweep.py",
    "experiments/molecular_2d_scaling/cohort.py",
    "experiments/molecular_2d_zeronn/views.py",
    "experiments/molecular_3d_reconstructed/adapter.py",
    "experiments/molecular_3d_reconstructed/coverage.py",
    "experiments/molecular_3d_reconstructed/geometry_summary.py",
    "experiments/molecular_3d_reconstructed/geometry_transfer.py",
    "experiments/molecular_3d_reconstructed/living3d_summary.py",
    "experiments/molecular_3d_reconstructed/living3d_transfer.py",
    "experiments/molecular_3d_reconstructed/reciprocal_physics.py",
    "experiments/molecular_3d_reconstructed/reciprocal_transfer.py",
    "experiments/molecular_3d_reconstructed/schur3d_physics.py",
)

INHERITED_MANIFESTS = (
    "inputs.sha256",
    "geometry_inputs.sha256",
    "living3d_inputs.sha256",
    "schur3d_inputs.sha256",
    "reciprocal_inputs.sha256",
    "fullfield_inputs.sha256",
)


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def verify_lock_and_custody(*, allow_dirty=False):
    """Enforce BLAS determinism, verify all 6 manifests recursively, and check Git custody."""
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1 for deterministic execution")

    # Verify M3D-19 manifest + all 5 inherited manifests recursively
    primary_digests = verify_inputs()
    all_inputs = {}
    for mname in INHERITED_MANIFESTS:
        for line in (HERE / mname).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split()
            actual = digest(ROOT / rel)
            require(actual == expected, f"Manifest {mname} SHA-256 mismatch for {rel}")
            all_inputs[rel] = actual

    tracked_check = sorted(set(STUDY_FILES) | set(DEPENDENCY_FILES) | set(all_inputs))
    head = _git("rev-parse", "HEAD")
    if not allow_dirty:
        _git("ls-files", "--error-unmatch", "--", *tracked_check)
        dirty = _git("status", "--porcelain", "--", *tracked_check)
        require(not dirty, f"Refusing confirmatory run on dirty study/dependency/input files:\n{dirty}")
        # Verify preregistration protocol & manifest unchanged since PLAN_COMMIT
        _git("diff", "--exit-code", PLAN_COMMIT, "HEAD", "--", *STUDY_FILES[:2])

    h = sha256()
    for rel in sorted(set(STUDY_FILES) | set(DEPENDENCY_FILES)):
        h.update(f"{digest(ROOT / rel)}  {rel}\n".encode("utf-8"))
    for rel in sorted(all_inputs):
        h.update(f"{all_inputs[rel]}  {rel}\n".encode("utf-8"))
    bundle_sha = h.hexdigest()

    return dict(
        git_head=head,
        plan_commit=PLAN_COMMIT,
        pre_run_bundle_sha256=bundle_sha,
        n_verified_inputs=len(all_inputs),
        n_verified_deps=len(DEPENDENCY_FILES),
        primary_inputs=primary_digests,
    )


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_part_a_data():
    meta, matrices, names, targets = load_a_inputs()
    d1_3d, d1_graph, nuisance = load_part_a_d1_blocks()
    return meta, matrices, names, targets, d1_3d, d1_graph, nuisance


def verify_part_a_split_parity(rec):
    """Exact per-split historical parity against archived M3D-17 & M3D-18 split receipts."""
    f, d = rec["fold"], rec["draw"]
    arch_17 = json.loads(gzip.decompress((RESULTS / f"schur3d01/f{f}d{d}.json.gz").read_bytes()))
    arch_18 = json.loads(gzip.decompress((RESULTS / f"reciprocal01/f{f}d{d}.json.gz").read_bytes()))

    m18_pairs = (
        ("sparse_live_2d", "live_2d"),
        ("sparse_fixed_2d", "fixed_2d"),
        ("sparse_autonomous", "autonomous"),
        ("sparse_autonomous_frozen_k", "autonomous_frozen_k"),
        *(("static_kridge_full_" + tag, "static_kridge_full_" + tag) for tag, _ in RIDGE_GRID),
        *(("static_kridge_b_" + tag, "static_kridge_b_" + tag) for tag, _ in RIDGE_GRID),
    )
    for new_arm, old_arm in m18_pairs:
        for pool in ("available", "fixed_labels"):
            require(rec["classes"][new_arm][pool] == arch_18["classes"][old_arm][pool],
                    f"Per-split M3D-18 class parity mismatch f{f}d{d} {new_arm}/{pool}")
        for tgt in ("qwen", "zeronn"):
            c_new = rec["scores"][new_arm][tgt]
            c_old = arch_18["scores"][old_arm][tgt]
            require(c_new["ahead"] == c_old["ahead"] and c_new["tied"] == c_old["tied"]
                    and c_new["swaps"] == c_old["swaps"],
                    f"Per-split M3D-18 score rank/swap mismatch f{f}d{d} {new_arm}/{tgt}")
            max_cos_diff = float(np.max(np.abs(np.asarray(c_new["cos"]) - np.asarray(c_old["cos"]))))
            require(max_cos_diff <= 1e-6,
                    f"Per-split M3D-18 cosine mismatch f{f}d{d} {new_arm}/{tgt}: {max_cos_diff}")

    for new_arm, old_arm in (("sparse_d1_3d", "schur_d1_3d"), ("sparse_d1_graph", "schur_d1_graph")):
        for pool in ("available", "fixed_labels"):
            require(rec["classes"][new_arm][pool] == arch_17["classes"][old_arm][pool],
                    f"Per-split M3D-17 class parity mismatch f{f}d{d} {new_arm}/{pool}")
        for tgt in ("qwen", "zeronn"):
            c_new = rec["scores"][new_arm][tgt]
            c_old = arch_17["scores"][old_arm][tgt]
            require(c_new["ahead"] == c_old["ahead"] and c_new["tied"] == c_old["tied"]
                    and c_new["swaps"] == c_old["swaps"],
                    f"Per-split M3D-17 score rank/swap mismatch f{f}d{d} {new_arm}/{tgt}")
            max_cos_diff = float(np.max(np.abs(np.asarray(c_new["cos"]) - np.asarray(c_old["cos"]))))
            require(max_cos_diff <= 1e-6,
                    f"Per-split M3D-17 cosine mismatch f{f}d{d} {new_arm}/{tgt}: {max_cos_diff}")


def verify_part_a_aggregate_parity(sum_a):
    """Exact aggregate historical parity against archived M3D-17 and M3D-18 summaries."""
    arch_17 = json.loads((RESULTS / "schur3d01/summary.json").read_bytes())
    arch_18 = json.loads((RESULTS / "reciprocal01/summary.json").read_bytes())

    checks = {}
    m18_pairs = (
        ("sparse_live_2d", "live_2d"),
        ("sparse_fixed_2d", "fixed_2d"),
        ("sparse_autonomous", "autonomous"),
        ("sparse_autonomous_frozen_k", "autonomous_frozen_k"),
        *(("static_kridge_full_" + tag, "static_kridge_full_" + tag) for tag, _ in RIDGE_GRID),
        *(("static_kridge_b_" + tag, "static_kridge_b_" + tag) for tag, _ in RIDGE_GRID),
    )
    for new_arm, old_arm in m18_pairs:
        err_r768 = abs(sum_a["classes"]["available"][new_arm]["mean"] - arch_18["classes"][old_arm]["available"])
        err_r128 = abs(sum_a["classes"]["fixed_labels"][new_arm]["mean"] - arch_18["classes"][old_arm]["fixed_labels"])
        err_q10 = abs(sum_a["retrieval"][new_arm]["qwen"]["top10"] - arch_18["scores"][old_arm]["qwen"]["top10"])
        err_stq = abs(sum_a["retrieval"][new_arm]["strict_qwen"]["top10"] - arch_18["scores"][old_arm]["qwen"]["strict_top10"])
        err_z10 = abs(sum_a["retrieval"][new_arm]["zeronn"]["top10"] - arch_18["scores"][old_arm]["zeronn"]["top10"])
        checks[f"m3d18_{new_arm}"] = dict(r768=err_r768, r128=err_r128, q10=err_q10, strict_q10=err_stq, z10=err_z10)
        require(max(err_r768, err_r128, err_q10, err_stq, err_z10) < 1e-12,
                f"M3D-18 aggregate parity failure on {new_arm}: {checks[f'm3d18_{new_arm}']}")

    for new_arm, old_arm in (("sparse_d1_3d", "schur_d1_3d"), ("sparse_d1_graph", "schur_d1_graph")):
        err_r768 = abs(sum_a["classes"]["available"][new_arm]["mean"] - arch_17["classes"][old_arm]["available"])
        err_r128 = abs(sum_a["classes"]["fixed_labels"][new_arm]["mean"] - arch_17["classes"][old_arm]["fixed_labels"])
        err_q10 = abs(sum_a["retrieval"][new_arm]["qwen"]["top10"] - arch_17["scores"][old_arm]["qwen"]["top10"])
        err_stq = abs(sum_a["retrieval"][new_arm]["strict_qwen"]["top10"] - arch_17["scores"][old_arm]["qwen"]["strict_top10"])
        err_z10 = abs(sum_a["retrieval"][new_arm]["zeronn"]["top10"] - arch_17["scores"][old_arm]["zeronn"]["top10"])
        checks[f"m3d17_{new_arm}"] = dict(r768=err_r768, r128=err_r128, q10=err_q10, strict_q10=err_stq, z10=err_z10)
        require(max(err_r768, err_r128, err_q10, err_stq, err_z10) < 1e-12,
                f"M3D-17 aggregate parity failure on {new_arm}: {checks[f'm3d17_{new_arm}']}")

    return checks


def run_study(out_name, *, verify_reverse=False, allow_dirty=False, workers=None):
    t_start = time.time()
    out_dir = RESULTS / out_name
    if verify_reverse:
        require(out_dir.exists() and (out_dir / "summary.json").exists(),
                f"Reverse replay requires existing completed output directory: {out_dir}")
    else:
        require(not out_dir.exists(),
                f"Refusing to overwrite existing output directory: {out_dir}. Choose a fresh run name.")

    custody = verify_lock_and_custody(allow_dirty=allow_dirty)
    bundle_sha = custody["pre_run_bundle_sha256"]

    import rdkit
    import scipy

    # Pre-flight Part-A f0d0 historical parity gate BEFORE touching any fresh cohort!
    data_a = _load_part_a_data()
    if not verify_reverse:
        print("[M3D-19 PRE-FLIGHT] Verifying Part-A f0d0 exact historical parity before fresh execution...",
              flush=True)
        preflight_rec = trial_part_a(data_a, 0, 0)
        verify_part_a_split_parity(preflight_rec)
        print("  Pre-flight Part-A f0d0 parity: EXACT PASS against archived M3D-17 & M3D-18!", flush=True)
        out_dir.mkdir(parents=True, exist_ok=False)
        for sub in ("a", "b1", "b2"):
            (out_dir / sub).mkdir(exist_ok=False)

    ff_table = FormFactors()
    b1_cache_path = out_dir / "b1_cohort_d1.json.gz"
    b2_cache_path = out_dir / "b2_cohort_d1.json.gz"

    if verify_reverse:
        require(b1_cache_path.exists() and b2_cache_path.exists(),
                "Reverse verification requires existing cohort caches")
        cohort_b1 = load_cohort_cache(b1_cache_path)
        cohort_b2 = load_cohort_cache(b2_cache_path)
        print("[M3D-19 VERIFY] Checking deterministic conformer replay on stratified B1/B2 subsets...", flush=True)
        conf_b1 = verify_conformer_audit_subset(cohort_b1, ff_table, n_check=12)
        conf_b2 = verify_conformer_audit_subset(cohort_b2, ff_table, n_check=12)
        print(f"  Conformer replay OK: B1={conf_b1}, B2={conf_b2}", flush=True)
    else:
        kw = {} if workers is None else dict(workers=workers)
        t0 = time.time()
        print("[M3D-19] Deriving Part B1 (fresh ChEMBL single-ATC2 + deterministic MMFF94s D1)...", flush=True)
        cohort_b1 = derive_b1_cohort(ff_table, **kw)
        save_cohort_cache(b1_cache_path, cohort_b1)
        print(f"  B1 ready: n={cohort_b1['n']}, classes={len(cohort_b1['classes'])}, "
              f"groups={cohort_b1['n_groups']}, digest={cohort_b1['split_digest'][:16]} ({time.time()-t0:.1f}s)",
              flush=True)

        t0 = time.time()
        print("[M3D-19] Deriving Part B2 (fresh orientation Qwen2.5-7B/ZeroNN + deterministic MMFF94s D1)...",
              flush=True)
        cohort_b2 = derive_b2_cohort(ff_table, **kw)
        save_cohort_cache(b2_cache_path, cohort_b2)
        print(f"  B2 ready: n={cohort_b2['n']}, groups={cohort_b2['n_groups']}, "
              f"strict_stem={cohort_b2['n_strict_stem']}, digest={cohort_b2['split_digest'][:16]} ({time.time()-t0:.1f}s)",
              flush=True)

    mat_b1 = build_2d_e7c_inputs([r["smiles"] for r in cohort_b1["rows"]])
    mat_b2 = build_2d_e7c_inputs([r["smiles"] for r in cohort_b2["rows"]])
    tgt_b2 = load_b2_targets(cohort_b2["orig_indices"])
    data_b1 = (cohort_b1, mat_b1)
    data_b2 = (cohort_b2, mat_b2, tgt_b2)

    grid = [(f, d) for d in range(DRAWS) for f in range(FOLDS)]
    if verify_reverse:
        grid = list(reversed(grid))
        order = ("A", "B2", "B1")
    else:
        order = ("B1", "B2", "A")

    records = {"A": [], "B1": [], "B2": []}
    for coh in order:
        t_c = time.time()
        print(f"[M3D-19{' VERIFY' if verify_reverse else ''}] Running Part {coh} (15 splits)...", flush=True)
        for fold, draw in grid:
            ts = time.time()
            if coh == "B1":
                rec = trial_part_b1(data_b1, fold, draw)
                sub = "b1"
            elif coh == "B2":
                rec = trial_part_b2(data_b2, fold, draw)
                sub = "b2"
            else:
                rec = trial_part_a(data_a, fold, draw)
                verify_part_a_split_parity(rec)
                sub = "a"
            rec["pre_run_bundle_sha256"] = bundle_sha
            if verify_reverse:
                saved_path = out_dir / sub / f"fold{fold}_draw{draw}.json"
                expected_bytes = saved_path.read_bytes()
                got_bytes = (json.dumps(rec, indent=2, sort_keys=True) + "\n").encode("utf-8")
                require(got_bytes == expected_bytes,
                        f"Reverse-order byte mismatch on {coh} fold{fold}_draw{draw}")
            else:
                _write_json(out_dir / sub / f"fold{fold}_draw{draw}.json", rec)
            records[coh].append(rec)
            print(f"  {coh} f{fold}d{draw} done ({time.time()-ts:.1f}s)", flush=True)
        print(f"  Part {coh} complete ({time.time()-t_c:.1f}s)", flush=True)

    for coh in ("A", "B1", "B2"):
        records[coh].sort(key=lambda r: (r["fold"], r["draw"]))

    summary = summarize_all(data_a[0], records["A"], cohort_b1, records["B1"], cohort_b2, records["B2"])
    parity = verify_part_a_aggregate_parity(summary["part_a"])
    summary["part_a_parity"] = parity
    summary["provenance"] = dict(
        git_head=custody["git_head"],
        plan_commit=custody["plan_commit"],
        pre_run_bundle_sha256=bundle_sha,
        n_verified_inputs=custody["n_verified_inputs"],
        n_verified_deps=custody["n_verified_deps"],
        b1_cache_sha256=digest(b1_cache_path),
        b2_cache_sha256=digest(b2_cache_path),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        rdkit=rdkit.__version__,
    )

    summary_bytes = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    summary_path = out_dir / "summary.json"
    if verify_reverse:
        expected_sum = summary_path.read_bytes()
        require(summary_bytes == expected_sum, "Reverse-order summary.json byte mismatch!")
        got_html = render(summary).encode("utf-8")
        require(got_html == (out_dir / "comparison.html").read_bytes(), "comparison.html byte mismatch!")
        receipt_lines = (out_dir / "receipts.sha256").read_text(encoding="utf-8").splitlines()
        require(len(receipt_lines) > 0, "Empty receipts.sha256")
        for line in receipt_lines:
            exp_h, rel = line.split()
            require(digest(out_dir / rel) == exp_h, f"Receipt SHA-256 mismatch: {rel}")
        print(f"[M3D-19 VERIFY] BYTE-EXACT PASS! {len(receipt_lines)} receipts + summary.json sha256="
              f"{sha256(summary_bytes).hexdigest()} ({time.time()-t_start:.1f}s)", flush=True)
        return summary

    summary_path.write_bytes(summary_bytes)
    lock_meta = dict(
        experiment="M3D-19",
        git_head=custody["git_head"],
        plan_commit=custody["plan_commit"],
        pre_run_bundle_sha256=bundle_sha,
        n_verified_inputs=custody["n_verified_inputs"],
        n_verified_deps=custody["n_verified_deps"],
        inputs=custody["primary_inputs"],
        b1_summary={k: cohort_b1[k] for k in ("n", "classes", "class_counts", "dropped_small_classes",
                                              "n_groups", "largest_group", "fold_sizes", "ref_sizes",
                                              "min_ref_class_count", "n_protonation_fallback",
                                              "split_digest", "filter_counts",
                                              "embed_excluded", "shared_hist_multiring_rows")},
        b2_summary={k: cohort_b2[k] for k in ("n", "n_groups", "largest_group", "n_stems",
                                              "n_strict_stem", "n_strict_gen_stem",
                                              "n_protonation_fallback", "fold_sizes",
                                              "ref_avail", "n_refs_drawn", "split_digest",
                                              "filter_counts", "excluded")},
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        rdkit=rdkit.__version__,
    )
    _write_json(out_dir / "lock.json", lock_meta)

    html = render(summary)
    (out_dir / "comparison.html").write_text(html, encoding="utf-8")

    receipt_files = sorted(
        p for p in out_dir.rglob("*")
        if p.is_file() and p.name not in ("receipts.sha256", "comparison.html")
    )
    lines = [f"{digest(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in receipt_files]
    (out_dir / "receipts.sha256").write_text("".join(lines), encoding="utf-8")
    print(f"[M3D-19] COMPLETE! {len(receipt_files)} receipts sealed, summary.json sha256="
          f"{digest(summary_path)} ({time.time()-t_start:.1f}s)", flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="M3D-19 Full-Field Living Coherence & Fresh-Cohort 3D Runner")
    ap.add_argument("out_name", help="Output directory name under results/molecular_3d_reconstructed/")
    ap.add_argument("--verify", action="store_true", help="Verify existing artifacts via replay")
    ap.add_argument("--reverse", action="store_true", help="Run cohorts & splits in reverse order (requires --verify)")
    ap.add_argument("--allow-dirty", action="store_true", help="Allow dirty worktree (dev/test only)")
    ap.add_argument("--workers", type=int, default=None, help="Override conformer worker count")
    args = ap.parse_args(argv)
    if args.reverse and not args.verify:
        raise ValueError("--reverse is only permitted together with --verify")
    if args.verify and not args.reverse:
        raise ValueError("Use --verify --reverse for full reverse-order replay verification")
    run_study(args.out_name, verify_reverse=args.verify, allow_dirty=args.allow_dirty, workers=args.workers)


if __name__ == "__main__":
    main()
