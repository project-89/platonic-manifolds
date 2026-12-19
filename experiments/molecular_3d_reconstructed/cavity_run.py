"""M3D-21 Runner. Clean-HEAD recursive custody lock, deterministic execution, and -B -O reverse byte-exact replay."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import numpy as np

from .adapter import HERE, RESULTS, ROOT, digest, require
from .cavity_cohort import (build_m3d01_20_exclusion_universe,
                            derive_d1_hydration_balance,
                            derive_d2_properties, derive_d3_differences,
                            verify_cavity_inputs)
from .cavity_summary import summarize_m3d21
from .cavity_transfer import (SEED_BASE, trial_d1_5fold_and_direct_reserved,
                              trial_d1_fixed, trial_d2_fixed_and_secondaries,
                              trial_d3_differences)
from .cavity_view import render_comparison_html
from .fullfield_cohort import DRAWS, FOLDS
from .fullfield_run import INHERITED_MANIFESTS as FULLFIELD_INHERITED_MANIFESTS
from .pauli_run import (DEPENDENCY_FILES as PAULI_DEPS,
                        FULLFIELD_RECEIPTS, REQUIRED_ENV_THREADS,
                        SCALING_RECEIPTS, _verify_receipt_subset)

STUDY_FILES = (
    "experiments/molecular_3d_reconstructed/CAVITY_PROTOCOL.md",
    "experiments/molecular_3d_reconstructed/cavity_inputs.sha256",
    "experiments/molecular_3d_reconstructed/lean/DrivenPauliLattice.lean",
    "experiments/molecular_3d_reconstructed/cavity_cohort.py",
    "experiments/molecular_3d_reconstructed/cavity_physics.py",
    "experiments/molecular_3d_reconstructed/cavity_transfer.py",
    "experiments/molecular_3d_reconstructed/cavity_summary.py",
    "experiments/molecular_3d_reconstructed/cavity_run.py",
    "experiments/molecular_3d_reconstructed/cavity_view.py",
    "experiments/molecular_3d_reconstructed/test_cavity.py",
)

EXTRA_DEPS = (
    "experiments/molecular_3d_reconstructed/pauli_cohort.py",
    "experiments/molecular_3d_reconstructed/pauli_physics.py",
    "experiments/molecular_3d_reconstructed/pauli_transfer.py",
    "experiments/molecular_3d_reconstructed/pauli_summary.py",
    "experiments/molecular_3d_reconstructed/pauli_run.py",
)

DEPENDENCY_FILES = tuple(sorted(set(PAULI_DEPS) | set(EXTRA_DEPS)))


def _canonical_json(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _check_thread_guards():
    for var in REQUIRED_ENV_THREADS:
        val = os.environ.get(var)
        require(val == "1", f"Determinism guard requires {var}=1, got {val!r}")


def _git_cmd(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def verify_lock_and_custody():
    """Verify all 8 manifests recursively, scaling + fullfield01 receipts, and strict clean-HEAD tracked Git custody."""
    _check_thread_guards()
    cavity_inputs, pauli_inputs = verify_cavity_inputs()

    all_inputs = dict(cavity_inputs)
    all_inputs.update(pauli_inputs)

    for mname in FULLFIELD_INHERITED_MANIFESTS:
        mpath = HERE / mname
        for line in mpath.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split()
            actual = digest(ROOT / rel)
            require(actual == expected, f"Inherited manifest {mname} mismatch for {rel}")
            all_inputs[rel] = actual

    scaling_needed = ["raw/cohort.json"] + [
        f"raw/fold{f}_draw{d}.json" for f in range(FOLDS) for d in range(DRAWS)
    ]
    _verify_receipt_subset(SCALING_RECEIPTS, "results/molecular_2d_scaling", scaling_needed, all_inputs)
    fullfield_a_needed = [f"a/fold{f}_draw{d}.json" for f in range(FOLDS) for d in range(DRAWS)]
    _verify_receipt_subset(
        FULLFIELD_RECEIPTS, "results/molecular_3d_reconstructed/fullfield01", fullfield_a_needed, all_inputs
    )

    tracked_paths = sorted(set(STUDY_FILES) | set(DEPENDENCY_FILES))
    study_hashes = {}
    for rel in tracked_paths:
        p = ROOT / rel
        require(p.exists(), f"Missing tracked study/dependency file: {rel}")
        study_hashes[rel] = digest(p)

    # Strict clean-HEAD check across all study + dependency + input paths (no --allow-dirty!)
    status_paths = sorted(set(tracked_paths) | set(all_inputs.keys()))
    _git_cmd("ls-files", "--error-unmatch", "--", *status_paths)
    st = _git_cmd("status", "--porcelain", "--", *status_paths)
    require(st == "", f"Dirty tracked study/dependency/input paths:\n{st}")

    # Pin exact latest commit touching any study or dependency file (immune to unrelated parallel commits!)
    study_git_rev = _git_cmd("log", "-n", "1", "--format=%H", "--", *tracked_paths)
    bundle_payload = dict(
        study="M3D-21",
        study_git_rev=study_git_rev,
        study_and_deps=study_hashes,
        inputs=dict(sorted(all_inputs.items())),
    )
    bundle_sha = sha256(_canonical_json(bundle_payload).encode("utf-8")).hexdigest()

    import rdkit
    import scipy

    return dict(
        study_git_rev=study_git_rev,
        pre_run_bundle_sha256=bundle_sha,
        n_study_files=len(STUDY_FILES),
        n_dependency_files=len(DEPENDENCY_FILES),
        n_unique_inputs=len(all_inputs),
        lean_sha256=study_hashes["experiments/molecular_3d_reconstructed/lean/DrivenPauliLattice.lean"],
        protocol_sha256=study_hashes["experiments/molecular_3d_reconstructed/CAVITY_PROTOCOL.md"],
        manifest_sha256=study_hashes["experiments/molecular_3d_reconstructed/cavity_inputs.sha256"],
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        rdkit=rdkit.__version__,
    )


def _write_or_verify(path, content_bytes, verify_mode):
    if verify_mode:
        require(path.exists(), f"Missing archived artifact during --verify: {path}")
        archived = path.read_bytes()
        require(
            archived == content_bytes,
            f"Byte-exact replay mismatch at {path.name}: got sha256={sha256(content_bytes).hexdigest()} "
            f"vs archived={sha256(archived).hexdigest()}",
        )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content_bytes)


def run_m3d21(out_dir, *, reverse=False, verify=False):
    t0 = time.time()
    out_dir = Path(out_dir)
    if not verify:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise RuntimeError(f"Refusing to overwrite non-empty output directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        require(out_dir.exists(), f"Missing directory for --verify: {out_dir}")

    custody = verify_lock_and_custody()
    bundle_sha = custody["pre_run_bundle_sha256"]
    print(
        f"[M3D-21] Custody OK | study_rev={custody['study_git_rev'][:12]} | "
        f"inputs={custody['n_unique_inputs']} | bundle={bundle_sha[:16]}...",
        flush=True,
    )

    # 1. Outcome-blind derivation and Astra Stage-1 seal verification of D1, D2, D3
    excl_ik14, excl_sha = build_m3d01_20_exclusion_universe()
    d1_data = derive_d1_hydration_balance(excl_ik14)
    d2_data = derive_d2_properties(excl_ik14, d1_data["ik14_all"])
    d3_data = derive_d3_differences(excl_ik14, d1_data["ik14_all"], d2_data["ik14_all"])
    print(
        f"[M3D-21] Cohorts sealed | excl={len(excl_ik14)} | "
        f"D1={len(d1_data['tr'])}->{len(d1_data['te'])} | "
        f"D2={len(d2_data['tr'])}->{len(d2_data['te'])} | "
        f"D3={len(d3_data['tr'])}->{len(d3_data['te'])}",
        flush=True,
    )

    cohort_meta = dict(
        exclusion_universe=dict(n=len(excl_ik14), sha256=excl_sha),
        d1=dict(
            n=d1_data["n"],
            n_ref=int(len(d1_data["tr"])),
            n_te=int(len(d1_data["te"])),
            n_groups=d1_data["n_groups"],
            largest_group=d1_data["largest_group"],
            n_te_groups=d1_data["n_te_groups"],
            fold_sizes=d1_data["fold_sizes"],
            dr_n=int(len(d1_data["dr_idx"])),
            dr_fold_sizes=d1_data["dr_fold_sizes"],
            max_cross_ecfp4=d1_data["max_cross_ecfp4"],
            seals=d1_data["seals"],
        ),
        d2=dict(
            n=d2_data["n"],
            n_ref=int(len(d2_data["tr"])),
            n_te=int(len(d2_data["te"])),
            n_groups=d2_data["n_groups"],
            largest_group=d2_data["largest_group"],
            n_te_groups=d2_data["n_te_groups"],
            fold_sizes=d2_data["fold_sizes"],
            n_organic272=int(np.sum(d2_data["organic_mask"])),
            max_cross_ecfp4=d2_data["max_cross_ecfp4"],
            seals=d2_data["seals"],
        ),
        d3=dict(
            n=d3_data["n"],
            n_ref=int(len(d3_data["tr"])),
            n_te=int(len(d3_data["te"])),
            n_groups=d3_data["n_groups"],
            largest_group=d3_data["largest_group"],
            n_te_groups=d3_data["n_te_groups"],
            n_tr_stems=d3_data["n_tr_stems"],
            n_te_stems=d3_data["n_te_stems"],
            n_gen_disjoint_te=d3_data["n_gen_disjoint_te"],
            max_cross_ecfp4=d3_data["max_cross_ecfp4"],
            seals=d3_data["seals"],
        ),
    )

    lock_payload = dict(custody=custody, cohorts=cohort_meta)
    _write_or_verify(out_dir / "lock.json", _canonical_json(lock_payload).encode("utf-8"), verify)

    # 2. Schedule execution order (forward: d1_fixed -> d1_sec -> d2 -> d3; reverse: d3 -> d2 -> d1_sec -> d1_fixed)
    stages = ["d3", "d2", "d1_sec", "d1_fixed"] if reverse else ["d1_fixed", "d1_sec", "d2", "d3"]
    d1_fixed = d1_sec = d2_rec = d3_rec = None

    for stage in stages:
        if stage == "d1_fixed":
            rec = trial_d1_fixed(d1_data, seed=SEED_BASE)
            rec["pre_run_bundle_sha256"] = bundle_sha
            d1_fixed = rec
            _write_or_verify(out_dir / "d1_fixed.json", _canonical_json(rec).encode("utf-8"), verify)
            print(f"[M3D-21] D1 fixed + switching complete ({time.time() - t0:.1f}s)", flush=True)
        elif stage == "d1_sec":
            rec = trial_d1_5fold_and_direct_reserved(d1_data, seed=SEED_BASE)
            rec["pre_run_bundle_sha256"] = bundle_sha
            d1_sec = rec
            _write_or_verify(out_dir / "d1_secondaries.json", _canonical_json(rec).encode("utf-8"), verify)
            print(f"[M3D-21] D1 secondaries (5-fold + direct/reserved) complete ({time.time() - t0:.1f}s)", flush=True)
        elif stage == "d2":
            rec = trial_d2_fixed_and_secondaries(d2_data, seed=SEED_BASE)
            rec["pre_run_bundle_sha256"] = bundle_sha
            d2_rec = rec
            _write_or_verify(out_dir / "d2_properties.json", _canonical_json(rec).encode("utf-8"), verify)
            print(f"[M3D-21] D2 fixed + secondaries + language complete ({time.time() - t0:.1f}s)", flush=True)
        elif stage == "d3":
            rec = trial_d3_differences(d3_data, seed=SEED_BASE)
            rec["pre_run_bundle_sha256"] = bundle_sha
            d3_rec = rec
            _write_or_verify(out_dir / "d3_differences.json", _canonical_json(rec).encode("utf-8"), verify)
            print(f"[M3D-21] D3 (499 -> 536) H4 + H5 complete ({time.time() - t0:.1f}s)", flush=True)

    # 3. Assemble summary & standalone HTML report
    summary = summarize_m3d21(d1_fixed, d1_sec, d2_rec, d3_rec, cohort_meta, custody)
    summary["pre_run_bundle_sha256"] = bundle_sha
    _write_or_verify(out_dir / "summary.json", _canonical_json(summary).encode("utf-8"), verify)

    html_str = render_comparison_html(summary)
    _write_or_verify(out_dir / "comparison.html", html_str.encode("utf-8"), verify)

    # 4. Write or verify complete receipts.sha256 (including comparison.html!)
    artifact_names = [
        "lock.json",
        "d1_fixed.json",
        "d1_secondaries.json",
        "d2_properties.json",
        "d3_differences.json",
        "summary.json",
        "comparison.html",
    ]
    receipt_lines = [f"{digest(out_dir / rel)}  {rel}" for rel in sorted(artifact_names)]
    receipt_bytes = ("\n".join(receipt_lines) + "\n").encode("utf-8")
    _write_or_verify(out_dir / "receipts.sha256", receipt_bytes, verify)

    mode_str = "BYTE-EXACT VERIFY PASS" if verify else "ARCHIVE WRITTEN"
    print(
        f"[M3D-21] {mode_str} ({time.time() - t0:.1f}s) | "
        f"gates={summary['n_gates_passed']}/5 | reverse={reverse}",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser(description="M3D-21 (cavity01) confirmatory runner")
    ap.add_argument("--out", default=str(RESULTS / "cavity01"), help="Output artifact directory")
    ap.add_argument("--reverse", action="store_true", help="Run cohorts in reverse order for replay invariance")
    ap.add_argument("--verify", action="store_true", help="Verify byte-exact replay against existing artifacts")
    args = ap.parse_args()
    run_m3d21(Path(args.out), reverse=args.reverse, verify=args.verify)


if __name__ == "__main__":
    main()
