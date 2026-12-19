"""M3D-20 Runner. Clean-HEAD custody lock, pre-flight parity, deterministic execution, and -B -O reverse replay."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np

from .adapter import HERE, RESULTS, ROOT, digest, require
from .fullfield_cohort import DRAWS, FOLDS
from .fullfield_run import (DEPENDENCY_FILES as FULLFIELD_DEPS,
                            INHERITED_MANIFESTS as FULLFIELD_INHERITED_MANIFESTS)
from .geometry_transfer import inputs as load_part_a_raw
from .pauli_cohort import (MANIFEST as PAULI_MANIFEST,
                           build_2d_e7c_channels, derive_c1_hydration,
                           derive_c2_chembl, derive_c3_contrasts,
                           verify_pauli_inputs)
from .pauli_summary import summarize_m3d20
from .pauli_transfer import (trial_c1_hydration, trial_c2_chembl,
                             trial_c3_contrasts, trial_part_a)
from .pauli_view import render_comparison_html

REQUIRED_ENV_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")

STUDY_FILES = (
    "experiments/molecular_3d_reconstructed/PAULI_PROTOCOL.md",
    "experiments/molecular_3d_reconstructed/pauli_inputs.sha256",
    "experiments/molecular_3d_reconstructed/lean/PauliScreenedLattice.lean",
    "experiments/molecular_3d_reconstructed/pauli_cohort.py",
    "experiments/molecular_3d_reconstructed/pauli_physics.py",
    "experiments/molecular_3d_reconstructed/pauli_transfer.py",
    "experiments/molecular_3d_reconstructed/pauli_summary.py",
    "experiments/molecular_3d_reconstructed/pauli_run.py",
    "experiments/molecular_3d_reconstructed/pauli_view.py",
    "experiments/molecular_3d_reconstructed/test_pauli.py",
)

EXTRA_DEPS = (
    "experiments/zero_nn_e7_frontier/probe_e7c_name_alignment.py",
    "experiments/molecular_3d_reconstructed/fullfield_cohort.py",
    "experiments/molecular_3d_reconstructed/fullfield_physics.py",
    "experiments/molecular_3d_reconstructed/fullfield_transfer.py",
    "experiments/molecular_3d_reconstructed/fullfield_run.py",
)

SCALING_RECEIPTS = ROOT / "results/molecular_2d_scaling/receipts.sha256"
FULLFIELD_RECEIPTS = RESULTS / "fullfield01/receipts.sha256"

DEPENDENCY_FILES = tuple(sorted(set(FULLFIELD_DEPS) | set(EXTRA_DEPS)))


def _canonical_json(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _check_thread_guards():
    for var in REQUIRED_ENV_THREADS:
        val = os.environ.get(var)
        require(val == "1", f"Determinism guard requires {var}=1, got {val!r}")


def _git_cmd(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def _verify_receipt_subset(receipts_path, base_rel, required_rel_names, out_map):
    """Verify required archived files against their hash-verified receipts.sha256 manifest."""
    entries = {}
    for line in receipts_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        entries[rel.strip()] = expected.strip()
    for rel in required_rel_names:
        require(rel in entries, f"Missing {rel} in {receipts_path.name}")
        full_rel = f"{base_rel}/{rel}"
        actual = digest(ROOT / full_rel)
        require(actual == entries[rel], f"Receipt mismatch for {full_rel}: {actual} != {entries[rel]}")
        out_map[full_rel] = actual


def verify_lock_and_custody(allow_dirty=False):
    """Verify all 7 manifests recursively, scaling + fullfield01 parity receipts, and clean tracked Git custody."""
    _check_thread_guards()
    pauli_inputs = verify_pauli_inputs()

    # Recursively traverse all 6 inherited M3D manifests (full 84-input chain)
    all_inputs = dict(pauli_inputs)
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

    # Verify the 16 historical scaling cohort/split files & 15 fullfield01 Part-A parity splits against their receipts
    scaling_needed = ["raw/cohort.json"] + [
        f"raw/fold{f}_draw{d}.json" for f in range(FOLDS) for d in range(DRAWS)
    ]
    _verify_receipt_subset(SCALING_RECEIPTS, "results/molecular_2d_scaling", scaling_needed, all_inputs)
    fullfield_a_needed = [f"a/fold{f}_draw{d}.json" for f in range(FOLDS) for d in range(DRAWS)]
    _verify_receipt_subset(FULLFIELD_RECEIPTS, "results/molecular_3d_reconstructed/fullfield01",
                           fullfield_a_needed, all_inputs)

    tracked_paths = sorted(set(STUDY_FILES) | set(DEPENDENCY_FILES))
    study_hashes = {}
    for rel in tracked_paths:
        p = ROOT / rel
        require(p.exists(), f"Missing tracked study/dependency file: {rel}")
        study_hashes[rel] = digest(p)

    # Check git tracking and cleanliness strictly across all study + dependency + input paths
    if not allow_dirty:
        status_paths = sorted(set(tracked_paths) | set(all_inputs.keys()))
        _git_cmd("ls-files", "--error-unmatch", "--", *status_paths)
        st = _git_cmd("status", "--porcelain", "--", *status_paths)
        require(st == "", f"Dirty tracked study/dependency/input paths:\n{st}")

    # Pin exact latest commit touching any study or dependency file (immune to unrelated parallel commits!)
    study_git_rev = _git_cmd("log", "-n", "1", "--format=%H", "--", *tracked_paths)
    bundle_payload = dict(
        study="M3D-20",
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
        lean_sha256=study_hashes["experiments/molecular_3d_reconstructed/lean/PauliScreenedLattice.lean"],
        protocol_sha256=study_hashes["experiments/molecular_3d_reconstructed/PAULI_PROTOCOL.md"],
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        rdkit=rdkit.__version__,
    )


def _load_part_a_data():
    """Load archived Part A (1,011 FDA drugs) and build 4-channel E7c matrices matching geometry_transfer."""
    meta, matrices, names, targets = load_part_a_raw()
    # Recompute exact 4 channels (fp4, fp6, maccs) from archived Part A SMILES and verify parity with matrices["e7c"]
    hist_items = json.loads(
        (ROOT / "experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json").read_bytes()
    )["items"]
    smiles_a = [it["smiles"] for it in hist_items]
    subject_names = [str(it["subject"]) for it in hist_items]
    ch = build_2d_e7c_channels(smiles_a)
    max_e7c_diff = float(np.max(np.abs(ch["e7c"] - matrices["e7c"])))
    max_desc_diff = float(np.max(np.abs(ch["desc"] - matrices["desc"])))
    require(max_e7c_diff < 1e-12 and max_desc_diff < 1e-12,
            f"Part-A channel parity mismatch: e7c={max_e7c_diff}, desc={max_desc_diff}")
    return meta, ch, subject_names, targets


def _write_or_verify(path, content_bytes, verify_mode):
    if verify_mode:
        require(path.exists(), f"Missing archived artifact during --verify: {path}")
        archived = path.read_bytes()
        require(archived == content_bytes,
                f"Byte-exact replay mismatch at {path.name}: got sha256={sha256(content_bytes).hexdigest()} vs archived={sha256(archived).hexdigest()}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content_bytes)


def run_m3d20(out_dir, *, reverse=False, verify=False):
    t0 = time.time()
    out_dir = Path(out_dir)
    if not verify:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise RuntimeError(f"Refusing to overwrite non-empty output directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        require(out_dir.exists(), f"Missing directory for --verify: {out_dir}")

    custody = verify_lock_and_custody(allow_dirty=False)
    bundle_sha = custody["pre_run_bundle_sha256"]
    print(f"[M3D-20] Custody OK | study_rev={custody['study_git_rev'][:12]} | inputs={custody['n_unique_inputs']} | bundle={bundle_sha[:16]}...", flush=True)

    # 1. Pre-flight Part-A f0d0 exact parity check BEFORE any fresh execution
    data_a = _load_part_a_data()
    pre_a = trial_part_a(data_a, 0, 0)
    print(f"[M3D-20] Pre-flight Part A f0d0 parity PASS | ODE err={pre_a['diagnostics']['ode_check']['max_ode_chol_err']:.2e}", flush=True)

    # 2. Outcome-blind derivation of C1, C3, C2
    c1_data = derive_c1_hydration()
    c3_data = derive_c3_contrasts(c1_ik14=c1_data["ik14_all"])
    c2_data = derive_c2_chembl(c1_ik14=c1_data["ik14_all"], c3_ik14=c3_data["ik14_all"])
    print(f"[M3D-20] Cohorts sealed | C1={c1_data['n_ref']}->{c1_data['n_te']} | C2={c2_data['n']} ({len(c2_data['classes'])} cls) | C3={c3_data['n']}", flush=True)

    cohort_meta = dict(
        c1=dict(
            n_ref=c1_data["n_ref"],
            n_te=c1_data["n_te"],
            n_te_groups=c1_data["n_te_groups"],
            largest_te_group=c1_data["largest_te_group"],
            n_shared_scaf=c1_data["n_shared_scaf"],
            n_high_ecfp=c1_data["n_high_ecfp"],
            n_struct_distant=c1_data["n_struct_distant"],
            n_archived_strict_and_distant=c1_data["n_archived_strict_and_distant"],
            split_digest=c1_data["split_digest"],
        ),
        c2=dict(
            n=c2_data["n"],
            classes=c2_data["classes"],
            class_counts=c2_data["class_counts"],
            dropped_classes=c2_data["dropped_classes"],
            fold_sizes=c2_data["fold_sizes"],
            n_groups=c2_data["n_groups"],
            largest_group=c2_data["largest_group"],
            min_ref_class_count=c2_data["min_ref_class_count"],
            keys_sha256=c2_data["keys_sha256"],
            split_digest=c2_data["split_digest"],
            n_withdrawn=c2_data["n_withdrawn"],
            n_missing_first_approval=c2_data["n_missing_first_approval"],
            n_non_withdrawn_kept=c2_data["n_non_withdrawn_kept"],
            n_non_withdrawn_classes=c2_data["n_non_withdrawn_classes"],
            n_shared_hist_multiring=c2_data["n_shared_hist_multiring"],
            n_hist_ecfp_ge_40=c2_data["n_hist_ecfp_ge_40"],
        ),
        c3=dict(
            n=c3_data["n"],
            idx_sha256=c3_data["idx_sha256"],
            folds_sha256=c3_data["folds_sha256"],
            fold_sizes=c3_data["fold_sizes"],
            n_groups=c3_data["n_groups"],
            largest_group=c3_data["largest_group"],
            n_recorded_stems=c3_data["n_recorded_stems"],
            n_missing_stems=c3_data["n_missing_stems"],
            n_gen_strict=c3_data["n_gen_strict"],
        ),
    )

    lock_payload = dict(custody=custody, cohorts=cohort_meta)
    _write_or_verify(out_dir / "lock.json", _canonical_json(lock_payload).encode("utf-8"), verify)

    # 3. Schedule execution order (forward: C1 -> C2 -> C3 -> Part A; reverse: Part A -> C3 -> C2 -> C1)
    c2_order = list(range(FOLDS - 1, -1, -1)) if reverse else list(range(FOLDS))
    c3_order = list(range(FOLDS - 1, -1, -1)) if reverse else list(range(FOLDS))
    a_pairs = [(f, d) for f in range(FOLDS) for d in range(DRAWS)]
    if reverse:
        a_pairs = list(reversed(a_pairs))
    stages = ["part_a", "c3", "c2", "c1"] if reverse else ["c1", "c2", "c3", "part_a"]

    c1_rec = None
    c2_map = {}
    c3_map = {}
    a_map = {}

    for stage in stages:
        if stage == "c1":
            rec = trial_c1_hydration(c1_data)
            rec["pre_run_bundle_sha256"] = bundle_sha
            c1_rec = rec
            _write_or_verify(out_dir / "c1_split.json", _canonical_json(rec).encode("utf-8"), verify)
            print(f"[M3D-20] C1 complete ({time.time() - t0:.1f}s)", flush=True)
        elif stage == "c2":
            for f in c2_order:
                rec = trial_c2_chembl(c2_data, f)
                rec["pre_run_bundle_sha256"] = bundle_sha
                c2_map[f] = rec
                _write_or_verify(out_dir / f"c2/fold{f}.json", _canonical_json(rec).encode("utf-8"), verify)
            print(f"[M3D-20] C2 ({FOLDS} folds) complete ({time.time() - t0:.1f}s)", flush=True)
        elif stage == "c3":
            for f in c3_order:
                rec = trial_c3_contrasts(c3_data, f)
                rec["pre_run_bundle_sha256"] = bundle_sha
                c3_map[f] = rec
                _write_or_verify(out_dir / f"c3/fold{f}.json", _canonical_json(rec).encode("utf-8"), verify)
            print(f"[M3D-20] C3 ({FOLDS} folds) complete ({time.time() - t0:.1f}s)", flush=True)
        elif stage == "part_a":
            for f, d in a_pairs:
                if f == 0 and d == 0 and not reverse:
                    rec = pre_a
                else:
                    rec = trial_part_a(data_a, f, d)
                rec["pre_run_bundle_sha256"] = bundle_sha
                a_map[(f, d)] = rec
                _write_or_verify(out_dir / f"a/fold{f}_draw{d}.json", _canonical_json(rec).encode("utf-8"), verify)
            print(f"[M3D-20] Part A ({len(a_pairs)} splits) complete ({time.time() - t0:.1f}s)", flush=True)

    c2_recs = [c2_map[f] for f in range(FOLDS)]
    c3_recs = [c3_map[f] for f in range(FOLDS)]
    a_recs = [a_map[(f, d)] for f in range(FOLDS) for d in range(DRAWS)]

    summary = summarize_m3d20(c1_rec, c2_recs, c3_recs, a_recs, cohort_meta, custody)
    summary_bytes = _canonical_json(summary).encode("utf-8")
    _write_or_verify(out_dir / "summary.json", summary_bytes, verify)

    html_bytes = render_comparison_html(summary).encode("utf-8")
    _write_or_verify(out_dir / "comparison.html", html_bytes, verify)

    # Seal receipts.sha256 over all generated files in canonical sorted relative order
    rel_files = sorted(
        str(p.relative_to(out_dir))
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != "receipts.sha256"
    )
    receipt_lines = [f"{digest(out_dir / rel)}  {rel}\n" for rel in rel_files]
    receipts_bytes = "".join(receipt_lines).encode("utf-8")
    _write_or_verify(out_dir / "receipts.sha256", receipts_bytes, verify)

    elapsed = time.time() - t0
    mode_tag = "VERIFY-REVERSE" if (verify and reverse) else ("VERIFY" if verify else "RUN")
    print(f"[M3D-20] {mode_tag} COMPLETE in {elapsed:.1f}s | Holm-4 passed={summary['n_passed_holm4']}/4 | receipts={len(rel_files)}", flush=True)
    for gid in ("H1", "H2", "H3", "H4"):
        d = summary["decisions"][gid]
        print(f"  {gid} ({d['cohort']}): min_delta={d['min_delta']:+.4f}, min_ci_lo={d['min_ci_lo']:+.4f}, p_raw={d['p_raw']:.5f}, p_holm4={d['p_holm4']:.4f} -> {d['verdict']}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="M3D-20 Pauli-Screened Coherence Capital runner")
    parser.add_argument("--out", default=str(RESULTS / "pauli01"), help="Output directory")
    parser.add_argument("--reverse", action="store_true", help="Reverse cohort/fold/draw execution order")
    parser.add_argument("--verify", action="store_true", help="Byte-exact replay verification against --out")
    args = parser.parse_args(argv)
    if args.reverse and not args.verify:
        raise ValueError("--reverse is only permitted together with --verify")
    run_m3d20(args.out, reverse=args.reverse, verify=args.verify)


if __name__ == "__main__":
    main()
