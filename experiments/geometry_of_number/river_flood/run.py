"""Git-locked confirmatory runner, summary checker, and full deterministic replay verifier for R-X8."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy

from . import baselines, physics, score, world
from .world import require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCOPES = (
    Path("experiments/geometry_of_number/river_flood"),
    Path("experiments/geometry_of_number/river_flood_proof"),
)


def encode(obj):
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(folder):
    """Deterministic artifact manifest (excludes volatile wall-clock runtime.json)."""
    return "".join(
        f"{digest(p.read_bytes())}  {p.name}\n"
        for p in sorted(folder.iterdir())
        if p.suffix in (".npz", ".json") and p.name != "runtime.json"
    )


def lock(repo, commit):
    """Verify `--repo` resolves to the executing checkout `ROOT`, HEAD matches `commit`,
    and scoped trees are 100% clean.
    """
    repo_path = Path(repo).resolve()
    require(
        repo_path == ROOT.resolve(),
        f"--repo ({repo_path}) must resolve to executing checkout ({ROOT.resolve()})",
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo_path), *args])

    full = git("rev-parse", commit + "^{commit}").decode().strip()
    require(full == commit, "Provide full 40-char commit SHA")
    head = git("rev-parse", "HEAD").decode().strip()
    require(head == commit, f"Executing repo HEAD ({head}) must match pin ({commit})")
    porcelain = git("status", "--porcelain", "--", *(str(s) for s in SCOPES)).decode().strip()
    require(porcelain == "", f"Dirty scoped working tree:\n{porcelain}")

    files = {}
    for scope in SCOPES:
        tracked = git("ls-tree", "--name-only", "-r", commit, "--", str(scope)).decode().splitlines()
        local = sorted(
            str(p.relative_to(ROOT))
            for p in (ROOT / scope).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )
        require(sorted(tracked) == local, f"Clean git inventory mismatch in {scope}")
        for name in tracked:
            data = git("show", f"{commit}:{name}")
            require(data == (ROOT / name).read_bytes(), f"Dirty file {name}")
            files[name] = digest(data)
    require(str(SCOPES[0] / "PROTOCOL.md") in files, "PROTOCOL.md missing")
    require(str(SCOPES[1] / "receipt.json") in files, "Lean receipt.json missing")
    return dict(
        commit=commit,
        files=files,
        pre_run_bundle_sha256=digest(encode(files).encode()),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=sys.platform,
        machine=platform.machine(),
        locked_physics_params=physics.LOCKED_PARAMS,
    )


def save_npz(folder, name, data):
    with (folder / f"{name}.npz").open("xb") as handle:
        np.savez_compressed(handle, **data)


def load_npz(folder, name):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    require(all(np.isfinite(v).all() for v in out.values()), f"Nonfinite array in {name}")
    return out


def run_all_arms(walks, dev_sel, prefix, folder, create, include_fine=False):
    """Execute or reload all 16 arms (6 baselines + 9 living-physics/ablation arms + refinement)."""
    def get_or_run(name, fn):
        fname = f"{prefix}_{name}"
        if create:
            res = fn()
            save_npz(folder, fname, res)
        return load_npz(folder, fname)

    arm_preds = {}
    living_states = {}

    p_cum = dev_sel["cum_counts"]["params"]
    p_ewm = dev_sel["ewma_counts"]["params"]
    p_sld = dev_sel["sliding_counts"]["params"]
    p_dif = dev_sel["diffusion_kernel"]["params"]
    p_spc = dev_sel["spectral_counts"]["params"]
    p_ung = dev_sel["ungated_clr"]["params"]
    p_heb = dev_sel["hebbian"]["params"]
    p_ehe = dev_sel["ewma_hebbian"]["params"]

    baseline_fns = dict(
        uniform=lambda: dict(pred=baselines.run_uniform(walks)),
        cum_counts=lambda: dict(pred=baselines.run_ewma_counts(walks, alpha=0.0, **p_cum)),
        ewma_counts=lambda: dict(pred=baselines.run_ewma_counts(walks, **p_ewm)),
        sliding_counts=lambda: dict(pred=baselines.run_sliding_counts(walks, **p_sld)),
        diffusion_kernel=lambda: dict(pred=baselines.run_diffusion_kernel(walks, **p_dif)),
        spectral_counts=lambda: dict(pred=baselines.run_spectral_counts(walks, **p_spc)),
    )
    for name, fn in baseline_fns.items():
        rec = get_or_run(name, fn)
        arm_preds[name] = rec["pred"]

    living_fns = dict(
        live=lambda: physics.simulate_living(walks, mode="live"),
        ungated_clr=lambda: physics.simulate_living(walks, mode="ungated_clr", **p_ung),
        hebbian=lambda: physics.simulate_living(walks, mode="hebbian", **p_heb),
        ewma_hebbian=lambda: physics.simulate_living(walks, mode="ewma_hebbian", **p_ehe),
        frozen_k=lambda: physics.simulate_living(walks, mode="frozen_k"),
        frozen_q=lambda: physics.simulate_living(walks, mode="frozen_q"),
        mean_matched_k=lambda: physics.simulate_living(walks, mode="mean_matched_k"),
        scrambled_k=lambda: physics.simulate_living(walks, mode="scrambled_k"),
        restored_k=lambda: physics.simulate_living(walks, mode="restored_k"),
    )
    for name, fn in living_fns.items():
        rec = get_or_run(name, fn)
        arm_preds[name] = rec["pred"]
        living_states[name] = rec

    refine_summary = None
    if include_fine:
        # First 4 episodes of each mode (16 total), preserving ORIGINAL episode_ids (P0.1)
        idx = np.concatenate([np.arange(m * world.EVAL_PER_MODE, m * world.EVAL_PER_MODE + 4) for m in range(4)])
        fine_rec = get_or_run(
            "live_fine_subset",
            lambda: physics.simulate_living(walks[idx], mode="live", substeps=24, episode_ids=idx),
        )
        coarse_sub = get_or_run(
            "live_coarse_subset",
            lambda: physics.simulate_living(walks[idx], mode="live", substeps=12, episode_ids=idx),
        )
        eval_live_pred = arm_preds["live"][idx]
        eval_live_Q = living_states["live"]["Q_end"][idx]
        eval_live_K = living_states["live"]["K_end"][idx]
        coarse_vs_eval = float(np.max(np.abs(coarse_sub["pred"] - eval_live_pred)))
        require(coarse_vs_eval == 0.0, f"Refinement coarse subset diverged from eval live: {coarse_vs_eval}")
        refine_summary = dict(
            subset_indices=idx.tolist(),
            substeps_coarse=12,
            substeps_fine=24,
            coarse_vs_eval_max_diff=coarse_vs_eval,
            max_prob_diff=float(np.max(np.abs(eval_live_pred - fine_rec["pred"]))),
            max_Q_end_diff=float(np.max(np.abs(eval_live_Q - fine_rec["Q_end"]))),
            max_K_end_diff=float(np.max(np.abs(eval_live_K - fine_rec["K_end"]))),
            fine_min_dF_stages=[float(x) for x in fine_rec["min_dF_stages"]],
            fine_min_dF_posture=float(fine_rec["min_dF_posture"]),
            _coarse_pred=eval_live_pred,
            _fine_pred=fine_rec["pred"],
        )
    return arm_preds, living_states, refine_summary


def process(folder, create):
    dev_walks, dev_ans = world.generate_split(world.DEV_SEED_START, world.DEV_PER_MODE, reverse=False)
    eval_walks, eval_ans = world.generate_split(world.EVAL_SEED_START, world.EVAL_PER_MODE, reverse=False)
    rev_walks, rev_ans = world.generate_split(world.REVERSE_SEED_START, world.REVERSE_PER_MODE, reverse=True)
    world.assert_disjoint(("dev", dev_walks, dev_ans), ("eval", eval_walks, eval_ans), ("reverse", rev_walks, rev_ans))

    if create:
        save_npz(folder, "dev_answers", dev_ans)
        save_npz(folder, "eval_answers", eval_ans)
        save_npz(folder, "reverse_answers", rev_ans)
        dev_sel = baselines.select_dev_hyperparameters(dev_walks, dev_ans)
        (folder / "dev_selection.json").write_text(encode(dev_sel))
    else:
        saved_dev = load_npz(folder, "dev_answers")
        saved_eval = load_npz(folder, "eval_answers")
        saved_rev = load_npz(folder, "reverse_answers")
        for k in dev_ans:
            require(np.array_equal(saved_dev[k], dev_ans[k]), f"dev_answers mismatch {k}")
            require(np.array_equal(saved_eval[k], eval_ans[k]), f"eval_answers mismatch {k}")
            require(np.array_equal(saved_rev[k], rev_ans[k]), f"reverse_answers mismatch {k}")
        dev_sel = json.loads((folder / "dev_selection.json").read_text())

    eval_preds, eval_states, refine = run_all_arms(
        eval_walks, dev_sel, "eval", folder, create, include_fine=True
    )
    idx = np.array(refine["subset_indices"], dtype=np.int64)
    kl_c = score.episode_kl_series(refine.pop("_coarse_pred"), eval_ans["true_P"][idx])
    kl_f = score.episode_kl_series(refine.pop("_fine_pred"), eval_ans["true_P"][idx])
    refine["max_kl_diff"] = float(np.max(np.abs(kl_c - kl_f)))
    eval_summary = score.summarize_eval(eval_preds, eval_states, eval_ans, refine)

    rev_preds, rev_states, _ = run_all_arms(
        rev_walks, dev_sel, "reverse", folder, create, include_fine=False
    )
    rev_summary = score.summarize_reverse(rev_preds, rev_states, rev_ans)

    return dict(
        tier="PRELIMINARY / EXPLORATORY",
        study="R-X8 · The Bird Returning to a River After a Flood",
        splits=dict(
            dev=dict(n=len(dev_walks), seed_start=world.DEV_SEED_START, per_mode=world.DEV_PER_MODE),
            eval=dict(n=len(eval_walks), seed_start=world.EVAL_SEED_START, per_mode=world.EVAL_PER_MODE),
            reverse=dict(n=len(rev_walks), seed_start=world.REVERSE_SEED_START, per_mode=world.REVERSE_PER_MODE),
        ),
        dev_selection=dev_sel,
        confirmatory=eval_summary,
        secondary_reverse_diagnostic=rev_summary,
    )


def verify_archive_lock(archive_dir, repo=ROOT):
    """Authenticate `receipts.sha256` and bind the executing checkout + clean HEAD +
    reconstructed source bundle digest strictly to `archive_dir/lock.json` BEFORE any
    split regeneration or replay runs.
    """
    require(manifest(archive_dir) == (archive_dir / "receipts.sha256").read_text(), "Archive manifest mismatch")
    archived = json.loads((archive_dir / "lock.json").read_text())
    current = lock(repo, archived["commit"])
    require(
        current["pre_run_bundle_sha256"] == archived["pre_run_bundle_sha256"],
        "Executing source bundle digest mismatch against archived lock.json",
    )
    require(current["files"] == archived["files"], "Executing scoped file digests mismatch")
    require(
        current["locked_physics_params"] == archived["locked_physics_params"],
        "Executing locked_physics_params mismatch",
    )
    return archived, current


def verify_full_replay(archive_dir, repo=ROOT):
    """Genuine full deterministic replay: bind executing checkout & clean HEAD to archived
    lock first, then rerun dev selection + all arms into a clean temporary folder and
    compare every generated array and JSON bit-for-bit against `archive_dir`.
    """
    verify_archive_lock(archive_dir, repo=repo)
    with tempfile.TemporaryDirectory() as tmp:
        replay_dir = Path(tmp) / "replay"
        replay_dir.mkdir()
        report = process(replay_dir, create=True)
        (replay_dir / "report.json").write_text(encode(report))

        # Compare every JSON and NPZ array bit-for-bit
        for name in ("dev_selection.json", "report.json"):
            require((replay_dir / name).read_text() == (archive_dir / name).read_text(), f"Replay JSON diff: {name}")
        archived_npz = sorted(p.name for p in archive_dir.glob("*.npz"))
        replayed_npz = sorted(p.name for p in replay_dir.glob("*.npz"))
        require(archived_npz == replayed_npz, "Replay NPZ file inventory mismatch")
        for fname in archived_npz:
            stem = fname[:-4]
            a_arr = load_npz(archive_dir, stem)
            r_arr = load_npz(replay_dir, stem)
            require(sorted(a_arr.keys()) == sorted(r_arr.keys()), f"Key mismatch in {fname}")
            for k in a_arr:
                require(np.array_equal(a_arr[k], r_arr[k]), f"Bit-level replay mismatch in {fname}:{k}")
    print(f"PASS locked genuine full deterministic replay ({len(archived_npz)} NPZ archives + JSON reports bit-exact)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--repo", type=Path, default=ROOT)
    ap.add_argument("--pin", type=str)
    ap.add_argument("--check", action="store_true", help="Execution-pin lock + manifest + summary recomputation check")
    ap.add_argument("--replay", action="store_true", help="Execution-pin lock + full deterministic bit-exact replay")
    args = ap.parse_args()

    if args.replay:
        verify_full_replay(args.folder, repo=args.repo)
        return

    if args.check:
        verify_archive_lock(args.folder, repo=args.repo)
        recomputed = encode(process(args.folder, create=False))
        require(recomputed == (args.folder / "report.json").read_text(), "Report recomputation mismatch")
        print("PASS execution-pin lock, manifest, and exact report recomputation")
        return

    require(args.pin is not None, "--pin required")
    t0 = time.monotonic()
    header = lock(args.repo, args.pin)
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder / "lock.json").write_text(encode(header))
    report = process(args.folder, create=True)
    (args.folder / "report.json").write_text(encode(report))
    (args.folder / "receipts.sha256").write_text(manifest(args.folder))
    elapsed = time.monotonic() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    runtime_rec = dict(
        seconds=round(elapsed, 3),
        peak_rss_native=rss,
        verdict=report["confirmatory"]["verdict"],
        all_gates_passed=report["confirmatory"]["all_gates_passed"],
    )
    (args.folder / "runtime.json").write_text(encode(runtime_rec))
    print(encode(runtime_rec), end="")


if __name__ == "__main__":
    main()
