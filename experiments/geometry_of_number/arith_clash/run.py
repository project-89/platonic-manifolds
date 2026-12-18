"""Git-locked confirmatory runner, summary checker, and full deterministic replay verifier for R-X9."""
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
    Path("experiments/geometry_of_number/arith_clash"),
    Path("experiments/geometry_of_number/arith_clash_proof"),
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
    """Verify `--repo` resolves to executing checkout `ROOT`, HEAD matches `commit`,
    and both scoped experiment & Lean proof directories are 100% clean.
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


def _get_or_run(folder, name, fn, create):
    if create:
        res = fn()
        save_npz(folder, name, res)
    return load_npz(folder, name)


def _subset_public(pub, idx):
    return dict(
        N=pub["N"],
        n_ops=pub["n_ops"],
        world_ids=pub["world_ids"][idx],
        obs_edges=pub["obs_edges"][idx],
    )


def _subset_answers(ans, idx):
    return {
        k: (v if k == "N" else v[idx])
        for k, v in ans.items()
    }


def process(folder, create):
    splits = world.generate_all_splits()

    # Save or verify exact deterministic split ground-truth archives
    for name, (pub, ans) in splits.items():
        if create:
            save_npz(folder, f"{name}_public", pub)
            save_npz(folder, f"{name}_answers", ans)
        else:
            sp = load_npz(folder, f"{name}_public")
            sa = load_npz(folder, f"{name}_answers")
            for k in pub:
                require(np.array_equal(sp[k], pub[k]), f"{name}_public mismatch on {k}")
            for k in ans:
                require(np.array_equal(sa[k], ans[k]), f"{name}_answers mismatch on {k}")

    # Dev hyperparameter selection (STRICTLY on dev_f13 + dev_f19)
    if create:
        dev_sel = baselines.select_dev_hyperparameters(splits, physics, score)
        (folder / "dev_selection.json").write_text(encode(dev_sel))
    else:
        dev_sel = json.loads((folder / "dev_selection.json").read_text())

    p_ung = dev_sel["ungated_clr"]["params"]
    p_hf = dev_sel["huber_flow"]["params"]
    p_tf = dev_sel["tukey_flow"]["params"]
    p_hi = dev_sel["huber_irls_procrustes"]["params"]
    p_ti = dev_sel["tukey_irls_procrustes"]["params"]

    # ── SPLIT A: 60 Corrupted Prime Fields (30 F_13 + 30 F_19) across 17 arms ──
    split_a_arms = (
        "live",
        *score.CLASSICAL_BASELINES,
        *score.ABLATED_LATTICE_CONTROLS,
        *score.MEMORYLESS_FLOW_RIVALS,
        *score.INTERVENTION_ARMS,
    )
    split_a_states = {arm: {} for arm in split_a_arms}
    split_a_metrics = {arm: {} for arm in split_a_arms}

    n_res_a = physics.LOCKED_PARAMS["split_a"]["n_restarts"]
    for fld, seed_off in (("f13", 0), ("f19", 1)):
        pub, ans = splits[f"eval_a_{fld}"]
        arm_fns = dict(
            live=lambda p=pub: physics.run_split_a_arm(p, mode="live", check_capital=True),
            transition_table=lambda p=pub: baselines.run_transition_table(p),
            spectral_procrustes=lambda p=pub: baselines.run_spectral_procrustes(p, D=6),
            fixed_alt_procrustes=lambda p=pub, o=seed_off: baselines.run_alt_procrustes(
                p, D=6, weight_mode="fixed", n_restarts=n_res_a, seed_tag=300 + o
            ),
            huber_irls_procrustes=lambda p=pub, o=seed_off: baselines.run_alt_procrustes(
                p, D=6, weight_mode="huber", n_restarts=n_res_a, seed_tag=310 + o, **p_hi
            ),
            tukey_irls_procrustes=lambda p=pub, o=seed_off: baselines.run_alt_procrustes(
                p, D=6, weight_mode="tukey", n_restarts=n_res_a, seed_tag=320 + o, **p_ti
            ),
            frozen_k=lambda p=pub: physics.run_split_a_arm(p, mode="frozen_k"),
            ungated_clr=lambda p=pub: physics.run_split_a_arm(p, mode="ungated_clr", **p_ung),
            flat_living=lambda p=pub: physics.run_split_a_arm(p, mode="flat_living"),
            abelian_so2=lambda p=pub: physics.run_split_a_arm(p, mode="abelian_so2"),
            frozen_r=lambda p=pub: physics.run_split_a_arm(p, mode="frozen_r"),
            frozen_q=lambda p=pub: physics.run_split_a_arm(p, mode="frozen_q"),
            huber_flow=lambda p=pub: physics.run_split_a_arm(p, mode="huber_flow", **p_hf),
            tukey_flow=lambda p=pub: physics.run_split_a_arm(p, mode="tukey_flow", **p_tf),
            live_fork=lambda p=pub: physics.run_split_a_arm(p, mode="live_fork"),
            preserved_k_held=lambda p=pub: physics.run_split_a_arm(p, mode="preserved_k_held"),
            scrambled_k_held=lambda p=pub: physics.run_split_a_arm(p, mode="scrambled_k_held"),
            restored_k=lambda p=pub: physics.run_split_a_arm(p, mode="restored_k"),
        )
        for arm in split_a_arms:
            rec = _get_or_run(folder, f"eval_a_{fld}_{arm}", arm_fns[arm], create)
            split_a_states[arm][fld] = rec
            if arm == "transition_table":
                split_a_metrics[arm][fld] = score.score_transition_table(rec, pub, ans)
            else:
                split_a_metrics[arm][fld] = score.score_continuous_batch(rec, pub, ans)

    # ── Step-halving refinement on explicit noncontiguous subset (4 F_13 + 4 F_19 worlds) ──
    ref_idx = np.array([0, 7, 14, 21], dtype=np.int64)
    coarse_eval_diffs = []
    fine_min_dFs = []
    c_arith, f_arith = [], []
    c_hal, f_hal = [], []
    c_comm, f_comm = [], []

    for fld in ("f13", "f19"):
        pub, ans = splits[f"eval_a_{fld}"]
        sub_pub = _subset_public(pub, ref_idx)
        sub_ans = _subset_answers(ans, ref_idx)
        coarse_sub = _get_or_run(
            folder,
            f"refine_{fld}_coarse",
            lambda p=sub_pub: physics.run_split_a_arm(p, mode="live", check_capital=False),
            create,
        )
        fine_sub = _get_or_run(
            folder,
            f"refine_{fld}_fine",
            lambda p=sub_pub: physics.run_split_a_arm(
                p,
                mode="live",
                dt=physics.LOCKED_PARAMS["refinement_dt"],
                steps=physics.LOCKED_PARAMS["refinement_steps"],
                check_capital=True,
            ),
            create,
        )
        eval_live = split_a_states["live"][fld]
        for arr in ("Q", "R", "K"):
            coarse_eval_diffs.append(float(np.max(np.abs(coarse_sub[arr] - eval_live[arr][ref_idx]))))
        fine_min_dFs.append(float(fine_sub["min_dF_all"]))

        m_c = score.score_continuous_batch(
            dict(Q=eval_live["Q"][ref_idx], R=eval_live["R"][ref_idx], W=eval_live["W"][ref_idx]),
            sub_pub,
            sub_ans,
        )
        m_f = score.score_continuous_batch(fine_sub, sub_pub, sub_ans)
        c_arith.append(m_c["arith_acc"])
        f_arith.append(m_f["arith_acc"])
        c_hal.append(m_c["held_align"])
        f_hal.append(m_f["held_align"])
        c_comm.append(m_c["comm_err"])
        f_comm.append(m_f["comm_err"])

    c_arith_v = np.concatenate(c_arith)
    f_arith_v = np.concatenate(f_arith)
    c_hal_v = np.concatenate(c_hal)
    f_hal_v = np.concatenate(f_hal)
    c_comm_v = np.concatenate(c_comm)
    f_comm_v = np.concatenate(f_comm)

    refine_info = dict(
        subset_world_ids_per_field=ref_idx.tolist(),
        dt_coarse=physics.LOCKED_PARAMS["split_a"]["dt"],
        steps_coarse=physics.LOCKED_PARAMS["split_a"]["steps"],
        dt_fine=physics.LOCKED_PARAMS["refinement_dt"],
        steps_fine=physics.LOCKED_PARAMS["refinement_steps"],
        coarse_vs_eval_max_diff=max(coarse_eval_diffs),
        fine_min_dF_all=min(fine_min_dFs),
        mean_coarse_arith_acc=float(np.mean(c_arith_v)),
        mean_fine_arith_acc=float(np.mean(f_arith_v)),
        abs_mean_arith_acc_diff=float(abs(np.mean(c_arith_v) - np.mean(f_arith_v))),
        max_world_arith_acc_diff=float(np.max(np.abs(c_arith_v - f_arith_v))),
        mean_coarse_held_align=float(np.mean(c_hal_v)),
        mean_fine_held_align=float(np.mean(f_hal_v)),
        abs_mean_held_align_diff=float(abs(np.mean(c_hal_v) - np.mean(f_hal_v))),
        mean_coarse_comm_err=float(np.mean(c_comm_v)),
        mean_fine_comm_err=float(np.mean(f_comm_v)),
        abs_mean_comm_err_diff=float(abs(np.mean(c_comm_v) - np.mean(f_comm_v))),
    )

    # ── SPLIT B: Prime vs Composite Dimensionality Spectroscopy (Z_15 vs F_17) ──
    split_b_states = dict(z15={}, f17={})
    split_b_metrics = dict(z15={}, f17={})
    for ring, mods in (("z15", (3, 5)), ("f17", ())):
        pub, ans = splits[f"eval_b_{ring}"]
        for D in physics.LOCKED_PARAMS["split_b"]["dims"]:
            rec = _get_or_run(
                folder,
                f"eval_b_{ring}_so{D}",
                lambda p=pub, d=D: physics.run_split_b_dim(p, d, check_capital=True),
                create,
            )
            split_b_states[ring][D] = rec
            split_b_metrics[ring][D] = score.score_continuous_batch(rec, pub, ans, compute_crt_mods=mods)

    # ── SPLIT C: Emergent Multi-Prime Ordering 2 < 3 < 5 on F_7 ──
    pub_c, ans_c = splits["eval_c_f7"]
    split_c_states = {}
    split_c_metrics = {}
    for D in physics.LOCKED_PARAMS["split_c"]["dims"]:
        rec = _get_or_run(
            folder,
            f"eval_c_f7_so{D}",
            lambda d=D: physics.run_split_c_dim(pub_c, d, check_capital=True),
            create,
        )
        split_c_states[D] = rec
        split_c_metrics[D] = score.score_continuous_batch(rec, pub_c, ans_c)

    confirmatory = score.evaluate_all_gates(
        split_a_metrics=split_a_metrics,
        split_a_states=split_a_states,
        refine_info=refine_info,
        split_b_metrics=split_b_metrics,
        split_b_states=split_b_states,
        split_c_metrics=split_c_metrics,
        split_c_states=split_c_states,
        split_c_answers=ans_c,
    )

    return dict(
        tier="PRELIMINARY / EXPLORATORY",
        study="R-X9 · Arithmetic Curvature: The Clash of Addition and Multiplication on a Living Gauge Lattice",
        splits=dict(
            dev=dict(f13=world.DEV_PER_FIELD, f19=world.DEV_PER_FIELD),
            eval_a=dict(f13=world.EVAL_A_PER_FIELD, f19=world.EVAL_A_PER_FIELD),
            eval_b=dict(z15=world.EVAL_B_PER_RING, f17=world.EVAL_B_PER_RING),
            eval_c=dict(f7_multi=world.EVAL_C_N_WORLDS),
        ),
        dev_selection=dev_sel,
        confirmatory=confirmatory,
    )


def verify_archive_lock(archive_dir, repo=ROOT):
    """Authenticate `receipts.sha256` and bind executing checkout + clean HEAD +
    reconstructed source bundle digest strictly to `archive_dir/lock.json` BEFORE
    entering `process()` in either `--check` or `--replay`.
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
    lock first, then rerun dev selection + all splits/arms into a clean temporary folder and
    compare every generated JSON and NPZ array bit-for-bit against `archive_dir`.
    """
    verify_archive_lock(archive_dir, repo=repo)
    with tempfile.TemporaryDirectory() as tmp:
        replay_dir = Path(tmp) / "replay"
        replay_dir.mkdir()
        report = process(replay_dir, create=True)
        (replay_dir / "report.json").write_text(encode(report))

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
                a_v, r_v = a_arr[k], r_arr[k]
                require(a_v.shape == r_v.shape and a_v.dtype == r_v.dtype,
                        f"Shape/dtype replay mismatch in {fname}:{k}")
                require(
                    np.ascontiguousarray(a_v).tobytes() == np.ascontiguousarray(r_v).tobytes(),
                    f"Literal bit-level replay mismatch in {fname}:{k}",
                )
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
        gates_passed=report["confirmatory"]["gates_passed"],
        gates_total=report["confirmatory"]["gates_total"],
        all_gates_passed=report["confirmatory"]["all_gates_passed"],
    )
    (args.folder / "runtime.json").write_text(encode(runtime_rec))
    print(encode(runtime_rec), end="")


if __name__ == "__main__":
    main()
