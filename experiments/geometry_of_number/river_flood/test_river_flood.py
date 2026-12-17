"""Unit, physics-invariance, and regression tests for R-X8 (disjoint test seeds 190001+ only).
Must pass identically under both `python3 -B` and `python3 -B -O` (zero assert-only checks).
"""
from pathlib import Path
import tempfile
import numpy as np

from . import baselines, physics, run, score, world
from .world import require


def test_response_s3_continuity_and_bounds():
    ks = np.array([0.0, 1e-6, 0.01999, 0.02, 0.02001, 0.5, 2.0, 10.0])
    rs = physics.response_s3(ks)
    require(np.isfinite(rs).all(), "Nonfinite R_S3")
    require(rs[0] == 0.0 and np.all(rs[1:] > 0.0) and np.all(rs < 1.0), "R_S3 bounds")
    require(abs(rs[2] - rs[3]) < 1e-5 and abs(rs[3] - rs[4]) < 1e-5, "R_S3 seam jump")
    require(np.all(np.diff(rs) > 0.0), "R_S3 not strictly increasing")


def test_maintenance_cost_derivative():
    k_obs, r = 1.5, 12.0
    eps = 1e-6
    for k in (0.1, 1.0, 4.0):
        fd = (physics.maintenance_cost(k + eps, k_obs, r) - physics.maintenance_cost(k - eps, k_obs, r)) / (2.0 * eps)
        exact = 2.0 * k / (r * float(physics.response_s3(k + k_obs)))
        require(abs(fd - exact) < 1e-9, f"Maintenance derivative mismatch at k={k}: {fd} vs {exact}")


def test_disjoint_splits_and_valid_walks():
    w1, a1 = world.generate_split(190001, 2, reverse=False)
    w2, a2 = world.generate_split(190101, 2, reverse=False)
    w3, a3 = world.generate_split(190201, 2, reverse=True)
    world.assert_disjoint(("t1", w1, a1), ("t2", w2, a2), ("t3", w3, a3))
    caught = False
    try:
        world.assert_disjoint(("t1", w1, a1), ("dup", w1, a1))
    except ValueError:
        caught = True
    require(caught, "Overlap check failed to raise")


def test_living_physics_capital_conservation_and_interventions():
    walks, _ = world.generate_split(190301, 1, reverse=False)
    live = physics.simulate_living(walks, mode="live", substeps=12)
    ungated = physics.simulate_living(walks, mode="ungated_clr", substeps=12)
    restored = physics.simulate_living(walks, mode="restored_k", substeps=12)
    scrambled = physics.simulate_living(walks, mode="scrambled_k", substeps=12)
    mean_k = physics.simulate_living(walks, mode="mean_matched_k", substeps=12)
    frozen_k = physics.simulate_living(walks, mode="frozen_k", substeps=12)
    frozen_q = physics.simulate_living(walks, mode="frozen_q", substeps=12)

    # Exact within-stage capital monotonicity & end-to-end work/capital conservation (P1.2)
    require(live["min_dF_stages"].min() >= -1e-7, f"Manifold dF violation: {live['min_dF_stages']}")
    require(float(live["min_dF_posture"]) >= -1e-12, f"Posture dF violation: {live['min_dF_posture']}")
    require(float(live["man_balance_err"]) < 1e-10, f"Manifold balance err: {live['man_balance_err']}")
    require(float(live["post_balance_err"]) < 1e-12, f"Posture balance err: {live['post_balance_err']}")
    require(float(np.max(np.abs(live["total_man_intervention_work"]))) == 0.0, "Nonzero live intervention work")
    require(float(np.max(np.abs(live["total_post_ext_work"]))) > 0.1, "Posture work missing")

    # Bit-exact inverse restoration
    require(np.array_equal(live["pred"], restored["pred"]), "Restored arm differed from live")
    require(np.array_equal(live["Q_end"], restored["Q_end"]), "Restored Q_end differed")

    # P0.2 regression: intervention occurs AFTER completing transition 44 (modifies K only,
    # leaving Q and psi unchanged for forecasting transition 45) -> pred[:, :46] identical, pred[:, 46:] diverges
    require(np.array_equal(live["pred"][:, :46], scrambled["pred"][:, :46]), "Scrambled leaked before t=46")
    require(np.array_equal(live["pred"][:, :46], mean_k["pred"][:, :46]), "Mean-matched leaked before t=46")
    require(np.max(np.abs(live["pred"][:, 46:] - scrambled["pred"][:, 46:])) > 1e-3, "Scrambled had no effect")
    require(np.max(np.abs(live["pred"][:, 46:] - mean_k["pred"][:, 46:])) > 1e-3, "Mean-matched had no effect")

    # Matched ungated_clr must differ from live
    require(np.max(np.abs(live["pred"] - ungated["pred"])) > 1e-3, "Ungated CLR had no effect")

    # Frozen controls check
    require(np.all(frozen_k["K_end"] == 0.0), "Frozen-K mutated bonds")
    require(np.array_equal(frozen_q["Q_pre"], frozen_q["Q_end"]), "Frozen-Q moved spins")


def test_noncontiguous_episode_id_refinement_regression():
    """P0.1 regression: running a noncontiguous subset with original `episode_ids` must match
    the full-batch `live` run bit-for-bit on those episodes!
    """
    walks, _ = world.generate_split(190351, 2, reverse=False)  # 8 episodes
    full = physics.simulate_living(walks, mode="live", substeps=12)
    idx = np.array([1, 4, 7], dtype=np.int64)
    sub = physics.simulate_living(walks[idx], mode="live", substeps=12, episode_ids=idx)
    require(np.array_equal(full["pred"][idx], sub["pred"]), "Noncontiguous subset pred mismatch")
    require(np.array_equal(full["Q_end"][idx], sub["Q_end"]), "Noncontiguous subset Q_end mismatch")
    require(np.array_equal(full["K_end"][idx], sub["K_end"]), "Noncontiguous subset K_end mismatch")


def test_strict_online_causality():
    """Altering future steps walks[:, t0+1:] must NOT alter pred[:, :t0+1] for any reader."""
    walks, _ = world.generate_split(190401, 1, reverse=False)
    walks_alt = walks.copy()
    t0 = 35
    for t in range(t0 + 1, walks.shape[1]):
        walks_alt[:, t] = (walks_alt[:, t - 1] + 3) % world.N

    for name, fn in [
        ("live", lambda w: physics.simulate_living(w, mode="live", substeps=6)["pred"]),
        ("ungated_clr", lambda w: physics.simulate_living(w, mode="ungated_clr", substeps=6)["pred"]),
        ("hebbian", lambda w: physics.simulate_living(w, mode="hebbian", substeps=6)["pred"]),
        ("ewma_counts", lambda w: baselines.run_ewma_counts(w, alpha=0.05, smooth=0.25)),
        ("sliding_counts", lambda w: baselines.run_sliding_counts(w, window=20, smooth=0.25)),
        ("diffusion_kernel", lambda w: baselines.run_diffusion_kernel(w, alpha=0.05, tau=1.5, smooth=0.25)),
        ("spectral_counts", lambda w: baselines.run_spectral_counts(w, alpha_adj=0.0, alpha_post=0.2, beta_gain=2.5)),
    ]:
        p1 = fn(walks)
        p2 = fn(walks_alt)
        require(np.array_equal(p1[:, :t0 + 1], p2[:, :t0 + 1]), f"Future leakage detected in {name}")


def test_stratified_studentized_bootstrap_and_holm():
    recs = [{"p_raw": 0.002}, {"p_raw": 0.03}, {"p_raw": 0.01}]
    score.holm_bonferroni(recs)
    require(abs(recs[0]["p_holm"] - 0.006) < 1e-12, "Holm rank 0")
    require(abs(recs[2]["p_holm"] - 0.02) < 1e-12, "Holm rank 1")
    require(abs(recs[1]["p_holm"] - 0.03) < 1e-12, "Holm rank 2")

    # Deterministic stratified studentized bootstrap check with realistic nonzero variance
    rng = np.random.default_rng(777)
    d = np.concatenate([
        rng.normal(0.20, 0.04, size=40),
        rng.normal(0.15, 0.04, size=40),
        rng.normal(0.10, 0.04, size=40),
        rng.normal(-0.05, 0.01, size=40),
    ])
    st = np.repeat(np.arange(4), 40)
    r1 = score.paired_test(d, 42, strata=st, n_boot=5000)
    r2 = score.paired_test(d, 42, strata=st, n_boot=5000)
    require(r1 == r2, "Non-deterministic paired_test")
    require(r1["stratified"] and r1["p_raw"] < 0.001, "Paired test failed on positive signal")
    require(r1["ci95"][0] > 0.0 and r1["ci95"][0] < r1["mean_diff"] < r1["ci95"][1], "Invalid studentized CI")

    # P1.1 regression: heterogeneous-stratum composite zero-mean null (3 positive + 1 strictly negative)
    # Must NOT suffer sign-flip variance inflation; empirical type-I rate at alpha=0.05 stays calibrated.
    null_rng = np.random.default_rng(12345)
    rejects = 0
    trials = 120
    for k in range(trials):
        g0 = null_rng.normal(0.10, 0.05, size=40)
        g1 = null_rng.normal(0.10, 0.05, size=40)
        g2 = null_rng.normal(0.10, 0.05, size=40)
        g3 = null_rng.uniform(-0.34, -0.26, size=40)  # strictly negative, mean = -0.30 -> pooled E[d] = 0
        dn = np.concatenate([g0, g1, g2, g3])
        res = score.paired_test(dn, 900 + k, strata=st, n_boot=1000)
        if res["p_raw"] < 0.05:
            rejects += 1
    rate = rejects / trials
    require(0.01 <= rate <= 0.12, f"Heterogeneous composite null miscalibrated: reject rate={rate:.3f}")

    # Degenerate zero-diff and zero-variance checks
    r_zero = score.paired_test(np.zeros(20), 43, n_boot=500)
    require(r_zero["p_raw"] == 1.0 and r_zero["t_stat"] == 0.0, "Zero diff should yield p=1")
    r_const = score.paired_test(np.full(20, 0.25), 44, n_boot=500)
    require(r_const["p_raw"] == 1.0 / 501.0 and r_const["t_stat"] is None, "Constant nonzero diff handling failed")


def test_execution_pin_binding():
    """P1.5 regression: lock() must reject `--repo` outside executing ROOT, and
    verify_archive_lock() must reject a real non-HEAD commit (HEAD~1) with ValueError
    BEFORE entering process().
    """
    import subprocess
    prev_commit = subprocess.check_output(["git", "-C", str(run.ROOT), "rev-parse", "HEAD~1"]).decode().strip()

    with tempfile.TemporaryDirectory() as tmp:
        bad_repo = Path(tmp)
        caught_repo = False
        try:
            run.lock(bad_repo, prev_commit)
        except ValueError:
            caught_repo = True
        require(caught_repo, "lock() accepted --repo different from executing ROOT")

        # Archive pointing at a valid non-HEAD ancestor commit must fail verify_archive_lock with ValueError
        arch = bad_repo / "arch"
        arch.mkdir()
        (arch / "lock.json").write_text(run.encode(dict(
            commit=prev_commit,
            files={},
            pre_run_bundle_sha256="0" * 64,
            locked_physics_params=physics.LOCKED_PARAMS,
        )))
        (arch / "receipts.sha256").write_text(run.manifest(arch))
        caught_pin = False
        try:
            run.verify_archive_lock(arch, repo=run.ROOT)
        except ValueError:
            caught_pin = True
        require(caught_pin, "verify_archive_lock() failed to reject non-HEAD commit")


def main():
    test_response_s3_continuity_and_bounds()
    test_maintenance_cost_derivative()
    test_disjoint_splits_and_valid_walks()
    test_living_physics_capital_conservation_and_interventions()
    test_noncontiguous_episode_id_refinement_regression()
    test_strict_online_causality()
    test_stratified_studentized_bootstrap_and_holm()
    test_execution_pin_binding()
    print("PASS all R-X8 unit, conservation, noncontiguous-refinement, statistical, pin-binding, and causality tests")


if __name__ == "__main__":
    main()
