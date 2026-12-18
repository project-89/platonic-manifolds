"""Unit and regression test suite for R-X9 (`arith_clash`).

Every check uses `require()` rather than bare `assert` so tests execute identically under
both `python -B` and `python -B -O`. Installs a strict production-seed guard around
`world._generate_one_world` so sealed confirmatory worlds (`910000..949999`) are NEVER
instantiated during unit testing.
"""
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.integrate import quad
from scipy.special import ive

from . import baselines, physics, run, score, world
from .world import require

TEST_SEEDS = dict(
    dev_f13_start=801000,
    dev_f19_start=801100,
    eval_a_f13_start=801200,
    eval_a_f19_start=801300,
    eval_b_z15_start=801400,
    eval_b_f17_start=801500,
    eval_c_f7_start=801600,
    eval_c_perm_seed=801999,
)


def _is_production_seed(seed):
    s = int(seed)
    return 910000 <= s <= 949999


def test_split_seals_and_disjointness():
    # 1. Verify production seed ranges strictly via metadata arithmetic (zero world instantiation!)
    world.assert_seed_ranges_disjoint(world.PRODUCTION_SEEDS)

    # 2. Verify full world-generation & disjointness invariants using strictly test-only seeds
    splits = world.generate_all_splits(seed_cfg=TEST_SEEDS)
    b_z15_obs = int(round(world.SPLIT_B_FRAC_OBS * 15))
    b_f17_obs = int(round(world.SPLIT_B_FRAC_OBS * 17))
    expected = {
        "dev_f13": (10, 13, 2, 14, 2),
        "dev_f19": (10, 19, 2, 20, 3),
        "eval_a_f13": (30, 13, 2, 14, 2),
        "eval_a_f19": (30, 19, 2, 20, 3),
        "eval_b_z15": (16, 15, 2, b_z15_obs, 15 - b_z15_obs),
        "eval_b_f17": (16, 17, 2, b_f17_obs, 17 - b_f17_obs),
        "eval_c_f7": (32, 7, 4, 6, 1),
    }

    require(set(splits.keys()) == set(expected.keys()), "Unexpected split keys")
    for name, (W, N, n_ops, m_obs, m_held) in expected.items():
        pub, ans = splits[name]
        require(int(pub["N"]) == N and int(ans["N"]) == N, f"N mismatch in {name}")
        require(pub["obs_edges"].shape == (W, n_ops, m_obs, 2), f"obs shape mismatch in {name}")
        require(ans["held_edges"].shape == (W, n_ops, m_held, 2), f"held shape mismatch in {name}")
        require(not any(_is_production_seed(s) for s in ans["seeds"].tolist()),
                f"Production seed leaked into test fixture {name}")

    gs_c = splits["eval_c_f7"][1]["gs"]
    for row in gs_c:
        require(sorted(row.tolist()) == [2, 3, 5], f"Invalid Split C multipliers: {row}")
    require(len({tuple(r.tolist()) for r in gs_c}) >= 4, "Split C multipliers must be scrambled")


def test_maintenance_u_and_derivative():
    r_clr = 4.6
    ks = np.array([1e-6, 1e-3, 0.05, 0.5, 1.5, 5.0, 12.0, 20.0], dtype=np.float64)
    u_gl = physics.maintenance_u(ks, r_clr)
    u_q = np.array([
        quad(
            lambda s: 4.0 / r_clr if s < 1e-10 else 2.0 * s / (r_clr * (ive(1, s) / ive(0, s))),
            0.0,
            float(k),
            epsabs=1e-13,
            epsrel=1e-13,
        )[0]
        for k in ks
    ])
    err = float(np.max(np.abs(u_gl - u_q)))
    require(err < 1e-12, f"maintenance_u quadrature error too large: {err}")

    # Exact derivative U_r'(k) == 2k / (r * R_0(k)) (central difference at optimal h = 1e-5)
    k_mid = np.array([0.2, 1.0, 3.0, 8.0], dtype=np.float64)
    h = 1e-5
    num_d = (physics.maintenance_u(k_mid + h, r_clr) - physics.maintenance_u(k_mid - h, r_clr)) / (2.0 * h)
    ana_d = 2.0 * k_mid / (r_clr * physics.response_r0(k_mid))
    d_err = float(np.max(np.abs(num_d - ana_d)))
    require(d_err < 1e-9, f"maintenance_u derivative mismatch: {d_err}")


def test_cayley_orthogonality():
    rng = np.random.default_rng(800101)
    for D in (2, 3, 6, 7, 9):
        A = rng.normal(size=(8, D, D))
        Om = 0.5 * (A - np.swapaxes(A, -1, -2))
        C = physics.cayley_batch(Om, alpha=0.17)
        o_err = float(np.max(np.abs(np.swapaxes(C, -1, -2) @ C - np.eye(D))))
        d_err = float(np.max(np.abs(np.linalg.det(C) - 1.0)))
        require(o_err < 1e-13, f"Cayley orthogonality failed for D={D}: {o_err}")
        require(d_err < 1e-13, f"Cayley det=+1 failed for D={D}: {d_err}")


def test_living_single_component_ablations():
    """P0.1 regression: verify `flat_living`, `frozen_q`, `frozen_r`, `abelian_so2`, and `live`
    ALL genuinely evolve their Foundation CLR bonds (`max |K - 1| > 0.01`), while strictly
    freezing ONLY their targeted sector (`R == I`, `Q == Q_0`, `R == R_0`, or `K == 1`).
    """
    pub, _ = world.generate_ring_batch(13, [3], 0.85, 0.25, range(800150, 800154))
    kw = dict(steps=25, dt=0.04, n_restarts=2, init_seed_tag=815, select_best=False)
    Q0_6, R0_6 = physics._init_states(pub["world_ids"], 13, 6, 2, 2, flat=False, init_seed_tag=815)
    R0_6_stack = np.stack(R0_6, axis=1)

    r_live = physics.simulate_batch(pub, D=6, mode="live", **kw)
    r_flat = physics.simulate_batch(pub, D=6, mode="flat_living", **kw)
    r_fq = physics.simulate_batch(pub, D=6, mode="frozen_q", **kw)
    r_fr = physics.simulate_batch(pub, D=6, mode="frozen_r", **kw)
    r_fk = physics.simulate_batch(pub, D=6, mode="frozen_k", **kw)
    r_so2 = physics.simulate_batch(pub, D=2, mode="live", **kw)

    for name, rec in (("live", r_live), ("flat_living", r_flat), ("frozen_q", r_fq),
                      ("frozen_r", r_fr), ("abelian_so2", r_so2)):
        k_move = float(np.max(np.abs(rec["K"] - 1.0)))
        require(k_move > 0.01, f"Living ablation {name} failed to move CLR bonds (max |K-1|={k_move})")

    # frozen_k MUST keep K == 1 while moving Q and R
    require(float(np.max(np.abs(r_fk["K"] - 1.0))) == 0.0, "frozen_k mutated K")
    require(float(np.max(np.abs(r_fk["Q"] - Q0_6))) > 0.01, "frozen_k failed to move Q")
    require(float(np.max(np.abs(r_fk["R"] - R0_6_stack))) > 0.01, "frozen_k failed to move R")

    # flat_living MUST keep R == I while moving Q and K
    eye6 = np.broadcast_to(np.eye(6), r_flat["R"].shape)
    require(np.array_equal(r_flat["R"], eye6), "flat_living moved R away from identity")
    require(float(np.max(np.abs(r_flat["Q"] - Q0_6))) > 0.01, "flat_living failed to move Q")

    # frozen_q MUST keep Q == Q0 while moving R and K
    require(np.array_equal(r_fq["Q"], Q0_6), "frozen_q moved Q")
    require(float(np.max(np.abs(r_fq["R"] - R0_6_stack))) > 0.01, "frozen_q failed to move R")

    # frozen_r MUST keep R == R0 while moving Q and K
    require(np.array_equal(r_fr["R"], R0_6_stack), "frozen_r moved R")
    require(float(np.max(np.abs(r_fr["Q"] - Q0_6))) > 0.01, "frozen_r failed to move Q")


def test_capital_ascent_and_noncontig_subset():
    pub, _ = world.generate_ring_batch(13, [3], 0.85, 0.25, range(800200, 800208))
    r_full = physics.simulate_batch(
        pub, D=6, mode="live", steps=180, dt=0.04, n_restarts=3, init_seed_tag=801, check_capital=True
    )
    require(float(r_full["min_dF_all"]) >= -1e-7, f"Capital dropped: {r_full['min_dF_all']}")
    require(float(r_full["balance_err"]) < 1e-11, f"Capital balance err: {r_full['balance_err']}")
    require(float(r_full["ortho_err"]) < 1e-12, f"SO(6) ortho err: {r_full['ortho_err']}")
    require(float(r_full["det_err"]) < 1e-12, f"SO(6) det err: {r_full['det_err']}")
    require(float(r_full["norm_err"]) < 1e-12, f"S^5 norm err: {r_full['norm_err']}")

    # Noncontiguous subset must reproduce full batch BIT-FOR-BIT
    idx = np.array([1, 4, 7], dtype=np.int64)
    sub_pub = dict(N=pub["N"], n_ops=pub["n_ops"], world_ids=pub["world_ids"][idx], obs_edges=pub["obs_edges"][idx])
    r_sub = physics.simulate_batch(
        sub_pub, D=6, mode="live", steps=180, dt=0.04, n_restarts=3, init_seed_tag=801, check_capital=True
    )
    for k in ("Q", "R", "K", "F_end"):
        diff = float(np.max(np.abs(r_full[k][idx] - r_sub[k])))
        require(diff == 0.0, f"Noncontiguous subset diverged on {k}: {diff}")


def test_interventions_timing_and_restoration():
    """P1.1 regression: verify matched pre-intervention restart selection (`select_best=True`
    via `run_split_a_arm`) across `live_fork`, `preserved_k_held`, and `scrambled_k_held`,
    exact sorted-K multiset equality, AND bit-exact `restored_k == live`!
    """
    pub, _ = world.generate_ring_batch(13, [3], 0.85, 0.25, range(800300, 800305))
    # Use short horizon with intervention_step=80 via simulate_batch matching run_split_a_arm logic
    base_kw = dict(D=6, steps=160, dt=0.04, gamma1=0.2, gamma2=1.5, eta_R=1.2, eta_K=0.25,
                   r_clr=4.6, K_init=1.0, n_restarts=5, init_seed_tag=802, select_best=True)
    live = physics.simulate_batch(pub, mode="live", **base_kw)
    rest = physics.simulate_batch(pub, mode="restored_k", intervention_step=80, select_at_intervention=False, **base_kw)
    fork = physics.simulate_batch(pub, mode="live_fork", intervention_step=80, select_at_intervention=True, **base_kw)
    pres = physics.simulate_batch(pub, mode="preserved_k_held", intervention_step=80, select_at_intervention=True, **base_kw)
    scr = physics.simulate_batch(pub, mode="scrambled_k_held", intervention_step=80, select_at_intervention=True, **base_kw)

    # 1. Matched causal fork MUST select the exact same restart and identical pre-intervention states
    for arr in ("best_restart", "Q_at_int", "R_at_int", "K_at_int", "F_at_int"):
        require(np.array_equal(fork[arr], pres[arr]), f"Fork pre-int mismatch live_fork vs pres on {arr}")
        require(np.array_equal(fork[arr], scr[arr]), f"Fork pre-int mismatch live_fork vs scr on {arr}")

    # 2. Selected `preserved_k_held` and `scrambled_k_held` MUST share exact per-operator sorted K
    for w in range(pres["K"].shape[0]):
        for op in range(pres["K"].shape[1]):
            require(
                np.array_equal(np.sort(pres["K"][w, op]), np.sort(scr["K"][w, op])),
                "Selected scrambled_k_held altered marginal bond distribution!",
            )
    require(float(np.max(np.abs(pres["Q"] - scr["Q"]))) > 1e-4, "scrambled_k_held failed to perturb Q")

    # 3. `restored_k` MUST match `live` bit-for-bit across final Q, R, K, selected restart & all F_end
    for arr in ("Q", "R", "K", "best_restart", "F_end", "F_end_all"):
        diff = float(np.max(np.abs(rest[arr] - live[arr])))
        require(diff == 0.0, f"restored_k failed bit-exact identity on {arr}: {diff}")


def test_huber_and_tukey_flow_ascent():
    pub, _ = world.generate_ring_batch(13, [3], 0.85, 0.25, range(800400, 800403))
    for mode, delta in (("huber_flow", 0.35), ("tukey_flow", 1.2)):
        res = physics.simulate_batch(
            pub, D=6, mode=mode, m_delta=delta, steps=120, dt=0.04, n_restarts=2,
            init_seed_tag=803, check_capital=True,
        )
        require(float(res["min_dF_all"]) >= -1e-6, f"{mode} objective dropped: {res['min_dF_all']}")
        require(float(res["ortho_err"]) < 1e-12, f"{mode} ortho err: {res['ortho_err']}")


def test_bootstrap_mcnemar_and_zero_variance():
    # 1. Heterogeneous composite null: stratum 0 mean +1.5, stratum 1 mean -1.5, pooled mean 0.0
    rng = np.random.default_rng(800501)
    strata = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    n_trials = 80
    rejects = 0
    for t in range(n_trials):
        d = np.concatenate([
            rng.normal(1.5, 1.0, size=30),
            rng.normal(-1.5, 1.0, size=30),
        ])
        out = score.paired_test(d, tag_seed=1000 + t, strata=strata, n_boot=2000)
        if out["p_raw"] < 0.05:
            rejects += 1
    rate = rejects / n_trials
    require(0.0 <= rate <= 0.14, f"Heterogeneous composite null rejection rate miscalibrated: {rate:.3f}")

    # 2. Unpaired Welch-studentized bootstrap under strong heteroscedasticity
    rejects_u = 0
    for t in range(n_trials):
        x = rng.normal(0.0, 1.0, size=20)
        y = rng.normal(0.0, 4.0, size=20)
        out = score.unpaired_test(x, y, tag_seed=2000 + t, n_boot=2000)
        if out["p_raw"] < 0.05:
            rejects_u += 1
    rate_u = rejects_u / n_trials
    require(0.0 <= rate_u <= 0.14, f"Unpaired Welch bootstrap rejection rate miscalibrated: {rate_u:.3f}")

    # 3. P1.2 regression: exact two-sided McNemar monotonicity on binary recovery endpoints
    prev_p = 1.0
    for k in (20, 21, 22, 23, 24):
        x = np.array([1.0] * k + [0.0] * (24 - k))
        y = np.zeros(24)
        res = score.paired_binary_mcnemar(x, y)
        require(res["method"] == "exact_two_sided_mcnemar", "Wrong McNemar method")
        require(res["p_raw"] < prev_p, f"McNemar non-monotone at k={k}: {res['p_raw']} >= {prev_p}")
        prev_p = res["p_raw"]
    require(abs(prev_p - (2.0 ** -23)) < 1e-15, f"Exact McNemar 24/24 mismatch: {prev_p}")

    # 4. P1.2 / R2-P1 / R3-P1 regression: exact finite-sample bounded-mean e-value test
    # Monotone on concentrated discrete patterns (19/24 -> 22/24 -> 24/24 and n=32) AND strictly valid
    # on Astra's adversarial asymmetric mean-zero distribution P(+1/126)=3/7, P(+2/126)=3/7, P(-9/126)=1/7!
    for scale in (1.0, 2.0 / 3.0):
        d19 = np.array([scale] * 19 + [0.0] * 5, dtype=np.float64)
        d22 = np.array([scale] * 22 + [0.0] * 2, dtype=np.float64)
        d24 = np.array([scale] * 24, dtype=np.float64)
        r19 = score.paired_bounded_mean_evalue(d19, tag_seed=601, lam=0.95, n_boot=2000)
        r22 = score.paired_bounded_mean_evalue(d22, tag_seed=601, lam=0.95, n_boot=2000)
        r24 = score.paired_bounded_mean_evalue(d24, tag_seed=601, lam=0.95, n_boot=2000)
        require(r19["method"] == "exact_bounded_mean_evalue", "Wrong e-value method")
        require(r24["p_raw"] < r22["p_raw"] < r19["p_raw"] < 1e-3,
                f"E-value monotonicity/power check failed at scale={scale}: {r19['p_raw']}, {r22['p_raw']}, {r24['p_raw']}")

    # At n=32 with realistic arith_acc jump +0.26 across 32/32 worlds, exact e-value p < 0.003
    r32_arith = score.paired_bounded_mean_evalue(np.full(32, 0.26, dtype=np.float64), tag_seed=602, lam=0.95, n_boot=2000)
    require(r32_arith["p_raw"] < 0.003, f"n=32 arith_acc e-value too weak: {r32_arith['p_raw']}")

    # Astra R3 adversarial asymmetric mean-zero null: even an all-positive realization (+2/126)*32 must NOT reject!
    adv_all_pos = np.full(32, 2.0 / 126.0, dtype=np.float64)
    r_adv = score.paired_bounded_mean_evalue(adv_all_pos, tag_seed=602, lam=0.95, n_boot=2000)
    require(r_adv["p_raw"] > 0.50, f"Adversarial small-gain realization falsely rejected: {r_adv['p_raw']}")

    # Monte Carlo expectation E[E] ~= 1 and empirical Type I error <= 0.01 under Astra's adversarial null!
    e_vals_adv = []
    adv_rej_01 = 0
    for t in range(400):
        d_adv = rng.choice([1.0 / 126.0, 2.0 / 126.0, -9.0 / 126.0], size=32, p=[3.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0])
        res_t = score.paired_bounded_mean_evalue(d_adv, tag_seed=3000 + t, lam=0.95, n_boot=500)
        e_vals_adv.append(res_t["e_value"])
        if res_t["p_raw"] < 0.01:
            adv_rej_01 += 1
    require(adv_rej_01 / 400.0 <= 0.015, f"Adversarial mean-0 false positive rate too high: {adv_rej_01/400.0}")
    require(0.85 <= float(np.mean(e_vals_adv)) <= 1.15, f"E[E] under H0 deviated from 1: {np.mean(e_vals_adv)}")

    # 5. P1.2 + R2-P2 + R3-P2 regression: zero-variance & complete-tie handling across all 3 continuous tests
    zv_pair = score.paired_test(np.ones(3), tag_seed=999, n_boot=10000)
    require(not zv_pair["studentized_available"], "Zero-variance paired_test marked studentized_available")
    require(abs(zv_pair["p_raw"] - 0.25) < 1e-12, f"Small-n zero-variance paired p wrong: {zv_pair['p_raw']}")

    zv_eval = score.paired_bounded_mean_evalue(np.ones(3), tag_seed=999, lam=0.95, n_boot=1000)
    require(zv_eval["p_raw"] > 0.20, f"Small-n bounded e-value too aggressive: {zv_eval}")

    zv_unp = score.unpaired_test(np.ones(3), np.zeros(3), tag_seed=999, n_boot=10000)
    require(not zv_unp["studentized_available"], "Zero-variance unpaired_test marked studentized_available")
    require(abs(zv_unp["p_raw"] - 0.10) < 1e-12, f"Small-n zero-variance unpaired exact perm p wrong: {zv_unp['p_raw']}")

    tie_pair = score.paired_test(np.zeros(6), tag_seed=998, n_boot=1000)
    require(tie_pair["method"] == "complete_tie" and not tie_pair["studentized_available"]
            and tie_pair["t_stat"] is None and tie_pair["p_raw"] == 1.0, f"Bad paired complete_tie: {tie_pair}")
    tie_unp = score.unpaired_test(np.zeros(6), np.zeros(6), tag_seed=998, n_boot=1000)
    require(tie_unp["method"] == "complete_tie" and not tie_unp["studentized_available"]
            and tie_unp["t_stat"] is None and tie_unp["p_raw"] == 1.0, f"Bad unpaired complete_tie: {tie_unp}")
    tie_eval = score.paired_bounded_mean_evalue(np.zeros(6), tag_seed=998, lam=0.95, n_boot=1000)
    require(tie_eval["method"] == "complete_tie" and not tie_eval["studentized_available"]
            and tie_eval["t_stat"] is None and tie_eval["p_raw"] == 1.0 and tie_eval["e_value"] == 1.0,
            f"Bad bounded e-value complete_tie: {tie_eval}")

    # 6. Holm step-down exactness
    td = dict(a=dict(p_raw=0.001), b=dict(p_raw=0.015), c=dict(p_raw=0.012), d=dict(p_raw=0.20))
    score.holm_adjust(td)
    require(abs(td["a"]["p_holm"] - 0.004) < 1e-12, "Holm rank 1 wrong")
    require(abs(td["c"]["p_holm"] - 0.036) < 1e-12, "Holm rank 2 wrong")
    require(abs(td["b"]["p_holm"] - 0.036) < 1e-12, "Holm monotonicity wrong")
    require(abs(td["d"]["p_holm"] - 0.200) < 1e-12, "Holm rank 4 wrong")


def test_execution_pin_binding():
    with tempfile.TemporaryDirectory() as tmp:
        ext = Path(tmp) / "other_repo"
        ext.mkdir()
        try:
            run.lock(ext, "0" * 40)
        except AssertionError as exc:
            require("must resolve to executing checkout" in str(exc), f"Unexpected lock error: {exc}")
        else:
            raise AssertionError("lock() failed to reject external --repo")

    head = subprocess.check_output(["git", "-C", str(run.ROOT), "rev-parse", "HEAD"]).decode().strip()
    parent = subprocess.check_output(["git", "-C", str(run.ROOT), "rev-parse", "HEAD~1"]).decode().strip()
    require(head != parent, "Repo needs >= 2 commits for HEAD~1 test")

    with tempfile.TemporaryDirectory() as tmp:
        arc = Path(tmp) / "fake_arc"
        arc.mkdir()
        fake_lock = dict(
            commit=parent,
            files={},
            pre_run_bundle_sha256="0" * 64,
            locked_physics_params=physics.LOCKED_PARAMS,
        )
        (arc / "lock.json").write_text(run.encode(fake_lock))
        (arc / "receipts.sha256").write_text(run.manifest(arc))

        called = False
        orig_process = run.process

        def sentinel(*_a, **_kw):
            nonlocal called
            called = True
            raise RuntimeError("process() should never be reached on invalid lock!")

        run.process = sentinel
        try:
            for fn in (run.verify_archive_lock, run.verify_full_replay):
                try:
                    fn(arc, repo=run.ROOT)
                except AssertionError as exc:
                    require("HEAD" in str(exc) or "Dirty" in str(exc) or "mismatch" in str(exc),
                            f"Unexpected error: {exc}")
                else:
                    raise AssertionError(f"{fn.__name__} accepted mismatched HEAD~1 archive!")
            require(not called, "process() was invoked before lock verification!")
        finally:
            run.process = orig_process


def test_baselines_smoke():
    pub, ans = world.generate_ring_batch(13, [3], 0.85, 0.25, range(800600, 800602))
    tt = baselines.run_transition_table(pub)
    m_tt = score.score_transition_table(tt, pub, ans)
    require(np.isfinite(m_tt["arith_acc"]).all(), "transition_table produced nonfinite arith_acc")

    sp = baselines.run_spectral_procrustes(pub, D=6)
    m_sp = score.score_continuous_batch(sp, pub, ans)
    require(np.isfinite(m_sp["arith_acc"]).all() and np.isfinite(m_sp["auc_W"]).all(), "spectral nonfinite")

    ap = baselines.run_alt_procrustes(pub, D=6, weight_mode="huber", delta=0.5, iters=20, n_restarts=2)
    m_ap = score.score_continuous_batch(ap, pub, ans)
    require(np.isfinite(m_ap["arith_acc"]).all(), "alt_procrustes nonfinite")


def main():
    # Install strict production-seed guard across the entire test suite (P0.2 fix!)
    orig_gen = world._generate_one_world

    def guarded_gen(N, gs, frac_obs, frac_lie, seed):
        require(not _is_production_seed(seed),
                f"Unit tests must NEVER instantiate production seed {seed}!")
        return orig_gen(N, gs, frac_obs, frac_lie, seed)

    world._generate_one_world = guarded_gen
    tests = [
        test_split_seals_and_disjointness,
        test_maintenance_u_and_derivative,
        test_cayley_orthogonality,
        test_living_single_component_ablations,
        test_capital_ascent_and_noncontig_subset,
        test_interventions_timing_and_restoration,
        test_huber_and_tukey_flow_ascent,
        test_bootstrap_mcnemar_and_zero_variance,
        test_execution_pin_binding,
        test_baselines_smoke,
    ]
    try:
        for fn in tests:
            fn()
            print(f"  PASS {fn.__name__}")
        print(f"ALL {len(tests)} R-X9 UNIT & REGRESSION TESTS PASSED (production-seed guard active)")
    finally:
        world._generate_one_world = orig_gen


if __name__ == "__main__":
    main()
