"""Unit & invariant test suite for Experiment R-J26 (Nonlinear Living CRT Gauge Fold)."""
from __future__ import annotations

import numpy as np

from crt_fold_core import (
    KSTAR_5,
    L_PROBES,
    auroc_binary,
    build_gauge_twists,
    check_continuous_lyapunov_micro,
    is_prime_exact_64,
    r0_bessel_vec,
    sample_distinct_nbit_semiprimes,
    sample_exact_6x6_crt_grid,
    verify_coset_orthogonality_exact,
    verify_crt_grid_exact,
    verify_iterquad_decoupling_and_floyd_factor,
)
from score import exact_paired_signflip_pvalue, holm_adjust, ols_slope


def test_bessel_and_kstar():
    r0 = float(r0_bessel_vec(np.array([KSTAR_5]))[0])
    assert abs(r0 - 2.0 * KSTAR_5 / 5.0) < 1e-13


def test_distinct_semiprimes_and_crt_grid():
    for n in (8, 12, 18):
        items = sample_distinct_nbit_semiprimes(n, 4, 9_260_900 + n * 10)
        assert len({x[1] for x in items}) == 4
        for seed, M, p, q in items:
            assert is_prime_exact_64(p) and is_prime_exact_64(q)
            assert (1 << (n - 1)) < p < q < (1 << n)
            assert p * q == M
            xs, row_p, col_q = sample_exact_6x6_crt_grid(p, q, seed)
            assert verify_crt_grid_exact(xs, row_p, col_q, p, q)


def test_coset_orthogonality_and_lyapunov():
    p, q = 179, 241
    M = p * q
    orth = verify_coset_orthogonality_exact(p, q, 9_260_991)
    assert orth["passed"], f"Coset orthogonality failed: {orth}"
    xs, _, _ = sample_exact_6x6_crt_grid(p, q, 9_260_992)
    ii, jj, alpha = build_gauge_twists(xs, M, [q, 2 * q, 3 * q])
    rng = np.random.default_rng(np.random.SeedSequence([9_260_993]))
    th0 = rng.uniform(-0.25, 0.25, size=L_PROBES)
    lyap = check_continuous_lyapunov_micro(L_PROBES, ii, jj, alpha, th0)
    assert lyap["passed"], f"Lyapunov failed: {lyap}"
    assert lyap["total_gain"] > 0.0


def test_iterquad_and_stats():
    fl = verify_iterquad_decoupling_and_floyd_factor(179 * 241, 179, 241, 9_260_994, n_starts=8)
    assert fl["decoupling_ok"] and fl["seam_lock_20step_ok"] and fl["factored_all_starts"]
    assert auroc_binary(np.array([1.0, 2.0, 0.0, 0.5]), np.array([1, 1, 0, 0])) == 1.0
    assert auroc_binary(np.array([1.0, 1.0, 1.0, 1.0]), np.array([1, 1, 0, 0])) == 0.5
    assert abs(exact_paired_signflip_pvalue(np.ones(8), alternative="greater") - 1.0 / 256.0) < 1e-12
    assert holm_adjust([0.01, 0.03]) == [0.02, 0.03]
    assert abs(ols_slope(np.array([16.0, 20.0, 24.0]), np.array([4.0, 5.0, 6.0])) - 0.25) < 1e-12


if __name__ == "__main__":
    test_bessel_and_kstar()
    test_distinct_semiprimes_and_crt_grid()
    test_coset_orthogonality_and_lyapunov()
    test_iterquad_and_stats()
    print("ALL R-J26 UNIT & INVARIANT TESTS PASSED.")
