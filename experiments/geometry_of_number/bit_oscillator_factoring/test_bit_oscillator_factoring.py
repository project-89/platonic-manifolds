"""Unit & invariant test suite for Experiment R-J25 (Carry-Coupled Bit-Oscillator Factoring)."""
from __future__ import annotations

import numpy as np

from bit_osc_core import (
    KSTAR_5,
    _splitmix64,
    check_continuous_lyapunov_micro,
    is_prime_exact_64,
    r0_bessel_vec,
    sample_distinct_nbit_semiprimes,
    verify_exact_recursive_carries,
)
from run import verify_cpp_vs_python_parity
from score import exact_paired_signflip_pvalue, holm_adjust, ols_slope, score_rows


def test_bessel_and_kstar():
    r0 = float(r0_bessel_vec(np.array([KSTAR_5]))[0])
    assert abs(r0 - 2.0 * KSTAR_5 / 5.0) < 1e-13


def test_distinct_semiprimes_and_recursive_carries():
    for n in (5, 6, 8, 12):
        items = sample_distinct_nbit_semiprimes(n, 6, 9_250_900 + n * 10)
        assert len({x[1] for x in items}) == 6
        for _, M, p, q in items:
            assert is_prime_exact_64(p) and is_prime_exact_64(q)
            assert (1 << (n - 1)) < p < q < (1 << n)
            assert p * q == M
            assert verify_exact_recursive_carries(p, q, n)


def test_cpp_vs_python_exact_parity():
    parity = verify_cpp_vs_python_parity()
    assert parity["passed"], f"C++ vs Python parity failed: {parity}"


def test_continuous_lyapunov_ascent():
    M = 19 * 29
    n = 5
    rng = np.random.default_rng(np.random.SeedSequence([9_250_999, 3]))
    th_p0 = rng.uniform(0.2, np.pi - 0.2, size=n)
    th_q0 = rng.uniform(0.2, np.pi - 0.2, size=n)
    c0 = rng.uniform(0.0, 2.0, size=2 * n - 1)
    lyap = check_continuous_lyapunov_micro(M, n, th_p0, th_q0, c0)
    assert lyap["passed"], f"Lyapunov failed: {lyap}"
    assert lyap["total_gain"] > 0.0


def test_splitmix64_trajectory_stream_separation():
    """Verify Weyl-strided SplitMix64 trajectory states have >= 2^48 step separation for all seeds."""
    G = 0x9E3779B97F4A7C15
    G_INV = pow(G, -1, 1 << 64)
    STRIDE = 0x0001000000000001
    for noise_seed in (0, 2_500_502 * 7919, 2_500_300 * 7919, 9_250_400 * 7919):
        _, base = _splitmix64(noise_seed & 0xFFFFFFFFFFFFFFFF)
        states = [
            (base + ((((b * STRIDE) & 0xFFFFFFFFFFFFFFFF) * G) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
            for b in range(512)
        ]
        # Every pair (i, j) has forward/backward Weyl step separation >= 2^48 + 1
        positions = sorted(((s - base) * G_INV) & 0xFFFFFFFFFFFFFFFF for s in states)
        gaps = [positions[k + 1] - positions[k] for k in range(len(positions) - 1)]
        gaps.append((1 << 64) - positions[-1] + positions[0])
        assert min(gaps) >= (1 << 48), f"Stream overlap detected: min_gap={min(gaps)}"


def test_stats():
    assert abs(exact_paired_signflip_pvalue(np.ones(8), alternative="greater") - 1.0 / 256.0) < 1e-12
    assert holm_adjust([0.01, 0.03]) == [0.02, 0.03]
    assert abs(ols_slope(np.array([10.0, 12.0, 14.0]), np.array([-2.0, -3.0, -4.0])) + 0.5) < 1e-12


def test_score_parity_fails_closed():
    """Verify score_rows fails closed on inv_cpp_vs_python_parity when cpp_parity_ok is omitted."""
    arms = [("bit_10b", 10, 5, 391), ("bit_12b", 12, 6, 2501), ("bit_14b", 14, 7, 11009), ("bit_16b", 16, 8, 43423), ("bit_20b", 20, 10, 537851), ("bit_24b", 24, 12, 12467957)]
    dummies = [
        {
            "world_id": f"{arm}_w00", "world_index": idx, "arm": arm, "bits": bits, "n": n, "n_osc": 4 * n - 5,
            "seed": 9_250_100 + idx, "M": M,
            "invariants": {"primality_and_nbit": True, "exact_factors_and_carries": True, "continuous_capital_lyapunov": True},
            "methods": {
                m: {"factored": True, "solve_rate": 0.1, "med_res_l1": 3.0, "med_ham": 2.0, "kcol_min_pre": 0.01, "kbit_min_pre": 0.01, "kcol_end": 1.5}
                for m in ("frozen_K", "living_no_reset", "living_reset", "living_mem_dual", "free_carry_abl")
            } | {"discrete_sa": {"factored": True, "solve_rate": 0.5, "med_ham": 0.0}},
        }
        for idx, (arm, bits, n, M) in enumerate(arms)
    ]
    res = score_rows(dummies, mode="smoke", cpp_parity_ok=None)
    assert res["invariants"]["inv_cpp_vs_python_parity"] is False


if __name__ == "__main__":
    test_bessel_and_kstar()
    test_distinct_semiprimes_and_recursive_carries()
    test_splitmix64_trajectory_stream_separation()
    test_cpp_vs_python_exact_parity()
    test_continuous_lyapunov_ascent()
    test_stats()
    test_score_parity_fails_closed()
    print("ALL R-J25 UNIT & INVARIANT TESTS PASSED.")
