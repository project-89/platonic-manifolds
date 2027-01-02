"""Unit & invariant test suite for Experiment R-J24 (Compact Prime-Base Lattice Factoring)."""
from __future__ import annotations

import math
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
    r0_bessel_vec,
    verify_smooth_relation_exact,
)
from score import exact_paired_signflip_pvalue, holm_adjust, ols_slope


def test_bessel_and_kstar_equilibrium():
    r0 = float(r0_bessel_vec(np.array([KSTAR_5]))[0])
    assert abs(r0 - 2.0 * KSTAR_5 / 5.0) < 1e-13
    assert 1.47 < KSTAR_5 < 1.48


def test_exact_primality_and_semiprime_separation():
    primes = first_k_primes(22)
    assert primes[0] == 2 and primes[-1] == 79
    M, p, q = make_balanced_semiprime(20, 9_240_999, primes[-1])
    assert is_prime_exact_64(p) and is_prime_exact_64(q)
    assert p < q and p * q == M and p > primes[-1]


def test_exact_unimodular_lll_and_lyapunov_ascent():
    primes = first_k_primes(16)
    M, p, q = make_balanced_semiprime(20, 9_240_998, primes[-1])
    rng = np.random.default_rng(np.random.SeedSequence([9_240_998, 7]))
    lll = exact_schnorr_lll(primes, M, 10**4, rng, verify_unimodular=True)
    assert lll["unimodular_ok"]
    ev = eval_exponent_vector(lll["e_babai"], primes, M)
    assert ev is not None
    assert abs(ev["log_clash"] - abs(lll["delta_anc"])) < 1e-10
    if ev["smooth"]:
        assert verify_smooth_relation_exact(ev, primes, M)

    log_p = np.log(np.array(primes, dtype=np.float64))
    U_f = lll["U"].astype(np.float64)
    G_raw = (U_f * log_p[None, :]) @ U_f.T
    scale_g = max(float(np.mean(np.diag(G_raw))), 1e-12)
    G_w = G_raw / scale_g
    Gc_exact = (U_f * (log_p / scale_g)[None, :]) @ lll["e_babai"].astype(np.float64)
    z0 = build_ridge_starts(lll["z_ls"], lll["c_babai"], 16, rng)
    lyap = check_continuous_lyapunov_micro(
        lll["eff_log"], U_f, log_p, G_w, Gc_exact, scale_g, lll["e_babai"], z0[1], lll["c_babai"], lll["delta_anc"]
    )
    assert lyap["passed"], f"Lyapunov ascent failed: {lyap}"
    assert lyap["total_gain"] > 0.0


def test_ridge_softening_and_reset_sharpening():
    primes = first_k_primes(18)
    M, _, _ = make_balanced_semiprime(20, 9_240_997, primes[-1])
    rng = np.random.default_rng(np.random.SeedSequence([9_240_997, 9]))
    lll = exact_schnorr_lll(primes, M, 10**4, rng, verify_unimodular=True)
    log_p = np.log(np.array(primes, dtype=np.float64))
    U_f = lll["U"].astype(np.float64)
    G_raw = (U_f * log_p[None, :]) @ U_f.T
    scale_g = max(float(np.mean(np.diag(G_raw))), 1e-12)
    G_w = G_raw / scale_g
    Gc_exact = (U_f * (log_p / scale_g)[None, :]) @ lll["e_babai"].astype(np.float64)
    z0 = build_ridge_starts(lll["z_ls"], lll["c_babai"], 64, rng)

    _, d_frz = integrate_living_lattice(lll["eff_log"], G_w, Gc_exact, z0, lll["c_babai"], lll["delta_anc"], living=False, reset_pulse=False)
    _, d_no = integrate_living_lattice(lll["eff_log"], G_w, Gc_exact, z0, lll["c_babai"], lll["delta_anc"], living=True, reset_pulse=False)
    _, d_rst = integrate_living_lattice(lll["eff_log"], G_w, Gc_exact, z0, lll["c_babai"], lll["delta_anc"], living=True, reset_pulse=True)
    assert abs(d_frz["k_pre_min"] - KSTAR_5) < 1e-9 and d_frz["frac_soft"] == 0.0
    assert d_rst["k_pre_min"] < 0.10 * KSTAR_5 and (len(primes) * d_rst["frac_soft"]) >= 0.80
    assert d_rst["dist_to_Z"] < d_no["dist_to_Z"]


def test_gf2_exact_factor_extraction():
    # Single-relation square: M = 15 = 3 * 5; prime base = [2, 7]
    primes = [2, 7]
    M = 15
    ev = eval_exponent_vector(np.array([4, 0]), primes, M)
    assert ev is not None and ev["smooth"] and verify_smooth_relation_exact(ev, primes, M)
    fac = extract_factor_gf2([ev], primes, M)
    assert fac in (3, 5)

    # Multi-relation GF(2) with sign_bit = 1: M = 77 = 7 * 11, base = [2, 3, 5]
    # Rel 1: e = [0, 3, 0] -> u=27, v=1 -> 27 - 77 = -50 = -1 * 2 * 5^2 (sign_bit=1)
    # Rel 2: e = [1, 1, 1] -> u=30, v=1 -> 30 - 77 = -47 (not smooth)
    # Rel 2: e = [4, 0, 1] -> u=80, v=1 -> 80 - 77 = +3 (sign_bit=0)
    # Rel 3: e = [1, 2, 0] -> u=18, v=1 -> 18 - 77 = -59 (not smooth)
    # Rel 3: e = [0, 0, 2] -> u=25, v=1 -> 25 - 77 = -52 (no)
    # Rel 2: e = [1, 3, 0] -> u=54, v=1 -> 54 - 77 = -23 (no)
    # Rel 2: e = [2, 0, 1] -> u=20, v=1 -> 20 - 77 = -57 (no)
    # Rel 2: e = [0, 1, 2] -> u=75, v=1 -> 75 - 77 = -2 (sign_bit=1, u=3*5^2, w=2)
    # Product Rel1 * Rel2: sign even, u_prod*w_prod = (3^3 * 2*5^2) * (3*5^2 * 2) = (2 * 3^2 * 5^2)^2 = 450^2
    # Y = 50 * 2 = 100 = 23 mod 77; X = 450 = 65 mod 77 -> gcd(65-23, 77) = gcd(42, 77) = 7!
    primes2 = [2, 3, 5]
    M2 = 77
    r1 = eval_exponent_vector(np.array([0, 3, 0]), primes2, M2)
    r2 = eval_exponent_vector(np.array([0, 1, 2]), primes2, M2)
    assert r1 is not None and r2 is not None
    assert r1["sign_bit"] == 1 and r2["sign_bit"] == 1
    assert r1["smooth"] and r2["smooth"]
    assert verify_smooth_relation_exact(r1, primes2, M2) and verify_smooth_relation_exact(r2, primes2, M2)
    fac2 = extract_factor_gf2([r1, r2], primes2, M2)
    assert fac2 in (7, 11)


def test_cancellation_free_log_clash_at_44_bits():
    # Construct u - v*M = 1 with v*M ~ 2^60 so naive log(u) - log(v) - log(M) collapses to 0.0 in Float64!
    # Take u = 2^60, v = 1, M = 2^60 - 1 => exact log_clash = log(1 + 1/(2^60 - 1)) ~ 8.6736e-19 > 0
    M = (1 << 60) - 1
    primes = [2, 3]
    ev = eval_exponent_vector(np.array([60, 0]), primes, M)
    assert ev is not None
    expected = 1.0 / float(M)
    assert abs(ev["log_clash"] - expected) / expected < 1e-12
    assert ev["log_clash"] > 0.0


def test_stats_helpers():
    p = exact_paired_signflip_pvalue(np.ones(10), alternative="greater")
    assert abs(p - 1.0 / 1024.0) < 1e-12
    assert holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert abs(ols_slope(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])) - 2.0) < 1e-12


if __name__ == "__main__":
    test_bessel_and_kstar_equilibrium()
    test_exact_primality_and_semiprime_separation()
    test_exact_unimodular_lll_and_lyapunov_ascent()
    test_ridge_softening_and_reset_sharpening()
    test_gf2_exact_factor_extraction()
    test_cancellation_free_log_clash_at_44_bits()
    test_stats_helpers()
    print("ALL R-J24 UNIT & INVARIANT TESTS PASSED.")
