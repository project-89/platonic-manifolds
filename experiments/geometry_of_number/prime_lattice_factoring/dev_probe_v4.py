"""DEV Probe v4 for Experiment R-J24:
Sparse-mode perturbations around exact continuous preimage z_ls (keeping ||e||_1 short!)
with properly balanced grad_log + grad_norm vs living CLR ridge softening + R-J23 K <- K* reset!

Tests across 20 -> 52 bit balanced semiprimes (p, q strictly > p_k):
  - babai_same_bases  : Babai CVP on the exact same 4 LLL bases (only 4 points total)
  - naive_round       : direct round(z0) of sparse-kick starts near z_ls
  - frozen_K          : continuous primeLatticeCapital ascent with frozen K = K* (dK/dt = 0)
  - living_no_reset   : living Foundation.CLR (dK/dt != 0) without R-J23 reset
  - living_reset      : living Foundation.CLR (dK/dt != 0) + R-J23 zero-knob reset K <- K*
"""
from __future__ import annotations

import math
import time
import mpmath
import numpy as np

from dev_probe import (
    KSTAR_5,
    eval_exponent_vector,
    extract_factor_gf2,
    first_k_primes,
    make_balanced_semiprime,
    r0_bessel_vec,
)
from dev_probe_v3 import exact_schnorr_lll

mpmath.mp.dps = 60


def sparse_hyperplane_starts(
    z_ls: np.ndarray,
    c_anchor: np.ndarray,
    eff_log: np.ndarray,
    delta_anc: float,
    B_sz: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate B_sz compact sparse perturbations around z_ls (1..4 active modes kicked by +/-0.5..1.4)
    so trajectories stay in the short-norm Schnorr ball instead of blowing up ||e||_1 in R^k."""
    k = len(z_ls)
    z0 = np.repeat(z_ls[None, :], B_sz, axis=0)
    # Mix of 1-, 2-, 3-, and 4-mode kicks so we explore the low-energy lattice shells around z_ls
    for b in range(B_sz):
        # Tiny jitter on all coords to break symmetry near half-integers
        z0[b] += rng.normal(0.0, 0.08, size=k)
        n_active = 1 + (b % 4)
        idxs = rng.choice(k, size=n_active, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_active)
        mags = rng.uniform(0.55, 1.35, size=n_active)
        z0[b, idxs] += signs * mags
    # Project gently onto exact hyperplane delta = 0 along eff_log
    d0 = delta_anc + (z0 - c_anchor[None, :]) @ eff_log
    eff_n2 = float(np.dot(eff_log, eff_log)) + 1e-30
    z0 = z0 - (d0 / eff_n2)[:, None] * eff_log[None, :]
    return z0


def vectorized_living_lattice_v4(
    eff_log: np.ndarray,
    G_w: np.ndarray,
    z0_batch: np.ndarray,
    c_anchor: np.ndarray,
    delta_anc: float,
    *,
    living: bool,
    reset_pulse: bool,
    r_eff: float = 5.0,
    mu_norm: float = 0.25,
    int_weight: float = 0.65,
    log_weight: float = 5.0,
    eta_x: float = 0.03,
    eta_K: float = 0.85,
    dt: float = 0.025,
    n_stage1: int = 260,
    n_stage2: int = 160,
) -> tuple[np.ndarray, dict]:
    """Vectorized continuous-time Living Foundation.CLR + R-J23 Reset integrator (Lean Thms 4 & 5).

    Key calibration:
    - Under frozen K = K* = 1.4743, the integer quantization force `iw * 2*pi*K* ~ 6.0` creates
      rigid ridges around every integer cell, pinning coordinates close to round(z0).
    - Under living CLR (dK/dt != 0), coordinates sitting on half-integer ridges (cos(2*pi*dz) <= 0)
      autonomously melt K_int -> 0.04 (~35x barrier collapse, Lean Thm 5a!), allowing grad_log and
      grad_norm to glide those coordinates smoothly across ridges onto shorter, lower-clash cells!
    - R-J23 zero-knob reset (K <- K*) then snaps the softened lattice sharply onto integer cells
      (escaping Lean Thm 5b's dead-bond trap).
    """
    B_sz, k = z0_batch.shape
    dz = (z0_batch - c_anchor[None, :]).astype(np.float64, copy=True)
    eff_norm = float(np.linalg.norm(eff_log)) + 1e-30
    sig_start = 1.2 * eff_norm
    sig_mid = 0.20 * eff_norm
    sig_end = 0.03 * eff_norm

    K_int = np.full((B_sz, k), KSTAR_5, dtype=np.float64)
    K_log = np.full(B_sz, KSTAR_5, dtype=np.float64)
    K_floor = 1e-12
    Gc = G_w @ c_anchor.astype(np.float64)

    def run_stage(n_steps: int, s_hi: float, s_lo: float, iw: float):
        nonlocal dz, K_int, K_log
        for s in range(n_steps):
            frac = s / max(n_steps - 1, 1)
            sigma = s_hi * ((s_lo / s_hi) ** frac)
            delta = delta_anc + dz @ eff_log
            s_eff = np.maximum(sigma, 0.5 * np.abs(delta)) if s < n_steps // 3 else sigma
            s2 = s_eff * s_eff
            denom = s2 + delta * delta
            c_log = (s2 - delta * delta) / denom
            dclog_dd = -4.0 * s2 * delta / (denom * denom)

            two_pi_dz = (2.0 * np.pi) * dz
            c_int = np.cos(two_pi_dz)
            grad_int = -iw * (2.0 * np.pi) * K_int * np.sin(two_pi_dz)
            grad_log = (log_weight * K_log * dclog_dd)[:, None] * eff_log[None, :]
            grad_norm = -mu_norm * (dz @ G_w + Gc[None, :])

            grad_z = grad_int + grad_log + grad_norm
            gnorms = np.linalg.norm(grad_z, axis=1, keepdims=True)
            scale = np.minimum(1.0, 35.0 / np.maximum(gnorms, 1e-12))
            dz = dz + (dt * eta_x) * (grad_z * scale)

            if living:
                r0_i = r0_bessel_vec(K_int)
                K_int = np.maximum(K_floor, K_int + dt * eta_K * (c_int * r0_i - 2.0 * K_int / r_eff))
                r0_l = r0_bessel_vec(K_log)
                K_log = np.maximum(K_floor, K_log + dt * eta_K * (c_log * r0_l - 2.0 * K_log / r_eff))

    run_stage(n_stage1, sig_start, sig_mid, int_weight)
    k_pre_min = float(np.min(K_int))
    k_pre_p05 = float(np.percentile(K_int, 5))
    frac_soft = float(np.mean(K_int < 0.5 * KSTAR_5))
    if reset_pulse and living:
        K_int[:, :] = KSTAR_5
        K_log[:] = KSTAR_5
    run_stage(n_stage2, sig_mid, sig_end, int_weight * 1.8)
    dist_int = float(np.mean(np.abs(dz - np.rint(dz))))

    z_int = c_anchor[None, :] + np.rint(dz).astype(np.int64)
    return z_int, {
        "k_min": k_pre_min,
        "k_p05": k_pre_p05,
        "frac_soft": frac_soft,
        "dist_int": dist_int,
    }


def main():
    print("=" * 118)
    print("EXPERIMENT R-J24 DEV PROBE v4: SPARSE COMPACT-BALL LIVING CLR + R-J23 RESET END-TO-END FACTORING (20 -> 52 BITS)")
    print("=" * 118)

    # (bits, k_primes, C_scale, n_bases, B_per_base)
    configs = [
        (20, 22, 10**4, 4, 256),
        (24, 26, 10**5, 4, 256),
        (28, 30, 10**6, 4, 320),
        (32, 36, 10**7, 4, 384),
        (36, 42, 10**8, 4, 448),
        (40, 46, 10**9, 4, 512),
        (44, 52, 10**10, 4, 512),
        (52, 60, 10**12, 3, 512),
    ]

    for bits, k, C_scale, n_bases, B_per in configs:
        seed = 1_314_000 + bits
        M, p_true, q_true = make_balanced_semiprime(bits, seed)
        primes = first_k_primes(k)
        assert p_true > primes[-1] and q_true > primes[-1], "Factor inside base!"
        log_p = np.log(np.array(primes, dtype=np.float64))
        mp_log_p = [mpmath.log(pr) for pr in primes]
        mp_log_M = mpmath.log(M)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 505]))

        print(f"\n--- {bits}-bit M = {M} ({p_true} x {q_true}) | k = {k} (p_max={primes[-1]}), C = 1e{int(round(math.log10(C_scale)))}, {n_bases} bases x {B_per} traj ---")

        methods = ("babai_only", "naive_round", "frozen_K", "living_no_reset", "living_reset")
        res = {
            m: {"rels": [], "seen": set(), "uniq_e": set(), "log_ws": [], "clashes": [], "l1s": [], "time": 0.0, "diags": []}
            for m in methods
        }

        def record_batch(m: str, e_batch: np.ndarray):
            for row in e_batch:
                tup = tuple(int(v) for v in row)
                if tup in res[m]["uniq_e"]:
                    continue
                res[m]["uniq_e"].add(tup)
                ev = eval_exponent_vector(row, primes, M)
                if ev is None:
                    continue
                res[m]["log_ws"].append(ev["log_w"])
                res[m]["clashes"].append(ev["log_clash"])
                res[m]["l1s"].append(ev["l1"])
                if ev["smooth"] and ev["e"] not in res[m]["seen"]:
                    res[m]["seen"].add(ev["e"])
                    res[m]["rels"].append(ev)

        lll_time = 0.0
        for _ in range(n_bases):
            t0 = time.perf_counter()
            _, U, eff_log, z_ls, c_babai = exact_schnorr_lll(primes, M, C_scale, rng)
            lll_time += time.perf_counter() - t0

            e_babai = c_babai @ U
            delta_anc = float(sum(int(e_babai[j]) * mp_log_p[j] for j in range(k)) - mp_log_M)
            record_batch("babai_only", e_babai[None, :])

            U_f = U.astype(np.float64)
            G_w = (U_f * log_p[None, :]) @ U_f.T
            G_w = G_w / max(float(np.mean(np.diag(G_w))), 1e-12)

            z0 = sparse_hyperplane_starts(z_ls, c_babai, eff_log, delta_anc, B_per, rng)

            t0 = time.perf_counter()
            z_nr = np.rint(z0).astype(np.int64)
            res["naive_round"]["time"] += time.perf_counter() - t0
            record_batch("naive_round", z_nr @ U)

            for m, liv, rst in [
                ("frozen_K", False, False),
                ("living_no_reset", True, False),
                ("living_reset", True, True),
            ]:
                t0 = time.perf_counter()
                z_out, diag = vectorized_living_lattice_v4(
                    eff_log, G_w, z0, c_babai, delta_anc,
                    living=liv, reset_pulse=rst,
                )
                res[m]["time"] += time.perf_counter() - t0
                res[m]["diags"].append(diag)
                record_batch(m, z_out @ U)

        res["babai_only"]["time"] = lll_time
        print(
            f"  {'Method':<16} | {'Smooth':>8} | {'UniqE':>5} | {'Yield':>6} | {'Med/Min log2|w|':>15} | "
            f"{'Med |d_log|':>11} | {'Med ||e||1':>10} | {'Factored?':>16} | {'Time':>6}"
        )
        print("  " + "-" * 116)
        for m in methods:
            d = res[m]
            n_sm = len(d["rels"])
            n_u = len(d["uniq_e"])
            yld = 100.0 * n_sm / max(n_u, 1)
            fac = extract_factor_gf2(d["rels"], primes, M)
            fac_str = f"YES ({fac})" if fac else "no"
            med_w = float(np.median(d["log_ws"])) if d["log_ws"] else float("nan")
            min_w = float(np.min(d["log_ws"])) if d["log_ws"] else float("nan")
            med_c = float(np.median(d["clashes"])) if d["clashes"] else float("nan")
            med_l1 = float(np.median(d["l1s"])) if d["l1s"] else float("nan")
            print(
                f"  {m:<16} | {n_sm:>3}/{k+1:<4} | {n_u:>5} | {yld:>5.1f}% | "
                f"{med_w:>6.2f} / {min_w:>6.2f} | {med_c:>11.2e} | {med_l1:>10.1f} | {fac_str:>16} | {d['time']:>5.2f}s"
            )
        for m in ("frozen_K", "living_no_reset", "living_reset"):
            ds = res[m]["diags"]
            print(
                f"    [{m:<15}] dist_to_Z={np.mean([x['dist_int'] for x in ds]):.5f} | "
                f"k_min={np.mean([x['k_min'] for x in ds]):.4f} | frac_soft={100*np.mean([x['frac_soft'] for x in ds]):.1f}%"
            )


if __name__ == "__main__":
    main()
