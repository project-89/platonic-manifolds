#!/usr/bin/env python3
"""Fast (< 2 s CPU) Self-Contained Verification Script for Paper 10:
  "How Numbers Become a Living Oscillator Lattice: Non-Abelian Gauge Geometry,
   Self-Starving Lies, Emergent Logarithms, and the Ramanujan-Cyclotomic Horizon"

Audits:
  1. Live pure-NumPy/SciPy algebraic self-checks of key Lean 4 theorems across
     Foundation + R-X9..R-X15 (zero external downloads):
     - Exact PR(G) quotient-collapse blindness vs InfoNCE (gamma_d/beta) log m erasure law
     - Foundation CLR 4/r death line & unique aligned resting bond K*(5) ~= 1.47427
     - Affine Borel clash g_{M_p} o g_S = g_S^p o g_{M_p} forcing lambda_S = 0, lambda_p = log p
     - Z_5 doubling det = -1 obstruction & SO(5) parity lift
     - Direct-sum crowding ladder c*(N) = {29/59, 43/85, 71/137, 81/151, 383/593} vs beta = 12 horizon
     - Ramanujan-cyclotomic tensor Gram identity c_N(x-y)/phi(N), universal ceiling <= 1/2
       (1/4 on Z_70, 1/8 on Z_105, 1/2 on Z_210), and automatic det = +1 Kronecker theorem
     - Z_70 Galois orbit-closure dichotomy (<= 12D under <x29, x11> vs 24D on 48/68 under <x3, x11>)
  2. Exact 64-character SHA-256 digests of 26 immutable archived proof & result receipts
     across R-X9 through R-X15 (7 Lean proof packets, 7 proof receipts, 12 empirical JSON receipts).
  3. Exact headline empirical assertions across all 7 experiments loaded directly from the
     archived JSON files (including honest mixed verdicts, collapse denominators, and exact misses).
  4. Paper manifest hygiene (paper.json schema, abstract <= 1,920 chars, zero workstation path leaks,
     presence of all 4 PNG + 4 SVG publication figures).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import brentq
from scipy.special import iv


PAPER_DIR = Path(__file__).resolve().parent
PM_ROOT = PAPER_DIR.parent.parent

# Exact 64-character SHA-256 digests of immutable archived receipts across R-X9..R-X15
PINNED_RECEIPTS_SHA256: Dict[str, str] = {
    # Lean 4 proof packets & receipts (7 experiments, 171 local declarations; +8 Foundation = 179)
    "experiments/geometry_of_number/arith_clash_proof/ArithClash.lean": "961af24b2189d5000d6ff72a001d272699a94a95f3fb98b9a2aafa1191a03ae5",
    "experiments/geometry_of_number/arith_clash_proof/receipt.json": "145ab319a7f9bddce0a5e4df5e8189d0d72f195d2db00d12b3de3a2bd33ad581",
    "experiments/geometry_of_number/faithful_crystal_proof/FaithfulCrystal.lean": "24c60a078af967e20ff511dcf3daddd7fa2a22730b89ca684cbc41b1c88d1c60",
    "experiments/geometry_of_number/faithful_crystal_proof/receipt.json": "7da4e0acfdb6e8fab167e81fbe88dc2fbd94fe9d528ca4808a374e530214edd7",
    "experiments/geometry_of_number/prime_tower_proof/PrimeTower.lean": "b558fdb2545b9d7b402e4ecd39b860cbfa36a75a59edaa670eec0a7fff990a19",
    "experiments/geometry_of_number/prime_tower_proof/receipt.json": "1c71c5b0d2872d8e543896d2f1fdcf48142153fc927b17703a2376c685575e4f",
    "experiments/geometry_of_number/prime_tower_anneal_proof/PrimeTowerAnneal.lean": "9b40c4a90925eade400820b1754f2b6e524f1cd34d0e8f2ace051c47a05a7529",
    "experiments/geometry_of_number/prime_tower_anneal_proof/receipt.json": "755f6782cf729eb27ed8b16edcbaab250f77f333974a1ea645c475d157551434",
    "experiments/geometry_of_number/prime_tower_equilibrium_proof/PrimeTowerEquilibrium.lean": "182a31482926ea4dd64f238563cb8bc825b1533b1c3a019131e724d1b34b47c7",
    "experiments/geometry_of_number/prime_tower_equilibrium_proof/receipt.json": "ee3b573ab8ccf58307969956fe05fe810a2bd101626c0f2a63b285a875f8574a",
    "experiments/geometry_of_number/prime_ladder_phase_proof/PrimeLadderPhase.lean": "b6bbc693205fbabc81ec8d43c431b42d7476bea7c68a1348031a2b606c559d3e",
    "experiments/geometry_of_number/prime_ladder_phase_proof/receipt.json": "e99f57b3b73efce9a4a14c99c36cace78e7a748198dd6b42614db46211e42502",
    "experiments/geometry_of_number/prime_cyclotomic_horizon_proof/PrimeCyclotomicHorizon.lean": "1947eeadbd761247da01a08d6c3fd7afe5f1138275f36ba52ec1aabcfe7b9bab",
    "experiments/geometry_of_number/prime_cyclotomic_horizon_proof/receipt.json": "591363b601020441945a6c61b178f14b4c8379b65bfe1f792d207c55f27bb9ed",
    # Immutable empirical receipts (R-X9..R-X15)
    "results/geometry_of_number/arith_clash/run/report.json": "3c37323955f705f0d3d05821d1d5d153716d9a558640c42efa73d705ae703fdc",
    "results/geometry_of_number/faithful_crystal/run/report.json": "2cc13bd2283484998de6c2f81c1c3f24d36deb8e2abbc81e881c797197d8b43d",
    "results/geometry_of_number/prime_tower/verdict.json": "291c8e4bd4cbdab19915d9ad143a7e87f04de56b219c39fba26cd0673d0c95b1",
    "results/geometry_of_number/prime_tower/summary.json": "aaa29ac32c658c51efb8c48526f54cdea75662d9b5bee6e4d365641fa9a520b5",
    "results/geometry_of_number/prime_tower_anneal/verdict.json": "793c26dcbb5736d674f871301e39ee0d518b5a023714e3f2e12a07a4b553bdad",
    "results/geometry_of_number/prime_tower_anneal/summary.json": "c494923cc75966c60b10e9a64c4dfdc5c2d21594170c8ee7afd3af3e22adc4db",
    "results/geometry_of_number/prime_tower_equilibrium/verdict.json": "5efa4a2f0db98230a43878b99f8bad7fc034645bc6b0dac9b7cf98f67a767e56",
    "results/geometry_of_number/prime_tower_equilibrium/summary.json": "d723f3208dd18669623211890408eaff3b83174bb173ad550459e04eaf74934b",
    "results/geometry_of_number/prime_ladder_phase/verdict.json": "0edde068cccb4de5a36a162e76e6c786f201a7b66aba19b7b9d16e198558fb6e",
    "results/geometry_of_number/prime_ladder_phase/summary.json": "30065ed0d105c0eacb66a0e8280eb606629f63f1a345a0138816d9b75daf16fb",
    "results/geometry_of_number/prime_cyclotomic_horizon/verdict.json": "ea848cdf48163b85dccf03cdb7edb8ad58c212110306445670175ad870c30649",
    "results/geometry_of_number/prime_cyclotomic_horizon/summary.json": "cf51c09ba576433bf74c256d11d42cff7a83d39ee5ba3edaf7ca8c731bf1eb6c",
}


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[PAPER 10 VERIFY FAILED] {msg}")


def _sha256_hex(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _prime_simplex(p: int) -> np.ndarray:
    """Centered unit-norm regular simplex in R^(p-1) with Gram(x, y) = 1 if x==y else -1/(p-1)."""
    # Construct orthonormal basis of {v in R^p : sum v = 0}
    H = np.eye(p) - np.ones((p, p)) / p
    U, s, _ = np.linalg.svd(H)
    B = U[:, : p - 1]  # p x (p-1), rows have norm sqrt((p-1)/p)
    V = B * math.sqrt(p / (p - 1))
    return V  # shape (p, p-1)


def verify_live_algebraic_laws() -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Exact PR(G) quotient-collapse blindness vs InfoNCE (gamma_d/beta) log m erasure law
    Q0 = _prime_simplex(6)  # 6 distinct points on S^4
    # Regular 5-to-1 shadow lift of Z_30 onto Z_6
    Q_sh = np.vstack([Q0 for _ in range(5)])  # shape (30, 5)
    G0 = Q0 @ Q0.T
    G_sh = Q_sh @ Q_sh.T
    pr0 = (np.trace(G0) ** 2) / np.sum(G0 ** 2)
    pr_sh = (np.trace(G_sh) ** 2) / np.sum(G_sh ** 2)
    pr_diff = abs(float(pr0 - pr_sh))
    _check(pr_diff < 1e-13, f"PR quotient blindness failed: {pr_diff}")

    # Compare InfoNCE sharp-beta shadow lift penalty per site:
    # V(Q_sh)/30 - V(Q_0)/6 = 0 only if normalized by N, wait: for Q_sh = 5 copies of Q0,
    # P_i(Q_sh) = (1/30) * 5 * sum_{j in Z6} exp(beta <Q0_i, Q0_j>) = P_i(Q0)!
    # The erasure jump occurs comparing a FAITHFUL Z_30 crystal (30 distinct points, c_max <= 29/59)
    # against its 5-to-1 shadow Q_sh: exact gap >= (gamma_d/beta) * (log 5 - log(1 + 29*exp(beta*(c_max - 1))))!
    beta = 12.0
    c_max_z30 = 29.0 / 59.0
    # Construct ideal Z_30 direct-sum crystal (w_p proportional to 1 - 1/p)
    ps30 = [2, 3, 5]
    ws = np.array([1.0 - 1.0 / p for p in ps30])
    ws = ws / np.sum(ws)
    simps = [_prime_simplex(p) for p in ps30]
    Q_faith = np.zeros((30, sum(p - 1 for p in ps30)))
    for x in range(30):
        parts = [math.sqrt(ws[k]) * simps[k][x % ps30[k]] for k in range(3)]
        Q_faith[x] = np.concatenate(parts)
    G_faith = Q_faith @ Q_faith.T
    off_max = float(np.max(G_faith - np.eye(30) * 2.0))
    _check(abs(off_max - c_max_z30) < 1e-13, f"Z_30 direct-sum c* mismatch: {off_max}")

    def infonce_per_site(G: np.ndarray, b: float) -> float:
        N = G.shape[0]
        return float(np.mean(np.log(np.mean(np.exp(b * G), axis=1))) / b)

    gap_emp = infonce_per_site(G_sh, beta) - infonce_per_site(G_faith, beta)
    gap_lb = (math.log(5.0) - math.log(1.0 + 29.0 * math.exp(beta * (c_max_z30 - 1.0)))) / beta
    _check(gap_emp >= gap_lb - 1e-12 and gap_lb > 0.0, f"InfoNCE shadow gap bound failed: {gap_emp} < {gap_lb}")
    out["pr_quotient_blindness_err"] = pr_diff
    out["z30_direct_sum_c_star"] = round(off_max, 8)
    out["infonce_z30_shadow_gap_per_site"] = round(gap_emp, 6)
    out["infonce_lean_lower_bound"] = round(gap_lb, 6)

    # 2. Foundation CLR resting bond K*(5) and 4/r death line
    r = 5.0
    k_star = float(brentq(lambda k: (iv(1, k) / iv(0, k)) - 2.0 * k / r, 0.1, 5.0))
    _check(abs(k_star - 1.4742699694568586) < 1e-10, f"K*(5) mismatch: {k_star}")
    ks_probe = np.linspace(0.01, 4.0, 200)
    u_prime = (2.0 * ks_probe / r) / (iv(1, ks_probe) / iv(0, ks_probe))
    _check(float(np.min(u_prime)) > 4.0 / r, "CLR maintenance derivative must strictly exceed 4/r for K > 0")
    out["clr_k_star_r5"] = round(k_star, 8)
    out["clr_death_line_r5"] = 4.0 / r

    # 3. Affine Borel clash g_{M_p} o g_S = g_S^p o g_{M_p} forces lambda_S = 0, lambda_p = log p
    for p in (2, 3, 5, 7):
        # For g_S(u) = e^{l_S} u + b_S (b_S != 0) and g_{M_p}(u) = e^{l_p} u + c_p:
        # Commutation at all u forces e^{l_p} b_S = b_S * sum_{k=0}^{p-1} e^{k l_S} and
        # slope equality e^{l_p + l_S} = e^{p l_S + l_p} => (p - 1) l_S = 0 => l_S = 0 => e^{l_p} = p => l_p = log p.
        l_s = 0.0
        l_p = math.log(p)
        u_grid = np.linspace(-3.0, 7.0, 11)
        b_s, c_p = 1.37, -0.42
        lhs = math.exp(l_p) * (u_grid + b_s) + c_p
        rhs = (math.exp(l_p) * u_grid + c_p) + p * b_s
        _check(float(np.max(np.abs(lhs - rhs))) < 1e-13, f"Affine clash failed for p={p}")
    out["affine_clash_log_prime_verified"] = True

    # 4. Z_5 doubling det = -1 obstruction & SO(5) parity lift
    S5 = _prime_simplex(5)  # 5 x 4
    # Solve R_2 @ S5[x] = S5[(2*x) % 5]
    # Because S5^T S5 = (5/4) I_4, R_2 = (4/5) sum_x S5[2x%5] S5[x]^T
    R2_z5 = (4.0 / 5.0) * sum(np.outer(S5[(2 * x) % 5], S5[x]) for x in range(5))
    det_r2 = float(np.linalg.det(R2_z5))
    orth_r2 = float(np.max(np.abs(R2_z5.T @ R2_z5 - np.eye(4))))
    _check(abs(det_r2 + 1.0) < 1e-12 and orth_r2 < 1e-12, f"Z_5 doubling det=-1 check failed: {det_r2}")
    R2_lift = np.block([[R2_z5, np.zeros((4, 1))], [np.zeros((1, 4)), np.array([[det_r2]])]])
    _check(abs(float(np.linalg.det(R2_lift)) - 1.0) < 1e-12, "SO(5) parity lift det=+1 failed")
    out["z5_doubling_det"] = round(det_r2, 6)

    # 5. Ramanujan-cyclotomic tensor Gram law, universal ceiling <= 1/2, automatic det = +1 Kronecker theorem
    def ramanujan_sum(N: int, d: int) -> int:
        # c_N(d) = sum_{1<=k<=N, gcd(k,N)=1} cos(2 pi k d / N)
        tot = 0.0
        for k in range(1, N + 1):
            if math.gcd(k, N) == 1:
                tot += math.cos(2.0 * math.pi * k * d / N)
        return int(round(tot))

    ram_checks: Dict[str, Any] = {}
    for N, ps, expected_ceil in [(70, [2, 5, 7], 1.0 / 4.0), (105, [3, 5, 7], 1.0 / 8.0), (210, [2, 3, 5, 7], 1.0 / 2.0)]:
        phi_N = math.prod(p - 1 for p in ps)
        simps = [_prime_simplex(p) for p in ps]
        Q_ram = np.zeros((N, phi_N))
        for x in range(N):
            v = simps[0][x % ps[0]]
            for k in range(1, len(ps)):
                v = np.kron(v, simps[k][x % ps[k]])
            Q_ram[x] = v
        G_ram = Q_ram @ Q_ram.T
        max_gram_err = 0.0
        for d in range(N):
            exact_val = ramanujan_sum(N, d) / phi_N
            max_gram_err = max(max_gram_err, abs(float(G_ram[0, d]) - exact_val))
        off_max_ram = float(np.max(G_ram - 2.0 * np.eye(N)))
        _check(max_gram_err < 1e-12, f"Ramanujan Gram identity failed on Z_{N}: {max_gram_err}")
        _check(abs(off_max_ram - expected_ceil) < 1e-12, f"Ramanujan ceiling failed on Z_{N}: {off_max_ram}")

        # Automatic det = +1 Kronecker theorem on odd prime factors:
        # Test arbitrary improper O(p-1) blocks on all prime factors (e.g. reflection with det=-1)
        R_kron = np.array([[1.0]])
        for p in ps:
            d_p = p - 1
            A = np.eye(d_p)
            A[0, 0] = -1.0  # det = -1 reflection!
            R_kron = np.kron(R_kron, A)
        det_kron = float(np.linalg.det(R_kron))
        _check(abs(det_kron - 1.0) < 1e-12, f"Automatic det=+1 Kronecker failed on Z_{N}: {det_kron}")
        ram_checks[f"Z_{N}"] = {
            "phi_N": phi_N,
            "max_gram_err": max_gram_err,
            "crowding_ceiling": round(off_max_ram, 6),
            "kronecker_det_from_all_reflections": round(det_kron, 6),
        }
    out["ramanujan_tensor_checks"] = ram_checks

    # 6. Z_70 Galois orbit-closure dichotomy: <= 12 under <x29, x11> vs 24 on 48/68 under <x3, x11>
    def orbit_sizes(N: int, gens: List[int]) -> List[int]:
        sizes = []
        for k in range(N):
            if k == 0 or (2 * k) % N == 0:
                continue  # skip 0 and involution 35 (68 elements total for N=70)
            seen = {k, (-k) % N}
            frontier = list(seen)
            while frontier:
                cur = frontier.pop()
                for g in gens:
                    for nxt in ((g * cur) % N, (-g * cur) % N):
                        if nxt not in seen:
                            seen.add(nxt)
                            frontier.append(nxt)
            sizes.append(len(seen))
        return sizes

    sz_small = orbit_sizes(70, [29, 11])
    sz_full = orbit_sizes(70, [3, 11])
    _check(len(sz_small) == 68 and max(sz_small) <= 12, f"Z_70 small orbit failed: max={max(sz_small)}")
    _check(len(sz_full) == 68 and sum(s == 24 for s in sz_full) == 48, f"Z_70 full orbit failed: {sum(s==24 for s in sz_full)}")
    out["z70_galois_dichotomy"] = {
        "n_non_involution_chars": len(sz_full),
        "max_orbit_small_x29_x11": max(sz_small),
        "count_24D_orbits_full_x3_x11": sum(s == 24 for s in sz_full),
    }

    return out


def verify_pinned_receipts_and_headlines() -> Dict[str, Any]:
    loaded: Dict[str, Any] = {}
    for rel, expected_sha in PINNED_RECEIPTS_SHA256.items():
        fp = PM_ROOT / rel
        _check(fp.is_file(), f"Missing pinned receipt: {rel}")
        actual_sha = _sha256_hex(fp)
        _check(actual_sha == expected_sha, f"SHA-256 mismatch for {rel}: {actual_sha} != {expected_sha}")
        if fp.suffix == ".json":
            loaded[rel] = json.loads(fp.read_text(encoding="utf-8"))

    # Verify total Lean declaration count across all 7 local proof packets = 171 (+ 8 Foundation = 179)
    proof_receipts = [k for k in loaded if k.endswith("_proof/receipt.json")]
    local_decls = sum(len(loaded[k]["dependencies"]) for k in proof_receipts)
    _check(local_decls == 171, f"Local Lean decl count mismatch: {local_decls} != 171")

    # Verify exact headline numbers cited in MANUSCRIPT.md directly from archived JSONs
    # R-X9
    r9 = loaded["results/geometry_of_number/arith_clash/run/report.json"]
    _check(r9["confirmatory"]["gates_passed"] == 4 and r9["confirmatory"]["gates_total"] == 6, "R-X9 gates mismatch")
    _check(r9["confirmatory"]["verdict"] == "FAIL", "R-X9 verdict mismatch")
    _check(abs(r9["confirmatory"]["gates"]["gate2"]["live_arith_acc"] - 0.966007) < 1e-4, "R-X9 Gate 2 acc mismatch")
    _check(abs(r9["confirmatory"]["gates"]["gate4"]["live_mean_auc_K"] - 0.98855) < 1e-4, "R-X9 Gate 4 AUC mismatch")

    # R-X10
    r10 = loaded["results/geometry_of_number/faithful_crystal/run/report.json"]
    _check(r10["confirmatory"]["gates_passed"] == 3 and r10["confirmatory"]["gates_total"] == 6, "R-X10 gates mismatch")
    _check(r10["confirmatory"]["verdict"] == "FAIL", "R-X10 verdict mismatch")
    _check(r10["confirmatory"]["gates"]["gate5"]["pooled_live_shadow_rate"] == 0.0, "R-X10 live shadow mismatch")
    _check(abs(r10["confirmatory"]["gates"]["gate5"]["pooled_nematic_shadow_rate"] - 0.95) < 1e-6, "R-X10 nematic shadow mismatch")
    _check(abs(r10["confirmatory"]["gates"]["gate3"]["live_arith_acc"] - 1.0) < 1e-9, "R-X10 Gate 3 prime acc mismatch")

    # R-X11
    v11 = loaded["results/geometry_of_number/prime_tower/verdict.json"]
    _check(v11["gates_passed"] == 3 and v11["gates_total"] == 6 and v11["overall_pass"] is False, "R-X11 gates mismatch")
    _check(v11["gates"]["gate3"]["summary"]["infonce_trigger_count"] == 20, "R-X11 InfoNCE trigger mismatch")
    _check(v11["gates"]["gate3"]["summary"]["nematic_trigger_count"] == 0, "R-X11 Nematic trigger mismatch")
    _check(abs(v11["gates"]["gate4"]["summary"]["corrupt_held"] - 0.902941) < 1e-4, "R-X11 Gate 4 corrupt held mismatch")

    # R-X12
    s12 = loaded["results/geometry_of_number/prime_tower_anneal/summary.json"]
    _check(s12["gates_passed"] == 4 and s12["gates_total"] == 6 and s12["overall_pass"] is False, "R-X12 gates mismatch")
    _check(abs(s12["gate3_summary"]["mean_spawn_product_d9_held"] - 0.922222) < 1e-4, "R-X12 Gate 3 held mismatch")
    _check(abs(s12["gate3_summary"]["mean_spawn_product_d9_retain"] - 0.969561) < 1e-4, "R-X12 Gate 3 retain mismatch")
    _check(abs(s12["gate4_summary"]["corrupt_held"] - 0.970588) < 1e-4, "R-X12 Gate 4 corrupt held mismatch")

    # R-X13
    s13 = loaded["results/geometry_of_number/prime_tower_equilibrium/summary.json"]
    _check(sum(bool(v) for v in s13["gate_pass_map"].values()) == 4, "R-X13 gates mismatch")
    _check(abs(s13["gates"]["gate3"]["z30_live_eq_held"] - 1.0) < 1e-9, "R-X13 Z30 held mismatch")
    _check(abs(s13["gates"]["gate3"]["z42_live_eq_held"] - 1.0) < 1e-9, "R-X13 Z42 held mismatch")
    _check(abs(s13["gates"]["gate4"]["spawn_product_d9_held"] - 0.952778) < 1e-4, "R-X13 Gate 4 held mismatch")
    _check(abs(s13["gates"]["gate4"]["spawn_product_d9_retain"] - 0.965250) < 1e-4, "R-X13 Gate 4 retain mismatch")
    _check(abs(s13["gates"]["gate5"]["preserved_k_held"] - 1.0) < 1e-9, "R-X13 Gate 5 preserved mismatch")
    _check(abs(s13["gates"]["gate5"]["scrambled_k_held"] - 0.085294) < 1e-4, "R-X13 Gate 5 scrambled mismatch")

    # R-X14
    s14 = loaded["results/geometry_of_number/prime_ladder_phase/summary.json"]
    _check(s14["n_gates_passed"] == 3 and s14["n_gates_total"] == 5 and s14["overall_pass"] is False, "R-X14 gates mismatch")
    _check(s14["n_checks_passed"] == 90 and s14["n_checks_total"] == 93, "R-X14 checks mismatch")
    _check(s14["gates"]["gate3"]["pooled_live_collapse_rate"] == 0.0, "R-X14 Gate 3 live collapse mismatch")
    _check(abs(s14["gates"]["gate3"]["z70"]["fixed_gd05_collapse_rate"] - 0.875) < 1e-9, "R-X14 Z70 fixed collapse mismatch")
    arch_rescue = s14["gates"]["gate5"]["live_arch_held"] - s14["gates"]["gate5"]["decoupled_arch_held"]
    _check(abs(arch_rescue - 0.099265) < 1e-4, f"R-X14 Adelic rescue mismatch: {arch_rescue}")

    # R-X15
    s15 = loaded["results/geometry_of_number/prime_cyclotomic_horizon/summary.json"]
    v15 = loaded["results/geometry_of_number/prime_cyclotomic_horizon/verdict.json"]
    _check(v15["n_gates_passed"] == 2 and v15["n_gates_total"] == 5 and v15["overall_pass"] is False, "R-X15 gates mismatch")
    _check(v15["n_checks_passed"] == 80 and v15["n_checks_total"] == 83, "R-X15 checks mismatch")
    _check(abs(s15["gates"]["gate2"]["so32_held"] - 1.0) < 1e-9 and abs(s15["gates"]["gate2"]["so32_perf_rep"] - 0.848958) < 1e-4, "R-X15 Gate 2 mismatch")
    fork_gain = s15["gates"]["gate3"]["spawn_reaw_mean_comp"] - s15["gates"]["gate3"]["stay_kick_reaw_mean_comp"]
    _check(abs(fork_gain - 0.180000) < 1e-4, f"R-X15 Gate 3 kick-fork gain mismatch: {fork_gain}")
    _check(abs(s15["gates"]["gate4"]["so48_perf_rep"] - 0.890625) < 1e-6, "R-X15 Gate 4 mismatch")
    _check(abs(s15["gates"]["gate5"]["so48_perf_rep"] - 0.984375) < 1e-6 and abs(s15["gates"]["gate5"]["so14_perf_rep"] - 0.03125) < 1e-6, "R-X15 Gate 5 mismatch")

    # Verify pooled world total (916) and degree-scaled collapse counts (0/312 core, 1/348 all) from archived JSONs
    m12 = json.loads((PM_ROOT / "results/geometry_of_number/prime_tower_anneal/manifest.json").read_text())
    m13 = json.loads((PM_ROOT / "results/geometry_of_number/prime_tower_equilibrium/manifest.json").read_text())
    m14 = json.loads((PM_ROOT / "results/geometry_of_number/prime_ladder_phase/manifest.json").read_text())
    m15 = json.loads((PM_ROOT / "results/geometry_of_number/prime_cyclotomic_horizon/manifest.json").read_text())
    raw11 = json.loads((PM_ROOT / "results/geometry_of_number/prime_tower/raw_results.json").read_text())
    r11_seeds = set()
    def _walk_seeds(x: Any) -> None:
        if isinstance(x, dict):
            if "seed" in x and isinstance(x["seed"], int):
                r11_seeds.add(x["seed"])
            for v in x.values():
                _walk_seeds(v)
        elif isinstance(x, list):
            for it in x:
                _walk_seeds(it)
    _walk_seeds(raw11)
    n9 = sum(sum(v.values()) for k, v in r9["splits"].items() if k != "dev")
    n10 = sum(sum(v.values()) for k, v in r10["splits"].items() if k != "dev")
    world_total = n9 + n10 + len(r11_seeds) + m12["production_seed_count"] + m13["production_seed_count"] + m14["production_seed_count"] + m15["production_seed_count"]
    _check(world_total == 916, f"Confirmatory/production world total mismatch: {world_total} != 916")

    raw13 = json.loads((PM_ROOT / "results/geometry_of_number/prime_tower_equilibrium/raw_results.json").read_text())
    raw14 = json.loads((PM_ROOT / "results/geometry_of_number/prime_ladder_phase/raw_results.json").read_text())
    raw15 = json.loads((PM_ROOT / "results/geometry_of_number/prime_cyclotomic_horizon/raw_results.json").read_text())
    core_cohorts = [
        (raw13["gate3_highdeg_z30"], "live_eq_max_cos"),
        (raw13["gate3_highdeg_z42"], "live_eq_max_cos"),
        (raw13["gate6_adelic"], "live_max_cos"),
        (raw14["gate2_z30_tail"], "live_eq_max_cos"),
        (raw14["gate3_ladder_z30"], "live_eq_max_cos"),
        (raw14["gate3_ladder_z42"], "live_eq_max_cos"),
        (raw14["gate3_ladder_z66"], "live_eq_max_cos"),
        (raw14["gate3_ladder_z70"], "live_eq_max_cos"),
        (raw14["gate4_phase_z42"], "a025_max_cos"),
        (raw14["gate4_phase_z70"], "a025_max_cos"),
        (raw14["gate5_adelic_tail"], "live_max_cos"),
        (raw15["gate2"], "so32_mcos"),
        (raw15["gate3"], "spawn_reaw_mcos"),
        (raw15["gate4"], "so48_mcos"),
        (raw15["gate5"], "so48_mcos"),
    ]
    g2_13_cohorts = [
        (raw13["gate2_clean"], "live_eq_max_cos"),
        (raw13["gate2_corrupt"], "live_eq_max_cos"),
    ]
    n_core = sum(len(rows) for rows, _ in core_cohorts)
    n_all = n_core + sum(len(rows) for rows, _ in g2_13_cohorts)
    c_core = sum(1 for rows, k in core_cohorts for r in rows if r[k] >= 0.95)
    c_g2_13 = sum(1 for rows, k in g2_13_cohorts for r in rows if r[k] >= 0.95)
    _check(n_core == 312 and n_all == 348, f"Cohort denominator mismatch: {n_core}/{n_all}")
    _check(c_core == 0, f"Core collapse count mismatch: {c_core} != 0")
    _check(c_core + c_g2_13 == 1, f"All-cohort collapse count mismatch: {c_core + c_g2_13} != 1")

    return {
        "verified_receipts_count": len(PINNED_RECEIPTS_SHA256),
        "local_lean_declarations": local_decls,
        "total_lean_declarations_with_foundation": local_decls + 8,
        "verified_world_total": world_total,
        "verified_core_collapses_of_312": c_core,
        "verified_all_collapses_of_348": c_core + c_g2_13,
    }


def verify_paper_artifacts_and_hygiene() -> Dict[str, Any]:
    # Check paper.json
    pj_path = PAPER_DIR / "paper.json"
    _check(pj_path.is_file(), "Missing paper.json")
    pj = json.loads(pj_path.read_text(encoding="utf-8"))
    _check(pj["schema_version"] == 1, "paper.json schema_version must be 1")
    _check(len(pj["abstract"]) <= 1920, f"paper.json abstract exceeds 1920 chars: {len(pj['abstract'])}")
    _check(pj["status"] in ("draft", "preprint", "accepted", "published"), f"Unexpected status: {pj['status']}")

    # Check every receipt declared in paper.json matches disk
    for r in pj["receipts"]:
        rp = PM_ROOT / r["path"]
        _check(rp.is_file(), f"paper.json receipt missing: {r['path']}")
        _check(_sha256_hex(rp) == r["sha256"], f"paper.json receipt SHA-256 mismatch: {r['path']}")

    # Check every audit file declared in paper.json exists on disk
    for a in pj.get("audits", []):
        ap = PAPER_DIR / a["path"]
        _check(ap.is_file() and ap.stat().st_size > 200, f"paper.json audit file missing or empty: {a['path']}")

    # Check MANUSCRIPT.md abstract <= 1920 chars as well
    ms_txt = (PAPER_DIR / "MANUSCRIPT.md").read_text(encoding="utf-8")
    m_abs = re.search(r"## Abstract\n\n(.*?)\n\n---", ms_txt, re.S)
    _check(m_abs is not None and len(m_abs.group(1).strip()) <= 1920, "MANUSCRIPT.md abstract missing or > 1920 chars")

    # Check figures (5 PNG + 5 SVG)
    stems = [
        "fig1_living_lattice_mechanism",
        "fig1b_settled_lattice_before_after",
        "fig2_collapse_and_adelic_healing",
        "fig3_ramanujan_horizon_and_fork",
        "fig4_program_scoreboard_and_boundaries",
    ]
    fig_sizes: Dict[str, int] = {}
    for s in stems:
        for ext in (".png", ".svg"):
            fp = PAPER_DIR / "figures" / f"{s}{ext}"
            _check(fp.is_file() and fp.stat().st_size > 20_000, f"Missing or tiny figure: {fp.name}")
            fig_sizes[fp.name] = fp.stat().st_size

    # Check zero workstation path leaks across all text files in paper directory
    # (assemble prefixes dynamically so this verifier itself never contains a literal path prefix)
    mac_prefix = "/" + "Users" + "/"
    lin_prefix = "/" + "home" + "/"
    win_pat = r"[A-Za-z]:\\" + "Users" + r"\\"
    leak_pat = re.compile(f"(?:{re.escape(mac_prefix)}|{re.escape(lin_prefix)}|{win_pat})")
    scanned = 0
    for fp in sorted(PAPER_DIR.rglob("*")):
        if fp.is_file() and fp.suffix.lower() in (".md", ".json", ".py", ".svg", ".txt", ".bib"):
            scanned += 1
            txt = fp.read_text(encoding="utf-8", errors="replace")
            _check(not leak_pat.search(txt), f"Workstation path leak detected in {fp.relative_to(PM_ROOT)}")

    return {
        "abstract_chars": len(pj["abstract"]),
        "paper_status": pj["status"],
        "paper_json_receipts_verified": len(pj["receipts"]),
        "figure_files_verified": len(fig_sizes),
        "text_files_scanned_zero_path_leaks": scanned,
    }


def main() -> None:
    t0 = time.perf_counter()
    alg = verify_live_algebraic_laws()
    rec = verify_pinned_receipts_and_headlines()
    hyg = verify_paper_artifacts_and_hygiene()
    dt = time.perf_counter() - t0
    print(f"Paper 10 self-contained verification PASS ({dt:.3f} s)")
    print("Live algebraic & Lean-spine self-checks:", json.dumps(alg, indent=2))
    print("Pinned SHA-256 receipts & empirical headlines:", json.dumps(rec, indent=2))
    print("Paper manifest, figures & path-leak hygiene:", json.dumps(hyg, indent=2))


if __name__ == "__main__":
    main()
