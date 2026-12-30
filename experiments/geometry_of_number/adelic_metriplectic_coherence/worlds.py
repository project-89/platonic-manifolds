"""Deterministic, split-isolated world generators for Experiment R-J13."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Strict DEV (< 2,000,000) vs Sealed Confirmatory (>= 2,000,000) Seed Splits
# ---------------------------------------------------------------------------

DEV_GATE1_SEEDS: Tuple[int, ...] = (1500000, 1500001, 1500002, 1500003)
DEV_GATE2_SEEDS: Tuple[int, ...] = tuple(range(1500100, 1500106))
DEV_GATE3_SEEDS: Tuple[int, ...] = tuple(range(1500200, 1500206))
DEV_GATE4_SEEDS: Tuple[int, ...] = tuple(range(1500300, 1500306))

CONFIRM_GATE1_SEEDS: Tuple[int, ...] = (2000000, 2000001, 2000002, 2000003)
CONFIRM_GATE2_SEEDS: Tuple[int, ...] = tuple(range(2000100, 2000124))
CONFIRM_GATE3_SEEDS: Tuple[int, ...] = tuple(range(2000200, 2000224))
CONFIRM_GATE4_SEEDS: Tuple[int, ...] = tuple(range(2000300, 2000316))

# Gate 4 prime splits (strictly disjoint from each other and from exploratory 101..179!)
DEV_GATE4_PRIMES: Tuple[int, ...] = (71, 73, 79, 83, 89, 97)
CONFIRM_GATE4_PRIMES: Tuple[int, ...] = (
    307, 311, 313, 317, 331, 337, 347, 349,
    353, 359, 367, 373, 379, 383, 389, 397,
)

# Gate 2 witness clocks (proven in Theorem 2) and extra pool of odd prime clocks
QR_WITNESS_CLOCKS: Tuple[int, ...] = (3, 7, 23, 71, 311, 479)
EXTRA_CLOCK_POOL: Tuple[int, ...] = (
    11, 13, 17, 19, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173,
    179, 181, 191, 193, 197, 199,
)
GATE2_NORMALIZER_PRIMES: Tuple[int, ...] = (19, 23, 29, 31, 37)

# Gate 3 compact 4-clock modular horizon M = 3 * 5 * 7 * 11 = 1155
GATE3_MODULI: Tuple[int, ...] = (3, 5, 7, 11)
GATE3_HORIZON_M: int = 3 * 5 * 7 * 11  # 1155
# Fixed apparatus log-scale bandwidth (strictly target-independent; zero bits of N_true leakage)
GATE3_SIGMA_R: float = 0.0012


@dataclass(frozen=True)
class Gate2World:
    seed: int
    q_norm: int
    pool_matrices: np.ndarray           # shape (24, q_norm, q_norm) float64
    commuting_pool_matrices: np.ndarray # shape (24, q_norm, q_norm) float64 (dilations replaced by commuting shifts)
    pool_is_dilation: np.ndarray        # shape (24,) bool (8 True, 16 False)
    pool_kind: Tuple[str, ...]          # 'dilation' | 'non_affine_perm' | 'commuting_shift'
    clock_bank: Tuple[int, ...]         # 12 odd prime clocks (6 witness + 6 random extra)
    artin_noise: np.ndarray             # shape (12,) observation noise on d=2..13
    scrambled_order: Tuple[int, ...]    # unconditioned uniform random permutation of 2..13


@dataclass(frozen=True)
class Gate3World:
    seed: int
    moduli: Tuple[int, ...]
    horizon_m: int
    n_true: int
    candidates: np.ndarray          # shape (96,) int64
    true_idx: int
    is_wrap_alias: np.ndarray       # shape (96,) bool (24 True)
    is_local_decoy: np.ndarray      # shape (96,) bool (24 True)
    log_n_obs: float
    sigma_r: float
    clock_phases_obs: np.ndarray    # shape (4,) complex128 unit-modulus noisy clock phasors


@dataclass(frozen=True)
class Gate4World:
    seed: int
    prime_q: int
    is_dev: bool


def _shift_matrix(q: int, k: int = 1) -> np.ndarray:
    m = np.zeros((q, q), dtype=np.float64)
    for x in range(q):
        m[(x + k) % q, x] = 1.0
    return m


def _dilation_matrix(q: int, a: int) -> np.ndarray:
    m = np.zeros((q, q), dtype=np.float64)
    for x in range(q):
        m[(a * x) % q, x] = 1.0
    return m


def _is_affine_perm(perm: np.ndarray) -> bool:
    q = len(perm)
    step = int((perm[1] - perm[0]) % q)
    return all(int((perm[(x + 1) % q] - perm[x]) % q) == step for x in range(q))


def _random_non_affine_perm_matrix(rng: np.random.Generator, q: int) -> np.ndarray:
    for _ in range(128):
        tail = rng.permutation(np.arange(1, q))
        perm = np.concatenate(([0], tail))
        if not _is_affine_perm(perm):
            m = np.zeros((q, q), dtype=np.float64)
            for x in range(q):
                m[int(perm[x]), x] = 1.0
            return m
    raise RuntimeError("Failed to draw non-affine permutation")


def _perturb_matrix(rng: np.random.Generator, mat: np.ndarray, sigma: float) -> np.ndarray:
    """Apply small orthogonal-like additive matrix noise (preserving approximate unitarity)."""
    noise = rng.normal(0.0, sigma / np.sqrt(mat.shape[0]), size=mat.shape)
    u, _, vt = np.linalg.svd(mat + noise, full_matrices=False)
    return u @ vt


def generate_gate2_world(seed: int) -> Gate2World:
    rng = np.random.default_rng(seed)
    q_norm = int(GATE2_NORMALIZER_PRIMES[int(rng.integers(0, len(GATE2_NORMALIZER_PRIMES)))])
    sigma = float(rng.uniform(0.10, 0.20))

    # 8 genuine unit dilations a in {2..q-1} (and matched commuting-shift replacements for commuting control)
    a_choices = rng.choice(np.arange(2, q_norm), size=8, replace=False)
    k_repl = rng.choice(np.arange(1, q_norm), size=8, replace=False)
    mats = []
    comm_mats = []
    kinds = []
    for a, kr in zip(a_choices, k_repl):
        mats.append(_perturb_matrix(rng, _dilation_matrix(q_norm, int(a)), sigma))
        comm_mats.append(_perturb_matrix(rng, _shift_matrix(q_norm, int(kr)), sigma))
        kinds.append("dilation")
    # 8 non-affine scrambled permutations fixing 0
    for _ in range(8):
        m_na = _perturb_matrix(rng, _random_non_affine_perm_matrix(rng, q_norm), sigma)
        mats.append(m_na)
        comm_mats.append(m_na)
        kinds.append("non_affine_perm")
    # 8 commuting shifts S^k (k in 1..q-1)
    k_choices = rng.choice(np.arange(1, q_norm), size=8, replace=False)
    for k in k_choices:
        m_sh = _perturb_matrix(rng, _shift_matrix(q_norm, int(k)), sigma)
        mats.append(m_sh)
        comm_mats.append(m_sh)
        kinds.append("commuting_shift")

    perm_idx = rng.permutation(24)
    pool_matrices = np.stack([mats[int(i)] for i in perm_idx], axis=0)
    commuting_pool_matrices = np.stack([comm_mats[int(i)] for i in perm_idx], axis=0)
    pool_kind = tuple(kinds[int(i)] for i in perm_idx)
    pool_is_dilation = np.array([k == "dilation" for k in pool_kind], dtype=bool)

    extra_idx = rng.choice(len(EXTRA_CLOCK_POOL), size=6, replace=False)
    extra_clocks = tuple(sorted(EXTRA_CLOCK_POOL[int(i)] for i in extra_idx))
    clock_bank = QR_WITNESS_CLOCKS + extra_clocks

    # Bounded observation noise on pure Artin-orbit gain for d = 2..13
    artin_noise = rng.uniform(-0.07, 0.07, size=12)

    # Unconditioned uniform random permutation of 2..13 for honest scrambled-order ablation
    base = list(range(2, 14))
    scrambled = [int(x) for x in rng.permutation(base)]

    return Gate2World(
        seed=int(seed),
        q_norm=q_norm,
        pool_matrices=pool_matrices,
        commuting_pool_matrices=commuting_pool_matrices,
        pool_is_dilation=pool_is_dilation,
        pool_kind=pool_kind,
        clock_bank=clock_bank,
        artin_noise=artin_noise,
        scrambled_order=tuple(scrambled),
    )


def generate_gate3_world(seed: int) -> Gate3World:
    rng = np.random.default_rng(seed)
    m_hor = GATE3_HORIZON_M
    n_true = int(rng.integers(80000, 350000))

    # Build 96-resonator candidate bank:
    # 1 exact target + 24 modular wrap aliases (N + k*M) + 24 local real-only decoys (N + delta) + 47 background
    cand_list = [n_true]
    wrap_flags = [False]
    local_flags = [False]
    used = {n_true}

    for k in list(range(-12, 0)) + list(range(1, 13)):
        c = n_true + k * m_hor
        cand_list.append(c)
        wrap_flags.append(True)
        local_flags.append(False)
        used.add(c)

    for delta in list(range(-12, 0)) + list(range(1, 13)):
        c = n_true + delta
        cand_list.append(c)
        wrap_flags.append(False)
        local_flags.append(True)
        used.add(c)

    while len(cand_list) < 96:
        offset = int(rng.integers(-15000, 15001))
        c = n_true + offset
        if c > 1000 and c not in used and (c - n_true) % m_hor != 0 and abs(c - n_true) > 15:
            cand_list.append(c)
            wrap_flags.append(False)
            local_flags.append(False)
            used.add(c)

    perm = rng.permutation(96)
    candidates = np.array([cand_list[int(i)] for i in perm], dtype=np.int64)
    is_wrap = np.array([wrap_flags[int(i)] for i in perm], dtype=bool)
    is_local = np.array([local_flags[int(i)] for i in perm], dtype=bool)
    true_idx = int(np.where(candidates == n_true)[0][0])

    # Fixed target-independent apparatus log-scale bandwidth GATE3_SIGMA_R = 0.0012 (zero N_true leakage).
    # For N in [80000, 350000] and M = 1155: minimal wrap jump M/N >= 0.00330 (>= 2.75*sigma_r -> a_R < 0.0006),
    # while maximal local jump 12/N <= 0.00015 (<= 0.125*sigma_r -> a_R >= 0.984).
    sigma_r = GATE3_SIGMA_R
    log_n_obs = float(np.log(float(n_true)) + rng.normal(0.0, 0.08 * sigma_r))

    # Noisy modular clock phasors exp(2*pi*i * (N_true / q_l) + i * eps_l)
    clock_phases = []
    for q in GATE3_MODULI:
        phase_err = float(rng.normal(0.0, 0.14))
        angle = 2.0 * np.pi * float(n_true % q) / float(q) + phase_err
        clock_phases.append(np.exp(1j * angle))
    clock_phases_obs = np.array(clock_phases, dtype=np.complex128)

    return Gate3World(
        seed=int(seed),
        moduli=GATE3_MODULI,
        horizon_m=m_hor,
        n_true=n_true,
        candidates=candidates,
        true_idx=true_idx,
        is_wrap_alias=is_wrap,
        is_local_decoy=is_local,
        log_n_obs=log_n_obs,
        sigma_r=sigma_r,
        clock_phases_obs=clock_phases_obs,
    )


def generate_gate4_world(seed: int, index: int, smoke: bool = False) -> Gate4World:
    primes = DEV_GATE4_PRIMES if smoke else CONFIRM_GATE4_PRIMES
    return Gate4World(
        seed=int(seed),
        prime_q=int(primes[index]),
        is_dev=bool(smoke),
    )
