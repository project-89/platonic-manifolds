"""Physics engine for Experiment R-J16 (CRT Invariant-Subspace Spectral Splitting & Classical Compression Wall)."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import sparse

from worlds import (
    COMPRESSION_MODES,
    CONFIRM_SWEEP_MS,
    DEV_SWEEP_MS,
    HEALING_AMPS,
    WEYL_GENERATORS,
    RingClockTask,
)

PHIS_REF: Tuple[float, ...] = (math.pi / 3.0, math.pi / 5.0, math.pi / 7.0, math.pi / 11.0)
ORTHO_HARMONICS: Tuple[int, ...] = (1, 4, 7)
ORTHO_WEIGHTS: Tuple[float, ...] = (1.00, 0.80, 0.55)

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)
_THETA_GL = 0.5 * math.pi * (_GL_NODES + 1.0)
_WEIGHT_GL = 0.5 * _GL_WEIGHTS


# ---------------------------------------------------------------------------
# 1. Foundation CliffordCLR & Exact Finite-Ring Operators
# ---------------------------------------------------------------------------

def rg_bessel(k: np.ndarray | float) -> np.ndarray:
    """Exact 2D U(1) Bessel ratio R_0(K) = I_1(K) / I_0(K) via 64-pt Gauss-Legendre."""
    arr = np.asarray(k, dtype=np.float64)
    scalar = arr.ndim == 0
    kv = np.atleast_1d(arr)
    arg = kv[:, None] * np.cos(_THETA_GL)[None, :]
    shift = np.max(arg, axis=1, keepdims=True)
    ew = np.exp(arg - shift) * _WEIGHT_GL[None, :]
    out = np.sum(ew * np.cos(_THETA_GL)[None, :], axis=1) / np.sum(ew, axis=1)
    return float(out[0]) if scalar else out


def clr_drift(eta: float, r_eff: float, c_drive: np.ndarray | float, k: np.ndarray | float) -> np.ndarray | float:
    """Exact Foundation.Rung0.clrDrift: eta * (c * R_0(K) - 2 K / r_eff)."""
    return eta * (np.asarray(c_drive, dtype=np.float64) * rg_bessel(k) - 2.0 * np.asarray(k, dtype=np.float64) / r_eff)


def perm_weyl(n: int, shift_k: int, dil_a: int) -> np.ndarray:
    """Permutation x -> (dil_a * x + shift_k) mod n."""
    x = np.arange(n, dtype=np.int64)
    return (dil_a * x + shift_k) % n


def perm_to_csr(perm: np.ndarray) -> sparse.csr_matrix:
    n = len(perm)
    cols = np.arange(n, dtype=np.int64)
    return sparse.csr_matrix((np.ones(n, dtype=np.complex128), (perm, cols)), shape=(n, n))


def perm_to_dense(perm: np.ndarray) -> np.ndarray:
    n = len(perm)
    m = np.zeros((n, n), dtype=np.complex128)
    m[perm, np.arange(n)] = 1.0
    return m


def ortho_smooth_potential(n: int, amp: float = 1.05) -> np.ndarray:
    """Smooth orthogonal {1, 4, 7} harmonic potential matching R-J15."""
    x = np.arange(n, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)
    for h_idx, w in zip(ORTHO_HARMONICS, ORTHO_WEIGHTS):
        v += w * np.cos(2.0 * math.pi * h_idx * x / float(n))
    return amp * v


def build_weyl_bank(n: int, gens: Sequence[int] = WEYL_GENERATORS) -> Tuple[List[np.ndarray], List[np.ndarray], List[sparse.csr_matrix], List[sparse.csr_matrix]]:
    perms = [perm_weyl(n, 1, a) for a in gens]
    inv_perms = [np.argsort(p) for p in perms]
    csrs = [perm_to_csr(p) for p in perms]
    csrs_dag = [c.conj().T.tocsr() for c in csrs]
    return perms, inv_perms, csrs, csrs_dag


def build_h_sparse(
    v_diag: np.ndarray,
    csrs: Sequence[sparse.csr_matrix],
    csrs_dag: Sequence[sparse.csr_matrix],
    k_vec: np.ndarray,
    phis: np.ndarray,
) -> sparse.csr_matrix:
    n = len(v_diag)
    g = len(csrs)
    h = sparse.diags(v_diag.astype(np.complex128), format="csr")
    for idx in range(g):
        kv = float(k_vec[idx])
        if kv <= 0.0:
            continue
        c = (kv / (2.0 * g)) * np.exp(1j * float(phis[idx]))
        h = h + c * csrs[idx] + np.conj(c) * csrs_dag[idx]
    return h


def build_h_dense(
    v_diag: np.ndarray,
    perms: Sequence[np.ndarray],
    k_vec: np.ndarray,
    phis: np.ndarray,
) -> np.ndarray:
    n = len(v_diag)
    g = len(perms)
    h = np.diag(v_diag.astype(np.complex128))
    cols = np.arange(n)
    for idx in range(g):
        kv = float(k_vec[idx])
        if kv <= 0.0:
            continue
        c = (kv / (2.0 * g)) * np.exp(1j * float(phis[idx]))
        p = perms[idx]
        h[p, cols] += c
        h[cols, p] += np.conj(c)
    return h


def live_heisenberg_drives_sparse(h_sparse: sparse.csr_matrix, csrs: Sequence[sparse.csr_matrix]) -> np.ndarray:
    """Exact live Heisenberg commutator drive c_e(H) = ||[H, U_e]||_F^2 / (2 ||H - (Tr H/n)I||_F^2)."""
    n = h_sparse.shape[0]
    tr_mean = complex(h_sparse.diagonal().sum()) / float(n)
    h_tr = h_sparse - tr_mean * sparse.eye(n, format="csr", dtype=np.complex128)
    nh2 = float(np.sum(np.abs(h_tr.data) ** 2))
    if nh2 <= 1e-30:
        return np.zeros(len(csrs), dtype=np.float64)
    out = np.zeros(len(csrs), dtype=np.float64)
    for idx, u in enumerate(csrs):
        comm = h_sparse @ u - u @ h_sparse
        out[idx] = float(np.sum(np.abs(comm.data) ** 2)) / (2.0 * nh2)
    return out


def dft_matrix_exact(n: int) -> np.ndarray:
    """Exact unitary DFT matrix F_{x, k} = (1 / sqrt(n)) exp(+2 pi i ((x * k) mod n) / n) matching Lean dftMatrix."""
    x = np.arange(n, dtype=np.int64)[:, None]
    k = np.arange(n, dtype=np.int64)[None, :]
    xk = ((x * k) % n).astype(np.float64)
    return np.exp(2j * math.pi * xk / float(n)) / math.sqrt(float(n))


def to_fourier_basis(h_dense: np.ndarray) -> np.ndarray:
    """Exact unitary conjugation F^H H F where F_{x,k} = (1/sqrt(N)) exp(+2 pi i x k / N)."""
    # F^H u = fft(u, norm='ortho') and (H F)_{x,k} = ifft_rows? Note: ifft uses +2pi i!
    # Check: (F^H H F)_{k',k} = sum_{x,y} F^*_{x,k'} H_{x,y} F_{y,k}
    # Step 1: A_{x,k} = sum_y H_{x,y} F_{y,k} = ifft(H, axis=1, norm='ortho')
    # Step 2: B_{k',k} = sum_x F^*_{x,k'} A_{x,k} = fft(A, axis=0, norm='ortho')
    return np.fft.fft(np.fft.ifft(h_dense, axis=1, norm="ortho"), axis=0, norm="ortho")


def crt_offblock_leakage(h_dense: np.ndarray, p1: int, p2: int) -> float:
    """Frobenius norm of all Fourier-basis matrix entries connecting distinct gcd(k, N) strata."""
    n = p1 * p2
    hf = to_fourier_basis(h_dense)
    gcds = np.array([math.gcd(k, n) for k in range(n)], dtype=np.int64)
    mask = gcds[:, None] != gcds[None, :]
    return float(np.linalg.norm(hf[mask]))


def qr_coset_offblock_leakage(h_dense: np.ndarray) -> float:
    """Frobenius norm of Fourier entries coupling {0}, quadratic residues, and non-residues mod prime q."""
    q = h_dense.shape[0]
    hf = to_fourier_basis(h_dense)
    labels = np.zeros(q, dtype=np.int64)
    for k in range(1, q):
        labels[k] = 1 if pow(k, (q - 1) // 2, q) == 1 else 2
    mask = labels[:, None] != labels[None, :]
    return float(np.linalg.norm(hf[mask]))


# ---------------------------------------------------------------------------
# 2. Spectral Diagnostics & Exact Adaptive-Bandwidth Hellmann-Feynman Ascent
# ---------------------------------------------------------------------------

def consecutive_gap_ratio(eigs: np.ndarray, bulk_lo: float = 0.10, bulk_hi: float = 0.90) -> float:
    n = len(eigs)
    lo = int(bulk_lo * n)
    hi = max(lo + 4, int(bulk_hi * n))
    sub = np.sort(np.asarray(eigs, dtype=np.float64))[lo:hi]
    span = max(1.0, float(sub[-1] - sub[0]))
    tol = 1e-12 * span
    s = np.diff(sub)
    s = s[s > tol]
    if len(s) < 2:
        return 0.0
    return float(np.mean(np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])))


def unfold_bulk_spectrum(eigs: np.ndarray, bandwidth_frac: float = 0.06, bulk_lo: float = 0.10, bulk_hi: float = 0.90) -> Tuple[np.ndarray, float]:
    from scipy.special import ndtr

    ev = np.sort(np.asarray(eigs, dtype=np.float64))
    n = len(ev)
    span = max(float(ev[-1] - ev[0]), 1e-12)
    sigma = bandwidth_frac * span
    z = (ev[:, None] - ev[None, :]) / sigma
    cdf = np.sum(ndtr(z), axis=1)
    lo = int(bulk_lo * n)
    hi = max(lo + 6, int(bulk_hi * n))
    unf = cdf[lo:hi]
    diffs = np.diff(unf)
    mean_s = max(float(np.mean(diffs)), 1e-12)
    unf_norm = (unf - unf[0]) / mean_s
    min_diff = float(np.min(np.diff(unf_norm)))
    return unf_norm, min_diff


def compute_multi_rmt_diagnostics(eigs: np.ndarray) -> Dict[str, Any]:
    ev = np.sort(np.asarray(eigs, dtype=np.float64))
    r_mean = consecutive_gap_ratio(ev, 0.10, 0.90)
    unf, min_diff = unfold_bulk_spectrum(ev, bandwidth_frac=0.06, bulk_lo=0.10, bulk_hi=0.90)
    s = np.sort(np.diff(unf))
    p_small = float(np.mean(s < 0.25))

    m = len(s)
    ecdf_hi = np.arange(1, m + 1, dtype=np.float64) / float(m)
    ecdf_lo = np.arange(0, m, dtype=np.float64) / float(m)

    cdf_p = 1.0 - np.exp(-s)
    cdf_o = 1.0 - np.exp(-0.25 * math.pi * (s ** 2))
    # GUE Wigner surmise CDF: 1 - (1 + (8/pi) s^2) exp(-4 s^2 / pi)? Wait: exact integral of (32/pi^2) s^2 exp(-4 s^2 / pi)
    # Using erf: F_GUE(s) = erf(2 s / sqrt(pi)) - (4 s / pi) exp(-4 s^2 / pi)
    from scipy.special import erf
    cdf_u = erf(2.0 * s / math.sqrt(math.pi)) - (4.0 * s / math.pi) * np.exp(-4.0 * (s ** 2) / math.pi)

    ks_p = float(np.max(np.maximum(np.abs(ecdf_hi - cdf_p), np.abs(ecdf_lo - cdf_p))))
    ks_o = float(np.max(np.maximum(np.abs(ecdf_hi - cdf_o), np.abs(ecdf_lo - cdf_o))))
    ks_u = float(np.max(np.maximum(np.abs(ecdf_hi - cdf_u), np.abs(ecdf_lo - cdf_u))))
    ks_map = {"POISSON": ks_p, "GOE": ks_o, "GUE": ks_u}
    ks_class = min(ks_map, key=ks_map.get)

    # Long-range number variance Sigma^2(L = 3.0) over 48 deterministic interior windows
    L = 3.0
    max_start = max(float(unf[-1]) - L, 1e-6)
    starts = np.linspace(0.0, max_start, 48)
    counts = np.searchsorted(unf, starts + L, side="right") - np.searchsorted(unf, starts, side="left")
    sigma2 = float(np.mean((counts.astype(np.float64) - L) ** 2))

    return {
        "r_mean": r_mean,
        "min_unfolded_diff": min_diff,
        "p_small_025": p_small,
        "ks_poisson": ks_p,
        "ks_goe": ks_o,
        "ks_gue": ks_u,
        "ks_class": ks_class,
        "sigma2_l3": sigma2,
    }


def sff_dist_value(eigs: np.ndarray, tau_frac: float = 0.55) -> float:
    ev = np.sort(np.asarray(eigs, dtype=np.float64))
    n = len(ev)
    tau = max(tau_frac * float(ev[-1] - ev[0]) / float(n), 1e-12)
    diff = ev[:, None] - ev[None, :]
    return -float(np.sum(np.exp(-0.5 * (diff / tau) ** 2))) / float(n)


def sff_dist_and_grad_phi_perm(
    h_dense: np.ndarray,
    perms: Sequence[np.ndarray],
    inv_perms: Sequence[np.ndarray],
    k_vec: np.ndarray,
    phis: np.ndarray,
    tau_frac: float = 0.55,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact adaptive-bandwidth Hellmann-Feynman S_spec(H) and dS_spec/dPhi (permutation fast path)."""
    n = h_dense.shape[0]
    g = len(perms)
    ev, vecs = np.linalg.eigh(h_dense)
    tau = max(tau_frac * float(ev[-1] - ev[0]) / float(n), 1e-12)
    diff = ev[:, None] - ev[None, :]
    w = np.exp(-0.5 * (diff / tau) ** 2)
    s_val = -float(np.sum(w)) / float(n)
    g_e = (2.0 / (float(n) * tau * tau)) * np.sum(diff * w, axis=1)
    ds_dtau = -float(np.sum((diff ** 2) * w)) / (float(n) * (tau ** 3))
    g_e[-1] += ds_dtau * (tau_frac / float(n))
    g_e[0] -= ds_dtau * (tau_frac / float(n))

    grad_phi = np.zeros(g, dtype=np.float64)
    v_conj = vecs.conj()
    for idx in range(g):
        kv = float(k_vec[idx])
        if kv <= 0.0:
            continue
        p = perms[idx]
        ip = inv_perms[idx]
        c_pos = 1j * (kv / (2.0 * g)) * np.exp(1j * float(phis[idx]))
        c_neg = -1j * (kv / (2.0 * g)) * np.exp(-1j * float(phis[idx]))
        # (dH/dphi @ vecs)[row, m] = c_pos * vecs[ip[row], m] + c_neg * vecs[p[row], m]
        dh_v = c_pos * vecs[ip, :] + c_neg * vecs[p, :]
        diag_v = np.sum(v_conj * dh_v, axis=0).real
        grad_phi[idx] = float(np.dot(g_e, diag_v))
    return s_val, grad_phi, ev


def sff_dist_and_grad_phi_dense_ops(
    h_dense: np.ndarray,
    u_ops: Sequence[np.ndarray],
    k_vec: np.ndarray,
    phis: np.ndarray,
    tau_frac: float = 0.55,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact adaptive-bandwidth Hellmann-Feynman S_spec(H) and dS_spec/dPhi for dense M x M operators."""
    m = h_dense.shape[0]
    g = len(u_ops)
    ev, vecs = np.linalg.eigh(h_dense)
    tau = max(tau_frac * float(ev[-1] - ev[0]) / float(m), 1e-12)
    diff = ev[:, None] - ev[None, :]
    w = np.exp(-0.5 * (diff / tau) ** 2)
    s_val = -float(np.sum(w)) / float(m)
    g_e = (2.0 / (float(m) * tau * tau)) * np.sum(diff * w, axis=1)
    ds_dtau = -float(np.sum((diff ** 2) * w)) / (float(m) * (tau ** 3))
    g_e[-1] += ds_dtau * (tau_frac / float(m))
    g_e[0] -= ds_dtau * (tau_frac / float(m))

    grad_phi = np.zeros(g, dtype=np.float64)
    v_conj = vecs.conj()
    for idx in range(g):
        kv = float(k_vec[idx])
        if kv <= 0.0:
            continue
        c_pos = 1j * (kv / (2.0 * g)) * np.exp(1j * float(phis[idx]))
        u = u_ops[idx]
        dh = c_pos * u + np.conj(c_pos) * u.conj().T
        diag_v = np.sum(v_conj * (dh @ vecs), axis=0).real
        grad_phi[idx] = float(np.dot(g_e, diag_v))
    return s_val, grad_phi, ev


# ---------------------------------------------------------------------------
# 3. Gate 1: Formal Spot Checks & Autonomous Metriplectic J+M ODE
# ---------------------------------------------------------------------------

def verify_spot_checks_gate1() -> Dict[str, float]:
    # 1. Theorem 1 & 2: gcd invariance and 4-block CRT partition
    gcd_ok = True
    for n in (143, 187, 221):
        for a in WEYL_GENERATORS:
            for k in range(n):
                if math.gcd((a * k) % n, n) != math.gcd(k, n):
                    gcd_ok = False
    p1, p2 = 11, 13
    part_err = abs((1 + (p1 - 1) + (p2 - 1) + (p1 - 1) * (p2 - 1)) - p1 * p2)
    pock = ((p1 - 1) + (p2 - 1)) / float(p1 * p2)
    pock_id_err = abs(pock - (1.0 / p1 + 1.0 / p2 - 2.0 / (p1 * p2)))
    pock_bound_ok = (0.0 < pock < (1.0 / p1 + 1.0 / p2)) and (pock < 2.0 / min(p1, p2))

    # 2. Theorem 3: exact unitary DFT conjugation of W_a and zero off-block leakage
    dft_weyl_err = 0.0
    offblock_leak_err = 0.0
    for pa, pb in ((11, 13), (11, 17), (13, 17)):
        n = pa * pb
        F = dft_matrix_exact(n)
        perms, _, _, _ = build_weyl_bank(n)
        for a, perm in zip(WEYL_GENERATORS, perms):
            W = perm_to_dense(perm)
            lhs = F.conj().T @ W @ F
            rhs = np.zeros((n, n), dtype=np.complex128)
            for kp in range(n):
                k = (a * kp) % n
                rhs[kp, k] = np.exp(-2j * math.pi * kp / float(n))
            dft_weyl_err = max(dft_weyl_err, float(np.linalg.norm(lhs - rhs)))
        h_pure = build_h_dense(np.zeros(n), perms, np.full(4, 1.8), np.array(PHIS_REF))
        offblock_leak_err = max(offblock_leak_err, crt_offblock_leakage(h_pure, pa, pb))

    # 3. Theorem 4: low-frequency Fourier magnitude wrap-blindness (M = 15, B = 7, 8*7 = 56 < 143)
    B = 7
    low_freq_err = 0.0
    for a in WEYL_GENERATORS:
        mats = []
        for n in (143, 149):
            F = dft_matrix_exact(n)
            idx_f = np.concatenate([np.arange(0, B + 1), np.arange(n - B, n)])
            Qf = F[:, idx_f]
            W = perm_to_dense(perm_weyl(n, 1, a))
            mats.append(np.abs(Qf.conj().T @ W @ Qf))
        low_freq_err = max(low_freq_err, float(np.linalg.norm(mats[0] - mats[1])))

    # 4. Theorem 5: unit-frequency Krylov pocket exclusion (H_pure^m cos(2pi x/N) for m = 0..10)
    unit_krylov_leak = 0.0
    for pa, pb in ((11, 13), (11, 17)):
        n = pa * pb
        perms, _, _, _ = build_weyl_bank(n)
        h_pure = build_h_dense(np.zeros(n), perms, np.full(4, 1.8), np.array(PHIS_REF))
        v = np.cos(2.0 * math.pi * np.arange(n) / float(n)).astype(np.complex128)
        v /= np.linalg.norm(v)
        zd_mask = np.array([math.gcd(k, n) > 1 for k in range(n)])
        for _ in range(11):
            vf = np.fft.fft(v, norm="ortho")
            unit_krylov_leak = max(unit_krylov_leak, float(np.linalg.norm(vf[zd_mask])))
            v = h_pure @ v
            v /= max(float(np.linalg.norm(v)), 1e-15)

    # 5. Theorem 6 & 7: zero-divisor Nyquist wall & smooth potential Fourier bridge
    nyq_ok = True
    for pa, pb in ((11, 13), (11, 17), (13, 17)):
        n = pa * pb
        zd_freqs = [min(k, n - k) for k in range(1, n) if (k % pa == 0 or k % pb == 0)]
        if min(zd_freqs) != min(pa, pb) or not (B < min(pa, pb)):
            nyq_ok = False
    perms_143, _, _, _ = build_weyl_bank(143)
    h_bridge = build_h_dense(ortho_smooth_potential(143, amp=0.1), perms_143, np.full(4, 1.8), np.array(PHIS_REF))
    bridge_leak = crt_offblock_leakage(h_bridge, 11, 13)

    # 6. Theorem 8: odd-prime index-2 subgroup coset zero leakage on q = 311
    perms_311, _, _, _ = build_weyl_bank(311)
    h_311 = build_h_dense(np.zeros(311), perms_311, np.full(4, 1.8), np.array(PHIS_REF))
    prime_coset_leak = qr_coset_offblock_leakage(h_311)

    return {
        "gcd_inv_ok": 1.0 if gcd_ok else 0.0,
        "crt_partition_err": float(max(part_err, pock_id_err)),
        "pocket_bound_ok": 1.0 if pock_bound_ok else 0.0,
        "dft_weyl_err": float(dft_weyl_err),
        "offblock_leak_err": float(offblock_leak_err),
        "low_freq_wrap_blind_err": float(low_freq_err),
        "unit_krylov_pocket_leak": float(unit_krylov_leak),
        "nyquist_wall_ok": 1.0 if nyq_ok else 0.0,
        "smooth_bridge_leak": float(bridge_leak),
        "prime_coset_leak": float(prime_coset_leak),
    }


def _integrator_jm_once(
    h_base: np.ndarray,
    h_weyl: np.ndarray,
    psi0: np.ndarray,
    k0: np.ndarray,
    c_drives: np.ndarray,
    r_eff: float,
    eta: float,
    dt: float,
    n_steps: int,
) -> Dict[str, Any]:
    n = h_base.shape[0]
    eye = np.eye(n, dtype=np.complex128)
    psi = psi0.astype(np.complex128).copy()
    k = k0.astype(np.float64).copy()
    norm0 = float(np.vdot(psi, psi).real)
    max_norm_drift = 0.0
    k_min = float(np.min(k))
    min_df_m = 1e9
    max_bal_err = 0.0
    work_auto = 0.0

    def m_diss(kv: np.ndarray) -> float:
        rg_v = rg_bessel(kv)
        return float(np.sum(eta * ((c_drives * rg_v - 2.0 * kv / r_eff) ** 2)))

    def free_cap(kv: np.ndarray) -> float:
        arg = kv[:, None] * np.cos(_THETA_GL)[None, :]
        sh = np.max(arg, axis=1, keepdims=True)
        log_i0 = sh[:, 0] + np.log(np.sum(np.exp(arg - sh) * _WEIGHT_GL[None, :], axis=1))
        return float(np.sum(c_drives * log_i0 - (kv ** 2) / r_eff))

    for _ in range(n_steps):
        k_mid = np.maximum(k + 0.5 * dt * clr_drift(eta, r_eff, c_drives, k), 1e-8)
        h_mid = h_base + float(np.mean(k_mid)) * h_weyl
        psi_next = np.linalg.solve(eye + 0.5j * dt * h_mid, (eye - 0.5j * dt * h_mid) @ psi)
        k_next = np.maximum(k + dt * clr_drift(eta, r_eff, c_drives, k_mid), 1e-8)

        df_m = free_cap(k_next) - free_cap(k)
        diss_mid = m_diss(k_mid) * dt
        max_bal_err = max(max_bal_err, abs(df_m - diss_mid))
        min_df_m = min(min_df_m, df_m)
        max_norm_drift = max(max_norm_drift, abs(float(np.vdot(psi_next, psi_next).real) - norm0))
        k_min = min(k_min, float(np.min(k_next)))
        psi, k = psi_next, k_next

    return {
        "psi_end": psi,
        "k_end": k,
        "norm_drift": max_norm_drift,
        "k_min": k_min,
        "min_df_m": min_df_m,
        "bal_err": max_bal_err,
        "work_auto": work_auto,
    }


def run_jm_metriplectic_ode(ring_n: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    v = ortho_smooth_potential(ring_n, amp=1.0)
    # Use coprime dilations for N=35 (gcd(35, 2*3*11*13)=1 -> wait: for general N coprime to {2,3} use (2,3)!)
    gens = (2, 3)
    perms = [perm_weyl(ring_n, 1, a) for a in gens]
    h_base = np.diag(v.astype(np.complex128))
    h_weyl = build_h_dense(np.zeros(ring_n), perms, np.array([1.0, 1.0]), np.array([math.pi / 3.0, math.pi / 5.0]))
    psi0 = rng.normal(size=ring_n) + 1j * rng.normal(size=ring_n)
    psi0 /= np.linalg.norm(psi0)
    k0 = np.array([0.40, 0.55, 0.70, 0.85], dtype=np.float64)
    c_drives = np.array([0.82, 0.88, 0.92, 0.96], dtype=np.float64)

    r_eff, eta, t_total = 6.7, 1.5, 0.8
    dt_prod = 0.01
    n_prod = int(round(t_total / dt_prod))
    res_prod = _integrator_jm_once(h_base, h_weyl, psi0, k0, c_drives, r_eff, eta, dt_prod, n_prod)
    res_half = _integrator_jm_once(h_base, h_weyl, psi0, k0, c_drives, r_eff, eta, 0.5 * dt_prod, 2 * n_prod)
    res_quar = _integrator_jm_once(h_base, h_weyl, psi0, k0, c_drives, r_eff, eta, 0.25 * dt_prod, 4 * n_prod)
    res_rep = _integrator_jm_once(h_base, h_weyl, psi0, k0, c_drives, r_eff, eta, dt_prod, n_prod)

    err_k_1 = float(np.linalg.norm(res_prod["k_end"] - res_quar["k_end"]))
    err_k_2 = float(np.linalg.norm(res_half["k_end"] - res_quar["k_end"]))
    err_p_1 = float(np.linalg.norm(res_prod["psi_end"] - res_quar["psi_end"]))
    err_p_2 = float(np.linalg.norm(res_half["psi_end"] - res_quar["psi_end"]))

    return {
        "ring_n": int(ring_n),
        "seed": int(seed),
        "work_auto": float(res_prod["work_auto"]),
        "norm_drift": float(res_prod["norm_drift"]),
        "k_min": float(res_prod["k_min"]),
        "min_df_m": float(res_prod["min_df_m"]),
        "bal_prod": float(res_prod["bal_err"]),
        "bal_quarter": float(res_quar["bal_err"]),
        "refine_ratio_k": float(err_k_2 / max(err_k_1, 1e-15)),
        "refine_ratio_psi": float(err_p_2 / max(err_p_1, 1e-15)),
        "restore_diff": float(
            np.linalg.norm(res_prod["psi_end"] - res_rep["psi_end"])
            + np.linalg.norm(res_prod["k_end"] - res_rep["k_end"])
        ),
    }


# ---------------------------------------------------------------------------
# 4. Full-Clock Living Back-Action & Compressed Living Dynamics Per Ring
# ---------------------------------------------------------------------------

def run_full_living_4weyl(
    n: int,
    v_diag: np.ndarray,
    perms: Sequence[np.ndarray],
    inv_perms: Sequence[np.ndarray],
    csrs: Sequence[sparse.csr_matrix],
    csrs_dag: Sequence[sparse.csr_matrix],
    phi_seed: int,
    n_steps: int = 240,
    phi_every: int = 15,
) -> Dict[str, Any]:
    """Simultaneous closed-loop living (K(t), Phi(t)) evolution from scratch (step = 0)."""
    rng = np.random.default_rng(phi_seed)
    signs = rng.choice([-1.0, 1.0], size=4)
    k = np.full(4, 0.25, dtype=np.float64)
    phis = signs * (0.04 / math.sqrt(float(n)))
    r_eff, eta, dt = 6.7, 1.5, 0.12
    lr_phi = 18.0 / float(n)
    mu_stiff = 0.08
    n_updates = 0

    for step in range(n_steps):
        h_s = build_h_sparse(v_diag, csrs, csrs_dag, k, phis)
        c_drv = live_heisenberg_drives_sparse(h_s, csrs)
        k = np.maximum(k + dt * clr_drift(eta, r_eff, c_drv, k), 1e-8)
        if step % phi_every == 0:
            h_d = h_s.toarray()
            _, gp, _ = sff_dist_and_grad_phi_perm(h_d, perms, inv_perms, k, phis)
            phis = phis + np.clip(lr_phi * (gp - mu_stiff * np.sin(phis)), -0.06, 0.06)
            n_updates += 1

    h_final = build_h_dense(v_diag, perms, k, phis)
    herm_err = float(np.linalg.norm(h_final.conj().T - h_final))
    trs_break = float(np.linalg.norm(h_final.T - h_final))
    eigs = np.linalg.eigvalsh(h_final)
    diag = compute_multi_rmt_diagnostics(eigs)
    s_val = sff_dist_value(eigs)
    return {
        "k_end": k,
        "phis_end": phis,
        "k_mean": float(np.mean(k)),
        "k_min": float(np.min(k)),
        "herm_err": herm_err,
        "trs_break": trs_break,
        "n_phi_updates": int(n_updates),
        "s_spec": s_val,
        "diag": diag,
        "eigs": eigs,
        "h_final": h_final,
    }


def _build_krylov_basis(h_dense: np.ndarray, v0: np.ndarray, m: int) -> np.ndarray:
    n = h_dense.shape[0]
    Q = np.zeros((n, m), dtype=np.complex128)
    q = v0.astype(np.complex128) / max(float(np.linalg.norm(v0)), 1e-15)
    for j in range(m):
        Q[:, j] = q
        w = h_dense @ q
        for i in range(j + 1):
            w -= np.vdot(Q[:, i], w) * Q[:, i]
        for i in range(j + 1):
            w -= np.vdot(Q[:, i], w) * Q[:, i]
        nrm = float(np.linalg.norm(w))
        if nrm < 1e-13:
            # Deterministic orthogonal completion if invariant subspace reached early
            e_cand = np.zeros(n, dtype=np.complex128)
            e_cand[(j + 1) % n] = 1.0
            for i in range(j + 1):
                e_cand -= np.vdot(Q[:, i], e_cand) * Q[:, i]
            nrm = max(float(np.linalg.norm(e_cand)), 1e-15)
            q = e_cand / nrm
        else:
            q = w / nrm
    return Q


def build_compression_basis(
    n: int,
    m: int,
    mode: str,
    h_ref: np.ndarray,
    haar_seed: int,
) -> np.ndarray:
    if mode == "fourier":
        b = m // 2
        F = dft_matrix_exact(n)
        idx_f = np.concatenate([np.arange(0, b + 1), np.arange(n - (m - b - 1), n)])
        return F[:, idx_f]
    if mode == "krylov_smooth":
        v0 = np.cos(2.0 * math.pi * np.arange(n) / float(n)).astype(np.complex128)
        return _build_krylov_basis(h_ref, v0, m)
    if mode == "block":
        Q = np.zeros((n, m), dtype=np.complex128)
        edges = np.linspace(0, n, m + 1, dtype=int)
        for blk in range(m):
            sl = slice(edges[blk], edges[blk + 1])
            Q[sl, blk] = 1.0 / math.sqrt(float(edges[blk + 1] - edges[blk]))
        return Q
    if mode == "krylov_e1":
        v0 = np.zeros(n, dtype=np.complex128)
        v0[1] = 1.0
        return _build_krylov_basis(h_ref, v0, m)
    if mode == "haar":
        rng = np.random.default_rng(haar_seed)
        G = rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m))
        Q, _ = np.linalg.qr(G)
        return Q
    raise ValueError(f"Unknown compression mode: {mode}")


def run_compressed_living_4weyl(
    n: int,
    perms: Sequence[np.ndarray],
    Q: np.ndarray,
    phi_seed: int,
) -> Dict[str, Any]:
    """Run alive closed-loop (K(t), Phi(t)) inside compressed M x M coordinates (unit per-mode norm)."""
    m = Q.shape[1]
    u_raw: List[np.ndarray] = []
    u_ops: List[np.ndarray] = []
    for p in perms:
        # Fast Q^H W Q: (W Q)[p[x], :] = Q[x, :] -> row i of W Q is Q[ip[i], :], i.e. (W Q) = Q[inv_p, :]!
        # Wait: W[p[x], x] = 1 => (W Q)[p[x], :] = Q[x, :] => Q^H W Q = Q[p, :]^H @ Q!
        uc_raw = Q[p, :].conj().T @ Q
        u_raw.append(uc_raw)
        frob = float(np.linalg.norm(uc_raw, "fro"))
        if frob > 1e-12:
            u_ops.append(uc_raw * (math.sqrt(float(m)) / frob))
        else:
            u_ops.append(uc_raw)

    rng = np.random.default_rng(phi_seed + 9000)
    signs = rng.choice([-1.0, 1.0], size=4)
    k = np.full(4, 0.25, dtype=np.float64)
    phis0 = signs * (0.04 / math.sqrt(float(m)))
    phis = phis0.copy()
    r_eff_comp, eta, dt = 40.0, 1.5, 0.12
    lr_phi = 18.0 / float(m)
    mu_stiff = 0.08

    for step in range(300):
        hc = np.zeros((m, m), dtype=np.complex128)
        for idx in range(4):
            c = (float(k[idx]) / 8.0) * np.exp(1j * float(phis[idx]))
            hc += c * u_ops[idx] + np.conj(c) * u_ops[idx].conj().T
        ht = hc - (np.trace(hc) / float(m)) * np.eye(m)
        nh2 = max(float(np.sum(np.abs(ht) ** 2)), 1e-30)
        c_drv = np.array(
            [min(1.0, float(np.sum(np.abs(hc @ u - u @ hc) ** 2)) / (2.0 * nh2)) for u in u_ops],
            dtype=np.float64,
        )
        k = np.maximum(k + dt * clr_drift(eta, r_eff_comp, c_drv, k), 1e-8)
        if step % 12 == 0:
            _, gp, _ = sff_dist_and_grad_phi_dense_ops(hc, u_ops, k, phis)
            phis = phis + np.clip(lr_phi * (gp - mu_stiff * np.sin(phis)), -0.06, 0.06)

    hc = np.zeros((m, m), dtype=np.complex128)
    for idx in range(4):
        c = (float(k[idx]) / 8.0) * np.exp(1j * float(phis[idx]))
        hc += c * u_ops[idx] + np.conj(c) * u_ops[idx].conj().T
    eigs = np.linalg.eigvalsh(hc)
    r_val = consecutive_gap_ratio(eigs, 0.05, 0.95)
    s_val = sff_dist_value(eigs)
    trs_break = float(np.linalg.norm(hc.T - hc))
    return {
        "k_mean": float(np.mean(k)),
        "k_min": float(np.min(k)),
        "phi_disp": float(np.linalg.norm(phis - phis0)),
        "trs_break": trs_break,
        "r_mean": r_val,
        "s_spec": s_val,
        "u_raw": u_raw,
        "eigs": eigs,
    }


def evaluate_ring_clock(task: RingClockTask) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate Gates 2, 3, and 4 on a single finite ring clock Z_N."""
    n = task.ring_n
    perms, inv_perms, csrs, csrs_dag = build_weyl_bank(n)
    zeros_v = np.zeros(n, dtype=np.float64)

    # --- GATE 2: Full-clock living (K(t), Phi(t)) at V = 0 ---
    g2_res = run_full_living_4weyl(n, zeros_v, perms, inv_perms, csrs, csrs_dag, task.phi_seed)
    h_g2 = g2_res["h_final"]

    offblock_leak = 0.0
    vx_r_mean = None
    vx_sigma2 = None
    pocket_frac = 0.0
    coset_leak = None

    if task.kind == "composite":
        assert task.p1 is not None and task.p2 is not None
        p1, p2 = task.p1, task.p2
        pocket_frac = float(p1 + p2 - 2) / float(n)
        offblock_leak = crt_offblock_leakage(h_g2, p1, p2)
        # Isolate the composite's own unit block V_x (dim = (p1-1)(p2-1)) in Fourier basis!
        hf = to_fourier_basis(h_g2)
        idx_u = np.array([k for k in range(1, n) if math.gcd(k, n) == 1], dtype=np.int64)
        ev_u = np.linalg.eigvalsh(hf[np.ix_(idx_u, idx_u)])
        du = compute_multi_rmt_diagnostics(ev_u)
        vx_r_mean = float(du["r_mean"])
        vx_sigma2 = float(du["sigma2_l3"])
    elif task.kind == "prime_reducible":
        coset_leak = qr_coset_offblock_leakage(h_g2)

    row: Dict[str, Any] = {
        "ring_n": int(n),
        "kind": task.kind,
        "band": int(task.band),
        "p1": task.p1,
        "p2": task.p2,
        "pocket_frac": float(pocket_frac),
        "phi_seed": int(task.phi_seed),
        "haar_seed": int(task.haar_seed),
        "comp_m": int(task.comp_m),
        "comp_b": int(task.comp_b),
        "gate2": {
            "k_end": [float(x) for x in g2_res["k_end"]],
            "phis_end": [float(x) for x in g2_res["phis_end"]],
            "k_mean": float(g2_res["k_mean"]),
            "k_min": float(g2_res["k_min"]),
            "herm_err": float(g2_res["herm_err"]),
            "trs_break": float(g2_res["trs_break"]),
            "n_phi_updates": int(g2_res["n_phi_updates"]),
            "s_spec": float(g2_res["s_spec"]),
            "r_mean": float(g2_res["diag"]["r_mean"]),
            "p_small_025": float(g2_res["diag"]["p_small_025"]),
            "sigma2_l3": float(g2_res["diag"]["sigma2_l3"]),
            "ks_class": str(g2_res["diag"]["ks_class"]),
            "min_unfolded_diff": float(g2_res["diag"]["min_unfolded_diff"]),
            "offblock_leak": float(offblock_leak),
            "vx_r_mean": vx_r_mean,
            "vx_sigma2": vx_sigma2,
            "coset_leak": coset_leak,
        },
    }
    arrays: Dict[str, np.ndarray] = {
        f"n{n}_g2_eigs": g2_res["eigs"].astype(np.float64),
    }

    # --- GATE 3 & GATE 4 apply to all Band 1 & Band 2 clocks (composite + prime_irred) ---
    if task.band in (1, 2):
        # Gate 3a: Healing sweep using Gate 2's own living equilibrium (K*, Phi*)
        k_eq = g2_res["k_end"]
        phis_eq = g2_res["phis_end"]
        v_unit = ortho_smooth_potential(n, amp=1.0)
        healing_rows: Dict[str, Dict[str, float]] = {}
        for amp in HEALING_AMPS:
            key = f"{amp:.2f}"
            h_a = build_h_dense(amp * v_unit, perms, k_eq, phis_eq)
            ev_a = np.linalg.eigvalsh(h_a)
            da = compute_multi_rmt_diagnostics(ev_a)
            sa = sff_dist_value(ev_a)
            leak_a = crt_offblock_leakage(h_a, task.p1, task.p2) if task.kind == "composite" else 0.0
            healing_rows[key] = {
                "r_mean": float(da["r_mean"]),
                "p_small_025": float(da["p_small_025"]),
                "sigma2_l3": float(da["sigma2_l3"]),
                "s_spec": float(sa),
                "offblock_leak": float(leak_a),
            }

        # Gate 3b: Full fresh closed-loop living (K(t), Phi(t)) at amp = 1.05 on Band 1!
        g3_living_105 = None
        if task.band == 1:
            liv_105 = run_full_living_4weyl(
                n, 1.05 * v_unit, perms, inv_perms, csrs, csrs_dag, task.phi_seed + 4000,
                n_steps=360, phi_every=12,
            )
            g3_living_105 = {
                "k_mean": float(liv_105["k_mean"]),
                "trs_break": float(liv_105["trs_break"]),
                "r_mean": float(liv_105["diag"]["r_mean"]),
                "p_small_025": float(liv_105["diag"]["p_small_025"]),
                "sigma2_l3": float(liv_105["diag"]["sigma2_l3"]),
                "s_spec": float(liv_105["s_spec"]),
            }
            arrays[f"n{n}_g3_liv105_eigs"] = liv_105["eigs"].astype(np.float64)

        row["gate3"] = {
            "amps": healing_rows,
            "living_105": g3_living_105,
        }

        # --- GATE 4: 5 Alive Compressed Living Lattices at V = 0 (M = comp_m) ---
        h_ref = build_h_dense(zeros_v, perms, np.full(4, 1.8), np.array(PHIS_REF))
        m_comp = task.comp_m
        b_comp = task.comp_b
        # Exact theoretical integer magnitude graph for Theorem 4 verification on fourier window
        k_signed = np.concatenate([np.arange(0, b_comp + 1), np.arange(-(m_comp - b_comp - 1), 0)])

        comp_out: Dict[str, Any] = {}
        for mode in COMPRESSION_MODES:
            Q = build_compression_basis(n, m_comp, mode, h_ref, task.haar_seed)
            cres = run_compressed_living_4weyl(n, perms, Q, task.phi_seed)
            entry: Dict[str, Any] = {
                "k_mean": float(cres["k_mean"]),
                "k_min": float(cres["k_min"]),
                "phi_disp": float(cres["phi_disp"]),
                "trs_break": float(cres["trs_break"]),
                "r_mean": float(cres["r_mean"]),
                "s_spec": float(cres["s_spec"]),
            }
            if mode == "fourier":
                # Verify Theorem 4 exact integer magnitude graph match across all 4 generators!
                mag_diff = 0.0
                for a, uc_raw in zip(WEYL_GENERATORS, cres["u_raw"]):
                    target_mag = (k_signed[None, :] == a * k_signed[:, None]).astype(np.float64)
                    mag_diff = max(mag_diff, float(np.linalg.norm(np.abs(uc_raw) - target_mag)))
                entry["mag_graph_diff"] = float(mag_diff)
            if mode == "krylov_smooth" and task.kind == "composite":
                # Verify Theorem 5 exact zero projection onto zero-divisor Fourier pockets!
                Qf_cols = np.fft.fft(Q, axis=0, norm="ortho")
                zd_mask = np.array([math.gcd(k, n) > 1 for k in range(n)])
                entry["pocket_overlap"] = float(np.linalg.norm(Qf_cols[zd_mask, :]))
            comp_out[mode] = entry
            arrays[f"n{n}_g4_{mode}_eigs"] = cres["eigs"].astype(np.float64)

        # Band 1 Resolution-Scale Sweep (M in SWEEP_MS vs Full N on fixed-angle h_ref)
        sweep_out = None
        if task.band == 1:
            sweep_ms = DEV_SWEEP_MS if task.smoke else CONFIRM_SWEEP_MS
            sweep_out = {}
            for ms in sweep_ms:
                q_k = build_compression_basis(n, ms, "krylov_e1", h_ref, task.haar_seed)
                q_b = build_compression_basis(n, ms, "block", h_ref, task.haar_seed)
                ev_k = np.linalg.eigvalsh(q_k.conj().T @ h_ref @ q_k)
                ev_b = np.linalg.eigvalsh(q_b.conj().T @ h_ref @ q_b)
                sweep_out[str(ms)] = {
                    "krylov_e1_s_spec": float(sff_dist_value(ev_k)),
                    "block_s_spec": float(sff_dist_value(ev_b)),
                }
            ev_full_ref = np.linalg.eigvalsh(h_ref)
            sweep_out["full"] = {
                "s_spec": float(sff_dist_value(ev_full_ref)),
            }

        row["gate4"] = {
            "modes": comp_out,
            "resolution_sweep": sweep_out,
        }

    return row, arrays
