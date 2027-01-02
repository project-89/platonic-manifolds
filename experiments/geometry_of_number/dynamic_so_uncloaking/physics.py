"""Pure-physics coupled-oscillator engines, strict-IEEE-754 C++ kernel, fast C++ hex6 & readouts for Experiment R-J23.

Zero neural networks, zero backpropagation, zero training:
  - Exact 18-stage Gauss CF for R_U1(K) = I_1(K)/I_0(K) and exact Foundation clrCost quadrature.
  - Strict IEEE-754 (-O3 -std=c++17 -ffp-contract=off) compiled C++ CSR engine (`so_clr_kernel.cpp`)
    for D in {8, 12, 16, 20, 24}: prefers `/usr/bin/clang++` on macOS, logs full compiler/runtime
    provenance, supports both zero-knob uniform bond-equilibrium reset (`K <- K*`) and matched R-J22
    floor pulse (`K <- max(K, beta K*)`), achieves bit-for-bit chunk invariance (0.0e+00 diff) and
    <= 1e-13 parity against direct naive NumPy reference.
  - Exact compiled C++ meet-in-the-middle simple 6-cycle holonomy baseline (`hex6_holonomy_csr`),
    verified <= 1e-13 against the pure-Python reference (`hex6_holonomy_reference`) in Gate 1.
  - Independent unsplit 2nd-order Cayley-RK2 integrator + direct naive reference engine for Gate 1.
  - Exact DC effective conductance solver, sparse short-cycle + exact BFS girth verifier,
    detachment/shard tracker, static spectral projectors (`proj_32..256`), and `tri3`/`sq4`/`hex6`.
"""
from __future__ import annotations

from collections import deque
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve
from scipy.special import ive

R_EFF = 5.0
K_FLOOR = 1e-12

_CPP_SRC_PATH = Path(__file__).resolve().parent / "so_clr_kernel.cpp"
_CACHED_LIB: ctypes.CDLL | None = None
_CACHED_CXX_INFO: dict[str, str] | None = None


# ==============================================================================
# 1. Exact Bessel R_U1, Equilibrium K*, and Foundation clrCost
# ==============================================================================

def R_u1_cf(K: np.ndarray | float) -> np.ndarray | float:
    """18-stage Gauss continued fraction for R_U1(K) = I_1(K) / I_0(K) on K >= 0."""
    scalar = np.ndim(K) == 0
    x = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(x)
    pos = x > 0.0
    if np.any(pos):
        xp = x[pos]
        cf = np.zeros_like(xp)
        x2 = xp * xp
        for n in range(18, 0, -1):
            cf = x2 / (2.0 * n + 2.0 + cf)
        val = xp / (2.0 + cf)
        big = xp > 6.0
        if np.any(big):
            xb = xp[big]
            val[big] = ive(1, xb) / np.maximum(ive(0, xb), 1e-300)
        out[pos] = val
    return float(out) if scalar else out


def solve_K_star(r_eff: float = R_EFF) -> float:
    """Unique positive resting equilibrium K* solving R_U1(K*) = 2 K* / r_eff (r_eff > 4)."""
    lo, hi = 1e-4, 15.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if R_u1_cf(mid) - 2.0 * mid / r_eff > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


K_STAR = solve_K_star(R_EFF)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


def clr_cost(K: np.ndarray | float, r_eff: float = R_EFF) -> np.ndarray | float:
    """Exact Foundation structure cost U(k) = integral_1^k 2s / (r * R_0(s)) ds for k > 0."""
    scalar = np.ndim(K) == 0
    k = np.maximum(np.asarray(K, dtype=np.float64), K_FLOOR)
    ln_k = np.log(k)
    u = 0.5 * ln_k[..., None] * (_GL_X + 1.0)
    s = np.exp(u)
    r0 = R_u1_cf(s)
    ratio = np.where(s < 1e-6, 2.0 + 0.25 * s * s, s / np.maximum(r0, 1e-300))
    integrand = (2.0 / r_eff) * s * ratio
    res = np.sum(integrand * _GL_W, axis=-1) * (0.5 * ln_k)
    return float(res) if scalar else res


def clr_drift(K: np.ndarray, c: np.ndarray, eta_K: float, r_eff: float = R_EFF) -> np.ndarray:
    """Foundation.CLR bond drift: K_dot = eta_K * (c * R_U1(K) - 2 K / r_eff)."""
    return eta_K * (c * R_u1_cf(K) - 2.0 * K / r_eff)


# ==============================================================================
# 2. Strict IEEE-754 Compiled C++ CSR Kernel & Compiler Provenance
# ==============================================================================

def _find_cxx() -> str:
    """Locate C++17 compiler, preferring `/usr/bin/clang++` on macOS to avoid toolchain shims."""
    if os.uname().sysname == "Darwin" and os.path.isfile("/usr/bin/clang++") and os.access("/usr/bin/clang++", os.X_OK):
        return "/usr/bin/clang++"
    for cand in ("clang++", "c++", "g++"):
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError("No C++17 compiler (clang++/c++/g++) found on PATH for so_clr_kernel.cpp")


def compiler_and_runtime_provenance() -> dict[str, str]:
    """Capture compiler version and runtime library versions (zero local home-path leaks)."""
    global _CACHED_CXX_INFO
    if _CACHED_CXX_INFO is not None:
        return dict(_CACHED_CXX_INFO)
    cxx = _find_cxx()
    ver_out = subprocess.check_output([cxx, "--version"], stderr=subprocess.STDOUT, text=True)
    ver_line = ver_out.splitlines()[0].strip() if ver_out.splitlines() else "unknown"
    # Store basename or system path only (never leak user home paths)
    cxx_label = cxx if cxx.startswith(("/usr/bin/", "/bin/")) else Path(cxx).name
    _CACHED_CXX_INFO = {
        "cxx_compiler": cxx_label,
        "cxx_version": ver_line,
        "cxx_flags": "-O3 -std=c++17 -ffp-contract=off" + (
            " -DACCELERATE_NEW_LAPACK -framework Accelerate" if os.uname().sysname == "Darwin" else ""
        ),
        "platform": f"{platform.system()} {platform.machine()}",
        "python_version": sys.version.split()[0],
        "numpy_version": str(np.__version__),
        "scipy_version": str(scipy.__version__),
    }
    return dict(_CACHED_CXX_INFO)


def ensure_so_clr_lib() -> ctypes.CDLL:
    """Deterministically compile (content-addressed in tempdir) and load so_clr_kernel.cpp."""
    global _CACHED_LIB
    if _CACHED_LIB is not None:
        return _CACHED_LIB
    src_bytes = _CPP_SRC_PATH.read_bytes()
    tag = hashlib.sha256(src_bytes).hexdigest()[:16]
    ext = ".dylib" if os.uname().sysname == "Darwin" else ".so"
    out_path = Path(tempfile.gettempdir()) / f"rj23_so_clr_{tag}{ext}"
    if not out_path.exists():
        cxx = _find_cxx()
        tmp_path = Path(tempfile.gettempdir()) / f"rj23_so_clr_{tag}.{os.getpid()}.tmp{ext}"
        cmd = [
            cxx, "-O3", "-std=c++17", "-ffp-contract=off",
            "-shared", "-fPIC", str(_CPP_SRC_PATH), "-o", str(tmp_path),
        ]
        if os.uname().sysname == "Darwin":
            cmd[4:4] = ["-DACCELERATE_NEW_LAPACK", "-framework", "Accelerate"]
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, out_path)
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    lib = ctypes.CDLL(str(out_path))
    lib.run_so_clr_csr.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_double,
        ctypes.c_int,
    ]
    lib.run_so_clr_csr.restype = ctypes.c_int

    lib.hex6_holonomy_csr.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.hex6_holonomy_csr.restype = ctypes.c_int
    _CACHED_LIB = lib
    return lib


def build_csr_incidence(src: np.ndarray, dst: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic vertex-sorted CSR neighbor table (each vertex sums edges in ascending edge order)."""
    M = len(src)
    deg = np.bincount(src, minlength=N) + np.bincount(dst, minlength=N)
    indptr = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(deg, out=indptr[1:])
    e_idx = np.empty(2 * M, dtype=np.int64)
    nbr = np.empty(2 * M, dtype=np.int64)
    is_src = np.empty(2 * M, dtype=np.int8)
    cur = indptr[:-1].copy()
    for e in range(M):
        u, v = int(src[e]), int(dst[e])
        pu = cur[u]
        e_idx[pu] = e
        nbr[pu] = v
        is_src[pu] = 1
        cur[u] = pu + 1
        pv = cur[v]
        e_idx[pv] = e
        nbr[pv] = u
        is_src[pv] = 0
        cur[v] = pv + 1
    return indptr, e_idx, nbr, is_src


# ==============================================================================
# 3. Free Capital, Exact Cayley-RK2 & Direct Naive Reference Integrators
# ==============================================================================

def mat_alignments(src: np.ndarray, dst: np.ndarray, R: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Normalized Mother-Primitive alignment c_e = (1/D) Tr(U_src^T R_e U_dst)."""
    D = U.shape[1]
    RU_dst = R @ U[dst]
    return (1.0 / D) * np.einsum("eab,eab->e", U[src], RU_dst)


def mat_free_capital(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    U: np.ndarray,
    K: np.ndarray,
    r_eff: float = R_EFF,
) -> float:
    """Exact real SO(D) Mother-Primitive Free Coherence Capital."""
    c_e = mat_alignments(src, dst, R, U)
    return float(np.sum(K * c_e - clr_cost(K, r_eff)))


def cayley_step_batch(U: np.ndarray, Omega: np.ndarray, h: float, I_D: np.ndarray) -> np.ndarray:
    """Exact SO(D)-preserving Cayley retraction U_new = U @ (I - (h/2) Omega)^{-1} (I + (h/2) Omega)."""
    Q = np.linalg.solve(I_D - 0.5 * h * Omega, I_D + 0.5 * h * Omega)
    return U @ Q


def mat_rhs_and_dissipation(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    R_T: np.ndarray,
    U: np.ndarray,
    K: np.ndarray,
    eta_U: float,
    eta_K: float,
    r_eff: float = R_EFF,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact skew velocity Omega_i, CLR drift dK/dt, and Theorem 5(1) dissipation dF_mat/dt."""
    N, D, _ = U.shape
    inv_D = 1.0 / D
    RU_dst = R @ U[dst]
    RtU_src = R_T @ U[src]
    G = np.zeros((N, D, D), dtype=np.float64)
    np.add.at(G, src, (K * inv_D)[:, None, None] * RU_dst)
    np.add.at(G, dst, (K * inv_D)[:, None, None] * RtU_src)

    M_mat = np.swapaxes(U, 1, 2) @ G
    Omega = 0.5 * (M_mat - np.swapaxes(M_mat, 1, 2))
    c_e = inv_D * np.einsum("eab,eab->e", U[src], RU_dst)
    r0 = R_u1_cf(K)
    k_dot = eta_K * (c_e * r0 - 2.0 * K / r_eff)
    slope = np.where(K < 1e-6, (4.0 / r_eff) + K * K / (2.0 * r_eff), 2.0 * K / (r_eff * np.maximum(r0, 1e-300)))
    dF_dt = float(eta_U * np.sum(Omega * Omega) + np.sum(eta_K * r0 * (slope - c_e) ** 2))
    return Omega, k_dot, dF_dt


def evolve_so_rk2(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    U0: np.ndarray,
    K0: np.ndarray,
    T: float,
    dt: float,
    eta_U: float,
    eta_K: float,
    r_eff: float = R_EFF,
) -> dict[str, Any]:
    """Unsplit 2nd-order Cayley-RK2 integrator for Gate 1 post-reset ascent & O(dt^2) verification."""
    D = U0.shape[1]
    I_D = np.eye(D, dtype=np.float64)[None, :, :]
    R_T = np.ascontiguousarray(np.swapaxes(R, 1, 2))
    U = U0.astype(np.float64).copy()
    K = K0.astype(np.float64).copy()
    n_steps = int(round(T / dt))

    F_prev = mat_free_capital(src, dst, R, U, K, r_eff)
    F0 = F_prev
    int_dF = 0.0
    mono_viol = 0
    max_orth_err = 0.0

    for _ in range(n_steps):
        Om1, k1, r1 = mat_rhs_and_dissipation(src, dst, R, R_T, U, K, eta_U, eta_K, r_eff)
        U_mid = cayley_step_batch(U, Om1, dt * eta_U, I_D)
        K_mid = np.maximum(K + dt * k1, K_FLOOR)
        Om2, k2, r2 = mat_rhs_and_dissipation(src, dst, R, R_T, U_mid, K_mid, eta_U, eta_K, r_eff)
        U = cayley_step_batch(U, 0.5 * (Om1 + Om2), dt * eta_U, I_D)
        K = np.maximum(K + 0.5 * dt * (k1 + k2), K_FLOOR)
        int_dF += 0.5 * dt * (r1 + r2)
        F_now = mat_free_capital(src, dst, R, U, K, r_eff)
        if F_now < F_prev - 1e-11:
            mono_viol += 1
        F_prev = F_now
        orth_err = float(np.max(np.abs(np.swapaxes(U, 1, 2) @ U - I_D)))
        if orth_err > max_orth_err:
            max_orth_err = orth_err

    dF_actual = F_prev - F0
    bal_err = abs(dF_actual - int_dF) / max(abs(dF_actual), 1.0)
    return {
        "U": U,
        "K": K,
        "F0": F0,
        "F1": F_prev,
        "dF": dF_actual,
        "int_dF": int_dF,
        "bal_err": float(bal_err),
        "mono_violations": int(mono_viol),
        "max_orth_err": float(max_orth_err),
    }


def evolve_so_naive_reference(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    U0: np.ndarray,
    K0: np.ndarray,
    T: float,
    dt: float,
    eta_U: float,
    eta_K: float,
    r_eff: float = R_EFF,
) -> dict[str, np.ndarray]:
    """Direct np.add.at Cayley-Euler reference (verifies compiled C++ CSR kernel parity in Gate 1)."""
    N, D, _ = U0.shape
    inv_D = 1.0 / D
    I_D = np.eye(D, dtype=np.float64)[None, :, :]
    R_T = np.ascontiguousarray(np.swapaxes(R, 1, 2))
    U = U0.astype(np.float64).copy()
    K = K0.astype(np.float64).copy()
    h = dt * eta_U
    for _ in range(int(round(T / dt))):
        RU_dst = R @ U[dst]
        RtU_src = R_T @ U[src]
        G = np.zeros((N, D, D), dtype=np.float64)
        np.add.at(G, src, (K * inv_D)[:, None, None] * RU_dst)
        np.add.at(G, dst, (K * inv_D)[:, None, None] * RtU_src)
        M_mat = np.swapaxes(U, 1, 2) @ G
        Omega = 0.5 * (M_mat - np.swapaxes(M_mat, 1, 2))
        U = cayley_step_batch(U, Omega, h, I_D)
        RU_new = R @ U[dst]
        c_e = inv_D * np.einsum("eab,eab->e", U[src], RU_new)
        K = np.maximum(K + dt * clr_drift(K, c_e, eta_K, r_eff), K_FLOOR)
    return {"U": U, "K": K}


def evolve_so_living_stage(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    U0: np.ndarray,
    K0: np.ndarray,
    T: float,
    dt: float,
    eta_U: float,
    eta_K: float,
    r_eff: float = R_EFF,
    n_chunks: int = 1,
    csr: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    R_T: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run one autonomous continuous-time SO(D) + Foundation.CLR stage via strict-IEEE-754 C++ kernel."""
    lib = ensure_so_clr_lib()
    N, D, _ = U0.shape
    M = len(src)
    I_D = np.eye(D, dtype=np.float64)[None, :, :]
    src_i = np.ascontiguousarray(src, dtype=np.int64)
    dst_i = np.ascontiguousarray(dst, dtype=np.int64)
    if csr is None:
        indptr, e_idx, nbr, is_src = build_csr_incidence(src_i, dst_i, N)
    else:
        indptr, e_idx, nbr, is_src = csr
    R_c = np.ascontiguousarray(R, dtype=np.float64)
    RT_c = np.ascontiguousarray(np.swapaxes(R_c, 1, 2), dtype=np.float64) if R_T is None else R_T

    U = np.ascontiguousarray(U0, dtype=np.float64).copy()
    K = np.ascontiguousarray(K0, dtype=np.float64).copy()
    F0 = mat_free_capital(src_i, dst_i, R_c, U, K, r_eff)
    n_steps = int(round(T / dt))
    if n_steps > 0:
        rc = lib.run_so_clr_csr(
            int(N), int(M), int(D),
            src_i.ctypes.data, dst_i.ctypes.data,
            indptr.ctypes.data, e_idx.ctypes.data, nbr.ctypes.data, is_src.ctypes.data,
            R_c.ctypes.data, RT_c.ctypes.data,
            U.ctypes.data, K.ctypes.data,
            0, int(n_steps), 0, 0,
            float(dt), float(eta_U), float(eta_K), float(r_eff), float(K_FLOOR),
            0, 0.0,
            int(n_chunks),
        )
        if rc != 0:
            raise RuntimeError(f"run_so_clr_csr failed with rc={rc} for D={D}")
    c_final = mat_alignments(src_i, dst_i, R_c, U)
    F1 = float(np.sum(K * c_final - clr_cost(K, r_eff)))
    orth_err = float(np.max(np.abs(np.swapaxes(U, 1, 2) @ U - I_D)))
    return {
        "U": U,
        "K": K,
        "c_final": c_final,
        "F0": F0,
        "F1": F1,
        "dF": F1 - F0,
        "orth_err": orth_err,
    }


def evolve_so_two_stage(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    U0: np.ndarray,
    K0: np.ndarray,
    T1: float,
    T2: float,
    dt: float,
    eta_U: float,
    eta_K: float,
    pulse_mode: str = "reset",
    beta_floor: float = 0.35,
    r_eff: float = R_EFF,
    n_chunks: int = 1,
) -> dict[str, Any]:
    """Run Stage 1 + blind bond reset/pulse (`reset` | `floor` | `none`) + autonomous Stage 2."""
    N = U0.shape[0]
    src_i = np.ascontiguousarray(src, dtype=np.int64)
    dst_i = np.ascontiguousarray(dst, dtype=np.int64)
    csr = build_csr_incidence(src_i, dst_i, N)
    R_c = np.ascontiguousarray(R, dtype=np.float64)
    R_T = np.ascontiguousarray(np.swapaxes(R_c, 1, 2), dtype=np.float64)
    K_st = solve_K_star(r_eff)

    s1 = evolve_so_living_stage(src_i, dst_i, R_c, U0, K0, T1, dt, eta_U, eta_K, r_eff, n_chunks, csr=csr, R_T=R_T)
    if pulse_mode == "reset":
        K_in = np.full_like(s1["K"], K_st)
    elif pulse_mode == "floor":
        K_in = np.maximum(s1["K"], beta_floor * K_st)
    elif pulse_mode == "none":
        K_in = s1["K"].copy()
    else:
        raise ValueError(f"Unknown pulse_mode {pulse_mode!r}")

    s2 = evolve_so_living_stage(src_i, dst_i, R_c, s1["U"], K_in, T2, dt, eta_U, eta_K, r_eff, n_chunks, csr=csr, R_T=R_T)
    return {
        "U": s2["U"],
        "K": s2["K"],
        "U1": s1["U"],
        "K1": s1["K"],
        "c_final": s2["c_final"],
        "F0": s1["F0"],
        "F_post_pulse": s2["F0"],
        "F1": s2["F1"],
        "dF_stage2": s2["dF"],
        "orth_err": max(s1["orth_err"], s2["orth_err"]),
    }


# ==============================================================================
# 4. Static Spectral & 3-Cycle (Tri), 4-Cycle (Sq4), Exact C++ 6-Cycle (Hex6) Baselines
# ==============================================================================

def polar_so_retract(M: np.ndarray) -> np.ndarray:
    """Nearest orthogonal matrix via SVD."""
    U, _, Vt = np.linalg.svd(M)
    return U @ Vt


def _connection_adjacency(src: np.ndarray, dst: np.ndarray, R: np.ndarray, N: int, D: int) -> sparse.csr_matrix:
    ii, jj = np.meshgrid(np.arange(D), np.arange(D), indexing="ij")
    ii = ii.ravel()
    jj = jj.ravel()
    row_f = (src[:, None] * D + ii[None, :]).ravel()
    col_f = (dst[:, None] * D + jj[None, :]).ravel()
    val_f = R.reshape(-1)
    rows = np.concatenate([row_f, col_f])
    cols = np.concatenate([col_f, row_f])
    vals = np.concatenate([val_f, val_f])
    return sparse.coo_matrix((vals, (rows, cols)), shape=(N * D, N * D)).tocsr()


def static_spectral_baselines_so(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    N: int,
    D: int,
    proj_ranks: tuple[int, ...] = (32, 64, 128, 256),
) -> dict[str, np.ndarray]:
    """Compute polar-rounded top-D sync AND row-normalized spectral projectors."""
    A_conn = _connection_adjacency(src, dst, R, N, D)
    v0 = np.sin(np.arange(1, N * D + 1, dtype=np.float64) * 1.618033988749895)
    kmax = max(max(proj_ranks), D)
    vals, vecs = eigsh(A_conn, k=kmax, which="LA", tol=1e-7, v0=v0)
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]

    U_hat = polar_so_retract(vecs[:, :D].reshape(N, D, D))
    out: dict[str, np.ndarray] = {"polar_D": mat_alignments(src, dst, R, U_hat)}
    for r in proj_ranks:
        V = vecs[:, :r].reshape(N, D, r)
        norms = np.linalg.norm(V, axis=(1, 2), keepdims=True)
        Vn = V / np.maximum(norms, 1e-15)
        RV = R @ Vn[dst]
        out[f"proj_{r}"] = np.einsum("eab,eab->e", Vn[src], RV)
    return out


def triangle_holonomy_baseline(src: np.ndarray, dst: np.ndarray, R: np.ndarray, N: int, D: int) -> np.ndarray:
    """One-pass static local 3-cycle consistency: max_{w in N(u) cap N(v)} (1/D) Tr(R_uv^T R_uw R_wv)."""
    adj: list[dict[int, np.ndarray]] = [{} for _ in range(N)]
    for idx in range(len(src)):
        u, v = int(src[idx]), int(dst[idx])
        adj[u][v] = R[idx]
        adj[v][u] = R[idx].T
    scores = np.full(len(src), -1.0, dtype=np.float64)
    inv_D = 1.0 / D
    for idx in range(len(src)):
        u, v = int(src[idx]), int(dst[idx])
        common = adj[u].keys() & adj[v].keys()
        if not common:
            continue
        Ru = adj[u]
        Rv = adj[v]
        Ruv = R[idx]
        best = -1.0
        for w in common:
            val = inv_D * float(np.einsum("ab,ab->", Ruv, Ru[w] @ Rv[w].T))
            if val > best:
                best = val
        scores[idx] = best
    return scores


def square_holonomy_baseline(src: np.ndarray, dst: np.ndarray, R: np.ndarray, N: int, D: int) -> np.ndarray:
    """One-pass static local 4-cycle (square) consistency."""
    adj: list[dict[int, np.ndarray]] = [{} for _ in range(N)]
    for idx in range(len(src)):
        u, v = int(src[idx]), int(dst[idx])
        adj[u][v] = R[idx]
        adj[v][u] = R[idx].T
    scores = np.full(len(src), -1.0, dtype=np.float64)
    inv_D = 1.0 / D
    for idx in range(len(src)):
        u, v = int(src[idx]), int(dst[idx])
        Ru = adj[u]
        Rv = adj[v]
        Ruv = R[idx]
        best = -1.0
        for a, Rua in Ru.items():
            if a == v:
                continue
            Ra = adj[a]
            common_b = Ra.keys() & Rv.keys()
            if not common_b:
                continue
            for b in common_b:
                if b == u or b == a:
                    continue
                M_path = Rua @ Ra[b] @ Rv[b].T
                val = inv_D * float(np.einsum("ab,ab->", Ruv, M_path))
                if val > best:
                    best = val
        scores[idx] = best
    return scores


def hex6_holonomy_reference(src: np.ndarray, dst: np.ndarray, R: np.ndarray, N: int, D: int) -> np.ndarray:
    """Pure-Python meet-in-the-middle simple 6-cycle holonomy reference (verifies C++ hex6_holonomy_csr)."""
    adj: list[dict[int, np.ndarray]] = [{} for _ in range(N)]
    for idx in range(len(src)):
        u, v = int(src[idx]), int(dst[idx])
        adj[u][v] = R[idx]
        adj[v][u] = R[idx].T
    two_hop: list[dict[int, list[tuple[int, np.ndarray]]]] = [{} for _ in range(N)]
    for x in range(N):
        th_x = two_hop[x]
        for x1, Rx1 in adj[x].items():
            for x2, R12 in adj[x1].items():
                if x2 == x:
                    continue
                th_x.setdefault(x2, []).append((x1, Rx1 @ R12))
    scores = np.full(len(src), -1.0, dtype=np.float64)
    inv_D = 1.0 / D
    for idx in range(len(src)):
        u, v = int(src[idx]), int(dst[idx])
        Ruv_T = R[idx].T
        th_u = two_hop[u]
        th_v = two_hop[v]
        v_ends = th_v.keys()
        best = -1.0
        for a2, list_u in th_u.items():
            if a2 == v:
                continue
            adj_a2 = adj[a2]
            common_b2 = adj_a2.keys() & v_ends
            if not common_b2:
                continue
            for a1, M_ua2 in list_u:
                if a1 == v:
                    continue
                Q_u = Ruv_T @ M_ua2
                for b2 in common_b2:
                    if b2 == u or b2 == a1:
                        continue
                    Q = Q_u @ adj_a2[b2]
                    for b1, M_vb2 in th_v[b2]:
                        if b1 == u or b1 == a1 or b1 == a2:
                            continue
                        val = inv_D * float(np.einsum("ab,ab->", Q, M_vb2))
                        if val > best:
                            best = val
        scores[idx] = best
    return scores


def hex6_holonomy_baseline(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    N: int,
    D: int,
    n_chunks: int = 1,
) -> np.ndarray:
    """Fast compiled C++ exact simple 6-cycle (hexagon) holonomy baseline (<= 1e-13 parity vs Python ref)."""
    lib = ensure_so_clr_lib()
    M = len(src)
    src_i = np.ascontiguousarray(src, dtype=np.int64)
    dst_i = np.ascontiguousarray(dst, dtype=np.int64)
    indptr, e_idx, nbr, is_src = build_csr_incidence(src_i, dst_i, N)
    R_c = np.ascontiguousarray(R, dtype=np.float64)
    RT_c = np.ascontiguousarray(np.swapaxes(R_c, 1, 2), dtype=np.float64)
    out = np.full(M, -1.0, dtype=np.float64)
    rc = lib.hex6_holonomy_csr(
        int(N), int(M), int(D),
        src_i.ctypes.data, dst_i.ctypes.data,
        indptr.ctypes.data, e_idx.ctypes.data, nbr.ctypes.data, is_src.ctypes.data,
        R_c.ctypes.data, RT_c.ctypes.data,
        out.ctypes.data,
        int(n_chunks),
    )
    if rc != 0:
        raise RuntimeError(f"hex6_holonomy_csr failed with rc={rc} for D={D}")
    return out


# ==============================================================================
# 5. Conductance, Exact Girth / Short-Cycle Counts, Detachment & Classification
# ==============================================================================

def effective_conductance(
    src: np.ndarray,
    dst: np.ndarray,
    K: np.ndarray,
    N: int,
    left_pins: np.ndarray,
    right_pins: np.ndarray,
) -> float:
    """Exact DC effective conductance between Left pins (V=0) and Right pins (V=1)."""
    A = sparse.coo_matrix(
        (np.concatenate([K, K]), (np.concatenate([src, dst]), np.concatenate([dst, src]))),
        shape=(N, N),
    ).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    Lmat = sparse.diags(deg) - A
    pin_mask = np.zeros(N, dtype=bool)
    pin_mask[left_pins] = True
    pin_mask[right_pins] = True
    interior = np.where(~pin_mask)[0]
    v = np.zeros(N, dtype=np.float64)
    v[right_pins] = 1.0
    rhs = -Lmat[interior, :][:, right_pins] @ np.ones(len(right_pins), dtype=np.float64)
    Lii = Lmat[interior, :][:, interior]
    v_int = spsolve(Lii + 1e-18 * sparse.eye(len(interior), format="csr"), rhs)
    v[interior] = v_int
    return float(np.sum(K * (v[src] - v[dst]) ** 2))


def count_short_cycles_and_girth(src: np.ndarray, dst: np.ndarray, N: int) -> dict[str, int | bool]:
    """Exact sparse count of n3, n4, tr(A^5), bipartiteness, AND exact shortest-cycle girth via BFS."""
    if len(src) == 0:
        return {"n3": 0, "n4": 0, "tr_a5": 0, "is_bipartite": True, "girth": 0}
    ones = np.ones(len(src), dtype=np.int64)
    A = sparse.coo_matrix(
        (np.concatenate([ones, ones]), (np.concatenate([src, dst]), np.concatenate([dst, src]))),
        shape=(N, N),
    ).tocsr()
    A2 = A @ A
    n3 = int(round(float(A2.multiply(A).sum() / 6.0)))
    A2_coo = A2.tocoo()
    off = A2_coo.row != A2_coo.col
    c_off = A2_coo.data[off]
    n4 = int(np.sum(c_off * (c_off - 1)) // 4)
    nbrs: list[list[int]] = [[] for _ in range(N)]
    for u, v in zip(src, dst):
        iu, iv = int(u), int(v)
        nbrs[iu].append(iv)
        nbrs[iv].append(iu)
    color = [-1] * N
    bip = True
    for i in range(N):
        if color[i] == -1:
            color[i] = 0
            q = [i]
            while q:
                cur = q.pop()
                for nb in nbrs[cur]:
                    if color[nb] == -1:
                        color[nb] = 1 - color[cur]
                        q.append(nb)
                    elif color[nb] == color[cur]:
                        bip = False
    tr_a5 = 0
    if N <= 512:
        A3 = A2 @ A
        tr_a5 = int(A2.multiply(A3).sum())
    girth = 0
    if N <= 1024:
        best = 10**9
        for s in range(N):
            dist = [-1] * N
            par = [-1] * N
            dist[s] = 0
            dq = deque([s])
            while dq:
                u = dq.popleft()
                if 2 * dist[u] + 1 >= best:
                    break
                for v in nbrs[u]:
                    if dist[v] == -1:
                        dist[v] = dist[u] + 1
                        par[v] = u
                        dq.append(v)
                    elif par[u] != v:
                        cyc = dist[u] + dist[v] + 1
                        if cyc < best:
                            best = cyc
        girth = 0 if best == 10**9 else int(best)
    return {"n3": n3, "n4": n4, "tr_a5": tr_a5, "is_bipartite": bip, "girth": girth}


def fixed_threshold_f1(K_rel: np.ndarray, labels: np.ndarray, thr: float = 0.5) -> float:
    """Non-oracle binary F1 at fixed physical survival threshold K / K* > thr."""
    pred = K_rel > thr
    pos = labels == 1
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & (~pos)))
    fn = int(np.sum((~pred) & pos))
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def detachment_and_cluster_stats(
    src: np.ndarray,
    dst: np.ndarray,
    kind: np.ndarray,
    K_rel: np.ndarray,
    N: int,
    thr: float = 0.5,
    int_ports: np.ndarray | None = None,
    min_main_size: int | None = None,
    signal_kind_mask: np.ndarray | None = None,
) -> dict[str, int]:
    """Track single fully detached sites, multi-site shards (< min_main_size), and interior-port detachment."""
    sheet_mask = (kind == 0) if signal_kind_mask is None else signal_kind_mask
    if not np.any(sheet_mask):
        return {
            "n_fully_detached": 0,
            "n_detached_clusters": 0,
            "n_detached_cluster_verts": 0,
            "n_multisite_shards": 0,
            "max_detached_cluster_size": 0,
            "n_damaged_sheet_verts": 0,
            "n_int_port_detached": 0,
        }
    thresh_sz = (N // 4) if min_main_size is None else int(min_main_size)
    deg_true = np.bincount(np.concatenate([src[sheet_mask], dst[sheet_mask]]), minlength=N)
    alive_sheet = sheet_mask & (K_rel > thr)
    deg_alive = np.bincount(np.concatenate([src[alive_sheet], dst[alive_sheet]]), minlength=N)

    n_fully_det = int(np.sum((deg_true > 0) & (deg_alive == 0)))
    n_damaged = int(np.sum((deg_true > 0) & (deg_alive < deg_true)))

    adj: list[list[int]] = [[] for _ in range(N)]
    for u, v in zip(src[alive_sheet], dst[alive_sheet]):
        iu, iv = int(u), int(v)
        adj[iu].append(iv)
        adj[iv].append(iu)

    seen = [False] * N
    small_sizes: list[int] = []
    detached_verts: set[int] = set()
    for i in range(N):
        if not seen[i]:
            q = [i]
            seen[i] = True
            comp: list[int] = []
            while q:
                cur = q.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    if not seen[nb]:
                        seen[nb] = True
                        q.append(nb)
            if len(comp) < thresh_sz:
                small_sizes.append(len(comp))
                detached_verts.update(comp)

    int_port_set = {int(v) for v in int_ports} if int_ports is not None else set()
    return {
        "n_fully_detached": n_fully_det,
        "n_detached_clusters": int(len(small_sizes)),
        "n_detached_cluster_verts": int(sum(small_sizes)),
        "n_multisite_shards": int(sum(1 for sz in small_sizes if sz >= 2)),
        "max_detached_cluster_size": int(max(small_sizes)) if small_sizes else 0,
        "n_damaged_sheet_verts": n_damaged,
        "n_int_port_detached": int(len(int_port_set & detached_verts)),
    }


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-averaged Mann-Whitney AUROC."""
    pos_mask = labels == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    s_sorted = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    sum_pos = float(np.sum(ranks[pos_mask]))
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def oracle_best_f1(scores: np.ndarray, labels: np.ndarray) -> float:
    """Oracle-optimal threshold F1 over ALL exact sorted cutpoints (gives baselines max credit)."""
    order = np.argsort(scores, kind="mergesort")[::-1]
    y = (labels[order] == 1).astype(np.int64)
    total_pos = int(np.sum(y))
    if total_pos == 0:
        return 0.0
    tp = np.cumsum(y)
    k = np.arange(1, len(y) + 1)
    s_desc = scores[order]
    is_boundary = np.empty(len(y), dtype=bool)
    is_boundary[:-1] = s_desc[:-1] != s_desc[1:]
    is_boundary[-1] = True
    f1s = (2.0 * tp[is_boundary]) / (k[is_boundary] + total_pos)
    return float(np.max(f1s))
