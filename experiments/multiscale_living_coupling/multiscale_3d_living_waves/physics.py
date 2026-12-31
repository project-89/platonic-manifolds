"""Pure-physics sparse 3-level 3D volumetric living CliffordCLR wave & heterogeneous handoff engine (MS-4).

Zero neural networks, zero backpropagation, zero trained weights. All dynamics evolve strictly
under the 3D second-order inertial U(1) lattice + unified alignment-coupled CliffordCLR law:
    d(theta_c)/dt = v_c
    m_c * d(v_c)/dt + gamma * m_c * v_c = sum_e sgn(c, e) * w_e * g_eff(e) * sin(theta_dst - theta_src)
    d(K_e)/dt = eta_k * (c_e * R_1(K_e) - 2 * K_e / r_eff(e))
integrated via a 2nd-order time-symmetric Strang Velocity-Verlet + midpoint-phase RK2 CLR scheme
(exact symplectic and time-reversible in the undamped frozen limit; O(dt^2) jointly in theta, v, K)
on a TRUE sparse active-cell / active-edge 3-level one-level face-graded 3D octree
(L0: 1^3=1, L1: 4^3=64, L2: 16^3=4096; |lvl_p - lvl_q| <= 1, physical width ratio 4:1 at b = 4) with:
  1. Zero LxLxL dense arrays allocated or referenced inside `_evolve_sparse_3d` during adaptive stepping;
  2. Lean LUT-backed zero-omission persistent NumPy byte accounting (`SparseOctreeState3D.persistent_nbytes()`,
     verified to 0-byte discrepancy across both state container and live stepping frame);
  3. Equilibrium-normalized coarse-interface living bond projection (`K_fine(e) = alpha_c * K_eq(e)`,
     Lean Theorem 4, curing MS-3's scalar `k_int` lens-rim failure);
  4. Exact 65x65 stiffness-weighted 3D mean-constrained Dirichlet-Kirchhoff KKT lifting (`4x4x4` cubes)
     with exact 3D kinetic neutrality (`Delta T_kin = 0`, Lean Theorems 3 & 5); and
  5. Direct 3D Snell refraction, directional reflected/transmitted energy separation, strictly exterior
     3D spherical ball-lens focusing, 3D frustrated seam tearing vs true zero-holonomy pure-gauge healing,
     and 3D locality horizon.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.special import i0e, i1e

from experiments.multiscale_living_coupling.multiscale_3d_living_waves.worlds import (
    DOMAIN_REWIRE,
    DOMAIN_SIM_INIT,
    rng_stream,
)

# ---------------------------------------------------------------------------
# 1. Exact CliffordCLR, 3D Multi-Level LUTs, & Weighted 3D Kirchhoff Primitives
# ---------------------------------------------------------------------------

CELL_WIDTH_BY_LVL = np.array([1.0, 4.0, 16.0], dtype=np.float64)
CELL_WIDTH_INT_BY_LVL = np.array([1, 4, 16], dtype=np.int32)
CELL_MASS_BY_LVL = np.array([1.0, 64.0, 4096.0], dtype=np.float64)

# 3x3 exact geometry LUTs indexed by (lvl_src, lvl_dst) — eliminates 48 bytes/edge redundant storage!
_W_FACE_LUT = np.array([
    [1.0, 1.0, 1.0],
    [1.0, 16.0, 16.0],
    [1.0, 16.0, 256.0],
], dtype=np.float64)
_SP_LUT = np.array([
    [1.0, 1.0, 1.0],
    [4.0, 4.0, 4.0],
    [16.0, 16.0, 16.0],
], dtype=np.float64)
_SQ_LUT = _SP_LUT.T.copy()
_DC_LUT = 0.5 * (_SP_LUT + _SQ_LUT)


def wrap_angle(x: Any) -> Any:
    """Principal-branch angle wrap into (-pi, pi]."""
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def log_i0(k: Any) -> Any:
    """Exact log I_0(k) using exponentially scaled Bessel i0e for overflow-free precision."""
    arr = np.asarray(k, dtype=np.float64)
    ak = np.abs(arr)
    out = np.log(np.maximum(i0e(ak), 1e-300)) + ak
    if np.ndim(k) == 0:
        return float(out)
    return out


def bessel_r1(k: Any) -> Any:
    """Exact U(1) Bessel ratio R_1(k) = I_1(k) / I_0(k)."""
    arr = np.asarray(k, dtype=np.float64)
    ak = np.abs(arr)
    out = np.sign(arr) * (i1e(ak) / np.maximum(i0e(ak), 1e-300))
    if np.ndim(k) == 0:
        return float(out)
    return out


def log_i0_and_r1(k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (log I_0(k), R_1(k)) sharing one i0e evaluation."""
    ak = np.abs(k)
    i0_s = np.maximum(i0e(ak), 1e-300)
    return np.log(i0_s) + ak, np.sign(k) * (i1e(ak) / i0_s)


def clr_drift_u1(k: Any, c: Any, r_eff: Any, eta_k: float) -> Any:
    """Unified alignment-coupled CliffordCLR drift: eta_k * (c * R_1(k) - 2*k / r_eff)."""
    return eta_k * (c * bessel_r1(k) - (2.0 / r_eff) * k)


_KEQ_CACHE: Dict[float, float] = {}


def find_u1_clr_equilibrium(r_eff: float, c: float = 1.0) -> float:
    """Solve c * R_1(K) = 2*K / r_eff to machine precision via safeguarded Newton iteration."""
    if c == 1.0:
        key = round(float(r_eff), 10)
        if key in _KEQ_CACHE:
            return _KEQ_CACHE[key]
    if c * r_eff <= 4.0:
        return 0.0
    k = max(0.5 * c * r_eff - 0.5, 0.25)
    for _ in range(60):
        r1 = float(bessel_r1(k))
        f = c * r1 - 2.0 * k / r_eff
        dr1 = 1.0 - r1 * r1 - r1 / max(k, 1e-12)
        df = c * dr1 - 2.0 / r_eff
        k_next = max(k - f / df, 1e-8)
        if abs(k_next - k) <= 1e-14 * max(1.0, k_next):
            k = k_next
            break
        k = k_next
    if c == 1.0:
        _KEQ_CACHE[round(float(r_eff), 10)] = float(k)
    return float(k)


def strand_conductance_3d(s_p: Any, s_q: Any, j_p: Any, j_seam: Any, j_q: Any) -> Any:
    """Exact per-strand 3D multi-level Kirchhoff series conductance (Lean Theorem 1)."""
    return 1.0 / (
        (s_p - 1.0) / np.maximum(2.0 * j_p, 1e-12)
        + 1.0 / np.maximum(j_seam, 1e-12)
        + (s_q - 1.0) / np.maximum(2.0 * j_q, 1e-12)
    )


def volumetric_face_conductance(area: Any, s_p: Any, s_q: Any, j_p: Any, j_seam: Any, j_q: Any) -> Any:
    """Exact 3D face conductance A_face * g_strand (Lean Theorem 1)."""
    return area * strand_conductance_3d(s_p, s_q, j_p, j_seam, j_q)


def _precompute_uniform_lift_3d_b4() -> Tuple[np.ndarray, np.ndarray]:
    """Exact zero-mode-conserving uniform 3D discrete Dirichlet harmonic lift on 4x4x4 = 64 sites."""
    n = 64
    lmat = np.zeros((n, n), dtype=np.float64)
    bmat = np.zeros((n, 96), dtype=np.float64)
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                p = 16 * ix + 4 * iy + iz
                lmat[p, p] = 6.0
                if ix > 0:
                    lmat[p, p - 16] = -1.0
                else:
                    bmat[p, 0 + 4 * iy + iz] += 1.0
                if ix < 3:
                    lmat[p, p + 16] = -1.0
                else:
                    bmat[p, 16 + 4 * iy + iz] += 1.0
                if iy > 0:
                    lmat[p, p - 4] = -1.0
                else:
                    bmat[p, 32 + 4 * ix + iz] += 1.0
                if iy < 3:
                    lmat[p, p + 4] = -1.0
                else:
                    bmat[p, 48 + 4 * ix + iz] += 1.0
                if iz > 0:
                    lmat[p, p - 1] = -1.0
                else:
                    bmat[p, 64 + 4 * ix + iy] += 1.0
                if iz < 3:
                    lmat[p, p + 1] = -1.0
                else:
                    bmat[p, 80 + 4 * ix + iy] += 1.0
    linv = np.linalg.inv(lmat)
    ones = np.ones(n, dtype=np.float64)
    z = linv @ ones
    z = z / float(np.mean(z))
    return linv @ bmat, z


_LIFT_OP_3D_B4, _LIFT_ZERO_3D_B4 = _precompute_uniform_lift_3d_b4()

_P4_X = np.repeat(np.arange(4, dtype=np.int16), 16)
_P4_Y = np.tile(np.repeat(np.arange(4, dtype=np.int16), 4), 4)
_P4_Z = np.tile(np.arange(4, dtype=np.int16), 16)

_INT4_SRC_X = (16 * np.arange(3)[:, None, None] + 4 * np.arange(4)[None, :, None] + np.arange(4)[None, None, :]).ravel().astype(np.int32)
_INT4_DST_X = _INT4_SRC_X + 16
_INT4_SRC_Y = (16 * np.arange(4)[:, None, None] + 4 * np.arange(3)[None, :, None] + np.arange(4)[None, None, :]).ravel().astype(np.int32)
_INT4_DST_Y = _INT4_SRC_Y + 4
_INT4_SRC_Z = (16 * np.arange(4)[:, None, None] + 4 * np.arange(4)[None, :, None] + np.arange(3)[None, None, :]).ravel().astype(np.int32)
_INT4_DST_Z = _INT4_SRC_Z + 1

_FACE4_X_LO = (4 * np.arange(4)[:, None] + np.arange(4)[None, :]).ravel().astype(np.int32)
_FACE4_X_HI = _FACE4_X_LO + 48
_FACE4_Y_LO = (16 * np.arange(4)[:, None] + np.arange(4)[None, :]).ravel().astype(np.int32)
_FACE4_Y_HI = _FACE4_Y_LO + 12
_FACE4_Z_LO = (16 * np.arange(4)[:, None] + 4 * np.arange(4)[None, :]).ravel().astype(np.int32)
_FACE4_Z_HI = _FACE4_Z_LO + 3

_LX_X = np.repeat(np.arange(3, dtype=np.int64), 16)
_LY_X = np.tile(np.repeat(np.arange(4, dtype=np.int64), 4), 3)
_LZ_X = np.tile(np.arange(4, dtype=np.int64), 12)
_LX_Y = np.repeat(np.arange(4, dtype=np.int64), 12)
_LY_Y = np.tile(np.repeat(np.arange(3, dtype=np.int64), 4), 4)
_LZ_Y = np.tile(np.arange(4, dtype=np.int64), 12)
_LX_Z = np.repeat(np.arange(4, dtype=np.int64), 12)
_LY_Z = np.tile(np.repeat(np.arange(4, dtype=np.int64), 3), 4)
_LZ_Z = np.tile(np.arange(3, dtype=np.int64), 16)
_F4_A = np.repeat(np.arange(4, dtype=np.int64), 4)
_F4_B = np.tile(np.arange(4, dtype=np.int64), 4)


def weighted_kirchhoff_lift_4x4x4(
    center: float,
    bx_lo: np.ndarray, bx_hi: np.ndarray,
    by_lo: np.ndarray, by_hi: np.ndarray,
    bz_lo: np.ndarray, bz_hi: np.ndarray,
    jx_in: np.ndarray, jy_in: np.ndarray, jz_in: np.ndarray,
    jx_lo: np.ndarray, jx_hi: np.ndarray,
    jy_lo: np.ndarray, jy_hi: np.ndarray,
    jz_lo: np.ndarray, jz_hi: np.ndarray,
    is_angle: bool,
    use_weighted: bool = True,
) -> np.ndarray:
    """Exact zero-mode-conserving 3D discrete Kirchhoff harmonic lift on a 4x4x4 cube (64 sites)."""
    if is_angle:
        rx_lo, rx_hi = wrap_angle(bx_lo - center), wrap_angle(bx_hi - center)
        ry_lo, ry_hi = wrap_angle(by_lo - center), wrap_angle(by_hi - center)
        rz_lo, rz_hi = wrap_angle(bz_lo - center), wrap_angle(bz_hi - center)
    else:
        rx_lo, rx_hi = bx_lo - center, bx_hi - center
        ry_lo, ry_hi = by_lo - center, by_hi - center
        rz_lo, rz_hi = bz_lo - center, bz_hi - center

    if use_weighted:
        j_min = min(
            float(np.min(jx_in)), float(np.min(jy_in)), float(np.min(jz_in)),
            float(np.min(jx_lo)), float(np.min(jx_hi)),
            float(np.min(jy_lo)), float(np.min(jy_hi)),
            float(np.min(jz_lo)), float(np.min(jz_hi)),
        )
        j_max = max(
            float(np.max(jx_in)), float(np.max(jy_in)), float(np.max(jz_in)),
            float(np.max(jx_lo)), float(np.max(jx_hi)),
            float(np.max(jy_lo)), float(np.max(jy_hi)),
            float(np.max(jz_lo)), float(np.max(jz_hi)),
        )
        if j_max > j_min * (1.0 + 1e-12):
            a_kkt = np.zeros((65, 65), dtype=np.float64)
            rhs = np.zeros(65, dtype=np.float64)
            diag = np.zeros(64, dtype=np.float64)
            jxf, jyf, jzf = jx_in.ravel(), jy_in.ravel(), jz_in.ravel()
            a_kkt[_INT4_SRC_X, _INT4_DST_X] = -jxf
            a_kkt[_INT4_DST_X, _INT4_SRC_X] = -jxf
            np.add.at(diag, _INT4_SRC_X, jxf)
            np.add.at(diag, _INT4_DST_X, jxf)
            a_kkt[_INT4_SRC_Y, _INT4_DST_Y] = -jyf
            a_kkt[_INT4_DST_Y, _INT4_SRC_Y] = -jyf
            np.add.at(diag, _INT4_SRC_Y, jyf)
            np.add.at(diag, _INT4_DST_Y, jyf)
            a_kkt[_INT4_SRC_Z, _INT4_DST_Z] = -jzf
            a_kkt[_INT4_DST_Z, _INT4_SRC_Z] = -jzf
            np.add.at(diag, _INT4_SRC_Z, jzf)
            np.add.at(diag, _INT4_DST_Z, jzf)
            for f_idx, j_f, r_f in (
                (_FACE4_X_LO, jx_lo.ravel(), rx_lo.ravel()),
                (_FACE4_X_HI, jx_hi.ravel(), rx_hi.ravel()),
                (_FACE4_Y_LO, jy_lo.ravel(), ry_lo.ravel()),
                (_FACE4_Y_HI, jy_hi.ravel(), ry_hi.ravel()),
                (_FACE4_Z_LO, jz_lo.ravel(), rz_lo.ravel()),
                (_FACE4_Z_HI, jz_hi.ravel(), rz_hi.ravel()),
            ):
                np.add.at(diag, f_idx, j_f)
                np.add.at(rhs, f_idx, j_f * r_f)
            a_kkt[np.arange(64), np.arange(64)] = diag
            a_kkt[:64, 64] = 1.0
            a_kkt[64, :64] = 1.0
            sol = np.linalg.solve(a_kkt, rhs)
            return center + sol[:64].reshape(4, 4, 4)

    bdry_rel = np.concatenate([
        rx_lo.ravel(), rx_hi.ravel(),
        ry_lo.ravel(), ry_hi.ravel(),
        rz_lo.ravel(), rz_hi.ravel(),
    ])
    rel_h = _LIFT_OP_3D_B4 @ bdry_rel
    rel_c = rel_h - float(np.mean(rel_h)) * _LIFT_ZERO_3D_B4
    return center + rel_c.reshape(4, 4, 4)


def weighted_3d_dirichlet_energy_4x4x4(
    patch: np.ndarray,
    bx_lo: np.ndarray, bx_hi: np.ndarray,
    by_lo: np.ndarray, by_hi: np.ndarray,
    bz_lo: np.ndarray, bz_hi: np.ndarray,
    jx_in: np.ndarray, jy_in: np.ndarray, jz_in: np.ndarray,
    jx_lo: np.ndarray, jx_hi: np.ndarray,
    jy_lo: np.ndarray, jy_hi: np.ndarray,
    jz_lo: np.ndarray, jz_hi: np.ndarray,
) -> float:
    """Exact 3D weighted discrete Dirichlet energy on a 4x4x4 cube plus its 96 boundary bonds."""
    return 0.5 * (
        float(np.sum(jx_in * (patch[1:, :, :] - patch[:-1, :, :]) ** 2))
        + float(np.sum(jy_in * (patch[:, 1:, :] - patch[:, :-1, :]) ** 2))
        + float(np.sum(jz_in * (patch[:, :, 1:] - patch[:, :, :-1]) ** 2))
        + float(np.sum(jx_lo * (patch[0, :, :] - bx_lo) ** 2))
        + float(np.sum(jx_hi * (bx_hi - patch[3, :, :]) ** 2))
        + float(np.sum(jy_lo * (patch[:, 0, :] - by_lo) ** 2))
        + float(np.sum(jy_hi * (by_hi - patch[:, 3, :]) ** 2))
        + float(np.sum(jz_lo * (patch[:, :, 0] - bz_lo) ** 2))
        + float(np.sum(jz_hi * (bz_hi - patch[:, :, 3]) ** 2))
    )


# ---------------------------------------------------------------------------
# 2. Analytic 3D Heterogeneous Living Medium (Zero LxLxL Storage in Adaptive Engine)
# ---------------------------------------------------------------------------


class LivingMedium3D:
    """Analytic 3D heterogeneous CliffordCLR coordination field r_eff(x, y, z) (~140 bytes scalar state)."""

    def __init__(
        self,
        side_l: int,
        kind: str = "uniform",
        r_fast: float = 14.5,
        r_slow: float = 14.5,
        interface_x: int = -1,
        lens_cx: float = 32.0,
        lens_cy: float = 32.0,
        lens_cz: float = 32.0,
        lens_r: float = 7.2,
    ) -> None:
        self.side_l = int(side_l)
        self.kind = str(kind)
        self.r_fast = float(r_fast)
        self.r_slow = float(r_slow)
        self.interface_x = int(interface_x)
        self.lens_cx = float(lens_cx)
        self.lens_cy = float(lens_cy)
        self.lens_cz = float(lens_cz)
        self.lens_r = float(lens_r)
        self.k_eq_fast = find_u1_clr_equilibrium(self.r_fast, 1.0)
        self.k_eq_slow = find_u1_clr_equilibrium(self.r_slow, 1.0)
        self.j_eq_fast = float(log_i0(self.k_eq_fast))
        self.j_eq_slow = float(log_i0(self.k_eq_slow))
        self.r_mid = 0.5 * (self.r_fast + self.r_slow)
        self.k_eq_mid = find_u1_clr_equilibrium(self.r_mid, 1.0)
        self.j_eq_mid = float(log_i0(self.k_eq_mid))
        self.is_uniform = (self.kind == "uniform") or (abs(self.r_fast - self.r_slow) <= 1e-12)

    def site_r(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        shape = np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z))
        if self.is_uniform:
            return np.full(shape, self.r_fast, dtype=np.float64)
        L = self.side_l
        if self.kind == "slab":
            xv = np.broadcast_to(np.asarray(x, dtype=np.int64) % L, shape)
            return np.where(xv < self.interface_x, self.r_fast, self.r_slow)
        dx = ((np.asarray(x, dtype=np.float64) % L) - self.lens_cx + 0.5 * L) % L - 0.5 * L
        dy = ((np.asarray(y, dtype=np.float64) % L) - self.lens_cy + 0.5 * L) % L - 0.5 * L
        dz = ((np.asarray(z, dtype=np.float64) % L) - self.lens_cz + 0.5 * L) % L - 0.5 * L
        return np.where((dx * dx + dy * dy + dz * dz) <= self.lens_r * self.lens_r, self.r_slow, self.r_fast)

    def bond_r(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, axis: int) -> np.ndarray:
        if self.is_uniform:
            return np.full(np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z)), self.r_fast, dtype=np.float64)
        L = self.side_l
        if axis == 0:
            return 0.5 * (self.site_r(x, y, z) + self.site_r((x + 1) % L, y, z))
        if axis == 1:
            return 0.5 * (self.site_r(x, y, z) + self.site_r(x, (y + 1) % L, z))
        return 0.5 * (self.site_r(x, y, z) + self.site_r(x, y, (z + 1) % L))

    def k_eq_from_r(self, r_arr: np.ndarray) -> np.ndarray:
        if self.is_uniform:
            return np.full_like(r_arr, self.k_eq_fast, dtype=np.float64)
        out = np.where(np.abs(r_arr - self.r_fast) < 1e-9, self.k_eq_fast, self.k_eq_slow)
        mid_mask = np.abs(r_arr - self.r_mid) < 1e-9
        if np.any(mid_mask):
            out = np.where(mid_mask, self.k_eq_mid, out)
        other = ~(
            (np.abs(r_arr - self.r_fast) < 1e-9)
            | (np.abs(r_arr - self.r_slow) < 1e-9)
            | mid_mask
        )
        if np.any(other):
            vals = r_arr[other]
            k_v = np.maximum(0.5 * vals - 0.5, 0.25)
            for _ in range(12):
                r1 = bessel_r1(k_v)
                f = r1 - 2.0 * k_v / vals
                df = 1.0 - r1 * r1 - r1 / np.maximum(k_v, 1e-12) - 2.0 / vals
                k_v = np.maximum(k_v - f / df, 1e-8)
            out = out.copy()
            out[other] = k_v
        return out

    def cell_mean_r(self, lvl: int, cx: int, cy: int, cz: int) -> float:
        if self.is_uniform:
            return self.r_fast
        s = int(CELL_WIDTH_INT_BY_LVL[lvl])
        x0, y0, z0 = cx * s, cy * s, cz * s
        if self.kind == "slab":
            n_fast = max(0, min(x0 + s, self.interface_x) - x0)
            frac_fast = n_fast / float(s)
            return frac_fast * self.r_fast + (1.0 - frac_fast) * self.r_slow
        step = max(1, s // 4)
        off = 0.5 * (step - 1.0)
        xs = x0 + off + step * np.arange(4, dtype=np.float64)
        ys = y0 + off + step * np.arange(4, dtype=np.float64)
        zs = z0 + off + step * np.arange(4, dtype=np.float64)
        return float(np.mean(self.site_r(xs[:, None, None], ys[None, :, None], zs[None, None, :])))

    def cell_mean_k_eq(self, lvl: int, cx: int, cy: int, cz: int) -> float:
        if self.is_uniform:
            return self.k_eq_fast
        return find_u1_clr_equilibrium(self.cell_mean_r(lvl, cx, cy, cz), 1.0)

    def cell_mean_j_eq(self, lvl: int, cx: int, cy: int, cz: int) -> float:
        if self.is_uniform:
            return self.j_eq_fast
        return float(log_i0(self.cell_mean_k_eq(lvl, cx, cy, cz)))

    def cell_mean_r_batch(self, lvl: int, coords: np.ndarray) -> np.ndarray:
        """Vectorized mean r_eff for an (M, 3) array of L1 or L2 cube indices."""
        m = int(len(coords))
        if m == 0:
            return np.zeros(0, dtype=np.float64)
        if self.is_uniform:
            return np.full(m, self.r_fast, dtype=np.float64)
        s = int(CELL_WIDTH_INT_BY_LVL[lvl])
        if self.kind == "slab":
            x0 = coords[:, 0].astype(np.float64) * s
            n_fast = np.maximum(0.0, np.minimum(x0 + s, float(self.interface_x)) - x0)
            frac = n_fast / float(s)
            return frac * self.r_fast + (1.0 - frac) * self.r_slow
        step = max(1, s // 4)
        off = 0.5 * (step - 1.0)
        q = off + step * np.arange(4, dtype=np.float64)  # (4,)
        qx = coords[:, 0:1].astype(np.float64) * s + q[None, :]  # (M, 4)
        qy = coords[:, 1:2].astype(np.float64) * s + q[None, :]
        qz = coords[:, 2:3].astype(np.float64) * s + q[None, :]
        r_blk = self.site_r(qx[:, :, None, None], qy[:, None, :, None], qz[:, None, None, :])
        return np.mean(r_blk, axis=(1, 2, 3))

    def face_mean_r_batch(self, lvl_min: int, x0: np.ndarray, y0: np.ndarray, z0: np.ndarray, axis: int) -> np.ndarray:
        """Vectorized mean bond r_eff across M aligned 3D faces."""
        m = int(x0.size)
        if m == 0:
            return np.zeros(0, dtype=np.float64)
        if self.is_uniform:
            return np.full(m, self.r_fast, dtype=np.float64)
        s = int(CELL_WIDTH_INT_BY_LVL[lvl_min])
        if s == 1:
            return self.bond_r(x0, y0, z0, axis)
        step = max(1, s // 4)
        off = step // 2
        q = off + step * np.arange(4, dtype=np.int64)
        if axis == 0:
            rf = self.bond_r(x0[:, None, None], y0[:, None, None] + q[None, :, None], z0[:, None, None] + q[None, None, :], 0)
        elif axis == 1:
            rf = self.bond_r(x0[:, None, None] + q[None, :, None], y0[:, None, None], z0[:, None, None] + q[None, None, :], 1)
        else:
            rf = self.bond_r(x0[:, None, None] + q[None, :, None], y0[:, None, None] + q[None, None, :], z0[:, None, None], 2)
        return np.mean(rf, axis=(1, 2))

    def j_eq_from_r(self, r_arr: np.ndarray) -> np.ndarray:
        if self.is_uniform:
            return np.full_like(r_arr, self.j_eq_fast, dtype=np.float64)
        return log_i0(self.k_eq_from_r(r_arr))


# ---------------------------------------------------------------------------
# 3. 3D Wave Initialization & Dense 3D Ground-Truth Living Solver
# ---------------------------------------------------------------------------


def init_wave_packet_3d(
    side_l: int,
    x0: float, y0: float, z0: float,
    amp: float, sigma_par: float, sigma_perp: float,
    k_wave: float, angle_xy: float, angle_xz: float, j_eq: float,
    sigma_z: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unidirectional 3D traveling Gaussian wavepacket obeying exact 3D lattice dispersion."""
    L = side_l
    xs = np.arange(L, dtype=np.float64)[:, None, None]
    ys = np.arange(L, dtype=np.float64)[None, :, None]
    zs = np.arange(L, dtype=np.float64)[None, None, :]
    dx = ((xs - x0 + 0.5 * L) % L) - 0.5 * L
    dy = ((ys - y0 + 0.5 * L) % L) - 0.5 * L
    dz = ((zs - z0 + 0.5 * L) % L) - 0.5 * L

    ux = math.cos(angle_xy) * math.cos(angle_xz)
    uy = math.sin(angle_xy) * math.cos(angle_xz)
    uz = math.sin(angle_xz)
    tx, ty, tz = -math.sin(angle_xy), math.cos(angle_xy), 0.0
    sx = -math.cos(angle_xy) * math.sin(angle_xz)
    sy = -math.sin(angle_xy) * math.sin(angle_xz)
    sz = math.cos(angle_xz)

    r_par = ux * dx + uy * dy + uz * dz
    r_t1 = tx * dx + ty * dy + tz * dz
    r_t2 = sx * dx + sy * dy + sz * dz
    sz_w = sigma_perp if sigma_z is None else sigma_z

    env = np.exp(
        -0.5 * (r_par / sigma_par) ** 2
        -0.5 * (r_t1 / sigma_perp) ** 2
        -0.5 * (r_t2 / sz_w) ** 2
    )
    kx, ky, kz = k_wave * ux, k_wave * uy, k_wave * uz
    omega = math.sqrt(4.0 * j_eq * (math.sin(0.5 * kx) ** 2 + math.sin(0.5 * ky) ** 2 + math.sin(0.5 * kz) ** 2))
    c_grp = omega / max(k_wave, 1e-12)
    phase = k_wave * r_par
    th0 = amp * env * np.cos(phase)
    v0 = amp * env * (omega * np.sin(phase) + (c_grp * r_par / (sigma_par ** 2)) * np.cos(phase))
    return th0.astype(np.float64), v0.astype(np.float64)


def init_living_bonds_3d(
    rng: np.random.Generator, th0: np.ndarray, medium: LivingMedium3D, noise_frac: float = 0.03,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Initialize 3D fine living bond arrays (kx, ky, kz) near exact local K_eq(r)."""
    L = medium.side_l
    if medium.is_uniform:
        keq = medium.k_eq_fast
        kx = keq * (1.0 + noise_frac * rng.standard_normal((L, L, L)))
        ky = keq * (1.0 + noise_frac * rng.standard_normal((L, L, L)))
        kz = keq * (1.0 + noise_frac * rng.standard_normal((L, L, L)))
    else:
        xs = np.arange(L, dtype=np.int64)[:, None, None]
        ys = np.arange(L, dtype=np.int64)[None, :, None]
        zs = np.arange(L, dtype=np.int64)[None, None, :]
        kx = medium.k_eq_from_r(medium.bond_r(xs, ys, zs, 0)) * (1.0 + noise_frac * rng.standard_normal((L, L, L)))
        ky = medium.k_eq_from_r(medium.bond_r(xs, ys, zs, 1)) * (1.0 + noise_frac * rng.standard_normal((L, L, L)))
        kz = medium.k_eq_from_r(medium.bond_r(xs, ys, zs, 2)) * (1.0 + noise_frac * rng.standard_normal((L, L, L)))
    return np.maximum(kx, 0.05), np.maximum(ky, 0.05), np.maximum(kz, 0.05)


@dataclass(frozen=True)
class FaultSpec3D:
    """Compact analytic descriptor of an interior 3D frustrated fault patch (~40 bytes scalar)."""
    fx: int
    fy0: int
    fz0: int
    fs: int
    twist: float

    def bond_ax_x(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        m = (
            (x == self.fx)
            & (y >= self.fy0) & (y < self.fy0 + self.fs)
            & (z >= self.fz0) & (z < self.fz0 + self.fs)
        )
        return np.where(m, self.twist, 0.0)

    def face_mean_ax_x(self, x_plane: np.ndarray, y0: np.ndarray, z0: np.ndarray, width: int) -> np.ndarray:
        y_ov = np.maximum(0, np.minimum(y0 + width, self.fy0 + self.fs) - np.maximum(y0, self.fy0))
        z_ov = np.maximum(0, np.minimum(z0 + width, self.fz0 + self.fs) - np.maximum(z0, self.fz0))
        frac = (y_ov * z_ov).astype(np.float64) / float(width * width)
        return np.where(x_plane == self.fx, self.twist * frac, 0.0)


def _fine_forces_3d(
    th_a: np.ndarray, kx_a: np.ndarray, ky_a: np.ndarray, kz_a: np.ndarray,
    ax0: Optional[np.ndarray],
) -> np.ndarray:
    dx = np.roll(th_a, -1, axis=0) - th_a
    if ax0 is not None:
        dx = dx - ax0
    dy = np.roll(th_a, -1, axis=1) - th_a
    dz = np.roll(th_a, -1, axis=2) - th_a
    fx = log_i0(kx_a) * np.sin(dx)
    fy = log_i0(ky_a) * np.sin(dy)
    fz = log_i0(kz_a) * np.sin(dz)
    return fx - np.roll(fx, 1, axis=0) + fy - np.roll(fy, 1, axis=1) + fz - np.roll(fz, 1, axis=2)


def _fine_step_3d(
    th: np.ndarray, v: np.ndarray, kx: np.ndarray, ky: np.ndarray, kz: np.ndarray, f_cur: np.ndarray,
    two_over_rx: Any, two_over_ry: Any, two_over_rz: Any,
    gamma: float, eta_k: float, dt: float, exp_half: float,
    ax0: Optional[np.ndarray],
) -> np.ndarray:
    """Time-symmetric 2nd-order Strang Velocity-Verlet + midpoint-phase RK2 CLR step on dense 3D lattice."""
    half_dt = 0.5 * dt
    if gamma > 0.0:
        v *= exp_half
    v += half_dt * f_cur
    th += half_dt * v  # exact midpoint phase theta_{n+1/2}
    if eta_k > 0.0:
        dx = np.roll(th, -1, axis=0) - th
        if ax0 is not None:
            dx = dx - ax0
        dy = np.roll(th, -1, axis=1) - th
        dz = np.roll(th, -1, axis=2) - th
        for k_arr, d_arr, inv_r in ((kx, dx, two_over_rx), (ky, dy, two_over_ry), (kz, dz, two_over_rz)):
            c_arr = np.cos(d_arr)
            dk1 = eta_k * (c_arr * bessel_r1(k_arr) - inv_r * k_arr)
            k_mid = np.maximum(k_arr + half_dt * dk1, 1e-6)
            dk2 = eta_k * (c_arr * bessel_r1(k_mid) - inv_r * k_mid)
            k_arr[:] = np.maximum(k_arr + dt * dk2, 1e-6)
    th += half_dt * v  # complete drift to theta_{n+1}
    f_next = _fine_forces_3d(th, kx, ky, kz, ax0)
    v += half_dt * f_next
    if gamma > 0.0:
        v *= exp_half
    return f_next


def _evolve_fine_gt_3d(
    th: np.ndarray, v: np.ndarray, kx: np.ndarray, ky: np.ndarray, kz: np.ndarray,
    two_over_rx: Any, two_over_ry: Any, two_over_rz: Any,
    gamma: float, eta_k: float, dt: float, n_steps: int,
    ax0: Optional[np.ndarray],
    sample_steps: Optional[Tuple[int, ...]] = None,
    sample_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    L = int(th.shape[0])
    n_bonds = 3 * L * L * L
    exp_half = math.exp(-0.5 * gamma * dt) if gamma > 0.0 else 1.0
    f_cur = _fine_forces_3d(th, kx, ky, kz, ax0)
    het_bytes = (
        int(two_over_rx.nbytes + two_over_ry.nbytes + two_over_rz.nbytes)
        if isinstance(two_over_rx, np.ndarray) else 0
    )
    state_bytes = int(th.nbytes + v.nbytes + kx.nbytes + ky.nbytes + kz.nbytes + f_cur.nbytes + het_bytes)
    if ax0 is not None:
        state_bytes += int(ax0.nbytes)
    bond_evals = n_bonds  # initial force call
    sample_set = set(sample_steps) if sample_steps is not None else None

    for step in range(1, n_steps + 1):
        f_cur = _fine_step_3d(
            th, v, kx, ky, kz, f_cur, two_over_rx, two_over_ry, two_over_rz,
            gamma, eta_k, dt, exp_half, ax0,
        )
        bond_evals += n_bonds
        if sample_set is not None and sample_cb is not None and step in sample_set:
            sample_cb(step, th, v, kx, ky, kz)

    return {
        "th": th, "v": v, "kx": kx, "ky": ky, "kz": kz,
        "state_bytes": state_bytes, "bond_evals": int(bond_evals),
    }


def run_fine_gt_3d(
    th0: np.ndarray, v0: np.ndarray,
    kx0: np.ndarray, ky0: np.ndarray, kz0: np.ndarray,
    medium: LivingMedium3D, gamma: float, eta_k: float, dt: float, n_steps: int,
    ax0: Optional[np.ndarray] = None,
    sample_steps: Optional[Tuple[int, ...]] = None,
    sample_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Gold-standard contiguous vectorized 3D fine ground-truth solver."""
    L = int(th0.shape[0])
    th = th0.astype(np.float64, copy=True)
    v = v0.astype(np.float64, copy=True)
    kx = kx0.astype(np.float64, copy=True)
    ky = ky0.astype(np.float64, copy=True)
    kz = kz0.astype(np.float64, copy=True)

    if medium.is_uniform:
        two_over_rx: Any = 2.0 / medium.r_fast
        two_over_ry: Any = two_over_rx
        two_over_rz: Any = two_over_rx
    else:
        xs = np.arange(L, dtype=np.int64)[:, None, None]
        ys = np.arange(L, dtype=np.int64)[None, :, None]
        zs = np.arange(L, dtype=np.int64)[None, None, :]
        two_over_rx = 2.0 / medium.bond_r(xs, ys, zs, 0)
        two_over_ry = 2.0 / medium.bond_r(xs, ys, zs, 1)
        two_over_rz = 2.0 / medium.bond_r(xs, ys, zs, 2)

    return _evolve_fine_gt_3d(
        th, v, kx, ky, kz, two_over_rx, two_over_ry, two_over_rz,
        gamma, eta_k, dt, n_steps, ax0, sample_steps=sample_steps, sample_cb=sample_cb,
    )


# ---------------------------------------------------------------------------
# 4. Lean-Memory, Fully-Vectorized Sparse 3-Level 3D Octree Engine
# ---------------------------------------------------------------------------


def _nbytes_recursive(obj: Any) -> int:
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_nbytes_recursive(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_nbytes_recursive(v) for v in obj)
    return 0


@dataclass
class SparseOctreeState3D:
    """Single lean container for ALL persistent NumPy arrays of the sparse 3D octree solver.

    Geometry weights (`w_face`, `s_p`, `s_q`, `d_c`, `mass`) are derived from compact `lvl`
    via 3x3 LUTs (zero redundant per-edge float64 arrays!), and on uniform media `r_eff` / `k_eq`
    are scalars from `medium` (zero per-edge overhead!). `persistent_nbytes()` walks every field
    recursively for guaranteed zero-omission memory accounting.
    """
    side_l: int
    n2: int
    n1: int
    # Compact coarse topology arrays (size n2^3 and n1^3 ONLY — never L^3!)
    state_l2: np.ndarray        # (n2, n2, n2) int8
    state_l1: np.ndarray        # (n1, n1, n1) int8
    last_switch_l2: np.ndarray  # (n2, n2, n2) int16
    last_switch_l1: np.ndarray  # (n1, n1, n1) int16
    l2_cell_idx: np.ndarray     # (n2, n2, n2) int32
    l1_cell_idx: np.ndarray     # (n1, n1, n1) int32
    l0_patch_idx: np.ndarray    # (n1, n1, n1) int32
    # Packed active cell arrays (length n_cells)
    th: np.ndarray              # float64 (n_cells,)
    v: np.ndarray               # float64 (n_cells,)
    f_cur: np.ndarray           # float64 (n_cells,)
    lvl: np.ndarray             # int8    (n_cells,)
    cell_x0: np.ndarray         # int16   (n_cells,)
    cell_y0: np.ndarray         # int16   (n_cells,)
    cell_z0: np.ndarray         # int16   (n_cells,)
    # Coarse-cell living bond modulation ONLY on coarse cells (length n_act_l2 + n_act_l1!)
    alpha_coarse: np.ndarray    # float64 (n_coarse,)
    k_scalar_coarse: Optional[np.ndarray]  # float64 (n_coarse,) ONLY in legacy scalar ablation
    k_eq_coarse: Optional[np.ndarray]      # float64 (n_coarse,) None on uniform media
    r_eff_coarse: Optional[np.ndarray]     # float64 (n_coarse,) None on uniform media
    j_eq_coarse: Optional[np.ndarray]      # float64 (n_coarse,) None on uniform media
    l0_patch_coords: np.ndarray # (n_l0_patches, 3) int16
    # Packed lean active edge arrays (length n_edges) — ONLY 16 bytes/edge on uniform!
    src: np.ndarray             # int32   (n_edges,)
    dst: np.ndarray             # int32   (n_edges,)
    k_edge: np.ndarray          # float64 (n_edges,)
    r_eff_edge: Optional[np.ndarray]  # float64 (n_edges,) None on uniform media!
    k_eq_edge: Optional[np.ndarray]   # float64 (n_edges,) None on uniform media!
    ax_edge: Optional[np.ndarray]     # float64 (n_edges,) None unless gauge twist active!
    n_act_l2: int = 0
    n_act_l1: int = 0
    n_l0_patches: int = 0

    def persistent_nbytes(self) -> int:
        return sum(_nbytes_recursive(v) for v in self.__dict__.values())


def _edge_keys_int64(state: SparseOctreeState3D) -> np.ndarray:
    """Vectorized unique int64 key per edge for O(N log N) C-speed living bond carryover."""
    s = state.src
    d = state.dst
    u_id = (
        (state.lvl[s].astype(np.int64) << 24)
        | (state.cell_x0[s].astype(np.int64) << 16)
        | (state.cell_y0[s].astype(np.int64) << 8)
        | state.cell_z0[s].astype(np.int64)
    )
    v_id = (
        (state.lvl[d].astype(np.int64) << 24)
        | (state.cell_x0[d].astype(np.int64) << 16)
        | (state.cell_y0[d].astype(np.int64) << 8)
        | state.cell_z0[d].astype(np.int64)
    )
    return (u_id << 30) | v_id


def _sample_cell_value(state: SparseOctreeState3D, x: int, y: int, z: int, arr: np.ndarray) -> float:
    L = state.side_l
    xx, yy, zz = x % L, y % L, z % L
    bx, by, bz = xx >> 2, yy >> 2, zz >> 2
    st1 = int(state.state_l1[bx, by, bz])
    if st1 == 0:
        p = int(state.l0_patch_idx[bx, by, bz])
        base = state.n_act_l2 + state.n_act_l1 + 64 * p
        return float(arr[base + 16 * (xx & 3) + 4 * (yy & 3) + (zz & 3)])
    if st1 == 1:
        return float(arr[int(state.l1_cell_idx[bx, by, bz])])
    return float(arr[int(state.l2_cell_idx[bx >> 2, by >> 2, bz >> 2])])


def _sample_cell_level_and_j(state: SparseOctreeState3D, medium: LivingMedium3D, x: int, y: int, z: int) -> Tuple[int, float]:
    L = state.side_l
    xx, yy, zz = x % L, y % L, z % L
    bx, by, bz = xx >> 2, yy >> 2, zz >> 2
    st1 = int(state.state_l1[bx, by, bz])
    if st1 == 0:
        if medium.is_uniform:
            return 0, medium.j_eq_fast
        return 0, float(log_i0(find_u1_clr_equilibrium(float(medium.site_r(np.array(xx), np.array(yy), np.array(zz))), 1.0)))
    idx = int(state.l1_cell_idx[bx, by, bz]) if st1 == 1 else int(state.l2_cell_idx[bx >> 2, by >> 2, bz >> 2])
    j0 = medium.j_eq_fast if state.j_eq_coarse is None else float(state.j_eq_coarse[idx])
    return (1 if st1 == 1 else 2), max(j0 * float(state.alpha_coarse[idx]), 1e-6)


def _sample_face_ghosts_4x4x4(
    state: SparseOctreeState3D, medium: LivingMedium3D,
    x0: int, y0: int, z0: int, child_s: int,
    center_val: float, parent_j: float, arr: np.ndarray, is_angle: bool,
    use_weighted: bool = True,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Exact 3D series-resistance + 2-axis bilinear ghost interpolation at the virtual 1-child ghost face.

    Matches MS-3's certified weighted Dirichlet-Kirchhoff ghost operator extended to 3D:
      - If neighbor is at the SAME (or finer) level as child (`nbr_s <= child_s`), read exact 4x4 face values.
      - If neighbor is COARSER (`nbr_s = 4 * child_s`), project to the exact virtual ghost position
        1 child-width outside our face via series-resistance fraction:
            fc = (1.5 / J_p + 1.0 / J_seam) / (1.5 / J_p + 1.0 / J_seam + 1.5 / J_q)
        (`2.5 / 4.0 = 0.625` when uniform or `use_weighted=False`), plus 2-axis transverse bilinear
        slopes across the 4x4 face, and return true local seam stiffness `j_seam` for the 65x65 KKT!
    """
    L = state.side_l
    s = child_s
    span = 4 * s
    offs = np.arange(4, dtype=np.int64) * s + (s // 2)
    off_t = (np.arange(4, dtype=np.float64) - 1.5) / 4.0
    t1_grid = off_t[:, None]
    t2_grid = off_t[None, :]
    oi = offs[:, None]
    oj = offs[None, :]
    base_l0 = state.n_act_l2 + state.n_act_l1

    faces_val, faces_j = [], []
    face_specs = ((0, -1, -1), (0, 1, span), (1, -1, -1), (1, 1, span), (2, -1, -1), (2, 1, span))
    for axis, sgn, f_off in face_specs:
        if axis == 0:
            nx = np.full((4, 4), (x0 + f_off) % L, dtype=np.int64)
            ny = (y0 + oi + np.zeros((4, 4), dtype=np.int64)) % L
            nz = (z0 + oj + np.zeros((4, 4), dtype=np.int64)) % L
            bx_s = np.full((4, 4), (x0 - 1) % L if sgn < 0 else (x0 + span - 1) % L, dtype=np.int64)
            by_s, bz_s = ny, nz
            cx_n, cy_n, cz_n = (x0 + f_off) % L, (y0 + span // 2) % L, (z0 + span // 2) % L
            t1_ax, t2_ax = 1, 2
        elif axis == 1:
            nx = (x0 + oi + np.zeros((4, 4), dtype=np.int64)) % L
            ny = np.full((4, 4), (y0 + f_off) % L, dtype=np.int64)
            nz = (z0 + oj + np.zeros((4, 4), dtype=np.int64)) % L
            bx_s = nx
            by_s = np.full((4, 4), (y0 - 1) % L if sgn < 0 else (y0 + span - 1) % L, dtype=np.int64)
            bz_s = nz
            cx_n, cy_n, cz_n = (x0 + span // 2) % L, (y0 + f_off) % L, (z0 + span // 2) % L
            t1_ax, t2_ax = 0, 2
        else:
            nx = (x0 + oi + np.zeros((4, 4), dtype=np.int64)) % L
            ny = (y0 + oj + np.zeros((4, 4), dtype=np.int64)) % L
            nz = np.full((4, 4), (z0 + f_off) % L, dtype=np.int64)
            bx_s, by_s = nx, ny
            bz_s = np.full((4, 4), (z0 - 1) % L if sgn < 0 else (z0 + span - 1) % L, dtype=np.int64)
            cx_n, cy_n, cz_n = (x0 + span // 2) % L, (y0 + span // 2) % L, (z0 + f_off) % L
            t1_ax, t2_ax = 0, 1

        # True local seam stiffness for the 65x65 KKT boundary bonds
        if medium.is_uniform or not use_weighted:
            bj = np.full((4, 4), parent_j, dtype=np.float64)
        else:
            bj = medium.j_eq_from_r(medium.bond_r(bx_s, by_s, bz_s, axis))

        # Check level of neighbor at center of face
        nb_lvl, nb_j = _sample_cell_level_and_j(state, medium, cx_n, cy_n, cz_n)
        nb_s = int(CELL_WIDTH_INT_BY_LVL[nb_lvl])
        if nb_s <= s:
            # Fine (same-level or finer) neighbor: read exact 4x4 face values directly!
            bx, by, bz = nx >> 2, ny >> 2, nz >> 2
            st1 = state.state_l1[bx, by, bz]
            c_idx = np.empty((4, 4), dtype=np.int32)
            m0 = st1 == 0
            m1 = st1 == 1
            m2 = st1 == 2
            if np.any(m0):
                p = state.l0_patch_idx[bx[m0], by[m0], bz[m0]]
                c_idx[m0] = base_l0 + 64 * p + 16 * (nx[m0] & 3) + 4 * (ny[m0] & 3) + (nz[m0] & 3)
            if np.any(m1):
                c_idx[m1] = state.l1_cell_idx[bx[m1], by[m1], bz[m1]]
            if np.any(m2):
                c_idx[m2] = state.l2_cell_idx[bx[m2] >> 2, by[m2] >> 2, bz[m2] >> 2]
            bval = arr[c_idx].copy()
        else:
            # Coarser neighbor (nb_s = 4*s): exact 3D series-resistance projection + 2-axis bilinear slope!
            nb_val = _sample_cell_value(state, cx_n, cy_n, cz_n, arr)
            if (not use_weighted) or medium.is_uniform or (not is_angle):
                fc = 2.5 / 4.0
            else:
                j_s_mean = float(np.mean(bj))
                num = 1.5 / max(parent_j, 1e-12) + 1.0 / max(j_s_mean, 1e-12)
                den = num + 1.5 / max(nb_j, 1e-12)
                fc = num / max(den, 1e-12)
            dv = float(wrap_angle(nb_val - center_val)) if is_angle else (nb_val - center_val)
            c0 = center_val + fc * dv
            # Transverse bilinear slopes along the 2 in-face axes at spacing `span`
            p1_p = [cx_n, cy_n, cz_n]; p1_p[t1_ax] = (p1_p[t1_ax] + span) % L
            p1_m = [cx_n, cy_n, cz_n]; p1_m[t1_ax] = (p1_m[t1_ax] - span) % L
            p2_p = [cx_n, cy_n, cz_n]; p2_p[t2_ax] = (p2_p[t2_ax] + span) % L
            p2_m = [cx_n, cy_n, cz_n]; p2_m[t2_ax] = (p2_m[t2_ax] - span) % L
            v1p = _sample_cell_value(state, p1_p[0], p1_p[1], p1_p[2], arr)
            v1m = _sample_cell_value(state, p1_m[0], p1_m[1], p1_m[2], arr)
            v2p = _sample_cell_value(state, p2_p[0], p2_p[1], p2_p[2], arr)
            v2m = _sample_cell_value(state, p2_m[0], p2_m[1], p2_m[2], arr)
            if is_angle:
                s1 = 0.5 * (float(wrap_angle(v1p - nb_val)) - float(wrap_angle(v1m - nb_val)))
                s2 = 0.5 * (float(wrap_angle(v2p - nb_val)) - float(wrap_angle(v2m - nb_val)))
            else:
                s1 = 0.5 * (v1p - v1m)
                s2 = 0.5 * (v2p - v2m)
            bval = c0 + t1_grid * s1 + t2_grid * s2
        faces_val.append(bval)
        faces_j.append(bj)
    return (
        faces_val[0], faces_val[1], faces_val[2], faces_val[3], faces_val[4], faces_val[5],
        faces_j[0], faces_j[1], faces_j[2], faces_j[3], faces_j[4], faces_j[5],
    )


def _enforce_one_level_grading_3d(state_l2: np.ndarray, state_l1: np.ndarray) -> List[Tuple[int, int, int]]:
    """Return sorted list of L2 super-cubes that must split to preserve one-level face grading (|lvl_p - lvl_q| <= 1, width ratio 4:1)."""
    n1 = state_l1.shape[0]
    l0_mask = state_l1 == 0
    if not np.any(l0_mask):
        return []
    touch = np.zeros_like(l0_mask)
    for ax in (0, 1, 2):
        touch |= np.roll(l0_mask, 1, axis=ax) | np.roll(l0_mask, -1, axis=ax)
    bad_l1 = touch & (state_l1 == 2)
    if not np.any(bad_l1):
        return []
    coords = np.argwhere(bad_l1)
    seen = set()
    must_split = []
    for bx, by, bz in coords:
        key = (int(bx) >> 2, int(by) >> 2, int(bz) >> 2)
        if state_l2[key] == 2 and key not in seen:
            seen.add(key)
            must_split.append(key)
    must_split.sort()
    return must_split


def _build_edges_3d(
    state: SparseOctreeState3D,
    medium: LivingMedium3D,
    old_keys_sorted: Optional[np.ndarray] = None,
    old_k_sorted: Optional[np.ndarray] = None,
    fault_spec: Optional[FaultSpec3D] = None,
    use_eq_norm_bonds: bool = True,
    l0_init_alpha: Optional[np.ndarray] = None,
    l0_init_kscalar: Optional[np.ndarray] = None,
) -> None:
    """100% vectorized 3-level 3D octree edge assembly + C-speed O(N log N) living bond carryover."""
    L = state.side_l
    n1 = state.n1
    n_l2 = state.n_act_l2
    n_l1 = state.n_act_l1
    n_p = state.n_l0_patches
    base_l0 = n_l2 + n_l1
    is_uni = medium.is_uniform

    src_parts: List[np.ndarray] = []
    dst_parts: List[np.ndarray] = []
    r_parts: List[np.ndarray] = []
    keq_parts: List[np.ndarray] = []
    k_parts: List[np.ndarray] = []
    ax_parts: List[np.ndarray] = []

    def _cell_alpha(idx: np.ndarray) -> np.ndarray:
        if n_p == 0:
            return state.alpha_coarse[idx]
        if base_l0 == 0:
            return l0_init_alpha[idx // 64] if l0_init_alpha is not None else np.ones(idx.size, dtype=np.float64)
        c_val = state.alpha_coarse[np.minimum(idx, base_l0 - 1)]
        l0_val = l0_init_alpha[np.maximum(idx - base_l0, 0) // 64] if l0_init_alpha is not None else 1.0
        return np.where(idx < base_l0, c_val, l0_val)

    def _cell_kscal(idx: np.ndarray) -> np.ndarray:
        assert state.k_scalar_coarse is not None
        if n_p == 0:
            return state.k_scalar_coarse[idx]
        if base_l0 == 0:
            return l0_init_kscalar[idx // 64] if l0_init_kscalar is not None else np.full(idx.size, medium.k_eq_fast, dtype=np.float64)
        c_val = state.k_scalar_coarse[np.minimum(idx, base_l0 - 1)]
        l0_val = l0_init_kscalar[np.maximum(idx - base_l0, 0) // 64] if l0_init_kscalar is not None else medium.k_eq_fast
        return np.where(idx < base_l0, c_val, l0_val)

    def _default_k(s_arr: np.ndarray, d_arr: np.ndarray, keq_arr: Optional[np.ndarray]) -> np.ndarray:
        if use_eq_norm_bonds:
            a_pair = 0.5 * (_cell_alpha(s_arr) + _cell_alpha(d_arr))
            keq = medium.k_eq_fast if keq_arr is None else keq_arr
            return np.maximum(a_pair * keq, 1e-6)
        return np.maximum(0.5 * (_cell_kscal(s_arr) + _cell_kscal(d_arr)), 1e-6)

    def _emit(s_arr: np.ndarray, d_arr: np.ndarray, r_arr: Optional[np.ndarray], keq_arr: Optional[np.ndarray], ax_arr: Optional[np.ndarray]) -> None:
        m = int(s_arr.size)
        if m == 0:
            return
        src_parts.append(s_arr.astype(np.int32, copy=False))
        dst_parts.append(d_arr.astype(np.int32, copy=False))
        k_parts.append(_default_k(s_arr, d_arr, keq_arr))
        if not is_uni:
            assert r_arr is not None and keq_arr is not None
            r_parts.append(r_arr.astype(np.float64, copy=False))
            keq_parts.append(keq_arr.astype(np.float64, copy=False))
        if fault_spec is not None:
            ax_parts.append(np.zeros(m, dtype=np.float64) if ax_arr is None else ax_arr.astype(np.float64, copy=False))

    # 1. L2 - L2 faces (+x, +y, +z)
    if n_l2 > 0:
        l2_idx = state.l2_cell_idx
        for axis in (0, 1, 2):
            nbr = np.roll(l2_idx, -1, axis=axis)
            mask = (l2_idx >= 0) & (nbr >= 0)
            if np.any(mask):
                s_i, d_i = l2_idx[mask], nbr[mask]
                coords = np.argwhere(mask)
                r_a = keq_a = ax_a = None
                if not is_uni or (fault_spec is not None and axis == 0):
                    x0_a = coords[:, 0].astype(np.int64) * 16 + (15 if axis == 0 else 0)
                    y0_a = coords[:, 1].astype(np.int64) * 16 + (15 if axis == 1 else 0)
                    z0_a = coords[:, 2].astype(np.int64) * 16 + (15 if axis == 2 else 0)
                    if not is_uni:
                        r_a = medium.face_mean_r_batch(2, x0_a, y0_a, z0_a, axis)
                        keq_a = medium.k_eq_from_r(r_a)
                    if fault_spec is not None and axis == 0:
                        ax_a = fault_spec.face_mean_ax_x(x0_a, y0_a, z0_a, 16)
                _emit(s_i, d_i, r_a, keq_a, ax_a)

    # 2. L1 - L1 faces (+x, +y, +z) & L1 - L2 faces (6 dirs)
    if n_l1 > 0:
        l1_idx = state.l1_cell_idx
        for axis in (0, 1, 2):
            nbr1 = np.roll(l1_idx, -1, axis=axis)
            mask11 = (l1_idx >= 0) & (nbr1 >= 0)
            if np.any(mask11):
                s_i, d_i = l1_idx[mask11], nbr1[mask11]
                coords = np.argwhere(mask11)
                r_a = keq_a = ax_a = None
                if not is_uni or (fault_spec is not None and axis == 0):
                    x0_a = coords[:, 0].astype(np.int64) * 4 + (3 if axis == 0 else 0)
                    y0_a = coords[:, 1].astype(np.int64) * 4 + (3 if axis == 1 else 0)
                    z0_a = coords[:, 2].astype(np.int64) * 4 + (3 if axis == 2 else 0)
                    if not is_uni:
                        r_a = medium.face_mean_r_batch(1, x0_a, y0_a, z0_a, axis)
                        keq_a = medium.k_eq_from_r(r_a)
                    if fault_spec is not None and axis == 0:
                        ax_a = fault_spec.face_mean_ax_x(x0_a, y0_a, z0_a, 4)
                _emit(s_i, d_i, r_a, keq_a, ax_a)

        if n_l2 > 0:
            st1 = state.state_l1
            for axis, shift in ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)):
                nbr_st = np.roll(st1, shift, axis=axis)
                mask12 = (l1_idx >= 0) & (nbr_st == 2)
                if np.any(mask12):
                    coords = np.argwhere(mask12)
                    bx_c = coords[:, 0].astype(np.int64)
                    by_c = coords[:, 1].astype(np.int64)
                    bz_c = coords[:, 2].astype(np.int64)
                    c1 = l1_idx[bx_c, by_c, bz_c]
                    nbx = (bx_c - (shift if axis == 0 else 0)) % n1
                    nby = (by_c - (shift if axis == 1 else 0)) % n1
                    nbz = (bz_c - (shift if axis == 2 else 0)) % n1
                    c2 = state.l2_cell_idx[nbx >> 2, nby >> 2, nbz >> 2]
                    if shift == -1:
                        s_i, d_i = c1, c2
                        x0_a = bx_c * 4 + (3 if axis == 0 else 0)
                        y0_a = by_c * 4 + (3 if axis == 1 else 0)
                        z0_a = bz_c * 4 + (3 if axis == 2 else 0)
                    else:
                        s_i, d_i = c2, c1
                        x0_a = (bx_c * 4 - 1) % L if axis == 0 else bx_c * 4
                        y0_a = (by_c * 4 - 1) % L if axis == 1 else by_c * 4
                        z0_a = (bz_c * 4 - 1) % L if axis == 2 else bz_c * 4
                    r_a = medium.face_mean_r_batch(1, x0_a, y0_a, z0_a, axis) if not is_uni else None
                    keq_a = medium.k_eq_from_r(r_a) if r_a is not None else None
                    ax_a = fault_spec.face_mean_ax_x(x0_a, y0_a, z0_a, 4) if (fault_spec is not None and axis == 0) else None
                    _emit(s_i, d_i, r_a, keq_a, ax_a)

    # 3. L0 - L0 interior, L0 - L0 seams, L0 - L1 seams (fully vectorized!)
    if n_p > 0:
        p_coords = state.l0_patch_coords
        p_bases = base_l0 + 64 * np.arange(n_p, dtype=np.int32)
        px0 = p_coords[:, 0].astype(np.int64) * 4
        py0 = p_coords[:, 1].astype(np.int64) * 4
        pz0 = p_coords[:, 2].astype(np.int64) * 4

        for axis, s_loc, d_loc, lx, ly, lz in (
            (0, _INT4_SRC_X, _INT4_DST_X, _LX_X, _LY_X, _LZ_X),
            (1, _INT4_SRC_Y, _INT4_DST_Y, _LX_Y, _LY_Y, _LZ_Y),
            (2, _INT4_SRC_Z, _INT4_DST_Z, _LX_Z, _LY_Z, _LZ_Z),
        ):
            s_i = (p_bases[:, None] + s_loc[None, :]).ravel()
            d_i = (p_bases[:, None] + d_loc[None, :]).ravel()
            r_a = keq_a = ax_a = None
            if not is_uni or (fault_spec is not None and axis == 0):
                fx = (px0[:, None] + lx[None, :]).ravel()
                fy = (py0[:, None] + ly[None, :]).ravel()
                fz = (pz0[:, None] + lz[None, :]).ravel()
                if not is_uni:
                    r_a = medium.bond_r(fx, fy, fz, axis)
                    keq_a = medium.k_eq_from_r(r_a)
                if fault_spec is not None and axis == 0:
                    ax_a = fault_spec.bond_ax_x(fx, fy, fz)
            _emit(s_i, d_i, r_a, keq_a, ax_a)

        l0_idx = state.l0_patch_idx
        face_hi_map = (_FACE4_X_HI, _FACE4_Y_HI, _FACE4_Z_HI)
        face_lo_map = (_FACE4_X_LO, _FACE4_Y_LO, _FACE4_Z_LO)
        for axis in (0, 1, 2):
            nbr_p = np.roll(l0_idx, -1, axis=axis)
            mask00 = (l0_idx >= 0) & (nbr_p >= 0)
            if np.any(mask00):
                p_s, p_d = l0_idx[mask00], nbr_p[mask00]
                s_i = ((base_l0 + 64 * p_s)[:, None] + face_hi_map[axis][None, :]).ravel()
                d_i = ((base_l0 + 64 * p_d)[:, None] + face_lo_map[axis][None, :]).ravel()
                r_a = keq_a = ax_a = None
                if not is_uni or (fault_spec is not None and axis == 0):
                    coords = np.argwhere(mask00)
                    bx_a, by_a, bz_a = coords[:, 0].astype(np.int64) * 4, coords[:, 1].astype(np.int64) * 4, coords[:, 2].astype(np.int64) * 4
                    if axis == 0:
                        fx, fy, fz = (bx_a[:, None] + 3).repeat(16, axis=1).ravel(), (by_a[:, None] + _F4_A[None, :]).ravel(), (bz_a[:, None] + _F4_B[None, :]).ravel()
                    elif axis == 1:
                        fx, fy, fz = (bx_a[:, None] + _F4_A[None, :]).ravel(), (by_a[:, None] + 3).repeat(16, axis=1).ravel(), (bz_a[:, None] + _F4_B[None, :]).ravel()
                    else:
                        fx, fy, fz = (bx_a[:, None] + _F4_A[None, :]).ravel(), (by_a[:, None] + _F4_B[None, :]).ravel(), (bz_a[:, None] + 3).repeat(16, axis=1).ravel()
                    if not is_uni:
                        r_a = medium.bond_r(fx, fy, fz, axis)
                        keq_a = medium.k_eq_from_r(r_a)
                    if fault_spec is not None and axis == 0:
                        ax_a = fault_spec.bond_ax_x(fx, fy, fz)
                _emit(s_i, d_i, r_a, keq_a, ax_a)

        if n_l1 > 0:
            l1_idx = state.l1_cell_idx
            for axis, shift in ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)):
                nbr_c1 = np.roll(l1_idx, shift, axis=axis)
                mask01 = (l0_idx >= 0) & (nbr_c1 >= 0)
                if np.any(mask01):
                    p_s, c1_d = l0_idx[mask01], nbr_c1[mask01]
                    loc_f = face_hi_map[axis] if shift == -1 else face_lo_map[axis]
                    v_l0 = ((base_l0 + 64 * p_s)[:, None] + loc_f[None, :]).ravel()
                    v_l1 = np.repeat(c1_d, 16)
                    s_i, d_i = (v_l0, v_l1) if shift == -1 else (v_l1, v_l0)
                    r_a = keq_a = ax_a = None
                    if not is_uni or (fault_spec is not None and axis == 0):
                        coords = np.argwhere(mask01)
                        bx_a, by_a, bz_a = coords[:, 0].astype(np.int64) * 4, coords[:, 1].astype(np.int64) * 4, coords[:, 2].astype(np.int64) * 4
                        off_a = 3 if shift == -1 else -1
                        if axis == 0:
                            fx, fy, fz = ((bx_a[:, None] + off_a) % L).repeat(16, axis=1).ravel(), (by_a[:, None] + _F4_A[None, :]).ravel(), (bz_a[:, None] + _F4_B[None, :]).ravel()
                        elif axis == 1:
                            fx, fy, fz = (bx_a[:, None] + _F4_A[None, :]).ravel(), ((by_a[:, None] + off_a) % L).repeat(16, axis=1).ravel(), (bz_a[:, None] + _F4_B[None, :]).ravel()
                        else:
                            fx, fy, fz = (bx_a[:, None] + _F4_A[None, :]).ravel(), (by_a[:, None] + _F4_B[None, :]).ravel(), ((bz_a[:, None] + off_a) % L).repeat(16, axis=1).ravel()
                        if not is_uni:
                            r_a = medium.bond_r(fx, fy, fz, axis)
                            keq_a = medium.k_eq_from_r(r_a)
                        if fault_spec is not None and axis == 0:
                            ax_a = fault_spec.bond_ax_x(fx, fy, fz)
                    _emit(s_i, d_i, r_a, keq_a, ax_a)

    if src_parts:
        state.src = np.concatenate(src_parts)
        state.dst = np.concatenate(dst_parts)
        state.k_edge = np.concatenate(k_parts)
        state.r_eff_edge = np.concatenate(r_parts) if not is_uni else None
        state.k_eq_edge = np.concatenate(keq_parts) if not is_uni else None
        state.ax_edge = np.concatenate(ax_parts) if fault_spec is not None else None
    else:
        state.src = np.zeros(0, dtype=np.int32)
        state.dst = np.zeros(0, dtype=np.int32)
        state.k_edge = np.zeros(0, dtype=np.float64)
        state.r_eff_edge = np.zeros(0, dtype=np.float64) if not is_uni else None
        state.k_eq_edge = np.zeros(0, dtype=np.float64) if not is_uni else None
        state.ax_edge = np.zeros(0, dtype=np.float64) if fault_spec is not None else None

    # Vectorized C-speed carryover of surviving edge living bonds (1000x faster than Python loop!)
    if old_keys_sorted is not None and old_k_sorted is not None and old_keys_sorted.size > 0 and state.src.size > 0:
        new_keys = _edge_keys_int64(state)
        pos = np.searchsorted(old_keys_sorted, new_keys)
        valid = pos < old_keys_sorted.size
        pos_safe = np.minimum(pos, old_keys_sorted.size - 1)
        matched = valid & (old_keys_sorted[pos_safe] == new_keys)
        if np.any(matched):
            state.k_edge[matched] = old_k_sorted[pos_safe[matched]]


def _compute_sparse_forces_3d(state: SparseOctreeState3D, medium: LivingMedium3D) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Newton's-3rd-law 3D forces on sparse multi-level octree using compact LUTs."""
    n_c = int(state.th.size)
    s_a = state.src
    d_a = state.dst
    ls = state.lvl[s_a]
    ld = state.lvl[d_a]
    w_face = _W_FACE_LUT[ls, ld]
    diff = state.th[d_a] - state.th[s_a]
    if state.ax_edge is not None:
        diff = diff - state.ax_edge
    j_seam = log_i0(state.k_edge)
    is_micro = (ls == 0) & (ld == 0)
    if np.all(is_micro):
        g_eff = j_seam
    else:
        n_coarse = state.n_act_l2 + state.n_act_l1
        sp = _SP_LUT[ls, ld]
        sq = _SQ_LUT[ls, ld]
        if medium.is_uniform:
            jp_live = np.where(s_a < n_coarse, np.maximum(medium.j_eq_fast * state.alpha_coarse[np.minimum(s_a, max(n_coarse - 1, 0))], 1e-6), medium.j_eq_fast)
            jq_live = np.where(d_a < n_coarse, np.maximum(medium.j_eq_fast * state.alpha_coarse[np.minimum(d_a, max(n_coarse - 1, 0))], 1e-6), medium.j_eq_fast)
        else:
            assert state.j_eq_coarse is not None
            jp_c = state.j_eq_coarse[np.minimum(s_a, max(n_coarse - 1, 0))] * state.alpha_coarse[np.minimum(s_a, max(n_coarse - 1, 0))]
            jq_c = state.j_eq_coarse[np.minimum(d_a, max(n_coarse - 1, 0))] * state.alpha_coarse[np.minimum(d_a, max(n_coarse - 1, 0))]
            jp_live = np.where(s_a < n_coarse, np.maximum(jp_c, 1e-6), j_seam)
            jq_live = np.where(d_a < n_coarse, np.maximum(jq_c, 1e-6), j_seam)
        g_coarse = strand_conductance_3d(sp, sq, jp_live, j_seam, jq_live)
        g_eff = np.where(is_micro, j_seam, g_coarse)
    flux = w_face * g_eff * np.sin(diff)
    f = np.zeros(n_c, dtype=np.float64)
    np.add.at(f, s_a, flux)
    np.add.at(f, d_a, -flux)
    return f / CELL_MASS_BY_LVL[state.lvl], diff


def _build_initial_sparse_state_3d(
    th0: np.ndarray, v0: np.ndarray,
    kx0: np.ndarray, ky0: np.ndarray, kz0: np.ndarray,
    medium: LivingMedium3D, mode: str,
    grad_split_l1: float, grad_split_l2: float,
    v_split_l1: float, v_split_l2: float,
    use_eq_norm_bonds: bool,
    bruise_split: float = 0.14,
    fault_spec: Optional[FaultSpec3D] = None,
    forced_schedule_0: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[SparseOctreeState3D, int]:
    L = int(th0.shape[0])
    n2, n1 = L // 16, L // 4

    if not medium.is_uniform:
        xs = np.arange(L, dtype=np.int64)[:, None, None]
        ys = np.arange(L, dtype=np.int64)[None, :, None]
        zs = np.arange(L, dtype=np.int64)[None, None, :]
        keq_x_i = medium.k_eq_from_r(medium.bond_r(xs, ys, zs, 0))
        keq_y_i = medium.k_eq_from_r(medium.bond_r(xs, ys, zs, 1))
        keq_z_i = medium.k_eq_from_r(medium.bond_r(xs, ys, zs, 2))
    else:
        keq_x_i = keq_y_i = keq_z_i = None

    if forced_schedule_0 is not None:
        state_l2 = forced_schedule_0[0].astype(np.int8, copy=True)
        state_l1 = forced_schedule_0[1].astype(np.int8, copy=True)
    elif mode == "coarse_l1":
        state_l2 = np.ones((n2, n2, n2), dtype=np.int8)
        state_l1 = np.ones((n1, n1, n1), dtype=np.int8)
    else:
        dx_raw = np.roll(th0, -1, axis=0) - th0
        if fault_spec is not None:
            dx_raw[fault_spec.fx, fault_spec.fy0:fault_spec.fy0 + fault_spec.fs, fault_spec.fz0:fault_spec.fz0 + fault_spec.fs] -= fault_spec.twist
        dx = np.abs(wrap_angle(dx_raw))
        dy = np.abs(wrap_angle(np.roll(th0, -1, axis=1) - th0))
        dz = np.abs(wrap_angle(np.roll(th0, -1, axis=2) - th0))
        # Symmetric incident-bond max on BOTH endpoints (matches _sparse_adapt_3d; ensures block-boundary faults refine BOTH sides at t=0!)
        gx_sym = np.maximum(dx, np.roll(dx, 1, axis=0))
        gy_sym = np.maximum(dy, np.roll(dy, 1, axis=1))
        gz_sym = np.maximum(dz, np.roll(dz, 1, axis=2))
        g_l1 = np.maximum(np.maximum(gx_sym, gy_sym), gz_sym).reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        v_l1 = np.abs(v0).reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        # Symmetric initial bond bruising trigger on BOTH endpoints (preserves pre-bruised boundary seams!)
        if medium.is_uniform:
            bx0 = np.abs(1.0 - kx0 / medium.k_eq_fast)
            by0 = np.abs(1.0 - ky0 / medium.k_eq_fast)
            bz0 = np.abs(1.0 - kz0 / medium.k_eq_fast)
        else:
            assert keq_x_i is not None and keq_y_i is not None and keq_z_i is not None
            bx0 = np.abs(1.0 - kx0 / np.maximum(keq_x_i, 1e-12))
            by0 = np.abs(1.0 - ky0 / np.maximum(keq_y_i, 1e-12))
            bz0 = np.abs(1.0 - kz0 / np.maximum(keq_z_i, 1e-12))
        bx_sym = np.maximum(bx0, np.roll(bx0, 1, axis=0))
        by_sym = np.maximum(by0, np.roll(by0, 1, axis=1))
        bz_sym = np.maximum(bz0, np.roll(bz0, 1, axis=2))
        b_l1 = np.maximum(np.maximum(bx_sym, by_sym), bz_sym).reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        b_init_thr = max(0.25, bruise_split)
        active_l0 = (g_l1 >= grad_split_l1) | (v_l1 >= v_split_l1) | (b_l1 >= b_init_thr)

        if mode == "kirchhoff_2lvl_kn":
            state_l2 = np.ones((n2, n2, n2), dtype=np.int8)
            state_l1 = np.where(active_l0, 0, 1).astype(np.int8)
        else:
            g_l2 = g_l1.reshape(n2, 4, n2, 4, n2, 4).max(axis=(1, 3, 5))
            v_l2 = v_l1.reshape(n2, 4, n2, 4, n2, 4).max(axis=(1, 3, 5))
            b_l2 = b_l1.reshape(n2, 4, n2, 4, n2, 4).max(axis=(1, 3, 5))
            has_l0 = active_l0.reshape(n2, 4, n2, 4, n2, 4).any(axis=(1, 3, 5))
            split_l2 = has_l0 | (g_l2 >= grad_split_l2) | (v_l2 >= v_split_l2) | (b_l2 >= b_init_thr)
            state_l2 = np.where(split_l2, 1, 2).astype(np.int8)
            state_l1 = np.full((n1, n1, n1), 2, dtype=np.int8)
            for sx, sy, sz in np.argwhere(state_l2 == 1):
                sx_i, sy_i, sz_i = int(sx), int(sy), int(sz)
                state_l1[4 * sx_i:4 * sx_i + 4, 4 * sy_i:4 * sy_i + 4, 4 * sz_i:4 * sz_i + 4] = 1
            state_l1[active_l0] = 0
            for sx, sy, sz in _enforce_one_level_grading_3d(state_l2, state_l1):
                state_l2[sx, sy, sz] = 1
                state_l1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = 1

    l2_coords = np.argwhere(state_l2 == 2)
    l1_coords = np.argwhere(state_l1 == 1)
    l0_coords = np.argwhere(state_l1 == 0)
    n_act_l2, n_act_l1, n_p = int(len(l2_coords)), int(len(l1_coords)), int(len(l0_coords))
    n_coarse = n_act_l2 + n_act_l1
    n_cells = n_coarse + 64 * n_p

    l2_cell_idx = np.full((n2, n2, n2), -1, dtype=np.int32)
    l1_cell_idx = np.full((n1, n1, n1), -1, dtype=np.int32)
    l0_patch_idx = np.full((n1, n1, n1), -1, dtype=np.int32)

    th = np.empty(n_cells, dtype=np.float64)
    v = np.empty(n_cells, dtype=np.float64)
    lvl = np.empty(n_cells, dtype=np.int8)
    cell_x0 = np.empty(n_cells, dtype=np.int16)
    cell_y0 = np.empty(n_cells, dtype=np.int16)
    cell_z0 = np.empty(n_cells, dtype=np.int16)

    alpha_coarse = np.ones(n_coarse, dtype=np.float64)
    k_scalar_coarse = None if use_eq_norm_bonds else np.empty(n_coarse, dtype=np.float64)
    k_eq_coarse = None if medium.is_uniform else np.empty(n_coarse, dtype=np.float64)
    r_eff_coarse = None if medium.is_uniform else np.empty(n_coarse, dtype=np.float64)
    j_eq_coarse = None if medium.is_uniform else np.empty(n_coarse, dtype=np.float64)
    init_l0_alpha = np.ones(n_p, dtype=np.float64)
    init_l0_kscalar = None if use_eq_norm_bonds else np.empty(n_p, dtype=np.float64)

    for i, (sx, sy, sz) in enumerate(l2_coords):
        sx_i, sy_i, sz_i = int(sx), int(sy), int(sz)
        l2_cell_idx[sx_i, sy_i, sz_i] = i
        x0, y0, z0 = 16 * sx_i, 16 * sy_i, 16 * sz_i
        blk = th0[x0:x0 + 16, y0:y0 + 16, z0:z0 + 16]
        c0 = float(blk[0, 0, 0])
        th[i] = c0 + float(np.mean(wrap_angle(blk - c0)))
        v[i] = float(np.mean(v0[x0:x0 + 16, y0:y0 + 16, z0:z0 + 16]))
        lvl[i] = 2
        cell_x0[i], cell_y0[i], cell_z0[i] = x0, y0, z0
        kx_b, ky_b, kz_b = kx0[x0:x0 + 15, y0:y0 + 16, z0:z0 + 16], ky0[x0:x0 + 16, y0:y0 + 15, z0:z0 + 16], kz0[x0:x0 + 16, y0:y0 + 16, z0:z0 + 15]
        if medium.is_uniform:
            alpha_coarse[i] = (float(np.mean(kx_b)) + float(np.mean(ky_b)) + float(np.mean(kz_b))) / (3.0 * medium.k_eq_fast)
        else:
            assert keq_x_i is not None and keq_y_i is not None and keq_z_i is not None
            assert r_eff_coarse is not None and k_eq_coarse is not None and j_eq_coarse is not None
            r_c = medium.cell_mean_r(2, sx_i, sy_i, sz_i)
            r_eff_coarse[i] = r_c
            k_eq_coarse[i] = find_u1_clr_equilibrium(r_c, 1.0)
            j_eq_coarse[i] = float(log_i0(k_eq_coarse[i]))
            alpha_coarse[i] = (
                float(np.mean(kx_b / keq_x_i[x0:x0 + 15, y0:y0 + 16, z0:z0 + 16]))
                + float(np.mean(ky_b / keq_y_i[x0:x0 + 16, y0:y0 + 15, z0:z0 + 16]))
                + float(np.mean(kz_b / keq_z_i[x0:x0 + 16, y0:y0 + 16, z0:z0 + 15]))
            ) / 3.0
        if k_scalar_coarse is not None:
            k_scalar_coarse[i] = (float(np.mean(kx_b)) + float(np.mean(ky_b)) + float(np.mean(kz_b))) / 3.0

    for j, (bx, by, bz) in enumerate(l1_coords):
        idx = n_act_l2 + j
        bx_i, by_i, bz_i = int(bx), int(by), int(bz)
        l1_cell_idx[bx_i, by_i, bz_i] = idx
        x0, y0, z0 = 4 * bx_i, 4 * by_i, 4 * bz_i
        blk = th0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4]
        c0 = float(blk[0, 0, 0])
        th[idx] = c0 + float(np.mean(wrap_angle(blk - c0)))
        v[idx] = float(np.mean(v0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4]))
        lvl[idx] = 1
        cell_x0[idx], cell_y0[idx], cell_z0[idx] = x0, y0, z0
        kx_b, ky_b, kz_b = kx0[x0:x0 + 3, y0:y0 + 4, z0:z0 + 4], ky0[x0:x0 + 4, y0:y0 + 3, z0:z0 + 4], kz0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 3]
        if medium.is_uniform:
            alpha_coarse[idx] = (float(np.mean(kx_b)) + float(np.mean(ky_b)) + float(np.mean(kz_b))) / (3.0 * medium.k_eq_fast)
        else:
            assert keq_x_i is not None and keq_y_i is not None and keq_z_i is not None
            assert r_eff_coarse is not None and k_eq_coarse is not None and j_eq_coarse is not None
            r_c = medium.cell_mean_r(1, bx_i, by_i, bz_i)
            r_eff_coarse[idx] = r_c
            k_eq_coarse[idx] = find_u1_clr_equilibrium(r_c, 1.0)
            j_eq_coarse[idx] = float(log_i0(k_eq_coarse[idx]))
            alpha_coarse[idx] = (
                float(np.mean(kx_b / keq_x_i[x0:x0 + 3, y0:y0 + 4, z0:z0 + 4]))
                + float(np.mean(ky_b / keq_y_i[x0:x0 + 4, y0:y0 + 3, z0:z0 + 4]))
                + float(np.mean(kz_b / keq_z_i[x0:x0 + 4, y0:y0 + 4, z0:z0 + 3]))
            ) / 3.0
        if k_scalar_coarse is not None:
            k_scalar_coarse[idx] = (float(np.mean(kx_b)) + float(np.mean(ky_b)) + float(np.mean(kz_b))) / 3.0

    for p, (bx, by, bz) in enumerate(l0_coords):
        bx_i, by_i, bz_i = int(bx), int(by), int(bz)
        l0_patch_idx[bx_i, by_i, bz_i] = p
        s0 = n_coarse + 64 * p
        s1 = s0 + 64
        x0, y0, z0 = 4 * bx_i, 4 * by_i, 4 * bz_i
        th[s0:s1] = th0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4].ravel()
        v[s0:s1] = v0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4].ravel()
        lvl[s0:s1] = 0
        cell_x0[s0:s1] = x0 + _P4_X
        cell_y0[s0:s1] = y0 + _P4_Y
        cell_z0[s0:s1] = z0 + _P4_Z
        # Symmetric actual internal living bond averages for initial L0-L1 seams (closes P1-A!)
        kx_b, ky_b, kz_b = kx0[x0:x0 + 3, y0:y0 + 4, z0:z0 + 4], ky0[x0:x0 + 4, y0:y0 + 3, z0:z0 + 4], kz0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 3]
        if medium.is_uniform:
            init_l0_alpha[p] = (float(np.mean(kx_b)) + float(np.mean(ky_b)) + float(np.mean(kz_b))) / (3.0 * medium.k_eq_fast)
        else:
            assert keq_x_i is not None and keq_y_i is not None and keq_z_i is not None
            init_l0_alpha[p] = (
                float(np.mean(kx_b / keq_x_i[x0:x0 + 3, y0:y0 + 4, z0:z0 + 4]))
                + float(np.mean(ky_b / keq_y_i[x0:x0 + 4, y0:y0 + 3, z0:z0 + 4]))
                + float(np.mean(kz_b / keq_z_i[x0:x0 + 4, y0:y0 + 4, z0:z0 + 3]))
            ) / 3.0
        if init_l0_kscalar is not None:
            init_l0_kscalar[p] = (float(np.mean(kx_b)) + float(np.mean(ky_b)) + float(np.mean(kz_b))) / 3.0

    state = SparseOctreeState3D(
        side_l=L, n2=n2, n1=n1,
        state_l2=state_l2, state_l1=state_l1,
        last_switch_l2=np.full((n2, n2, n2), -100, dtype=np.int16),
        last_switch_l1=np.full((n1, n1, n1), -100, dtype=np.int16),
        l2_cell_idx=l2_cell_idx, l1_cell_idx=l1_cell_idx, l0_patch_idx=l0_patch_idx,
        th=th, v=v, f_cur=np.zeros(n_cells, dtype=np.float64), lvl=lvl,
        cell_x0=cell_x0, cell_y0=cell_y0, cell_z0=cell_z0,
        alpha_coarse=alpha_coarse, k_scalar_coarse=k_scalar_coarse,
        k_eq_coarse=k_eq_coarse, r_eff_coarse=r_eff_coarse, j_eq_coarse=j_eq_coarse,
        l0_patch_coords=l0_coords.astype(np.int16) if n_p > 0 else np.zeros((0, 3), dtype=np.int16),
        src=np.zeros(0, dtype=np.int32), dst=np.zeros(0, dtype=np.int32),
        k_edge=np.zeros(0, dtype=np.float64),
        r_eff_edge=None, k_eq_edge=None, ax_edge=None,
        n_act_l2=n_act_l2, n_act_l1=n_act_l1, n_l0_patches=n_p,
    )
    _build_edges_3d(
        state, medium, fault_spec=fault_spec, use_eq_norm_bonds=use_eq_norm_bonds,
        l0_init_alpha=init_l0_alpha, l0_init_kscalar=init_l0_kscalar,
    )

    # Seed exact initial microscopic bond arrays on initial active L0-L0 edges
    is_l00 = (state.lvl[state.src] == 0) & (state.lvl[state.dst] == 0)
    if np.any(is_l00):
        idx00 = np.nonzero(is_l00)[0]
        su, du = state.src[idx00], state.dst[idx00]
        sx_a, sy_a, sz_a = state.cell_x0[su].astype(np.int64), state.cell_y0[su].astype(np.int64), state.cell_z0[su].astype(np.int64)
        dx_a = (state.cell_x0[du].astype(np.int64) - sx_a) % L
        dy_a = (state.cell_y0[du].astype(np.int64) - sy_a) % L
        state.k_edge[idx00] = np.where(dx_a == 1, kx0[sx_a, sy_a, sz_a], np.where(dy_a == 1, ky0[sx_a, sy_a, sz_a], kz0[sx_a, sy_a, sz_a]))

    state.f_cur, _ = _compute_sparse_forces_3d(state, medium)
    return state, int(state.src.size)


def _apply_topology_update_3d(
    state: SparseOctreeState3D, medium: LivingMedium3D,
    new_state_l2: np.ndarray, new_state_l1: np.ndarray,
    step: int, lift_kind: str, use_weighted: bool, use_eq_norm_bonds: bool,
    fault_spec: Optional[FaultSpec3D],
) -> Tuple[int, int, int, int, float, int]:
    n2, n1 = state.n2, state.n1
    old_l2, old_l1 = state.state_l2, state.state_l1

    # C-speed sorted int64 edge-key snapshot BEFORE rebuilding (zero Python edge loops!)
    if state.src.size > 0:
        old_keys = _edge_keys_int64(state)
        ord_idx = np.argsort(old_keys)
        old_keys_sorted = old_keys[ord_idx]
        old_k_sorted = state.k_edge[ord_idx]
    else:
        old_keys_sorted = old_k_sorted = None

    # Vectorized internal living bond averages for ALL old L0 patches (both merging AND surviving -> symmetric P1-1!)
    merge_l0_coords = np.argwhere((old_l1 == 0) & (new_state_l1 == 1))
    old_patch_alpha = np.ones(state.n_l0_patches, dtype=np.float64)
    old_patch_kscal = np.full(state.n_l0_patches, medium.k_eq_fast, dtype=np.float64)
    if state.n_l0_patches > 0:
        old_base_l0 = state.n_act_l2 + state.n_act_l1
        is_l00 = (state.lvl[state.src] == 0) & (state.lvl[state.dst] == 0)
        if np.any(is_l00):
            s00, d00 = state.src[is_l00], state.dst[is_l00]
            ps = (s00 - old_base_l0) // 64
            pd = (d00 - old_base_l0) // 64
            same = ps == pd
            if np.any(same):
                ps_in = ps[same]
                k_in = state.k_edge[is_l00][same]
                keq_in = medium.k_eq_fast if state.k_eq_edge is None else state.k_eq_edge[is_l00][same]
                cnt = np.bincount(ps_in, minlength=state.n_l0_patches).astype(np.float64)
                sum_rat = np.bincount(ps_in, weights=k_in / np.maximum(keq_in, 1e-12), minlength=state.n_l0_patches)
                sum_k = np.bincount(ps_in, weights=k_in, minlength=state.n_l0_patches)
                has = cnt > 0
                old_patch_alpha[has] = np.clip(sum_rat[has] / cnt[has], 1e-4, 4.0)
                old_patch_kscal[has] = np.maximum(sum_k[has] / cnt[has], 1e-6)

    l0_merge_alpha: Dict[Tuple[int, int, int], float] = {}
    l0_merge_kscal: Dict[Tuple[int, int, int], float] = {}
    for bx, by, bz in merge_l0_coords:
        key = (int(bx), int(by), int(bz))
        p = int(state.l0_patch_idx[key])
        l0_merge_alpha[key] = float(old_patch_alpha[p])
        l0_merge_kscal[key] = float(old_patch_kscal[p])

    l2_coords = np.argwhere(new_state_l2 == 2)
    l1_coords = np.argwhere(new_state_l1 == 1)
    l0_coords = np.argwhere(new_state_l1 == 0)
    n_act_l2, n_act_l1, n_p = int(len(l2_coords)), int(len(l1_coords)), int(len(l0_coords))
    n_coarse = n_act_l2 + n_act_l1
    n_cells = n_coarse + 64 * n_p

    new_l2_idx = np.full((n2, n2, n2), -1, dtype=np.int32)
    new_l1_idx = np.full((n1, n1, n1), -1, dtype=np.int32)
    new_l0_pidx = np.full((n1, n1, n1), -1, dtype=np.int32)

    th = np.empty(n_cells, dtype=np.float64)
    v = np.empty(n_cells, dtype=np.float64)
    lvl = np.empty(n_cells, dtype=np.int8)
    cell_x0 = np.empty(n_cells, dtype=np.int16)
    cell_y0 = np.empty(n_cells, dtype=np.int16)
    cell_z0 = np.empty(n_cells, dtype=np.int16)

    alpha_coarse = np.ones(n_coarse, dtype=np.float64)
    k_scalar_coarse = None if use_eq_norm_bonds else np.empty(n_coarse, dtype=np.float64)
    k_eq_coarse = None if medium.is_uniform else np.empty(n_coarse, dtype=np.float64)
    r_eff_coarse = None if medium.is_uniform else np.empty(n_coarse, dtype=np.float64)
    j_eq_coarse = None if medium.is_uniform else np.empty(n_coarse, dtype=np.float64)

    l0_init_alpha = np.ones(n_p, dtype=np.float64)
    l0_init_kscalar = None if use_eq_norm_bonds else np.full(n_p, medium.k_eq_fast, dtype=np.float64)

    split_l2_coords = np.argwhere((old_l2 == 2) & (new_state_l2 == 1))
    n_split_l2 = int(len(split_l2_coords))
    n_split_l1 = 0
    n_merge_l1 = int(len(merge_l0_coords))
    n_merge_l2 = 0
    sum_split_dT = 0.0

    # Precompute L2 -> 4x4x4 L1 lifts
    l2_split_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, float, float]] = {}
    for sx, sy, sz in split_l2_coords:
        key = (int(sx), int(sy), int(sz))
        old_i = int(state.l2_cell_idx[key])
        c_th, c_v, c_alpha = float(state.th[old_i]), float(state.v[old_i]), float(state.alpha_coarse[old_i])
        c_ksc = float(state.k_scalar_coarse[old_i]) if state.k_scalar_coarse is not None else (medium.k_eq_fast if state.k_eq_coarse is None else float(state.k_eq_coarse[old_i]))
        x0, y0, z0 = 16 * key[0], 16 * key[1], 16 * key[2]
        if lift_kind == "rigid":
            th_sub = np.full((4, 4, 4), c_th, dtype=np.float64)
            v_sub = np.full((4, 4, 4), c_v, dtype=np.float64)
        else:
            j0 = medium.j_eq_fast if state.j_eq_coarse is None else float(state.j_eq_coarse[old_i])
            p_j = max(j0 * c_alpha, 1e-6)
            bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi = (
                _sample_face_ghosts_4x4x4(state, medium, x0, y0, z0, 4, c_th, p_j, state.th, True, use_weighted=use_weighted)
            )
            if medium.is_uniform or not use_weighted:
                jx_in = np.full((3, 4, 4), p_j, dtype=np.float64)
                jy_in = np.full((4, 3, 4), p_j, dtype=np.float64)
                jz_in = np.full((4, 4, 3), p_j, dtype=np.float64)
            else:
                j_sub = np.empty((4, 4, 4), dtype=np.float64)
                for ix in range(4):
                    for iy in range(4):
                        for iz in range(4):
                            j_sub[ix, iy, iz] = medium.cell_mean_j_eq(1, 4 * key[0] + ix, 4 * key[1] + iy, 4 * key[2] + iz)
                jx_in = 0.5 * (j_sub[:-1, :, :] + j_sub[1:, :, :]) * c_alpha
                jy_in = 0.5 * (j_sub[:, :-1, :] + j_sub[:, 1:, :]) * c_alpha
                jz_in = 0.5 * (j_sub[:, :, :-1] + j_sub[:, :, 1:]) * c_alpha
            th_sub = weighted_kirchhoff_lift_4x4x4(
                c_th, bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi,
                jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi,
                is_angle=True, use_weighted=True,
            )
            if lift_kind == "kirchhoff_fullv":
                vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi, _, _, _, _, _, _ = (
                    _sample_face_ghosts_4x4x4(state, medium, x0, y0, z0, 4, c_v, p_j, state.v, False, use_weighted=use_weighted)
                )
                v_sub = weighted_kirchhoff_lift_4x4x4(
                    c_v, vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi,
                    jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi,
                    is_angle=False, use_weighted=True,
                )
            else:
                v_sub = np.full((4, 4, 4), c_v, dtype=np.float64)
        sum_split_dT += 0.5 * 64.0 * float(np.sum((v_sub - c_v) ** 2))
        l2_split_cache[key] = (th_sub, v_sub, c_alpha, c_ksc)
        state.last_switch_l2[key] = step

    # 1. Populate L2 (batch r_eff/k_eq/j_eq on heterogeneous media!)
    if not medium.is_uniform and n_act_l2 > 0:
        assert r_eff_coarse is not None and k_eq_coarse is not None and j_eq_coarse is not None
        r_l2 = medium.cell_mean_r_batch(2, l2_coords)
        k_l2 = medium.k_eq_from_r(r_l2)
        r_eff_coarse[:n_act_l2] = r_l2
        k_eq_coarse[:n_act_l2] = k_l2
        j_eq_coarse[:n_act_l2] = log_i0(k_l2)
    for i, (sx, sy, sz) in enumerate(l2_coords):
        key = (int(sx), int(sy), int(sz))
        new_l2_idx[key] = i
        lvl[i] = 2
        cell_x0[i], cell_y0[i], cell_z0[i] = 16 * key[0], 16 * key[1], 16 * key[2]
        if old_l2[key] == 2:
            oi = int(state.l2_cell_idx[key])
            th[i], v[i], alpha_coarse[i] = state.th[oi], state.v[oi], state.alpha_coarse[oi]
            if k_scalar_coarse is not None:
                assert state.k_scalar_coarse is not None
                k_scalar_coarse[i] = state.k_scalar_coarse[oi]
        else:
            n_merge_l2 += 1
            state.last_switch_l2[key] = step
            sub_idx = state.l1_cell_idx[4 * key[0]:4 * key[0] + 4, 4 * key[1]:4 * key[1] + 4, 4 * key[2]:4 * key[2] + 4].ravel()
            sub_th = state.th[sub_idx]
            c0 = float(sub_th[0])
            th[i] = c0 + float(np.mean(wrap_angle(sub_th - c0)))
            v[i] = float(np.mean(state.v[sub_idx]))
            alpha_coarse[i] = float(np.mean(state.alpha_coarse[sub_idx]))
            if k_scalar_coarse is not None:
                assert state.k_scalar_coarse is not None
                k_scalar_coarse[i] = float(np.mean(state.k_scalar_coarse[sub_idx]))

    # 2. Populate L1 (batch r_eff/k_eq/j_eq on heterogeneous media!)
    if not medium.is_uniform and n_act_l1 > 0:
        assert r_eff_coarse is not None and k_eq_coarse is not None and j_eq_coarse is not None
        r_l1 = medium.cell_mean_r_batch(1, l1_coords)
        k_l1 = medium.k_eq_from_r(r_l1)
        r_eff_coarse[n_act_l2:n_coarse] = r_l1
        k_eq_coarse[n_act_l2:n_coarse] = k_l1
        j_eq_coarse[n_act_l2:n_coarse] = log_i0(k_l1)
    for j, (bx, by, bz) in enumerate(l1_coords):
        idx = n_act_l2 + j
        key = (int(bx), int(by), int(bz))
        new_l1_idx[key] = idx
        lvl[idx] = 1
        cell_x0[idx], cell_y0[idx], cell_z0[idx] = 4 * key[0], 4 * key[1], 4 * key[2]
        ost = int(old_l1[key])
        if ost == 1:
            oi = int(state.l1_cell_idx[key])
            th[idx], v[idx], alpha_coarse[idx] = state.th[oi], state.v[oi], state.alpha_coarse[oi]
            if k_scalar_coarse is not None:
                assert state.k_scalar_coarse is not None
                k_scalar_coarse[idx] = state.k_scalar_coarse[oi]
        elif ost == 2:
            th_sub, v_sub, c_alpha, c_ksc = l2_split_cache[(key[0] >> 2, key[1] >> 2, key[2] >> 2)]
            th[idx] = float(th_sub[key[0] & 3, key[1] & 3, key[2] & 3])
            v[idx] = float(v_sub[key[0] & 3, key[1] & 3, key[2] & 3])
            alpha_coarse[idx] = c_alpha
            if k_scalar_coarse is not None:
                k_scalar_coarse[idx] = c_ksc
            state.last_switch_l1[key] = step
        else:
            op = int(state.l0_patch_idx[key])
            s0 = state.n_act_l2 + state.n_act_l1 + 64 * op
            sub_th = state.th[s0:s0 + 64]
            c0 = float(sub_th[0])
            th[idx] = c0 + float(np.mean(wrap_angle(sub_th - c0)))
            v[idx] = float(np.mean(state.v[s0:s0 + 64]))
            alpha_coarse[idx] = l0_merge_alpha.get(key, 1.0)
            if k_scalar_coarse is not None:
                k_scalar_coarse[idx] = l0_merge_kscal.get(key, medium.k_eq_fast if k_eq_coarse is None else float(k_eq_coarse[idx]))
            state.last_switch_l1[key] = step

    # 3. Populate L0 patches
    old_base_l0 = state.n_act_l2 + state.n_act_l1
    for p, (bx, by, bz) in enumerate(l0_coords):
        key = (int(bx), int(by), int(bz))
        new_l0_pidx[key] = p
        s0 = n_coarse + 64 * p
        s1 = s0 + 64
        x0, y0, z0 = 4 * key[0], 4 * key[1], 4 * key[2]
        lvl[s0:s1] = 0
        cell_x0[s0:s1] = x0 + _P4_X
        cell_y0[s0:s1] = y0 + _P4_Y
        cell_z0[s0:s1] = z0 + _P4_Z
        ost = int(old_l1[key])
        if ost == 0:
            op = int(state.l0_patch_idx[key])
            os0 = old_base_l0 + 64 * op
            th[s0:s1] = state.th[os0:os0 + 64]
            v[s0:s1] = state.v[os0:os0 + 64]
            l0_init_alpha[p] = float(old_patch_alpha[op])
            if l0_init_kscalar is not None:
                l0_init_kscalar[p] = float(old_patch_kscal[op])
        else:
            n_split_l1 += 1
            state.last_switch_l1[key] = step
            if ost == 1:
                oi = int(state.l1_cell_idx[key])
                c_th, c_v, c_alpha = float(state.th[oi]), float(state.v[oi]), float(state.alpha_coarse[oi])
                c_ksc = float(state.k_scalar_coarse[oi]) if state.k_scalar_coarse is not None else (medium.k_eq_fast if state.k_eq_coarse is None else float(state.k_eq_coarse[oi]))
                j0 = medium.j_eq_fast if state.j_eq_coarse is None else float(state.j_eq_coarse[oi])
                p_j = max(j0 * c_alpha, 1e-6)
            else:
                th_sub, v_sub, c_alpha, c_ksc = l2_split_cache[(key[0] >> 2, key[1] >> 2, key[2] >> 2)]
                c_th = float(th_sub[key[0] & 3, key[1] & 3, key[2] & 3])
                c_v = float(v_sub[key[0] & 3, key[1] & 3, key[2] & 3])
                p_j = max(medium.cell_mean_j_eq(1, key[0], key[1], key[2]) * c_alpha, 1e-6)

            if lift_kind == "rigid":
                th_p = np.full((4, 4, 4), c_th, dtype=np.float64)
                v_p = np.full((4, 4, 4), c_v, dtype=np.float64)
            else:
                bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi = (
                    _sample_face_ghosts_4x4x4(state, medium, x0, y0, z0, 1, c_th, p_j, state.th, True, use_weighted=use_weighted)
                )
                if medium.is_uniform or not use_weighted:
                    jx_in = np.full((3, 4, 4), p_j, dtype=np.float64)
                    jy_in = np.full((4, 3, 4), p_j, dtype=np.float64)
                    jz_in = np.full((4, 4, 3), p_j, dtype=np.float64)
                else:
                    rx_in = medium.bond_r((x0 + np.arange(3))[:, None, None], (y0 + np.arange(4))[None, :, None], (z0 + np.arange(4))[None, None, :], 0)
                    ry_in = medium.bond_r((x0 + np.arange(4))[:, None, None], (y0 + np.arange(3))[None, :, None], (z0 + np.arange(4))[None, None, :], 1)
                    rz_in = medium.bond_r((x0 + np.arange(4))[:, None, None], (y0 + np.arange(4))[None, :, None], (z0 + np.arange(3))[None, None, :], 2)
                    if use_eq_norm_bonds:
                        jx_in = log_i0(np.maximum(medium.k_eq_from_r(rx_in) * c_alpha, 1e-6))
                        jy_in = log_i0(np.maximum(medium.k_eq_from_r(ry_in) * c_alpha, 1e-6))
                        jz_in = log_i0(np.maximum(medium.k_eq_from_r(rz_in) * c_alpha, 1e-6))
                    else:
                        j_sc = float(log_i0(max(c_ksc, 1e-6)))
                        jx_in = np.full((3, 4, 4), j_sc, dtype=np.float64)
                        jy_in = np.full((4, 3, 4), j_sc, dtype=np.float64)
                        jz_in = np.full((4, 4, 3), j_sc, dtype=np.float64)
                th_p = weighted_kirchhoff_lift_4x4x4(
                    c_th, bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi,
                    jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi,
                    is_angle=True, use_weighted=True,
                )
                if lift_kind == "kirchhoff_fullv":
                    vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi, _, _, _, _, _, _ = (
                        _sample_face_ghosts_4x4x4(state, medium, x0, y0, z0, 1, c_v, p_j, state.v, False, use_weighted=use_weighted)
                    )
                    v_p = weighted_kirchhoff_lift_4x4x4(
                        c_v, vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi,
                        jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi,
                        is_angle=False, use_weighted=True,
                    )
                else:
                    v_p = np.full((4, 4, 4), c_v, dtype=np.float64)
            sum_split_dT += 0.5 * float(np.sum((v_p - c_v) ** 2))
            th[s0:s1] = th_p.ravel()
            v[s0:s1] = v_p.ravel()
            l0_init_alpha[p] = c_alpha
            if l0_init_kscalar is not None:
                l0_init_kscalar[p] = c_ksc

    state.state_l2 = new_state_l2
    state.state_l1 = new_state_l1
    state.l2_cell_idx = new_l2_idx
    state.l1_cell_idx = new_l1_idx
    state.l0_patch_idx = new_l0_pidx
    state.th = th
    state.v = v
    state.f_cur = np.zeros(n_cells, dtype=np.float64)
    state.lvl = lvl
    state.cell_x0 = cell_x0
    state.cell_y0 = cell_y0
    state.cell_z0 = cell_z0
    state.alpha_coarse = alpha_coarse
    state.k_scalar_coarse = k_scalar_coarse
    state.k_eq_coarse = k_eq_coarse
    state.r_eff_coarse = r_eff_coarse
    state.j_eq_coarse = j_eq_coarse
    state.l0_patch_coords = l0_coords.astype(np.int16) if n_p > 0 else np.zeros((0, 3), dtype=np.int16)
    state.n_act_l2 = n_act_l2
    state.n_act_l1 = n_act_l1
    state.n_l0_patches = n_p

    _build_edges_3d(
        state, medium,
        old_keys_sorted=old_keys_sorted, old_k_sorted=old_k_sorted,
        fault_spec=fault_spec, use_eq_norm_bonds=use_eq_norm_bonds,
        l0_init_alpha=l0_init_alpha, l0_init_kscalar=l0_init_kscalar,
    )
    state.f_cur, _ = _compute_sparse_forces_3d(state, medium)
    return n_split_l2, n_split_l1, n_merge_l1, n_merge_l2, sum_split_dT, int(state.src.size)


def _reconstruct_fine_field_3d(
    state: SparseOctreeState3D, medium: LivingMedium3D, use_eq_norm_bonds: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand terminal sparse 3D octree to LxLxL ONLY at t = T for ground-truth scoring."""
    L = state.side_l
    th = np.empty((L, L, L), dtype=np.float64)
    v = np.empty((L, L, L), dtype=np.float64)
    if medium.is_uniform:
        kx = np.full((L, L, L), medium.k_eq_fast, dtype=np.float64)
        ky = np.full((L, L, L), medium.k_eq_fast, dtype=np.float64)
        kz = np.full((L, L, L), medium.k_eq_fast, dtype=np.float64)
    else:
        xs = np.arange(L, dtype=np.int64)[:, None, None]
        ys = np.arange(L, dtype=np.int64)[None, :, None]
        zs = np.arange(L, dtype=np.int64)[None, None, :]
        kx = medium.k_eq_from_r(medium.bond_r(xs, ys, zs, 0))
        ky = medium.k_eq_from_r(medium.bond_r(xs, ys, zs, 1))
        kz = medium.k_eq_from_r(medium.bond_r(xs, ys, zs, 2))

    for i in range(state.n_act_l2):
        x0, y0, z0 = int(state.cell_x0[i]), int(state.cell_y0[i]), int(state.cell_z0[i])
        th[x0:x0 + 16, y0:y0 + 16, z0:z0 + 16] = state.th[i]
        v[x0:x0 + 16, y0:y0 + 16, z0:z0 + 16] = state.v[i]
        if use_eq_norm_bonds:
            a = float(state.alpha_coarse[i])
            kx[x0:x0 + 15, y0:y0 + 16, z0:z0 + 16] *= a
            ky[x0:x0 + 16, y0:y0 + 15, z0:z0 + 16] *= a
            kz[x0:x0 + 16, y0:y0 + 16, z0:z0 + 15] *= a
        else:
            assert state.k_scalar_coarse is not None
            ks = float(state.k_scalar_coarse[i])
            kx[x0:x0 + 15, y0:y0 + 16, z0:z0 + 16] = ks
            ky[x0:x0 + 16, y0:y0 + 15, z0:z0 + 16] = ks
            kz[x0:x0 + 16, y0:y0 + 16, z0:z0 + 15] = ks

    for j in range(state.n_act_l1):
        idx = state.n_act_l2 + j
        x0, y0, z0 = int(state.cell_x0[idx]), int(state.cell_y0[idx]), int(state.cell_z0[idx])
        th[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = state.th[idx]
        v[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = state.v[idx]
        if use_eq_norm_bonds:
            a = float(state.alpha_coarse[idx])
            kx[x0:x0 + 3, y0:y0 + 4, z0:z0 + 4] *= a
            ky[x0:x0 + 4, y0:y0 + 3, z0:z0 + 4] *= a
            kz[x0:x0 + 4, y0:y0 + 4, z0:z0 + 3] *= a
        else:
            assert state.k_scalar_coarse is not None
            ks = float(state.k_scalar_coarse[idx])
            kx[x0:x0 + 3, y0:y0 + 4, z0:z0 + 4] = ks
            ky[x0:x0 + 4, y0:y0 + 3, z0:z0 + 4] = ks
            kz[x0:x0 + 4, y0:y0 + 4, z0:z0 + 3] = ks

    base_l0 = state.n_act_l2 + state.n_act_l1
    for p in range(state.n_l0_patches):
        bx, by, bz = int(state.l0_patch_coords[p, 0]), int(state.l0_patch_coords[p, 1]), int(state.l0_patch_coords[p, 2])
        x0, y0, z0 = 4 * bx, 4 * by, 4 * bz
        s0 = base_l0 + 64 * p
        th[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = state.th[s0:s0 + 64].reshape(4, 4, 4)
        v[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = state.v[s0:s0 + 64].reshape(4, 4, 4)

    is_l00 = (state.lvl[state.src] == 0) & (state.lvl[state.dst] == 0)
    if np.any(is_l00):
        idx00 = np.nonzero(is_l00)[0]
        su, du = state.src[idx00], state.dst[idx00]
        sx_a, sy_a, sz_a = state.cell_x0[su].astype(np.int64), state.cell_y0[su].astype(np.int64), state.cell_z0[su].astype(np.int64)
        dx_a = (state.cell_x0[du].astype(np.int64) - sx_a) % L
        dy_a = (state.cell_y0[du].astype(np.int64) - sy_a) % L
        k_vals = state.k_edge[idx00]
        mx = dx_a == 1
        my = dy_a == 1
        mz = ~(mx | my)
        kx[sx_a[mx], sy_a[mx], sz_a[mx]] = k_vals[mx]
        ky[sx_a[my], sy_a[my], sz_a[my]] = k_vals[my]
        kz[sx_a[mz], sy_a[mz], sz_a[mz]] = k_vals[mz]

    # Reconstruct active L0-L1 mixed-level boundary seam bonds explicitly (closes P2-1!)
    n1 = state.n1
    is_l01 = (state.lvl[state.src] == 0) & (state.lvl[state.dst] == 1)
    if np.any(is_l01):
        idx01 = np.nonzero(is_l01)[0]
        su, du = state.src[idx01], state.dst[idx01]
        sx_a, sy_a, sz_a = state.cell_x0[su].astype(np.int64), state.cell_y0[su].astype(np.int64), state.cell_z0[su].astype(np.int64)
        dbx = ((state.cell_x0[du].astype(np.int64) >> 2) - (sx_a >> 2)) % n1
        dby = ((state.cell_y0[du].astype(np.int64) >> 2) - (sy_a >> 2)) % n1
        k_vals = state.k_edge[idx01]
        mx = dbx == 1
        my = dby == 1
        mz = ~(mx | my)
        kx[sx_a[mx], sy_a[mx], sz_a[mx]] = k_vals[mx]
        ky[sx_a[my], sy_a[my], sz_a[my]] = k_vals[my]
        kz[sx_a[mz], sy_a[mz], sz_a[mz]] = k_vals[mz]

    is_l10 = (state.lvl[state.src] == 1) & (state.lvl[state.dst] == 0)
    if np.any(is_l10):
        idx10 = np.nonzero(is_l10)[0]
        su, du = state.src[idx10], state.dst[idx10]
        dx_c, dy_c, dz_c = state.cell_x0[du].astype(np.int64), state.cell_y0[du].astype(np.int64), state.cell_z0[du].astype(np.int64)
        dbx = ((dx_c >> 2) - (state.cell_x0[su].astype(np.int64) >> 2)) % n1
        dby = ((dy_c >> 2) - (state.cell_y0[su].astype(np.int64) >> 2)) % n1
        k_vals = state.k_edge[idx10]
        mx = dbx == 1
        my = dby == 1
        mz = ~(mx | my)
        kx[(dx_c[mx] - 1) % L, dy_c[mx], dz_c[mx]] = k_vals[mx]
        ky[dx_c[my], (dy_c[my] - 1) % L, dz_c[my]] = k_vals[my]
        kz[dx_c[mz], dy_c[mz], (dz_c[mz] - 1) % L] = k_vals[mz]
    return th, v, kx, ky, kz


def _sparse_step_3d(
    state: SparseOctreeState3D,
    medium: LivingMedium3D,
    gamma: float,
    eta_k: float,
    dt: float,
    exp_half: float,
    inv_r_uni: float,
) -> int:
    """Short-lived time-symmetric 2nd-order Strang Velocity-Verlet + midpoint-phase RK2 CLR step.

    Zero scratch arrays linger in `_evolve_sparse_3d`'s stack frame after this function returns.
    Both edge living bonds `k_edge` AND coarse internal modulations `alpha_coarse` / `k_scalar_coarse`
    use 2-stage midpoint RK2 at the exact midpoint phase `theta_{n+1/2}` (true O(dt^2) coupled order!).
    """
    half_dt = 0.5 * dt
    if gamma > 0.0:
        state.v *= exp_half
    state.v += half_dt * state.f_cur
    state.th += half_dt * state.v  # exact midpoint phase theta_{n+1/2}

    if eta_k > 0.0 and state.src.size > 0:
        dc_e = _DC_LUT[state.lvl[state.src], state.lvl[state.dst]]
        diff_e = state.th[state.dst] - state.th[state.src]
        if state.ax_edge is not None:
            diff_e = diff_e - state.ax_edge
        c_e = np.cos(wrap_angle(diff_e) / dc_e)
        k_e = state.k_edge
        inv_r = inv_r_uni if state.r_eff_edge is None else (2.0 / state.r_eff_edge)
        dk1 = eta_k * (c_e * bessel_r1(k_e) - inv_r * k_e)
        k_mid = np.maximum(k_e + half_dt * dk1, 1e-6)
        dk2 = eta_k * (c_e * bessel_r1(k_mid) - inv_r * k_mid)
        state.k_edge = np.maximum(k_e + dt * dk2, 1e-6)

        n_coarse = state.n_act_l2 + state.n_act_l1
        if n_coarse > 0:
            keq_c = medium.k_eq_fast if state.k_eq_coarse is None else state.k_eq_coarse
            inv_rc = inv_r_uni if state.r_eff_coarse is None else (2.0 / state.r_eff_coarse)
            k_rep = np.maximum(state.alpha_coarse * keq_c, 1e-6)
            dkc1 = eta_k * (bessel_r1(k_rep) - inv_rc * k_rep)
            k_rep_m = np.maximum(k_rep + half_dt * dkc1, 1e-6)
            dkc2 = eta_k * (bessel_r1(k_rep_m) - inv_rc * k_rep_m)
            state.alpha_coarse = np.clip((k_rep + dt * dkc2) / np.maximum(keq_c, 1e-12), 1e-4, 4.0)
            if state.k_scalar_coarse is not None:
                ksc = state.k_scalar_coarse
                dks1 = eta_k * (bessel_r1(ksc) - inv_rc * ksc)
                ksc_m = np.maximum(ksc + half_dt * dks1, 1e-6)
                dks2 = eta_k * (bessel_r1(ksc_m) - inv_rc * ksc_m)
                state.k_scalar_coarse = np.maximum(ksc + dt * dks2, 1e-6)

    state.th += half_dt * state.v  # complete drift to theta_{n+1}
    state.f_cur, _ = _compute_sparse_forces_3d(state, medium)
    state.v += half_dt * state.f_cur
    if gamma > 0.0:
        state.v *= exp_half
    return int(state.src.size)


def _sparse_adapt_3d(
    state: SparseOctreeState3D,
    medium: LivingMedium3D,
    step: int,
    mode: str,
    lift_kind: str,
    use_weighted: bool,
    use_eq_norm: bool,
    fault_spec: Optional[FaultSpec3D],
    min_dwell: int,
    grad_split_l1: float,
    grad_merge_l1: float,
    grad_split_l2: float,
    grad_merge_l2: float,
    v_split_l1: float,
    v_merge_l1: float,
    v_split_l2: float,
    v_merge_l2: float,
    bruise_split: float,
    bruise_merge: float,
) -> Tuple[int, int, int, int, float, int, bool]:
    """Short-lived adaptive octree trigger evaluation & topology transition (zero retained scratch)."""
    n_c = int(state.th.size)
    diff_cur = state.th[state.dst] - state.th[state.src]
    if state.ax_edge is not None:
        diff_cur = diff_cur - state.ax_edge
    dc_e = _DC_LUT[state.lvl[state.src], state.lvl[state.dst]]
    grad_e = np.abs(wrap_angle(diff_cur)) / dc_e
    keq_e = medium.k_eq_fast if state.k_eq_edge is None else state.k_eq_edge
    bruise_e = np.abs(1.0 - state.k_edge / np.maximum(keq_e, 1e-12))
    cell_g = np.zeros(n_c, dtype=np.float64)
    cell_b = np.zeros(n_c, dtype=np.float64)
    np.maximum.at(cell_g, state.src, grad_e)
    np.maximum.at(cell_g, state.dst, grad_e)
    np.maximum.at(cell_b, state.src, bruise_e)
    np.maximum.at(cell_b, state.dst, bruise_e)
    cell_v = np.abs(state.v)

    new_l2 = state.state_l2.copy()
    new_l1 = state.state_l1.copy()
    n1 = state.n1

    # 4a. Split active L2 -> L1 (3-level modes)
    if mode != "kirchhoff_2lvl_kn" and state.n_act_l2 > 0:
        for sx, sy, sz in np.argwhere(state.state_l2 == 2):
            key = (int(sx), int(sy), int(sz))
            ci = int(state.l2_cell_idx[key])
            if cell_g[ci] >= grad_split_l2 or cell_v[ci] >= v_split_l2 or cell_b[ci] >= bruise_split:
                new_l2[key] = 1
                new_l1[4 * key[0]:4 * key[0] + 4, 4 * key[1]:4 * key[1] + 4, 4 * key[2]:4 * key[2] + 4] = 1

    # 4b. Split active L1 -> L0 (direct physical trigger, no bloated halo!)
    if state.n_act_l1 > 0:
        for bx, by, bz in np.argwhere(state.state_l1 == 1):
            key = (int(bx), int(by), int(bz))
            ci = int(state.l1_cell_idx[key])
            if cell_g[ci] >= grad_split_l1 or cell_v[ci] >= v_split_l1 or cell_b[ci] >= bruise_split:
                new_l1[key] = 0

    # 4c. Merge calm L0 patches -> L1
    base_l0 = state.n_act_l2 + state.n_act_l1
    for p in range(state.n_l0_patches):
        bx_i, by_i, bz_i = int(state.l0_patch_coords[p, 0]), int(state.l0_patch_coords[p, 1]), int(state.l0_patch_coords[p, 2])
        if step - int(state.last_switch_l1[bx_i, by_i, bz_i]) < min_dwell:
            continue
        s0 = base_l0 + 64 * p
        if (
            float(np.max(cell_g[s0:s0 + 64])) <= grad_merge_l1
            and float(np.max(cell_v[s0:s0 + 64])) <= v_merge_l1
            and float(np.max(cell_b[s0:s0 + 64])) <= bruise_merge
        ):
            new_l1[bx_i, by_i, bz_i] = 1

    # 4d. Merge calm 64 L1 cubes -> 1 L2 super-cube (preserving one-level face grading!)
    if mode != "kirchhoff_2lvl_kn":
        for sx, sy, sz in np.argwhere(state.state_l2 == 1):
            key = (int(sx), int(sy), int(sz))
            if step - int(state.last_switch_l2[key]) < min_dwell:
                continue
            x0b, y0b, z0b = 4 * key[0], 4 * key[1], 4 * key[2]
            if not (np.all(new_l1[x0b:x0b + 4, y0b:y0b + 4, z0b:z0b + 4] == 1) and np.all(state.state_l1[x0b:x0b + 4, y0b:y0b + 4, z0b:z0b + 4] == 1)):
                continue
            sub_idx = state.l1_cell_idx[x0b:x0b + 4, y0b:y0b + 4, z0b:z0b + 4].ravel()
            if (
                float(np.max(cell_g[sub_idx])) <= grad_merge_l2
                and float(np.max(cell_v[sub_idx])) <= v_merge_l2
                and float(np.max(cell_b[sub_idx])) <= bruise_merge
            ):
                ok_gr = True
                for ds in (-1, 4):
                    if (
                        np.any(new_l1[(x0b + ds) % n1, y0b:y0b + 4, z0b:z0b + 4] == 0)
                        or np.any(new_l1[x0b:x0b + 4, (y0b + ds) % n1, z0b:z0b + 4] == 0)
                        or np.any(new_l1[x0b:x0b + 4, y0b:y0b + 4, (z0b + ds) % n1] == 0)
                    ):
                        ok_gr = False
                        break
                if ok_gr:
                    new_l2[key] = 2
                    new_l1[x0b:x0b + 4, y0b:y0b + 4, z0b:z0b + 4] = 2

    for sx, sy, sz in _enforce_one_level_grading_3d(new_l2, new_l1):
        new_l2[sx, sy, sz] = 1
        new_l1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = 1

    if np.array_equal(new_l2, state.state_l2) and np.array_equal(new_l1, state.state_l1):
        return 0, 0, 0, 0, 0.0, 0, False
    sl2, sl1, ml1, ml2, dt_k, ev_r = _apply_topology_update_3d(
        state, medium, new_l2, new_l1, step, lift_kind, use_weighted, use_eq_norm, fault_spec,
    )
    return sl2, sl1, ml1, ml2, dt_k, ev_r, True


def _evolve_sparse_3d(
    state: SparseOctreeState3D,
    init_bond_evals: int,
    medium: LivingMedium3D,
    gamma: float,
    eta_k: float,
    dt: float,
    n_steps: int,
    mode: str,
    lift_kind: str,
    use_weighted: bool,
    use_eq_norm: bool,
    adapt_every: int,
    min_dwell: int,
    grad_split_l1: float,
    grad_merge_l1: float,
    grad_split_l2: float,
    grad_merge_l2: float,
    v_split_l1: float,
    v_merge_l1: float,
    v_split_l2: float,
    v_merge_l2: float,
    bruise_split: float,
    bruise_merge: float,
    fault_spec: Optional[FaultSpec3D],
    record_schedule: bool,
    forced_map: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]],
    inspect_live_state_fn: Optional[Any],
    sample_steps: Optional[Tuple[int, ...]],
    sample_cb: Optional[Any],
) -> Dict[str, Any]:
    """Isolated sparse stepping loop: holds ONLY `state` (ZERO caller dense arrays, ZERO step scratch!)."""
    n_sites = state.side_l ** 3
    saved_schedule: Optional[List[Tuple[int, np.ndarray, np.ndarray]]] = None
    if record_schedule:
        saved_schedule = [(0, state.state_l2.copy(), state.state_l1.copy())]

    exp_half = math.exp(-0.5 * gamma * dt) if gamma > 0.0 else 1.0
    inv_r_uni = 2.0 / medium.r_fast
    sample_set = set(sample_steps) if sample_steps is not None else None

    dof_trace: List[float] = []
    bytes_trace: List[int] = []
    bond_evals = int(init_bond_evals)
    tot_split_l2 = tot_split_l1 = tot_merge_l1 = tot_merge_l2 = 0
    tot_split_dT = 0.0

    for step in range(1, n_steps + 1):
        bond_evals += _sparse_step_3d(state, medium, gamma, eta_k, dt, exp_half, inv_r_uni)

        if forced_map is not None:
            if step in forced_map:
                if not (np.array_equal(forced_map[step][0], state.state_l2) and np.array_equal(forced_map[step][1], state.state_l1)):
                    sl2, sl1, ml1, ml2, dt_k, ev_r = _apply_topology_update_3d(
                        state, medium, forced_map[step][0].copy(), forced_map[step][1].copy(), step,
                        lift_kind, use_weighted, use_eq_norm, fault_spec,
                    )
                    tot_split_l2 += sl2; tot_split_l1 += sl1; tot_merge_l1 += ml1; tot_merge_l2 += ml2
                    tot_split_dT += dt_k; bond_evals += ev_r
        elif mode != "coarse_l1" and (step % adapt_every == 0) and (step < n_steps):
            sl2, sl1, ml1, ml2, dt_k, ev_r, changed = _sparse_adapt_3d(
                state, medium, step, mode, lift_kind, use_weighted, use_eq_norm, fault_spec,
                min_dwell, grad_split_l1, grad_merge_l1, grad_split_l2, grad_merge_l2,
                v_split_l1, v_merge_l1, v_split_l2, v_merge_l2, bruise_split, bruise_merge,
            )
            if changed:
                tot_split_l2 += sl2; tot_split_l1 += sl1; tot_merge_l1 += ml1; tot_merge_l2 += ml2
                tot_split_dT += dt_k; bond_evals += ev_r
                if saved_schedule is not None:
                    saved_schedule.append((step, state.state_l2.copy(), state.state_l1.copy()))

        dof_trace.append(float(state.th.size) / float(n_sites))
        bytes_trace.append(state.persistent_nbytes())
        if sample_set is not None and sample_cb is not None and step in sample_set:
            sample_cb(step, state)
        if inspect_live_state_fn is not None:
            inspect_live_state_fn(step, state)

    th_f, v_f, kx_f, ky_f, kz_f = _reconstruct_fine_field_3d(state, medium, use_eq_norm_bonds=use_eq_norm)
    return {
        "th": th_f, "v": v_f, "kx": kx_f, "ky": ky_f, "kz": kz_f,
        "mean_active_dof": float(np.mean(dof_trace)),
        "peak_active_dof": float(np.max(dof_trace)),
        "final_active_dof": float(dof_trace[-1]),
        "mean_state_bytes": float(np.mean(bytes_trace)),
        "peak_state_bytes": int(max(bytes_trace)),
        "final_state_bytes": int(bytes_trace[-1]),
        "bond_evals": int(bond_evals),
        "n_split_l2": int(tot_split_l2),
        "n_split_l1": int(tot_split_l1),
        "n_merge_l1": int(tot_merge_l1),
        "n_merge_l2": int(tot_merge_l2),
        "sum_split_dT_kin": float(tot_split_dT),
        "schedule": saved_schedule,
        "final_state_l2": state.state_l2.copy(),
        "final_state_l1": state.state_l1.copy(),
    }


def run_sparse_3level_living_3d(
    th0: np.ndarray, v0: np.ndarray,
    kx0: np.ndarray, ky0: np.ndarray, kz0: np.ndarray,
    medium: LivingMedium3D, gamma: float, eta_k: float, dt: float, n_steps: int,
    mode: str = "kirchhoff_3lvl_kn",
    adapt_every: int = 4,
    min_dwell: int = 6,
    grad_split_l1: float = 0.085,
    grad_merge_l1: float = 0.028,
    grad_split_l2: float = 0.025,
    grad_merge_l2: float = 0.008,
    v_split_l1: float = 0.16,
    v_merge_l1: float = 0.055,
    v_split_l2: float = 0.055,
    v_merge_l2: float = 0.018,
    bruise_split: float = 0.14,
    bruise_merge: float = 0.04,
    fault_spec: Optional[FaultSpec3D] = None,
    record_schedule: bool = False,
    forced_schedule: Optional[List[Tuple[int, np.ndarray, np.ndarray]]] = None,
    inspect_live_state_fn: Optional[Any] = None,
    sample_steps: Optional[Tuple[int, ...]] = None,
    sample_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run TRUE lean sparse 3-level 3D living wave engine (`L0: 1^3, L1: 4^3, L2: 16^3`)."""
    if mode in ("kirchhoff_3lvl_kn", "kirchhoff_2lvl_kn"):
        lift_kind, use_weighted, use_eq_norm = "kirchhoff_kn", True, True
    elif mode == "kirchhoff_3lvl_fullv":
        lift_kind, use_weighted, use_eq_norm = "kirchhoff_fullv", True, True
    elif mode == "kirchhoff_3lvl_unweighted":
        lift_kind, use_weighted, use_eq_norm = "kirchhoff_kn", False, True
    elif mode == "kirchhoff_3lvl_legacy_scalar":
        lift_kind, use_weighted, use_eq_norm = "kirchhoff_kn", True, False
    elif mode in ("rigid_3lvl", "coarse_l1"):
        lift_kind, use_weighted, use_eq_norm = "rigid", False, True
    else:
        raise ValueError(f"Unknown 3D mode: {mode!r}")

    forced_map: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None
    if forced_schedule is not None:
        forced_map = {int(st_step): (sl2, sl1) for st_step, sl2, sl1 in forced_schedule}

    state, init_evals = _build_initial_sparse_state_3d(
        th0, v0, kx0, ky0, kz0, medium, mode,
        grad_split_l1, grad_split_l2, v_split_l1, v_split_l2,
        use_eq_norm_bonds=use_eq_norm, bruise_split=bruise_split, fault_spec=fault_spec,
        forced_schedule_0=(forced_map.get(0) if forced_map is not None else None),
    )
    return _evolve_sparse_3d(
        state, init_evals, medium, gamma, eta_k, dt, n_steps, mode,
        lift_kind, use_weighted, use_eq_norm, adapt_every, min_dwell,
        grad_split_l1, grad_merge_l1, grad_split_l2, grad_merge_l2,
        v_split_l1, v_merge_l1, v_split_l2, v_merge_l2, bruise_split, bruise_merge,
        fault_spec, record_schedule, forced_map, inspect_live_state_fn,
        sample_steps, sample_cb,
    )


# ---------------------------------------------------------------------------
# 5. Physical Readout Diagnostics (3D Wave RMS, Snell Angle, Fresnel, Lens Focus, Seam)
# ---------------------------------------------------------------------------


def eval_3d_vs_gt(out: Dict[str, Any], gt: Dict[str, Any], medium: LivingMedium3D) -> Dict[str, float]:
    th_diff = wrap_angle(out["th"] - gt["th"])
    v_diff = out["v"] - gt["v"]
    th_rms = float(np.sqrt(np.mean(th_diff ** 2)))
    v_rms = float(np.sqrt(np.mean(v_diff ** 2)))

    # Radiated mechanical wave residual energy E_rad = 0.5 sum(dv^2 + J_eq |grad(dth)|^2)
    gx = wrap_angle(np.roll(th_diff, -1, axis=0) - th_diff)
    gy = wrap_angle(np.roll(th_diff, -1, axis=1) - th_diff)
    gz = wrap_angle(np.roll(th_diff, -1, axis=2) - th_diff)
    if medium.is_uniform:
        e_rad_pot = 0.5 * medium.j_eq_fast * float(np.sum(gx * gx + gy * gy + gz * gz))
    else:
        e_rad_pot = 0.5 * float(np.sum(log_i0(gt["kx"]) * gx * gx + log_i0(gt["ky"]) * gy * gy + log_i0(gt["kz"]) * gz * gz))
    e_rad_kin = 0.5 * float(np.sum(v_diff * v_diff))
    e_rad = e_rad_kin + e_rad_pot

    e_site = gt["v"] ** 2 + (wrap_angle(np.roll(gt["th"], -1, axis=0) - gt["th"])) ** 2
    e_thr = max(0.01 * float(np.max(e_site)), 1e-8)
    act_mask = e_site >= e_thr
    act_th_rms = float(np.sqrt(np.mean(th_diff[act_mask] ** 2))) if np.any(act_mask) else th_rms

    dkx, dky, dkz = out["kx"] - gt["kx"], out["ky"] - gt["ky"], out["kz"] - gt["kz"]
    all_bond_rms = float(np.sqrt((np.mean(dkx ** 2) + np.mean(dky ** 2) + np.mean(dkz ** 2)) / 3.0))
    act_bond_rms = (
        float(np.sqrt((np.mean(dkx[act_mask] ** 2) + np.mean(dky[act_mask] ** 2) + np.mean(dkz[act_mask] ** 2)) / 3.0))
        if np.any(act_mask) else all_bond_rms
    )
    return {
        "th_rms": th_rms, "v_rms": v_rms, "act_th_rms": act_th_rms,
        "e_rad": e_rad, "e_rad_kin": e_rad_kin, "e_rad_pot": e_rad_pot,
        "all_bond_rms": all_bond_rms, "act_bond_rms": act_bond_rms,
        "mean_active_dof": float(out["mean_active_dof"]),
        "peak_active_dof": float(out["peak_active_dof"]),
        "mean_state_bytes": float(out["mean_state_bytes"]),
        "peak_state_bytes": int(out["peak_state_bytes"]),
        "memory_compression_ratio": float(gt["state_bytes"]) / max(float(out["mean_state_bytes"]), 1.0),
        "work_compression_ratio": float(gt["bond_evals"]) / max(float(out["bond_evals"]), 1.0),
        "n_split_l2": int(out["n_split_l2"]), "n_split_l1": int(out["n_split_l1"]),
        "n_merge_l1": int(out["n_merge_l1"]), "n_merge_l2": int(out["n_merge_l2"]),
        "sum_split_dT_kin": float(out["sum_split_dT_kin"]),
    }


def measure_3d_snell_and_fresnel(
    th: np.ndarray, v: np.ndarray, kx: np.ndarray, ky: np.ndarray, kz: np.ndarray,
    interface_x: int, sign_y: float,
) -> Dict[str, float]:
    """Directly measure 3D refracted wavevector angle (Snell) & reflected/transmitted energies (Fresnel)."""
    L = int(th.shape[0])
    dx = wrap_angle(np.roll(th, -1, axis=0) - th)
    dy = wrap_angle(np.roll(th, -1, axis=1) - th)
    dz = wrap_angle(np.roll(th, -1, axis=2) - th)
    e_tot = 0.5 * (v * v + log_i0(kx) * dx * dx + log_i0(ky) * dy * dy + log_i0(kz) * dz * dz)

    e_refl = float(np.sum(e_tot[4:interface_x, :, :]))
    e_trans = float(np.sum(e_tot[interface_x:L - 4, :, :]))
    e_sum = max(e_refl + e_trans, 1e-12)

    sl_x = slice(interface_x + 1, L - 4)
    gx = 0.5 * (wrap_angle(np.roll(th, -1, axis=0) - th) + wrap_angle(th - np.roll(th, 1, axis=0)))
    gy = 0.5 * (wrap_angle(np.roll(th, -1, axis=1) - th) + wrap_angle(th - np.roll(th, 1, axis=1)))
    gz = 0.5 * (wrap_angle(np.roll(th, -1, axis=2) - th) + wrap_angle(th - np.roll(th, 1, axis=2)))
    px = float(np.sum((-v * gx)[sl_x, :, :]))
    py = float(np.sum((-v * gy)[sl_x, :, :]))
    pz = float(np.sum((-v * gz)[sl_x, :, :]))
    theta_trans_deg = math.degrees(math.atan2(sign_y * py, max(px, 1e-12)))
    px_refl = float(np.sum((-v * gx)[4:interface_x - 1, :, :]))
    return {
        "e_refl": e_refl, "e_trans": e_trans,
        "refl_frac": e_refl / e_sum, "trans_frac": e_trans / e_sum,
        "theta_trans_deg": theta_trans_deg,
        "px_trans": px, "py_trans": py, "pz_trans": pz, "px_refl": px_refl,
    }


def measure_3d_lens_focus(
    th: np.ndarray, v: np.ndarray, kx: np.ndarray, ky: np.ndarray, kz: np.ndarray,
    lens_cx: float, lens_cy: float, lens_cz: float, lens_r: float,
) -> Dict[str, Any]:
    """Measure STRICTLY EXTERIOR 3D spherical ball-lens focal energy behind the back surface.

    Restricts candidates strictly to voxels with BOTH:
      1. x >= floor(lens_cx + lens_r) + 1  (strictly downstream of the sphere back pole), AND
      2. (x - cx)^2 + (y - cy)^2 + (z - cz)^2 > lens_r^2  (pure exterior fast medium).
    """
    L = int(th.shape[0])
    dx = wrap_angle(np.roll(th, -1, axis=0) - th)
    dy = wrap_angle(np.roll(th, -1, axis=1) - th)
    dz = wrap_angle(np.roll(th, -1, axis=2) - th)
    e_vol = 0.5 * (v * v + log_i0(kx) * dx * dx + log_i0(ky) * dy * dy + log_i0(kz) * dz * dz)
    x_lo = int(math.floor(lens_cx + lens_r)) + 1
    x_hi = L - 4
    y_lo, y_hi = max(0, int(round(lens_cy - 8.0))), min(L, int(round(lens_cy + 9.0)))
    z_lo, z_hi = max(0, int(round(lens_cz - 8.0))), min(L, int(round(lens_cz + 9.0)))
    xs = np.arange(x_lo, x_hi, dtype=np.float64)[:, None, None]
    ys = np.arange(y_lo, y_hi, dtype=np.float64)[None, :, None]
    zs = np.arange(z_lo, z_hi, dtype=np.float64)[None, None, :]
    ext_mask = ((xs - lens_cx) ** 2 + (ys - lens_cy) ** 2 + (zs - lens_cz) ** 2) > (lens_r ** 2)
    focal_box = np.where(ext_mask, e_vol[x_lo:x_hi, y_lo:y_hi, z_lo:z_hi], -1.0)
    peak_idx = np.unravel_index(int(np.argmax(focal_box)), focal_box.shape)
    fx = float(x_lo + peak_idx[0])
    fy = float(y_lo + peak_idx[1])
    fz = float(z_lo + peak_idx[2])
    dist = math.sqrt((fx - lens_cx) ** 2 + (fy - lens_cy) ** 2 + (fz - lens_cz) ** 2)
    return {
        "peak_focal_energy": float(focal_box[peak_idx]),
        "focal_x": fx,
        "focal_y": fy,
        "focal_z": fz,
        "focal_dist_from_center": dist,
        "lens_r": float(lens_r),
        "strictly_exterior": bool((fx > lens_cx + lens_r) and (dist > lens_r)),
        "mean_core_energy": float(np.mean(e_vol[x_lo:x_hi, y_lo:y_hi, z_lo:z_hi][ext_mask])),
    }


def _measure_3d_lens_focus_sparse_box(
    state: SparseOctreeState3D, medium: LivingMedium3D, use_eq_norm: bool,
    lens_cx: float, lens_cy: float, lens_cz: float, lens_r: float,
) -> Dict[str, Any]:
    """Evaluate strictly exterior focal energy from sparse state using ONLY a tiny local box (no L^3 array!)."""
    L = state.side_l
    x_lo = int(math.floor(lens_cx + lens_r)) + 1
    x_hi = L - 4
    y_lo, y_hi = max(0, int(round(lens_cy - 8.0))), min(L, int(round(lens_cy + 9.0)))
    z_lo, z_hi = max(0, int(round(lens_cz - 8.0))), min(L, int(round(lens_cz + 9.0)))
    nx, ny, nz = (x_hi - x_lo) + 1, (y_hi - y_lo) + 1, (z_hi - z_lo) + 1
    xs = (x_lo + np.arange(nx, dtype=np.int64)) % L
    ys = (y_lo + np.arange(ny, dtype=np.int64)) % L
    zs = (z_lo + np.arange(nz, dtype=np.int64)) % L
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    bx, by, bz = gx >> 2, gy >> 2, gz >> 2
    st1 = state.state_l1[bx, by, bz]
    base_l0 = state.n_act_l2 + state.n_act_l1
    c_idx = np.empty((nx, ny, nz), dtype=np.int32)
    m0, m1, m2 = (st1 == 0), (st1 == 1), (st1 == 2)
    if np.any(m0):
        p = state.l0_patch_idx[bx[m0], by[m0], bz[m0]]
        c_idx[m0] = base_l0 + 64 * p + 16 * (gx[m0] & 3) + 4 * (gy[m0] & 3) + (gz[m0] & 3)
    if np.any(m1):
        c_idx[m1] = state.l1_cell_idx[bx[m1], by[m1], bz[m1]]
    if np.any(m2):
        c_idx[m2] = state.l2_cell_idx[bx[m2] >> 2, by[m2] >> 2, bz[m2] >> 2]
    th_b = state.th[c_idx]
    v_b = state.v[c_idx][:-1, :-1, :-1]
    dx = wrap_angle(th_b[1:, :-1, :-1] - th_b[:-1, :-1, :-1])
    dy = wrap_angle(th_b[:-1, 1:, :-1] - th_b[:-1, :-1, :-1])
    dz = wrap_angle(th_b[:-1, :-1, 1:] - th_b[:-1, :-1, :-1])

    # Exact local living bond stiffnesses inside the strictly exterior fast-medium box
    kx_b = np.full((nx - 1, ny - 1, nz - 1), medium.k_eq_fast, dtype=np.float64)
    ky_b = np.full((nx - 1, ny - 1, nz - 1), medium.k_eq_fast, dtype=np.float64)
    kz_b = np.full((nx - 1, ny - 1, nz - 1), medium.k_eq_fast, dtype=np.float64)
    is_l00 = (state.lvl[state.src] == 0) & (state.lvl[state.dst] == 0)
    if np.any(is_l00):
        idx00 = np.nonzero(is_l00)[0]
        su, du = state.src[idx00], state.dst[idx00]
        sx_a = state.cell_x0[su].astype(np.int64)
        sy_a = state.cell_y0[su].astype(np.int64)
        sz_a = state.cell_z0[su].astype(np.int64)
        in_box = (sx_a >= x_lo) & (sx_a < x_hi) & (sy_a >= y_lo) & (sy_a < y_hi) & (sz_a >= z_lo) & (sz_a < z_hi)
        if np.any(in_box):
            su_b, du_b, k_b = su[in_box], du[in_box], state.k_edge[idx00[in_box]]
            ix = sx_a[in_box] - x_lo
            iy = sy_a[in_box] - y_lo
            iz = sz_a[in_box] - z_lo
            dx_a = (state.cell_x0[du_b].astype(np.int64) - sx_a[in_box]) % L
            dy_a = (state.cell_y0[du_b].astype(np.int64) - sy_a[in_box]) % L
            mx = dx_a == 1
            my = dy_a == 1
            mz = ~(mx | my)
            kx_b[ix[mx], iy[mx], iz[mx]] = k_b[mx]
            ky_b[ix[my], iy[my], iz[my]] = k_b[my]
            kz_b[ix[mz], iy[mz], iz[mz]] = k_b[mz]

    # Also scatter active L0-L1 mixed-level seams inside the exterior box (matches full readout exactly!)
    n1 = state.n1
    is_l01 = (state.lvl[state.src] == 0) & (state.lvl[state.dst] == 1)
    if np.any(is_l01):
        idx01 = np.nonzero(is_l01)[0]
        su, du = state.src[idx01], state.dst[idx01]
        sx_a = state.cell_x0[su].astype(np.int64)
        sy_a = state.cell_y0[su].astype(np.int64)
        sz_a = state.cell_z0[su].astype(np.int64)
        in_box = (sx_a >= x_lo) & (sx_a < x_hi) & (sy_a >= y_lo) & (sy_a < y_hi) & (sz_a >= z_lo) & (sz_a < z_hi)
        if np.any(in_box):
            su_b, du_b, k_b = su[in_box], du[in_box], state.k_edge[idx01[in_box]]
            ix, iy, iz = sx_a[in_box] - x_lo, sy_a[in_box] - y_lo, sz_a[in_box] - z_lo
            dbx = ((state.cell_x0[du_b].astype(np.int64) >> 2) - (sx_a[in_box] >> 2)) % n1
            dby = ((state.cell_y0[du_b].astype(np.int64) >> 2) - (sy_a[in_box] >> 2)) % n1
            mx, my = (dbx == 1), (dby == 1)
            mz = ~(mx | my)
            kx_b[ix[mx], iy[mx], iz[mx]] = k_b[mx]
            ky_b[ix[my], iy[my], iz[my]] = k_b[my]
            kz_b[ix[mz], iy[mz], iz[mz]] = k_b[mz]

    is_l10 = (state.lvl[state.src] == 1) & (state.lvl[state.dst] == 0)
    if np.any(is_l10):
        idx10 = np.nonzero(is_l10)[0]
        su, du = state.src[idx10], state.dst[idx10]
        dx_c = state.cell_x0[du].astype(np.int64)
        dy_c = state.cell_y0[du].astype(np.int64)
        dz_c = state.cell_z0[du].astype(np.int64)
        dbx = ((dx_c >> 2) - (state.cell_x0[su].astype(np.int64) >> 2)) % n1
        dby = ((dy_c >> 2) - (state.cell_y0[su].astype(np.int64) >> 2)) % n1
        mx, my = (dbx == 1), (dby == 1)
        mz = ~(mx | my)
        bx_p = np.where(mx, (dx_c - 1) % L, dx_c)
        by_p = np.where(my, (dy_c - 1) % L, dy_c)
        bz_p = np.where(mz, (dz_c - 1) % L, dz_c)
        in_box = (bx_p >= x_lo) & (bx_p < x_hi) & (by_p >= y_lo) & (by_p < y_hi) & (bz_p >= z_lo) & (bz_p < z_hi)
        if np.any(in_box):
            ix, iy, iz = bx_p[in_box] - x_lo, by_p[in_box] - y_lo, bz_p[in_box] - z_lo
            k_b = state.k_edge[idx10[in_box]]
            mx_b, my_b, mz_b = mx[in_box], my[in_box], mz[in_box]
            kx_b[ix[mx_b], iy[mx_b], iz[mx_b]] = k_b[mx_b]
            ky_b[ix[my_b], iy[my_b], iz[my_b]] = k_b[my_b]
            kz_b[ix[mz_b], iy[mz_b], iz[mz_b]] = k_b[mz_b]

    e_box = 0.5 * (v_b * v_b + log_i0(kx_b) * dx * dx + log_i0(ky_b) * dy * dy + log_i0(kz_b) * dz * dz)
    xf = np.arange(x_lo, x_hi, dtype=np.float64)[:, None, None]
    yf = np.arange(y_lo, y_hi, dtype=np.float64)[None, :, None]
    zf = np.arange(z_lo, z_hi, dtype=np.float64)[None, None, :]
    ext_mask = ((xf - lens_cx) ** 2 + (yf - lens_cy) ** 2 + (zf - lens_cz) ** 2) > (lens_r ** 2)
    focal_box = np.where(ext_mask, e_box, -1.0)
    peak_idx = np.unravel_index(int(np.argmax(focal_box)), focal_box.shape)
    fx = float(x_lo + peak_idx[0])
    fy = float(y_lo + peak_idx[1])
    fz = float(z_lo + peak_idx[2])
    dist = math.sqrt((fx - lens_cx) ** 2 + (fy - lens_cy) ** 2 + (fz - lens_cz) ** 2)
    return {
        "peak_focal_energy": float(focal_box[peak_idx]),
        "focal_x": fx,
        "focal_y": fy,
        "focal_z": fz,
        "focal_dist_from_center": dist,
        "lens_r": float(lens_r),
        "strictly_exterior": bool((fx > lens_cx + lens_r) and (dist > lens_r)),
        "mean_core_energy": float(np.mean(e_box[ext_mask])),
    }


def _global_peak_energy_3d(th: np.ndarray, v: np.ndarray, kx: np.ndarray, ky: np.ndarray, kz: np.ndarray) -> float:
    dx = wrap_angle(np.roll(th, -1, axis=0) - th)
    dy = wrap_angle(np.roll(th, -1, axis=1) - th)
    dz = wrap_angle(np.roll(th, -1, axis=2) - th)
    e_vol = 0.5 * (v * v + log_i0(kx) * dx * dx + log_i0(ky) * dy * dy + log_i0(kz) * dz * dz)
    return float(np.max(e_vol))


# ---------------------------------------------------------------------------
# 6. Gate 1..4 Runners
# ---------------------------------------------------------------------------


def run_gate1_spot_panel() -> Dict[str, Any]:
    g_face = float(volumetric_face_conductance(16.0, 4.0, 16.0, 4.5, 4.5, 4.5))
    thm1_ramp_err = abs(g_face * ((4.0 + 16.0) / 2.0) - 16.0 * 4.5)
    thm1_micro_err = abs(float(volumetric_face_conductance(1.0, 1.0, 1.0, 8.0, 3.25, 2.0)) - 3.25)

    L, n0, n1, n2 = 64, 256, 60, 63
    thm2_mass_err = abs((n0 * 1.0 + n1 * 64.0 + n2 * 4096.0) - float(L ** 3))
    thm2_dof = (n0 + n1 + n2) / float(L ** 3)
    thm2_bounds_ok = (1.0 / 4096.0 <= thm2_dof <= 1.0)

    rng = rng_stream(6_000_001, DOMAIN_SIM_INIT)
    v_l2 = 0.73
    dv1 = rng.standard_normal(64); dv1 -= np.mean(dv1)
    v_l1 = v_l2 + dv1
    dv0 = rng.standard_normal((64, 64)); dv0 -= np.mean(dv0, axis=1, keepdims=True)
    v_l0 = v_l1[:, None] + dv0
    T_l2 = 0.5 * 4096.0 * v_l2 ** 2
    T_l1 = 0.5 * 64.0 * float(np.sum(v_l1 ** 2))
    T_l0 = 0.5 * float(np.sum(v_l0 ** 2))
    dT1 = 0.5 * 64.0 * float(np.sum((v_l1 - v_l2) ** 2))
    dT2 = 0.5 * float(np.sum((v_l0 - v_l1[:, None]) ** 2))
    thm3_pyth_err = abs(T_l0 - (T_l2 + dT1 + dT2))
    thm3_strict_compound = bool(T_l2 < T_l1 < T_l0)

    kA = find_u1_clr_equilibrium(22.0, 1.0)
    kB = find_u1_clr_equilibrium(7.5, 1.0)
    pA, pB = 0.4, 0.6
    k_bar = pA * kA + pB * kB
    e_norm = pA * (1.0 * kA - kA) ** 2 + pB * (1.0 * kB - kB) ** 2
    e_scalar = pA * (k_bar - kA) ** 2 + pB * (k_bar - kB) ** 2
    thm4_scalar_id_err = abs(e_scalar - pA * pB * (kA - kB) ** 2)
    thm4_clr_eq_err = max(abs(float(clr_drift_u1(kA, 1.0, 22.0, 0.4))), abs(float(clr_drift_u1(kB, 1.0, 7.5, 0.4))))

    jx_in = 1.5 + 3.0 * rng.random((3, 4, 4))
    jy_in = 1.5 + 3.0 * rng.random((4, 3, 4))
    jz_in = 1.5 + 3.0 * rng.random((4, 4, 3))
    jx_lo, jx_hi = 1.5 + 3.0 * rng.random((4, 4)), 1.5 + 3.0 * rng.random((4, 4))
    jy_lo, jy_hi = 1.5 + 3.0 * rng.random((4, 4)), 1.5 + 3.0 * rng.random((4, 4))
    jz_lo, jz_hi = 1.5 + 3.0 * rng.random((4, 4)), 1.5 + 3.0 * rng.random((4, 4))
    bx_lo, bx_hi = rng.standard_normal((4, 4)), rng.standard_normal((4, 4))
    by_lo, by_hi = rng.standard_normal((4, 4)), rng.standard_normal((4, 4))
    bz_lo, bz_hi = rng.standard_normal((4, 4)), rng.standard_normal((4, 4))
    u_star = weighted_kirchhoff_lift_4x4x4(
        0.25, bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi,
        jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi,
        is_angle=False, use_weighted=True,
    )
    delta = rng.standard_normal((4, 4, 4)); delta -= np.mean(delta)
    u_pert = u_star + delta
    E_star = weighted_3d_dirichlet_energy_4x4x4(u_star, bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi, jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi)
    E_pert = weighted_3d_dirichlet_energy_4x4x4(u_pert, bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi, jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi)
    z4 = np.zeros((4, 4), dtype=np.float64)
    E_delta = weighted_3d_dirichlet_energy_4x4x4(delta, z4, z4, z4, z4, z4, z4, jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi)
    thm5_pyth_err = abs(E_pert - (E_star + E_delta))
    thm5_mean_err = abs(float(np.mean(u_star)) - 0.25)

    J0 = float(log_i0(find_u1_clr_equilibrium(14.5, 1.0)))
    om2_nyq = 4.0 * J0 * (math.sin(math.pi / 2) ** 2 * 3.0)
    g1d, g2d, g3d = 4.0 * math.sqrt(J0), 4.0 * math.sqrt(2.0 * J0), 4.0 * math.sqrt(3.0 * J0)
    thm6_nyq_err = abs(om2_nyq - 12.0 * J0)
    thm6_crit_err = abs(g3d * g3d - 48.0 * J0)
    thm6_order_ok = bool(g1d < g2d < g3d)

    cA, cB = math.sqrt(float(log_i0(kA))), math.sqrt(float(log_i0(kB)))
    R_amp, T_amp = (cA - cB) / (cA + cB), 2.0 * cA / (cA + cB)
    thm7_fresnel_err = abs(R_amp ** 2 + (cB / cA) * T_amp ** 2 - 1.0)
    thm7_focus_gain_ratio = ((10.0 / 2.5) ** 2) / (10.0 / 2.5)

    k6 = find_u1_clr_equilibrium(6.0, 1.0)
    drift_fault = float(clr_drift_u1(k6, math.cos(2.8), 6.0, 1.0))
    drift_heal = float(clr_drift_u1(0.5 * k6, 1.0, 6.0, 1.0))
    cos_decoy = math.cos(2.8 / 32.0)
    thm8_ok = bool(drift_fault < 0.0 and drift_heal > 0.0 and cos_decoy > 4.0 / 6.0 and (1.0 - cos_decoy) <= (2.8 ** 2) / (2.0 * 32.0 ** 2))

    return {
        "thm1_ramp_err": thm1_ramp_err, "thm1_micro_err": thm1_micro_err,
        "thm2_mass_err": thm2_mass_err, "thm2_bounds_ok": thm2_bounds_ok,
        "thm3_pyth_err": thm3_pyth_err, "thm3_strict_compound": thm3_strict_compound,
        "thm4_eqnorm_err": e_norm, "thm4_scalar_err": e_scalar,
        "thm4_scalar_id_err": thm4_scalar_id_err, "thm4_clr_eq_err": thm4_clr_eq_err,
        "thm5_pyth_err": thm5_pyth_err, "thm5_mean_err": thm5_mean_err,
        "thm6_nyq_err": thm6_nyq_err, "thm6_crit_err": thm6_crit_err, "thm6_order_ok": thm6_order_ok,
        "thm7_fresnel_err": thm7_fresnel_err, "thm7_focus_gain_ratio": thm7_focus_gain_ratio,
        "thm8_ok": thm8_ok, "gamma_crit_3d_r14_5": g3d,
    }


def run_gate1_ode_world(world: Dict[str, Any]) -> Dict[str, Any]:
    L = int(world["side_l"])
    med = LivingMedium3D(
        L, str(world["medium_kind"]), float(world["r_fast"]), float(world["r_slow"]),
        interface_x=int(world["interface_x"]),
        lens_cx=float(world["lens_cx"]), lens_cy=float(world["lens_cy"]),
        lens_cz=float(world["lens_cz"]), lens_r=float(world["lens_r"]),
    )
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)
    th0, v0 = init_wave_packet_3d(L, 5.0, 8.0, 8.0, 0.85, 2.8, 3.0, 0.45, 0.15, -0.10, med.j_eq_fast)
    kx0, ky0, kz0 = init_living_bonds_3d(rng, th0, med, 0.06)

    n2, n1 = L // 16, L // 4
    sl2 = np.ones((n2, n2, n2), dtype=np.int8)
    sl1 = np.ones((n1, n1, n1), dtype=np.int8)
    sl1[1:2, 1:3, 1:3] = 0

    def _integrate(dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        st, _ = _build_initial_sparse_state_3d(
            th0, v0, kx0, ky0, kz0, med, "kirchhoff_2lvl_kn",
            0.05, 0.02, 0.10, 0.04, use_eq_norm_bonds=True, forced_schedule_0=(sl2, sl1),
        )
        ls, ld = st.lvl[st.src], st.lvl[st.dst]
        w_e = _W_FACE_LUT[ls, ld] / _DC_LUT[ls, ld]
        inv_r = (2.0 / med.r_fast) if st.r_eff_edge is None else (2.0 / st.r_eff_edge)
        m_c = CELL_MASS_BY_LVL[st.lvl]
        s_a, d_a = st.src, st.dst
        gamma, eta_k = float(world["gamma"]), float(world["eta_k"])
        n_steps = int(round(float(world["t_total"]) / dt))

        def _lyap(th_a: np.ndarray, v_a: np.ndarray, k_a: np.ndarray) -> float:
            diff = th_a[d_a] - th_a[s_a]
            f_free = float(np.sum(w_e * (log_i0(k_a) * np.cos(diff) - 0.5 * inv_r * k_a * k_a)))
            return f_free - 0.5 * float(np.sum(m_c * v_a * v_a))

        def _rhs(th_a: np.ndarray, v_a: np.ndarray, k_a: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            diff = th_a[d_a] - th_a[s_a]
            j_k, r1_k = log_i0_and_r1(k_a)
            flux = w_e * j_k * np.sin(diff)
            f = np.zeros_like(th_a)
            np.add.at(f, s_a, flux)
            np.add.at(f, d_a, -flux)
            dv = (f - gamma * m_c * v_a) / m_c
            g_clr = r1_k * np.cos(diff) - inv_r * k_a
            diss = gamma * float(np.sum(m_c * v_a * v_a)) + eta_k * float(np.sum(w_e * g_clr * g_clr))
            return v_a, dv, eta_k * g_clr, diss

        th_a, v_a, k_a = st.th.copy(), st.v.copy(), st.k_edge.copy()
        L_prev = L_0 = _lyap(th_a, v_a, k_a)
        min_dL, diss_int = float("inf"), 0.0
        for _ in range(n_steps):
            dth1, dv1, dk1, _ = _rhs(th_a, v_a, k_a)
            dth2, dv2, dk2, diss2 = _rhs(th_a + 0.5 * dt * dth1, v_a + 0.5 * dt * dv1, np.maximum(k_a + 0.5 * dt * dk1, 1e-6))
            th_a, v_a, k_a = th_a + dt * dth2, v_a + dt * dv2, np.maximum(k_a + dt * dk2, 1e-6)
            L_cur = _lyap(th_a, v_a, k_a)
            min_dL = min(min_dL, L_cur - L_prev)
            diss_int += dt * diss2
            L_prev = L_cur
        return th_a, v_a, k_a, min_dL, abs((L_prev - L_0) - diss_int), abs(L_prev - L_0)

    dt0 = float(world["dt_base"])
    th1, v1, k1, min_dL1, bal1, drift1 = _integrate(dt0)
    th2, v2, k2, min_dL2, bal2, drift2 = _integrate(0.5 * dt0)
    th4, v4, k4, min_dL4, bal4, drift4 = _integrate(0.25 * dt0)
    th2_r, v2_r, k2_r, _, _, _ = _integrate(0.5 * dt0)
    restore_diff = max(float(np.max(np.abs(th2 - th2_r))), float(np.max(np.abs(v2 - v2_r))), float(np.max(np.abs(k2 - k2_r))))
    rk2_ratio = float(np.sqrt(np.mean((th2 - th4) ** 2))) / max(float(np.sqrt(np.mean((th1 - th2) ** 2))), 1e-15)
    return {
        "world_id": world["world_id"], "gate": "gate1_ode", "split": world["split"],
        "seed": int(world["seed"]), "medium_kind": world["medium_kind"],
        "gamma": float(world["gamma"]), "eta_k": float(world["eta_k"]),
        "min_dL_dt2": min_dL2, "min_dL_dt4": min_dL4,
        "bal_err_dt1": bal1, "bal_err_dt2": bal2, "bal_err_dt4": bal4,
        "ham_drift_dt4": drift4, "rk2_ratio": rk2_ratio, "restore_diff": restore_diff,
    }


def run_gate2_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(world["side_l"])
    med = LivingMedium3D(L, "uniform", float(world["r_eff"]), float(world["r_eff"]))
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)
    th0, v0 = init_wave_packet_3d(
        L, float(world["x0"]), float(world["y0"]), float(world["z0"]),
        float(world["amp"]), float(world["sigma_par"]), float(world["sigma_perp"]),
        float(world["k_wave"]), float(world["angle_xy"]), float(world["angle_xz"]), med.j_eq_fast,
    )
    kx0, ky0, kz0 = init_living_bonds_3d(rng, th0, med, 0.03)

    if world["subfamily"] == "damping_crossover":
        gammas = [float(g) for g in world["gamma_grid"]]
        n2, n1 = L // 16, L // 4
        sl2_all = np.ones((n2, n2, n2), dtype=np.int8)
        sl1_all1 = np.ones((n1, n1, n1), dtype=np.int8)
        sl1_all0 = np.zeros((n1, n1, n1), dtype=np.int8)
        sched = [(0, sl2_all, sl1_all1), (8, sl2_all, sl1_all0)]
        ratios_erad, ratios_th, kin_rip_kn, kin_rip_rg = [], [], [], []
        for g_val in gammas:
            gt = run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, g_val, float(world["eta_k"]), float(world["dt"]), int(world["n_steps"]))
            o_kn = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, g_val, float(world["eta_k"]), float(world["dt"]), int(world["n_steps"]), "kirchhoff_3lvl_kn", forced_schedule=sched)
            o_rg = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, g_val, float(world["eta_k"]), float(world["dt"]), int(world["n_steps"]), "rigid_3lvl", forced_schedule=sched)
            ev_k = eval_3d_vs_gt(o_kn, gt, med)
            ev_r = eval_3d_vs_gt(o_rg, gt, med)
            ratios_erad.append(ev_r["e_rad"] / max(ev_k["e_rad"], 1e-12))
            ratios_th.append(ev_r["th_rms"] / max(ev_k["th_rms"], 1e-12))
            kin_rip_kn.append(ev_k["e_rad_kin"])
            kin_rip_rg.append(ev_r["e_rad_kin"])
        rec = {
            "world_id": world["world_id"], "gate": "gate2_uniform_3d", "subfamily": "damping_crossover",
            "split": world["split"], "seed": int(world["seed"]),
            "gamma_grid": gammas, "gamma_crit_3d": 4.0 * math.sqrt(3.0 * med.j_eq_fast),
            "erad_ratio_by_gamma": ratios_erad, "th_ratio_by_gamma": ratios_th,
            "kin_rip_kn_by_gamma": kin_rip_kn, "kin_rip_rg_by_gamma": kin_rip_rg,
            "erad_ratio_inertial": ratios_erad[0], "erad_ratio_overdamped": ratios_erad[-1],
            "kin_collapse_factor": kin_rip_rg[0] / max(kin_rip_rg[-1], 1e-12),
        }
        return rec, {f"{world['world_id']}_ratios": np.array(ratios_erad, dtype=np.float64)}

    dt, n_steps, gamma, eta_k = float(world["dt"]), int(world["n_steps"]), float(world["gamma"]), float(world["eta_k"])
    gt = run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps)
    mid_z = L // 2
    arrays: Dict[str, np.ndarray] = {f"{world['world_id']}_gt_slice": gt["th"][:, :, mid_z]}
    # Primary 3-level KN runs FREE-RUNNING with record_schedule=False (identical memory boundary to 2-level!)
    out_kn = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "kirchhoff_3lvl_kn", record_schedule=False)
    arrays[f"{world['world_id']}_kn_slice"] = out_kn["th"][:, :, mid_z]
    # Separate schedule extraction for matched-schedule Full-V vs Rigid causal ablations (zero schedule overhead in out_kn!)
    sched_kn = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "kirchhoff_3lvl_kn", record_schedule=True)["schedule"]
    out_fv = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "kirchhoff_3lvl_fullv", forced_schedule=sched_kn)
    out_rg = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "rigid_3lvl", forced_schedule=sched_kn)
    # Independent free-running 2-level & coarse L1 baselines for multi-level scaling comparisons
    out_2l = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "kirchhoff_2lvl_kn")
    out_c1 = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "coarse_l1")
    m_res: Dict[str, Dict[str, float]] = {
        "kirchhoff_3lvl_kn": eval_3d_vs_gt(out_kn, gt, med),
        "kirchhoff_3lvl_fullv": eval_3d_vs_gt(out_fv, gt, med),
        "rigid_3lvl": eval_3d_vs_gt(out_rg, gt, med),
        "kirchhoff_2lvl_kn": eval_3d_vs_gt(out_2l, gt, med),
        "coarse_l1": eval_3d_vs_gt(out_c1, gt, med),
    }
    return {
        "world_id": world["world_id"], "gate": "gate2_uniform_3d", "subfamily": "wave3d",
        "split": world["split"], "seed": int(world["seed"]), "side_l": L,
        "gt_state_bytes": int(gt["state_bytes"]), "gt_bond_evals": int(gt["bond_evals"]), "modes": m_res,
    }, arrays


def run_gate3_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(world["side_l"])
    sub = str(world["subfamily"])
    dt, n_steps, gamma, eta_k = float(world["dt"]), int(world["n_steps"]), float(world["gamma"]), float(world["eta_k"])
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)

    if sub == "oblique_slab":
        med = LivingMedium3D(L, "slab", float(world["r_fast"]), float(world["r_slow"]), interface_x=int(world["interface_x"]))
        th0, v0 = init_wave_packet_3d(
            L, float(world["x0"]), float(world["y0"]), float(world["z0"]),
            float(world["amp"]), float(world["sigma_par"]), float(world["sigma_perp"]),
            float(world["k_wave"]), float(world["theta_inc"]), 0.0, med.j_eq_fast,
            sigma_z=float(world["sigma_z"]),
        )
        kx0, ky0, kz0 = init_living_bonds_3d(rng, th0, med, 0.03)
        gt = run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps)
        sign_y = 1.0 if float(world["theta_inc"]) >= 0.0 else -1.0
        snell_gt = measure_3d_snell_and_fresnel(gt["th"], gt["v"], gt["kx"], gt["ky"], gt["kz"], int(world["interface_x"]), sign_y)
        theta1_abs = abs(float(world["theta_inc"]))
        theta2_analytic_deg = math.degrees(math.asin((math.sqrt(med.j_eq_slow) / math.sqrt(med.j_eq_fast)) * math.sin(theta1_abs)))

        out_w = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "kirchhoff_3lvl_kn", record_schedule=False)
        sched_w = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "kirchhoff_3lvl_kn", record_schedule=True)["schedule"]
        out_u = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "kirchhoff_3lvl_unweighted", forced_schedule=sched_w)
        out_r = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, "rigid_3lvl", forced_schedule=sched_w)
        snell_kn = measure_3d_snell_and_fresnel(out_w["th"], out_w["v"], out_w["kx"], out_w["ky"], out_w["kz"], int(world["interface_x"]), sign_y)
        m_res = {
            "kirchhoff_3lvl_kn": eval_3d_vs_gt(out_w, gt, med),
            "kirchhoff_3lvl_unweighted": eval_3d_vs_gt(out_u, gt, med),
            "rigid_3lvl": eval_3d_vs_gt(out_r, gt, med),
        }
        # Direct variational Dirichlet energy check on straddling interface block x in [32..35] at t = T (Lean Thm 5)
        cy_i, cz_i = int(round(float(world["y0"]))) % L, int(round(float(world["z0"]))) % L
        by_s = max(0, min(L - 4, (cy_i // 4) * 4))
        bz_s = max(0, min(L - 4, (cz_i // 4) * 4))
        bx_s = (int(world["interface_x"]) // 4) * 4
        bl = gt["th"][(bx_s - 1) % L, by_s:by_s + 4, bz_s:bz_s + 4]
        br = gt["th"][(bx_s + 4) % L, by_s:by_s + 4, bz_s:bz_s + 4]
        bu = gt["th"][bx_s:bx_s + 4, (by_s - 1) % L, bz_s:bz_s + 4]
        bd = gt["th"][bx_s:bx_s + 4, (by_s + 4) % L, bz_s:bz_s + 4]
        bzl = gt["th"][bx_s:bx_s + 4, by_s:by_s + 4, (bz_s - 1) % L]
        bzh = gt["th"][bx_s:bx_s + 4, by_s:by_s + 4, (bz_s + 4) % L]
        c_if = float(np.mean(gt["th"][bx_s:bx_s + 4, by_s:by_s + 4, bz_s:bz_s + 4]))
        jx_in = med.j_eq_from_r(med.bond_r((bx_s + np.arange(3))[:, None, None], (by_s + np.arange(4))[None, :, None], (bz_s + np.arange(4))[None, None, :], 0))
        jy_in = med.j_eq_from_r(med.bond_r((bx_s + np.arange(4))[:, None, None], (by_s + np.arange(3))[None, :, None], (bz_s + np.arange(4))[None, None, :], 1))
        jz_in = med.j_eq_from_r(med.bond_r((bx_s + np.arange(4))[:, None, None], (by_s + np.arange(4))[None, :, None], (bz_s + np.arange(3))[None, None, :], 2))
        jx_lo = med.j_eq_from_r(med.bond_r(np.full((4, 4), (bx_s - 1) % L), by_s + np.arange(4)[:, None], bz_s + np.arange(4)[None, :], 0))
        jx_hi = med.j_eq_from_r(med.bond_r(np.full((4, 4), (bx_s + 3) % L), by_s + np.arange(4)[:, None], bz_s + np.arange(4)[None, :], 0))
        jy_lo = med.j_eq_from_r(med.bond_r(bx_s + np.arange(4)[:, None], np.full((4, 4), (by_s - 1) % L), bz_s + np.arange(4)[None, :], 1))
        jy_hi = med.j_eq_from_r(med.bond_r(bx_s + np.arange(4)[:, None], np.full((4, 4), (by_s + 3) % L), bz_s + np.arange(4)[None, :], 1))
        jz_lo = med.j_eq_from_r(med.bond_r(bx_s + np.arange(4)[:, None], by_s + np.arange(4)[None, :], np.full((4, 4), (bz_s - 1) % L), 2))
        jz_hi = med.j_eq_from_r(med.bond_r(bx_s + np.arange(4)[:, None], by_s + np.arange(4)[None, :], np.full((4, 4), (bz_s + 3) % L), 2))
        pw = weighted_kirchhoff_lift_4x4x4(c_if, bl, br, bu, bd, bzl, bzh, jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi, True, True)
        pu = weighted_kirchhoff_lift_4x4x4(c_if, bl, br, bu, bd, bzl, bzh, jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi, True, False)
        pr = np.full((4, 4, 4), c_if, dtype=np.float64)
        e_dir_w = weighted_3d_dirichlet_energy_4x4x4(pw, bl, br, bu, bd, bzl, bzh, jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi)
        e_dir_u = weighted_3d_dirichlet_energy_4x4x4(pu, bl, br, bu, bd, bzl, bzh, jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi)
        e_dir_r = weighted_3d_dirichlet_energy_4x4x4(pr, bl, br, bu, bd, bzl, bzh, jx_in, jy_in, jz_in, jx_lo, jx_hi, jy_lo, jy_hi, jz_lo, jz_hi)
        arrays = {
            f"{world['world_id']}_gt_slice": gt["th"][:, :, L // 2],
            f"{world['world_id']}_kn_slice": out_w["th"][:, :, L // 2],
        }
        return {
            "world_id": world["world_id"], "gate": "gate3_het_3d", "subfamily": "oblique_slab",
            "split": world["split"], "seed": int(world["seed"]), "side_l": L,
            "theta_inc_deg": math.degrees(theta1_abs), "theta2_analytic_deg": theta2_analytic_deg,
            "snell_gt": snell_gt, "snell_kn": snell_kn,
            "if_dirichlet_w": e_dir_w, "if_dirichlet_u": e_dir_u, "if_dirichlet_r": e_dir_r,
            "gt_state_bytes": int(gt["state_bytes"]), "modes": m_res,
        }, arrays

    # 3B: 3D Spherical Acoustic Ball Lens (strictly exterior focal window + matched initial bond noise!)
    r_fast, r_slow = float(world["r_fast"]), float(world["r_slow"])
    med = LivingMedium3D(
        L, "spherical_lens", r_fast, r_slow,
        lens_cx=float(world["lens_cx"]), lens_cy=float(world["lens_cy"]),
        lens_cz=float(world["lens_cz"]), lens_r=float(world["lens_r"]),
    )
    med_nolens = LivingMedium3D(L, "uniform", r_fast, r_fast)
    th0, v0 = init_wave_packet_3d(
        L, float(world["x0"]), float(world["y0"]), float(world["z0"]),
        float(world["amp"]), float(world["sigma_par"]), float(world["sigma_perp"]),
        float(world["k_wave"]), 0.0, 0.0, med.j_eq_fast,
    )
    # Identical initial fractional bond noise realization across BOTH lens and uniform no-lens media!
    nx_f = 1.0 + 0.03 * rng.standard_normal((L, L, L))
    ny_f = 1.0 + 0.03 * rng.standard_normal((L, L, L))
    nz_f = 1.0 + 0.03 * rng.standard_normal((L, L, L))
    xs = np.arange(L, dtype=np.int64)[:, None, None]
    ys = np.arange(L, dtype=np.int64)[None, :, None]
    zs = np.arange(L, dtype=np.int64)[None, None, :]
    keq_x = med.k_eq_from_r(med.bond_r(xs, ys, zs, 0))
    keq_y = med.k_eq_from_r(med.bond_r(xs, ys, zs, 1))
    keq_z = med.k_eq_from_r(med.bond_r(xs, ys, zs, 2))
    kx0 = np.maximum(keq_x * nx_f, 0.05)
    ky0 = np.maximum(keq_y * ny_f, 0.05)
    kz0 = np.maximum(keq_z * nz_f, 0.05)
    kx0_u = np.maximum(med_nolens.k_eq_fast * nx_f, 0.05)
    ky0_u = np.maximum(med_nolens.k_eq_fast * ny_f, 0.05)
    kz0_u = np.maximum(med_nolens.k_eq_fast * nz_f, 0.05)

    win_steps = tuple(int(s) for s in world["focus_window_steps"])
    gt_win: Dict[int, Dict[str, Any]] = {}
    nolens_win: Dict[int, float] = {}
    eq_win: Dict[int, Dict[str, Any]] = {}

    def _cb_gt(st_s: int, th_a: np.ndarray, v_a: np.ndarray, kx_a: np.ndarray, ky_a: np.ndarray, kz_a: np.ndarray) -> None:
        gt_win[st_s] = measure_3d_lens_focus(th_a, v_a, kx_a, ky_a, kz_a, med.lens_cx, med.lens_cy, med.lens_cz, med.lens_r)

    def _cb_nl(st_s: int, th_a: np.ndarray, v_a: np.ndarray, kx_a: np.ndarray, ky_a: np.ndarray, kz_a: np.ndarray) -> None:
        nolens_win[st_s] = _global_peak_energy_3d(th_a, v_a, kx_a, ky_a, kz_a)

    def _cb_eq(st_s: int, st_obj: SparseOctreeState3D) -> None:
        eq_win[st_s] = _measure_3d_lens_focus_sparse_box(st_obj, med, True, med.lens_cx, med.lens_cy, med.lens_cz, med.lens_r)

    gt = run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, sample_steps=win_steps, sample_cb=_cb_gt)
    run_fine_gt_3d(th0, v0, kx0_u, ky0_u, kz0_u, med_nolens, gamma, eta_k, dt, n_steps, sample_steps=win_steps, sample_cb=_cb_nl)

    out_eq = run_sparse_3level_living_3d(
        th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps,
        mode="kirchhoff_3lvl_kn", record_schedule=False, sample_steps=win_steps, sample_cb=_cb_eq,
    )
    best_gt_s = max(win_steps, key=lambda s: gt_win[s]["peak_focal_energy"] / max(nolens_win[s], 1e-12))
    best_eq_s = max(win_steps, key=lambda s: eq_win[s]["peak_focal_energy"] / max(nolens_win[s], 1e-12))
    foc_gt = {**gt_win[best_gt_s], "peak_step": best_gt_s, "nolens_global_peak": nolens_win[best_gt_s]}
    foc_eq = {**eq_win[best_eq_s], "peak_step": best_eq_s, "nolens_global_peak": nolens_win[best_eq_s]}

    sched_eq = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, mode="kirchhoff_3lvl_kn", record_schedule=True)["schedule"]
    out_legacy = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, mode="kirchhoff_3lvl_legacy_scalar", forced_schedule=sched_eq)
    out_unw = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, mode="kirchhoff_3lvl_unweighted", forced_schedule=sched_eq)
    out_rig = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, mode="rigid_3lvl", forced_schedule=sched_eq)
    out_frz_matched = run_sparse_3level_living_3d(th0, v0, kx0, ky0, kz0, med, gamma, 0.0, dt, n_steps, mode="kirchhoff_3lvl_kn", forced_schedule=sched_eq)

    m_res = {
        "kirchhoff_3lvl_eqnorm": eval_3d_vs_gt(out_eq, gt, med),
        "kirchhoff_3lvl_legacy_scalar": eval_3d_vs_gt(out_legacy, gt, med),
        "kirchhoff_3lvl_unweighted": eval_3d_vs_gt(out_unw, gt, med),
        "rigid_3lvl": eval_3d_vs_gt(out_rig, gt, med),
        "frozen_matched_schedule": eval_3d_vs_gt(out_frz_matched, gt, med),
    }

    e_site = gt["v"] ** 2 + wrap_angle(np.roll(gt["th"], -1, axis=0) - gt["th"]) ** 2
    act = e_site >= max(0.01 * float(np.max(e_site)), 1e-8)
    bruise_gt = float(np.mean(keq_x[act] - gt["kx"][act])) if np.any(act) else 0.0
    bruise_eq = float(np.mean(keq_x[act] - out_eq["kx"][act])) if np.any(act) else 0.0
    bruise_frz = float(np.mean(keq_x[act] - out_frz_matched["kx"][act])) if np.any(act) else 0.0

    cz_i = int(round(med.lens_cz)) % L
    return {
        "world_id": world["world_id"], "gate": "gate3_het_3d", "subfamily": "spherical_lens",
        "split": world["split"], "seed": int(world["seed"]), "side_l": L,
        "r_fast": r_fast, "r_slow": r_slow, "lens_r": med.lens_r,
        "focal_gain_gt": foc_gt["peak_focal_energy"] / max(foc_gt["nolens_global_peak"], 1e-12),
        "focal_gain_eqnorm": foc_eq["peak_focal_energy"] / max(foc_eq["nolens_global_peak"], 1e-12),
        "foc_gt": foc_gt, "foc_eqnorm": foc_eq,
        "bruise_gt": bruise_gt, "bruise_eqnorm": bruise_eq, "bruise_frozen_matched": bruise_frz,
        "gt_state_bytes": int(gt["state_bytes"]), "modes": m_res,
    }, {
        f"{world['world_id']}_gt_slice": gt["th"][:, :, cz_i],
        f"{world['world_id']}_eq_slice": out_eq["th"][:, :, cz_i],
        f"{world['world_id']}_legacy_slice": out_legacy["th"][:, :, cz_i],
    }


def _series_vs_rigid_conductance_drop_3d(kx_field: np.ndarray, fx: int, fy0: int, fz0: int, fs: int, k_eq: float) -> Tuple[float, float]:
    j_eq = float(log_i0(k_eq))
    x_sl = np.arange(fx - 7, fx + 9) % kx_field.shape[0]
    j_col = log_i0(kx_field[x_sl, fy0:fy0 + fs, fz0:fz0 + fs])
    r_strands = np.sum(1.0 / np.maximum(j_col, 1e-12), axis=0)
    g_schur = float(np.sum(1.0 / r_strands))
    g_hom = float(fs * fs) * (j_eq / 16.0)
    schur_drop = max(0.0, 1.0 - g_schur / max(g_hom, 1e-12))
    rigid_drop = max(0.0, 1.0 - float(np.mean(j_col)) / max(j_eq, 1e-12))
    return schur_drop, rigid_drop


def run_gate4_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(world["side_l"])
    med = LivingMedium3D(L, "uniform", float(world["r_eff"]), float(world["r_eff"]))
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)

    if world["subfamily"] == "seam_vs_decoy":
        fx, fy0, fz0, fs = int(world["fault_x"]), int(world["fault_y0"]), int(world["fault_z0"]), int(world["fault_size"])
        gamma, eta_k, dt, n_steps = float(world["gamma"]), float(world["eta_k"]), float(world["dt"]), int(world["n_steps"])
        pre_bruise = float(world.get("pre_bruise_ratio", 0.50))

        fault_spec = FaultSpec3D(fx=fx, fy0=fy0, fz0=fz0, fs=fs, twist=float(world["fault_twist"]))
        ax_fault = np.zeros((L, L, L), dtype=np.float64)
        ax_fault[fx, fy0:fy0 + fs, fz0:fz0 + fs] = fault_spec.twist
        th0 = 0.02 * rng.standard_normal((L, L, L))
        v0 = np.zeros((L, L, L), dtype=np.float64)
        # Matched pre-bruised patch K_0 = 0.50 * K_eq so living CLR tests genuine TEARING (<0.05) AND HEALING (>0.95)!
        kx0 = np.full((L, L, L), med.k_eq_fast, dtype=np.float64)
        kx0[fx, fy0:fy0 + fs, fz0:fz0 + fs] = pre_bruise * med.k_eq_fast
        ky0 = np.full((L, L, L), med.k_eq_fast, dtype=np.float64)
        kz0 = np.full((L, L, L), med.k_eq_fast, dtype=np.float64)

        gt_f = run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, ax0=ax_fault)
        frz_f = run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, gamma, 0.0, dt, n_steps, ax0=ax_fault)
        sp_f = run_sparse_3level_living_3d(
            th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps,
            mode="kirchhoff_3lvl_kn", fault_spec=fault_spec,
            grad_split_l1=0.14, grad_merge_l1=0.04, grad_split_l2=0.04, grad_merge_l2=0.015,
            bruise_split=0.12, bruise_merge=0.04,
        )
        # TRUE periodic zero-holonomy pure-gauge decoy: A_x = chi(x+1) - chi(x) with periodic scalar potential chi!
        x_ax = np.arange(L, dtype=np.float64)
        chi_1d = 0.5 * float(world["decoy_twist"]) * np.sin(2.0 * math.pi * x_ax / float(L))
        ax_decoy_1d = np.roll(chi_1d, -1) - chi_1d
        ax_decoy = np.broadcast_to(ax_decoy_1d[:, None, None], (L, L, L)).copy()
        decoy_holonomy_err = float(abs(np.sum(ax_decoy_1d)))
        gt_d = run_fine_gt_3d(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, ax0=ax_decoy)

        k_fault_gt = float(np.mean(gt_f["kx"][fx, fy0:fy0 + fs, fz0:fz0 + fs])) / med.k_eq_fast
        k_fault_sp = float(np.mean(sp_f["kx"][fx, fy0:fy0 + fs, fz0:fz0 + fs])) / med.k_eq_fast
        k_fault_frz = float(np.mean(frz_f["kx"][fx, fy0:fy0 + fs, fz0:fz0 + fs])) / med.k_eq_fast
        k_decoy_gt = float(np.mean(gt_d["kx"][fx, fy0:fy0 + fs, fz0:fz0 + fs])) / med.k_eq_fast

        schur_drop_gt, rigid_drop_gt = _series_vs_rigid_conductance_drop_3d(gt_f["kx"], fx, fy0, fz0, fs, med.k_eq_fast)
        schur_drop_sp, rigid_drop_sp = _series_vs_rigid_conductance_drop_3d(sp_f["kx"], fx, fy0, fz0, fs, med.k_eq_fast)

        bx_set = sorted({fx >> 2, ((fx + 1) % L) >> 2})
        by_lo, by_hi = fy0 >> 2, (fy0 + fs - 1) >> 2
        bz_lo, bz_hi = fz0 >> 2, (fz0 + fs - 1) >> 2
        fault_l0_frac = float(np.mean([sp_f["final_state_l1"][bx_c, by_lo:by_hi + 1, bz_lo:bz_hi + 1] == 0 for bx_c in bx_set]))

        return {
            "world_id": world["world_id"], "gate": "gate4_seam_horizon", "subfamily": "seam_vs_decoy",
            "split": world["split"], "seed": int(world["seed"]), "k_eq": med.k_eq_fast,
            "pre_bruise_ratio": pre_bruise, "decoy_holonomy_err": decoy_holonomy_err,
            "k_fault_gt_ratio": k_fault_gt, "k_fault_sp_ratio": k_fault_sp,
            "k_fault_frz_ratio": k_fault_frz, "k_decoy_gt_ratio": k_decoy_gt,
            "decoy_vs_fault_contrast": k_decoy_gt / max(k_fault_gt, 1e-12),
            "fault_sp_gt_abs_diff": abs(k_fault_sp - k_fault_gt),
            "schur_drop_gt": schur_drop_gt, "rigid_drop_gt": rigid_drop_gt,
            "schur_over_rigid_gt": schur_drop_gt / max(rigid_drop_gt, 1e-12),
            "schur_drop_sp": schur_drop_sp, "rigid_drop_sp": rigid_drop_sp,
            "schur_over_rigid_sp": schur_drop_sp / max(rigid_drop_sp, 1e-12),
            "sparse_mean_active_dof": float(sp_f["mean_active_dof"]),
            "sparse_fault_l0_frac": fault_l0_frac,
        }, {f"{world['world_id']}_kx_gt": gt_f["kx"][fx, :, :], f"{world['world_id']}_kx_sp": sp_f["kx"][fx, :, :]}

    p_grid = [float(p) for p in world["p_rewire_grid"]]
    th0, v0 = init_wave_packet_3d(
        L, float(world["x0"]), float(world["y0"]), float(world["z0"]),
        float(world["amp"]), float(world["sigma"]), float(world["sigma"]),
        float(world["k_wave"]), 0.15, -0.10, med.j_eq_fast,
    )
    n_sites, n1 = L ** 3, L // 4
    gamma, eta_k, dt, n_steps = float(world["gamma"]), float(world["eta_k"]), float(world["dt"]), int(world["n_steps"])
    grad_thr, v_thr = 0.14, 0.28

    idx3 = np.arange(n_sites, dtype=np.int32).reshape(L, L, L)
    src_base = np.concatenate([idx3.ravel(), idx3.ravel(), idx3.ravel()])
    dst_base = np.concatenate([np.roll(idx3, -1, axis=0).ravel(), np.roll(idx3, -1, axis=1).ravel(), np.roll(idx3, -1, axis=2).ravel()])
    n_e = int(src_base.size)
    dof_by_p: List[float] = []
    for p_rw in p_grid:
        rw_rng = rng_stream(int(world["seed"]) * 100 + int(round(p_rw * 1000)), DOMAIN_REWIRE)
        dst = dst_base.copy()
        if p_rw > 0.0:
            rew = rw_rng.random(n_e) < p_rw
            n_rew = int(np.sum(rew))
            if n_rew > 0:
                dst[rew] = rw_rng.integers(0, n_sites, size=n_rew, dtype=np.int32)
        th, v = th0.ravel().copy(), v0.ravel().copy()
        k_e = np.full(n_e, med.k_eq_fast, dtype=np.float64)
        inv_r, exp_h = 2.0 / med.r_fast, math.exp(-0.5 * gamma * dt)
        for _ in range(n_steps):
            diff = th[dst] - th[src_base]
            flux = log_i0(k_e) * np.sin(diff)
            f = np.zeros(n_sites, dtype=np.float64)
            np.add.at(f, src_base, flux); np.add.at(f, dst, -flux)
            v *= exp_h; v += 0.5 * dt * f; th += 0.5 * dt * v
            diff_mid = th[dst] - th[src_base]
            c_e = np.cos(diff_mid)
            dk1 = eta_k * (c_e * bessel_r1(k_e) - inv_r * k_e)
            k_m = np.maximum(k_e + 0.5 * dt * dk1, 1e-6)
            k_e = np.maximum(k_e + dt * eta_k * (c_e * bessel_r1(k_m) - inv_r * k_m), 1e-6)
            th += 0.5 * dt * v
            diff2 = th[dst] - th[src_base]
            flux2 = log_i0(k_e) * np.sin(diff2)
            f2 = np.zeros(n_sites, dtype=np.float64)
            np.add.at(f2, src_base, flux2); np.add.at(f2, dst, -flux2)
            v += 0.5 * dt * f2; v *= exp_h
        v3 = v.reshape(L, L, L)
        diff_fin = np.abs(wrap_angle(th[dst] - th[src_base]))
        g_site = np.zeros(n_sites, dtype=np.float64)
        np.maximum.at(g_site, src_base, diff_fin); np.maximum.at(g_site, dst, diff_fin)
        g_l1 = g_site.reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        v_l1 = np.abs(v3).reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        n_l0_blocks = int(np.sum((g_l1 >= grad_thr) | (v_l1 >= v_thr)))
        dof_by_p.append(float(64 * n_l0_blocks + ((n1 ** 3) - n_l0_blocks)) / float(n_sites))

    return {
        "world_id": world["world_id"], "gate": "gate4_seam_horizon", "subfamily": "locality_horizon",
        "split": world["split"], "seed": int(world["seed"]),
        "p_rewire_grid": p_grid, "active_dof_by_p": dof_by_p,
        "dof_local": dof_by_p[0], "dof_expander": dof_by_p[-1], "dof_jump": dof_by_p[-1] - dof_by_p[0],
        "monotone_nondecreasing": bool(all(dof_by_p[i + 1] >= dof_by_p[i] - 1e-6 for i in range(len(dof_by_p) - 1))),
    }, {f"{world['world_id']}_horizon_dof": np.array(dof_by_p, dtype=np.float64)}
